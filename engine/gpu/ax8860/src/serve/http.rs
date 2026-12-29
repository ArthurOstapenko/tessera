//! HTTP endpoints and CLI entrypoint for the AX8860P server.

use super::chat::{handle_chat, send_error_json};

use super::engine::{Engine, StepSlots, manifest_names};
use super::gguf::{
    PleConfig, TOKEN_EMBD_VOCAB, Vocab, alloc_stream_bank, discover_ver_pack, load_pack_banks,
    load_selector,
};
use crate::runner::CmmPool;
use crate::stage::{
    BankMeta, DEFAULT_PLE_CACHE, DFL_RUNTIME_INPUTS, DflSlot, HeadSlot, PleCache, VER_HEAD_INPUTS,
    classify_head, plan_dfl_inputs, plan_ver_head,
};

fn read_http_request(
    stream: &mut std::net::TcpStream,
) -> Result<(String, String, Vec<u8>), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err("connection closed before headers".into());
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Err("request headers too large".into());
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_len = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let body_start = header_end + 4;
    let mut body = buf[body_start..].to_vec();
    while body.len() < content_len {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);
    Ok((method, path, body))
}

pub(super) fn write_http(
    stream: &mut std::net::TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::time::Instant;
    use tessera_gpukit::ax8860::Context;
    use tessera_gpukit::device::Device;

    let mut host = "127.0.0.1".to_string();
    let mut port = 18190u16;
    let mut kdir = PathBuf::from("/mnt/models/release_35b_v2_1228/kdir");
    let mut gguf_arg = PathBuf::from("/mnt/models/deploy_1223/35b/1m/Qwen4-35B-A3B-NVFP4.gguf");
    let mut dflash = false;
    let mut state_active_zero = false;
    let mut diag = false;
    let mut dflash_trace = false;
    let mut swap_gdn_rec = false;
    let mut prefill_chunk = 1usize;
    let mut ple_cache_entries = DEFAULT_PLE_CACHE;
    let mut dfl_axmodel =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dfl_step_fused_mxfp8.axmodel");
    let mut dfl_axmodel_explicit = false;
    let mut dflash_pack =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dflash_pack.json");
    let mut dflash_pack_explicit = false;
    let mut dflash_selector_arg: Option<PathBuf> = None;
    let mut ver_head_axmodel: Option<PathBuf> = None;
    let mut ver_head_pack: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => host = args.next().ok_or("missing value for --host")?,
            "--port" => port = args.next().ok_or("missing value for --port")?.parse()?,
            "--kdir" => kdir = PathBuf::from(args.next().ok_or("missing value for --kdir")?),
            "--gguf" => gguf_arg = PathBuf::from(args.next().ok_or("missing value for --gguf")?),
            "--dflash" => dflash = true,
            "--state-active-zero" => state_active_zero = true,
            "--diag" => diag = true,
            "--dflash-trace" => dflash_trace = true,
            "--swap-gdn-rec" => swap_gdn_rec = true,
            "--prefill-chunk" => {
                prefill_chunk = args
                    .next()
                    .ok_or("missing value for --prefill-chunk")?
                    .parse::<usize>()?
                    .clamp(1, 8);
            }
            "--ple-cache-entries" => {
                ple_cache_entries = args
                    .next()
                    .ok_or("missing value for --ple-cache-entries")?
                    .parse::<usize>()?;
            }
            "--dfl-axmodel" => {
                dfl_axmodel = PathBuf::from(args.next().ok_or("missing value for --dfl-axmodel")?);
                dfl_axmodel_explicit = true;
            }
            "--dflash-pack" => {
                dflash_pack = PathBuf::from(args.next().ok_or("missing value for --dflash-pack")?);
                dflash_pack_explicit = true;
            }
            "--dflash-selector" => {
                dflash_selector_arg = Some(PathBuf::from(
                    args.next().ok_or("missing value for --dflash-selector")?,
                ))
            }
            "--dfl-inject-axmodel" => {
                let _ = args
                    .next()
                    .ok_or("missing value for --dfl-inject-axmodel")?;
            }
            "--ver-head-axmodel" => {
                ver_head_axmodel = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-axmodel")?,
                ))
            }
            "--ver-head-pack" => {
                ver_head_pack = Some(PathBuf::from(
                    args.next().ok_or("missing value for --ver-head-pack")?,
                ))
            }
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    if dfl_axmodel_explicit
        && !dflash_pack_explicit
        && let Some(dir) = dfl_axmodel.parent()
    {
        let sidecar = dir.join("dflash_pack.json");
        if sidecar.exists() {
            dflash_pack = sidecar;
        }
    }

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(kdir.join("manifest.json"))?)?;
    let (_, banks) = load_pack_banks(&kdir.join("qwen4exp-banks.json"), "qwen4exp-banks.bin")?;
    if banks.is_empty() {
        return Err("missing banks object in qwen4exp-banks.json".into());
    }
    let ver_pack_banks: HashMap<String, BankMeta> = if let Some(pack_path) =
        discover_ver_pack(ver_head_pack.as_deref(), ver_head_axmodel.as_deref(), &kdir)
    {
        let (_, map) = load_pack_banks(&pack_path, "qwen4exp-banks.bin")?;
        eprintln!(
            "  [init] ver_head_pack={} entries={}",
            pack_path.display(),
            map.len()
        );
        map
    } else {
        HashMap::new()
    };
    let rope_path = kdir.join("rope.bin");
    let rope = if rope_path.exists() {
        fs::read(&rope_path)?
    } else {
        Vec::new()
    };
    let gguf_path = gguf_arg.exists().then_some(gguf_arg);
    let vocab = if let Some(ref p) = gguf_path {
        Vocab::from_gguf(p)?
    } else {
        Vocab::empty()
    };
    let has_gguf = gguf_path.is_some();
    let vocab_size = vocab.len();
    let ple = PleConfig::from_json(&kdir.join("qwen4exp.json"));
    let has_ple = ple.is_some();

    let ctx_ref: &'static Context = Box::leak(Box::new(Context::new(0)?));
    let mut pool = CmmPool::new(ctx_ref);
    let mut shared: HashMap<String, (u64, usize)> = HashMap::new();
    let mut slots = StepSlots {
        res_in: None,
        ple_embd: None,
        state_active: None,
        positions: None,
        prefix: None,
        kv_length: None,
        query_count: None,
        valid_tokens: None,
        q_cos: None,
        q_sin: None,
        gdn_state: None,
        gdn_state_fold: None,
        gdn_state_idx: None,
        gdn_state_fold_idx: None,
        gdn_accept: None,
        gdn_conv: None,
        ple_state: None,
        gdn_state_sel: None,
        gdn_conv_sel: None,
        qsa_raw_tail: None,
        qsa_tail_rows_out: None,
        cos_block_base: None,
        index_cos: None,
        index_sin: None,
        ple_tmp: None,
        feat_out: None,
        feat_rows_out: None,
        ple_state_rows_out: None,
        gdn_conv_rows: [None; 8],
        gdn_rec_in: None,
        gdn_rec_out: None,
        gdn_rec_in_idx: None,
        gdn_rec_out_idx: None,
        cache_location: None,
    };

    let t_load = Instant::now();
    let (loop_file, loop_key) = if dflash {
        ("verify8_loop40_1m.axmodel", "ver_loop40")
    } else {
        ("dec_loop40_1m.axmodel", "dec_loop40")
    };
    let loop_blob = fs::read(kdir.join(loop_file))?;
    let loop_model = ctx_ref.load_axmodel(&loop_blob)?;
    drop(loop_blob);
    let loop_names = manifest_names(&manifest, loop_key);
    let mut loop_in = Vec::with_capacity(loop_model.inputs().len());
    let mut ver_probe: Vec<(String, u64, usize)> = Vec::new();
    for (i, spec) in loop_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        let name = loop_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = alloc_stream_bank(ctx_ref, &mut pool, name, b, bytes)?;
            shared.insert(name.to_string(), (ptr, b.bytes as usize));
            loop_in.push(ptr);
            continue;
        }
        let ptr = if bytes > 256 * 1024 * 1024 {
            let p = pool.alloc_uncached(bytes)?;
            let zero_len = if name == "qsa_index_cache" {
                bytes
            } else {
                bytes.min(256 * 1024 * 1024)
            };
            if let Some(m) = ctx_ref.mapped(p, zero_len) {
                unsafe { std::ptr::write_bytes(m.as_ptr(), 0, zero_len) };
                eprintln!(
                    "  [init] zeroed {name} {}/{bytes} bytes (uncached)",
                    zero_len
                );
            }
            p
        } else {
            let p = pool.alloc_cached(bytes)?;
            ctx_ref.zero(p, bytes)?;
            if name == "pages" {
                let n = (bytes / 4).min(4096);
                let mut pg = Vec::with_capacity(n * 4);
                for idx in 0..n {
                    pg.extend_from_slice(&(idx as i32).to_le_bytes());
                }
                ctx_ref.upload(p, &pg)?;
            }
            ctx_ref.flush_cache(p, bytes)?;
            if dflash {
                eprintln!(
                    "  [ver_in {i:02}] {name} bytes={bytes} shape={:?}",
                    spec.shape
                );
                if bytes <= 128 * 1024 * 1024 {
                    ver_probe.push((name.to_string(), p, bytes));
                }
            }
            match name {
                "res_in" => slots.res_in = Some((p, bytes)),
                "ple_embd" => slots.ple_embd = Some((p, bytes)),
                "state_active" => slots.state_active = Some((p, bytes)),
                "positions" => slots.positions = Some((p, bytes)),
                "prefix" => slots.prefix = Some((p, bytes)),
                "kv_length" => slots.kv_length = Some((p, bytes)),
                "query_count" => slots.query_count = Some((p, bytes)),
                "valid_tokens" => slots.valid_tokens = Some((p, bytes)),
                "q_cos" => slots.q_cos = Some((p, bytes)),
                "q_sin" => slots.q_sin = Some((p, bytes)),
                "gdn_state" => {
                    slots.gdn_state = Some((p, bytes));
                    slots.gdn_state_idx = Some(i);
                }
                "gdn_state_fold" => {
                    slots.gdn_state_fold = Some((p, bytes));
                    slots.gdn_state_fold_idx = Some(i);
                }
                "gdn_accept" => slots.gdn_accept = Some((p, bytes)),
                "gdn_conv" => slots.gdn_conv = Some((p, bytes)),
                "ple_state" => slots.ple_state = Some((p, bytes)),
                "gdn_state_sel" => slots.gdn_state_sel = Some((p, bytes)),
                "gdn_conv_sel" => slots.gdn_conv_sel = Some((p, bytes)),
                "qsa_raw_tail" => {
                    eprintln!("  [init] qsa_raw_tail bytes={bytes} shape={:?}", spec.shape);
                    slots.qsa_raw_tail = Some((p, bytes));
                }
                "qsa_tail_rows_out" => {
                    eprintln!(
                        "  [init] qsa_tail_rows_out bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.qsa_tail_rows_out = Some((p, bytes));
                }
                "cos_block_base" => {
                    eprintln!(
                        "  [init] cos_block_base bytes={bytes} shape={:?}",
                        spec.shape
                    );
                    slots.cos_block_base = Some((p, bytes));
                }
                "index_cos" => {
                    eprintln!("  [init] index_cos bytes={bytes} shape={:?}", spec.shape);
                    slots.index_cos = Some((p, bytes));
                }
                "index_sin" => {
                    eprintln!("  [init] index_sin bytes={bytes} shape={:?}", spec.shape);
                    slots.index_sin = Some((p, bytes));
                }
                "ple_tmp" => slots.ple_tmp = Some((p, bytes)),
                "feat_out" => slots.feat_out = Some((p, bytes)),
                "feat_rows_out" => slots.feat_rows_out = Some((p, bytes)),
                "ple_state_rows_out" => slots.ple_state_rows_out = Some((p, bytes)),
                "gdn_rec_in" => {
                    slots.gdn_rec_in = Some((p, bytes));
                    slots.gdn_rec_in_idx = Some(i);
                }
                "gdn_rec_out" => {
                    slots.gdn_rec_out = Some((p, bytes));
                    slots.gdn_rec_out_idx = Some(i);
                }
                "gdn_conv_row0" => slots.gdn_conv_rows[0] = Some((p, bytes)),
                "gdn_conv_row1" => slots.gdn_conv_rows[1] = Some((p, bytes)),
                "gdn_conv_row2" => slots.gdn_conv_rows[2] = Some((p, bytes)),
                "gdn_conv_row3" => slots.gdn_conv_rows[3] = Some((p, bytes)),
                "gdn_conv_row4" => slots.gdn_conv_rows[4] = Some((p, bytes)),
                "gdn_conv_row5" => slots.gdn_conv_rows[5] = Some((p, bytes)),
                "gdn_conv_row6" => slots.gdn_conv_rows[6] = Some((p, bytes)),
                "gdn_conv_row7" => slots.gdn_conv_rows[7] = Some((p, bytes)),
                "cache_location" => {
                    eprintln!("  [init] cache_location bytes={bytes}");
                    slots.cache_location = Some((p, bytes));
                }
                _ => {}
            }
            p
        };
        loop_in.push(ptr);
    }
    let loop_out_sz = loop_model.outputs()[0].bytes.max(64) as usize;
    let loop_out0 = pool.alloc_cached(loop_out_sz)?;
    ctx_ref.zero(loop_out0, loop_out_sz)?;
    ctx_ref.flush_cache(loop_out0, loop_out_sz)?;
    let loop_out = vec![loop_out0];

    let head_path: PathBuf = if dflash {
        ver_head_axmodel.unwrap_or_else(|| kdir.join("verify8_head.axmodel"))
    } else {
        kdir.join("dec_head.axmodel")
    };
    let head_blob = fs::read(&head_path)?;
    let head_model = ctx_ref.load_axmodel(&head_blob)?;
    drop(head_blob);
    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    if dflash && head_model.inputs().len() == VER_HEAD_INPUTS.len() {
        let plan = plan_ver_head(
            head_model.inputs(),
            &shared,
            &ver_pack_banks,
            &banks,
            loop_out_sz,
        )?;
        for slot in plan {
            let ptr = match slot {
                HeadSlot::LoopOut => loop_out0,
                HeadSlot::Shared(ptr) => ptr,
                HeadSlot::Scratch(bytes) => {
                    let p = pool.alloc_cached(bytes)?;
                    ctx_ref.zero(p, bytes)?;
                    ctx_ref.flush_cache(p, bytes)?;
                    p
                }
                HeadSlot::Bank {
                    name,
                    meta,
                    alloc_bytes,
                } => {
                    let p = alloc_stream_bank(ctx_ref, &mut pool, &name, &meta, alloc_bytes)?;
                    shared.insert(name, (p, meta.bytes as usize));
                    p
                }
            };
            head_in.push(ptr);
        }
        eprintln!(
            "  [init] ver_head_2stage={} inputs={}",
            head_path.display(),
            head_in.len()
        );
    } else {
        let head_names = manifest_names(&manifest, if dflash { "ver_head" } else { "dec_head" });
        for (i, spec) in head_model.inputs().iter().enumerate() {
            let bytes = spec.bytes.max(64) as usize;
            if i == 0 && bytes <= loop_out_sz {
                head_in.push(loop_out0);
                continue;
            }
            let name = head_names.get(i).map(String::as_str).unwrap_or("");
            if let Some(&(ptr, _)) = shared.get(name) {
                head_in.push(ptr);
                continue;
            }
            if let Some(b) = ver_pack_banks.get(name).or_else(|| banks.get(name))
                && b.bytes as usize <= bytes
            {
                let ptr = alloc_stream_bank(ctx_ref, &mut pool, name, b, bytes)?;
                shared.insert(name.to_string(), (ptr, b.bytes as usize));
                head_in.push(ptr);
                continue;
            }
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            head_in.push(ptr);
        }
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
    }
    let head_out_kind = classify_head(
        head_model
            .outputs()
            .first()
            .ok_or("head_model has no outputs")?,
        dflash,
        TOKEN_EMBD_VOCAB as usize,
    )?;
    eprintln!("  [init] head_out={head_out_kind:?}");

    let mut dfl_model = None;
    let mut dfl_in = Vec::new();
    let mut dfl_out = Vec::new();
    let mut dfl_selector = None;
    if dflash {
        let pack_dir = dflash_pack.parent().unwrap_or(kdir.as_path());
        if dflash_pack_explicit && !dflash_pack.exists() {
            return Err(format!("missing --dflash-pack file: {}", dflash_pack.display()).into());
        }
        let (pack_val, dfl_pack_banks) = if dflash_pack.exists() {
            let (v, m) = load_pack_banks(&dflash_pack, "dflash2-banks-mxfp8.bin")?;
            (Some(v), m)
        } else {
            (None, HashMap::new())
        };
        let banks_dir = dfl_pack_banks.values().find_map(|e| {
            let name = e.path.file_name()?.to_string_lossy();
            if name.contains("dflash2-banks") {
                e.path.parent().map(PathBuf::from)
            } else {
                None
            }
        });
        let db = fs::read(&dfl_axmodel)?;
        let dm = ctx_ref.load_axmodel(&db)?;
        drop(db);
        let plan = plan_dfl_inputs(
            dm.inputs(),
            DFL_RUNTIME_INPUTS,
            &dfl_pack_banks,
            &ver_pack_banks,
            &shared,
            &banks,
        )?;
        let mut bound = 0usize;
        let mut reused = 0usize;
        for slot in plan {
            let ptr = match slot {
                DflSlot::Runtime(bytes) => {
                    if bytes > 256 * 1024 * 1024 {
                        pool.alloc_uncached(bytes)?
                    } else {
                        let p = pool.alloc_cached(bytes)?;
                        ctx_ref.zero(p, bytes)?;
                        ctx_ref.flush_cache(p, bytes)?;
                        p
                    }
                }
                DflSlot::Shared(ptr) => {
                    reused += 1;
                    ptr
                }
                DflSlot::Bank {
                    name,
                    meta,
                    alloc_bytes,
                } => {
                    bound += 1;
                    alloc_stream_bank(ctx_ref, &mut pool, &name, &meta, alloc_bytes)?
                }
            };
            dfl_in.push(ptr);
        }
        eprintln!(
            "  [init] dfl_model={} pack={} bound={bound} shared={reused} runtime={DFL_RUNTIME_INPUTS} inputs={}",
            dfl_axmodel.display(),
            dflash_pack.display(),
            dm.inputs().len()
        );
        for (i, sp) in dm.outputs().iter().enumerate() {
            let bytes = sp.bytes.max(64) as usize;
            let ptr = pool.alloc_cached(bytes)?;
            ctx_ref.zero(ptr, bytes)?;
            ctx_ref.flush_cache(ptr, bytes)?;
            eprintln!("  [dfl_out {i:02}] bytes={} shape={:?}", sp.bytes, sp.shape);
            dfl_out.push(ptr);
        }
        let model_rank = dm.outputs().get(3).and_then(|sp| {
            if sp.shape.len() >= 2 && sp.shape[1] > 0 {
                Some(sp.shape[1] as usize)
            } else if sp.bytes > 0 && (sp.bytes as usize).is_multiple_of(8 * 4) {
                Some((sp.bytes as usize) / (8 * 4))
            } else {
                None
            }
        });
        dfl_selector = load_selector(
            dflash_selector_arg.as_deref(),
            pack_val.as_ref(),
            pack_dir,
            banks_dir.as_deref(),
            model_rank,
        )?;
        dfl_model = Some(dm);
    }

    let has_selector = dfl_selector.is_some();
    let rope_bytes = rope.len();
    let gguf_file = gguf_path.as_ref().and_then(|p| fs::File::open(p).ok());
    let ple_heads = ple.as_ref().map_or(0, |p| p.offsets.len());
    let mut engine = Engine {
        ctx: ctx_ref.clone(),
        dflash,
        state_active_zero,
        diag,
        dflash_trace,
        swap_gdn_rec,
        rope,
        ple,
        ple_cache: PleCache::new(ple_cache_entries),
        ple_row_ids: Vec::with_capacity(ple_heads),
        gguf_file,
        slots,
        loop_model,
        loop_in,
        loop_out,
        head_model,
        head_in,
        head_out,
        head_out_kind,
        dfl_model,
        dfl_in,
        dfl_out,
        dfl_selector,
        dfl_cands_buf: Vec::new(),
        dfl_scores_buf: Vec::new(),
        dfl_proj_buf: Vec::new(),
        ver_probe,
        _pool: pool,
    };

    let mode = if dflash { "dflash" } else { "decode" };
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "ax8860_serve ready on http://{bind_addr} mode={mode} vocab={vocab_size} rope_bytes={rope_bytes} gguf_embd={has_gguf} ple={has_ple} ple_cache={ple_cache_entries} selector={has_selector} load={:.2}s",
        t_load.elapsed().as_secs_f64()
    );

    let mut req_total = 0u64;
    let mut tok_total = 0u64;
    let mut last_round_ms = 0.0f64;
    let mut last_tps = 0.0f64;

    for conn in listener.incoming() {
        let Ok(mut stream) = conn else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let Ok((method, path, body)) = read_http_request(&mut stream) else {
            continue;
        };
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let resp = format!(
                    "{{\"status\":\"ok\",\"backend\":\"ax8860\",\"model\":\"qwen4-35b-a3b-nvfp4\",\"mode\":\"{mode}\",\"vocab\":{vocab_size},\"rope_bytes\":{rope_bytes},\"gguf_embd\":{has_gguf},\"selector\":{has_selector}}}"
                );
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("GET", "/v1/models") => {
                let resp = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b-nvfp4\",\"object\":\"model\",\"owned_by\":\"tessera-ax8860\"}]}";
                let _ = write_http(&mut stream, "200 OK", "application/json", resp);
            }
            ("GET", "/metrics") => {
                let resp = format!(
                    "ax8860_requests_total {req_total}\nax8860_tokens_total {tok_total}\nax8860_last_round_ms {last_round_ms:.3}\nax8860_last_tok_per_sec {last_tps:.2}\nax8860_ple_cache_hits {}\nax8860_ple_cache_misses {}\nax8860_ple_cache_entries {}\n",
                    engine.ple_cache.hits(),
                    engine.ple_cache.misses(),
                    engine.ple_cache.len()
                );
                let _ = write_http(&mut stream, "200 OK", "text/plain", &resp);
            }
            ("POST", "/tokenize") => {
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let text = req
                    .get("content")
                    .or_else(|| req.get("prompt"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let tokens = vocab.encode(text);
                let resp = serde_json::json!({ "tokens": tokens }).to_string();
                let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
            }
            ("POST", "/v1/chat/completions") => {
                let mut headers_sent = false;
                match handle_chat(
                    &mut engine,
                    &vocab,
                    &mut stream,
                    &body,
                    prefill_chunk,
                    &mut headers_sent,
                ) {
                    Ok(stats) => {
                        req_total += 1;
                        tok_total += stats.n_gen as u64;
                        last_round_ms = stats.round_ms;
                        last_tps = stats.tps;
                    }
                    Err(err) => {
                        eprintln!("  [error] /v1/chat/completions: {err}");
                        send_error_json(&mut stream, headers_sent, &err.to_string());
                    }
                }
            }
            _ => {
                let _ = write_http(
                    &mut stream,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"not found\"}",
                );
            }
        }
    }
    Ok(())
}
