//! HTTP endpoints and CLI entrypoint for the AX8860P server.

use super::engine::{Engine, StepSlots, manifest_names};
use super::gguf::{
    BOS_TOKEN_ID, EOS_TOKEN_ID, IM_END_ID, PleConfig, Vocab, encode_chat_prompt, load_selector,
};
use crate::bpe::drain_utf8;
use crate::runner::{BankEntry, CmmPool, load_bank_map, stream_bank};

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

fn write_http(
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
    use std::io::Write;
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
    let mut dfl_axmodel =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dfl_step_fused_mxfp8.axmodel");
    let mut dflash_pack =
        PathBuf::from("/mnt/models/release_35b_v2_1228/pack_fused/dflash_pack.json");
    let mut dflash_selector_arg: Option<PathBuf> = None;
    let mut ver_head_axmodel: Option<PathBuf> = None;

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
            "--dfl-axmodel" => {
                dfl_axmodel = PathBuf::from(args.next().ok_or("missing value for --dfl-axmodel")?)
            }
            "--dflash-pack" => {
                dflash_pack = PathBuf::from(args.next().ok_or("missing value for --dflash-pack")?)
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
            other => return Err(format!("unexpected argument: {other}").into()),
        }
    }

    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(kdir.join("manifest.json"))?)?;
    let banks = load_bank_map(&kdir.join("qwen4exp-banks.json"))?;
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
    let mut shared: HashMap<String, u64> = HashMap::new();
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
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            shared.insert(name.to_string(), ptr);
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
    let head_names: Vec<String> = if dflash && head_model.inputs().len() == 15 {
        [
            "res_in",
            "mixed",
            "final_hc_norm",
            "final_hc_down",
            "final_hc_down_scale",
            "final_hc_up",
            "final_hc_up_scale",
            "lm_head",
            "lm_head_scale",
            "b_proj",
            "b_proj_scale",
            "w_scr",
            "w_scr_scale",
            "w_scr_scale2",
            "perm_table",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect()
    } else {
        manifest_names(&manifest, if dflash { "ver_head" } else { "dec_head" })
    };
    let mut head_in = Vec::with_capacity(head_model.inputs().len());
    for (i, spec) in head_model.inputs().iter().enumerate() {
        let bytes = spec.bytes.max(64) as usize;
        if i == 0 && bytes <= loop_out_sz {
            head_in.push(loop_out0);
            continue;
        }
        let name = head_names.get(i).map(String::as_str).unwrap_or("");
        if let Some(&ptr) = shared.get(name) {
            head_in.push(ptr);
            continue;
        }
        if let Some(b) = banks.get(name)
            && b.bytes as usize <= bytes
        {
            let ptr = pool.alloc_cached(bytes)?;
            stream_bank(
                ctx_ref,
                &kdir.join(&b.file),
                b.offset,
                b.bytes as usize,
                ptr,
            )?;
            head_in.push(ptr);
            continue;
        }
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_in.push(ptr);
    }
    let mut head_out = Vec::with_capacity(head_model.outputs().len());
    for spec in head_model.outputs() {
        let bytes = spec.bytes.max(64) as usize;
        let ptr = pool.alloc_cached(bytes)?;
        ctx_ref.zero(ptr, bytes)?;
        ctx_ref.flush_cache(ptr, bytes)?;
        head_out.push(ptr);
    }

    let mut dfl_model = None;
    let mut dfl_in = Vec::new();
    let mut dfl_out = Vec::new();
    let mut dfl_selector = None;
    if dflash {
        let pack_dir = dflash_pack.parent().unwrap_or(kdir.as_path());
        let pack_val: Option<serde_json::Value> = if dflash_pack.exists() {
            Some(serde_json::from_slice(&fs::read(&dflash_pack)?)?)
        } else {
            None
        };
        let pack_entries: Vec<(String, BankEntry)> = if let Some(ref val) = pack_val {
            let def_file = val
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or("dflash2-banks-mxfp8.bin");
            let mut out = Vec::new();
            if let Some(obj) = val
                .get("banks")
                .or_else(|| val.get("tensors"))
                .and_then(|v| v.as_object())
            {
                for (name, e) in obj {
                    let file = e
                        .get("file")
                        .and_then(|v| v.as_str())
                        .unwrap_or(def_file)
                        .to_string();
                    let offset = e
                        .get("off")
                        .or_else(|| e.get("offset"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let bytes = e
                        .get("bytes")
                        .or_else(|| e.get("nbytes"))
                        .or_else(|| e.get("size"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if bytes > 0 {
                        out.push((
                            name.clone(),
                            BankEntry {
                                file,
                                offset,
                                bytes,
                            },
                        ));
                    }
                }
            }
            out
        } else {
            Vec::new()
        };
        let banks_dir = pack_entries.iter().find_map(|(_, e)| {
            if e.file.contains("dflash2-banks") {
                pack_dir.join(&e.file).parent().map(PathBuf::from)
            } else {
                None
            }
        });
        let mut used = vec![false; pack_entries.len()];
        let mut bound = 0usize;
        let db = fs::read(&dfl_axmodel)?;
        let dm = ctx_ref.load_axmodel(&db)?;
        drop(db);
        for (i, spec) in dm.inputs().iter().enumerate() {
            let bytes = spec.bytes.max(64) as usize;
            let raw_bytes = spec.bytes as usize;
            let match_idx = pack_entries
                .iter()
                .enumerate()
                .find(|(idx, (n, e))| {
                    !used[*idx]
                        && !spec.name.is_empty()
                        && n == &spec.name
                        && e.bytes as usize == raw_bytes
                })
                .map(|(idx, _)| idx);
            if let Some(idx) = match_idx {
                let (_, e) = &pack_entries[idx];
                let fpath = pack_dir.join(&e.file);
                if fpath.exists() {
                    let p = pool.alloc_cached(bytes)?;
                    if raw_bytes < bytes {
                        ctx_ref.zero(p, bytes)?;
                    }
                    stream_bank(ctx_ref, &fpath, e.offset, raw_bytes, p)?;
                    if raw_bytes < bytes {
                        ctx_ref.flush_cache(p, bytes)?;
                    }
                    used[idx] = true;
                    bound += 1;
                    dfl_in.push(p);
                    continue;
                }
            }
            eprintln!(
                "  [dfl_in unbound {i:02}] name={} bytes={} shape={:?}",
                spec.name, spec.bytes, spec.shape
            );
            let ptr = if bytes > 256 * 1024 * 1024 {
                pool.alloc_uncached(bytes)?
            } else {
                let p = pool.alloc_cached(bytes)?;
                ctx_ref.zero(p, bytes)?;
                ctx_ref.flush_cache(p, bytes)?;
                p
            };
            dfl_in.push(ptr);
        }
        eprintln!(
            "  [init] dflash_pack={} bound={bound}/{} inputs={}",
            dflash_pack.display(),
            pack_entries.len(),
            dm.inputs().len()
        );
        for (idx, (name, e)) in pack_entries.iter().enumerate() {
            if !used[idx] {
                eprintln!(
                    "  [init] dflash_pack unbound: {name} file={} bytes={}",
                    e.file, e.bytes
                );
            }
        }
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
    let mut engine = Engine {
        ctx: ctx_ref.clone(),
        dflash,
        state_active_zero,
        diag,
        dflash_trace,
        swap_gdn_rec,
        rope,
        ple,
        gguf_file,
        slots,
        loop_model,
        loop_in,
        loop_out,
        head_model,
        head_in,
        head_out,
        dfl_model,
        dfl_in,
        dfl_out,
        dfl_selector,
        ver_probe,
        _pool: pool,
    };

    let mode = if dflash { "dflash" } else { "decode" };
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "ax8860_serve ready on http://{bind_addr} mode={mode} vocab={vocab_size} rope_bytes={rope_bytes} gguf_embd={has_gguf} ple={has_ple} selector={has_selector} load={:.2}s",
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
                    "ax8860_requests_total {req_total}\nax8860_tokens_total {tok_total}\nax8860_last_round_ms {last_round_ms:.3}\nax8860_last_tok_per_sec {last_tps:.2}\n"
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
                let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let max_tokens = req
                    .get("max_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16)
                    .max(1) as usize;
                let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                let prompt_ids = encode_chat_prompt(&req, &vocab);
                engine.reset_state()?;
                let mut pos = 0i32;
                let mut cur_tok = BOS_TOKEN_ID;
                let step_inc = if dflash { 8i32 } else { 1i32 };
                let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens);

                const MASK_TOKEN_ID: u32 = 248_077;
                let mut prev_accepted = 0usize;
                let mut next_draft = [MASK_TOKEN_ID; 7];
                let t_prefill = Instant::now();
                if prompt_ids.len() > 1 {
                    let pre = &prompt_ids[..prompt_ids.len() - 1];
                    cur_tok = *prompt_ids.last().unwrap_or(&BOS_TOKEN_ID);
                    if dflash {
                        let n_chunks = pre.len().div_ceil(prefill_chunk);
                        for (ci, chunk) in pre.chunks(prefill_chunk).enumerate() {
                            let is_last = ci + 1 == n_chunks;
                            history.extend_from_slice(chunk);
                            let q = chunk.len();
                            engine.prefill_batch(
                                pos,
                                pos + q as i32,
                                chunk,
                                &history,
                                prev_accepted,
                            )?;
                            engine.commit_verify_state(pos, q)?;
                            let anchor = if is_last {
                                cur_tok
                            } else {
                                *chunk.last().unwrap_or(&BOS_TOKEN_ID)
                            };
                            let draft = engine.run_dflash_draft(pos, q, anchor, MASK_TOKEN_ID)?;
                            if is_last {
                                next_draft = draft;
                            }
                            pos += q as i32;
                            prev_accepted = q;
                        }
                    } else {
                        for &pt in pre {
                            history.push(pt);
                            let (_, _) = engine.step(pos, pos + 1, pt, &history)?;
                            pos += 1;
                            prev_accepted = 1;
                        }
                    }
                } else if let Some(&first) = prompt_ids.first() {
                    cur_tok = first;
                }
                let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

                if stream_mode {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.flush();
                }

                let t_decode_wall = Instant::now();
                let mut total_ms = 0.0f64;
                let mut ids = Vec::with_capacity(max_tokens);
                let mut stream_buf = Vec::new();
                let mut hit_eos = false;
                let mut round_idx = 0usize;
                while ids.len() < max_tokens && !hit_eos {
                    let (ms, accepted_toks) = if dflash {
                        let mut draft = [MASK_TOKEN_ID; 8];
                        draft[0] = cur_tok;
                        draft[1..8].copy_from_slice(&next_draft);
                        for &dt in &draft {
                            history.push(dt);
                        }
                        let (ms, verify_ids) =
                            engine.step_batch(pos, pos + 1, &draft, &history, prev_accepted)?;
                        history.truncate(history.len().saturating_sub(8));
                        let mut accepted = Vec::with_capacity(8);
                        let first = verify_ids[0].max(0) as u32;
                        accepted.push(first);
                        for k in 1..verify_ids.len().min(8) {
                            if draft[k] == verify_ids[k - 1].max(0) as u32 {
                                accepted.push(verify_ids[k].max(0) as u32);
                            } else {
                                break;
                            }
                        }
                        let n_acc = accepted.len();
                        let new_anchor = accepted[n_acc - 1];
                        prev_accepted = n_acc;
                        engine.commit_verify_state(pos, n_acc)?;
                        let t_dfl = Instant::now();
                        next_draft =
                            engine.run_dflash_draft(pos, n_acc, new_anchor, MASK_TOKEN_ID)?;
                        let ms = ms + t_dfl.elapsed().as_secs_f64() * 1e3;
                        if engine.dflash_trace {
                            let s0 = engine.read_draft_score0();
                            let v4: Vec<i32> = verify_ids.iter().copied().take(4).collect();
                            let d4: &[u32] = &draft[..4];
                            eprintln!(
                                "  [trace] round={round_idx} pos={pos} acc={n_acc}/8 tok={new_anchor} score={s0:.2} ver={v4:?} draft={d4:?}"
                            );
                        } else if round_idx <= 3 {
                            eprintln!(
                                "  [dflash] round={round_idx} draft={draft:?} ver={verify_ids:?}"
                            );
                        }
                        eprintln!(
                            "  [dflash] round={round_idx} pos={pos} accepted={n_acc}/8 ms={ms:.2}"
                        );
                        round_idx += 1;
                        (ms, accepted)
                    } else {
                        history.push(cur_tok);
                        let (ms, next_id) = engine.step(pos, pos + 1, cur_tok, &history)?;
                        (ms, vec![next_id.max(0) as u32])
                    };
                    total_ms += ms;
                    let n_acc = accepted_toks.len();
                    for (idx, next_u) in accepted_toks.into_iter().enumerate() {
                        if ids.len() >= max_tokens {
                            break;
                        }
                        if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                            hit_eos = true;
                            break;
                        }
                        if dflash {
                            if idx == 0 {
                                history.push(cur_tok);
                            }
                            if idx + 1 < n_acc {
                                history.push(next_u);
                            }
                        }
                        ids.push(next_u);
                        if stream_mode {
                            let piece = if vocab_size > 0 {
                                vocab.decode_bytes(next_u, &mut stream_buf);
                                drain_utf8(&mut stream_buf)
                            } else {
                                format!(" {next_u}")
                            };
                            if !piece.is_empty() {
                                let chunk = serde_json::json!({
                                    "id": "chatcmpl-ax8860",
                                    "object": "chat.completion.chunk",
                                    "model": "qwen4-35b-a3b-nvfp4",
                                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                                })
                                .to_string();
                                if stream
                                    .write_all(format!("data: {chunk}\n\n").as_bytes())
                                    .is_err()
                                {
                                    hit_eos = true;
                                    break;
                                }
                                let _ = stream.flush();
                            }
                        }
                        cur_tok = next_u;
                    }
                    pos += if dflash { n_acc as i32 } else { step_inc };
                }
                let wall_ms = t_decode_wall.elapsed().as_secs_f64() * 1e3;
                let n_gen = ids.len().max(1);
                let round_ms = total_ms / (n_gen as f64);
                let tps = (n_gen as f64) * 1e3 / total_ms.max(0.001);
                let wall_tps = (n_gen as f64) * 1e3 / wall_ms.max(0.001);
                let wall_ms_per_tok = wall_ms / (n_gen as f64);
                eprintln!(
                    "  [wall] mode={mode} prompt={} prefill_ms={prefill_ms:.2} gen={n_gen} wall_ms={wall_ms:.2} tok/s={wall_tps:.2} ms/tok={wall_ms_per_tok:.2} npu_ms={total_ms:.2} npu_tok/s={tps:.2}",
                    prompt_ids.len()
                );
                req_total += 1;
                tok_total += n_gen as u64;
                last_round_ms = round_ms;
                last_tps = tps;
                if stream_mode {
                    if !stream_buf.is_empty() {
                        let tail = String::from_utf8_lossy(&stream_buf).into_owned();
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-ax8860",
                            "object": "chat.completion.chunk",
                            "model": "qwen4-35b-a3b-nvfp4",
                            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                        })
                        .to_string();
                        let _ = stream.write_all(format!("data: {chunk}\n\n").as_bytes());
                    }
                    let done_chunk = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                        "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
                    })
                    .to_string();
                    let _ = stream
                        .write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
                    let _ = stream.flush();
                } else {
                    let text = if vocab_size > 0 {
                        vocab.decode(&ids)
                    } else {
                        format!(
                            "ax8860:{mode}:tokens={n_gen}:last_id={}",
                            ids.last().copied().unwrap_or(0)
                        )
                    };
                    let resp = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "token_ids": ids,
                        "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                        "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
                    })
                    .to_string();
                    let _ = write_http(&mut stream, "200 OK", "application/json", &resp);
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
