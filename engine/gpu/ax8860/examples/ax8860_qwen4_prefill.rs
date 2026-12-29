//! Benchmarks Qwen4-35B-A3B dedicated prefill kernels on AX8860P with real banks.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod imp {
    use std::collections::HashMap;
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::time::Instant;
    use tessera_gpukit::ax8860::{Context, Kernel};
    use tessera_gpukit::device::Device;

    const TOP_DETAIL_PATH: &str = "/proc/ax_proc/npu/top_detail";
    const PAGE_ROWS: usize = 256;
    const MAX_CHUNK: usize = 4096;
    const ROPE_DIM: usize = 32;

    use tessera_ax8860::runner::{BankEntry, CmmPool, stream_bank};

    #[derive(Default, Clone, Copy)]
    struct HwStats {
        tasks: usize,
        wait_us: u64,
        prep_ns: u64,
        run_ns: u64,
        gap_us: f64,
    }

    fn read_top_detail(after_task_id: u64) -> (u64, HwStats) {
        let Ok(text) = fs::read_to_string(TOP_DETAIL_PATH) else {
            return (after_task_id, HwStats::default());
        };
        let mut last = after_task_id;
        let mut s = HwStats::default();
        for line in text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 9 {
                continue;
            }
            let Ok(id) = parts[0].parse::<u64>() else {
                continue;
            };
            last = last.max(id);
            if id <= after_task_id {
                continue;
            }
            let (Ok(wait), Ok(prep), Ok(run)) = (
                parts[2].parse::<u64>(),
                parts[3].parse::<u64>(),
                parts[4].parse::<u64>(),
            ) else {
                continue;
            };
            s.tasks += 1;
            s.wait_us += wait;
            s.prep_ns += prep;
            s.run_ns += run;
            if let Some(gap) = parts.last().and_then(|v| v.parse::<f64>().ok())
                && gap > 0.0
            {
                s.gap_us += gap;
            }
        }
        (last, s)
    }

    fn read_bank_table(
        json_path: &Path,
    ) -> Result<HashMap<String, BankEntry>, Box<dyn std::error::Error>> {
        let val: serde_json::Value = serde_json::from_slice(&fs::read(json_path)?)?;
        let default_file = val
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or("missing file")?;
        let banks = val
            .get("banks")
            .and_then(|v| v.as_object())
            .ok_or("missing banks")?;
        let mut out = HashMap::with_capacity(banks.len());
        for (name, e) in banks {
            let file = e
                .get("file")
                .and_then(|v| v.as_str())
                .unwrap_or(default_file)
                .to_string();
            let offset = e
                .get("off")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("missing off for {name}"))?;
            let bytes = e
                .get("bytes")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("missing bytes for {name}"))?;
            out.insert(
                name.clone(),
                BankEntry {
                    file,
                    offset,
                    bytes,
                },
            );
        }
        Ok(out)
    }

    fn write_u32(ctx: &Context, ptr: u64, val: u32) -> Result<(), tessera_gpukit::Error> {
        let bytes = val.to_le_bytes();
        ctx.upload(ptr, &bytes)?;
        ctx.flush_cache(ptr, bytes.len())
    }

    fn write_i32s(ctx: &Context, ptr: u64, vals: &[i32]) -> Result<(), tessera_gpukit::Error> {
        let bytes = unsafe {
            std::slice::from_raw_parts(vals.as_ptr() as *const u8, std::mem::size_of_val(vals))
        };
        ctx.upload(ptr, bytes)?;
        ctx.flush_cache(ptr, bytes.len())
    }

    struct BoundKernel {
        model: Kernel,
        ins: Vec<u64>,
        outs: Vec<u64>,
    }

    impl BoundKernel {
        fn run(&self, ctx: &Context) -> Result<(), tessera_gpukit::Error> {
            ctx.run_sync(&self.model, &self.ins, &self.outs)
        }
    }

    struct Loader<'a, 'b> {
        ctx: &'a Context,
        pool: &'b mut CmmPool<'a>,
        root: &'a Path,
        manifest: &'a serde_json::Value,
        banks: &'a HashMap<String, BankEntry>,
        shared_banks: HashMap<String, u64>,
        bufs: HashMap<String, (u64, usize)>,
        bank_bytes: u64,
        bank_count: usize,
    }

    impl<'a, 'b> Loader<'a, 'b> {
        fn load(
            &mut self,
            key: &str,
            res_in: u64,
            res_out: u64,
        ) -> Result<BoundKernel, Box<dyn std::error::Error>> {
            let entry = self
                .manifest
                .get("kernels")
                .and_then(|k| k.get(key))
                .ok_or_else(|| format!("missing kernel {key}"))?;
            let file = entry
                .get("file")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing file for {key}"))?;
            let names: Vec<String> = entry
                .get("in")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing in for {key}"))?
                .iter()
                .map(|t| {
                    t["name"]
                        .as_str()
                        .ok_or("input missing name")
                        .map(str::to_string)
                })
                .collect::<Result<_, _>>()?;
            let blob = fs::read(self.root.join(file))?;
            let model = self.ctx.load_axmodel(&blob)?;
            if model.inputs().len() != names.len() {
                return Err(format!("{key} input count mismatch").into());
            }
            println!(
                "LOADED {key:14} file={file:36} in={} out={}",
                model.inputs().len(),
                model.outputs().len()
            );
            let mut ins = Vec::with_capacity(names.len());
            for (spec, name) in model.inputs().iter().zip(&names) {
                let need = spec.bytes.max(64) as usize;
                if name == "res_in" || name == "res_mid" {
                    ins.push(res_in);
                } else if let Some(&ptr) = self.shared_banks.get(name) {
                    ins.push(ptr);
                } else if let Some(b) = self.banks.get(name) {
                    let ptr = self.pool.alloc_cached(need.max(b.bytes as usize))?;
                    stream_bank(
                        self.ctx,
                        &self.root.join(&b.file),
                        b.offset,
                        b.bytes as usize,
                        ptr,
                    )?;
                    self.shared_banks.insert(name.clone(), ptr);
                    self.bank_bytes += b.bytes;
                    self.bank_count += 1;
                    ins.push(ptr);
                } else if let Some(&(ptr, cap)) = self.bufs.get(name) {
                    if cap < need {
                        return Err(format!("{name} too small for {key}").into());
                    }
                    ins.push(ptr);
                } else {
                    let ptr = if name == "qsa_cache" {
                        self.pool.alloc_uncached(need)?
                    } else {
                        self.pool.alloc_zeroed(need)?
                    };
                    self.bufs.insert(name.clone(), (ptr, need));
                    ins.push(ptr);
                }
            }
            let outs = vec![res_out; model.outputs().len()];
            Ok(BoundKernel { model, ins, outs })
        }
    }

    #[derive(Clone, Copy)]
    enum CallKind {
        Gdn,
        Qsa,
        Ple,
    }

    struct CallStep {
        kind: CallKind,
        layer: u32,
        index: u32,
    }

    fn load_schedule(
        manifest: &serde_json::Value,
    ) -> Result<Vec<CallStep>, Box<dyn std::error::Error>> {
        let calls = manifest["prefill_layers"]["calls"]
            .as_array()
            .ok_or("missing prefill_layers.calls")?;
        let mut out = Vec::with_capacity(calls.len());
        for c in calls {
            match c["kernel"].as_str().ok_or("call missing kernel")? {
                "layer_gdn" => out.push(CallStep {
                    kind: CallKind::Gdn,
                    layer: c["layer"].as_u64().ok_or("missing layer")? as u32,
                    index: c["index"].as_u64().ok_or("missing index")? as u32,
                }),
                "layer_qsa" => out.push(CallStep {
                    kind: CallKind::Qsa,
                    layer: c["layer"].as_u64().ok_or("missing layer")? as u32,
                    index: c["index"].as_u64().ok_or("missing index")? as u32,
                }),
                "ple" => out.push(CallStep {
                    kind: CallKind::Ple,
                    layer: 0,
                    index: 0,
                }),
                "head" => {}
                other => return Err(format!("unknown call kernel: {other}").into()),
            }
        }
        Ok(out)
    }

    fn upload_rope(
        ctx: &Context,
        rope: &[u8],
        start_pos: usize,
        bufs: &HashMap<String, (u64, usize)>,
    ) -> Result<(), tessera_gpukit::Error> {
        // rope.bin stores [cos_table, sin_table] as bf16 rows.
        let half = rope.len() / 2;
        let row = ROPE_DIM * 2;
        let q_bytes = PAGE_ROWS * row;
        let idx_bytes = (PAGE_ROWS / 4) * row;
        let off = start_pos * row;
        if off + q_bytes <= half {
            for (name, slice) in [
                ("q_cos", &rope[off..off + q_bytes]),
                ("q_sin", &rope[half + off..half + off + q_bytes]),
            ] {
                let p = bufs[name].0;
                ctx.upload(p, slice)?;
                ctx.flush_cache(p, q_bytes)?;
            }
            let ioff = (start_pos / 4) * row;
            if ioff + idx_bytes <= half {
                for (name, slice) in [
                    ("index_cos", &rope[ioff..ioff + idx_bytes]),
                    ("index_sin", &rope[half + ioff..half + ioff + idx_bytes]),
                ] {
                    let p = bufs[name].0;
                    ctx.upload(p, slice)?;
                    ctx.flush_cache(p, idx_bytes)?;
                }
            }
        }
        Ok(())
    }

    fn run_micro(
        label: &str,
        ctx: &Context,
        k: &BoundKernel,
        warmup: usize,
        iters: usize,
    ) -> Result<(), tessera_gpukit::Error> {
        for _ in 0..warmup {
            k.run(ctx)?;
        }
        let (t0_id, _) = read_top_detail(0);
        let mut wall_us = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t0 = Instant::now();
            k.run(ctx)?;
            wall_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (_, hw) = read_top_detail(t0_id);
        wall_us.sort_by(f64::total_cmp);
        let n = hw.tasks.max(1) as f64;
        println!(
            "MICRO {label:26} | wall_med={:9.1}us | hw_run={:9.1}us prep={:5.1}us wait={:5.1}us tasks={}",
            wall_us[wall_us.len() / 2],
            (hw.run_ns as f64) / (n * 1e3),
            (hw.prep_ns as f64) / (n * 1e3),
            (hw.wait_us as f64) / n,
            hw.tasks
        );
        Ok(())
    }

    struct SweepCfg<'a> {
        label: &'a str,
        chunk: usize,
        use_gdn4096: bool,
        with_ple: bool,
        warmup: usize,
        iters: usize,
        gdn: &'a BoundKernel,
        qsa: &'a BoundKernel,
        moe: &'a BoundKernel,
        moe_rows: usize,
        ple: &'a BoundKernel,
    }

    fn run_sweep(
        cfg: &SweepCfg<'_>,
        ctx: &Context,
        schedule: &[CallStep],
        bufs: &HashMap<String, (u64, usize)>,
        rope: &[u8],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let pages = cfg.chunk / PAGE_ROWS;
        let moe_calls = cfg.chunk / cfg.moe_rows;
        let valid_ptr = bufs["valid_tokens"].0;
        let layer_ptr = bufs["layer_index"].0;
        let mut pos = vec![0i32; PAGE_ROWS];
        write_u32(ctx, bufs["state_active"].0, 0)?;

        let mut exec = |g: &mut f64,
                        q: &mut f64,
                        m: &mut f64,
                        pl: &mut f64|
         -> Result<(), tessera_gpukit::Error> {
            for s in schedule {
                match s.kind {
                    CallKind::Ple if cfg.with_ple => {
                        write_u32(ctx, valid_ptr, PAGE_ROWS as u32)?;
                        let t = Instant::now();
                        for _ in 0..pages {
                            cfg.ple.run(ctx)?;
                        }
                        *pl += t.elapsed().as_secs_f64() * 1e3;
                    }
                    CallKind::Ple => {}
                    CallKind::Gdn => {
                        write_u32(ctx, layer_ptr, s.layer)?;
                        write_u32(ctx, bufs["gdn_index"].0, s.index)?;
                        let t = Instant::now();
                        if cfg.use_gdn4096 {
                            write_u32(ctx, valid_ptr, cfg.chunk as u32)?;
                            cfg.gdn.run(ctx)?;
                        } else {
                            write_u32(ctx, valid_ptr, PAGE_ROWS as u32)?;
                            for _ in 0..pages {
                                cfg.gdn.run(ctx)?;
                            }
                        }
                        *g += t.elapsed().as_secs_f64() * 1e3;
                        write_u32(ctx, valid_ptr, cfg.moe_rows as u32)?;
                        let tm = Instant::now();
                        for _ in 0..moe_calls {
                            cfg.moe.run(ctx)?;
                        }
                        *m += tm.elapsed().as_secs_f64() * 1e3;
                    }
                    CallKind::Qsa => {
                        write_u32(ctx, layer_ptr, s.layer)?;
                        write_u32(ctx, bufs["qsa_index"].0, s.index)?;
                        write_u32(ctx, valid_ptr, PAGE_ROWS as u32)?;
                        write_u32(ctx, bufs["query_count"].0, PAGE_ROWS as u32)?;
                        let t = Instant::now();
                        for p in 0..pages {
                            let start = p * PAGE_ROWS;
                            write_u32(ctx, bufs["prefix"].0, start as u32)?;
                            write_u32(ctx, bufs["kv_length"].0, (start + PAGE_ROWS) as u32)?;
                            write_u32(ctx, bufs["cos_block_base"].0, start as u32)?;
                            write_i32s(ctx, bufs["cache_location"].0, &[p as i32, 0])?;
                            for (i, slot) in pos.iter_mut().enumerate() {
                                *slot = (start + i) as i32;
                            }
                            write_i32s(ctx, bufs["positions"].0, &pos)?;
                            if !rope.is_empty() {
                                upload_rope(ctx, rope, start, bufs)?;
                            }
                            cfg.qsa.run(ctx)?;
                        }
                        *q += t.elapsed().as_secs_f64() * 1e3;
                        write_u32(ctx, valid_ptr, cfg.moe_rows as u32)?;
                        let tm = Instant::now();
                        for _ in 0..moe_calls {
                            cfg.moe.run(ctx)?;
                        }
                        *m += tm.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
            Ok(())
        };

        for _ in 0..cfg.warmup {
            let (mut g, mut q, mut m, mut pl) = (0.0, 0.0, 0.0, 0.0);
            exec(&mut g, &mut q, &mut m, &mut pl)?;
        }
        let (t0_id, _) = read_top_detail(0);
        let (mut wall_ms, mut sg, mut sq, mut sm, mut spl) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let n = cfg.iters.max(1);
        for _ in 0..n {
            let (mut g, mut q, mut m, mut pl) = (0.0, 0.0, 0.0, 0.0);
            let t0 = Instant::now();
            exec(&mut g, &mut q, &mut m, &mut pl)?;
            wall_ms += t0.elapsed().as_secs_f64() * 1e3;
            sg += g;
            sq += q;
            sm += m;
            spl += pl;
        }
        let (_, hw) = read_top_detail(t0_id);
        let nf = n as f64;
        let wm = wall_ms / nf;
        println!(
            "SWEEP {:16} M={:4} | wall={wm:7.2}ms ({:7.1} tok/s) | hw_tail={:6.2}ms tasks={} | gdn={:.2}ms qsa={:.2}ms moe={:.2}ms ple={:.2}ms",
            cfg.label,
            cfg.chunk,
            (cfg.chunk as f64) / (wm / 1e3),
            (hw.run_ns as f64) / (nf * 1e6),
            hw.tasks,
            sg / nf,
            sq / nf,
            sm / nf,
            spl / nf
        );
        Ok(())
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let mut kdir: Option<String> = None;
        let mut chunks_spec = "256,512,1024,2048,4096".to_string();
        let mut iters = 2usize;
        let mut warmup = 1usize;
        let mut gdn_mode = "both".to_string();
        let mut only_micro = false;
        let mut with_ple = true;
        let mut args = env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--chunks" => chunks_spec = args.next().ok_or("missing --chunks")?,
                "--iters" => iters = args.next().ok_or("missing --iters")?.parse()?,
                "--warmup" => warmup = args.next().ok_or("missing --warmup")?.parse()?,
                "--gdn-mode" => gdn_mode = args.next().ok_or("missing --gdn-mode")?,
                "--only-micro" => only_micro = true,
                "--no-ple" => with_ple = false,
                other if kdir.is_none() => kdir = Some(other.to_string()),
                other => return Err(format!("unexpected arg: {other}").into()),
            }
        }
        let root_str = kdir.ok_or("usage: ax8860_qwen4_prefill <kdir> [options]")?;
        let chunks: Vec<usize> = chunks_spec
            .split(',')
            .map(|p| {
                let v: usize = p.trim().parse()?;
                if v == 0 || !v.is_multiple_of(PAGE_ROWS) || v > MAX_CHUNK {
                    return Err(format!("invalid chunk {v}").into());
                }
                Ok(v)
            })
            .collect::<Result<_, Box<dyn std::error::Error>>>()?;

        let root = Path::new(&root_str);
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
        let banks = read_bank_table(&root.join("qwen4exp-banks.json"))?;
        let schedule = load_schedule(&manifest)?;
        let rope_path = root.join("rope.bin");
        let rope = if rope_path.exists() {
            fs::read(&rope_path)?
        } else {
            Vec::new()
        };

        let ctx = Context::new(0)?;
        let mut pool = CmmPool::new(&ctx);
        let res_bytes = MAX_CHUNK * 4 * 2048 * 2;
        let res0 = pool.alloc_zeroed(res_bytes)?;
        let res1 = pool.alloc_zeroed(res_bytes)?;
        let res_mid = pool.alloc_zeroed(res_bytes)?;
        let mut bufs = HashMap::new();
        for (name, bytes) in [
            ("res_in", res_bytes),
            ("res_mid", res_bytes),
            ("mixed_attn", MAX_CHUNK * 2048 * 2),
            ("injection_attn", MAX_CHUNK * 4 * 2),
            ("mixed_ffn", MAX_CHUNK * 2048 * 2),
            ("injection_ffn", MAX_CHUNK * 4 * 2),
            ("moe_out", MAX_CHUNK * 2048 * 2),
            ("moe_scratch", 4 * (MAX_CHUNK + 1) * 2048 * 2),
        ] {
            let ptr = match name {
                "res_in" => res0,
                "res_mid" => res_mid,
                _ => pool.alloc_zeroed(bytes)?,
            };
            bufs.insert(name.to_string(), (ptr, bytes));
        }

        let t_load = Instant::now();
        let mut loader = Loader {
            ctx: &ctx,
            pool: &mut pool,
            root,
            manifest: &manifest,
            banks: &banks,
            shared_banks: HashMap::new(),
            bufs,
            bank_bytes: 0,
            bank_count: 0,
        };
        let gdn256 = loader.load("pre_gdn", res0, res_mid)?;
        let gdn4096 = loader.load("pre_gdn_4096", res0, res_mid)?;
        let qsa = loader.load("pre_qsa", res0, res_mid)?;
        let moe256 = loader.load("pre_moe_256", res_mid, res1)?;
        let moe1024 = loader.load("pre_moe_1024", res_mid, res1)?;
        let moe2048 = loader.load("pre_moe_2048", res_mid, res1)?;
        let moe4096 = loader.load("pre_moe_4096", res_mid, res1)?;
        let ple = loader.load("ple", res1, res0)?;
        let bufs = loader.bufs;

        let pages_tbl: Vec<i32> = (0..4096i32).collect();
        write_i32s(&ctx, bufs["pages"].0, &pages_tbl)?;
        write_u32(&ctx, bufs["kv_length"].0, PAGE_ROWS as u32)?;
        write_u32(&ctx, bufs["query_count"].0, PAGE_ROWS as u32)?;
        write_i32s(&ctx, bufs["cache_location"].0, &[0, 0])?;
        let init_pos: Vec<i32> = (0..PAGE_ROWS as i32).collect();
        write_i32s(&ctx, bufs["positions"].0, &init_pos)?;
        if !rope.is_empty() {
            upload_rope(&ctx, &rope, 0, &bufs)?;
        }
        println!(
            "INIT device={} | banks={} ({:.2} GiB) | load={:.2}s",
            ctx.platform().name,
            loader.bank_count,
            (loader.bank_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            t_load.elapsed().as_secs_f64()
        );

        let valid_ptr = bufs["valid_tokens"].0;
        let mi = iters.max(3);
        write_u32(&ctx, valid_ptr, PAGE_ROWS as u32)?;
        run_micro("pre_gdn (256)", &ctx, &gdn256, warmup, mi)?;
        for vt in [256u32, 1024, 2048, 4096] {
            write_u32(&ctx, valid_ptr, vt)?;
            run_micro(
                &format!("pre_gdn_4096 (vt={vt})"),
                &ctx,
                &gdn4096,
                warmup,
                mi,
            )?;
        }
        write_u32(&ctx, bufs["layer_index"].0, 3)?;
        write_u32(&ctx, valid_ptr, 256)?;
        run_micro("pre_qsa_1m (256)", &ctx, &qsa, warmup, mi)?;
        write_u32(&ctx, bufs["layer_index"].0, 0)?;
        for (lbl, k, vt) in [
            ("pre_moe_256 (vt=256)", &moe256, 256u32),
            ("pre_moe_1024 (vt=1024)", &moe1024, 1024),
            ("pre_moe_2048 (vt=2048)", &moe2048, 2048),
            ("pre_moe_4096 (vt=4096)", &moe4096, 4096),
            ("ple (256)", &ple, 256),
        ] {
            write_u32(&ctx, valid_ptr, vt)?;
            run_micro(lbl, &ctx, k, warmup, mi)?;
        }
        if only_micro {
            return Ok(());
        }

        let run_256 = gdn_mode == "both" || gdn_mode == "256";
        let run_4096 = gdn_mode == "both" || gdn_mode == "4096";
        for &chunk in &chunks {
            let (moe, moe_rows) = match chunk {
                256 | 512 => (&moe256, 256usize),
                1024 => (&moe1024, 1024),
                2048 => (&moe2048, 2048),
                _ => (&moe4096, 4096),
            };
            let mut cfgs = Vec::new();
            if run_256 {
                cfgs.push(("gdn256+qsa+moe", false, &gdn256, moe, moe_rows));
            }
            if run_4096 {
                cfgs.push(("gdn4096+qsa+moe", true, &gdn4096, moe, moe_rows));
                if chunk == 4096 {
                    cfgs.push(("gdn4096+2xmoe2k", true, &gdn4096, &moe2048, 2048));
                }
            }
            for (label, use_gdn4096, gdn, moe_k, rows) in cfgs {
                let cfg = SweepCfg {
                    label,
                    chunk,
                    use_gdn4096,
                    with_ple,
                    warmup,
                    iters,
                    gdn,
                    qsa: &qsa,
                    moe: moe_k,
                    moe_rows: rows,
                    ple: &ple,
                };
                run_sweep(&cfg, &ctx, &schedule, &bufs, &rope)?;
            }
        }
        Ok(())
    }
}

#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
mod imp {
    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        Err("rebuild on Linux with --features ax8860".into())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    imp::run()
}
