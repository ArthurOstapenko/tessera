//! Lowering and bit-exact helpers for hoisted projection tests.

use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
use tessera_graph::{DimName, Graph, PathSeg};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{
    Cache, Compute, Device, Pins, Plan, Platform, Recipe, Settings, Step, View, Wants, lower,
};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff, weights_with};

/// Exact hashes follow pre-2.41 glibc libm bits.
fn exact_bits() -> bool {
    cfg!(all(target_os = "linux", target_env = "gnu")) && 0.074_f32.tanh().to_bits() == 0x3d97_46a7
}

/// Device preset on `kind`/`arch` with optional favored rule.
fn preset(kind: &str, arch: &str, pins: Pins, favor: Option<&str>) -> Device {
    let recipe = Recipe {
        pins,
        compute: Compute::Bf16,
        favor: favor.map(str::to_owned),
        ..Recipe::default()
    };
    let plat = Platform::preset(kind, arch).expect("device preset");
    Device::guess(&Settings::default()).on(plat).with(&recipe)
}

fn cuda_preset(arch: &str, pins: Pins, favor: Option<&str>) -> Device {
    preset("cuda", arch, pins, favor)
}

/// The constant sizes of `w`'s axes.
fn dims(g: &Graph, w: &tessera_graph::Weight) -> Vec<Option<u64>> {
    let axes = w.ty.shape.0.iter();
    axes.map(|e| e.value(&g.dims, &|_| None)).collect()
}

/// MXFP8 pins for eligible 2D projections of `g`.
fn mxfp8_proj_pins(g: &Graph) -> Pins {
    let (mx, mut pins) = (named("mxfp8").expect("mxfp8"), Pins::all(BF16_FORM));
    let skip = [
        "embed", "head", "norm", "bias", "router", "a_log", "conv", "sinks", "scalar", "ape",
    ];
    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        if skip.iter().any(|k| dot.contains(k)) {
            continue;
        }
        let d = dims(g, w);
        if let [Some(n), Some(k)] = d.as_slice()
            && *n >= 16
            && n.is_multiple_of(16)
            && *k >= 256
            && k.is_multiple_of(256)
        {
            pins = pins.pin(&dot, mx);
        }
    }
    pins.kept(BF16_FORM)
}

/// Trellis pins with F32 gauge vectors for `g`.
fn trellis_rot_pins(g: &Graph, form: &'static dyn Load) -> Pins {
    let mut pins = Pins::all(BF16_FORM);
    for w in &g.weights {
        let dot = PathSeg::dotted(&w.path);
        if dot.ends_with(".suh") || dot.ends_with(".svh") {
            pins = pins.pin(&dot, F32_FORM);
            continue;
        }
        if !dot.ends_with(".w") {
            continue;
        }
        let d = dims(g, w);
        let ok = matches!(
            d.as_slice(),
            [Some(n), Some(k)] if n.is_multiple_of(128) && k.is_multiple_of(128)
        );
        pins = pins.pin(&dot, if ok { form } else { F32_FORM });
    }
    pins.kept(BF16_FORM)
}

fn n_multi(p: &Plan, rule: &str, min_o: usize) -> usize {
    p.steps
        .iter()
        .filter(|s| s.rule == rule && 1 + s.also.len() >= min_o)
        .count()
}

/// `n_multi` of `g`'s plan for `entry` on `dev`.
fn multi(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    dev: &Device,
    rule: &str,
    min_o: usize,
) -> usize {
    n_multi(&lower(g, entry, sizes, dev).unwrap(), rule, min_o)
}

/// A CUDA preset with every weight in BF16.
fn bf16_cuda(arch: &str, favor: Option<&str>) -> Device {
    cuda_preset(arch, Pins::all(BF16_FORM), favor)
}

fn n_kern(p: &Plan, kernel: &str) -> usize {
    p.steps.iter().filter(|s| s.kernel.name() == kernel).count()
}

fn sz(rows: u64) -> [(DimName, u64); 3] {
    [(Seqs, 1), (Rows, rows), (Context, 64)]
}

fn step_weights(g: &Graph, p: &Plan, step: &Step) -> Vec<String> {
    step.reads
        .iter()
        .filter_map(|r| {
            p.weights
                .iter()
                .find(|w| (w.slot.buffer, w.slot.offset) == (r.buffer, r.offset))
        })
        .map(|w| PathSeg::dotted(&g.weights[w.weight as usize].path))
        .collect()
}

/// Checks `gfx1151` M=8 narrow BF16 lowering for `suffix`.
pub fn check_rocm_narrow(g: &Graph, suffix: &str, want: usize) {
    let dev = preset("rocm", "gfx1151", Pins::all(BF16_FORM), None);
    let p = lower(g, 0, &sz(8), &dev).unwrap();
    let (mut narrow, mut sk) = (0, 0);
    for s in &p.steps {
        let ws = step_weights(g, &p, s);
        if ws.iter().any(|w| w.ends_with(suffix)) {
            match s.kernel.name() {
                "rocm_bf16_multi_narrow" => narrow += 1,
                "rocm_mm_bf16_sk" => sk += 1,
                other => panic!("{suffix}: unexpected {other}"),
            }
        }
    }
    assert_eq!((narrow, sk), (want, 0), "{suffix}");
}

/// Checks `gfx1201` M=8 BF16 dynamic KV pairs stay grouped.
pub fn check_rocm_pairs(g: &Graph, pairs: &[(&str, &str)]) {
    let dev = preset("rocm", "gfx1201", Pins::all(BF16_FORM), None);
    let p = lower(g, 0, &sz(8), &dev).unwrap();
    for &(a, b) in pairs {
        let mut grouped = 0;
        for s in &p.steps {
            let ws = step_weights(g, &p, s);
            let Some(wa) = ws.iter().find(|w| w.ends_with(a)) else {
                continue;
            };
            let wb = format!("{}{b}", wa.strip_suffix(a).unwrap());
            assert_eq!(s.kernel.name(), "rocm_bf16_multi", "{wa} split: {ws:?}");
            assert!(ws.contains(&wb), "{wa} missing {wb}: {ws:?}");
            grouped += 1;
        }
        assert!(grouped >= 1, "{a}/{b}: missing dynamic pair");
    }
}

/// Checks BF16 and MXFP8 multi-output counts on `arches`.
pub fn check_bf16_mxfp8(g: &Graph, arches: &[&str], want: [usize; 3], keep: &[(&str, usize)]) {
    let [want_bf, want_mx1, want_mx2] = want;
    for &arch in arches {
        let bf = bf16_cuda(arch, None);
        let mx = cuda_preset(arch, mxfp8_proj_pins(g), None);
        let pb = lower(g, 0, &sz(1), &bf).unwrap();
        assert_eq!(n_multi(&pb, "cuda_bf16_multi", 2), want_bf, "{arch}");
        for &(rule, count) in keep {
            assert_eq!(n_multi(&pb, rule, 1), count, "{arch} {rule}");
        }
        let mx1 = multi(g, 0, &sz(1), &mx, "cuda_gemv_mxfp8_multi", 2);
        assert_eq!(mx1, want_mx1, "{arch}");
        if want_mx2 > 0 && arch == "sm_121" {
            let mx2 = multi(g, 0, &sz(2), &mx, "cuda_mxfp8_decode_multi", 2);
            assert_eq!(mx2, want_mx2, "{arch}");
        }
    }
}

/// Checks Trellis decode multi-output and prefill GeGLU counts.
pub fn check_trellis_geglu(g: &Graph, want_m1: usize, want_geglu: usize) {
    let tf = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx");
    let tr = cuda_preset("sm_121", trellis_rot_pins(g, tf), None);
    let p1 = lower(g, 0, &sz(1), &tr).unwrap();
    let p64 = lower(g, 0, &sz(64), &tr).unwrap();
    assert_eq!(n_multi(&p1, "cuda_trellis_multi", 2), want_m1);
    assert_eq!(n_kern(&p64, "trellis_prep_geglu_mx8"), want_geglu);
}

fn assert_entry1_scatter(
    g: &Graph,
    sizes: &[(DimName, u64)],
    dev: &Device,
    rope_layers: usize,
    no_rope_layers: usize,
    tag: &str,
) {
    let fused = lower(g, 1, sizes, dev).unwrap();
    let unfused_dev = dev
        .clone()
        .without("qkv_rope_scatter")
        .without("rms_rope_scatter")
        .without("qkv_norm_scatter")
        .without("rms_scatter");
    let unfused = lower(g, 1, sizes, &unfused_dev).unwrap();
    let total = rope_layers + no_rope_layers;
    assert_eq!(n_kern(&fused, "qkv_rope_scatter"), rope_layers, "{tag}");
    assert_eq!(n_kern(&fused, "qkv_norm_scatter"), no_rope_layers, "{tag}");
    assert_eq!(n_multi(&fused, "kv_norm_scatter", 1), total, "{tag}");
    let norm_rope = fused
        .steps
        .iter()
        .filter(|s| s.kernel.name().contains("norm_rope"))
        .count();
    let appends = fused.steps.iter().filter(|s| s.rule == "append").count();
    assert_eq!((norm_rope, appends), (0, 0), "{tag}");
    assert!(
        unfused.steps.len() >= fused.steps.len() + 3 * total,
        "{tag}: fused={} unfused={}",
        fused.steps.len(),
        unfused.steps.len()
    );
}

/// Checks DFlash plain and rotated lowering across entries.
pub fn check_dflash_lower(plain: &Graph, rot: &Graph, sizes: &[(DimName, u64)]) {
    let tf = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx");
    let bf = bf16_cuda("sm_121", None);
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(plain), None);
    let tr = cuda_preset("sm_121", trellis_rot_pins(rot, tf), None);
    assert_eq!(multi(plain, 0, sizes, &bf, "cuda_bf16_multi", 2), 1);
    assert_eq!(multi(plain, 1, sizes, &bf, "cuda_bf16_multi", 3), 1);
    assert_entry1_scatter(plain, sizes, &bf, 1, 0, "dflash_bf16");
    assert_eq!(multi(plain, 1, sizes, &mx, "cuda_mxfp8_decode_multi", 3), 1);
    assert_entry1_scatter(plain, sizes, &mx, 1, 0, "dflash_mxfp8");
    for entry in [0, 1] {
        assert_eq!(multi(rot, entry, sizes, &tr, "cuda_trellis_multi", 2), 2);
    }
    assert_entry1_scatter(rot, sizes, &tr, 1, 0, "dflash_trellis");
}

/// Checks DFlash Entry 1 scatter fusion across backends and entries.
pub fn check_dflash_entry1(
    g: &Graph,
    sizes: &[(DimName, u64)],
    rope_layers: usize,
    no_rope_layers: usize,
    check_entries: bool,
) {
    let bf = Pins::all(BF16_FORM);
    let f32_act = Pins::all(BF16_FORM).activations(F32_FORM);
    let devs = [
        ("sm_121/bf16", cuda_preset("sm_121", bf.clone(), None)),
        (
            "sm_121/f32act",
            cuda_preset("sm_121", f32_act.clone(), None),
        ),
        ("sm_120/bf16", cuda_preset("sm_120", bf.clone(), None)),
        ("gfx1151/bf16", preset("rocm", "gfx1151", bf.clone(), None)),
        ("gfx1151/f32act", preset("rocm", "gfx1151", f32_act, None)),
        (
            "metal/bf16",
            preset("metal", "applegpu_g15s", bf.clone(), None),
        ),
        ("cpu/f32", Device::default()),
    ];
    for (tag, dev) in &devs {
        assert_entry1_scatter(g, sizes, dev, rope_layers, no_rope_layers, tag);
    }
    if check_entries {
        let total = rope_layers + no_rope_layers;
        for (kind, arch) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
            let dev = preset(kind, arch, bf.clone(), None);
            let p0 = lower(g, 0, sizes, &dev).unwrap();
            assert_eq!(n_multi(&p0, "kv_norm_scatter", 1), total, "{arch}/e0");
            let mut cache = Cache::default();
            let (p2, _) = cache.wanting(g, 2, Wants::NONE, sizes, &[], &dev).unwrap();
            assert_eq!(n_multi(p2, "kv_norm_scatter", 1), total, "{arch}/e2");
        }
    }
}

/// Checks TP=2 DFlash Entry 1 scatter fusion on rank zero.
pub fn check_dflash_tp2(g: &Graph, sizes: &[(DimName, u64)], rope_layers: usize) {
    let dev = bf16_cuda("sm_121", None)
        .zoned(crate::pair())
        .ranked(vec![0, 1])
        .as_rank(0);
    assert_entry1_scatter(g, sizes, &dev, rope_layers, 0, "sm_121/tp2");
}

/// Checks Entry 1 interpreter hash and fused CPU execution parity.
pub fn check_entry1_parity(
    g: &Graph,
    (block, tw, picks, noncausal, host_embed): (usize, usize, usize, bool, bool),
    want: (u64, u64),
) {
    let (total, ctx_rows) = (picks * block, 4 * picks);
    let taps: Vec<f32> = (0..ctx_rows * tw)
        .map(|i| (i as f32 * 0.03).sin())
        .collect();
    let (mut toks0, mut bp0, mut bs0) = (Vec::new(), Vec::new(), Vec::new());
    let (mut kp0, mut ks0) = (Vec::new(), Vec::new());
    for pk in 0..picks {
        kp0.extend(0..4u32);
        ks0.extend(std::iter::repeat_n(pk as u32, 4));
        toks0.extend([5 + pk as u32, 31, 31, 31]);
        bp0.extend(4..4 + block as u32);
        bs0.extend(std::iter::repeat_n(pk as u32, block));
    }
    let att_of = |pos: &[u32]| {
        if noncausal {
            let hi = pos.iter().copied().max().unwrap_or(0);
            let mask = 1u32.checked_shl(hi + 1).map_or(u32::MAX, |m| m - 1);
            Tensor::u32(vec![total, 3], [0u32, mask, 0].repeat(total))
        } else {
            Tensor::u32(vec![total], pos.to_vec())
        }
    };
    kp0.extend_from_slice(&bp0);
    ks0.extend_from_slice(&bs0);
    let mut f0 = vec![
        Tensor::u32(vec![total], toks0),
        Tensor::u32(vec![total], bp0.clone()),
        Tensor::u32(vec![total], bs0),
        att_of(&bp0),
        Tensor::f32(vec![ctx_rows, tw], taps),
        Tensor::u32(vec![ctx_rows + total], kp0),
        Tensor::u32(vec![ctx_rows + total], ks0),
    ];
    let (mut toks1, mut pos1, mut slots1) = (Vec::new(), Vec::new(), Vec::new());
    for pk in 0..picks {
        toks1.extend([7 + pk as u32, 31, 31, 31]);
        pos1.extend(8..8 + block as u32);
        slots1.extend(std::iter::repeat_n(pk as u32, block));
    }
    let mut f1 = vec![
        Tensor::u32(vec![total], toks1),
        Tensor::u32(vec![total], pos1.clone()),
        Tensor::u32(vec![total], slots1.clone()),
        att_of(&pos1),
        Tensor::u32(vec![total], pos1),
        Tensor::u32(vec![total], slots1),
    ];
    if host_embed {
        f0.push(Tensor::f32(vec![total, 16], vec![0.1; total * 16]));
        f1.push(Tensor::f32(vec![total, 16], vec![0.2; total * 16]));
    }
    let hash_bytes = |ts: &[Tensor]| -> u64 {
        ts.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, t| {
            t.bytes().iter().fold(h, |acc, &b| {
                (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            })
        })
    };
    let ws = weights_with(g, &mut Noise(0xD1A5), |_| (0.0, 0.08));
    let mut st = Store::default();
    let o0 = run_kept(g, &ws, &mut st, 0, &f0).unwrap();
    let o1 = run_kept(g, &ws, &mut st, 1, &f1).unwrap();
    if exact_bits() {
        assert_eq!((hash_bytes(&o0), hash_bytes(&o1)), want);
    }

    let s0 = [
        (Seqs, picks as u64),
        (Rows, ctx_rows as u64),
        (Context, 32),
        (Picks, picks as u64),
    ];
    let s1 = [(Seqs, picks as u64), (Context, 32), (Picks, picks as u64)];
    let settings = Settings::default();
    let dev = Device::guess(&settings).with_compute(Compute::Exact);
    let p0 = lower(g, 0, &s0, &dev).unwrap();
    let p1 = lower(g, 1, &s1, &dev).unwrap();
    assert!(
        p1.steps
            .iter()
            .any(|s| s.kernel.name() == "qkv_rope_scatter")
    );
    let mut runner = open(p0, &settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let v0: Vec<View> = f0.iter().map(Tensor::view).collect();
    let _ = runner.run(&v0).unwrap();
    runner.replan(&p1).unwrap();
    let v1: Vec<View> = f1.iter().map(Tensor::view).collect();
    let got1 = runner.run(&v1).unwrap();
    assert_eq!(got1[0].bytes(), o1[0].bytes());
    let off = max_abs_diff(got1[1].floats().unwrap(), o1[1].floats().unwrap());
    assert!(off < 1e-8, "entry1 fused CPU off={off:e}");
}

/// Checks DFly multi-output lowering on BF16 and MXFP8.
pub fn check_dfly_lower(g: &Graph, sizes: &[(DimName, u64)]) {
    let bf = bf16_cuda("sm_121", None);
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(g), None);
    assert_eq!(multi(g, 0, sizes, &bf, "cuda_bf16_multi", 2), 2);
    assert_eq!(multi(g, 0, sizes, &mx, "cuda_mxfp8_decode_multi", 2), 2);
}

/// Checks Mistral5 GDP and SparseMqa grouping with `gdp_decay_beta`.
pub fn check_mistral5_lower(g: &Graph) {
    for fav in [None, Some("cuda_gdp_decay_beta")] {
        let p = lower(g, 0, &sz(1), &bf16_cuda("sm_121", fav)).unwrap();
        assert_eq!(n_multi(&p, "cuda_bf16_multi", 4), 2);
        assert_eq!(n_multi(&p, "cuda_gdp_decay_beta", 1), 1);
        assert_eq!(n_multi(&p, "cuda_ssm_gate_norm", 1), 1);
    }
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(g), None);
    let pm = lower(g, 0, &sz(1), &mx).unwrap();
    assert_eq!(n_multi(&pm, "cuda_gemv_mxfp8_multi", 3), 2);
    assert_eq!(n_multi(&pm, "cuda_gdp_decay_beta", 1), 1);
}

/// Checks KDA gates, `norm_gate_cuda`, and multi-output across rows.
pub fn check_kda_multi(g: &Graph, kda_layers: usize, want_bf4: usize, want_mx: usize) {
    for m in [1u64, 2, 4, 8, 16, 32] {
        for fav in [None, Some("cuda_kda_ab"), Some("norm_gate_cuda")] {
            let dev = bf16_cuda("sm_121", fav);
            let p = lower(g, 0, &sz(m), &dev).unwrap();
            assert_eq!(n_multi(&p, "norm_gate_cuda", 1), kda_layers);
            assert_eq!(n_kern(&p, "cuda_kda_decay"), kda_layers);
            if m <= 16 {
                assert_eq!(n_kern(&p, "cuda_kda_bfa"), kda_layers);
            }
            if m <= 8 && fav.is_none() {
                assert_eq!(n_multi(&p, "cuda_bf16_multi", 4), want_bf4);
            }
        }
    }
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(g), None);
    assert_eq!(
        multi(g, 0, &sz(1), &mx, "cuda_gemv_mxfp8_multi", 2),
        want_mx
    );
    assert_eq!(
        multi(g, 0, &sz(2), &mx, "cuda_mxfp8_decode_multi", 2),
        want_mx
    );
}

/// Checks CPU interpreter outputs against exact `f32::to_bits` hashes on glibc.
pub fn assert_bit_exact(cases: &[(&str, Graph, u64)]) {
    let u = |v: Vec<u32>| Tensor::u32(vec![1, v.len()], v);
    let inp = [u(vec![1, 3, 2, 5]), u(vec![0, 1, 2, 3])];
    for (name, g, want) in cases {
        let ws = weights_with(g, &mut Noise(0x5EED), |_| (0.0, 0.08));
        let out = if g.entries[0].inputs.len() == 2 {
            run(g, &ws, 0, &inp).unwrap()
        } else {
            let ple = Tensor::f32(vec![1, 4, 32], vec![0.1; 128]);
            run(g, &ws, 0, &[inp[0].clone(), inp[1].clone(), ple]).unwrap()
        };
        let fs = out[0].floats().unwrap();
        let hash = fs.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
            (h ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3)
        });
        assert!(fs.iter().all(|v| v.is_finite()), "{name}: not finite");
        assert!(!exact_bits() || hash == *want, "{name}");
    }
}

/// Verifies Flash TP=2 SP BF16 indexer score lowering.
pub fn check_indexer_bf16(sh: &Graph, ow: &Graph) {
    use tessera_lower::{Backend::Cuda, Cluster, Source, ZoneKind::Gpu, form::FP8_FORM};

    let pins = Pins::all(BF16_FORM).kept(FP8_FORM);
    let tune = |mut d: Device, k: &str| {
        d.knobs.parse(k).unwrap();
        d
    };
    let mk = |a| {
        let d = cuda_preset(a, pins.clone(), None);
        d.zoned(Cluster::mesh(2, Gpu)).ranked(vec![0, 1]).as_rank(0)
    };
    let (dev, sm120) = (mk("sm_121"), mk("sm_120"));
    assert!(
        dev.knobs
            .clone()
            .parse("fast_indexer:bf16_scores=2")
            .is_err()
    );
    let low = |g, r, d: &Device| {
        let sz = [(Seqs, 1), (Rows, r), (Context, 131_072)];
        Cache::default()
            .upto(g, 0, &sz, &[Context], d)
            .unwrap()
            .0
            .clone()
    };
    let src = |s: &Step| match s.kernel.source() {
        Source::Fixed { text, .. } => text[Cuda],
        Source::Made(_) => "",
    };
    let all_f = |p: &Plan, r, wr, f| {
        p.steps.iter().all(|s| {
            let sl = if wr { s.write } else { s.reads[0] };
            s.rule != r || sl.form.name() == f
        })
    };
    let chk = |p: &Plan, bf, tk: &str| {
        let (wf, mut n, mut bytes) = (if bf { "bf16" } else { "f32" }, (0, 0), 0);
        for s in &p.steps {
            if s.rule == "fast_indexer" {
                n.0 += 1;
                bytes = s.write.form.bytes(s.write.len);
                let t = src(s);
                assert_eq!(
                    (s.write.form.name(), t.contains("#define Y_BF16 1")),
                    (wf, bf)
                );
                assert!(t.contains("#define IDX_SKIP_TAIL 1"));
            } else if s.rule == "fast_top_k" {
                n.1 += 1;
                assert_eq!(
                    (s.reads[0].form.name(), s.kernel.source().entry()),
                    (wf, tk)
                );
                assert_eq!(src(s).contains("#define TOPK_BF16 1"), bf);
            }
        }
        assert_eq!(n, (12, 12));
        bytes
    };
    for (g, r) in [(sh, 1), (ow, 16)] {
        let p = low(g, r, &dev);
        assert!(all_f(&p, "fast_indexer", true, "f32") && all_f(&p, "fast_top_k", false, "f32"));
    }
    let pf = low(ow, 2048, &dev);
    let q8 = pf
        .steps
        .iter()
        .filter(|s| s.kernel.source().entry() == "tessera_indexer_qt8_mx8");
    assert_eq!(q8.count(), 12);
    let b_on = chk(&pf, true, "tessera_topk_bf16_row_full");
    let off = tune(dev.clone(), "fast_indexer:bf16_scores=0");
    let b_off = chk(&low(ow, 2048, &off), false, "tessera_topk_row_full");
    assert_eq!((b_on, b_on * 2), (2048 * 131_072 * 2, b_off));
    chk(&low(ow, 2048, &sm120), false, "tessera_topk_row");
    let s_on = tune(sm120, "fast_indexer:bf16_scores=1");
    chk(&low(ow, 2048, &s_on), true, "tessera_topk_bf16_row");
    let no_tk = tune(dev.clone(), "fast_top_k:min_width=262144");
    assert!(all_f(&low(ow, 2048, &no_tk), "fast_indexer", true, "f32"));
    assert!(all_f(
        &low(ow, 2048, &dev.without("fast_indexer")),
        "fast_top_k",
        false,
        "f32"
    ));
}
