//! Lowering and bit-exact helpers for hoisted projection tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DimName, Graph, PathSeg};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Recipe, Settings, Step, lower};
use tessera_testkit::{Noise, weights_with};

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
        let d: Vec<_> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&g.dims, &|_| None))
                .collect();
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
        let d: Vec<_> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&g.dims, &|_| None))
                .collect();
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
        let bf = cuda_preset(arch, Pins::all(BF16_FORM), None);
        let mx = cuda_preset(arch, mxfp8_proj_pins(g), None);
        let pb = lower(g, 0, &sz(1), &bf).unwrap();
        assert_eq!(n_multi(&pb, "cuda_bf16_multi", 2), want_bf, "{arch}");
        for &(rule, count) in keep {
            assert_eq!(n_multi(&pb, rule, 1), count, "{arch} {rule}");
        }
        assert_eq!(
            n_multi(
                &lower(g, 0, &sz(1), &mx).unwrap(),
                "cuda_gemv_mxfp8_multi",
                2
            ),
            want_mx1,
            "{arch}"
        );
        if want_mx2 > 0 && arch == "sm_121" {
            assert_eq!(
                n_multi(
                    &lower(g, 0, &sz(2), &mx).unwrap(),
                    "cuda_mxfp8_decode_multi",
                    2
                ),
                want_mx2,
                "{arch}"
            );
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

/// Checks DFlash plain and rotated lowering across entries.
pub fn check_dflash_lower(plain: &Graph, rot: &Graph, sizes: &[(DimName, u64)]) {
    let tf = named("trellis_k4_pmcgx").expect("trellis_k4_pmcgx");
    let bf = cuda_preset("sm_121", Pins::all(BF16_FORM), None);
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(plain), None);
    let tr = cuda_preset("sm_121", trellis_rot_pins(rot, tf), None);
    assert_eq!(
        n_multi(&lower(plain, 0, sizes, &bf).unwrap(), "cuda_bf16_multi", 2),
        1
    );
    assert_eq!(
        n_multi(&lower(plain, 1, sizes, &bf).unwrap(), "cuda_bf16_multi", 3),
        1
    );
    assert_eq!(
        n_multi(
            &lower(plain, 1, sizes, &mx).unwrap(),
            "cuda_mxfp8_decode_multi",
            3
        ),
        1
    );
    for entry in [0, 1] {
        assert_eq!(
            n_multi(
                &lower(rot, entry, sizes, &tr).unwrap(),
                "cuda_trellis_multi",
                2
            ),
            2
        );
    }
}

/// Checks DFly multi-output lowering on BF16 and MXFP8.
pub fn check_dfly_lower(g: &Graph, sizes: &[(DimName, u64)]) {
    let bf = cuda_preset("sm_121", Pins::all(BF16_FORM), None);
    let mx = cuda_preset("sm_121", mxfp8_proj_pins(g), None);
    assert_eq!(
        n_multi(&lower(g, 0, sizes, &bf).unwrap(), "cuda_bf16_multi", 2),
        2
    );
    assert_eq!(
        n_multi(
            &lower(g, 0, sizes, &mx).unwrap(),
            "cuda_mxfp8_decode_multi",
            2
        ),
        2
    );
}

/// Checks Mistral5 GDP and SparseMqa grouping with `gdp_decay_beta`.
pub fn check_mistral5_lower(g: &Graph) {
    for fav in [None, Some("cuda_gdp_decay_beta")] {
        let p = lower(
            g,
            0,
            &sz(1),
            &cuda_preset("sm_121", Pins::all(BF16_FORM), fav),
        )
        .unwrap();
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
            let dev = cuda_preset("sm_121", Pins::all(BF16_FORM), fav);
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
        n_multi(
            &lower(g, 0, &sz(1), &mx).unwrap(),
            "cuda_gemv_mxfp8_multi",
            2
        ),
        want_mx
    );
    assert_eq!(
        n_multi(
            &lower(g, 0, &sz(2), &mx).unwrap(),
            "cuda_mxfp8_decode_multi",
            2
        ),
        want_mx
    );
}

/// Checks CPU interpreter outputs against exact `f32::to_bits` hashes.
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
        assert!(fs.iter().all(|v| v.is_finite()) && hash == *want, "{name}");
    }
}
