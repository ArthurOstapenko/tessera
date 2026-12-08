//! Selection and CUDA parity tests for decode trellis MoE.

mod common;

use common::{
    CancelFix, MoeSpec, entries, fill_f32, live_cuda, moe_graph, moe_pins, pack_cycled, scope_node,
    scoped_recipe, sm120,
};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, NodeId, Op, Order};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Platform, Shape, Source, Weight, explain, lower};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn sm120_platform() -> Platform {
    sm120("NVIDIA sm_120", 170, 1792e9)
}

fn dev_on(p: &Platform, c: Compute, f: &str, bf: bool) -> Device {
    Device::default()
        .on(p.clone())
        .with_compute(c)
        .pinned(moe_pins(f, bf))
}

fn rand_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    fill_f32(shape, 0.5, rng)
}

fn cfg(dims: [usize; 4], signs: [bool; 2], softcap: Option<f32>, bf16: bool) -> MoeSpec {
    MoeSpec {
        experts: dims[0],
        top_k: dims[1],
        hidden: dims[2],
        ffn: dims[3],
        out_dim: dims[2],
        signs_in: signs[0],
        signs_out: signs[1],
        softcap,
        clamp: None,
        bf16_io: bf16,
        bf16_w: bf16,
        mix_axis: Some(1),
        axis_shapes: false,
    }
}

fn decode_moe_graph(spec: MoeSpec) -> Graph {
    moe_graph(spec, None)
}

fn plan_entries(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    entries(plan, |rule| rule == "picked_trellis_decode")
}

struct MoeWeights {
    form: &'static dyn tessera_lower::form::Load,
    packed: [Vec<u8>; 3],
    scales: [Tensor; 6],
    signs_out: Option<Tensor>,
    signs_in: Option<Tensor>,
}

impl MoeWeights {
    fn make(cfg: MoeSpec, fname: &str, side: u32, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts, cfg.hidden, cfg.ffn);
        Self {
            form: named(fname).unwrap(),
            packed: [
                pack_cycled([e, h, f], fname, side, rng),
                pack_cycled([e, h, f], fname, side, rng),
                pack_cycled([e, f, h], fname, side, rng),
            ],
            scales: [h, f, h, f, f, h].map(|d| rand_f32(vec![e, d], rng)),
            signs_out: cfg.signs_out.then(|| rand_f32(vec![h], rng)),
            signs_in: cfg.signs_in.then(|| rand_f32(vec![h], rng)),
        }
    }

    fn ref_tensors(&self, cfg: MoeSpec) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts, cfg.hidden, cfg.ffn);
        let mut out = Vec::with_capacity(11);
        for (i, sh) in [[e, f, h], [e, f, h], [e, h, f]].into_iter().enumerate() {
            out.push(Tensor::f32(
                sh.into(),
                self.form.unpack_all(&self.packed[i]),
            ));
            out.extend([self.scales[i * 2].clone(), self.scales[i * 2 + 1].clone()]);
        }
        out.extend(self.signs_out.iter().chain(&self.signs_in).cloned());
        out
    }

    fn load_into(&self, runner: &mut dyn tessera_run::Run) {
        for i in 0..3 {
            let w = Weight::Packed(self.form, self.packed[i].clone());
            runner.load_weight((i * 3) as u32, &w).unwrap();
            for j in 0..2 {
                runner
                    .load((i * 3 + 1 + j) as u32, self.scales[i * 2 + j].view())
                    .unwrap();
            }
        }
        for (i, t) in self.signs_out.iter().chain(&self.signs_in).enumerate() {
            runner.load(9 + i as u32, t.view()).unwrap();
        }
    }
}

#[test]
fn decode_moe_selection() {
    let cuda = sm120_platform();
    let g = decode_moe_graph(cfg([512, 10, 2560, 512], [true, true], None, false));
    let mk_dev = |c, f, bf| dev_on(&cuda, c, f, bf);
    let dev = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", false);
    let k3_u = ["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"];
    let k3_g = ["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"];

    // Ungrouped rows=1: fused signs_in, fixed-order mix.
    let p1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(plan_entries(&p1), k3_u);
    assert_eq!(p1.steps.len(), 3);
    assert_eq!(p1.steps[2].kernel.name(), "mix");
    assert_ne!(p1.order(), Order::Any);
    assert!(!explain(&g, 0, &[(Rows, 1)], &dev).unwrap().has_fallbacks());

    // Ungrouped for rows=2..3, grouped for rows=4..8.
    for (m, want) in [
        (2u64, &k3_u[..]),
        (3, &k3_u[..]),
        (4, &k3_g[..]),
        (5, &k3_g[..]),
        (8, &k3_g[..]),
    ] {
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(
            (plan_entries(&p), p.steps.len()),
            (want.to_vec(), want.len() + 1),
            "m={m}"
        );
    }
    assert!(plan_entries(&lower(&g, 0, &[(Rows, 9)], &dev).unwrap()).is_empty());

    let mut d121 = dev.clone();
    d121.platform.arch = "sm_121".into();
    for (m, want) in [(1u64, &k3_u[..]), (2, &k3_g[..]), (3, &k3_g[..])] {
        assert_eq!(
            plan_entries(&lower(&g, 0, &[(Rows, m)], &d121).unwrap()),
            want
        );
    }

    // BF16 outputs come from the mix, with no cast.
    let dev_bf = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", true);
    let p_bf = lower(&g, 0, &[(Rows, 1)], &dev_bf).unwrap();
    assert_eq!((plan_entries(&p_bf), p_bf.steps.len()), (k3_u.to_vec(), 3));
    let picks = p_bf.steps[1].write;
    assert_eq!(picks.form.bytes(picks.len), 2 * 10 * 2560);

    // Exact compute declines fusion for all forms.
    for fname in ["trellis_k3_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let dev_ex = mk_dev(Compute::Exact, fname, false);
        assert!(plan_entries(&lower(&g, 0, &[(Rows, 1)], &dev_ex).unwrap()).is_empty());
    }

    // Scoped Exact on any single matmul declines fusion.
    let scoped_dev = |c| {
        Device::default()
            .on(cuda.clone())
            .with(&scoped_recipe(moe_pins("trellis_k3_pmcgx", false), c))
    };
    let (dev_sc_bf, dev_sc_ex) = (scoped_dev(Compute::Bf16), scoped_dev(Compute::Exact));
    let matmuls: Vec<usize> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (n.op == Op::Matmul).then_some(i))
        .collect();
    assert_eq!(matmuls.len(), 3);
    for (proj, &mm_idx) in ["up", "gate", "down"].iter().zip(&matmuls) {
        let mut g_sc = g.clone();
        scope_node(&mut g_sc, NodeId(mm_idx as u32));
        assert_eq!(
            plan_entries(&lower(&g_sc, 0, &[(Rows, 1)], &dev_sc_bf).unwrap()),
            k3_u,
            "scoped bf16 {proj}"
        );
        assert!(
            plan_entries(&lower(&g_sc, 0, &[(Rows, 1)], &dev_sc_ex).unwrap()).is_empty(),
            "scoped exact {proj}"
        );
    }

    let mut s_cl = cfg([512, 16, 1024, 1536], [true, true], None, true);
    s_cl.clamp = Some(7.0);
    let d_k4 = mk_dev(Compute::Bf16, "trellis_k4_pmcgx", false);
    assert_eq!(
        plan_entries(&lower(&decode_moe_graph(s_cl), 0, &[(Rows, 1)], &d_k4).unwrap()),
        ["dec_fc1_k4_pmcgx_v3", "dec_down_s_k4_pmcgx_v3"]
    );

    // Codebook dispatch variants.
    for (fname, tag) in [
        ("trellis_k4_pmcgx", "k4_pmcgx"),
        ("trellis_mix_pmcgx", "pmcgx"),
        ("trellis_k3_mul1", "k3_mul1"),
        ("trellis_k4_mul1", "k4_mul1"),
        ("trellis_k1p5_pmul1x_f16", "k1p5_pmul1x_f16"),
        ("trellis_k4p5_pmul1x_f16", "k4p5_pmul1x_f16"),
        ("trellis_k2p5_pmcgx", "k2_gen"),
        ("trellis_k2p5_pmul1x_f16", "k2_gen"),
        ("trellis_k4_pmul1x", "k4_pmul1x"),
        ("trellis_mix_pmul1x", "pmul1x"),
    ] {
        let d = mk_dev(Compute::Bf16, fname, false);
        assert_eq!(
            plan_entries(&lower(&g, 0, &[(Rows, 1)], &d).unwrap()),
            [format!("dec_fc1_{tag}_v3"), format!("dec_down_s_{tag}_v3")]
        );
    }

    // Specialized k1p5_pmul1x_f16 smem, mixed FC1, independent down, and Kimi shapes.
    let k2p5 = named("trellis_k2p5_pmul1x_f16").unwrap();
    let smem_of = |p: &tessera_lower::Plan, e: &str| {
        p.steps.iter().find_map(|s| {
            matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e)
                .then(|| s.kernel.needs().group_bytes)
        })
    };
    let (e_f, e_d) = (
        "dec_fc1_k1p5_pmul1x_f16_v3",
        "dec_down_s_k1p5_pmul1x_f16_v3",
    );
    let p_k15 = || moe_pins("trellis_k1p5_pmul1x_f16", false);
    for (pins, want, smems) in [
        (p_k15(), [e_f, e_d], [14_384, 10_272]),
        (
            p_k15().pin("w", named("trellis_k4p5_pmul1x_f16").unwrap()),
            ["dec_fc1_k4p5_gen_v3", e_d],
            [26_672, 10_272],
        ),
        (
            p_k15().pin("w", k2p5),
            ["dec_fc1_k2_gen_v3", e_d],
            [24_624, 10_272],
        ),
        (
            p_k15().pin("w.down", k2p5),
            [e_f, "dec_down_s_k2_gen_v3"],
            [14_384, 20_512],
        ),
    ] {
        let d = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        let p = lower(&g, 0, &[(Rows, 1)], &d).unwrap();
        assert_eq!(
            (
                plan_entries(&p),
                [smem_of(&p, want[0]), smem_of(&p, want[1])]
            ),
            (want.to_vec(), smems.map(Some))
        );
    }
    let mut gb10 = sm120("NVIDIA GB10", 48, 273e9);
    gb10.arch = "sm_121".into();
    let d_kimi = dev_on(&gb10, Compute::Bf16, "trellis_k1p5_pmul1x_f16", true);
    for (dims, m) in [
        ([149, 16, 7168, 2048], 1u64),
        ([150, 16, 2048, 7168], 8),
        ([149, 16, 3584, 3072], 1),
    ] {
        let p = lower(
            &decode_moe_graph(cfg(dims, [true, true], Some(4.0), true)),
            0,
            &[(Rows, m)],
            &d_kimi,
        )
        .unwrap();
        let es = plan_entries(&p);
        assert!(es.contains(&e_f) && es.contains(&e_d));
        let fc1 = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_dec_fc1")
            .unwrap();
        let blk = dims[2] / 128;
        let sk = blk.div_ceil(blk.div_ceil(8));
        assert!(
            matches!(fc1.kernel.launches(fc1)[0].shape, Shape::Grid { across, .. } if across == (dims[3] / 128) * 2 * sk)
        );
    }
}

#[test]
fn decode_moe_knobs() {
    let cuda = sm120_platform();
    let g = decode_moe_graph(cfg([512, 10, 2560, 512], [true, true], None, false));
    let dev_knobs = |specs: &[(&str, u64)]| {
        let mut dev = dev_on(&cuda, Compute::Bf16, "trellis_k3_pmcgx", false);
        for &(k, v) in specs {
            dev.knobs.set(k, v).unwrap();
        }
        dev
    };

    let s_u = &["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"][..];
    let s_g = &["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"][..];
    let d_u = &["dec_fc1_k3_pmcgx_v3", "dec_down_d_k3_pmcgx_v3"][..];
    let d_g = &["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_d_k3_pmcgx_v3"][..];
    for (spec, m, want) in [
        (("picked_trellis_decode:max_rows", 4), 4u64, s_g),
        (("picked_trellis_decode:max_rows", 4), 5, &[][..]),
        (("picked_trellis_decode:max_rows", 12), 12, s_g),
        (("picked_trellis_decode:group_min_rows", 2), 2, s_g),
        (("picked_trellis_decode:group_min_rows", 9), 8, s_u),
        (("picked_trellis_decode:dual_ob_min_rows", 1), 1, d_u),
        (("picked_trellis_decode:dual_ob_min_rows", 2), 2, d_u),
        (("picked_trellis_decode:dual_ob_min_rows", 2), 4, d_g),
        (("picked_trellis_decode:compact_one", 0), 4, s_g),
        (("picked_trellis_decode:compact_one", 1), 4, s_g),
    ] {
        assert_eq!(
            plan_entries(&lower(&g, 0, &[(Rows, m)], &dev_knobs(&[spec])).unwrap()),
            want
        );
    }

    // Atomic mix adds in the down kernel, no Mean.
    let atomic = lower(
        &g,
        0,
        &[(Rows, 1)],
        &dev_knobs(&[("picked_trellis_decode:atomic_mix", 1)]),
    );
    let atomic = atomic.unwrap();
    assert_eq!(plan_entries(&atomic), s_u);
    assert_eq!(atomic.steps.len(), 2);
    assert_eq!(atomic.steps[1].kernel.order(), Order::Any);

    let dev = dev_knobs(&[
        ("picked_trellis_decode:chunk", 2),
        ("picked_trellis_decode:compact_chunk", 6),
        ("picked_trellis_decode:fc1_k3_min_blocks", 2),
        ("picked_trellis_decode:k3_min_blocks", 3),
    ]);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let text_of = |p: &tessera_lower::Plan, want: &str| {
        let step = p
            .steps
            .iter()
            .find(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want));
        match step.map(|s| s.kernel.source()) {
            Some(Source::Fixed { text, .. }) => text.0.concat(),
            _ => panic!("{want} missing"),
        }
    };
    let (fc1, down) = (text_of(&plan, s_u[0]), text_of(&plan, s_u[1]));
    assert!(fc1.contains("FC1_K3_BLK 2\n#define DEC_CHUNK 2\n#define DEC_COMPACT_CHUNK 6"));
    assert!(down.contains("K3_BLK 3") && !(down.contains("CHUNK 2") || down.contains("CHUNK 6")));

    // Specialized k1p5_pmul1x_f16 prunes defines and routes block knobs.
    let mut d15 = dev;
    d15.pins = moe_pins("trellis_k1p5_pmul1x_f16", false);
    d15.knobs
        .set("picked_trellis_decode:dual_ob_min_rows", 1)
        .unwrap();
    let p15 = lower(&g, 0, &[(Rows, 1)], &d15).unwrap();
    let e15 = [
        "dec_fc1_k1p5_pmul1x_f16_v3",
        "dec_down_d_k1p5_pmul1x_f16_v3",
    ];
    assert_eq!(plan_entries(&p15), e15);
    for (entry, blk_def) in [
        (e15[0], "#define DEC_FC1_K3_BLK 2"),
        (e15[1], "#define DEC_K3_BLK 3"),
    ] {
        let src = text_of(&p15, entry);
        assert!(src.contains("#define DEC_ONLY_BOOK 3") && src.contains("#define DEC_ONLY_K2 3"));
        assert!(
            !src.contains("#define DEC_ONLY_K2_GEN")
                && !src.contains("#define DEC_ONLY_K ")
                && src.contains(blk_def)
        );
    }
}

#[test]
fn decode_moe_cuda_parity() {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xDEC0_DE42);
    let spec = |ffn, signs, softcap, clamp, bf| MoeSpec {
        clamp,
        ..cfg([16, 4, 256, ffn], signs, softcap, bf)
    };
    // Flags: 1=sin, 2=sout, 4=softcap, 8=clamp, 16=bf16, 32=side2.
    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("k3_pmcgx", 512, 3, &[1, 2, 4, 8]),
        ("k3_pmcgx", 512, 19, &[1, 4, 8]),
        ("k4_pmcgx", 256, 4, &[1, 5]),
        ("k4_pmcgx", 256, 25, &[1, 4]),
        ("mix_pmcgx", 256, 35, &[1, 6]),
        ("k3_mul1", 256, 1, &[1, 4]),
        ("k1p5_pmul1x_f16", 512, 7, &[1, 2, 4, 8]),
        ("k1p5_pmul1x_f16", 256, 55, &[1, 2, 4, 8]),
        ("k2p5_pmul1x_f16", 256, 3, &[1, 6]),
        ("k4p5_pmul1x_f16", 256, 3, &[1, 4, 8]),
        ("k3_pmul1x", 512, 3, &[1, 4]),
        ("k2_pmul1x", 256, 17, &[1, 8]),
        ("mix_pmul1x", 256, 35, &[1, 6]),
        ("k1p5_pmul1x", 256, 3, &[1, 6]),
    ];

    for &(tag, ffn, bits, row_list) in cases {
        let fname = format!("trellis_{tag}");
        let bf16 = (bits & 16) != 0;
        let side = if (bits & 32) != 0 { 2 } else { 1 };
        let soft = ((bits & 4) != 0).then_some(if tag == "k1p5_pmul1x_f16" { 4.0 } else { 7.0 });
        let clamp = ((bits & 8) != 0).then_some(7.0);
        let cfg = spec(ffn, [(bits & 1) != 0, (bits & 2) != 0], soft, clamp, bf16);
        let label = format!("{tag}_{bits}");
        let fname = fname.as_str();
        let g = decode_moe_graph(cfg);
        let (e, tk, h) = (cfg.experts, cfg.top_k, cfg.hidden);
        let weights = MoeWeights::make(cfg, fname, side, &mut rng);
        let ref_w = weights.ref_tensors(cfg);
        let dev = dev_on(&platform, Compute::Bf16, fname, bf16);

        for &m in row_list {
            let x = rand_f32(vec![m, h], &mut rng);
            let ids: Vec<u32> = (0..m * tk)
                .map(|i| (((i / tk) * 2 + (i % tk) * 3) % e) as u32)
                .collect();
            let wts: Vec<f32> = (0..m * tk)
                .map(|i| 0.1 + 0.2 * ((i % tk) as f32 + 1.0) / tk as f32)
                .collect();
            let inputs = vec![
                x,
                Tensor::u32(vec![m, tk], ids),
                Tensor::f32(vec![m, tk], wts),
            ];
            let want = run(&g, &ref_w, 0, &inputs).unwrap();

            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(!plan_entries(&plan).is_empty(), "{label} m={m}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let again = runner.run(&views).unwrap().remove(0);
            assert_eq!(
                got.floats().unwrap(),
                again.floats().unwrap(),
                "{label} m={m}"
            );

            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            let min_cos = if bf16 { 0.999 } else { 0.9999 };
            assert!(cos >= min_cos, "{label} m={m}: cos={cos} diff={diff}");
        }
    }
}

#[test]
fn decode_bf16_cancel_cuda() {
    // Round BF16 down outputs before Mix weighting.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let fix = CancelFix::new(0xBF16_DEC0);

    let run_gpu = |m: usize,
                   bf_w: bool,
                   with_mix: bool,
                   out_bf16: bool,
                   sv_down: &Tensor,
                   wts_vals: &[f32]|
     -> Vec<f32> {
        let mut g = decode_moe_graph(cfg([2, 2, 128, 128], [false, false], None, bf_w));
        if !with_mix {
            let mix_id = g.entries[0].outputs[0].node;
            g.entries[0].outputs[0].node = g.nodes[mix_id.0 as usize].args[0];
            g.entries[0].inputs.pop();
        }
        let mut pins = moe_pins("trellis_k3_pmcgx", false);
        pins.activations = BF16_FORM;
        if out_bf16 {
            pins.outputs = BF16_FORM;
        }
        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        if with_mix {
            assert!(!plan_entries(&plan).is_empty(), "bf_w={bf_w} m={m}");
        }
        fix.run(plan, &settings, m, sv_down, with_mix.then_some(wts_vals))
    };

    // Probe unrounded expert 0 output on GPU.
    let raw = run_gpu(1, false, false, false, &fix.ones, &[]);
    let (sv_cancel, active) = CancelFix::cancel(&raw);
    let down_bf16 = run_gpu(1, false, false, true, &sv_cancel, &[]);
    CancelFix::assert_rounded(&down_bf16, &active);

    for bf_w in [false, true] {
        for m in [1usize, 2, 4] {
            let out = run_gpu(m, bf_w, true, true, &sv_cancel, &vec![0.5; m * 2]);
            for tok in 0..m {
                let err = active
                    .iter()
                    .map(|&j| out[tok * 128 + j].abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-6, "bf_w={bf_w} m={m} tok={tok}: err={err}");
            }
        }
    }
}

#[test]
fn decode_moe_edges_cuda() {
    // Odd n_ob dual-ob tail, duplicates, and off-rank expert ids.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xED6E_CA5E);
    let cfg = cfg([8, 4, 1152, 256], [true, true], None, false);
    let (e, tk, h) = (8usize, 4usize, 1152usize);
    let g = decode_moe_graph(cfg);
    for fname in ["trellis_k3_pmcgx", "trellis_k1p5_pmul1x_f16"] {
        let weights = MoeWeights::make(cfg, fname, 1, &mut rng);
        let ref_w = weights.ref_tensors(cfg);

        let run_cuda = |m: usize, dual: u64, cmp: u64, x: &Tensor, ids: &[u32], wts: &[f32]| {
            let mut dev = dev_on(&platform, Compute::Bf16, fname, false);
            for (k, v) in [
                ("dual_ob_min_rows", dual),
                ("compact_one", cmp),
                ("fc1_split_k", 1),
            ] {
                dev.knobs
                    .set(&format!("picked_trellis_decode:{k}"), v)
                    .unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
            assert!(!plan_entries(&plan).is_empty(), "{fname} m={m} dual={dual}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let (it, wt) = (
                Tensor::u32(vec![m, tk], ids.to_vec()),
                Tensor::f32(vec![m, tk], wts.to_vec()),
            );
            runner
                .run(&[x.view(), it.view(), wt.view()])
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec()
        };

        let run_ref = |m: usize, x: &Tensor, ids: &[u32], wts: &[f32]| -> Vec<f32> {
            let safe = ids
                .iter()
                .map(|&id| if id < e as u32 { id } else { 0 })
                .collect();
            let mask = ids
                .iter()
                .zip(wts)
                .map(|(&id, &w)| if id < e as u32 { w } else { 0.0 })
                .collect();
            let ins = [
                x.clone(),
                Tensor::u32(vec![m, tk], safe),
                Tensor::f32(vec![m, tk], mask),
            ];
            run(&g, &ref_w, 0, &ins).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec()
        };

        // Single-row duplicates with odd n_ob single-ob and dual-ob.
        let x1 = rand_f32(vec![1, h], &mut rng);
        let (ids_dup1, wts1) = ([3u32, 3, 3, 5], [0.25f32, 0.15, 0.35, 0.25]);
        let want_dup1 = run_ref(1, &x1, &ids_dup1, &wts1);
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        for dual_min in [1u64, 33] {
            let got = run_cuda(1, dual_min, 1, &x1, &ids_dup1, &wts1);
            assert_eq!(
                bits(&got),
                bits(&run_cuda(1, dual_min, 0, &x1, &ids_dup1, &wts1))
            );
            assert!(
                cosine_f32(&got, &want_dup1) >= 0.9999,
                "{fname} dup1 dual_min={dual_min}"
            );
        }

        // Single-row all off-rank and mixed off-rank experts.
        assert!(
            run_cuda(1, 33, 1, &x1, &[99, 100, 101, 102], &wts1)
                .iter()
                .all(|&v| v == 0.0)
        );
        let ids_mix1 = [2u32, 99, 2, 100];
        let want_mix1 = run_ref(1, &x1, &ids_mix1, &wts1);
        assert!(cosine_f32(&run_cuda(1, 33, 1, &x1, &ids_mix1, &wts1), &want_mix1) >= 0.9999);

        // Grouped odd n_ob with duplicates and off-rank tokens.
        let x5 = rand_f32(vec![5, h], &mut rng);
        let ids5 = [
            99u32, 99, 99, 99, 1, 99, 1, 5, 2, 2, 2, 2, 8, 9, 10, 11, 0, 3, 7, 3,
        ];
        let wts5: Vec<f32> = (0..5 * tk).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
        let want5 = run_ref(5, &x5, &ids5, &wts5);
        for dual_min in [5u64, 33] {
            let got5 = run_cuda(5, dual_min, 1, &x5, &ids5, &wts5);
            assert_eq!(
                bits(&got5),
                bits(&run_cuda(5, dual_min, 0, &x5, &ids5, &wts5))
            );
            for tok in [0usize, 3] {
                assert!(got5[tok * h..(tok + 1) * h].iter().all(|&v| v == 0.0));
            }
            for tok in [1usize, 2, 4] {
                let cos = cosine_f32(
                    &got5[tok * h..(tok + 1) * h],
                    &want5[tok * h..(tok + 1) * h],
                );
                assert!(
                    cos >= 0.9999,
                    "{fname} rows=5 dual_min={dual_min} tok={tok}: cos={cos}"
                );
            }
        }

        // Grouped all off-rank tokens produce exact zeros.
        let x4 = rand_f32(vec![4, h], &mut rng);
        assert!(
            run_cuda(4, 2, 1, &x4, &vec![42u32; 4 * tk], &vec![0.25f32; 4 * tk])
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}

#[test]
fn decode_splitk_cuda() {
    // Verify split-K parity across dividing and non-dividing hidden sizes.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x5B17_C0DE);
    let cfg = cfg([8, 4, 640, 256], [true, true], None, false);
    let g = decode_moe_graph(cfg);
    for fname in ["trellis_k3_pmcgx", "trellis_k1p5_pmul1x_f16"] {
        let weights = MoeWeights::make(cfg, fname, 1, &mut rng);
        let ref_w = weights.ref_tensors(cfg);

        for m in [1usize, 4] {
            let x = rand_f32(vec![m, 640], &mut rng);
            let ids: Vec<u32> = (0..m * 4).map(|i| ((i * 3 + m) % 8) as u32).collect();
            let wts: Vec<f32> = (0..m * 4).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
            let inputs = [
                x,
                Tensor::u32(vec![m, 4], ids),
                Tensor::f32(vec![m, 4], wts),
            ];
            let want = run(&g, &ref_w, 0, &inputs).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let base = dev_on(&platform, Compute::Bf16, fname, false);
            for sk in [1u64, 2, 4, 5] {
                let mut dev = base.clone();
                dev.knobs
                    .set("picked_trellis_decode:fc1_split_k", sk)
                    .unwrap();
                let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
                assert!(!plan_entries(&plan).is_empty(), "{fname} m={m} sk={sk}");
                let mut runner = open(plan, &settings).unwrap();
                weights.load_into(&mut *runner);
                let got = runner.run(&views).unwrap().remove(0);
                assert!(
                    cosine_f32(got.floats().unwrap(), &want) >= 0.9999,
                    "{fname} m={m} sk={sk}"
                );
            }
        }
    }
}

#[test]
fn decode_splitk_sm_units() {
    // Low-SM chips avoid over-splitting while high-SM chips split K.
    let g = decode_moe_graph(cfg([256, 10, 2560, 640], [true, true], None, false));
    let fc1 = |g: &Graph, n: &str, u: usize, bw: f64, f: &str, r: u64, k: u64| {
        let mut d = dev_on(&sm120(n, u, bw), Compute::Bf16, f, f != "trellis_k3_pmcgx");
        if k > 0 {
            d.knobs.set("picked_trellis_decode:fc1_split_k", k).unwrap();
        }
        let p = lower(g, 0, &[(Rows, r)], &d).unwrap();
        let s = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_dec_fc1")
            .unwrap();
        match s.kernel.launches(s)[0].shape {
            Shape::Grid { across, .. } => across,
            _ => 0,
        }
    };
    let (b, k3, mx) = (10, "trellis_k3_pmcgx", "trellis_mix_pmul1x");
    assert_eq!(
        [1, 3, 4, 6, 8].map(|r| fc1(&g, "NVIDIA GB10", 48, 273e9, k3, r, 0)),
        [b; 5]
    );
    assert_eq!(fc1(&g, "NVIDIA sm_120", 48, 273e9, k3, 1, 0), b);
    assert_eq!(fc1(&g, "NVIDIA sm_120", 170, 1792e9, k3, 1, 0), b * 5);
    assert_eq!(fc1(&g, "NVIDIA sm_120", 170, 1792e9, k3, 3, 0), b * 4);
    assert_eq!(fc1(&g, "NVIDIA GB10", 48, 273e9, k3, 1, 4), b * 4);
    assert_eq!(fc1(&g, "NVIDIA sm_120", 170, 1792e9, k3, 1, 1), b);
    let g4 = decode_moe_graph(cfg([256, 8, 6144, 512], [false, false], None, true));
    assert_eq!(
        [1, 2, 4, 8].map(|r| fc1(&g4, "NVIDIA sm_120", 188, 1792e9, mx, r, 0)),
        [40, 40, 32, 32]
    );
}

#[test]
fn decode_abi_override_isolation() {
    // Versioned v3 entry keys ignore stale pre-v3 override files.
    let dir = tessera_testkit::scratch(&format!("moe-dec-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for pfx in ["dec_fc1", "dec_down_s", "dec_down_d"] {
        for suf in ["k3_pmcgx", "k4_pmcgx", "pmcgx", "gen", "k2_gen"] {
            for ver in ["", "_v2"] {
                let p = dir.join(format!("{pfx}_{suf}{ver}"));
                std::fs::write(p.with_extension("cu"), "INVALID;").unwrap();
                std::fs::write(p.with_extension("launch.toml"), "threads = 999999\n").unwrap();
            }
        }
    }
    let ov = Overrides::<()>::new(dir.clone(), Backend::Cuda);
    let g = decode_moe_graph(cfg([512, 10, 2560, 512], [true, true], None, false));
    let base = Device::default()
        .on(sm120_platform())
        .with_compute(Compute::Bf16);
    let mut seen = std::collections::HashSet::new();
    for suf in ["k3_pmcgx", "k4_pmcgx", "mix_pmcgx", "k3_mul1", "k2p5_pmcgx"] {
        let mut dev = base
            .clone()
            .pinned(moe_pins(&format!("trellis_{suf}"), false));
        for dual_min in [33u64, 1] {
            dev.knobs
                .set("picked_trellis_decode:dual_ob_min_rows", dual_min)
                .unwrap();
            for e in plan_entries(&lower(&g, 0, &[(Rows, 1)], &dev).unwrap()) {
                assert!(e.ends_with("_v3") && ov.scan(e, false, String::new).is_none());
                seen.insert(e);
            }
        }
    }
    assert_eq!(seen.len(), 15);
    for e in ["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"] {
        std::fs::write(dir.join(format!("{e}.launch.toml")), "threads = 256\n").unwrap();
        assert!(matches!(
            ov.scan(e, false, String::new),
            Some(Pending::Compile { .. })
        ));
    }
    // Narrow overrides must not bind the wide FC1.
    let pins = moe_pins("trellis_k2p5_pmul1x_f16", false)
        .pin("w", named("trellis_k4p5_pmul1x_f16").unwrap());
    let wide = lower(&g, 0, &[(Rows, 1)], &base.pinned(pins)).unwrap();
    let [actual, down] = plan_entries(&wide)[..] else {
        panic!("mixed decode")
    };
    assert_eq!(
        [actual, down],
        ["dec_fc1_k4p5_gen_v3", "dec_down_s_k2_gen_v3"]
    );
    let narrow = "dec_fc1_k2_gen_v3";
    for (ext, data) in [("cu", "INVALID;"), ("launch.toml", "threads = 128")] {
        for key in [down, narrow] {
            std::fs::write(dir.join(format!("{key}.{ext}")), data).unwrap();
            assert!(ov.scan(key, false, String::new).is_some());
        }
        assert!(ov.scan(actual, false, String::new).is_none());
        for key in [down, narrow] {
            std::fs::remove_file(dir.join(format!("{key}.{ext}"))).unwrap();
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
