//! Verifies CUDA int4 prefill and fused KV rotation epilogues.
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_kernels as _;
mod common;
use common::rocm::guess_on;
use common::{diff_cos, f32_port, run_step, u32_port};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, Graph, Mask, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load, NVFP4_FORM, Pins, Site};
use tessera_lower::{Compute, Device, Step, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, graphs};
use tessera_trace::{EntryKind, Model, Pairs};

fn gated_gqa(dim: u64, gated: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 1024),
        Dim::fixed(Heads, 6),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, dim),
        Dim::bounded(Rows, 256),
    ]);
    let q_p = f32_port(&[Rows, Heads, HeadDim]);
    let kv_p = f32_port(&[Rows, KvHeads, HeadDim]);
    let [sl_p, po_p] = [Role::Slots, Role::Positions].map(|r| u32_port(r, &[Rows]));
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (ks, vs) = (m.kept(kept.clone()), m.kept(kept));
    let ports = [q_p.clone(), q_p, kv_p.clone(), kv_p, sl_p, po_p];
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[4], &ins[5]];
    let (ka, va) = (ins[2].append(&ks, by), ins[3].append(&vs, by));
    let att = m.attend_rows(Mask::Causal, 0.0625, [&ins[0], &ka, &va], by, None);
    let out = if gated {
        att.mul(&ins[1].act(Act::Sigmoid))
    } else {
        att
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn cuda_int4_rot_fusions() {
    let sm120 = common::test_platform("cuda", "sm_120", 96 << 10);
    let g = gated_gqa(256, true);
    let no_wht = |steps: &[Step]| steps.iter().all(|s| s.kernel.name() != "hadamard");
    for &(kv, fmt, spec, rot) in &[
        (INT4_FORM as &dyn Load, "int4", "", 1),
        (INT4_FORM, "int4", "kv:wht_block=256,kv:rad=1", 4),
        (NVFP4_FORM, "nvfp4", "kv:rot=2,kv:wht_block=256,kv:rad=1", 4),
        (FP8_FORM, "fp8", "kv:rot=3,kv:wht_block=256,kv:rad=1", 4),
    ] {
        let want_pf = format!("cuda_flash_sunk_v2_256_{fmt}");
        let want_rot = format!("#define CS_ROT_OUT {rot}\n");
        let mut dev = guess_on(sm120.clone(), Pins::default().kept(kv)).with_compute(Compute::Bf16);
        for p in spec.split(',').filter(|s| !s.is_empty()) {
            dev.knobs.parse(p).unwrap();
        }
        let pf = lower(&g, 0, &[(Context, 512), (Rows, 128)], &dev).unwrap();
        let st_i = pf
            .steps
            .iter()
            .position(|s| s.rule == "flash_sunk_cuda")
            .unwrap();
        let st = &pf.steps[st_i];
        assert_eq!(&*st.kernel.entry(), want_pf);
        let src = common::fixed_src(st.kernel.source(), Backend::Cuda);
        assert!(src.contains(&want_rot), "missing {want_rot} in prefill");
        assert!(no_wht(&pf.steps[st_i + 1..]));
        let dec = lower(&g, 0, &[(Context, 1024), (Rows, 1)], &dev).unwrap();
        let mi = dec
            .steps
            .iter()
            .position(|s| s.kernel.name() == "cuda_decode_merge")
            .expect("fused decode merge");
        let msrc = common::fixed_src(dec.steps[mi].kernel.source(), Backend::Cuda);
        let want_dec = want_rot.replace("CS_ROT_OUT", "DEC_ROT_OUT");
        assert!(msrc.contains(&want_dec), "missing {want_dec} in merge");
        assert!(no_wht(&dec.steps[mi + 1..]));
        assert_eq!(dec.steps[mi].kernel.needs().group_threads, 32);
    }
    // Check BF16 I/O for D=256 prefill.
    for &(kv, want) in &[
        (INT4_FORM as &dyn Load, "cuda_flash_sunk_v2_256_int4_ybf16"),
        (NVFP4_FORM, "cuda_flash_sunk_v2_256_nvfp4_ybf16"),
    ] {
        let pins = Pins::default().kept(kv).site(Site::Attention, BF16_FORM);
        let dev = guess_on(sm120.clone(), pins.outputs(BF16_FORM)).with_compute(Compute::Bf16);
        let g_plain = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, true);
        let pf = lower(&g_plain, 0, &[(Context, 128), (Rows, 128)], &dev).unwrap();
        let st = common::rule_step(&pf, "flash_sunk_cuda", None);
        assert_eq!(&*st.kernel.entry(), want);
        assert!(st.kernel.accepts(0, F32_FORM) && st.kernel.emits(BF16_FORM));
    }
    // Check default nvfp4 MSE scale and override.
    let g_nv = common::kept_graph_seqs(2, Mask::Causal, 128, 128, 128, true);
    let mut nv_dev = guess_on(sm120.clone(), Pins::default().kept(NVFP4_FORM));
    let p_ms = lower(&g_nv, 0, &[(Context, 64), (Rows, 4)], &nv_dev).unwrap();
    let ms1 = |s: &Step| s.kernel.entry().contains("_ms1_");
    assert!(p_ms.steps.iter().any(ms1));
    nv_dev.knobs.parse("kv:mse_scale=0").unwrap();
    let p_no = lower(&g_nv, 0, &[(Context, 64), (Rows, 4)], &nv_dev).unwrap();
    assert!(p_no.steps.iter().all(|s| !s.kernel.entry().contains("_ms")));
    // Check fused fp8 MLA WHT scatter under kv:rot=3.
    let mla_g = graphs::mla_kv(&graphs::MlaKv {
        seqs: 2,
        max_rows: 64,
        context: 64,
        heads: 2,
        latent: 512,
        rope: 64,
        pairs: Pairs::Adjacent,
    });
    let mut mla_dev = guess_on(sm120, Pins::default().activations(BF16_FORM).kept(FP8_FORM));
    mla_dev.knobs.parse("kv:rot=3").unwrap();
    let mla_p = lower(&mla_g, 0, &[(Seqs, 2), (Context, 64), (Rows, 4)], &mla_dev).unwrap();
    let wht = |s: &Step| s.kernel.name() == "mla_kv_scatter" && s.kernel.entry().contains("_wht_");
    assert!(mla_p.steps.iter().any(wht));
}

#[test]
fn cuda_rot_live_parity() {
    let Some(settings) = common::live(Backend::Cuda) else {
        return;
    };
    let mut draws = Noise(0x9182_7364);
    type RotCase = (u64, bool, &'static dyn Load, &'static str, f32);
    let cases: &[RotCase] = &tessera_rule_cases::cases! {
        (128, false, INT4_FORM, "", 0.992);
        (128, false, NVFP4_FORM, "kv:rot=2,kv:rad=1,kv:mse_scale=1", 0.992);
        (128, false, FP8_FORM, "kv:rot=3,kv:rad=1", 0.998);
        (256, true, INT4_FORM, "kv:wht_block=256,kv:rad=1,kv:mse_scale=1", 0.992);
        (256, true, NVFP4_FORM, "kv:rot=2,kv:wht_block=256,kv:rad=1,kv:mse_scale=1", 0.992);
        (256, true, FP8_FORM, "kv:rot=3,kv:wht_block=256,kv:rad=1", 0.998);
    };
    // Every case prefills 68 rows of a 512-key context.
    let (pf_n, ctx) = (68usize, 512u64);
    for &(dim, gated, kv, spec, min_cos) in cases {
        let g = gated_gqa(dim, gated);
        let mut dev = Device::guess(&settings)
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(F32_FORM).kept(kv));
        for p in spec.split(',').filter(|s| !s.is_empty()) {
            dev.knobs.parse(p).unwrap();
        }
        let (d, kv_n) = (dim as usize, kv.name());
        let mut store = Store::default();
        let pf_plan = lower(&g, 0, &[(Context, ctx), (Rows, pf_n as u64)], &dev).unwrap();
        assert!(pf_plan.steps.iter().any(|s| s.rule == "flash_sunk_cuda"));
        let mut runner = open(pf_plan, &settings).unwrap();
        // `n` rows of slot 0 from position `at`.
        let mut rows_in = |n: usize, at: u32| {
            let qkv = [6, 6, 2, 2].map(|h| draws.scaled(&[n, h, d], false, 1.0));
            let pos = Tensor::u32(vec![n], (at..at + n as u32).collect());
            [qkv.to_vec(), vec![Tensor::u32(vec![n], vec![0; n]), pos]].concat()
        };
        // Prefill pf_n tokens on slot 0.
        let pf_ins = rows_in(pf_n, 0);
        let want_pf = run_kept(&g, &[], &mut store, 0, &pf_ins).unwrap();
        let got_pf = run_step(runner.as_mut(), &pf_ins);
        let cos_pf = cosine_f32(got_pf.floats().unwrap(), want_pf[0].floats().unwrap());
        assert!(cos_pf >= min_cos, "pf D={dim} {kv_n}/{spec}: cos={cos_pf}");
        // Decode one row via fused merge.
        let dec_plan = lower(&g, 0, &[(Context, ctx), (Rows, 1)], &dev).unwrap();
        assert!(dec_plan.steps.iter().any(|s| s.rule == "cuda_decode_sunk"));
        runner.replan(&dec_plan).unwrap();
        let dec_ins = rows_in(1, pf_n as u32);
        let want_d = run_kept(&g, &[], &mut store, 0, &dec_ins).unwrap();
        let got_d = run_step(runner.as_mut(), &dec_ins);
        let (diff_d, cos_d) = diff_cos(got_d.floats().unwrap(), want_d[0].floats().unwrap());
        let ok = cos_d >= min_cos && diff_d < 0.35;
        assert!(ok, "dec D={dim} {kv_n}/{spec}: cos={cos_d} diff={diff_d:e}");
    }
}
