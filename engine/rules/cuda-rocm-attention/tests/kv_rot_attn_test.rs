//! Verifies CUDA int4 prefill and fused KV rotation epilogues.
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_kernels as _;
mod common;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, Graph, Mask, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load, NVFP4_FORM, Pins, Site};
use tessera_lower::{Compute, Device, Settings, View, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, graphs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Pairs, Port};

fn gated_gqa(dim: u64, gated: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 1024),
        Dim::fixed(Heads, 6),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, dim),
        Dim::bounded(Rows, 256),
    ]);
    let q_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
    };
    let kv_p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let u_p = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (ks, vs) = (m.kept(kept.clone()), m.kept(kept));
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            q_p.clone(),
            q_p,
            kv_p.clone(),
            kv_p,
            u_p(Role::Slots),
            u_p(Role::Positions),
        ],
    );
    let ka = ins[2].append(&ks, [&ins[4], &ins[5]]);
    let va = ins[3].append(&vs, [&ins[4], &ins[5]]);
    let att = m.attend_rows(
        Mask::Causal,
        0.0625,
        [&ins[0], &ka, &va],
        [&ins[4], &ins[5]],
        None,
    );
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
    for &(kv, spec, want_pf, want_rot) in &[
        (
            INT4_FORM as &dyn Load,
            "",
            "cuda_flash_sunk_v2_256_int4",
            "#define CS_ROT_OUT 1\n",
        ),
        (
            INT4_FORM,
            "kv:wht_block=256,kv:rad=1",
            "cuda_flash_sunk_v2_256_int4",
            "#define CS_ROT_OUT 4\n",
        ),
        (
            NVFP4_FORM,
            "kv:rot=2,kv:wht_block=256,kv:rad=1",
            "cuda_flash_sunk_v2_256_nvfp4",
            "#define CS_ROT_OUT 4\n",
        ),
        (
            FP8_FORM,
            "kv:rot=3,kv:wht_block=256,kv:rad=1",
            "cuda_flash_sunk_v2_256_fp8",
            "#define CS_ROT_OUT 4\n",
        ),
    ] {
        let mut dev = Device::guess(&Settings::default())
            .on(sm120.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().kept(kv));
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
        assert!(src.contains(want_rot), "missing {want_rot} in prefill");
        assert!(
            pf.steps[st_i + 1..]
                .iter()
                .all(|s| s.kernel.name() != "hadamard")
        );

        let dec = lower(&g, 0, &[(Context, 1024), (Rows, 1)], &dev).unwrap();
        let mi = dec
            .steps
            .iter()
            .position(|s| s.kernel.name() == "cuda_decode_merge")
            .expect("fused decode merge");
        let msrc = common::fixed_src(dec.steps[mi].kernel.source(), Backend::Cuda);
        let want_dec = want_rot.replace("CS_ROT_OUT", "DEC_ROT_OUT");
        assert!(msrc.contains(&want_dec), "missing {want_dec} in merge");
        assert!(
            dec.steps[mi + 1..]
                .iter()
                .all(|s| s.kernel.name() != "hadamard")
        );
        assert_eq!(dec.steps[mi].kernel.needs().group_threads, 32);
    }
    // Check BF16 I/O for D=256 prefill.
    for &(kv, want) in &[
        (INT4_FORM as &dyn Load, "cuda_flash_sunk_v2_256_int4_ybf16"),
        (NVFP4_FORM, "cuda_flash_sunk_v2_256_nvfp4_ybf16"),
    ] {
        let pins = Pins::default()
            .kept(kv)
            .site(Site::Attention, BF16_FORM)
            .outputs(BF16_FORM);
        let dev = Device::guess(&Settings::default())
            .on(sm120.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        let g_plain = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, true);
        let pf = lower(&g_plain, 0, &[(Context, 128), (Rows, 128)], &dev).unwrap();
        let st = common::rule_step(&pf, "flash_sunk_cuda", None);
        assert_eq!(&*st.kernel.entry(), want);
        assert!(st.kernel.accepts(0, F32_FORM) && st.kernel.emits(BF16_FORM));
    }
    // Check default nvfp4 MSE scale and override.
    let g_nv = common::kept_graph_seqs(2, Mask::Causal, 128, 128, 128, true);
    let mut nv_dev = Device::guess(&Settings::default())
        .on(sm120.clone())
        .pinned(Pins::default().kept(NVFP4_FORM));
    let p_ms = lower(&g_nv, 0, &[(Context, 64), (Rows, 4)], &nv_dev).unwrap();
    assert!(
        p_ms.steps
            .iter()
            .any(|s| s.kernel.entry().contains("_ms1_"))
    );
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
    let mut mla_dev = Device::guess(&Settings::default())
        .on(sm120)
        .pinned(Pins::default().activations(BF16_FORM).kept(FP8_FORM));
    mla_dev.knobs.parse("kv:rot=3").unwrap();
    let mla_p = lower(&mla_g, 0, &[(Seqs, 2), (Context, 64), (Rows, 4)], &mla_dev).unwrap();
    assert!(
        mla_p
            .steps
            .iter()
            .any(|s| s.kernel.name() == "mla_kv_scatter" && s.kernel.entry().contains("_wht_"))
    );
}

#[test]
fn cuda_rot_live_parity() {
    let Some(settings) = common::live(Backend::Cuda) else {
        return;
    };
    let mut draws = Noise(0x9182_7364);
    type RotCase = (
        u64,
        bool,
        &'static dyn Load,
        &'static str,
        usize,
        usize,
        f32,
    );
    let cases: &[RotCase] = &[
        (128, false, INT4_FORM, "", 68, 512, 0.992),
        (
            128,
            false,
            NVFP4_FORM,
            "kv:rot=2,kv:rad=1,kv:mse_scale=1",
            68,
            512,
            0.992,
        ),
        (128, false, FP8_FORM, "kv:rot=3,kv:rad=1", 68, 512, 0.998),
        (
            256,
            true,
            INT4_FORM,
            "kv:wht_block=256,kv:rad=1,kv:mse_scale=1",
            68,
            512,
            0.992,
        ),
        (
            256,
            true,
            NVFP4_FORM,
            "kv:rot=2,kv:wht_block=256,kv:rad=1,kv:mse_scale=1",
            68,
            512,
            0.992,
        ),
        (
            256,
            true,
            FP8_FORM,
            "kv:rot=3,kv:wht_block=256,kv:rad=1",
            68,
            512,
            0.998,
        ),
    ];
    for &(dim, gated, kv, spec, pf_n, ctx, min_cos) in cases {
        let g = gated_gqa(dim, gated);
        let mut dev = Device::guess(&settings)
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(F32_FORM).kept(kv));
        for p in spec.split(',').filter(|s| !s.is_empty()) {
            dev.knobs.parse(p).unwrap();
        }
        let d = dim as usize;
        let mut store = Store::default();
        let pf_plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, pf_n as u64)], &dev).unwrap();
        assert!(pf_plan.steps.iter().any(|s| s.rule == "flash_sunk_cuda"));
        let mut runner = open(pf_plan, &settings).unwrap();
        let mut mk = |s: &[usize]| {
            Tensor::f32(
                s.to_vec(),
                (0..s.iter().product()).map(|_| draws.draw()).collect(),
            )
        };
        // Prefill pf_n tokens on slot 0.
        let pf_ins = [
            mk(&[pf_n, 6, d]),
            mk(&[pf_n, 6, d]),
            mk(&[pf_n, 2, d]),
            mk(&[pf_n, 2, d]),
            Tensor::u32(vec![pf_n], vec![0; pf_n]),
            Tensor::u32(vec![pf_n], (0..pf_n as u32).collect()),
        ];
        let want_pf = run_kept(&g, &[], &mut store, 0, &pf_ins).unwrap();
        let vs: Vec<View> = pf_ins.iter().map(Tensor::view).collect();
        let got_pf = runner.run(&vs).unwrap().remove(0);
        let cos_pf = cosine_f32(got_pf.floats().unwrap(), want_pf[0].floats().unwrap());
        assert!(
            cos_pf >= min_cos,
            "pf D={dim} {}/{spec}: cos={cos_pf}",
            kv.name()
        );
        // Decode one row via fused merge.
        let dec_plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, 1)], &dev).unwrap();
        assert!(dec_plan.steps.iter().any(|s| s.rule == "cuda_decode_sunk"));
        runner.replan(&dec_plan).unwrap();
        let dec_ins = [
            mk(&[1, 6, d]),
            mk(&[1, 6, d]),
            mk(&[1, 2, d]),
            mk(&[1, 2, d]),
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![pf_n as u32]),
        ];
        let want_d = run_kept(&g, &[], &mut store, 0, &dec_ins).unwrap();
        let dvs: Vec<View> = dec_ins.iter().map(Tensor::view).collect();
        let got_d = runner.run(&dvs).unwrap().remove(0);
        let cos_d = cosine_f32(got_d.floats().unwrap(), want_d[0].floats().unwrap());
        let diff_d = max_abs_diff(got_d.floats().unwrap(), want_d[0].floats().unwrap());
        assert!(
            cos_d >= min_cos && diff_d < 0.35,
            "dec D={dim} {}/{spec}: cos={cos_d} diff={diff_d:e}",
            kv.name()
        );
    }
}
