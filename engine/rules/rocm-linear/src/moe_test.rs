use crate::rocm_test::{GpuEnv, picked_trellis_graph, rdna3_platform, rocm_gpu_setup};
use crate::softcap_test::inkling_moe_graph;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, DimExpr, Graph, Op, Output, PathSeg, Port, Role, Row, Stage, TensorType, View,
    Weight as GraphWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

#[test]
fn rocm_picked_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(42),
    };
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let mix = Some(&mix_w[..]);
    for (fname, widths, opts, m) in [
        ("trellis_k2_pmcgx", None, (true, true, 0u32, 1u32), 1u64),
        ("trellis_k3_pmcgx", None, (true, false, 1, 2), 4),
        ("trellis_k4_pmcgx", None, (true, true, 2, 1), 1),
        ("trellis_k3_pmcgx", None, (false, true, 0, 1), 4),
        ("trellis_k3_mul1", None, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 4),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 4),
        ("trellis_k3_pmcgx", None, (true, true, 0, 1), 16),
        ("trellis_k4_pmcgx", None, (true, false, 1, 2), 32),
        ("trellis_k2_pmcgx", None, (false, true, 0, 1), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 16),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 65),
    ] {
        check_picked_trellis(fname, widths, [8, 4, 256, 256], opts, m, &mut env);
    }
}

fn check_picked_trellis(
    fname: &str,
    widths: Option<&[u32]>,
    dims: [usize; 4],
    opts: (bool, bool, u32, u32),
    m: u64,
    env: &mut GpuEnv<'_>,
) {
    let [experts, top_k, inp, out] = dims;
    let (turned, repeat, post, side) = opts;
    let g = picked_trellis_graph(dims.map(|d| d as u64), turned, repeat, post);
    let form = named(fname).unwrap();
    let bytes = if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(inp, out, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            for b in &mut buf[off..off + inp * out * k as usize / 8] {
                *b = (env.draws.word() & 0xFF) as u8;
            }
        }
        buf
    } else {
        let (k, _) = trellis::parse_form(fname).unwrap();
        let entries: Vec<u8> = (0..experts * out * inp * k as usize / 8)
            .map(|_| (env.draws.word() & 0xFF) as u8)
            .collect();
        trellis::packed(inp, out, side, &entries)
    };
    let mut weights = vec![Tensor::f32(
        vec![experts, out, inp],
        form.unpack_all(&bytes),
    )];
    let mut draw_vec = |n: usize| -> Vec<f32> { (0..n).map(|_| env.draws.draw() * 0.5).collect() };
    if turned {
        weights.push(Tensor::f32(vec![experts, inp], draw_vec(experts * inp)));
        weights.push(Tensor::f32(vec![experts, out], draw_vec(experts * out)));
    }
    if post == 1 {
        weights.push(Tensor::f32(vec![out], draw_vec(out)));
    }
    let ms = m as usize;
    let x_sh = if repeat {
        vec![ms, inp]
    } else {
        vec![ms, top_k, inp]
    };
    let x_len: usize = x_sh.iter().product();
    let mut inputs = vec![
        Tensor::f32(x_sh, draw_vec(x_len)),
        Tensor::u32(
            vec![ms, top_k],
            (0..ms * top_k).map(|i| (i % experts) as u32).collect(),
        ),
    ];
    if post == 2 {
        inputs.push(Tensor::f32(
            vec![ms, top_k, out],
            draw_vec(ms * top_k * out),
        ));
    }
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::default().pin("w", form));
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let want_prefix = if ms * top_k >= 64 && ms * top_k >= experts * 4 {
        "rocm_picked_pf"
    } else {
        "rocm_picked_trellis"
    };
    assert!(
        names.iter().any(|n| n.starts_with(want_prefix)),
        "{fname} m={m} picked {names:?}"
    );
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    for (i, w) in weights.iter().enumerate().skip(1) {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("{fname:18} p={post} s={side} m={m:2} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(cos >= 0.9999, "{fname} m={m}: cos={cos} (max_abs={diff})");
}

fn subst_rows(expr: &mut DimExpr, rows: u64) {
    match expr {
        DimExpr::Dim(d) if *d == Rows => *expr = DimExpr::Const(rows),
        DimExpr::Mul(a, b) | DimExpr::Add(a, b) => {
            subst_rows(a, rows);
            subst_rows(b, rows);
        }
        _ => {}
    }
}

fn freeze_rows(mut g: Graph, rows: u64) -> Graph {
    g.dims.retain(|d| d.name != Rows);
    for node in &mut g.nodes {
        for e in &mut node.ty.shape.0 {
            subst_rows(e, rows);
        }
        match &mut node.op {
            Op::View(View::Reshape(sh)) => {
                for e in &mut sh.0 {
                    subst_rows(e, rows);
                }
            }
            Op::View(View::Expand { to, .. }) => subst_rows(to, rows),
            _ => {}
        }
    }
    for entry in &mut g.entries {
        for p in &mut entry.inputs {
            for e in &mut p.ty.shape.0 {
                subst_rows(e, rows);
            }
        }
    }
    g
}

#[test]
fn rocm_picked_ks_scoped() {
    let rdna = rdna3_platform();
    let form = named("trellis_k3_pmcgx").unwrap();
    let g_moe = picked_trellis_graph([8, 4, 256, 256], true, true, 0);
    let g_moe_fixed = freeze_rows(g_moe.clone(), 1);
    let dev_moe = Device::default()
        .on(rdna.clone())
        .pinned(Pins::default().pin("w", form));
    let g_glu = inkling_moe_graph([8, 4, 256, 256], 4.0, 25.0);
    let g_glu_fixed = freeze_rows(g_glu.clone(), 1);
    let dev_glu = Device::default().on(rdna).pinned(
        Pins::default()
            .pin("gate_w", form)
            .pin("up_w", form)
            .pin("down_w", form),
    );
    let has_reduce = |g: &Graph,
                      sizes: &[(tessera_graph::DimName, u64)],
                      base: &Device,
                      prefix: &str,
                      spec: Option<&str>| {
        let mut d = base.clone();
        if let Some(s) = spec {
            d.knobs.parse(s).unwrap();
        }
        let plan = lower(g, 0, sizes, &d).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name().starts_with(prefix)),
            "expected {prefix} step in {:?}",
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );
        plan.steps.iter().any(|s| s.kernel.name().contains("_sk_"))
    };
    let named_rows = &[(Rows, 1)][..];
    let no_rows = &[][..];
    for (g, sizes, dev, prefix, hit_r, miss_r, tag) in [
        (
            &g_moe,
            named_rows,
            &dev_moe,
            "rocm_picked_trellis",
            1,
            4,
            "moe/named",
        ),
        (
            &g_moe_fixed,
            no_rows,
            &dev_moe,
            "rocm_picked_trellis",
            4,
            1,
            "moe/fallback",
        ),
        (
            &g_glu,
            named_rows,
            &dev_glu,
            "rocm_picked_glu",
            1,
            4,
            "glu/named",
        ),
        (
            &g_glu_fixed,
            no_rows,
            &dev_glu,
            "rocm_picked_glu",
            4,
            1,
            "glu/fallback",
        ),
    ] {
        assert!(
            has_reduce(g, sizes, dev, prefix, None),
            "{tag} base splits K"
        );
        let hit = format!("rocm_picked_trellis:split_goal=1,rows={hit_r}..{hit_r},chip=gfx1151");
        let bad_rows =
            format!("rocm_picked_trellis:split_goal=1,rows={miss_r}..{miss_r},chip=gfx1151");
        let bad_chip =
            format!("rocm_picked_trellis:split_goal=1,rows={hit_r}..{hit_r},chip=gfx1100");
        assert!(
            !has_reduce(g, sizes, dev, prefix, Some(&hit)),
            "{tag} scoped hit disables K split"
        );
        assert!(
            has_reduce(g, sizes, dev, prefix, Some(&bad_rows)),
            "{tag} wrong rows misses"
        );
        assert!(
            has_reduce(g, sizes, dev, prefix, Some(&bad_chip)),
            "{tag} wrong chip misses"
        );
    }
}

#[test]
fn rocm_picked_mix_parity() {
    let rdna = rdna3_platform();
    let [experts, top_k, inp, out, k_sh] = [16usize, 8, 512, 2048, 512];
    let form = named("trellis_k4_pmcgx").unwrap();
    let pins = Pins::default().pin("w", form).pin("w_sh", BF16_FORM);
    let dev = Device::default().on(rdna).pinned(pins.clone());
    let gpu = rocm_gpu_setup();
    let mut rng = Noise(99);
    for (post, shared) in [(0u32, false), (1, false), (0, true), (1, true)] {
        let mut g = picked_trellis_graph(
            [experts as u64, top_k as u64, inp as u64, out as u64],
            true,
            false,
            post,
        );
        let down = g.entries[0].outputs[0].node;
        let push =
            |g: &mut Graph, op, args, ty| tessera_testkit::graphs::push_node(g, op, args, ty);
        let add_in = |g: &mut Graph, ty: TensorType| {
            let port = g.entries[0].inputs.len() as u32;
            g.entries[0].inputs.push(Port {
                role: Role::Tokens,
                ty: ty.clone(),
            });
            push(g, Op::Input { entry: 0, port }, Vec::new(), ty)
        };
        let ty2 = |d| {
            TensorType::new(
                vec![DimExpr::from(Rows), DimExpr::Const(d as u64)],
                DType::F32,
            )
        };
        let w_in = add_in(&mut g, ty2(top_k));
        let out_ty = ty2(out);
        let mixed = push(&mut g, Op::Mix(1), vec![down, w_in], out_ty.clone());
        let final_out = if shared {
            let (x_sh, gate_in) = (add_in(&mut g, ty2(k_sh)), add_in(&mut g, ty2(1)));
            let w_sh_ty = TensorType::new(
                vec![DimExpr::Const(out as u64), DimExpr::Const(k_sh as u64)],
                DType::F32,
            );
            let wi = g.weights.len() as u32;
            g.weights.push(GraphWeight {
                path: vec![PathSeg::Field("w_sh".into())],
                ty: w_sh_ty.clone(),
            });
            let w_sh = push(&mut g, Op::Weight(wi), vec![], w_sh_ty);
            let mm = push(&mut g, Op::Matmul, vec![x_sh, w_sh], out_ty.clone());
            let sig = push(
                &mut g,
                Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
                vec![gate_in],
                ty2(1),
            );
            let exp = push(
                &mut g,
                Op::View(View::Expand {
                    axis: 1,
                    to: DimExpr::Const(out as u64),
                }),
                vec![sig],
                out_ty.clone(),
            );
            let mul = push(
                &mut g,
                Op::Row(Row(vec![Stage::Mul])),
                vec![mm, exp],
                out_ty.clone(),
            );
            push(
                &mut g,
                Op::Row(Row(vec![Stage::Add])),
                vec![mixed, mul],
                out_ty,
            )
        } else {
            mixed
        };
        g.entries[0].outputs = vec![Output {
            role: Role::Logits,
            node: final_out,
        }];
        let want_k = if shared {
            "rocm_picked_mix_shared_trellis_k4_pmcgx"
        } else {
            "rocm_picked_trellis_mix_t_trellis_k4_pmcgx"
        };
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), want_k);
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let entries: Vec<u8> = (0..experts * out * inp * 4 / 8)
            .map(|_| (rng.word() & 0xFF) as u8)
            .collect();
        let bytes = trellis::packed(inp, out, 1, &entries);
        let mut draw = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.draw() * 0.5).collect() };
        let mut weights = vec![
            Tensor::f32(vec![experts, out, inp], form.unpack_all(&bytes)),
            Tensor::f32(vec![experts, inp], draw(experts * inp)),
            Tensor::f32(vec![experts, out], draw(experts * out)),
        ];
        if post == 1 {
            weights.push(Tensor::f32(vec![out], draw(out)));
        }
        let sh_bf16 = if shared {
            let raw: Vec<f32> = draw(out * k_sh)
                .into_iter()
                .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
                .collect();
            weights.push(Tensor::f32(vec![out, k_sh], raw.clone()));
            Some(BF16_FORM.pack(&raw))
        } else {
            None
        };
        let mut inputs = vec![
            Tensor::f32(vec![1, top_k, inp], draw(top_k * inp)),
            Tensor::u32(vec![1, top_k], (0..top_k as u32).collect()),
            Tensor::f32(vec![1, top_k], draw(top_k)),
        ];
        if shared {
            inputs.push(Tensor::f32(vec![1, k_sh], draw(k_sh)));
            inputs.push(Tensor::f32(vec![1, 1], draw(1)));
        }
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let live_dev = Device::default().on(platform.clone()).pinned(pins.clone());
        let live_plan = lower(&g, 0, &[(Rows, 1)], &live_dev).unwrap();
        assert_eq!(live_plan.steps.len(), 1);
        let mut runner = open(live_plan, settings).unwrap();
        runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
        let last_w = weights.len() - usize::from(shared);
        for (i, w) in weights.iter().enumerate().take(last_w).skip(1) {
            runner.load(i as u32, w.view()).unwrap();
        }
        if let Some(packed) = sh_bf16 {
            runner
                .load_weight(last_w as u32, &Weight::Packed(BF16_FORM, packed))
                .unwrap();
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999 && diff < 1e-2,
            "post={post} shared={shared} cos={cos} diff={diff}"
        );
    }
}
