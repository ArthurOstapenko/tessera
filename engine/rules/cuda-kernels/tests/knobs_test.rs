//! Knob and plan-`Rows` checks for mHC, shared MLP, and norm_gate.

mod common;

use common::{gb10_host, step_entry, step_text, step_text_for, tuned};
use tessera_cuda_kernels as _;
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{DType::F32, Dim, DimExpr, DimName::Rows, Graph, Op, TensorType, View};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::{MODULES, Target};
use tessera_lower::{Device, Knobs, Pins, Plan, Settings, explain, lower};
use tessera_rocm_kernels as _;
use tessera_testkit::graphs::{MlpPart, NormGate, SharedMlp, norm_gate, shared_mlp};
use tessera_trace::{Act, EntryKind, Model, Port, Role};

fn freeze(mut g: Graph, r: u64, keep: bool) -> Graph {
    fn rep(e: &mut DimExpr, r: u64) {
        match e {
            DimExpr::Dim(Rows) => *e = DimExpr::Const(r),
            DimExpr::Mul(a, b) | DimExpr::Add(a, b) => (rep(a, r), rep(b, r)).0,
            _ => {}
        }
    }
    if !keep {
        g.dims.clear();
    }
    let fix = |v: &mut Vec<DimExpr>| v.iter_mut().for_each(|e| rep(e, r));
    for n in &mut g.nodes {
        fix(&mut n.ty.shape.0);
        match &mut n.op {
            Op::View(View::Reshape(s)) => fix(&mut s.0),
            Op::View(View::Expand { to, .. }) => rep(to, r),
            _ => {}
        }
    }
    for p in g.entries.iter_mut().flat_map(|e| &mut e.inputs) {
        fix(&mut p.ty.shape.0);
    }
    g
}

fn bad(pfx: &str, specs: &str) {
    let mut k = Knobs::default();
    specs
        .split(',')
        .for_each(|s| assert!(k.parse(&format!("{pfx}:{s}")).is_err(), "{s}"));
}

fn scope(dev: &Device, rule: &str, kb: &str, w: [Option<&str>; 2], rs: [u64; 2], gs: [&Graph; 2]) {
    let ([def_s, ovr], [pr, sr], [gd, ga]) = (w, rs, gs);
    let ovr = ovr.unwrap();
    let chk = |s: &str, w: Option<&str>| match w {
        Some(x) => assert!(s.contains(x), "missing {x}"),
        None => assert!(!s.contains(ovr.rsplit_once(' ').unwrap().0)),
    };
    let sc = |r, c| tuned(dev, &[format!("{kb},rows={r}..{r},chip={c}")]);
    let (dh, ds, dc) = (sc(pr, "sm_121"), sc(sr, "sm_121"), sc(pr, "sm_89"));
    let pd = lower(gd, 0, &[(Rows, pr)], dev).unwrap();
    let po = lower(gd, 0, &[(Rows, pr)], &dh).unwrap();
    assert_eq!(pd.steps[0].rule, rule);
    chk(step_text(&pd.steps[0]), def_s);
    chk(step_text(&po.steps[0]), Some(ovr));
    let k0 = pd.steps[0].kernel.load_key().unwrap();
    assert_ne!(k0, po.steps[0].kernel.load_key().unwrap());
    let run = |g, d, r: &[_], x| chk(step_text(&lower(g, 0, r, d).unwrap().steps[0]), x);
    run(gd, &ds, &[(Rows, pr)], def_s);
    run(gd, &dc, &[(Rows, pr)], def_s);
    run(ga, &ds, &[], Some(ovr));
    run(ga, &dh, &[], def_s);
}

fn pt(d: &[u64]) -> Port {
    let shape: Vec<_> = d.iter().map(|&v| DimExpr::from(v)).collect();
    Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, F32),
    }
}

fn mhc_g(kind: u8, r: u64, wp: bool) -> Graph {
    let m = Model::new(wp.then(|| Dim::bounded(Rows, 64)).into_iter().collect());
    let y = match kind {
        0 => {
            let [x] = m.entry(EntryKind::Forward, [pt(&[r, 4, 4])]);
            x.softmax().shift(1e-6).permute(&[0, 2, 1]).unit_sum()
        }
        1 => {
            let ins = [pt(&[r, 4, 16]), pt(&[r, 4, 4]), pt(&[r, 16]), pt(&[r, 4])];
            let [h, c, y, p] = m.entry(EntryKind::Forward, ins);
            let mix = c.matmul_rows(&h.permute(&[0, 2, 1]));
            let s1: Vec<DimExpr> = [r, 1, 16].map(Into::into).into();
            let s2: Vec<DimExpr> = [r, 4, 1].map(Into::into).into();
            mix.add(&y.reshape(s1).expand(1, 4).mul(&p.reshape(s2).expand(2, 16)))
        }
        _ => {
            let [p, s, b] = m.entry(EntryKind::Forward, [pt(&[r, 24]), pt(&[3]), pt(&[24])]);
            let sl = |i, n| s.slice(0, i, 1).expand(0, n);
            let c = sl(0, 4).concat(&sl(1, 4)).concat(&sl(2, 16));
            let sh: Vec<DimExpr> = [1u64, 24].map(Into::into).into();
            let sb = c.reshape(sh.clone()).expand(0, r);
            p.mul(&sb).add(&b.reshape(sh).expand(0, r))
        }
    };
    m.finish([(Role::Logits, &y)])
}

#[test]
fn mhc_launch_knobs() {
    let s = "sinkhorn_min_blocks=0,sinkhorn_min_blocks=13,mix_min_blocks=0,mix_min_blocks=6";
    bad("mhc", s);
    let st = Settings::default();
    let t4 = Platform::preset("cuda", "sm_75").unwrap();
    let a100 = Platform::preset("cuda", "sm_80").unwrap();
    assert!(t4.bf16_tile().is_none() && a100.bf16_tile().is_some());
    let dev = Device::guess(&st).on(gb10_host());
    let (d75, d80) = (Device::guess(&st).on(t4), Device::guess(&st).on(a100));
    let macs = ["MHC_SINKHORN_MIN_BLOCKS", "MHC_MIX_MIN_BLOCKS"];
    let ks = [
        "cuda_mhc_sinkhorn",
        "cuda_mhc_post_mix",
        "cuda_mhc_scale_bias",
    ];
    for (k, kname) in ks.into_iter().enumerate() {
        let i = usize::from(k > 0);
        let name = ["sinkhorn_min_blocks", "mix_min_blocks"][i];
        let val = [12, 5][i];
        let (mac, oth) = (macs[i], format!("#define {}", macs[1 - i]));
        let (gd, ga) = (mhc_g(k as u8, 4, true), mhc_g(k as u8, 4, false));
        let kb = format!("mhc:{name}={val}");
        let ovr = format!("#define {mac} {val}\n");
        let w = [None, Some(ovr.as_str())];
        scope(&dev, "cuda_mhc", &kb, w, [9, 4], [&gd, &ga]);
        let p = lower(&gd, 0, &[(Rows, 9)], &tuned(&dev, &[&kb])).unwrap();
        assert!(!step_text(&p.steps[0]).contains(&oth));
        let (dt4, da) = (tuned(&d75, &[&kb]), tuned(&d80, &[&kb]));
        let p75 = lower(&gd, 0, &[(Rows, 9)], &dt4).unwrap();
        assert!(p75.steps.iter().all(|x| x.rule != "cuda_mhc"));
        let r75 = explain(&gd, 0, &[(Rows, 9)], &dt4).unwrap();
        assert!(!r75.knobs.iter().any(|x| x.rule == "cuda_mhc" && x.chosen));
        let p80 = lower(&gd, 0, &[(Rows, 9)], &da).unwrap();
        let s0 = &p80.steps[0];
        assert_eq!(p80.steps.len(), 1);
        assert_eq!((s0.rule, s0.kernel.name()), ("cuda_mhc", kname));
        assert!(s0.kernel.needs().bf16_tile && step_text(s0).contains(&ovr));
        let r80 = explain(&gd, 0, &[(Rows, 9)], &da).unwrap();
        let ok = |x: &tessera_lower::KnobRead| {
            x.rule == "cuda_mhc" && x.kernel == "mhc" && x.name == name && x.value == Some(val)
        };
        assert!(r80.knobs.iter().any(|x| ok(x) && x.chosen));
    }
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let sh: Vec<DimExpr> = vec![Rows.into(), 4u64.into(), 16u64.into()];
    let p = Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, F32),
    };
    let [a, b] = m.entry(EntryKind::Forward, [p.clone(), p]);
    let g_add = m.finish([(Role::Logits, &a.add(&b))]);
    let dk = tuned(&dev, &["mhc:mix_min_blocks=5,rows=1..1,chip=sm_121"]);
    let r = explain(&g_add, 0, &[(Rows, 1)], &dk).unwrap();
    let hit = |k: &tessera_lower::KnobRead| k.rule == "cuda_mhc" || k.kernel == "mhc";
    assert!(!r.knobs.iter().any(hit));
}

#[test]
fn mlp_norm_gate_knobs() {
    let s1 = "min_groups=0,min_groups=17,down_min_groups=0,down_min_groups=17";
    let s2 = "w1_min_groups=0,w1_min_groups=17,w4_min_groups=0,w4_min_groups=9";
    bad("shared_mlp", s1);
    bad("norm_gate", s2);
    let st = Settings::default();
    let base = Device::stored(gb10_host(), &st).unwrap();
    let dev = base.clone().pinned(Pins::all(BF16_FORM));
    let smlp = |part, wp| {
        let sp = SharedMlp {
            part,
            k: 32,
            n: 64,
            swap_mul: false,
            residual: false,
            swap_add: false,
            expose: false,
            max_rows: 64,
        };
        freeze(shared_mlp(&sp), 1, wp)
    };
    for i in 0..2 {
        let part = [MlpPart::Swiglu, MlpPart::Down][i];
        let rule = ["shared_swiglu_cuda", "shared_down_scaled_cuda"][i];
        let kn = ["min_groups", "down_min_groups"][i];
        let m = ["SMLP_MIN_GROUPS", "SMLP_DOWN_MIN_GROUPS"][i];
        let kb = format!("shared_mlp:{kn}=16");
        let (ds, os) = (format!("#define {m} 8\n"), format!("#define {m} 16\n"));
        let w = [Some(ds.as_str()), Some(os.as_str())];
        let (gd, ga) = (smlp(part, true), smlp(part, false));
        scope(&dev, rule, &kb, w, [9, 1], [&gd, &ga]);
    }
    let kbs = ["shared_mlp:min_groups=14", "shared_mlp:down_min_groups=15"];
    let db = tuned(&dev, &kbs);
    let rd = explain(&smlp(MlpPart::Down, true), 0, &[(Rows, 1)], &db).unwrap();
    let ok = |k: &tessera_lower::KnobRead| k.name == "down_min_groups" && k.value == Some(15);
    assert!(rd.knobs.iter().any(|k| ok(k) && k.chosen));
    let rs = explain(&smlp(MlpPart::Swiglu, true), 0, &[(Rows, 1)], &db).unwrap();
    assert!(rs.knobs.iter().all(|k| k.name != "down_min_groups"));
    let m = MODULES.iter().find(|m| m.rule == "shared_swiglu_cuda");
    let m = m.unwrap();
    let d_mg = m.defines.iter().find(|d| d.name == "min_groups").unwrap();
    let tgt = Target {
        rows: 1,
        chip: "sm_121",
    };
    assert_eq!(m.value(d_mg, &db.knobs, &tgt), Some((14, true)));
    let pins = Pins::default().pin("norm", F32_FORM);
    let ng_dev = base.pinned(pins.clone());
    let ng = |r, h, wp| {
        let sp = NormGate {
            heads: h,
            width: 128,
            act: Act::Sigmoid,
            eps: 1e-6,
            bf16: false,
            swap_mul: false,
            flat_gate: false,
            expose_norm: false,
            max_rows: 64,
        };
        freeze(norm_gate(&sp), r, wp)
    };
    for i in 0..2 {
        let (r, h, d, o) = [(4u64, 4u64, 8, 16), (8, 48, 4, 8)][i];
        let kb = ["norm_gate:w1_min_groups=16", "norm_gate:w4_min_groups=8"][i];
        let m = ["NG_W1_MIN_GROUPS", "NG_W4_MIN_GROUPS"][i];
        let (ds, os) = (format!("#define {m} {d}\n"), format!("#define {m} {o}\n"));
        let w = [Some(ds.as_str()), Some(os.as_str())];
        let (gd, ga) = (ng(r, h, true), ng(r, h, false));
        scope(&ng_dev, "norm_gate_cuda", kb, w, [9, r * h], [&gd, &ga]);
    }
    let rocm = Platform::preset("rocm", "gfx1151").unwrap();
    let rdev = Device::stored(rocm, &st).unwrap().pinned(pins);
    let (rgd, rga) = (ng(4, 4, true), ng(4, 4, false));
    let rk = |r: u64| {
        let k1 = format!("norm_gate_rocm:small_row_limit=8,rows={r}..{r},chip=gfx1151");
        let k2 = format!("norm_gate_rocm:waves_per_eu=4,rows={r}..{r},chip=gfx1151");
        tuned(&rdev, &[k1, k2])
    };
    let (rh, rs) = (rk(9), rk(16));
    let ps = [
        lower(&rgd, 0, &[(Rows, 9)], &rh).unwrap(),
        lower(&rgd, 0, &[(Rows, 9)], &rs).unwrap(),
        lower(&rga, 0, &[], &rs).unwrap(),
    ];
    let got = ps.each_ref().map(|p| step_entry(&p.steps[0]));
    assert_eq!(got, ["ng_w4_f32", "ng_w1_f32", "ng_w4_f32"]);
    let w = |p: &Plan| step_text_for(&p.steps[0], Backend::Rocm).contains("#define NG_WAVES 4\n");
    assert_eq!(ps.each_ref().map(w), [true, false, true]);
}
