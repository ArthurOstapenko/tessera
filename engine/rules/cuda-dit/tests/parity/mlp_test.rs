//! Parity of MXFP8 weights in SwiGLU MLPs, plain and warp-specialized.

use crate::common::{Rng, cuda_run, pt};
use tessera_gpukit::backend::Backend::Cuda;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Weight, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, Source, lower};
use tessera_run::open;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Linear, Model, PathSeg, Port, Role};

const K_IN: usize = 768;
const N_FFN: usize = 1536;
/// Three column tiles, the last of 16 rows.
const N_OUT: usize = 272;
const SHAPES: [[usize; 2]; 3] = [[N_FFN, K_IN], [N_FFN, K_IN], [N_OUT, N_FFN]];
/// The dual SwiGLU rule, then ws GEMMs on few rows.
const SMALL_WS: [&str; 4] = [
    "cuda_dual_swiglu_mxfp8:enable=1",
    "cuda_mm_mxfp8_ws:min_rows=64",
    "cuda_mm_mxfp8_prefill:min_groups_128=1",
    "cuda_mm_mxfp8_prefill:min_rows_128=64",
];

/// SwiGLU MLP: `w1` and `w3` from `x`, then `w2`.
fn mlp(dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let lin = |name: &str, [r, c]: [usize; 2]| {
        let ty = TT::new(vec![(r as u64).into(), (c as u64).into()], dt);
        Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
    };
    let [w1, w3, w2] =
        [("w1", SHAPES[0]), ("w3", SHAPES[1]), ("w2", SHAPES[2])].map(|(n, s)| lin(n, s));
    let ty = TT::new(vec![Rows.into(), (K_IN as u64).into()], dt);
    let [x] = m.entry(
        Forward,
        [Port {
            role: Role::Keys,
            ty,
        }],
    );
    let y = x.matmul(&w1).act(Act::Silu).mul(&x.matmul(&w3)).matmul(&w2);
    m.finish([(Role::Logits, &y)])
}

/// Rows of very different sizes, so row scales matter.
fn weight(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| rng.vec(cols, 0.02 * (1 + r % 13) as f32 / 2.0))
        .collect()
}

/// A device for `form` weights, `act` activations and `kvs`.
fn device(
    gpu: Option<&Settings>,
    form: &'static dyn Load,
    act: &'static dyn Load,
    kvs: &[&str],
) -> Device {
    let pins = Pins::all(form).activations(act).outputs(act);
    let gb10 = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let mut dev = gpu.map_or_else(gb10, Device::guess).pinned(pins);
    for kv in kvs {
        dev.knobs.parse(kv).unwrap();
    }
    dev.with_compute(Compute::Bf16)
}

/// The plan's output for packed weights and rows `x`.
fn run(plan: Plan, s: &Settings, form: &'static dyn Load, ws: Vec<Vec<u8>>, x: Tensor) -> Vec<f32> {
    let mut r = open(plan, s).unwrap();
    for (at, b) in ws.into_iter().enumerate() {
        r.load_weight(at as u32, &Weight::Packed(form, b)).unwrap();
    }
    r.run(&[x.view()]).unwrap()[0].view().to_f32().unwrap()
}

/// The interpreter's f32 output for weights `ws`.
fn want(ws: impl Iterator<Item = Vec<f32>>, x: &[f32]) -> Vec<f32> {
    let refs: Vec<_> = SHAPES
        .iter()
        .zip(ws)
        .map(|(sh, w)| Tensor::f32(sh.to_vec(), w))
        .collect();
    let x_ref = Tensor::f32(vec![x.len() / K_IN, K_IN], x.to_vec());
    let out = interp_run(&mlp(DType::F32), &refs, 0, &[x_ref]);
    out.unwrap().remove(0).view().to_f32().unwrap()
}

/// Whether a step pairs tail tiles of the ws GEMM.
fn pairs(plan: &Plan) -> bool {
    plan.steps.iter().any(|st| match st.kernel.source() {
        Source::Fixed { text, .. } => text[Cuda].contains("#define CWS_PAIRS 1"),
        Source::Made(_) => false,
    })
}

#[test]
fn row_scaled_mlp_parity() {
    let gpu = cuda_run();
    // Plain 128-row kernels, then warp-specialized dense, copied rows, tiles.
    let forms = [
        ("mxfp8_rs", None, BF16_FORM),
        ("mxfp8", None, F32_FORM),
        ("mxfp8_rs", Some(8192), BF16_FORM),
        ("mxfp8_rs", Some(0), BF16_FORM),
        ("mxfp8_tile_rs", Some(0), BF16_FORM),
    ];
    // ws kernels also run 64, 160 and 320 rows.
    for rows in [193usize, 64, 160, 320] {
        let mut same = None;
        for (form, ws, act) in forms.into_iter().filter(|f| rows == 193 || f.1.is_some()) {
            let rs: &'static dyn Load = named(form).unwrap();
            let bf16 = act.name() == "bf16";
            let dense = ws.map(|d| format!("cuda_mm_mxfp8_ws:dense_max_k={d}"));
            let mut kvs = vec![SMALL_WS[0], "cuda_mm_mxfp8_128_multi:fused_readers=1"];
            if let Some(dense) = &dense {
                kvs.extend(&SMALL_WS[1..]);
                kvs.push(dense);
            }
            let mut dev = device(gpu.as_ref(), rs, act, &kvs);
            if dev.platform.mxfp8_tile().is_none() {
                eprintln!("skip: the device has no MXFP8 tiles");
                return;
            }
            if ws.is_some() {
                dev = dev.favoring("cuda_dual_swiglu_mxfp8");
            }
            let dt = [DType::F32, DType::Bf16][usize::from(bf16)];
            let plan = lower(&mlp(dt), 0, &[(Rows, rows as u64)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
            assert!(!pairs(&plan), "row scales leave tail pairs out");
            let want_ws = ws.is_some();
            let dual =
                ["cuda_dual_swiglu_mxfp8", "cuda_dual_swiglu_mxfp8_ws"][usize::from(want_ws)];
            let mm = ["cuda_mm_mxfp8_128", "cuda_mm_mxfp8_ws"][usize::from(want_ws)];
            assert!(names.contains(&dual), "{names:?}");
            assert!(names.iter().any(|n| n.starts_with(mm)), "{names:?}");
            let Some(s) = &gpu else {
                eprintln!("skip: no CUDA device, plans only");
                continue;
            };
            let mut rng = Rng(0x5EED_F8F8);
            let packed: Vec<_> = (SHAPES.iter())
                .map(|&[r, c]| rs.pack_shape(&[r, c], &weight(&mut rng, r, c)))
                .collect();
            let x: Vec<f32> = act.roundtrip(&weight(&mut rng, rows, K_IN));
            let want = want(packed.iter().map(|b| rs.unpack_all(b)), &x);
            let got = run(plan, s, rs, packed, pt(&[rows, K_IN], &x, bf16));
            let cos = cosine_f32(&got, &want);
            assert!(cos >= 0.996, "{form} ws={ws:?}: cos={cos:.6}");
            let by_row = got
                .as_chunks::<N_OUT>()
                .0
                .iter()
                .zip(want.as_chunks::<N_OUT>().0);
            let worst = by_row.map(|(a, b)| cosine_f32(a, b)).fold(1.0, f32::min);
            assert!(worst >= 0.99, "{form} ws={ws:?}: worst row cos={worst:.5}");
            // Every ws kernel reads the same codes in one order.
            if ws.is_some() {
                assert_eq!(
                    &got,
                    same.get_or_insert_with(|| got.clone()),
                    "{form} rows={rows}"
                );
            }
        }
    }
}

/// The warp-specialized MLP on `form` weights, at `rows`.
fn ws_plan(gpu: Option<&Settings>, form: &'static dyn Load, rows: usize, paired: bool) -> Plan {
    // 193 rows also run two pipeline stages.
    let stages = format!("cuda_mm_mxfp8_ws:stages={}", 3 - usize::from(rows == 193));
    let max_k = 8192 * u32::from(paired);
    let pairs_k = format!("cuda_mm_mxfp8_ws:tail_pairs_max_k={max_k}");
    let kvs = [&SMALL_WS[..], &[stages.as_str(), &pairs_k]].concat();
    let dev = device(gpu, form, BF16_FORM, &kvs).favoring("cuda_dual_swiglu_mxfp8");
    let plan = lower(&mlp(DType::Bf16), 0, &[(Rows, rows as u64)], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    assert!(names.contains(&"cuda_dual_swiglu_mxfp8_ws"), "{names:?}");
    assert!(names.contains(&"cuda_mm_mxfp8_ws"), "{names:?}");
    assert_eq!(pairs(&plan), paired && form.name() == "mxfp8_tile");
    plan
}

#[test]
fn tiled_mlp() {
    let gpu = cuda_run();
    let (tile, mx8): (&'static dyn Load, _) =
        (named("mxfp8_tile").unwrap(), named("mxfp8").unwrap());
    // Row tails 64, 160 (dead warps), 320, paired or not.
    for paired in [true, false] {
        for rows in [64usize, 160, 193, 320] {
            let (p_tile, p_rows) = (
                ws_plan(gpu.as_ref(), tile, rows, paired),
                ws_plan(gpu.as_ref(), mx8, rows, paired),
            );
            let Some(s) = &gpu else {
                eprintln!("skip: no CUDA device, plans only");
                continue;
            };
            if !Device::guess(s).platform.mxfp8_tile().is_some() {
                eprintln!("skip: the device has no MXFP8 tiles");
                return;
            }
            let mut rng = Rng(0x7111_E5ED ^ rows as u64);
            let ws: Vec<_> = (SHAPES.iter())
                .map(|&[r, c]| rng.vec(r * c, 0.05))
                .collect();
            let x = BF16_FORM.roundtrip(&rng.vec(rows * K_IN, 0.7));
            let pack = |form: &'static dyn Load| -> Vec<_> {
                (SHAPES.iter().zip(&ws))
                    .map(|(sh, w)| form.pack_shape(sh, w))
                    .collect()
            };
            let x_in = || pt(&[rows, K_IN], &x, true);
            let got = run(p_tile, s, tile, pack(tile), x_in());
            // Tiles hold the same codes: outputs match exactly.
            assert_eq!(
                got,
                run(p_rows, s, mx8, pack(mx8), x_in()),
                "{rows} {paired}"
            );
            let want = want(ws.iter().map(|w| mx8.roundtrip(w)), &x);
            let cos = cosine_f32(&got, &want);
            assert!(cos >= 0.996, "rows={rows}: cos={cos:.6}");
        }
    }
}

/// A SwiGLU pair. Its gate has the low-rank branch an overlay adds.
fn adapted_pair() -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let field = |name: &str| PathSeg::Field(name.into());
    let lin = |path: &[PathSeg], [rows, cols]: [usize; 2]| {
        let ty = TT::new(vec![(rows as u64).into(), (cols as u64).into()], DType::F32);
        Linear::of(m.weight(path, ty))
    };
    let part = |name: &str| {
        [
            field("wg"),
            field("overlay"),
            PathSeg::Index(0),
            field(name),
        ]
    };
    let [wg, wu] = ["wg", "wu"].map(|name| lin(&[field(name)], [N_FFN, K_IN]));
    let (a, b) = (lin(&part("a"), [32, K_IN]), lin(&part("b"), [N_FFN, 32]));
    let ty = TT::new(vec![Rows.into(), (K_IN as u64).into()], DType::F32);
    let role = Role::Tokens;
    let [x] = m.entry(Forward, [Port { role, ty }]);
    let x = x.scale(1.);
    let gate = x.matmul(&wg);
    let gate = x.matmul(&a).matmul(&b).scale(1.).add(&gate);
    let y = gate.act(Act::Silu).mul(&x.matmul(&wu));
    m.finish([(Role::Logits, &y)])
}

/// Only the adapted projection may pack the shared input.
#[test]
fn shared_activation_packing() {
    let g = adapted_pair();
    let tile = named("mxfp8_tile").unwrap();
    let pins = Pins::all(BF16_FORM).pin("wg", tile).pin("wu", tile);
    let mut dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let count = |d: &Device| {
        let p = lower(&g, 0, &[(Rows, 384)], d).unwrap();
        p.steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_mm_mxfp8_ws")
            .count()
    };
    assert_eq!(count(&dev), 0);
    dev.knobs.parse("cuda_lora:projection=2").unwrap();
    assert_eq!(count(&dev), 1);
    assert_eq!(count(&dev.with_compute(Compute::Exact)), 0);
}
