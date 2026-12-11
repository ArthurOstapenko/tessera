//! Live CUDA parity of MXFP8 weights in load-time tiles.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, Load, Weight, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Linear, Model, PathSeg, Port, Role};

const K_IN: usize = 768;
const N_FFN: usize = 1536;
/// Three column tiles, the last of 16 rows.
const N_OUT: usize = 272;

/// SwiGLU MLP: `w1` and `w3` from `x`, then `w2`.
fn mlp(dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let lin = |name: &str, r: usize, c: usize| {
        let ty = TT::new(vec![(r as u64).into(), (c as u64).into()], dt);
        Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
    };
    let (w1, w3) = (lin("w1", N_FFN, K_IN), lin("w3", N_FFN, K_IN));
    let w2 = lin("w2", N_OUT, N_FFN);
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

fn values(seed: &mut u64, len: usize, size: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        out.push(((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * size);
    }
    out
}

/// The warp-specialized MLP on `form` weights, at `rows`.
fn plan(gpu: Option<&Settings>, form: &'static dyn Load, rows: usize) -> Plan {
    let pins = Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM);
    let gb10 = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
    let mut dev = gpu
        .map_or_else(gb10, Device::guess)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    // 193 rows also run two pipeline stages.
    let stages = format!("cuda_mm_mxfp8_ws:stages={}", 3 - usize::from(rows == 193));
    let kvs = [
        "cuda_dual_swiglu_mxfp8:enable=1",
        "cuda_mm_mxfp8_ws:min_rows=64",
        "cuda_mm_mxfp8_prefill:min_groups_128=1",
        "cuda_mm_mxfp8_prefill:min_rows_128=64",
    ];
    for kv in kvs.into_iter().chain([stages.as_str()]) {
        dev.knobs.parse(kv).unwrap();
    }
    let dev = dev.favoring("cuda_dual_swiglu_mxfp8");
    let plan = lower(&mlp(DType::Bf16), 0, &[(Rows, rows as u64)], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    assert!(names.contains(&"cuda_dual_swiglu_mxfp8_ws"), "{names:?}");
    assert!(names.contains(&"cuda_mm_mxfp8_ws"), "{names:?}");
    plan
}

fn run(plan: Plan, s: &Settings, form: &'static dyn Load, ws: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
    let shapes = [[N_FFN, K_IN], [N_FFN, K_IN], [N_OUT, N_FFN]];
    let mut r = open(plan, s).unwrap();
    for (at, (sh, w)) in shapes.iter().zip(ws).enumerate() {
        let packed = Weight::Packed(form, form.pack_shape(sh, w));
        r.load_weight(at as u32, &packed).unwrap();
    }
    let x_in = Tensor::from_bytes(vec![x.len() / K_IN, K_IN], DType::Bf16, &BF16_FORM.pack(x));
    let out = r.run(&[x_in.view()]).unwrap().remove(0);
    out.view().to_f32().unwrap()
}

#[test]
fn tiled_mlp() {
    let gpu = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda));
    let (tile, mx8): (&'static dyn Load, _) =
        (named("mxfp8_tile").unwrap(), named("mxfp8").unwrap());
    // A lone 64-row tail, 193 rows, a later tail.
    for rows in [64usize, 193, 320] {
        let (p_tile, p_rows) = (
            plan(gpu.as_ref(), tile, rows),
            plan(gpu.as_ref(), mx8, rows),
        );
        let Some(s) = &gpu else {
            eprintln!("skip: no CUDA device, plans only");
            continue;
        };
        if !Device::guess(s).platform.mxfp8_tile().is_some() {
            eprintln!("skip: the device has no MXFP8 tiles");
            return;
        }
        let mut seed = 0x7111_E5ED ^ rows as u64;
        let ws: Vec<_> = [(N_FFN, K_IN), (N_FFN, K_IN), (N_OUT, N_FFN)]
            .iter()
            .map(|&(r, c)| values(&mut seed, r * c, 0.1))
            .collect();
        let x = BF16_FORM.roundtrip(&values(&mut seed, rows * K_IN, 1.4));
        let got = run(p_tile, s, tile, &ws, &x);
        // Tiles hold the same codes: outputs match exactly.
        assert_eq!(got, run(p_rows, s, mx8, &ws, &x), "rows={rows}");
        let refs: Vec<_> = [[N_FFN, K_IN], [N_FFN, K_IN], [N_OUT, N_FFN]]
            .iter()
            .zip(&ws)
            .map(|(sh, w)| Tensor::f32(sh.to_vec(), mx8.roundtrip(w)))
            .collect();
        let x_ref = Tensor::f32(vec![rows, K_IN], x.clone());
        let want = interp_run(&mlp(DType::F32), &refs, 0, &[x_ref])
            .unwrap()
            .remove(0);
        let cos = cosine_f32(&got, &want.view().to_f32().unwrap());
        assert!(cos >= 0.996, "rows={rows}: cos={cos:.6}");
    }
}
