//! Parity tests for fused Metal HyperConn up-mix and down+inject kernels.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Port, Weights};

const HC: DimName = DimName::named("Hc");
const RANK: DimName = DimName::named("Rank");

#[derive(Weights)]
struct UpW {
    #[shape(RANK, HC * Hidden)]
    up: Linear,
}

#[derive(Weights)]
struct DownInjW {
    #[shape(HC * Hidden, RANK)]
    down: Linear,
    #[shape(HC * Hidden, HC)]
    inj: Linear,
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn fill(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.25).collect())
}

fn up_mix_graph(hidden: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, k),
    ]);
    let w: UpW = tessera_trace::declare(&m);
    let d_ty = TensorType::new([Rows, RANK], DType::F32);
    let h_ty = TensorType::new(vec![Rows.into(), HC * Hidden], DType::F32);
    let [down, hn] = m.entry(EntryKind::Forward, [port(d_ty), port(h_ty)]);
    let mix = hn
        .mul(&down.matmul(&w.up).act(Act::Sigmoid))
        .reshape(vec![Rows.into(), HC.into(), Hidden.into()])
        .mean(1);
    m.finish([(Role::Logits, &mix)])
}

fn down_inj_graph(hidden: u64, rank: u64, inj_first: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(HC, 4),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(RANK, rank),
    ]);
    let w: DownInjW = tessera_trace::declare(&m);
    let h_ty = TensorType::new(vec![Rows.into(), HC * Hidden], DType::F32);
    let [hn] = m.entry(EntryKind::Forward, [port(h_ty)]);
    let inputs = [
        ("x", &hn),
        ("down", w.down.stored()),
        ("inject", w.inj.stored()),
    ];
    let down = || {
        let scaled = hn.matmul(&w.down).scale(0.25);
        (scaled.act(Act::Silu), ("down_scale", scaled))
    };
    let inject = || {
        let scaled = hn.matmul(&w.inj).scale(0.25);
        let inj = scaled.act(Act::Sigmoid).scale(2.0);
        (
            inj.clone(),
            vec![("inject_scale", scaled), ("inject_gain", inj)],
        )
    };
    let body = || {
        let ((inj, mut values), (down, scale)) = if inj_first {
            let inj = inject();
            (inj, down())
        } else {
            let down = down();
            (inject(), down)
        };
        values.push(scale);
        ([down, inj], values)
    };
    let [down, inj] = m.named("hc_down_inject", &inputs, ["down", "inject"], body);
    let pair = if inj_first {
        [(Role::Logits, &down), (Role::Logits, &inj)]
    } else {
        [(Role::Logits, &inj), (Role::Logits, &down)]
    };
    m.finish(pair)
}

fn plan_entries(plan: &tessera_lower::Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

fn bf16_rt(t: &Tensor) -> Tensor {
    Tensor::f32(t.shape.clone(), BF16_FORM.roundtrip(t.floats().unwrap()))
}

#[test]
fn hc_mix_parity() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
    let mut rng = Noise(0x1122_3344);
    for &(rows, hidden, k, want_entry) in &[
        (1usize, 2048usize, 256usize, "mhcm_up_mix_m1"),
        (2, 2048, 256, "mhcm_up_mix_m2"),
        (4, 2048, 256, "mhcm_up_mix_m4"),
        (3, 130, 64, "mhcm_up_mix_gen"),
        (6, 256, 320, "mhcm_up_mix_gen"),
    ] {
        let g = up_mix_graph(hidden as u64, k as u64);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan_entries(&plan), [want_entry], "{rows}x{hidden}x{k}");
        let w_rt = bf16_rt(&fill(vec![4 * hidden, k], &mut rng));
        let down = fill(vec![rows, k], &mut rng);
        let hn = fill(vec![rows, 4 * hidden], &mut rng);
        let want = run(
            &g,
            std::slice::from_ref(&w_rt),
            0,
            &[down.clone(), hn.clone()],
        )
        .unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w_rt.view()).unwrap();
        let got = runner.run(&[down.view(), hn.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 5e-4, "{rows}x{hidden}x{k}: off {off:e}");
    }
    let mut rng = Noise(0x5566_7788);
    for &(rows, hidden, rank, inj_first, want_entry) in &[
        (1usize, 2048usize, 256usize, true, "mhcm_down_inj_m1"),
        (1, 2048, 256, false, "mhcm_down_inj_m1"),
        (4, 2048, 256, true, "mhcm_down_inj_m4"),
        (3, 128, 32, false, "mhcm_down_inj_gen"),
    ] {
        let g = down_inj_graph(hidden as u64, rank as u64, inj_first);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(
            plan_entries(&plan),
            [want_entry],
            "{rows}x{hidden}x{rank} if={inj_first}"
        );
        let ws = [
            bf16_rt(&fill(vec![rank, 4 * hidden], &mut rng)),
            bf16_rt(&fill(vec![4, 4 * hidden], &mut rng)),
        ];
        let hn = fill(vec![rows, 4 * hidden], &mut rng);
        let want = run(&g, &ws, 0, std::slice::from_ref(&hn)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, ws[0].view()).unwrap();
        runner.load(1, ws[1].view()).unwrap();
        let got = runner.run(&[hn.view()]).unwrap();
        for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            let off = max_abs_diff(g_t.floats().unwrap(), w_t.floats().unwrap());
            assert!(off < 5e-4, "out[{i}] {rows}x{hidden}x{rank}: off {off:e}");
        }
    }
}
