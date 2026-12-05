//! Parity tests for fused DFlash2 grouped causal convolution.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{dev, noise};
use tessera_graph::DimName::{Hidden, Picks, Rows};
use tessera_graph::{DType, Dim, DimExpr, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Port, Role, Tensor as TraceTensor};

fn shift_causal(
    x3: &TraceTensor,
    xg: &TraceTensor,
    tap: u64,
    blk: u64,
    shape: &[DimExpr],
) -> TraceTensor {
    if tap == 0 {
        return xg.clone();
    }
    if tap >= blk {
        return xg.scale(0.0);
    }
    let swap = [0, 2, 1];
    let z = x3.slice(1, 0u64, tap).scale(0.0).permute(&swap);
    let p = x3.slice(1, 0u64, blk - tap).permute(&swap);
    z.concat(&p).permute(&swap).reshape(shape.to_vec())
}

fn conv_graph(
    blk: u64,
    grps: u64,
    gs: u64,
    taps: u64,
    side: u64,
    bf16: bool,
    with_rows: bool,
) -> tessera_graph::Graph {
    let hid = grps * gs;
    let mut dims = vec![Dim::bounded(Picks, 4), Dim::fixed(Hidden, hid)];
    if with_rows {
        dims.push(Dim::bounded(Rows, 128));
    }
    let m = Model::new(dims);
    let pb: DimExpr = Picks * blk;
    let [x0, base, coeff] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![Picks.into(), blk.into(), Hidden.into()], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(vec![2u64.into(), taps.into(), Hidden.into()], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    vec![pb.clone(), 2u64.into(), taps.into(), grps.into()],
                    DType::F32,
                ),
            },
        ],
    );
    let x = x0.reshape(vec![pb.clone(), Hidden.into()]);
    let x = if bf16 { x.act(Act::Silu) } else { x };
    let delta = coeff
        .slice(1, side, 1u64)
        .reshape(vec![pb.clone(), taps.into(), grps.into()]);
    let x3 = x.reshape(vec![Picks.into(), blk.into(), Hidden.into()]);
    let g4 = [Picks.into(), blk.into(), grps.into(), gs.into()];
    let xg = x.reshape(g4.to_vec());
    let base_s = base.scale(1.0);
    let mut sum: Option<TraceTensor> = None;
    for k in 0..taps {
        let bk = base_s.slice(0, side, 1u64).slice(1, k, 1u64);
        let bk = bk
            .reshape(vec![1u64.into(), 1u64.into(), grps.into(), gs.into()])
            .expand(0, Picks)
            .expand(1, blk);
        let dk = delta
            .slice(1, k, 1u64)
            .reshape(vec![Picks.into(), blk.into(), grps.into(), 1u64.into()])
            .expand(3, gs);
        let prod = bk.add(&dk).mul(&shift_causal(&x3, &xg, k, blk, &g4));
        sum = Some(match sum {
            Some(prev) => prev.add(&prod),
            None => prod,
        });
    }
    let y = sum.unwrap().reshape(vec![pb, Hidden.into()]);
    m.finish([(Role::Logits, &y)])
}

#[test]
fn dflash_conv_matches() {
    let mut draws = Noise(71);
    let forms: [&'static dyn Stored; 2] = [F32_FORM, BF16_FORM];
    for &(picks, blk, grps, gs, taps, side) in &[
        (1usize, 8usize, 6usize, 4usize, 2usize, 0usize),
        (2, 8, 6, 4, 2, 1),
        (2, 4, 3, 2, 3, 0),
    ] {
        let hid = grps * gs;
        for &form in &forms {
            let bf16 = form.name() != "f32";
            let g = conv_graph(
                blk as u64,
                grps as u64,
                gs as u64,
                taps as u64,
                side as u64,
                bf16,
                false,
            );
            let inputs = vec![
                noise(vec![picks, blk, hid], &mut draws),
                noise(vec![2, taps, hid], &mut draws),
                noise(vec![picks * blk, 2, taps, grps], &mut draws),
            ];
            let want = run(&g, &[], 0, &inputs).unwrap();
            let mut pins = Pins::default();
            if bf16 {
                pins = pins.activations(form);
            }
            let tol = if bf16 { 5e-2 } else { 1e-4 };
            for settings in runs() {
                let mut device = Device::guess(&settings).pinned(pins.clone());
                if side == 1 {
                    device.knobs.parse("dflash_conv:vec=1").unwrap();
                }
                let plan = lower(&g, 0, &[(Picks, picks as u64)], &device).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(names.contains(&"dflash_conv"), "{names:?}");
                assert!(!names.contains(&"strided"), "unfused views: {names:?}");
                let mut runner = open(plan, &settings).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(diff < tol, "diff={diff:e} {names:?}");
            }
        }
    }
}

#[test]
fn dflash_conv_scope() {
    let id = |g: &tessera_graph::Graph, arch: &str, sz: &[_], spec: &str| {
        let mut d = dev("cuda", arch, 0, 0.0);
        if !spec.is_empty() {
            d.knobs.parse(spec).unwrap();
        }
        let p = lower(g, 0, sz, &d).unwrap();
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "dflash_conv")
            .unwrap()
            .kernel
            .identity()
            .1
    };
    let check = |g, hit: &[_], miss: &[_], sp: &str| {
        assert_ne!(id(g, "sm_120", hit, ""), id(g, "sm_120", hit, sp));
        assert_eq!(id(g, "sm_121", hit, ""), id(g, "sm_121", hit, sp));
        assert_eq!(id(g, "sm_120", miss, ""), id(g, "sm_120", miss, sp));
    };
    let g_fb = conv_graph(8, 6, 4, 2, 0, false, false);
    check(
        &g_fb,
        &[(Picks, 2)],
        &[(Picks, 1)],
        "dflash_conv:vec=1,rows=16..16,chip=sm_120",
    );
    let g_rows = conv_graph(8, 6, 4, 2, 0, false, true);
    check(
        &g_rows,
        &[(Picks, 2), (Rows, 64)],
        &[(Picks, 2), (Rows, 16)],
        "dflash_conv:vec=1,rows=64..64,chip=sm_120",
    );
}
