//! Resid gate checks the JSON cases cannot state.

use tessera_rules as _;

use tessera_gpukit::testing::gpu_required;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Backend, Compute, Device, Limits, Pins, Platform, Source, T, Tree, lower, rules,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{Branch, Gate, Out, Rms, resid_gate, trace_gate};
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Port, Role};

fn post(max_rows: u64, width: u64, eps: f32, outputs: Vec<Out>) -> Gate {
    Gate {
        branch: Branch::One,
        weights: false,
        scaled: false,
        width,
        max_rows,
        eps,
        post_norm: Rms::Weighted,
        out_norm: Rms::Weighted,
        swap_add: false,
        outputs,
    }
}

/// Rule, max rows, rows, arch, units and key knobs.
type RuleRow = (
    &'static str,
    u64,
    u64,
    &'static str,
    usize,
    &'static [&'static str],
);

const RULES: [RuleRow; 2] = [
    (
        "cuda_resid_gate_norm",
        64,
        16,
        "sm_120a",
        128,
        &["cuda_resid_gate_norm:min_blocks=2"],
    ),
    ("cuda_resid_gate_small", 16, 1, "sm_121a", 48, &[]),
];

#[test]
fn zero_shapes_decline() {
    for (name, max_rows, rows, _, _, _) in RULES {
        let rule = rules().into_iter().find(|r| r.name == name).expect(name);
        for (rows, width) in [(rows, 0), (0, 8192)] {
            let g = resid_gate(&post(max_rows, width, 1e-6, vec![Out::Out, Out::X]));
            let pins = Pins::all(F32_FORM);
            let tree = Tree::new(&g, 0, &[(Rows, rows)], &pins, Device::default().kept).unwrap();
            for idx in 0..tree.len() {
                assert!(rule.propose.at(&tree, T(idx as u32)).is_none(), "{name}");
            }
        }
    }
}

/// Eps, saved rows, pins and knobs change the key.
#[test]
fn load_keys_differ() {
    for (_, max_rows, rows, arch, units, knobs) in RULES {
        let mut limits = Limits::assumed();
        (limits.group_bytes, limits.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
        let mut plat = Platform::assumed(limits);
        (plat.backend, plat.arch) = ("cuda".into(), arch.into());
        (plat.units, plat.bandwidth) = (units, 273e9);
        let base = Device::default().on(plat);
        let key = |eps: f32, outputs: Vec<Out>, dev: Device| -> u64 {
            let g = resid_gate(&post(max_rows, 8192, eps, outputs));
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            plan.steps[0].kernel.load_key().unwrap()
        };
        let f32_dev = base.clone().pinned(Pins::all(F32_FORM));
        let bf16 = Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let saved = || vec![Out::Out, Out::X];
        let k0 = key(1e-6, saved(), f32_dev.clone());
        assert_ne!(k0, key(1e-12, saved(), f32_dev.clone()));
        assert_ne!(k0, key(1e-6, vec![Out::Out], f32_dev.clone()));
        assert_ne!(k0, key(1e-6, saved(), base.clone().pinned(bf16)));
        for knob in knobs {
            let mut tuned = f32_dev.clone();
            tuned.knobs.parse(knob).unwrap();
            assert_ne!(k0, key(1e-6, saved(), tuned), "{knob}");
        }
    }
}

/// Two chains in one plan, run three times.
#[test]
fn two_chains_rerun() {
    let all = runs();
    let (rows, width) = (2usize, 8192u64);
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Hidden, width)]);
    let row = TensorType::new([Rows, Hidden], DType::F32);
    let vec = TensorType::new([Hidden], DType::F32);
    let mut ports = Vec::new();
    for _ in 0..2 {
        for ty in [&row, &row, &vec, &vec, &vec] {
            let ty = ty.clone();
            ports.push(Port {
                role: Role::Tokens,
                ty,
            });
        }
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let mut outs = Vec::new();
    for c in ins.chunks(5) {
        let post = c[0].rms_norm(&Norm::of(c[2].clone()), 1e-6);
        outs.push(trace_gate(&post, &c[1], &c[3]).rms_norm(&Norm::of(c[4].clone()), 1e-6));
    }
    let g = m.finish_many(&[(Role::Logits, &outs[0]), (Role::Logits, &outs[1])]);
    let sizes = [(Rows, rows as u64)];
    let mut ran = 0;
    for settings in all.iter().filter(|s| s.gpu() == Some(Backend::Cuda)) {
        let dev = Device::guess(settings)
            .with_compute(Compute::Exact)
            .pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let small = plan.steps.iter().filter(|s| {
            matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == "cuda_rgn_small_t1_gen_f32")
        });
        assert_eq!(small.count(), 2, "two resid_gate_small steps");
        let mut exe = open(plan, settings).unwrap();
        for call in 0..3u64 {
            let mut noise = Noise(910 + call);
            let inputs: Vec<Tensor> = g.entries[0]
                .inputs
                .iter()
                .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
                .collect();
            let want = run(&g, &[], 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            for (go, wo) in exe.run(&views).unwrap().iter().zip(&want) {
                assert!(max_abs_diff(go.floats().unwrap(), wo.floats().unwrap()) < 1e-4);
            }
        }
        ran += 1;
    }
    assert!(ran > 0 || !gpu_required(Backend::Cuda), "no cuda run");
}
