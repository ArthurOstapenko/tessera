//! Parity and narrow-form lowering checks for `allow`, `mask` and `causal`.

use tessera_kernels as _;
use tessera_views as _;

use tessera_graph::DimName::{Context, Heads, Rows, Vocab};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::{gap, names, rule_step};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{floats, unary};
use tessera_trace::{EntryKind, Model, Port, Role};

fn positions(ty: TensorType) -> Port {
    let role = Role::Positions;
    Port { role, ty }
}

fn allow_graph(vocab: u64, words: u64, edit_words: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, vocab)]);
    let bits_dim = if edit_words == 0 {
        DimExpr::Const(words)
    } else {
        DimExpr::Const(words) + DimExpr::Const(edit_words)
    };
    let bits = positions(TensorType::new(vec![Rows.into(), bits_dim], DType::U32));
    let [x, bits] = m.entry(EntryKind::Forward, [floats([Rows, Vocab]), bits]);
    m.finish([(Role::Logits, &x.scale(1.0).allow(&bits))])
}

/// Each form picks `kernel` and matches. GPU plans skip `widen`.
fn check_forms(g: &Graph, rows: u64, kernel: &str, inputs: &[Tensor], label: &str) {
    let want = run(g, &[], 0, inputs).unwrap();
    let forms: [(&'static dyn Stored, f32); 2] = [(F32_FORM, 1e-5), (BF16_FORM, 2e-2)];
    for settings in runs() {
        for (form, tol) in forms {
            let dev = Device::guess(&settings).pinned(Pins::default().activations(form));
            let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
            let names = names(&plan);
            assert!(names.contains(&kernel), "{names:?}");
            if settings.gpu().is_some() {
                assert!(!names.contains(&"widen"), "{form:?}: {names:?}");
            }
            // A masked value must be the same infinity.
            let diff = gap(plan, &settings, &[], inputs, &want);
            let backend = &settings.backend;
            assert!(diff < tol, "{label} {} {backend:?}: {diff:e}", form.name());
        }
    }
}

#[test]
fn allow_mask_parity() {
    let mut noise = Noise(149);
    for &(vocab, with_edits) in &[(64u64, false), (67u64, false), (64u64, true)] {
        let words = (vocab as usize).div_ceil(32);
        let edit_words = if with_edits { 6 } else { 0 };
        let stride = words + edit_words;
        let g = allow_graph(vocab, words as u64, edit_words as u64);
        let rows = 3usize;
        let x = noise.tensor(vec![rows, vocab as usize]);
        let mut mask = vec![0u32; rows * stride];
        let pats = [0x0000_0001u32, 0xFFFF_FFFFu32, 0xA5A5_5A5Au32];
        for r in 0..rows {
            for w in 0..words {
                mask[r * stride + w] = pats[(r + w) % pats.len()];
            }
            if with_edits {
                let base = r * stride + words;
                mask[base] = 0;
                mask[base + 1] = 17;
                mask[base + 2] = 0.5f32.to_bits();
                mask[base + 3] = (-0.25f32).to_bits();
                mask[base + 4] = 1.2f32.to_bits();
                mask[base + 5] = 0.8f32.to_bits();
            }
        }
        let bits = Tensor::u32(vec![rows, stride], mask);
        let label = format!("v={vocab} ed={with_edits}");
        check_forms(&g, rows as u64, "allow", &[x, bits], &label);
    }
}

fn causal_graph(heads: u64, rows: u64, width: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(Context, width),
    ]);
    let pos = positions(TensorType::new([Rows], DType::U32));
    let [x, pos] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Context]), pos]);
    m.finish([(Role::Logits, &x.scale(1.0).causal(&pos))])
}

#[test]
fn mask_wide_narrow_parity() {
    let mut noise = Noise(91);
    for &keys in &[16u64, 19u64] {
        for kind in [Mask::Causal, Mask::Back(5), Mask::Within(3)] {
            let dims = vec![
                Dim::fixed(Heads, 2),
                Dim::bounded(Rows, 6),
                Dim::fixed(Context, keys),
            ];
            let g = unary(dims, [Heads, Rows, Context], |x| x.scale(1.0).mask(kind));
            let x = noise.tensor(vec![2, 6, keys as usize]);
            check_forms(&g, 6, "mask", &[x], &format!("mask keys={keys} {kind:?}"));
        }
    }
}

#[test]
fn causal_wide_narrow_parity() {
    let mut noise = Noise(103);
    for &width in &[24u64, 21u64] {
        let g = causal_graph(3, 5, width);
        let x = noise.tensor(vec![5, 3, width as usize]);
        let pos = Tensor::u32(vec![5], vec![0, 3, 7, 15, width as u32]);
        check_forms(&g, 5, "causal", &[x, pos], &format!("causal width={width}"));
    }
}

#[test]
fn allow_inplace_reuses_slot() {
    let g = allow_graph(4096, 128, 0);
    for settings in runs() {
        for form in [F32_FORM, BF16_FORM] {
            let pins = Pins::default().activations(form).outputs(form);
            let plan = lower(&g, 0, &[(Rows, 8)], &Device::guess(&settings).pinned(pins)).unwrap();
            let s = rule_step(&plan, "allow", Some("allow"));
            assert!(s.kernel.overwrites() && s.write == s.reads[0]);
            assert!(!s.kernel.sizes().is_empty() && s.kernel.shape().is_some());
        }
    }
}
