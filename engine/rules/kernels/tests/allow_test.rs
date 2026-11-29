//! Parity and narrow-form lowering checks for `allow`, `mask` and `causal`.

use tessera_kernels as _;

use tessera_graph::DimName::{Context, Heads, Rows, Vocab};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role};

/// A forward entry of tokens then positions.
fn tokens_and_positions(
    m: &Model,
    tokens: TensorType,
    positions: TensorType,
) -> [tessera_trace::Tensor; 2] {
    let port = |role, ty| Port { role, ty };
    let ports = [port(Role::Tokens, tokens), port(Role::Positions, positions)];
    m.entry(EntryKind::Forward, ports)
}

fn allow_graph(vocab: u64, words: u64, edit_words: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, vocab)]);
    let bits_dim = if edit_words == 0 {
        DimExpr::Const(words)
    } else {
        DimExpr::Const(words) + DimExpr::Const(edit_words)
    };
    let [x, bits] = tokens_and_positions(
        &m,
        TensorType::new([Rows, Vocab], DType::F32),
        TensorType::new(vec![Rows.into(), bits_dim], DType::U32),
    );
    let out = x.scale(1.0).allow(&bits);
    m.finish([(Role::Logits, &out)])
}

fn check_logits(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_infinite() {
            assert_eq!(g, w, "{label} [{i}]: got={g} want={w}");
        } else {
            assert!((g - w).abs() < tol, "{label} [{i}]: got={g} want={w}");
        }
    }
}

#[test]
fn allow_mask_parity() {
    let mut noise = Noise(149);
    let forms: [(&'static dyn Stored, f32); 2] = [(F32_FORM, 1e-5), (BF16_FORM, 2e-2)];
    for &(vocab, with_edits) in &[(64u64, false), (67u64, false), (64u64, true)] {
        let words = (vocab as usize).div_ceil(32);
        let edit_words = if with_edits { 6 } else { 0 };
        let stride = words + edit_words;
        let g = allow_graph(vocab, words as u64, edit_words as u64);
        let rows = 3usize;
        let x = Tensor::f32(
            vec![rows, vocab as usize],
            (0..rows * vocab as usize).map(|_| noise.draw()).collect(),
        );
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
        let want = run(&g, &[], 0, &[x.clone(), bits.clone()]).unwrap();
        let want = want[0].floats().unwrap();
        for settings in runs() {
            for (form, tol) in forms {
                let dev = Device::guess(&settings).pinned(Pins::default().activations(form));
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(names.contains(&"allow"), "{names:?}");
                if settings.gpu().is_some() {
                    assert!(!names.contains(&"widen"), "{form:?}: {names:?}");
                }
                let mut runner = open(plan, &settings).unwrap();
                let got = runner.run(&[x.view(), bits.view()]).unwrap();
                let label = format!("v={vocab} ed={with_edits} {}", form.name());
                check_logits(got[0].floats().unwrap(), want, tol, &label);
            }
        }
    }
}

fn mask_graph(heads: u64, queries: u64, keys: u64, kind: Mask) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Heads, heads),
        Dim::bounded(Rows, queries),
        Dim::fixed(Context, keys),
    ]);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Tokens,
            ty: TensorType::new([Heads, Rows, Context], DType::F32),
        }],
    );
    let masked = x.scale(1.0).mask(kind);
    m.finish([(Role::Logits, &masked)])
}

fn causal_graph(heads: u64, rows: u64, width: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(Context, width),
    ]);
    let [x, pos] = tokens_and_positions(
        &m,
        TensorType::new([Rows, Heads, Context], DType::F32),
        TensorType::new([Rows], DType::U32),
    );
    let out = x.scale(1.0).causal(&pos);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn mask_wide_narrow_parity() {
    let mut noise = Noise(91);
    let kinds = [Mask::Causal, Mask::Back(5), Mask::Within(3)];
    let forms: [(&'static dyn Stored, f32); 2] = [(F32_FORM, 1e-5), (BF16_FORM, 2e-2)];
    for &keys in &[16u64, 19u64] {
        for kind in kinds {
            let g = mask_graph(2, 6, keys, kind);
            let x = Tensor::f32(
                vec![2, 6, keys as usize],
                (0..2 * 6 * keys as usize).map(|_| noise.draw()).collect(),
            );
            let want = run(&g, &[], 0, std::slice::from_ref(&x)).unwrap();
            let want = want[0].floats().unwrap();
            for settings in runs() {
                for (form, tol) in forms {
                    let pins = Pins::default().activations(form);
                    let dev = Device::guess(&settings).pinned(pins);
                    let plan = lower(&g, 0, &[(Rows, 6)], &dev).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert!(names.contains(&"mask"), "{names:?}");
                    if settings.gpu().is_some() {
                        assert!(!names.contains(&"widen"), "{form:?}: {names:?}");
                    }
                    let mut runner = open(plan, &settings).unwrap();
                    let got = runner.run(&[x.view()]).unwrap();
                    let label = format!(
                        "mask keys={keys} {kind:?} {} {:?}",
                        form.name(),
                        settings.backend
                    );
                    check_logits(got[0].floats().unwrap(), want, tol, &label);
                }
            }
        }
    }
}

#[test]
fn causal_wide_narrow_parity() {
    let mut noise = Noise(103);
    let forms: [(&'static dyn Stored, f32); 2] = [(F32_FORM, 1e-5), (BF16_FORM, 2e-2)];
    for &width in &[24u64, 21u64] {
        let g = causal_graph(3, 5, width);
        let x = Tensor::f32(
            vec![5, 3, width as usize],
            (0..5 * 3 * width as usize).map(|_| noise.draw()).collect(),
        );
        let pos = Tensor::u32(vec![5], vec![0, 3, 7, 15, width as u32]);
        let want = run(&g, &[], 0, &[x.clone(), pos.clone()]).unwrap();
        let want = want[0].floats().unwrap();
        for settings in runs() {
            for (form, tol) in forms {
                let pins = Pins::default().activations(form);
                let dev = Device::guess(&settings).pinned(pins);
                let plan = lower(&g, 0, &[(Rows, 5)], &dev).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(names.contains(&"causal"), "{names:?}");
                if settings.gpu().is_some() {
                    assert!(!names.contains(&"widen"), "{form:?}: {names:?}");
                }
                let mut runner = open(plan, &settings).unwrap();
                let got = runner.run(&[x.view(), pos.view()]).unwrap();
                let label = format!(
                    "causal width={width} {} {:?}",
                    form.name(),
                    settings.backend
                );
                check_logits(got[0].floats().unwrap(), want, tol, &label);
            }
        }
    }
}
