use super::group_index::{QT_MX8_SMEM, QT_SMEM, gi_source};
use tessera_device::{Backend, needs};
use tessera_gpukit::backend::picked;
use tessera_interp::Tensor;
use tessera_lower::form::U32_FORM;
use tessera_lower::{
    Arg, Kernel, KernelRef, Launch, Needs, Output, Plan, Shape, Slot, Source, Step,
};
use tessera_run::{open, testing::step};
use tessera_run_device::testing::runs;

#[derive(Debug)]
struct SelectProbe([usize; 5], bool);

impl Kernel for SelectProbe {
    fn name(&self) -> &'static str {
        "group_select_probe"
    }
    fn source(&self) -> Source {
        gi_source(
            "tessera_group_batch",
            self.1.then_some(("GI_SCORES_BF16", 1)),
        )
    }
    fn needs(&self) -> Needs {
        needs(Backend::Cuda, QT_SMEM.max(QT_MX8_SMEM), 256)
    }
    fn launches(&self, s: &Step) -> Vec<Launch> {
        let ([r, mg, rat, gtk, ctk], p) = (self.0, s.read(0));
        let mut args = vec![p.clone(); 5];
        args.extend([s.read(1), s.out(), p]);
        args.extend([2, 0, r, mg, rat, 16, 128, gtk, ctk, 32, 0, 0, 0, 0, 0].map(Arg::count));
        let shape = Shape::Grid {
            across: r,
            down: 1,
            threads: 256,
        };
        vec![Launch { args, shape }]
    }
}

fn bf16_order(v: f32) -> u16 {
    let b = if v.is_nan() {
        0xFF80u16
    } else {
        let bits = v.to_bits();
        ((bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1))) >> 16) as u16
    };
    b ^ if (b & 0x8000) != 0 { 0xFFFF } else { 0x8000 }
}

fn ref_select(scores: &[f32], [rows, comp, rat, gtk, ctk]: [usize; 5], bf16: bool) -> Vec<usize> {
    let ord = |v: f32| -> u32 {
        if bf16 {
            return u32::from(bf16_order(v));
        }
        let b = if v.is_nan() { f32::NEG_INFINITY } else { v }.to_bits();
        b ^ if (b >> 31) != 0 { u32::MAX } else { 1 << 31 }
    };
    let (take, mut out) = (gtk - 1, vec![u32::MAX as usize; rows * ctk]);
    for (row, dst) in scores.chunks_exact(comp).zip(out.chunks_exact_mut(ctk)) {
        let mut ords: Vec<u32> = row.iter().map(|&v| ord(v)).collect();
        let (_, &mut thr, _) = ords.select_nth_unstable_by(take - 1, |a, b| b.cmp(a));
        let gt = row.iter().enumerate().filter(|&(_, &v)| ord(v) > thr);
        let eq = row.iter().enumerate().filter(|&(_, &v)| ord(v) == thr);
        let picks = gt.chain(eq).map(|p| p.0).take(take).chain([comp]);
        for (i, g) in picks.enumerate() {
            for sub in 0..rat.min(ctk.saturating_sub(i * rat)) {
                dst[i * rat + sub] = g * rat + sub;
            }
        }
    }
    out
}

fn pack_bf16_scores(scores: &[f32]) -> Tensor {
    let n = scores.len().div_ceil(2);
    let words: Vec<f32> = (0..n)
        .map(|i| {
            let lo = u32::from(bf16_order(scores[2 * i]));
            let hi = scores
                .get(2 * i + 1)
                .map_or(0, |&v| u32::from(bf16_order(v)));
            f32::from_bits(lo | (hi << 16))
        })
        .collect();
    Tensor::f32(vec![n], words)
}

#[test]
fn radix_select_parity() {
    let _ = gi_source("tessera_group_batch", None);
    let Some(set) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (rows, rat, gtk, ctk) = (64usize, 4usize, 512usize, 2048usize);
    let (mul, add) = (6364136223846793005u64, 1442695040888963407u64);
    for bf16 in [false, true] {
        for comp in [513usize, 700, 1025, 1500, 4096, 8192] {
            let dims = [rows, comp, rat, gtk, ctk];
            let sc_len = if bf16 {
                (rows * comp).div_ceil(2)
            } else {
                rows * comp
            };
            let (mut s_pos, s_sc) = (Slot::floats(0, rows), Slot::floats(1, sc_len));
            let mut s_out = Slot::floats(2, rows * ctk);
            (s_pos.form, s_out.form, s_out.dims) = (U32_FORM, U32_FORM, 2);
            s_out.shape = [rows as u32, ctk as u32, 0, 0];
            let (mut plan, k) = (Plan::default(), KernelRef::new(SelectProbe(dims, bf16)));
            (plan.id, plan.batch_rows) = (Plan::fresh(), Some(rows as u64));
            plan.buffers = vec![s_pos.bytes(), s_sc.bytes(), s_out.bytes()];
            plan.steps = vec![step(k, vec![s_pos, s_sc], s_out)];
            plan.inputs = vec![s_pos, s_sc];
            plan.outputs = vec![Output {
                slot: s_out,
                shape: vec![rows, ctk],
            }];
            let mut runner = open(plan, &set).unwrap();
            let pos = Tensor::u32(vec![rows], vec![(comp * rat) as u32; rows]);
            for (kind, name) in [
                (0u64, "random"),
                (1, "clustered"),
                (2, "tied"),
                (3, "equal"),
            ] {
                let mut s = 0x517C_C1B7_2722_0A95u64 ^ ((comp as u64) << 8) ^ kind;
                let scores: Vec<f32> = (0..rows * comp)
                    .map(|_| {
                        s = s.wrapping_mul(mul).wrapping_add(add);
                        match kind {
                            0 => ((s >> 40) as f32) / 16_777_216.0 - 0.5,
                            1 => 1.0 + (s % 4096) as f32 / 8_388_608.0,
                            2 => ((s % 5) as f32) * 0.25,
                            _ => 1.5,
                        }
                    })
                    .collect();
                let want = ref_select(&scores, dims, bf16);
                let sc = if bf16 {
                    pack_bf16_scores(&scores)
                } else {
                    Tensor::f32(vec![rows * comp], scores)
                };
                let iters = if comp >= 8192 { 20 } else { 100 };
                for iter in 0..iters {
                    let out = runner.run(&[pos.view(), sc.view()]).unwrap();
                    assert_eq!(
                        out[0].indices().unwrap(),
                        want,
                        "bf16={bf16} {comp} {name} #{iter}"
                    );
                }
            }
        }
    }
}
