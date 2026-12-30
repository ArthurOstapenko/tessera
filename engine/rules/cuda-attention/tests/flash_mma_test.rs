//! Live CUDA parity for tensor-core whole-sequence attention.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::close;
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry};
use tessera_rule_cases::testing::linear::rand_tensor;
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Model;

/// Sequences, head layout, lengths, mask and bf16 output.
type Case = (u64, [u64; 3], [u64; 2], Mask, bool);

/// Step name, kernel entry, row bound and error bound.
type Rule = (&'static str, &'static str, u64, f32);

const FLASH_MMA: Rule = ("fast_flash_attend", "tessera_flash_mma", 4096, 6e-3);
const FLASH_MMA256: Rule = ("flash_mma256", "tessera_flash_mma256", 1024, 8e-3);
const FLASH_MMA512: Rule = ("flash_mma512", "tessera_flash_mma512", 1024, 8e-3);

fn graph(&(seqs, [heads, kv_heads, width], _, mask, _): &Case, bound: u64, listed: bool) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, bound),
        Dim::bounded(Context, bound),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let port = |dims: [DimName; 4]| Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    };
    let pk = port([Seqs, Context, KvHeads, HeadDim]);
    let mut ports = vec![port([Seqs, Rows, Heads, HeadDim]), pk.clone(), pk];
    if listed {
        ports.push(ports[0].clone());
        ports[3].ty = TensorType::new([Seqs, Rows, Context], DType::U32);
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    // Scaling by one makes each input a bf16 projection.
    let [q, k, v] = [0, 1, 2].map(|i| ins[i].scale(1.0));
    let scale = (width as f32).powf(-0.5);
    let out = m.attend(mask, scale, [&q, &k, &v], ins.get(3));
    m.finish([(Role::Logits, &out)])
}

fn make_lists(seqs: usize, q: usize, k: usize, prefix: bool) -> Tensor {
    let mut data = Vec::with_capacity(seqs * q * k);
    for s in 0..seqs {
        let own = ((s * 37 + 19) % k).max(1);
        for r in 0..q {
            for j in 0..k {
                let id = if prefix {
                    if j < own { j as u32 } else { k as u32 }
                } else if j % 3 == 0 {
                    ((j + s + r) % k) as u32
                } else {
                    k as u32
                };
                data.push(id);
            }
        }
    }
    Tensor::u32(vec![seqs, q, k], data)
}

fn check(c: &Case, &(step, entry, bound, tol): &Rule, listed: Option<bool>, rng: &mut Noise) {
    let &(seqs, heads, lens, mask, bf16_out) = c;
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let g = graph(c, bound, listed.is_some());
    let sizes = [(Rows, lens[0]), (Context, lens[1])];
    let mut pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    // The chip is known once a plan opens.
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings).on(platform).pinned(pins);
    let plan = lower(&g, 0, &sizes, &dev.with_compute(Compute::Bf16)).unwrap();
    let name = format!("{step}{}", ["", "_listed"][usize::from(listed.is_some())]);
    assert_eq!(step_entry(find_step(&plan, &name)), entry);
    let mut runner = open(plan, &settings).unwrap();
    let ([h, kvh, w], [q, k]) = (heads.map(|v| v as usize), lens.map(|v| v as usize));
    let s = seqs as usize;
    let mut draw = |n: usize, hh: usize| rand_tensor(rng, vec![s, n, hh, w], 1.5, BF16_FORM);
    let mut inputs = vec![draw(q, h), draw(k, kvh), draw(k, kvh)];
    if let Some(prefix) = listed {
        inputs.push(make_lists(s, q, k, prefix));
    }
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let label = format!("{mask:?} q={q} k={k} h={h}/{kvh}x{w} bf16_y={bf16_out} list={listed:?}");
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    close(got, want, tol, 0.9998, &label);
}

#[test]
fn flash_mma_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    // Odd tails, grouped heads, windows and unequal lengths across D=64..512.
    let suites: [(u64, &Rule, &[Case]); 3] = [
        (
            4242,
            &FLASH_MMA,
            &[
                (2, [4, 4, 128], [1000, 1000], Mask::Bidirectional, false),
                (1, [8, 2, 128], [777, 777], Mask::Causal, true),
                (1, [2, 2, 64], [300, 300], Mask::Within(40), false),
                (1, [2, 2, 128], [300, 500], Mask::Bidirectional, true),
                (1, [2, 1, 128], [300, 500], Mask::Causal, false),
                (1, [2, 2, 128], [520, 520], Mask::Back(100), true),
                (1, [1, 1, 128], [1, 1], Mask::Bidirectional, false),
            ],
        ),
        (
            256256,
            &FLASH_MMA256,
            &[
                (1, [4, 2, 256], [512, 512], Mask::Within(512), true),
                (4, [4, 1, 256], [192, 192], Mask::Within(512), true),
                (2, [4, 2, 256], [137, 137], Mask::Within(40), false),
                (1, [4, 2, 256], [192, 192], Mask::Bidirectional, true),
                (1, [4, 1, 256], [77, 77], Mask::Causal, true),
                (1, [2, 1, 256], [50, 90], Mask::Bidirectional, false),
                (1, [2, 2, 256], [110, 110], Mask::Back(40), true),
                (1, [1, 1, 256], [1, 1], Mask::Within(512), true),
            ],
        ),
        (
            512512,
            &FLASH_MMA512,
            &[
                (1, [1, 1, 512], [192, 192], Mask::Bidirectional, false),
                (1, [1, 1, 512], [137, 137], Mask::Bidirectional, true),
                (2, [2, 2, 512], [65, 65], Mask::Within(24), false),
                (1, [4, 2, 512], [77, 77], Mask::Causal, true),
                (1, [2, 1, 512], [50, 90], Mask::Bidirectional, true),
                (1, [2, 1, 512], [50, 90], Mask::Causal, false),
                (1, [2, 2, 512], [110, 110], Mask::Back(40), true),
                (1, [1, 1, 512], [1, 1], Mask::Bidirectional, false),
            ],
        ),
    ];
    for (seed, rule, cases) in suites {
        let mut rng = Noise(seed);
        for c in cases {
            check(c, rule, None, &mut rng);
        }
    }
    let mut rng = Noise(7777);
    let lists: [Case; 6] = [
        (2, [4, 2, 128], [96, 96], Mask::Bidirectional, true),
        (2, [4, 2, 128], [64, 64], Mask::Within(32), false),
        (4, [4, 1, 256], [192, 192], Mask::Within(512), true),
        (2, [4, 2, 256], [96, 96], Mask::Within(64), true),
        (2, [2, 1, 512], [96, 96], Mask::Bidirectional, true),
        (2, [2, 1, 512], [64, 64], Mask::Bidirectional, false),
    ];
    // Each rule takes a prefix list, then a scattered list.
    for (i, c) in lists.iter().enumerate() {
        let rule = [&FLASH_MMA, &FLASH_MMA256, &FLASH_MMA512][i / 2];
        check(c, rule, Some(i % 2 == 0), &mut rng);
    }
}
