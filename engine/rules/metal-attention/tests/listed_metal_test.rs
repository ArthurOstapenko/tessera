//! Verifies native Metal grouped-query attention over listed keys.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Backend, Device, Pick, Pins, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::Model;

const SKIP: u32 = u32::MAX;

fn graph(heads: u64, kv_heads: u64, width: u64, picks: u64) -> Graph {
    let mut dims = vec![Dim::bounded(Seqs, 3), Dim::bounded(Context, 64)];
    dims.push(Dim::bounded(Rows, 64));
    for (name, n) in [
        (Heads, heads),
        (KvHeads, kv_heads),
        (HeadDim, width),
        (Picks, picks),
    ] {
        dims.push(Dim::fixed(name, n));
    }
    let m = Model::new(dims);
    let at = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let ports = [
        graphs::floats([Rows, Heads, HeadDim]),
        graphs::floats([Rows, KvHeads, HeadDim]),
        graphs::floats([Rows, KvHeads, HeadDim]),
        graphs::ids([Rows, Picks]),
        at(Role::Slots),
        at(Role::Positions),
    ];
    let [q, k, v, ids, slots, pos] = m.entry(EntryKind::Step, ports);
    let cache = || {
        m.kept(TensorType::new(
            [Seqs, Context, KvHeads, HeadDim],
            DType::F32,
        ))
    };
    let by = [&slots, &pos];
    let (k_all, v_all) = (k.append(&cache(), by), v.append(&cache(), by));
    let out = m.attend_rows(Mask::Causal, 0.125, [&q, &k_all, &v_all], by, Some(&ids));
    m.finish([(Role::Tokens, &out)])
}

/// Each row's picks: past, repeated and future keys, then skips.
fn pick_lists(positions: &[u32], picks: usize, keys: u32, d: &mut Noise) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let live = (r * 7 + 3) % picks + 1;
        for i in 0..live {
            let w = d.word();
            ids[r * picks + i] = match w % 9 {
                0 => (pos + 1 + w % 5).min(keys - 1),
                1 => pos,
                _ => w % (pos + 1),
            };
        }
    }
    ids
}

fn fill(shape: Vec<usize>, d: &mut Noise) -> Tensor {
    let len = shape.iter().product();
    Tensor::f32(shape, (0..len).map(|_| d.draw()).collect())
}

#[test]
fn listed_metal_matches() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
    else {
        return;
    };
    let mut draws = Noise(131);
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32); 2] = [(None, 2e-4), (Some(BF16_FORM), 3e-2)];
    // (slot, first position, rows): prefill, decode, then a burst.
    let chunks: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 21), (2, 0, 13)],
        &[(0, 21, 1), (2, 13, 1)],
        &[(0, 22, 5), (2, 14, 2)],
    ];
    for &(heads, kv_heads, width) in &[(16u64, 2u64, 256u64), (24, 4, 256), (8, 1, 128), (4, 2, 64)]
    {
        // Thirteen tiles of eight picks reach three splits.
        let picks = 100u64;
        let g = graph(heads, kv_heads, width, picks);
        for (kv_form, tol) in forms {
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            for layout in layouts {
                for splits in [1u64, 3] {
                    let mut store = Store::default();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    device.knobs.set("listed_metal:splits", splits).unwrap();
                    let mut runner: Option<Box<dyn Run>> = None;
                    for segs in chunks {
                        let (mut slots, mut positions) = (Vec::new(), Vec::new());
                        for &(slot, start, count) in segs {
                            slots.extend((0..count).map(|_| slot));
                            positions.extend(start..start + count);
                        }
                        let n = slots.len();
                        let ctx = positions.iter().max().unwrap() + 1;
                        let ids = pick_lists(&positions, picks as usize, ctx, &mut draws);
                        let (h, kh, w) = (heads as usize, kv_heads as usize, width as usize);
                        let inputs = [
                            fill(vec![n, h, w], &mut draws),
                            fill(vec![n, kh, w], &mut draws),
                            fill(vec![n, kh, w], &mut draws),
                            Tensor::u32(vec![n, picks as usize], ids),
                            Tensor::u32(vec![n], slots),
                            Tensor::u32(vec![n], positions.clone()),
                        ];
                        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                        let sizes = [(Seqs, 3), (Rows, n as u64), (Context, u64::from(ctx))];
                        let plan = lower(&g, 0, &sizes, &device).unwrap();
                        // The rule needs MSL 3.1, as its source holds `bfloat`.
                        let used = plan.steps.iter().any(|s| s.kernel.name() == "listed_metal");
                        assert_eq!(
                            used, device.platform.limits.msl_bfloat,
                            "h={heads}/{kv_heads} d={width}"
                        );
                        let exec = match runner.as_mut() {
                            Some(exec) => {
                                exec.replan(&plan).unwrap();
                                exec
                            }
                            None => {
                                let mut exec = open(plan.clone(), &settings).unwrap();
                                for tbl in [plan.table, plan.index_table].into_iter().flatten() {
                                    let rev: Vec<u8> = (0..tbl.len as u32)
                                        .rev()
                                        .flat_map(u32::to_le_bytes)
                                        .collect();
                                    exec.held_mut().upload(tbl, &rev).unwrap();
                                }
                                runner.insert(exec)
                            }
                        };
                        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                        let got = exec.run(&views).unwrap().remove(0);
                        let got = got.floats().unwrap();
                        assert!(got.iter().all(|x| x.is_finite()), "non-finite output");
                        let off = max_abs_diff(got, want[0].floats().unwrap());
                        let tag = format!(
                            "h={heads}/{kv_heads} d={width} {} s={splits}",
                            layout.name()
                        );
                        assert!(off < tol, "{tag} n={n}: off {off:e}");
                    }
                }
            }
        }
    }
}
