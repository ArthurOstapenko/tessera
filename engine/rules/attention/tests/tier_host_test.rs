//! End-to-end `TIER_HOST` parity across codegen attention kernels.

use tessera_attention as _;
use tessera_kernels as _;

use std::collections::HashMap;
use tessera_codegen::Precision;
use tessera_codegen::ir::{Param, Ty};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Size, TensorType};
use tessera_host::exec::{self, ArgVal, Grid};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Arg, Device, Extent, Pick, Plan, Settings, Shape, Slot, Source, lower};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

const HOST_BIT: u32 = 1 << 30;
const PAGE: usize = 16;

fn ragged_graph(heads: u64, kv_heads: u64, width: u64, sinks: bool) -> Graph {
    let dim = |name, size| Dim { name, size };
    let dims = vec![
        dim(Seqs, Size::Bounded(2)),
        dim(Rows, Size::Bounded(32)),
        dim(Context, Size::Bounded(64)),
        dim(Heads, Size::Fixed(heads)),
        dim(KvHeads, Size::Fixed(kv_heads)),
        dim(HeadDim, Size::Fixed(width)),
    ];
    let m = Model::new(dims);
    let floats = |h| TensorType::new([Rows, h, HeadDim], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let port = |role, ty| Port { role, ty };
    let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, values) = (m.kept(kept_ty.clone()), m.kept(kept_ty));
    let out = if sinks {
        let [q, k, v, slots, positions, sink] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, floats(Heads)),
                port(Role::Tokens, floats(KvHeads)),
                port(Role::Tokens, floats(KvHeads)),
                port(Role::Slots, ids.clone()),
                port(Role::Positions, ids),
                port(Role::Tokens, TensorType::new([Heads], DType::F32)),
            ],
        );
        let by = [&slots, &positions];
        let (k, v) = (k.append(&keys, by), v.append(&values, by));
        m.attend_rows_sinks(Mask::Causal, 0.125, [&q, &k, &v], by, None, &sink)
    } else {
        let [q, k, v, slots, positions] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, floats(Heads)),
                port(Role::Tokens, floats(KvHeads)),
                port(Role::Tokens, floats(KvHeads)),
                port(Role::Slots, ids.clone()),
                port(Role::Positions, ids),
            ],
        );
        let by = [&slots, &positions];
        let (k, v) = (k.append(&keys, by), v.append(&values, by));
        m.attend_rows(Mask::Causal, 0.125, [&q, &k, &v], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn write_slot(bufs: &mut [Vec<u8>], slot: Slot, bytes: &[u8]) {
    bufs[slot.buffer as usize][slot.start()..slot.start() + bytes.len()].copy_from_slice(bytes);
}

/// Runs `plan` in lockstep with `host_kv` backing `Arg::KeptHost`.
fn run_lockstep(
    plan: &Plan,
    bufs: &mut [Vec<u8>],
    host_kv: &mut HashMap<(u32, usize), Vec<u8>>,
    inputs: &[Tensor],
) -> Vec<f32> {
    for (&slot, inp) in plan.inputs.iter().zip(inputs) {
        write_slot(bufs, slot, &inp.view().bytes().unwrap());
    }
    for step in &plan.steps {
        let Source::Made(body) = step.kernel.source() else {
            panic!("expected codegen kernel {}", step.kernel.name());
        };
        for launch in step.launches() {
            let mut args = Vec::with_capacity(launch.args.len());
            let mut arg_bufs: Vec<Vec<u8>> = Vec::new();
            let mut writebacks: Vec<(usize, Slot)> = Vec::new();
            let mut slot_map: HashMap<(bool, u32, usize), usize> = HashMap::new();
            for (arg, param) in launch.args.iter().zip(&body.params) {
                match (arg, param) {
                    (
                        Arg::Buffer(slot, Extent::Fixed(skip)),
                        Param::Buffer { form, writes, .. },
                    ) => {
                        let key = (false, slot.buffer, slot.start());
                        let at = *slot_map.entry(key).or_insert_with(|| {
                            let i = arg_bufs.len();
                            arg_bufs.push(
                                bufs[slot.buffer as usize]
                                    [slot.start()..slot.start() + slot.bytes()]
                                    .to_vec(),
                            );
                            i
                        });
                        if *writes {
                            writebacks.push((at, *slot));
                        }
                        args.push(ArgVal::Buf {
                            at,
                            skip: *skip,
                            form: *form,
                        });
                    }
                    (Arg::KeptHost(slot), Param::Buffer { form, .. }) => {
                        let key = (true, slot.buffer, slot.start());
                        let at = *slot_map.entry(key).or_insert_with(|| {
                            let i = arg_bufs.len();
                            let data = host_kv
                                .get(&(slot.buffer, slot.start()))
                                .expect("host kv buffer")
                                .clone();
                            arg_bufs.push(data);
                            i
                        });
                        args.push(ArgVal::Buf {
                            at,
                            skip: 0,
                            form: *form,
                        });
                    }
                    (Arg::Value(_), Param::Scalar { ty: Ty::F32, .. }) => {
                        args.push(ArgVal::F32(arg.f32().unwrap()));
                    }
                    (Arg::Value(_), Param::Scalar { ty: Ty::U32, .. }) => {
                        args.push(ArgVal::U32(arg.u32().unwrap()));
                    }
                    other => panic!("unexpected launch arg {other:?}"),
                }
            }
            let grid = match launch.shape {
                Shape::Line(n) => Grid {
                    groups: n.div_ceil(64).max(1),
                    threads: 64,
                },
                Shape::Grid {
                    across,
                    down,
                    threads,
                } => Grid {
                    groups: across * down,
                    threads,
                },
                Shape::Runtime(_) => unreachable!(),
            };
            let mut slices: Vec<&mut [u8]> = arg_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            exec::run(&body, &args, &mut slices, grid, 32, Precision::EXACT);
            for (at, slot) in writebacks {
                write_slot(bufs, slot, &arg_bufs[at]);
            }
        }
    }
    let out = plan.outputs[0].slot;
    bufs[out.buffer as usize][out.start()..out.start() + out.bytes()]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Runs page 0 on `TIER_HOST` and page 1 in VRAM.
fn check_tiered(
    g: &Graph,
    rule: &'static str,
    want_step: &str,
    sinks: bool,
    prefill_rows: usize,
    decode_rows: usize,
    draws: &mut Noise,
) {
    let (heads, kv_heads, width) = (4usize, 2usize, 16usize);
    let layout: &'static dyn Layout = &kept::PAGED16;
    let settings = Settings {
        backend: if rule == "cpu_attend" {
            Pick::Cpu
        } else {
            host().backend
        },
        host_lanes: 32,
        ..host()
    };
    let mut device = Device::guess(&settings).favoring(rule);
    device.kept = layout;
    for skip in [
        "listed_attend",
        "listed_scores",
        "flash_sunk",
        "flash_rows",
        "attend_rows",
        "cpu_attend_rows",
    ] {
        if skip != want_step {
            device = device.without(skip);
        }
    }
    let sizes = |rows| [(Seqs, 1u64), (Rows, rows as u64), (Context, 32)];
    let plan_pre: Plan = lower(g, 0, &sizes(prefill_rows), &device).unwrap();
    let plan_dec: Plan = lower(g, 0, &sizes(decode_rows), &device).unwrap();
    let names: Vec<&str> = plan_dec.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        names.contains(&want_step),
        "rule {rule}: expected {want_step} in {names:?}"
    );

    let make_inputs = |start: u32, count: usize, d: &mut Noise| {
        let mut out = vec![
            noise(vec![count, heads, width], d),
            noise(vec![count, kv_heads, width], d),
            noise(vec![count, kv_heads, width], d),
            Tensor::u32(vec![count], vec![0; count]),
            Tensor::u32(vec![count], (start..start + count as u32).collect()),
        ];
        if sinks {
            out.push(Tensor::f32(vec![heads], vec![0.2, -0.5, 0.1, 0.4]));
        }
        out
    };
    let pre_in = make_inputs(0, prefill_rows, draws);
    let dec_in = make_inputs(prefill_rows as u32, decode_rows, draws);

    // Reference from the interpreter over all-VRAM rows.
    let mut store = Store::default();
    run_kept(g, &[], &mut store, 0, &pre_in).unwrap();
    let want = run_kept(g, &[], &mut store, 0, &dec_in).unwrap();

    let pbytes = PAGE * kv_heads * width * 4;
    let mut pre_bufs: Vec<Vec<u8>> = plan_pre.buffers.iter().map(|&n| vec![0u8; n]).collect();
    let mut host_kv: HashMap<(u32, usize), Vec<u8>> = HashMap::new();
    for &(_, slot) in &plan_pre.kept {
        host_kv.insert((slot.buffer, slot.start()), vec![0u8; 2 * pbytes]);
    }
    let tbl_pre = plan_pre.table.expect("paged table");
    let map01: Vec<u8> = [0u32, 1].iter().flat_map(|e| e.to_le_bytes()).collect();
    write_slot(&mut pre_bufs, tbl_pre, &map01);
    run_lockstep(&plan_pre, &mut pre_bufs, &mut host_kv, &pre_in);

    // Demote page 0 into host page 1 and poison VRAM.
    let mut dec_bufs: Vec<Vec<u8>> = plan_dec.buffers.iter().map(|&n| vec![0u8; n]).collect();
    let mut dec_host: HashMap<(u32, usize), Vec<u8>> = HashMap::new();
    let poison: Vec<u8> = vec![f32::NAN; PAGE * kv_heads * width]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    for (&(_, pre_s), &(_, dec_s)) in plan_pre.kept.iter().zip(&plan_dec.kept) {
        let mut hbuf = vec![0u8; 2 * pbytes];
        hbuf[pbytes..2 * pbytes].copy_from_slice(
            &pre_bufs[pre_s.buffer as usize][pre_s.start()..pre_s.start() + pbytes],
        );
        hbuf[..pbytes].copy_from_slice(&poison);
        dec_host.insert((dec_s.buffer, dec_s.start()), hbuf);
        write_slot(&mut dec_bufs, dec_s, &poison);
    }

    // Map page 0 to host and page 1 to VRAM.
    let tbl_dec = plan_dec.table.expect("paged table");
    let map_tier: Vec<u8> = [HOST_BIT | 1, 1]
        .iter()
        .flat_map(|e| e.to_le_bytes())
        .collect();
    write_slot(&mut dec_bufs, tbl_dec, &map_tier);
    let got_f = run_lockstep(&plan_dec, &mut dec_bufs, &mut dec_host, &dec_in);
    let want_f = want[0].floats().unwrap();
    assert!(
        got_f.iter().all(|v| v.is_finite()),
        "{rule}: poisoned VRAM or host leaked into output"
    );
    let off = max_abs_diff(&got_f, want_f);
    assert!(off < 1e-4, "{rule}: max diff {off:e}");
}

#[test]
fn attention_reads_tier_host() {
    let mut draws = Noise(91);
    let plain = ragged_graph(4, 2, 16, false);
    check_tiered(&plain, "attend", "attend_rows", false, 16, 4, &mut draws);
    check_tiered(&plain, "flash", "flash_rows", false, 16, 16, &mut draws);
    check_tiered(
        &plain,
        "cpu_attend",
        "cpu_attend_rows",
        false,
        16,
        4,
        &mut draws,
    );

    let sunk = ragged_graph(4, 2, 16, true);
    check_tiered(
        &sunk,
        "listed_fused",
        "listed_attend",
        true,
        16,
        4,
        &mut draws,
    );
    check_tiered(&sunk, "listed", "listed_scores", true, 16, 4, &mut draws);
    check_tiered(&sunk, "flash_sunk", "flash_sunk", true, 16, 16, &mut draws);
}
