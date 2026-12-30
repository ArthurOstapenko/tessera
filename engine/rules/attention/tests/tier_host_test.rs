//! End-to-end `TIER_HOST` parity across codegen attention kernels.

#[allow(dead_code)]
mod common;

use tessera_attention as _;
use tessera_kernels as _;

use common::{noise, ragged_kept};
use std::collections::HashMap;
use tessera_codegen::Precision;
use tessera_codegen::ir::{Param, Ty};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::Graph;
use tessera_host::exec::{self, ArgVal, Grid};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Arg, Device, Extent, Pick, Plan, Settings, Shape, Slot, Source, lower};
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Mask;

const HOST_BIT: u32 = 1 << 30;
const PAGE: usize = 16;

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
                        Arg::Buffer(slot, Extent::Fixed(_)) | Arg::KeptHost(slot),
                        Param::Buffer { form, writes, .. },
                    ) => {
                        let (host, at) =
                            (matches!(arg, Arg::KeptHost(_)), (slot.buffer, slot.start()));
                        let skip = if let Arg::Buffer(_, Extent::Fixed(n)) = arg {
                            *n
                        } else {
                            0
                        };
                        let i = *slot_map.entry((host, at.0, at.1)).or_insert_with(|| {
                            arg_bufs.push(match host {
                                true => host_kv.get(&at).expect("host kv buffer").clone(),
                                false => bufs[at.0 as usize][at.1..at.1 + slot.bytes()].to_vec(),
                            });
                            arg_bufs.len() - 1
                        });
                        if *writes && !host {
                            writebacks.push((i, *slot));
                        }
                        args.push(ArgVal::Buf {
                            at: i,
                            skip,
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
                Shape::Indirect { .. } | Shape::Runtime(_) => unreachable!(),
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
    let [plain, sunk] =
        [false, true].map(|s| ragged_kept([2, 32, 64], Mask::Causal, [4, 2, 16], s));
    for (g, rule, step, sinks, dec) in [
        (&plain, "attend", "attend_rows", false, 4),
        (&plain, "flash", "flash_rows", false, 16),
        (&plain, "cpu_attend", "cpu_attend_rows", false, 4),
        (&sunk, "listed_fused", "listed_attend", true, 4),
        (&sunk, "listed", "listed_scores", true, 4),
        (&sunk, "flash_sunk", "flash_sunk", true, 16),
    ] {
        check_tiered(g, rule, step, sinks, 16, dec, &mut draws);
    }
}
