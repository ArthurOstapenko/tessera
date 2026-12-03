//! Verifies canonical crossing-op ordering and defensive rank guards.

use tessera_engine_comm::{Error as CommError, Transport};
use tessera_graph::NodeId;
use tessera_interp::Tensor;
use tessera_lower::form::{F32_FORM, Load};
use tessera_lower::kernels::{AllGather, AllReduce, GatherRows, Map, ReduceScatter};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Val, Value, assign, schedule, schedule_waves,
};
use tessera_mem::DType;
use tessera_run::testing::host;
use tessera_run::{Error as RunError, Loopback, Rank, Run};

fn test_val(len: usize, home: Home, zone: u32, form: &'static dyn Load) -> Value {
    Value {
        len,
        home,
        zone,
        form,
        share: None,
        dims: 1,
        shape: [len as u32, 0, 0, 0],
        bytes: None,
    }
}

fn single_cross(
    rank: u32,
    ranks: u32,
    in_lens: &[usize],
    read_in: usize,
    out_len: usize,
    kernel: KernelRef,
    cover: NodeId,
) -> Plan {
    let mut values: Vec<Value> = in_lens
        .iter()
        .enumerate()
        .map(|(i, &n)| test_val(n, Home::Input(i as u32), 0, F32_FORM))
        .collect();
    let out = Val(values.len() as u32);
    values.push(test_val(out_len, Home::Temp, 0, F32_FORM));
    let inputs: Vec<Val> = (0..in_lens.len()).map(|i| Val(i as u32)).collect();
    let s = Selected {
        values,
        ops: vec![Op {
            kernel,
            rule: "cross",
            site: None,
            reads: vec![Val(read_in as u32)],
            write: out,
            also: Vec::new(),
            counters: 0,
            covers: vec![cover],
            zone: 0,
        }],
        inputs,
        outputs: vec![(out, vec![out_len])],
        ranks,
        rank,
        ..Selected::default()
    };
    assign(&s, &[0])
}

struct ScriptedPeer {
    packets: Vec<Vec<u8>>,
}

impl Transport for ScriptedPeer {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        self.packets.len() as u32
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let mut out = self.packets.clone();
        out[0] = part.to_vec();
        Ok(out)
    }
}

fn parallel_branches(a_len: usize, b_len: usize) -> Selected {
    let map = || KernelRef::new(Map::plain(Vec::new()));
    let ar = || {
        KernelRef::new(AllReduce {
            len: 64,
            wire: DType::F32,
            bf16: false,
        })
    };
    let op = |kernel, reads, write, covers| Op {
        kernel,
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        counters: 0,
        covers,
        zone: 0,
    };
    // Two independent branches ending in crossing ops.
    let values = vec![
        test_val(64, Home::Input(0), 0, F32_FORM),
        test_val(a_len, Home::Temp, 0, F32_FORM),
        test_val(64, Home::Temp, 0, F32_FORM),
        test_val(64, Home::Temp, 0, F32_FORM),
        test_val(b_len, Home::Temp, 0, F32_FORM),
        test_val(64, Home::Temp, 0, F32_FORM),
        test_val(64, Home::Temp, 0, F32_FORM),
        test_val(64, Home::Temp, 0, F32_FORM),
    ];
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), vec![NodeId(18)]),
        op(map(), vec![Val(1)], Val(2), vec![NodeId(19)]),
        op(ar(), vec![Val(2)], Val(3), vec![NodeId(20)]),
        op(map(), vec![Val(0)], Val(4), vec![NodeId(8)]),
        op(map(), vec![Val(4)], Val(5), vec![NodeId(9)]),
        op(ar(), vec![Val(5)], Val(6), vec![NodeId(10)]),
        op(map(), vec![Val(3), Val(6)], Val(7), vec![NodeId(21)]),
    ];
    Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(7), vec![64])],
        ranks: 6,
        ..Selected::default()
    }
}

#[test]
fn schedule_ignores_ragged() {
    // Flip branch sizes between ranks.
    let r0 = parallel_branches(128, 256);
    let r1 = parallel_branches(256, 128);
    let covers = |s: &Selected, ord: &[usize]| -> Vec<Vec<NodeId>> {
        ord.iter()
            .filter(|&&i| s.ops[i].kernel.crosses())
            .map(|&i| s.ops[i].covers.clone())
            .collect()
    };
    for (o0, o1) in [
        (schedule(&r0), schedule(&r1)),
        (schedule_waves(&r0), schedule_waves(&r1)),
    ] {
        let want = vec![vec![NodeId(10)], vec![NodeId(20)]];
        assert_eq!(covers(&r0, &o0), want);
        assert_eq!(covers(&r1, &o1), want);
    }
}

#[test]
fn loopback_checks_covers() {
    let make_plan = |rank: u32, first: NodeId, second: NodeId| {
        let ar = || {
            KernelRef::new(AllReduce {
                len: 8,
                wire: DType::F32,
                bf16: false,
            })
        };
        let op = |reads, write, cover| Op {
            kernel: ar(),
            rule: "all_reduce",
            site: None,
            reads,
            write,
            also: Vec::new(),
            counters: 0,
            covers: vec![cover],
            zone: 0,
        };
        let s = Selected {
            values: vec![
                test_val(8, Home::Input(0), 0, F32_FORM),
                test_val(8, Home::Temp, 0, F32_FORM),
                test_val(8, Home::Temp, 0, F32_FORM),
            ],
            ops: vec![
                op(vec![Val(0)], Val(1), first),
                op(vec![Val(1)], Val(2), second),
            ],
            inputs: vec![Val(0)],
            outputs: vec![(Val(2), vec![8])],
            ranks: 2,
            rank,
            ..Selected::default()
        };
        assign(&s, &[0, 1])
    };
    let p0 = make_plan(0, NodeId(10), NodeId(20));
    let p1 = make_plan(1, NodeId(20), NodeId(10));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn rank_checks_len() {
    let ar = KernelRef::new(AllReduce {
        len: 8,
        wire: DType::F32,
        bf16: false,
    });
    let plan = single_cross(0, 2, &[8], 0, 8, ar, NodeId(1));
    let peer = ScriptedPeer {
        packets: vec![Vec::new(), vec![0u8; 64]],
    };
    let mut rank = Rank::open(plan, &host(), peer).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    let err = rank.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn gather_checks_elem() {
    let ag = || {
        KernelRef::new(AllGather {
            len: 8,
            rows: 2,
            bf16: false,
        })
    };
    // Reject packets that split F32 elements across rows.
    let bad = ScriptedPeer {
        packets: vec![Vec::new(), vec![0u8; 4], vec![0u8; 12]],
    };
    let mut r_bad = Rank::open(
        single_cross(0, 3, &[4], 0, 8, ag(), NodeId(3)),
        &host(),
        bad,
    )
    .unwrap();
    let in4 = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = r_bad.run(&[in4.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow ragged whole-element packets per rank.
    let f_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let good = ScriptedPeer {
        packets: vec![Vec::new(), f_bytes(&[5.0, 6.0]), f_bytes(&[7.0, 8.0])],
    };
    let mut r_ok = Rank::open(
        single_cross(0, 3, &[4], 0, 8, ag(), NodeId(3)),
        &host(),
        good,
    )
    .unwrap();
    let out = r_ok.run(&[in4.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 8.0]
    );

    // Reject odd-element counts per row in Loopback AllGather.
    let p0 = single_cross(0, 2, &[3, 5], 0, 8, ag(), NodeId(4));
    let p1 = single_cross(1, 2, &[3, 5], 1, 8, ag(), NodeId(4));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let (a, b) = (
        Tensor::f32(vec![3], vec![1.0; 3]),
        Tensor::f32(vec![5], vec![2.0; 5]),
    );
    let err = lb.run(&[a.view(), b.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn allgather_checks_rows() {
    // Reject mismatched row counts across Loopback ranks.
    let k0 = KernelRef::new(AllGather {
        len: 8,
        rows: 2,
        bf16: false,
    });
    let k1 = KernelRef::new(AllGather {
        len: 8,
        rows: 4,
        bf16: false,
    });
    let p0 = single_cross(0, 2, &[4], 0, 8, k0, NodeId(7));
    let p1 = single_cross(1, 2, &[4], 0, 8, k1, NodeId(7));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow unequal whole-element widths with matching rows.
    let kg = || {
        KernelRef::new(AllGather {
            len: 8,
            rows: 2,
            bf16: false,
        })
    };
    let q0 = single_cross(0, 2, &[6, 2], 0, 8, kg(), NodeId(8));
    let q1 = single_cross(1, 2, &[6, 2], 1, 8, kg(), NodeId(8));
    let mut lb_ok = Loopback::open(&[q0, q1], &host()).unwrap();
    let (a, b) = (
        Tensor::f32(vec![6], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        Tensor::f32(vec![2], vec![7.0, 8.0]),
    );
    let out = lb_ok.run(&[a.view(), b.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]
    );
}

#[test]
fn scatter_checks_bounds() {
    let rs = |start: usize| {
        KernelRef::new(ReduceScatter {
            start,
            total: 4,
            wire: DType::F32,
            bf16: false,
        })
    };
    // Reject out-of-range ReduceScatter slice instead of panicking.
    let p0 = single_cross(0, 2, &[4], 0, 3, rs(0), NodeId(9));
    let p1 = single_cross(1, 2, &[4], 0, 2, rs(3), NodeId(9));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow unequal valid ReduceScatter slices across ranks.
    let scatter_gather = |rank: u32, start: usize, len: usize| {
        let s = Selected {
            values: vec![
                test_val(4, Home::Input(0), 0, F32_FORM),
                test_val(len, Home::Temp, 0, F32_FORM),
                test_val(4, Home::Temp, 0, F32_FORM),
            ],
            ops: vec![
                Op {
                    kernel: rs(start),
                    rule: "cross",
                    site: None,
                    reads: vec![Val(0)],
                    write: Val(1),
                    also: Vec::new(),
                    counters: 0,
                    covers: vec![NodeId(9)],
                    zone: 0,
                },
                Op {
                    kernel: KernelRef::new(GatherRows {
                        start,
                        len: 4,
                        wire: DType::F32,
                        bf16: false,
                    }),
                    rule: "cross",
                    site: None,
                    reads: vec![Val(1)],
                    write: Val(2),
                    also: Vec::new(),
                    counters: 0,
                    covers: vec![NodeId(10)],
                    zone: 0,
                },
            ],
            inputs: vec![Val(0)],
            outputs: vec![(Val(2), vec![4])],
            ranks: 2,
            rank,
            ..Selected::default()
        };
        assign(&s, &[0, 1])
    };
    let q0 = scatter_gather(0, 0, 3);
    let q1 = scatter_gather(1, 3, 1);
    let mut lb_ok = Loopback::open(&[q0, q1], &host()).unwrap();
    let out = lb_ok.run(&[input.view()]).unwrap();
    assert_eq!(out[0].floats().unwrap(), &[2.0, 4.0, 6.0, 8.0]);
}
