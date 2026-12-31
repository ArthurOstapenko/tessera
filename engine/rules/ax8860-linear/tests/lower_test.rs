use ax_sim::timing::{Costs, simulate};
use ax_tinyc::asm::write_axmodel;
use ax_tinyc::compile::{Format, MatMul};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_graph::{
    DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port,
    Role, TensorType,
};
use tessera_lower::{Pins, form::named, lower};
use tessera_testkit::graphs::{chain, dense};

#[test]
fn lowered_kernels_multiply() {
    // The second product goes back to `k` outputs.
    for (m, k, n) in [(1, 2048, 1024), (5, 528, 400), (48, 8192, 144)] {
        let g = chain(&[Dim::bounded(Rows, 64)], k, n, 1);
        let mut parity = Parity::new(&g, bf16_pins());
        let x = parity.inputs(&[(Rows, m)]);
        let error = parity.step(&[(Rows, m)], &x, &["ax8860_matmul"; 2]);
        assert!(error < 4e-3, "{m}x{k}x{n}: {error}");
    }
    // An output head with more than 512 MB of weights.
    let head = dense(64, 2560, 151_936, 0);
    assert!(lower(&head, 0, &[(Rows, 1)], &device(bf16_pins())).is_ok());
}

#[test]
fn stitches_two_stages() {
    let mut s = 3u32;
    let w: Vec<f32> = (0..128)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect();
    assert!(sqnr_db(&w, &unpack_w4_s4(&pack_w4_s4(&w, 4, 32).unwrap())) > 18.0);
    let (_, table, _) = pack_code2(&w, 4, 32, [-3, -1, 1, 3]).unwrap();
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(table),
    };
    let total = |m| {
        simulate(&write_axmodel(m).unwrap(), &Costs::AX8860P)
            .unwrap()
            .total
    };
    let stages = ["gate", "up"].map(|name| StageSpec {
        name: name.into(),
        input: "x".into(),
        weight: format!("w_{name}"),
        output: format!("y_{name}"),
        matmul,
    });
    let both = stitch_monokernel("gate_up", &stages).unwrap();
    // One launch, not two.
    assert!(total(&both) < 2.0 * total(&matmul.module().unwrap()) - 80_000.0);
    assert_eq!(split_batches(130, 2048, 4096, 1).unwrap().len(), 4);
}

fn matmul_graph(xs: &[u64], ws: &[u64], ys: &[u64]) -> Graph {
    let mut g = Graph::new(vec![Dim::bounded(Rows, 8)]);
    let ty = |s: &[u64]| {
        let d = s
            .iter()
            .map(|&n| if n == 0 { Rows.into() } else { n.into() });
        TensorType::new(d.collect::<Vec<DimExpr>>(), DType::F32)
    };
    let (xt, wt, yt, role) = (ty(xs), ty(ws), ty(ys), Role::Logits);
    let nd = |op, args, ty| Node {
        op,
        args,
        ty,
        numerics: None,
    };
    g.nodes.extend([
        nd(Op::Input { entry: 0, port: 0 }, vec![], xt.clone()),
        nd(Op::Input { entry: 0, port: 1 }, vec![], wt.clone()),
        nd(Op::Matmul, vec![NodeId(0), NodeId(1)], yt),
    ]);
    let inputs = vec![Port { role, ty: xt }, Port { role, ty: wt }];
    let (kind, outputs) = (
        EntryKind::Forward,
        vec![Output {
            role,
            node: NodeId(2),
        }],
    );
    g.entries.push(Entry {
        kind,
        inputs,
        outputs,
    });
    g
}

#[test]
fn gemm_multiplies_general() {
    // Leaf 1-row, dynamic multi-tile N/K, 3D batch, prefix x.
    let graphs = [
        dense(8, 21, 1, 0),
        matmul_graph(&[0, 40], &[11, 40], &[0, 11]),
        matmul_graph(&[3, 0, 21], &[3, 11, 21], &[3, 0, 11]),
        matmul_graph(&[0, 21], &[0, 3, 5, 21], &[0, 3, 5]),
    ];
    let mut bf = bf16_pins();
    bf.outputs = named("bf16").unwrap();
    for g in &graphs {
        for (pins, lim) in [(Pins::default(), 5e-5), (bf.clone(), 1.2e-2)] {
            let mut p = Parity::new(g, pins);
            p.device.knobs.parse("ax8860_gemm:tile_k=16").unwrap();
            for rows in [1u64, 5] {
                let inp = p.inputs(&[(Rows, rows)]);
                assert!(p.step(&[(Rows, rows)], &inp, &["ax8860_gemm"]) < lim);
            }
        }
    }
    // Step 2 uses `conv.bf16` for unaligned outputs.
    for out_n in [11, 136] {
        let g = chain(&[Dim::bounded(Rows, 8)], out_n, 32, 1);
        for pins in [bf16_pins(), bf.clone()] {
            let mut p = Parity::new(&g, pins);
            p.device.knobs.parse("ax8860_gemm:tile_k=16").unwrap();
            for rows in [1u64, 5] {
                let inp = p.inputs(&[(Rows, rows)]);
                assert!(p.step(&[(Rows, rows)], &inp, &["ax8860_gemm"; 2]) < 1.5e-2);
            }
        }
    }
    let bad = Pins {
        outputs: named("f16").unwrap(),
        ..Pins::default()
    };
    assert!(lower(&graphs[1], 0, &[(Rows, 2)], &device(bad)).is_err());
}
