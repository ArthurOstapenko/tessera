use tessera_codegen::form::{BF16_FORM, F16 as F16Form, F32_FORM, FP8_FORM, U32_FORM};
use tessera_codegen::ir::{BinOp, Body, Expr, Intrinsic, Param, Stmt, Ty};
use tessera_codegen::numerics::Precision;
use tessera_graph::{Bf16, E4M3, F16};
use tessera_host::exec::{ArgVal, Grid, run};

fn v(s: &str) -> Expr {
    Expr::Var(s.into())
}

fn idx(base: &str, at: Expr) -> Expr {
    Expr::Index(Box::new(v(base)), Box::new(at))
}

fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    Expr::Bin(op, Box::new(a), Box::new(b))
}

#[test]
fn early_return_lanes() {
    // Even lanes return early while odd lanes finish the loop.
    let body = Body {
        entry: "early".into(),
        params: vec![Param::Buffer {
            name: "out".into(),
            form: U32_FORM,
            writes: true,
        }],
        stmts: vec![
            Stmt::Let {
                name: "gid".into(),
                init: Expr::Call(Intrinsic::Gid, vec![]),
            },
            Stmt::Let {
                name: "lid".into(),
                init: Expr::Call(Intrinsic::Lid, vec![]),
            },
            Stmt::Assign {
                target: idx("out", v("gid")),
                op: None,
                value: Expr::Int(10),
            },
            Stmt::If {
                cond: bin(
                    BinOp::Eq,
                    bin(BinOp::Rem, v("lid"), Expr::Int(2)),
                    Expr::Int(0),
                ),
                then: vec![Stmt::Return],
                els: vec![],
            },
            Stmt::Let {
                name: "acc".into(),
                init: Expr::Int(0),
            },
            Stmt::For {
                var: "i".into(),
                from: Expr::Int(0),
                to: Expr::Int(4),
                step: Expr::Int(1),
                unroll: 0,
                body: vec![Stmt::Assign {
                    target: v("acc"),
                    op: Some(BinOp::Add),
                    value: Expr::Int(5),
                }],
            },
            Stmt::Assign {
                target: idx("out", v("gid")),
                op: Some(BinOp::Add),
                value: v("acc"),
            },
        ],
        ret: None,
        helpers: vec![],
        lanes: 0,
    };

    let mut out = vec![0u8; 8 * 4];
    let args = [ArgVal::Buf {
        at: 0,
        skip: 0,
        form: U32_FORM,
    }];
    let grid = Grid {
        groups: 2,
        threads: 4,
    };
    run(&body, &args, &mut [&mut out], grid, 4, Precision::EXACT);
    let got: Vec<u32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(got, vec![10, 30, 10, 30, 10, 30, 10, 30]);
}

#[test]
fn branch_and_select() {
    // Out-of-bounds reads in untaken branches must not execute.
    let body = Body {
        entry: "branch".into(),
        params: vec![
            Param::Buffer {
                name: "src".into(),
                form: F32_FORM,
                writes: false,
            },
            Param::Buffer {
                name: "out".into(),
                form: F32_FORM,
                writes: true,
            },
            Param::Scalar {
                name: "limit".into(),
                ty: Ty::U32,
            },
        ],
        stmts: vec![
            Stmt::Let {
                name: "t".into(),
                init: Expr::Call(Intrinsic::Gid, vec![]),
            },
            Stmt::Let {
                name: "ok".into(),
                init: bin(
                    BinOp::And,
                    bin(BinOp::Lt, v("t"), v("limit")),
                    bin(BinOp::Ge, idx("src", v("t")), Expr::Float(0.0)),
                ),
            },
            Stmt::Let {
                name: "val".into(),
                init: Expr::Select(
                    Box::new(v("ok")),
                    Box::new(idx("src", v("t"))),
                    Box::new(Expr::Float(-1.0)),
                ),
            },
            Stmt::Assign {
                target: idx("out", v("t")),
                op: None,
                value: v("val"),
            },
        ],
        ret: None,
        helpers: vec![],
        lanes: 0,
    };

    let src_vals = [1.0f32, -2.0, 3.0];
    let mut src: Vec<u8> = src_vals.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = vec![0u8; 4 * 4];
    let grid = Grid {
        groups: 1,
        threads: 4,
    };

    // Mixed mask with lane 3 out of bounds.
    let args = [
        ArgVal::Buf {
            at: 0,
            skip: 0,
            form: F32_FORM,
        },
        ArgVal::Buf {
            at: 1,
            skip: 0,
            form: F32_FORM,
        },
        ArgVal::U32(3),
    ];
    run(
        &body,
        &args,
        &mut [&mut src, &mut out],
        grid,
        4,
        Precision::EXACT,
    );
    let got: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(got, vec![1.0, -1.0, 3.0, -1.0]);

    // All-false mask: every lane takes fallback without reading src.
    let args_zero = [args[0], args[1], ArgVal::U32(0)];
    run(
        &body,
        &args_zero,
        &mut [&mut src, &mut out],
        grid,
        4,
        Precision::EXACT,
    );
    let got_zero: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(got_zero, vec![-1.0; 4]);
}

#[test]
fn load_forms_parity() {
    let body = Body {
        entry: "forms".into(),
        params: vec![
            Param::Buffer {
                name: "bf".into(),
                form: BF16_FORM,
                writes: false,
            },
            Param::Buffer {
                name: "hf".into(),
                form: &F16Form,
                writes: false,
            },
            Param::Buffer {
                name: "fp".into(),
                form: FP8_FORM,
                writes: false,
            },
            Param::Buffer {
                name: "ix".into(),
                form: U32_FORM,
                writes: false,
            },
            Param::Buffer {
                name: "out".into(),
                form: F32_FORM,
                writes: true,
            },
        ],
        stmts: vec![
            Stmt::Let {
                name: "t".into(),
                init: Expr::Call(Intrinsic::Lid, vec![]),
            },
            Stmt::Let {
                name: "pos".into(),
                init: idx("ix", v("t")),
            },
            Stmt::Let {
                name: "sum".into(),
                init: idx("bf", v("pos")),
            },
            Stmt::Assign {
                target: v("sum"),
                op: Some(BinOp::Add),
                value: idx("hf", bin(BinOp::Add, v("pos"), Expr::Int(0))),
            },
            Stmt::Assign {
                target: v("sum"),
                op: Some(BinOp::Add),
                value: idx("fp", v("pos")),
            },
            Stmt::Assign {
                target: idx("out", v("t")),
                op: None,
                value: v("sum"),
            },
        ],
        ret: None,
        helpers: vec![],
        lanes: 0,
    };

    let mut bf: Vec<u8> = [0.0f32, 1.5, -2.0, 3.0, 4.5]
        .iter()
        .flat_map(|&x| Bf16::from(x).0.to_le_bytes())
        .collect();
    let mut hf: Vec<u8> = [0.0f32, 0.5, 1.0, -0.5, 2.5]
        .iter()
        .flat_map(|&x| F16::from(x).0.to_le_bytes())
        .collect();
    let mut fp: Vec<u8> = [0.0f32, 2.0, 4.0, 1.5, -1.0]
        .iter()
        .map(|&x| E4M3::from(x).0)
        .collect();
    let mut ix: Vec<u8> = [0u32, 1, 2, 3]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let mut out = vec![0u8; 4 * 4];
    let args = [
        ArgVal::Buf {
            at: 0,
            skip: 1,
            form: BF16_FORM,
        },
        ArgVal::Buf {
            at: 1,
            skip: 1,
            form: &F16Form,
        },
        ArgVal::Buf {
            at: 2,
            skip: 1,
            form: FP8_FORM,
        },
        ArgVal::Buf {
            at: 3,
            skip: 0,
            form: U32_FORM,
        },
        ArgVal::Buf {
            at: 4,
            skip: 0,
            form: F32_FORM,
        },
    ];
    let grid = Grid {
        groups: 1,
        threads: 4,
    };
    run(
        &body,
        &args,
        &mut [&mut bf, &mut hf, &mut fp, &mut ix, &mut out],
        grid,
        4,
        Precision::EXACT,
    );
    let got: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(got, vec![4.0, 3.0, 4.0, 6.0]);
}
