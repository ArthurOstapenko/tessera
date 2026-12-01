use crate::product::{Product, Variant};
use tessera_codegen::ir::{BinOp, Body, Expr, Stmt};
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::MapStage;
use tessera_lower::sites::After;

fn sample(after: After) -> Product {
    Product {
        m: 16,
        n: 32,
        k: 64,
        form: F32_FORM,
        x_form: F32_FORM,
        out_form: F32_FORM,
        other_forms: Vec::new(),
        after,
        picked: None,
        near: None,
    }
}

fn dummy_body(adds: usize) -> Body {
    let mut expr = Expr::Float(1.0);
    for _ in 0..adds {
        expr = Expr::bin(BinOp::Add, expr, Expr::Float(2.0));
    }
    Body {
        entry: "t".into(),
        params: Vec::new(),
        stmts: vec![Stmt::Let {
            name: "x".into(),
            init: expr,
        }],
        ret: None,
        helpers: Vec::new(),
        lanes: 0,
    }
}

#[test]
fn trip_cache_separates_chains() {
    let key: Variant = ("test_trip", 1, "f32", "f32", "f32", 0, 0, 0);
    let p0 = sample(After::default());
    let p1 = sample(After {
        stages: vec![MapStage::Scale(2.0)],
        sum: 0,
    });
    let mut builds = 0;
    let ops0 = p0.trip(key, || {
        builds += 1;
        dummy_body(1)
    });
    let ops0_hit = p0.trip(key, || {
        builds += 1;
        dummy_body(9)
    });
    assert_eq!(builds, 1);
    assert_eq!(ops0.float, ops0_hit.float);

    let ops1 = p1.trip(key, || {
        builds += 1;
        dummy_body(4)
    });
    let ops1_hit = p1.trip(key, || {
        builds += 1;
        dummy_body(9)
    });
    assert_eq!(builds, 2);
    assert_eq!(ops1.float, ops1_hit.float);
    assert_ne!(ops0.float, ops1.float);
    assert_ne!(p0.load_key(), p1.load_key());
    assert_ne!(p0.key_with(1u32), p0.key_with(2u32));
}
