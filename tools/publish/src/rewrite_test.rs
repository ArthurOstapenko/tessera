use std::collections::BTreeMap;

use crate::rewrite::{Moves, Rewritten, rewrite_all};

fn moved(src: &str, module: &str, dir: &str) -> Rewritten {
    let names = BTreeMap::from([
        ("tessera_graph".to_string(), "crate::graph".to_string()),
        ("tessera_trace".to_string(), "crate::trace".to_string()),
    ]);
    let include = |old: &str| Some(format!("up/{old}"));
    let moves = Moves {
        module,
        names: &names,
        dir,
        include: &include,
    };
    rewrite_all(src, &moves).unwrap()
}

#[test]
fn paths_move_inside() {
    let src = "use tessera_graph::{Graph, shard};\nfn f(x: ::tessera_graph::G) { crate::a(); quote!(#t ::tessera_trace::W); include_str!(\"k.cu\"); }";
    let want = "use crate::graph::{Graph, shard};\nfn f(x: crate::graph::G) { crate::lower::a(); quote!(#t crate::trace::W); include_str!(\"up/k.cu\"); }";
    assert_eq!(moved(src, "lower", "").text, want);
}

#[test]
fn aliases_drop() {
    let src = "extern crate self as tessera_trace;\nuse crate::{self as tessera_trace, *};\nfn g() { a::tessera_graph::x(); $crate::m!(); }";
    let want = "\nuse crate::trace::{ *};\nfn g() { a::tessera_graph::x(); $crate::trace::m!(); }";
    assert_eq!(moved(src, "trace", "").text, want);
}

#[test]
fn manifest_dirs_and_exports() {
    let src = "static T: Dir = include_dir!(\"$CARGO_MANIFEST_DIR/platforms\");\n#[macro_export]\nmacro_rules! rule { () => {} }";
    let got = moved(src, "platform", "src/gpu/platform");
    assert!(
        got.text
            .contains("$CARGO_MANIFEST_DIR/src/gpu/platform/platforms")
    );
    assert_eq!(got.exports, ["rule"]);
}

#[test]
fn finds_external_submods() {
    let src = r#"
        mod common;
        #[cfg(test)]
        pub(crate) mod extra;
        #[path = "alt/file.rs"]
        mod custom;
        #[cfg_attr(unix, path = "u.rs")]
        #[cfg_attr(windows, allow(dead_code), path = "w.rs")]
        mod plat;
        mod outer { mod inner; }
        fn f() { mod in_fn; }
        wrap! { #[path = "mac.rs"] mod in_macro; }
    "#;
    let got = moved(src, "m", "");
    let summary: Vec<_> = got
        .submods
        .iter()
        .map(|s| {
            (
                s.inline.clone(),
                s.paths.clone(),
                s.uncond_path,
                s.name.as_str(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (vec![], vec![], false, "common"),
            (vec![], vec![], false, "extra"),
            (vec![], vec!["alt/file.rs".into()], true, "custom"),
            (vec![], vec!["u.rs".into(), "w.rs".into()], false, "plat"),
            (vec!["outer".into()], vec![], false, "inner"),
            (vec![], vec![], false, "in_fn"),
            (vec![], vec!["mac.rs".into()], true, "in_macro"),
        ]
    );
}
