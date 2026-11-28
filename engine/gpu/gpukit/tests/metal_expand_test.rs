#![cfg(target_os = "macos")]

use tessera_gpukit::metal::expand;

/// Reference line-by-line expander matching original behavior.
fn reference_expand(label: &str, source: &str, includes: &[(&str, &str)]) -> String {
    let mut out = format!("#line 1 \"{label}\"\n");
    for (line_num, line) in (1_u32..).zip(source.split_inclusive('\n')) {
        let matched = line
            .trim()
            .strip_prefix("#include \"")
            .and_then(|r| r.split_once('"').map(|(n, _)| n))
            .filter(|n| n.ends_with(".metal"));
        if let Some(name) = matched {
            let content = includes.iter().find(|(n, _)| *n == name).unwrap().1;
            out.push_str(&reference_expand(
                &format!("include/{name}"),
                content,
                includes,
            ));
            out.push_str(&format!("#line {} \"{label}\"\n", line_num + 1));
        } else {
            out.push_str(line);
        }
    }
    out
}

#[test]
fn expand_parity() {
    let includes = [
        ("leaf.metal", "float leaf(float x) { return x; }\n"),
        ("no_nl.metal", "float bare() { return 1.0; }"),
        (
            "mid.metal",
            "// #include \"fake.metal\"\n  #include \"leaf.metal\"\n#include \"no_nl.metal\"\n",
        ),
    ];
    let cases = [
        "",
        "kernel void k() {}",
        "#include <metal_stdlib>\n#include \"other.h\"\nkernel void k() {}\n",
        "line1\n// #include \"missing.metal\"\n#include \"mid.metal\"\nline4\n",
        "  #include \"leaf.metal\" // trailing\n#include \"mid.metal\"\n",
        "#include \"no_nl.metal\"",
        "#define X 1\n#if X\n#include \"leaf.metal\"\n#endif\n",
    ];
    for source in cases {
        assert_eq!(
            expand(source, &includes),
            reference_expand("kernel.metal", source, &includes),
            "mismatch for {source:?}"
        );
    }
}
