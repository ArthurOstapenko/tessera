use super::expand::expand;

const INCLUDES: &[(&str, &str)] = &[
    ("outer.metal", "#include \"inner.metal\"\nfloat outer();\n"),
    ("inner.metal", "float inner();\n"),
];

/// Sources and their exact expansions.
const CASES: &[(&str, &str)] = &[
    (
        "line1\n#include \"outer.metal\"\nline3\n",
        "#line 1 \"kernel.metal\"\nline1\n#line 1 \"include/outer.metal\"\n\
         #line 1 \"include/inner.metal\"\nfloat inner();\n#line 2 \"include/outer.metal\"\n\
         float outer();\n#line 3 \"kernel.metal\"\nline3\n",
    ),
    (
        "#include <metal_stdlib>\n#include \"other.h\"\nkernel void k() {}\n",
        "#line 1 \"kernel.metal\"\n#include <metal_stdlib>\n#include \"other.h\"\nkernel void k() {}\n",
    ),
    (
        "// #include \"missing.metal\"\n  #include \"inner.metal\" // note\n",
        "#line 1 \"kernel.metal\"\n// #include \"missing.metal\"\n\
         #line 1 \"include/inner.metal\"\nfloat inner();\n#line 3 \"kernel.metal\"\n",
    ),
    (
        "#include \"inner.metal\"",
        "#line 1 \"kernel.metal\"\n#line 1 \"include/inner.metal\"\nfloat inner();\n\
         #line 2 \"kernel.metal\"\n",
    ),
];

#[test]
fn includes_expand() {
    for &(source, want) in CASES {
        assert_eq!(expand(source, INCLUDES), want, "source {source:?}");
    }
}

#[test]
#[should_panic(expected = "unknown include")]
fn unknown_include_panics() {
    expand("#include \"missing.metal\"\n", INCLUDES);
}
