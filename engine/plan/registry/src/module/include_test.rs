use super::include::{quoted, resolve};

fn local(name: &str) -> Option<&'static str> {
    match name {
        "a.h" => Some("#include \"b.h\"\nint a;\n"),
        "b.h" => Some("int b;\n"),
        "loop.h" => Some("#include \"loop.h\"\n"),
        _ => None,
    }
}

fn run(text: &str) -> Result<Option<String>, String> {
    resolve(text, &local, &mut Vec::new())
}

#[test]
fn include_lines_resolve() {
    let text = "#include <metal_stdlib>\n#include \"a.h\"\nint k;\n";
    let want = "#include <metal_stdlib>\nint b;\nint a;\nint k;\n";
    assert_eq!(run(text).unwrap().as_deref(), Some(want));
    assert_eq!(run("#include <metal_stdlib>\nint k;\n").unwrap(), None);
    let table = run("#include <tessera/1/e4m3>\n").unwrap().unwrap();
    assert!(table.contains("FP8_LUT"));
    assert!(run("#include \"none.h\"\n").unwrap_err().contains("none.h"));
    assert!(run("#include <tessera/1/none>\n").is_err());
    assert!(run("#include \"loop.h\"\n").is_err());
    assert_eq!(quoted(text).collect::<Vec<_>>(), ["a.h"]);
}
