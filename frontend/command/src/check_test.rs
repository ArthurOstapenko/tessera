//! CLI regression tests for `check-kernels`.

use crate::check::{finish_outcome, report_json};
use tessera_engine::check::{CheckReport, KernelResult};

fn sample_kernel(error: Option<&str>) -> KernelResult {
    KernelResult {
        entry: "demo_k".into(),
        rule: "file".into(),
        kind: "file",
        dynamic_shared: 0,
        threads: 32,
        ptx_bytes: 64,
        stats: None,
        error: error.map(String::from),
    }
}

fn empty_report() -> CheckReport {
    let arch = "sm_121a".into();
    let (nvrtc, ptxas, kernels) = (Some("13.1".into()), None, Vec::new());
    CheckReport {
        arch,
        nvrtc,
        ptxas,
        kernels,
    }
}

fn run_args(args: &[&str]) -> Result<(), crate::source::Stop> {
    let owned: Vec<String> = args.iter().map(|s| (*s).into()).collect();
    let entry = crate::task::find("", "check-kernels").expect("check-kernels registered");
    (entry.call)(None, &owned, &mut *crate::task::terminal())
}

/// A fresh folder that holds each kernel file.
fn kernel_dir(name: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
    let dir = crate::source_test::fresh(name);
    for (file, text) in files {
        std::fs::write(dir.join(file), format!("{text}\n")).unwrap();
    }
    dir
}

fn assert_file_checks() {
    if !cfg!(feature = "cuda") {
        return;
    }
    let files = [
        (
            "good.cu",
            r#"extern "C" __global__ void ok_k(float* y) { y[0] = 1.0f; }"#,
        ),
        (
            "bad.cu",
            r#"extern "C" __global__ void bad_k(float* y) { y[0] = nope; }"#,
        ),
        ("empty.cu", "__device__ int helper(int x) { return x + 1; }"),
    ];
    let dir = kernel_dir(&format!("cli-check-{}", std::process::id()), &files);
    let check = |file: &str, more: &[&str]| {
        let path = dir.join(file).display().to_string();
        run_args(&[&["--file", &path, "--no-ptxas"], more].concat())
    };
    if check("good.cu", &["--entry", "ok_k", "--json"]).is_ok() {
        assert!(check("bad.cu", &[]).is_err() && check("empty.cu", &[]).is_err());
        assert!(check("good.cu", &["--entry", "missing"]).is_err());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn agrees_on_outcomes() {
    let (pass, fail) = (sample_kernel(None), sample_kernel(Some("compile failed")));
    for (kernels, ok) in [(vec![], false), (vec![pass], true), (vec![fail], false)] {
        let total = kernels.len();
        let report = CheckReport {
            kernels,
            ..empty_report()
        };
        let json = report_json(&report);
        assert!(json["ok"] == ok && json["total"] == total, "{json}");
        assert_eq!((report.ok(), finish_outcome(&report).is_ok()), (ok, ok));
    }
}

fn assert_fresh_cli() {
    let files = [
        (
            "helper.cuh",
            "#pragma once\n#include <tessera/1/core>\nstatic __device__ tessera::u32 bump(tessera::u32 x) { return x + 1u; }",
        ),
        (
            "trans_k.cu",
            "#include \"helper.cuh\"\nextern \"C\" __global__ void trans_k(tessera::u32* y) { y[0] = bump(y[0]); }",
        ),
        (
            "direct_k.cu",
            "#include <tessera/1/core>\nextern \"C\" __global__ void direct_k(tessera::u32* y) { y[0] += 1u; }",
        ),
        (
            "bad_imp.cu",
            "#include <tessera/1/no_such_hdr>\nextern \"C\" __global__ void bad_imp(int* y) { y[0] = 0; }",
        ),
    ];
    let dir = kernel_dir("cli-fresh-flat", &files);
    let exe = std::env::current_exe().expect("test exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", "check_test::fresh_cli_child", "--ignored"])
        .output()
        .expect("spawn child");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "fresh CLI child failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn run_fresh_case(cu: &std::path::Path, entry: &str, expect_missing: bool) {
    let path = cu.to_str().unwrap();
    let args = format!("check-kernels --file {path} --entry {entry} --no-ptxas --json");
    let args = crate::source_test::ws(&args);
    let res = crate::run(&args);
    let settings = tessera_frontend_settings::read();
    let cfg = tessera_engine::check::CheckConfig {
        run_ptxas: false,
        temp: settings.temp,
        ..tessera_engine::check::CheckConfig::default()
    };
    let rep = tessera_engine::check::check_file(cu, Some(entry), &cfg).unwrap();
    let err = rep.kernels[0].error.as_deref().unwrap_or("");
    assert!(!err.contains("no flattener is registered"), "{err}");
    if expect_missing {
        assert!(res.is_err() && err.contains("no_such_hdr"), "{err}");
    } else if rep.nvrtc.is_some() {
        assert!(res.is_ok() && rep.ok(), "{err}");
    }
}

#[test]
#[ignore = "spawned by rejects_bad_inputs for a fresh process"]
fn fresh_cli_child() {
    let dir = tessera_testkit::scratch("cli-fresh-flat");
    run_fresh_case(&dir.join("trans_k.cu"), "trans_k", false);
    run_fresh_case(&dir.join("direct_k.cu"), "direct_k", false);
    run_fresh_case(&dir.join("bad_imp.cu"), "bad_imp", true);
}

#[test]
fn rejects_bad_inputs() {
    let missing = tessera_testkit::scratch("cli-check-no-such.cu");
    let path = missing.to_string_lossy().into_owned();
    assert!(run_args(&["--file", &path, "--no-ptxas"]).is_err());
    assert!(run_args(&["--file", &path, "--arch", "sm_12é", "--no-ptxas"]).is_err());
    assert_file_checks();
    assert_fresh_cli();
}
