use crate::source::Stop;
use crate::source_test::{fresh, ws};
use crate::teleport::{Mode, PathArg, classify_arg, inside, parse, platform, quote, run_with_sink};
use std::fs;
use std::os::unix::fs::PermissionsExt;

fn run_with_bin(host: &str, root: &str, bin: &str, command: &[String]) -> Result<(), Stop> {
    run_with_sink(host, root, bin, command, &mut *crate::task::terminal())
}

#[test]
fn maps_uname() {
    let arm = platform("Linux aarch64\n");
    assert_eq!(arm, Some(("aarch64-linux", "tesserax-linux-arm64")));
    assert_eq!(platform("Linux riscv64"), None);
    assert_eq!(quote("a'b"), r"'a'\''b'");
    assert_eq!(crate::teleport::root_word("$HOME/a"), r#""$HOME"'/a'"#);
    assert_eq!(crate::teleport::root_word("$(id)/$HOME"), "'$(id)/$HOME'");
}

#[test]
fn parses_modes() {
    let ok = |args: &str| parse(&ws(args)).unwrap();
    let run = |command: &str| Mode::Run {
        host: "a@h".into(),
        command: ws(command),
    };
    let copy = ok("--from dist a@h local").mode;
    assert_eq!(copy, Mode::Copy(ws("a@h local")));
    let flux = "--recipe flux2 serve --host 0.0.0.0";
    assert_eq!(ok(&format!("--host a@h {flux}")).mode, run(flux));
    let sep = ok("--host a@h --from d -- --from x");
    assert_eq!(sep.from.as_deref(), Some(std::path::Path::new("d")));
    assert_eq!(sep.mode, run("--from x"));

    for bad in [
        "--host a@h",
        "a@h --host b@h models",
        "--host -oProxyCommand=x m",
    ] {
        assert!(parse(&ws(bad)).is_err(), "{bad}");
    }
}

#[test]
fn classifies_paths() {
    let dir = fresh("teleport-classify");
    let file = dir.join("w.safetensors");
    fs::write(&file, b"ok").unwrap();
    let fstr = file.to_string_lossy();

    let out = dir.join("new.png");
    let keep = |s: &str| PathArg::Keep(s.into());
    let local = |prefix: &str, path: &std::path::Path, suffix: &str| PathArg::Local {
        prefix: prefix.into(),
        path: path.into(),
        suffix: suffix.into(),
    };
    for (arg, want) in [
        ("remote:/data/m".into(), keep("/data/m")),
        ("--model=remote:/data/m".into(), keep("--model=/data/m")),
        ("hf:org/repo".into(), keep("hf:org/repo")),
        (format!("local:{fstr}:0.8"), local("", &file, ":0.8")),
        (
            format!("--lora=local:{fstr}:0.5"),
            local("--lora=", &file, ":0.5"),
        ),
        (format!("local:{}", out.display()), local("", &out, "")),
    ] {
        assert_eq!(classify_arg(&arg).unwrap(), want, "{arg}");
    }
    assert!(classify_arg("local:").is_err() && classify_arg("remote:").is_err());
    assert!(inside("a") && inside("d/e") && !inside("/etc/x") && !inside("../x"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn exec_syncs_paths() {
    let dir = fresh("teleport-exec");
    let src_dir = dir.join("bundle");
    fs::create_dir_all(src_dir.join("sub")).unwrap();
    let input = dir.join("in.bin");
    fs::write(src_dir.join("sub/a.txt"), b"nested").unwrap();
    let out = dir.join("out/result.txt");
    let (root, bin) = (dir.join("root"), dir.join("mock.sh"));
    fs::write(
        &bin,
        "#!/bin/sh\nset -e\nif [ \"$1\" = fail ]; then exit 7; fi\n\
         f=\"${1%:0.8}\"; suf=\"${1#$f}\"\n\
         printf '%s|%s|%s|%s|%s' \"$(cat \"$f\")\" \"$suf\" \"$(cat \"$2/sub/a.txt\")\" \"$4\" \"$5\" > \"$3\"\n",
    )
    .unwrap();
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
    let mut cmd = vec![
        format!("local:{}:0.8", input.display()),
        format!("local:{}", src_dir.display()),
        format!("local:{}", out.display()),
        "remote:/r/path".into(),
        "hf:org/model".into(),
    ];
    let (rstr, bstr) = (root.to_string_lossy(), bin.to_string_lossy());
    // A second run overwrites the existing output file.
    for text in ["hello", "again"] {
        fs::write(&input, text).unwrap();
        run_with_bin("local", &rstr, &bstr, &cmd).unwrap();
        let got = fs::read_to_string(&out).unwrap();
        assert_eq!(got, format!("{text}|:0.8|nested|/r/path|hf:org/model"));
    }
    cmd[2] = format!("local:{}/x", input.display());
    let kept = run_with_bin("local", &rstr, &bstr, &cmd);
    assert_eq!(root.join("teleport/runs").read_dir().unwrap().count(), 1);
    assert!(matches!(kept, Err(Stop::Failed(e)) if e.contains("kept in local:")));
    let fail = run_with_bin("local", &rstr, &bstr, &ws("fail"));
    assert!(matches!(fail, Err(Stop::Code(7))));
    let _ = fs::remove_dir_all(&dir);
}
