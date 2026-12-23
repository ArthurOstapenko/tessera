use crate::{Source, pin};

#[test]
fn parses_sources() {
    let upper = "0123456789ABCDEF0123456789ABCDEF01234567";
    let git = Source::parse(&format!("git+https://h/r.git#{upper}:a/b")).unwrap();
    let commit = upper.to_ascii_lowercase();
    let want =
        format!(r#"Git {{ url: "https://h/r.git", commit: "{commit}", folder: Some("a/b") }}"#);
    assert_eq!(format!("{git:?}"), want);
    assert_eq!(Source::parse("here").unwrap(), Source::Dir("here".into()));
    let bads = "git+https://h/r git+https://h/r#main https://h/r";
    let folders = ["", "/etc", "a/../../up", "tiny/"].map(|f| format!("git+x#{upper}:{f}"));
    for bad in bads.split(' ').chain(folders.iter().map(String::as_str)) {
        assert!(Source::parse(bad).is_err(), "{bad}");
    }
}

/// Tags and branches become commits, and folders open.
#[cfg(unix)]
#[test]
fn pins_and_opens_folders() {
    let repo = tessera_testkit::Scratch::new("git-pin");
    let script = r#"set -e; git init -q -b main; mkdir tiny; ln -s / out
        git config user.name t; git config user.email t@t
        echo '{"kind":"model","model":{"id":"old"}}' > tiny/model.json
        git add .; git commit -qm old; git tag -am v1 v1; git branch x/v1; git branch both
        git commit -q --allow-empty -m new; git tag both; git rev-parse HEAD~ HEAD"#;
    let mut sh = std::process::Command::new("sh");
    let out = sh.args(["-c", script]).current_dir(&*repo).output();
    let shas = String::from_utf8(out.unwrap().stdout).unwrap();
    let (old, new) = shas.trim().split_once('\n').unwrap();
    let at = |tail: &str| format!("git+file://{}#{tail}", repo.display());
    for (name, commit) in [("v1", old), ("x/v1", old), ("main", new), ("both", new)] {
        let pinned = pin(&at(&format!("{name}:tiny"))).unwrap();
        assert_eq!(pinned, at(&format!("{commit}:tiny")), "{name}");
        assert_eq!(pin(&pinned).unwrap(), pinned);
    }
    assert!(pin(&at("1")).is_err() && pin(&at(&old[..12])).is_err());
    let open = |tail: &str| crate::v2::open_source(&at(tail), Some(&repo.join("cache")));
    let bundle = open(&format!("{old}:tiny")).unwrap().unwrap();
    assert!(bundle.remote && bundle.model_id() == Some("old"));
    assert!(open(old).unwrap_err().to_string().contains(":<folder>"));
    for folder in ["gone", "out", "out/tmp", "tiny/model.json"] {
        let err = open(&format!("{old}:{folder}")).unwrap_err().to_string();
        assert!(err.contains("no such folder"), "{err}");
    }
}
