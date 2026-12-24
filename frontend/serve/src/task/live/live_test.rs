use super::{companion, refuse, unshared};
use crate::start::Options;
use crate::task::{Pick, hooks, pick};

fn live(args: &str) -> Options {
    let mut o = Options::default();
    assert!(o.flag("--task", "live".into()).is_some());
    let mut it = args.split_whitespace().peekable();
    while let Some(f) = it.next() {
        let ok = match it.peek().filter(|v| !v.starts_with("--")) {
            Some(_) => o.flag(f, it.next().unwrap().into()).is_some(),
            None => o.switch(f),
        };
        assert!(ok, "{f}");
    }
    o
}

#[test]
fn live_flags() {
    let asr = |s: &str| live(&format!("--asr a {s}"));
    let mut o = asr("--tts t --tts-slots 2");
    assert!(o.live() && refuse(&o).is_ok() && pick(&o).unwrap().task == "live");
    assert!(o.flag("--tts-slots", "0".into()).is_none());
    assert!(o.flag("--asr-batch", "0".into()).is_none());
    assert!(refuse(&live("")).unwrap_err().contains("--asr"));
    for (args, want) in [
        ("--tune", "--tune"),
        ("--guided", "--guided"),
        ("--codec-path c", "needs --tts"),
        ("--live-tts-ahead-ms 300", "needs --tts"),
        ("--spec-len 4", "needs --draft or --mtp"),
        ("--draft-quant int4", "needs --draft or --mtp"),
        ("--draft d --prefix-marks 64", "--prefix-marks"),
        ("--peers 127.0.0.1:1,127.0.0.2:1", "ranks"),
    ] {
        assert!(refuse(&asr(args)).unwrap_err().contains(want), "{args}");
    }
    for (args, want) in [
        ("--draft d --spec-len 4 --draft-quant int4", "--draft"),
        ("--mtp auto --spec-adaptive --prefix-marks 64", "--mtp"),
        ("--draft auto --mtp 3", "--draft --mtp"),
    ] {
        let opt = asr(&format!("{args} --draft-head-dtype int4_g32"));
        let (e, want): (_, Vec<_>) = (pick(&opt).unwrap(), want.split(' ').collect());
        assert!(refuse(&opt).is_ok() && e.task == "live" && hooks(&opt, e).is_ok());
        assert!(matches!(e.pick, Pick::Given(f) if f == want));
    }
    let plain = asr("--draft-head-dtype int4_g32");
    assert!(hooks(&plain, pick(&plain).unwrap()).is_err());
    o.also.push(Options::default());
    assert!(unshared(&o).unwrap_err().contains("--also") && unshared(&Options::default()).is_ok());
    let dir = tessera_testkit::scratch("live-companion");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("codec.safetensors");
    std::fs::write(&file, b"ok").unwrap();
    let (d, f, cp) = (
        dir.display().to_string(),
        file.display().to_string(),
        "--codec-path",
    );
    let at = |k, v: &str, af| companion(&live(&format!("{k} {v}")), k, None, af);
    assert_eq!(at("--tts", &d, false).unwrap(), Some(dir.clone()));
    assert!(at("--tts", &f, false).unwrap_err().contains("directory"));
    assert_eq!(at(cp, &d, true).unwrap(), Some(dir));
    assert_eq!(at(cp, &f, true).unwrap(), Some(file));
    assert!(at(cp, "hf:bad", true).unwrap_err().contains("path"));
}
