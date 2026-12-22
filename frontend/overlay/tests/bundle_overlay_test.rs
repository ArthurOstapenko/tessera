use std::path::Path;
use std::sync::Arc;
use tessera_bundle::{Bundle, Weights, apply_overlays, prepare_bundle};
use tessera_bundle_core::testing::St;
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::form::{F32_FORM, named};
use tessera_engine::shared::Swiglu;
use tessera_engine::{
    Engine, Graph, MoeShard, Norm, Parts, PathSeg, Pick, Pins, Recipe, Row, Settings, Stack, Weight,
};
use tessera_overlay::{OverlayFile, OverlaySpec};
use tessera_testkit::{Noise, Scratch, cosine_f32, weights};
use tessera_tokenize::hf::Hf;

fn toy(graph: Graph, held: Vec<Weight>, pins: Pins) -> Bundle {
    let tok = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"b":1}}}"#;
    Bundle {
        graph,
        weights: Weights::Held(held),
        pins: Some(pins),
        tokenizer: Hf::from_json(tok.as_bytes()).unwrap(),
        chat: None,
        stop: Vec::new(),
        config: None,
        ple: None,
        vision: None,
        audio: None,
    }
}

#[test]
fn merges_and_rewrites() {
    let mut cfg = Config::toy(1, 8);
    let d = 32usize;
    cfg.stack = Stack::sized([32, d as u64, 2, 4, 8, 64], 1, 8);
    cfg.kv_heads = 4;
    cfg.tied = false;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let make_f32 = || {
        weights(&graph, &mut Noise(7))
            .into_iter()
            .map(Weight::Floats)
            .collect::<Vec<_>>()
    };
    let q_form = named("q8_0").unwrap();
    let make_q = || {
        weights(&graph, &mut Noise(7))
            .into_iter()
            .map(|t| {
                let v = t.floats().unwrap();
                if t.view().shape().len() == 2 {
                    Weight::Packed(q_form, q_form.pack(v))
                } else {
                    Weight::Floats(t)
                }
            })
            .collect::<Vec<_>>()
    };

    let (mut q, mut a, mut b) = (
        vec![0.0f32; d * 2],
        vec![0.0f32; 2 * d],
        vec![0.0f32; d * 2],
    );
    (q[0], q[d + 1], a[0], a[d + 1], b[0], b[3]) = (1.0, 1.0, 0.5, -0.25, 2.0, 1.5);
    let ov = tessera_testkit::scratch("bundle_overlay_mixed.safetensors");
    let mut st = St::default();
    st.f32("layers.0.attention.wo.weight.Q", &[d, 2], &q);
    st.f32("layers.0.attention.wo.weight.s", &[], &[4.0]);
    st.f32("layers.1.self_attn.o_proj.lora_A.weight", &[2, d], &a);
    st.f32("layers.1.self_attn.o_proj.lora_B.weight", &[d, 2], &b)
        .write(&ov);
    let specs = [OverlaySpec::new(&ov, 1.0)];
    assert_eq!(OverlayFile::open(&specs[0]).unwrap().entries().len(), 2);
    let mk = |w, p| toy(graph.clone(), w, p);
    let parse = |s: &str| OverlaySpec::parse(s).unwrap();
    let merged = apply_overlays(mk(make_f32(), Pins::all(F32_FORM)), &specs).unwrap();
    assert_eq!(merged.graph.weights.len(), graph.weights.len());
    let forced_graph = parse(&format!("path={},apply=graph", ov.display()));
    let on_f32 = apply_overlays(mk(make_f32(), Pins::all(F32_FORM)), &[forced_graph]).unwrap();
    assert_eq!(on_f32.graph.weights.len(), graph.weights.len() + 4);
    let mut q_pins = Pins::all(F32_FORM);
    for w in &graph.weights {
        if w.ty.shape.rank() == 2 {
            q_pins = q_pins.pin(&PathSeg::dotted(&w.path), q_form);
        }
    }
    let forced_merge = parse(&format!("path={},apply=merge", ov.display()));
    assert!(apply_overlays(mk(make_q(), q_pins.clone()), &[forced_merge]).is_err());
    let rep = tessera_testkit::scratch("bundle_overlay_rep.safetensors");
    let o_proj = "layers.1.self_attn.o_proj.weight";
    St::default()
        .f32(o_proj, &[d, d], &vec![0.1f32; d * d])
        .write(&rep);
    let cleared = apply_overlays(
        mk(make_q(), q_pins.clone()),
        &[specs[0].clone(), OverlaySpec::new(&rep, 1.0)],
    )
    .unwrap();
    // Replace on layer 1 clears prior LoRA graph ops.
    assert_eq!(cleared.graph.weights.len(), graph.weights.len() + 2);
    let plain = mk(make_q(), q_pins.clone());
    let rewritten = apply_overlays(mk(make_q(), q_pins), &specs).unwrap();
    assert_eq!(rewritten.graph.weights.len(), graph.weights.len() + 4);
    let run = |b: Bundle| -> Vec<f32> {
        let recipe = Recipe {
            pins: b.pins.unwrap(),
            ..Recipe::default()
        };
        let settings = Settings {
            backend: Pick::Cpu,
            ..Settings::default()
        };
        let mut eng = Engine::open(b.graph, 8, &recipe, &settings).unwrap();
        b.weights.each(|at, w| eng.load_weight(at, w)).unwrap();
        let r = Row {
            slot: 0,
            token: 1,
            position: 0,
        };
        eng.last_logits(&[r]).unwrap().0
    };
    let (lhs, rhs, base) = (run(merged), run(rewritten), run(plain));
    let cos = cosine_f32(&lhs, &rhs);
    assert!(cos > 0.998, "cos={cos}");
    let delta = rhs
        .iter()
        .zip(&base)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(delta > 0.05, "overlay had no effect: max delta={delta}");
}

fn scaled(g: &Graph, nv: &[&str], sc: &[(&str, f32)]) -> Bundle {
    let f = named("nvfp4").unwrap();
    let mut p = nv.iter().fold(Pins::all(F32_FORM), |p, n| p.pin(n, f));
    for &(k, v) in sc {
        Arc::make_mut(&mut p.input_scales).insert(k.into(), v);
    }
    let w = g.weights.iter().zip(weights(g, &mut Noise(7)));
    let w = w
        .map(
            |(gw, t)| match nv.contains(&PathSeg::dotted(&gw.path).as_str()) {
                true => Weight::Packed(f, f.pack(t.floats().unwrap())),
                false => Weight::Floats(t),
            },
        )
        .collect();
    toy(g.clone(), w, p)
}

fn spectral(d: &Path, file: &str, q: &str, side: &str, dim: usize) -> OverlaySpec {
    let p = d.join(file);
    let mut st = St::default();
    st.f32(q, &[dim, 1], &vec![1.0; dim]);
    st.f32(&q.replace(".Q", ".s"), &[], &[3.0]).write(&p);
    let s = format!("path={},mode=spectral,side={side},apply=graph", p.display());
    OverlaySpec::parse(&s).unwrap()
}

fn lora(d: &Path, stem: &str, k: usize, n: usize, mode: &str) -> OverlaySpec {
    let p = d.join(format!("{stem}.safetensors"));
    let mut st = St::default();
    st.f32(&format!("{stem}.lora_A.weight"), &[2, k], &vec![0.1; 2 * k]);
    st.f32(&format!("{stem}.lora_B.weight"), &[n, 2], &vec![0.1; 2 * n]);
    st.write(&p);
    let s = format!("path={},mode=lora,apply={mode}", p.display());
    OverlaySpec::parse(&s).unwrap()
}

#[test]
fn overlay_repack_scales() {
    let mut c = Config::toy(1, 8);
    c.stack = Stack::sized([64, 64, 1, 4, 32, 128], 1, 8);
    (c.kv_heads, c.tied) = (4, false);
    let g = stepper::<Norm, Swiglu>(&c);
    let dot = |s: &str| {
        let f = |w: &tessera_engine::graph::Weight| PathSeg::dotted(&w.path);
        g.weights.iter().map(f).find(|p| p.ends_with(s)).unwrap()
    };
    let (o, gate) = (dot(".o"), dot(".gate"));
    let (down, up) = (dot(".down"), dot(".up"));
    let (pt, d) = (Parts::even(1), Scratch::new("bundle_scale_ov"));
    let prep = |nv: &[&str], sc: &[(&str, f32)], ov: Vec<OverlaySpec>, hd: Option<&str>| {
        let b = scaled(&g, nv, sc);
        prepare_bundle(b, ov, None, hd, &pt, MoeShard::Ep).unwrap()
    };
    let got = |b: &Bundle, a: &str, k: &str| {
        let s = &b.pins.as_ref().unwrap().input_scales;
        [s.get(a).copied(), s.get(k).copied()]
    };
    let (stem, q) = (format!("{o}.weight"), format!("{o}.weight.Q"));
    let (og, gg, dg, ug) = (o.as_str(), gate.as_str(), down.as_str(), up.as_str());
    let right = spectral(&d, "right.safetensors", &q, "right", 128);
    let left = spectral(&d, "left.safetensors", &q, "left", 64);
    let b = prep(&[og, gg], &[(og, 0.5), (gg, 0.25)], vec![right], None);
    assert_eq!(got(&b, og, gg), [None, Some(0.25)]);
    let b = prep(&[og, gg], &[(og, 0.5), (gg, 0.25)], vec![left], None);
    assert_eq!(got(&b, og, gg), [Some(0.5), Some(0.25)]);
    let ls = lora(&d, &stem, 128, 64, "graph");
    let b = prep(&[og, gg], &[(og, 0.5), (gg, 0.25)], vec![ls], None);
    assert_eq!(got(&b, og, gg), [Some(0.5), Some(0.25)]);
    let ms = lora(&d, &format!("{down}.weight"), 128, 64, "merge");
    let b = prep(&[], &[(dg, 0.5), (ug, 0.25)], vec![ms], None);
    assert_eq!(got(&b, dg, ug), [None, Some(0.25)]);
    let rep = d.join("head.safetensors");
    let mut st = St::default();
    st.f32("head.weight", &[64, 64], &[0.1; 4096]).write(&rep);
    let (rp, hs) = (OverlaySpec::new(&rep, 1.0), [("head", 0.5), (gg, 0.25)]);
    let b = prep(&["head", gg], &hs, vec![rp.clone()], None);
    assert_eq!(got(&b, "head", gg), [None, Some(0.25)]);
    let b = prep(&[gg], &hs, vec![], Some("nvfp4"));
    assert_eq!(got(&b, "head", gg), [None, Some(0.25)]);
    let b = prep(&["head", gg], &hs, vec![rp], Some("nvfp4"));
    let head = [PathSeg::Field("head".into())];
    assert_eq!(b.pins.as_ref().unwrap().form(&head).name(), "nvfp4");
    assert_eq!(got(&b, "head", gg), [None, Some(0.25)]);
}

#[test]
fn host_embed_overlay() {
    use tessera_engine::{PleConfig, PleRowFormat, kimi_k31};
    let c = kimi_k31::Config::kimi_k31_small();
    let g = kimi_k31::stepper_host_embed::<kimi_k31::Moe>(&c);
    let (v, h) = (c.stack.vocab as usize, c.stack.hidden as usize);
    let ov = tessera_testkit::scratch("bundle_host_embed_ov.safetensors");
    let mut st = St::default();
    st.f32("embed.weight", &[v, h], &vec![0.1f32; v * h])
        .write(&ov);
    let ple = PleConfig::direct(ov.clone(), 0, PleRowFormat::F32, v, h, 4);
    for extra in ["", ",tensor=embed"] {
        let held = weights(&g, &mut Noise(7))
            .into_iter()
            .map(Weight::Floats)
            .collect();
        let mut b = toy(g.clone(), held, Pins::all(F32_FORM));
        b.ple = Some(ple.clone());
        let s = OverlaySpec::parse(&format!("path={},mode=replace{extra}", ov.display())).unwrap();
        assert!(apply_overlays(b, &[s]).is_err());
    }
}

#[test]
fn swap_factors() {
    use std::fs::File;
    use std::time::{Duration, UNIX_EPOCH};
    use tessera_engine::{Model, Tensor, ideogram46};
    use tessera_overlay::adapters::{Archive, Dynamic};
    use tessera_overlay::merge::SliceOp;
    let dir = tessera_testkit::Scratch::new("cached-adapter");
    let g = ideogram46::step_program(&ideogram46::Config::small());
    let pins = Pins::all(F32_FORM);
    let at = |stem: &str| {
        g.weights
            .iter()
            .position(|w| PathSeg::dotted(&w.path) == stem)
            .map(|n| (n, SliceOp::Full))
            .into_iter()
            .collect()
    };
    let adapter = |name: &str, rows, cols| {
        let path = dir.join(format!("{name}.safetensors"));
        let mut a = vec![0.; cols];
        a[0] = 1.;
        let mut b = vec![0.; rows];
        b[0] = 1.;
        let [down, up] = ["A", "B"].map(|ab| format!("{name}.lora_{ab}.weight"));
        St::default()
            .f32(&down, &[1, cols], &a)
            .f32(&up, &[rows, 1], &b)
            .write(&path);
        OverlaySpec::new(path, 1.)
    };
    let mut specs = [
        adapter("input_proj", 128, 32),
        adapter("final_linear", 32, 128),
    ];
    let plan = |s: &[OverlaySpec]| Dynamic::new(&g, pins.clone(), s, at).unwrap();
    let d = plan(&specs);
    let (graph, layout) = d.graph(&g).unwrap();
    let settings = Settings {
        backend: Pick::Cpu,
        ..Default::default()
    };
    let mut m = Model::open(
        graph,
        &Recipe {
            pins: layout,
            ..Default::default()
        },
        &settings,
    )
    .unwrap();
    let root = dir.join("packed");
    let archive = |key, limit| Archive::new(&root, limit, &dir, key, &g, &pins).unwrap();
    let save = |a: &Archive| {
        let mut writer = a.writer().unwrap().unwrap();
        for (i, mut t) in weights(&g, &mut Noise(7)).into_iter().enumerate() {
            t.bytes_mut().fill(0);
            writer.push(i as u32, &Weight::Floats(t)).unwrap();
        }
        writer.finish().unwrap();
    };
    let arch = archive("ink", u64::MAX);
    save(&arch);
    assert!(arch.restore(&mut m).unwrap());
    let args = [
        Tensor::f32(vec![1, 128], vec![0.; 128]),
        Tensor::f32(vec![1, 32], vec![1.; 32]),
        Tensor::f32(vec![128], vec![0.; 128]),
        Tensor::f32(vec![9 * 128], vec![0.; 9 * 128]),
        Tensor::u32(vec![2, 3], vec![0; 6]),
        Tensor::u32(vec![2, 2], vec![0, 2, 0, 2]),
    ];
    let mut run = |multiplier| {
        specs[1].scale = multiplier;
        let mut next = plan(&specs);
        assert!(next.compatible(&d));
        if multiplier < 0. {
            next.prepare().unwrap();
            assert_eq!(next.prepared_bytes(), next.bytes());
        }
        next.load(&mut m).unwrap();
        m.run(&args).unwrap()[0].floats().unwrap()[0]
    };
    let first = run(1.);
    assert!(first > 10.);
    assert_eq!(run(-0.5), -0.5 * first);
    assert_eq!(run(1.), first);
    let mut half = plan(&specs).bf16();
    half.prepare().unwrap();
    assert_eq!(half.prepared_bytes() * 2, d.bytes());
    assert!(!half.compatible(&d));
    let path = std::fs::read_dir(&root)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|s| s == "tessera-weights-v1"))
        .unwrap();
    let mut data = std::fs::read(&path).unwrap();
    *data.last_mut().unwrap() ^= 1;
    std::fs::write(&path, &data).unwrap();
    assert!(!arch.restore(&mut m).unwrap());
    std::fs::write(&path, &data[1..]).unwrap();
    assert!(!arch.restore(&mut m).unwrap());
    // Held locks skip the write. Stale temp files are replaced.
    let lock = File::open(root.join(".tessera-weights.lock")).unwrap();
    lock.lock().unwrap();
    assert!(arch.writer().unwrap().is_none());
    drop(lock);
    std::fs::write(root.join(".tessera-weights.pending"), b"stale").unwrap();
    save(&arch);
    // Room for two: restoring `ink` makes `a` the oldest.
    let [a, b] = ["a", "b"].map(|key| archive(key, 2 * data.len() as u64));
    save(&a);
    for entry in std::fs::read_dir(&root).unwrap().flatten() {
        let age = UNIX_EPOCH + Duration::from_secs(1 + u64::from(entry.path() != path));
        let file = File::options().write(true).open(entry.path()).unwrap();
        file.set_modified(age).unwrap();
    }
    assert!(arch.restore(&mut m).unwrap());
    save(&b);
    let kept = [&arch, &a, &b].map(|x| x.restore(&mut m).unwrap());
    assert_eq!(kept, [true, false, true]);
}
