use crate::{
    Apply, EntryKind, LoraOffer, LoraSpec, Mode, OverlayConfig, OverlayFile, OverlayOffer,
    OverlaySpec, Side,
};
use serde_json::json;
use std::path::{Path, PathBuf};
use tessera_bundle as _;
use tessera_bundle_core::testing::{ScaledOffer, St, slice};
use tessera_checkpoint::testing::{bf16_bytes, floats};
use tessera_checkpoint::{File, Offer, Stored, Torch};

fn sf(path: &Path, items: &[(&str, &[usize], &[f32])]) {
    let mut st = St::default();
    for (name, shape, vals) in items {
        st.f32(name, shape, vals);
    }
    st.write(path);
}

fn base_file() -> Box<dyn Offer> {
    let path = tessera_testkit::scratch("overlay_base.safetensors");
    let bf16_ten = bf16_bytes(&[1.0; 10]);
    let at = |s: &str| format!("transformer_blocks.0.attn.{s}.weight");
    let single = "single_transformer_blocks.0.attn.to_out.weight";
    let mut st = St::default();
    for s in ["to_q", "to_k", "to_v"] {
        st.f32(&at(s), &[2, 2], &[1.0; 4]);
    }
    st.f32(&at("norm_q"), &[2], &[1.0, 2.0]);
    st.f32("norm_out.linear.weight", &[4, 2], &[0.0; 8]);
    st.raw(single, "BF16", &[5, 2], &bf16_ten);
    st.raw("proj_out.weight", "BF16", &[5, 2], &bf16_ten);
    st.write(&path);
    Box::new(File::open(&path).unwrap())
}

/// Builds a PyTorch zip holding `{key: {"Q": Tensor, "s": f64}}`.
fn write_spectral_pt(name: &str, key: &str, shape: [u32; 2], q: &[f32], s: f64) -> PathBuf {
    let text = |p: &mut Vec<u8>, s: &str| {
        p.push(b'X');
        p.extend((s.len() as u32).to_le_bytes());
        p.extend(s.as_bytes());
    };
    let int = |p: &mut Vec<u8>, v: u32| {
        p.push(b'J');
        p.extend(v.to_le_bytes());
    };
    let mut pkl = b"\x80\x02}".to_vec();
    text(&mut pkl, key);
    pkl.push(b'}');
    text(&mut pkl, "Q");
    pkl.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
    text(&mut pkl, "storage");
    pkl.extend(b"ctorch\nFloatStorage\n");
    text(&mut pkl, "0");
    text(&mut pkl, "cpu");
    int(&mut pkl, q.len() as u32);
    pkl.extend(b"tQ");
    int(&mut pkl, 0);
    pkl.push(b'(');
    int(&mut pkl, shape[0]);
    int(&mut pkl, shape[1]);
    pkl.extend(b"t(");
    int(&mut pkl, shape[1]);
    int(&mut pkl, 1);
    pkl.extend(b"t\x89ccollections\nOrderedDict\n)RtRs");
    text(&mut pkl, "s");
    pkl.push(b'G');
    pkl.extend(s.to_be_bytes());
    pkl.extend(b"ss.");
    let files = [("data.pkl", pkl), ("data/0", floats(q))];
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for (file, body) in &files {
        let at = out.len() as u32;
        let full = format!("spec/{file}");
        let mut h = 0x0403_4b50u32.to_le_bytes().to_vec();
        h.extend([0u8; 14]);
        h.extend((body.len() as u32).to_le_bytes().repeat(2));
        h.extend((full.len() as u16).to_le_bytes());
        h.resize(30, 0);
        out.extend(&h);
        out.extend(full.as_bytes());
        out.extend(body);
        let mut central = 0x0201_4b50u32.to_le_bytes().to_vec();
        central.extend([0u8; 2]);
        central.extend(&h[4..30]);
        central.resize(42, 0);
        central.extend(at.to_le_bytes());
        dir.extend(central);
        dir.extend(full.as_bytes());
    }
    let mut end = 0x0605_4b50u32.to_le_bytes().to_vec();
    end.extend([0u8; 4]);
    end.extend((files.len() as u16).to_le_bytes().repeat(2));
    end.extend((dir.len() as u32).to_le_bytes());
    end.extend((out.len() as u32).to_le_bytes());
    end.extend([0u8; 2]);
    out.extend(dir);
    out.extend(end);
    tessera_testkit::stage(&format!("{name}.pt"), &out)
}

#[test]
fn merges_flux2_loras() {
    assert_eq!(LoraSpec::parse("a.safetensors:0.5").unwrap().scale, 0.5);
    assert!(LoraSpec::parse("a.safetensors:NaN").is_err());

    let p1 = tessera_testkit::scratch("overlay_lora_bfl.safetensors");
    let qkv = |s: &str| format!("diffusion_model.double_blocks.0.img_attn.qkv.lora_{s}.weight");
    let fin = |s: &str| format!("diffusion_model.final_layer.adaLN_modulation.1.lora_{s}.weight");
    let qn = "diffusion_model.double_blocks.0.img_attn.norm.query_norm.diff";
    sf(
        &p1,
        &[
            (&qkv("A"), &[1, 2], &[1.0, 2.0]),
            (&qkv("B"), &[6, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            (qn, &[2], &[0.5, -0.5]),
            (&fin("A"), &[1, 2], &[1.0, 1.0]),
            (&fin("B"), &[4, 1], &[10.0, 20.0, 30.0, 40.0]),
        ],
    );
    let p2 = tessera_testkit::scratch("overlay_lora_meta.safetensors");
    let q = |s: &str| format!("transformer.transformer_blocks.0.attn.to_q.lora_{s}.weight");
    let single = |s: &str| format!("lora_unet_single_blocks_0_linear2.{s}");
    let alpha = json!({"transformer.lora_alpha": 1.0}).to_string();
    let mut st = St::default();
    st.meta(json!({ "lora_adapter_metadata": alpha }));
    st.f32(&q("A"), &[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    st.f32(&q("B"), &[2, 2], &[2.0, 0.0, 0.0, 2.0]);
    st.f32(&single("lora_down.weight"), &[1, 2], &[1.0, 1.0]);
    st.f32(&single("lora_up.weight"), &[5, 1], &[2.0; 5]);
    st.f32(&single("alpha"), &[], &[0.5]).write(&p2);
    let specs = [LoraSpec::new(p1, 1.0), LoraSpec::new(p2, 0.5)];
    let merged = LoraOffer::open(base_file(), &specs).unwrap();
    let fl = |n: &str| merged.floats(n).unwrap();
    let at = |s: &str| format!("transformer_blocks.0.attn.{s}.weight");
    let to_out = "single_transformer_blocks.0.attn.to_out.weight";
    assert_eq!(fl(&at("to_q")), [2.5, 3.0, 3.0, 5.5]);
    assert_eq!(fl(&at("to_k")), [4.0, 7.0, 5.0, 9.0]);
    assert_eq!(fl(&at("norm_q")), [1.5, 1.5]);
    let norm_out = [30.0, 30.0, 40.0, 40.0, 10.0, 10.0, 20.0, 20.0];
    assert_eq!(fl("norm_out.linear.weight"), norm_out);
    assert!(merged.filed(to_out).is_none() && merged.filed("proj_out.weight").is_some());
    assert_eq!(merged.packed(to_out).unwrap(), bf16_bytes(&[1.5; 10]));

    let bad = tessera_testkit::scratch("overlay_lora_bad.safetensors");
    let dora = "transformer.transformer_blocks.0.attn.to_q.dora_scale";
    sf(&bad, &[(dora, &[2], &[1.0, 1.0])]);
    assert!(LoraOffer::open(base_file(), &[LoraSpec::new(bad, 1.0)]).is_err());
}

#[test]
fn merges_spectral_and_replace() {
    let base_path = tessera_testkit::scratch("overlay_spec_base.safetensors");
    let w14 = "layers.14.attention.wo.weight";
    let w15 = "layers.15.attention.wo.weight";
    let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut st = St::default();
    st.f32(w14, &[3, 2], &w);
    st.raw(w15, "BF16", &[3, 2], &bf16_bytes(&w));
    st.write(&base_path);
    // Scale output row 0 by 4x via spectral Q.
    let pt = write_spectral_pt("overlay_spec_edit", w14, [3, 1], &[1.0, 0.0, 0.0], 4.0);
    let s = Torch::open(&pt).unwrap().scalar(&format!("{w14}.s"));
    assert_eq!(s, Some(4.0));
    let file = OverlayFile::open(&OverlaySpec::new(&pt, 1.0)).unwrap();
    assert!(matches!(
        file.entries()[0].kind,
        EntryKind::Spectral {
            dim: 3,
            rank: 1,
            alpha: 3.0,
            ..
        }
    ));

    let rep = tessera_testkit::scratch("overlay_replace.safetensors");
    sf(&rep, &[(w15, &[3, 2], &[9.0; 6])]);
    let merged = OverlayOffer::open(
        Box::new(File::open(&base_path).unwrap()),
        &[OverlaySpec::new(pt, 1.0), OverlaySpec::new(rep, 1.0)],
    )
    .unwrap();
    assert_eq!(merged.floats(w14).unwrap(), [4.0, 8.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(merged.packed(w15).unwrap(), bf16_bytes(&[9.0; 6]));
}

#[test]
fn parses_overlay_specs() {
    let raw = vec![
        "path=a.pt,mode=spectral,tensor=*.wo.*,scale=0.5,side=right,apply=graph;b.safetensors:0.25"
            .into(),
    ];
    let cfg = OverlayConfig::parse_all(&raw).unwrap();
    assert_eq!(cfg.overlays.len(), 2);
    assert_eq!(cfg.overlays[0].mode, Mode::Spectral);
    assert_eq!(cfg.overlays[0].tensor.as_deref(), Some("*.wo.*"));
    assert_eq!(cfg.overlays[0].side, Some(Side::Right));
    assert_eq!(cfg.overlays[0].apply, Apply::Graph);
    assert_eq!(OverlayConfig::parse_all(&[cfg.describe()]).unwrap(), cfg);
    let lora = OverlayConfig::parse_loras(&["a.safetensors:0.5".into()]).unwrap();
    assert_eq!(lora.overlays[0].mode, Mode::Lora);
    assert!(OverlayConfig::parse_all(&["off".into(), "a.pt".into()]).is_err());
    assert!(OverlaySpec::parse("path=a.pt,mode=replace,scale=2").is_err());
    assert!(OverlaySpec::parse("path=a.pt,mode=lora,side=right").is_err());

    let base = tessera_testkit::scratch("overlay_sq_base.safetensors");
    let wo = "layers.0.attention.wo.weight";
    sf(&base, &[(wo, &[2, 2], &[1.0, 2.0, 3.0, 4.0])]);
    // Bare Q/s bound via tensor= with explicit side=left vs side=right.
    let bare = tessera_testkit::scratch("overlay_bare_spec.safetensors");
    sf(&bare, &[("Q", &[2, 1], &[1.0, 0.0]), ("s", &[], &[3.0])]);
    let spec = |side| {
        OverlaySpec::parse(&format!(
            "path={},mode=spectral,tensor={wo},side={side}",
            bare.display()
        ))
        .unwrap()
    };
    let left = OverlayOffer::open(Box::new(File::open(&base).unwrap()), &[spec("left")]).unwrap();
    let right = OverlayOffer::open(Box::new(File::open(&base).unwrap()), &[spec("right")]).unwrap();
    assert_eq!(left.floats(wo).unwrap(), [3.0, 6.0, 3.0, 4.0]);
    assert_eq!(right.floats(wo).unwrap(), [3.0, 2.0, 9.0, 4.0]);

    // PEFT multi-adapter key and mixed replace+adapter rejection.
    let peft = tessera_testkit::scratch("overlay_peft.safetensors");
    let (pa, pb) = (
        "layers.0.attention.wo.lora_A.default.weight",
        "layers.0.attention.wo.lora_B.default.weight",
    );
    sf(
        &peft,
        &[(pa, &[1, 2], &[1.0, 0.0]), (pb, &[2, 1], &[2.0, 0.0])],
    );
    let f =
        OverlayFile::open(&OverlaySpec::parse_lora(&peft.display().to_string()).unwrap()).unwrap();
    assert!(matches!(f.entries(), [e] if matches!(e.kind, EntryKind::LowRank { rank: 1, .. })));

    let mixed = tessera_testkit::scratch("overlay_mixed_bad.safetensors");
    let wd = "layers.0.attention.wo.diff";
    sf(
        &mixed,
        &[(wo, &[2, 2], &[1.0; 4]), (wd, &[2, 2], &[0.5; 4])],
    );
    assert!(OverlayFile::open(&OverlaySpec::new(&mixed, 1.0)).is_err());
}

#[test]
fn rejects_view_overlay() {
    use crate::{GraphOverlay, apply_overlays, merge::SliceOp};
    use tessera_engine::form::{F32_FORM, named};
    use tessera_engine::{Op, PathSeg, Pins, ds41};
    let g = ds41::stepper::<ds41::Moe>(&ds41::Config::ds41_small());
    let at = |s: &str| {
        g.weights
            .iter()
            .position(|w| PathSeg::dotted(&w.path).ends_with(s))
            .unwrap()
    };
    let (wo, wq) = (at(".wo_a"), at(".wq_a"));
    assert!(g.matmul_weights()[wo] && !g.direct_matmul_weights()[wo]);
    assert!(g.matmul_weights()[wq] && g.direct_matmul_weights()[wq]);
    let ov = |w| GraphOverlay::LowRank {
        weight: w as u32,
        rank: 2,
        scale: 1.0,
    };
    let err = apply_overlays(&g, &[ov(wo)]).unwrap_err();
    assert!(err.error.message.contains("direct matmul"), "{err}");
    let app = apply_overlays(&g, &[ov(wq)]).unwrap();
    let base = g.weights.len() as u32;
    assert_eq!(app.weights.len(), g.weights.len() + 2);
    assert!(app.nodes.len() > g.nodes.len());
    assert!(
        [base, base + 1]
            .iter()
            .all(|&id| app.nodes.iter().any(|n| n.op == Op::Weight(id)))
    );
    for (tag, idx, ok) in [("wo", wo, false), ("wq", wq, true)] {
        let dim = |i: usize| {
            g.weights[idx].ty.shape.0[i]
                .value(&g.dims, &|_| None)
                .unwrap() as usize
        };
        let (n, k) = (dim(0), dim(1));
        let p = tessera_testkit::scratch(&format!("overlay_view_{tag}.safetensors"));
        let stem = PathSeg::dotted(&g.weights[idx].path);
        let (ka, kb) = (
            format!("{stem}.lora_A.weight"),
            format!("{stem}.lora_B.weight"),
        );
        let (va, vb) = (vec![1.0; 2 * k], vec![1.0; n * 2]);
        sf(&p, &[(&ka, &[2, k], &va), (&kb, &[n, 2], &vb)]);
        let q8 = named("q8_0").unwrap();
        for (ap, pins) in [("graph", Pins::all(F32_FORM)), ("auto", Pins::all(q8))] {
            let sp =
                OverlaySpec::parse(&format!("path={},mode=lora,apply={ap}", p.display())).unwrap();
            let res = crate::plan(&g, pins, &[sp], |s| {
                (s == stem)
                    .then_some((idx, SliceOp::Full))
                    .into_iter()
                    .collect()
            });
            assert_eq!(res.is_ok(), ok, "{tag} apply={ap}");
        }
    }
}

#[test]
fn overlay_drops_input_scale() {
    let rep = tessera_testkit::scratch("overlay_scale_rep.safetensors");
    sf(&rep, &[("a.weight", &[2, 2], &[3.0; 4])]);
    let sl = |n: &str| slice(n, [2, 2], Stored::F32);
    let (a, b) = ("a.weight", "b.weight");
    let sc = [(a, 0.5), (b, 0.25)];
    let m = ScaledOffer::named(vec![sl(a), sl(b)], &sc);
    let m = OverlayOffer::open(Box::new(m), &[OverlaySpec::new(rep, 1.0)]).unwrap();
    let g = |n: &str| m.input_scale(n);
    assert_eq!([g(a), g(b), g("missing")], [None, Some(0.25), None]);
}

#[test]
fn lokr_merge() {
    let base = tessera_testkit::scratch("lokr_base.safetensors");
    sf(&base, &[("a.weight", &[4, 4], &[1.0; 16])]);
    let full = tessera_testkit::scratch("lokr_full.safetensors");
    sf(
        &full,
        &[
            ("diffusion_model.a.lokr_w1", &[2, 2], &[1.0, 2.0, 0.0, 3.0]),
            ("diffusion_model.a.lokr_w2", &[2, 2], &[2.0, 0.0, 1.0, 4.0]),
            ("diffusion_model.a.alpha", &[], &[1e10]),
        ],
    );
    let spec = OverlaySpec::parse_lora(&full.to_string_lossy()).unwrap();
    let offer = OverlayOffer::open(Box::new(File::open(&base).unwrap()), &[spec]).unwrap();
    let got = offer.floats("a.weight").unwrap();
    let want = [
        3.0, 1.0, 5.0, 1.0, 2.0, 5.0, 3.0, 9.0, 1.0, 1.0, 7.0, 1.0, 1.0, 1.0, 4.0, 13.0,
    ];
    assert_eq!(got, want);

    let dec = tessera_testkit::scratch("lokr_dec.safetensors");
    sf(
        &dec,
        &[
            ("a.lokr_w1", &[2, 2], &[1.0, 0.0, 0.0, 1.0]),
            ("a.lokr_w2_a", &[2, 1], &[2.0, 4.0]),
            ("a.lokr_w2_b", &[1, 2], &[1.0, 3.0]),
            ("a.alpha", &[], &[0.5]),
        ],
    );
    let dspec = OverlaySpec::parse_lora(&dec.to_string_lossy()).unwrap();
    let doffer = OverlayOffer::open(Box::new(File::open(&base).unwrap()), &[dspec]).unwrap();
    let dgot = doffer.floats("a.weight").unwrap();
    let dwant = [
        2.0, 4.0, 1.0, 1.0, 3.0, 7.0, 1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 1.0, 3.0, 7.0,
    ];
    assert_eq!(dgot, dwant);
}
