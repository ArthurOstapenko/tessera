//! Tests for pipelined CUDA BF16 Tensor-Core 3x3 near convolution.

use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Op};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Platform, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::neighbours;
use tessera_testkit::{Noise, cosine_f32, x_pair};

fn near_src(plan: &tessera_lower::Plan) -> Option<(u64, &'static str)> {
    let entry = "tessera_mm_bf128x128_near";
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == entry)?;
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!()
    };
    let src = text.0.into_iter().find(|s| !s.is_empty()).unwrap();
    Some((step.kernel.identity().1, src))
}

#[test]
fn cuda_near_bf16_knobs() {
    let (pixels, cin, seqs) = (130usize, 64usize, 2usize);
    let base = neighbours(&[Dim::bounded(Rows, 4)], [pixels as u64, 9, cin as u64]);
    let mut g = base.clone();
    g.entries[0].inputs[1].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 1, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    let pins = Pins::default().pin("w", BF16_FORM).activations(BF16_FORM);
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121".into(), "GB10".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    let dev = Device::default().on(plat).pinned(pins.clone());
    let run_id = |d: &Device, r: u64| near_src(&lower(&g, 0, &[(Rows, r)], d).unwrap());
    let has = |d: &Device, r: u64, def: &str| run_id(d, r).unwrap().1.contains(def);

    let (base_id, base_src) = run_id(&dev, seqs as u64).unwrap();
    assert!(base_src.contains("#define MM_NEAR_BLK 2"));
    assert!(base_src.contains("#define MM_NEAR_SWIZZLE 8"));
    assert!(base_src.contains("#define MM_NEAR_STORE_CS 1"));
    for (spec, want) in [
        ("fast_mm_bf16_near:min_blocks=1", "#define MM_NEAR_BLK 1"),
        ("fast_mm_bf16_near:swizzle=4", "#define MM_NEAR_SWIZZLE 4"),
        ("fast_mm_bf16_near:store_cs=0", "#define MM_NEAR_STORE_CS 0"),
    ] {
        let mut d = dev.clone();
        d.knobs.parse(spec).unwrap();
        let (id, src) = run_id(&d, seqs as u64).unwrap();
        assert_ne!(base_id, id);
        assert!(src.contains(want));
    }
    for gate in ["fast_mm_bf16_near:min_n=128", "fast_mm_bf16_near:min_m=512"] {
        let mut d = dev.clone();
        d.knobs.parse(gate).unwrap();
        assert!(run_id(&d, seqs as u64).is_none());
    }
    let mut scoped = dev.clone();
    let rule = "fast_mm_bf16_near:min_blocks=1,rows=200..400,chip=sm_121";
    scoped.knobs.parse(rule).unwrap();
    assert!(has(&scoped, 2, "#define MM_NEAR_BLK 1"));
    assert!(has(&scoped, 1, "#define MM_NEAR_BLK 2"));
    scoped.platform.arch = "sm_120".into();
    assert!(has(&scoped, 2, "#define MM_NEAR_BLK 2"));

    let Some(cuda) = runs().into_iter().find(|s| {
        let p = &Device::guess(s).platform;
        p.backend == "cuda" && p.bf16_tile().is_some()
    }) else {
        return;
    };
    let cdev = Device::guess(&cuda).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, seqs as u64)], &cdev).unwrap();
    assert!(near_src(&plan).is_some());
    let mut draws = Noise(0xBEA7);
    let ids = (0..pixels * 9)
        .map(|i| ((i / 9 + i % 9) % (pixels + 1)) as f32)
        .collect();
    let ids_t = Tensor::f32(vec![pixels, 9], ids);
    let wv: Vec<f32> = (0..cin * 9 * cin).map(|_| draws.draw() * 0.25).collect();
    let wr = BF16_FORM.pack(&wv);
    let (yr, yg) = x_pair(seqs * pixels, cin, true, &mut draws);
    let shape = vec![seqs, pixels, cin];
    let x_t = Tensor::f32(shape.clone(), vec![0.0; seqs * pixels * cin]);
    let yr = Tensor::f32(shape.clone(), yr.floats().unwrap().to_vec());
    let yg = Tensor::from_bytes(shape, DType::Bf16, yg.bytes());
    let rw = [
        ids_t.clone(),
        Tensor::f32(vec![cin, 9 * cin], BF16_FORM.unpack_all(&wr)),
    ];
    let want = run(&base, &rw, 0, &[x_t.clone(), yr]).unwrap().remove(1);
    let mut runner = open(plan, &cuda).unwrap();
    runner.load(0, ids_t.view()).unwrap();
    runner
        .load_weight(1, &Weight::Packed(BF16_FORM, wr))
        .unwrap();
    let got = runner.run(&[x_t.view(), yg.view()]).unwrap().remove(1);
    assert!(cosine_f32(got.floats().unwrap(), want.floats().unwrap()) > 0.9999);
}
