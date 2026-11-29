use tessera_graph::{DimName, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Settings, View, lower};
use tessera_models::glm53_vision::{Config, MERGED, vision_program};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
use tessera_trace::Linear;

fn shape_of(ty: &TensorType, dims: &[tessera_graph::Dim]) -> Vec<u64> {
    ty.shape
        .0
        .iter()
        .map(|e| e.value(dims, &|_| None).unwrap())
        .collect()
}

fn path_name(segs: &[PathSeg]) -> String {
    segs.iter()
        .map(|s| match s {
            PathSeg::Field(f) => f.clone(),
            PathSeg::Index(i) => i.to_string(),
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Released GLM-5.3 vision graph has 347 weights and expected shapes.
#[test]
fn released_weight_inventory() {
    let cfg = Config::glm53(8000);
    let g = vision_program::<Linear>(&cfg);
    assert_eq!(g.weights.len(), 347);
    let find = |name: &str| {
        g.weights
            .iter()
            .find(|w| path_name(&w.path) == name)
            .unwrap_or_else(|| panic!("missing weight {name}"))
    };
    assert_eq!(shape_of(&find("patch_proj").ty, &g.dims), [1024, 1176]);
    assert_eq!(shape_of(&find("blocks.0.qkv").ty, &g.dims), [3072, 1024]);
    assert_eq!(shape_of(&find("blocks.23.q_norm").ty, &g.dims), [64]);
    assert_eq!(shape_of(&find("downsample").ty, &g.dims), [4096, 4096]);
    assert_eq!(shape_of(&find("merger.down").ty, &g.dims), [6144, 10_240]);
}

/// Lowered host execution matches interpreter and isolates packed images.
#[test]
fn small_vision_matches_interp() {
    let cfg = Config::small();
    let g = vision_program::<Linear>(&cfg);
    let ws = weights(&g, &mut Noise(41));
    let merged = 4usize;
    let pdim = cfg.patch_dim() as usize;
    let mut rng = Noise(99);
    let patches: Vec<f32> = (0..merged * 4 * pdim).map(|_| rng.draw() * 2.0).collect();
    let mut rot = Vec::with_capacity(merged * 4 * 3);
    for blk in 0..merged {
        let img_blk = blk % 2;
        for (dr, dc) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
            rot.extend_from_slice(&[dr, img_blk as u32 * 2 + dc, 0]);
        }
    }
    // Two packed 2-merged-token images: [0, 8) and [8, 16).
    let mut bounds = Vec::with_capacity(merged * 4 * 2);
    for i in 0..merged * 4 {
        let (b0, b1) = if i < 8 { (0u32, 8u32) } else { (8u32, 16u32) };
        bounds.extend_from_slice(&[b0, b1]);
    }
    let inputs = [
        Tensor::f32(vec![merged, 4, pdim], patches.clone()),
        Tensor::u32(vec![merged, 4, 3], rot.clone()),
        Tensor::u32(vec![merged, 4, 2], bounds.clone()),
    ];
    let want = run(&g, &ws, 0, &inputs).unwrap();
    let want_f = want[0].floats().unwrap();
    assert_eq!(want[0].shape, [merged, cfg.out_hidden as usize]);

    // Perturbing image 1 must not alter image 0 outputs.
    let mut patches2 = patches;
    for x in &mut patches2[8 * pdim..] {
        *x = -*x + 5.0;
    }
    let alt = run(
        &g,
        &ws,
        0,
        &[
            Tensor::f32(vec![merged, 4, pdim], patches2),
            Tensor::u32(vec![merged, 4, 3], rot),
            Tensor::u32(vec![merged, 4, 2], bounds),
        ],
    )
    .unwrap();
    let half = 2 * cfg.out_hidden as usize;
    assert_eq!(&alt[0].floats().unwrap()[..half], &want_f[..half]);
    assert_ne!(&alt[0].floats().unwrap()[half..], &want_f[half..]);

    // Lowered host plan matches CPU interpreter closely.
    let settings = Settings::default();
    let sizes: Vec<(DimName, u64)> = vec![(MERGED, merged as u64)];
    let plan = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<View<'_>> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let got_f = got[0].floats().unwrap();
    let scale = want_f.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let (rel, cos) = (
        max_abs_diff(got_f, want_f) / scale,
        cosine_f32(got_f, want_f),
    );
    assert!(rel < 1e-4 && cos > 0.99999, "rel {rel:e} cos {cos}");
}
