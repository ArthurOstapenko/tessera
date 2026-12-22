//! Selection of CUDA decode for long batches of distinct slots.
use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
mod common;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, Rows, Segments};
use tessera_graph::{DType, Graph, Mask};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Pins, Site};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Arg, Compute, Device, Plan, Settings, Shape, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::with_bf16_x;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// Plans `g` with `rows` rows, `segments` slots, `ctx` keys.
fn plan(g: &Graph, ctx: u64, rows: u64, segments: u64, dev: &Device) -> Plan {
    let sizes = [(Context, ctx), (Rows, rows), (Segments, segments)];
    lower(g, 0, &sizes, dev).unwrap()
}

fn step<'a>(p: &'a Plan, rule: &str) -> Option<&'a Step> {
    p.steps.iter().find(|s| s.rule == rule)
}

#[test]
fn cuda_slot_io() {
    // One row per slot past 4096 keys keeps BF16-I/O flash.
    let g = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 256, true);
    let g = with_bf16_x(g);
    let pins = Pins::default().kept(FP8_FORM);
    let pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .on(common::igpu())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let p = plan(&g, 8192, 32, 32, &dev);
    let e = step(&p, "flash_sunk_cuda").unwrap().kernel.entry();
    assert_eq!(&*e, "cuda_flash_sunk_v2_256_fp8_xbf16_ybf16");
}

/// Flash grid blocks and the extra block argument.
fn flash_grid(p: &Plan) -> (usize, Arg) {
    let launch = step(p, "flash_sunk_cuda").unwrap().launches().remove(0);
    match launch.shape {
        Shape::Grid { across, .. } => (across, launch.args.last().unwrap().clone()),
        _ => panic!("flash takes a grid"),
    }
}

#[test]
fn cuda_mixed_spread() {
    let dev = Device::guess(&Settings::default()).on(common::igpu());
    let g = common::kept_graph_seqs(64, Mask::Causal, 8192, 2048, 128, false);
    let serial = common::with_knobs(&dev, &["flash_sunk_cuda:spread=0"]);
    // Spread adds one block per extra slot per head.
    for (segs, d, blocks, extra) in [(1, &dev, 32, 0), (64, &dev, 95, 63), (64, &serial, 32, 0)] {
        let got = flash_grid(&plan(&g, 8192, 2048, segs, d));
        assert_eq!(got, (blocks * 24, Arg::count(extra)), "segments={segs}");
    }
}

/// One step's Q, K, V, slots and positions.
fn rows_in(rng: &mut Noise, dim: usize, slots: Vec<u32>, positions: Vec<u32>) -> Vec<Tensor> {
    let n = slots.len();
    let mut fill = |shape: &[usize]| rng.scaled(shape, false, 0.35);
    vec![
        fill(&[n, 24, dim]),
        fill(&[n, 8, dim]),
        fill(&[n, 8, dim]),
        Tensor::u32(vec![n], slots),
        Tensor::u32(vec![n], positions),
    ]
}

/// Runs `steps` spread and serial: equal bits, near the interpreter.
fn spread_parity(
    settings: &Settings,
    (g, sizes): (&Graph, &[(DimName, u64)]),
    dev: &Device,
    steps: &[Vec<Tensor>],
    tol: (f32, f32),
) {
    let serial = common::with_knobs(dev, &["flash_sunk_cuda:spread=0"]);
    let p_spread = lower(g, 0, sizes, dev).unwrap();
    let p_serial = lower(g, 0, sizes, &serial).unwrap();
    let flash = |p: &Plan| {
        p.steps
            .iter()
            .any(|s| s.rule.starts_with("flash_sunk_cuda"))
    };
    assert!(flash(&p_spread) && flash(&p_serial));
    let mut spread = open(p_spread, settings).unwrap();
    let mut walk = open(p_serial, settings).unwrap();
    let mut store = Store::default();
    for (i, inputs) in steps.iter().enumerate() {
        let want = run_kept(g, &[], &mut store, 0, inputs).unwrap();
        let a = common::run_step(spread.as_mut(), inputs);
        let b = common::run_step(walk.as_mut(), inputs);
        let (a, b) = (a.floats().unwrap(), b.floats().unwrap());
        assert_eq!(
            common::bits(a),
            common::bits(b),
            "step {i}: spread and serial differ"
        );
        let w = want[0].floats().unwrap();
        let (cos, diff) = (cosine_f32(a, w), max_abs_diff(a, w));
        assert!(
            cos >= tol.0 && diff < tol.1,
            "step {i}: cos={cos:.6} diff={diff:.3e}"
        );
    }
}

#[test]
fn cuda_mixed_spread_parity() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g = common::kept_graph_seqs(40, Mask::Causal, 128, 128, 128, false);
    let sizes = [(Context, 128), (Rows, 128), (Segments, 64)];
    let platform = common::live_platform(&settings, &g, &sizes);
    if platform.bf16_tile().is_none() {
        return;
    }
    let native = platform.mxfp8_tile().is_some();
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(1781);
    // Fill 33 slots with 128 keys each.
    let mut steps: Vec<Vec<Tensor>> = (0..33u32)
        .map(|s| rows_in(&mut rng, 128, vec![s; 128], (0..128).collect()))
        .collect();
    // Decode rows first, in `Fair` order.
    let first: Vec<u32> = (0..32).chain([32; 96]).collect();
    let pos: Vec<u32> = [127; 32].into_iter().chain(0..96).collect();
    steps.push(rows_in(&mut rng, 128, first, pos));
    // A prompt first, then decodes inside its last block.
    let tail: Vec<u32> = [32; 100].into_iter().chain(0..28).collect();
    let pos: Vec<u32> = (0..100).chain([127; 28]).collect();
    steps.push(rows_in(&mut rng, 128, tail, pos));
    // Three slots in turn: more inner starts than extra blocks.
    let turns = (0..128u32).map(|r| r % 3).collect();
    let pos = (0..128u32).map(|r| 40 + r / 3).collect();
    steps.push(rows_in(&mut rng, 128, turns, pos));
    spread_parity(&settings, (&g, &sizes[..]), &dev, &steps, (0.9995, 2e-2));
    // FP8 D=128: a repeat takes the last extra rank.
    let (mut split, mut pos) = (Vec::new(), Vec::new());
    let runs8: &[(u32, u32, u32)] = &[
        (33, 0, 32),
        (34, 0, 32),
        (33, 32, 8),
        (34, 32, 8),
        (33, 40, 8),
        (35, 0, 8),
        (36, 0, 32),
    ];
    for &(s, from, n) in runs8 {
        split.extend(std::iter::repeat_n(s, n as usize));
        pos.extend(from..from + n);
    }
    let few = [(Context, 128), (Rows, 128), (Segments, 4)];
    let dev8 = dev
        .clone()
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let p8 = lower(&g, 0, &few, &dev8).unwrap();
    let entry = step(&p8, "flash_sunk_cuda").map(|s| s.kernel.entry());
    assert!(!native || entry.as_deref() == Some("cuda_flash_sunk_v2_128_fp8"));
    let one = rows_in(&mut rng, 128, split, pos);
    spread_parity(&settings, (&g, &few[..]), &dev8, &[one], (0.995, 8e-2));
    // FP8 D=256: 130 rows, one inner start at row 129.
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 130, 256, false);
    let sizes256 = [(Context, 256), (Rows, 130), (Segments, 2)];
    let fill = rows_in(&mut rng, 256, vec![1; 130], (0..130).collect());
    let slots: Vec<u32> = [0; 129].into_iter().chain([1]).collect();
    let late = rows_in(&mut rng, 256, slots, (0..130).collect());
    let p256 = lower(&g256, 0, &sizes256, &dev8).unwrap();
    let entry = step(&p256, "flash_sunk_cuda").map(|s| s.kernel.entry());
    assert!(!native || entry.as_deref() == Some("cuda_flash_sunk_v2_256_fp8"));
    let case = (&g256, &sizes256[..]);
    spread_parity(&settings, case, &dev8, &[fill, late], (0.995, 8e-2));
    // BF16 KV + BF16 I/O live parity across d=64/128/256.
    let pins = Pins::default()
        .kept(BF16_FORM)
        .site(Site::Attention, BF16_FORM)
        .outputs(BF16_FORM);
    let dev_bf = dev.with_compute(Compute::Bf16).pinned(pins);
    let sz_bf = [(Context, 128), (Rows, 72), (Segments, 2)];
    let sl: Vec<u32> = [0; 40].into_iter().chain([1; 32]).collect();
    let ps: Vec<u32> = (0..40).chain(0..32).collect();
    for (d, m) in [
        (64u64, Mask::Causal),
        (128, Mask::Back(31)),
        (256, Mask::Causal),
    ] {
        let e = format!("cuda_flash_sunk_v2_{d}_bf16_xbf16_ybf16");
        let g = common::kept_graph_seqs(2, m, 128, 72, d, false);
        let p = lower(&with_bf16_x(g.clone()), 0, &sz_bf, &dev_bf).unwrap();
        let got_e = step(&p, "flash_sunk_cuda").map(|s| s.kernel.entry());
        assert_eq!(got_e.as_deref(), Some(e.as_str()));
        let mut ins = rows_in(&mut rng, d as usize, sl.clone(), ps.clone());
        let want = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
        let q = BF16_FORM.pack(ins[0].floats().unwrap());
        ins[0] = Tensor::from_bytes(ins[0].shape.clone(), DType::Bf16, &q);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let out = open(p, &settings).unwrap().run(&vs).unwrap();
        let (got, w) = (out[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(cosine_f32(w, got) >= 0.999 && max_abs_diff(w, got) <= 3e-2);
    }
}

#[test]
fn decode_bounds() {
    let src = include_str!("../src/decode.cu");
    assert_eq!(bare_bounds(src, Backend::Cuda), 0);
    assert_eq!(bare_bounds(src, Backend::Rocm), 0);
}
