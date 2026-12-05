//! Selection of CUDA decode for long batches of distinct slots.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, Rows, Segments};
use tessera_graph::{DType, Graph, Mask, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Pins, Site};
use tessera_lower::{Arg, Compute, Device, Plan, Settings, Shape, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// A GB10-like integrated GPU.
fn sm_121() -> Platform {
    Platform {
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
        ..common::test_platform("cuda", "sm_121", 96 * 1024)
    }
}

/// Plans `g` with `rows` rows, `segments` slots, `ctx` keys.
fn plan(g: &Graph, ctx: u64, rows: u64, segments: u64, dev: &Device) -> Plan {
    let sizes = [(Context, ctx), (Rows, rows), (Segments, segments)];
    lower(g, 0, &sizes, dev).unwrap()
}

fn step<'a>(p: &'a Plan, rule: &str) -> Option<&'a Step> {
    p.steps.iter().find(|s| s.rule == rule)
}

/// Splits of the decode step `rule` chose.
fn splits(p: &Plan, rule: &str) -> usize {
    step(p, rule).unwrap().kernel.sizes()[4]
}

#[test]
fn cuda_slot_rows() {
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let g = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 128, false);
    let (dec, flash) = ("cuda_decode_sunk", "flash_sunk_cuda");
    // One row per slot stays on decode past 4096 keys.
    let p = plan(&g, 8192, 64, 64, &dev);
    assert_eq!(splits(&p, dec), 8);
    assert!(step(&plan(&g, 8192, 64, 32, &dev), flash).is_some());
    let mut dev_two = dev.clone();
    dev_two.knobs.parse("cuda_decode_sunk:slot_rows=2").unwrap();
    assert!(step(&plan(&g, 8192, 64, 32, &dev_two), dec).is_some());
    // Paged pools and tensor-core verify shapes keep flash.
    let mut dev_paged = dev.clone();
    dev_paged.kept = tessera_lower::kept::named("paged").unwrap();
    assert!(step(&plan(&g, 8192, 64, 64, &dev_paged), flash).is_some());
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    assert!(step(&plan(&g, 8192, 64, 64, &dev_fp8), flash).is_some());
    // Exact D=256 keeps listed attention.
    let g_256 = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 256, false);
    let p_256 = plan(&g_256, 8192, 64, 64, &dev);
    assert!(step(&p_256, dec).is_none());
    assert!(p_256.steps.iter().any(|s| s.rule.starts_with("listed")));
}

#[test]
fn cuda_slot_splits() {
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let dec = "cuda_decode_sunk";
    // 32 splits of 1024 keys reach 32768 keys.
    let g = common::kept_graph_seqs(64, Mask::Causal, 65_536, 64, 128, false);
    assert_eq!(splits(&plan(&g, 32_768, 64, 64, &dev), dec), 32);
    let p_long = plan(&g, 65_536, 64, 64, &dev);
    assert!(step(&p_long, dec).is_none());
    assert!(step(&p_long, "flash_sunk_cuda").is_some());
    // Tensor-core verify keeps its own split count.
    let dev_tc = dev
        .clone()
        .pinned(Pins::default().kept(FP8_FORM))
        .with_compute(Compute::Bf16);
    let g_tc = common::kept_graph_seqs(64, Mask::Causal, 32_768, 32, 128, false);
    let p_tc = plan(&g_tc, 32_768, 32, 32, &dev_tc);
    assert_eq!(splits(&p_tc, "cuda_decode_verify_tc"), 6);
}

#[test]
fn cuda_slot_io() {
    // One row per slot past 4096 keys keeps BF16-I/O flash.
    let mut g = common::kept_graph_seqs(64, Mask::Causal, 8192, 64, 256, true);
    g.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g.nodes {
        if matches!(node.op, Op::Input { port: 0, .. }) {
            node.ty.dtype = DType::Bf16;
        }
    }
    let pins = Pins::default()
        .kept(FP8_FORM)
        .site(Site::Attention, BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .on(sm_121())
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let p = plan(&g, 8192, 32, 32, &dev);
    let hit = step(&p, "flash_sunk_cuda").unwrap();
    assert_eq!(&*hit.kernel.entry(), "cuda_flash_sunk_256_fp8_xbf16_ybf16");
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
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let g = common::kept_graph_seqs(64, Mask::Causal, 8192, 2048, 128, false);
    // One prompt keeps 32 query blocks per head.
    assert_eq!(
        flash_grid(&plan(&g, 8192, 2048, 1, &dev)),
        (32 * 24, Arg::count(0))
    );
    // 63 more slots add 63 blocks per head.
    assert_eq!(
        flash_grid(&plan(&g, 8192, 2048, 64, &dev)),
        (95 * 24, Arg::count(63))
    );
    let mut serial = dev.clone();
    serial.knobs.parse("flash_sunk_cuda:spread=0").unwrap();
    assert_eq!(
        flash_grid(&plan(&g, 8192, 2048, 64, &serial)),
        (32 * 24, Arg::count(0))
    );
}

/// One step's Q, K, V, slots and positions.
fn rows_in(rng: &mut Noise, dim: usize, slots: Vec<u32>, positions: Vec<u32>) -> Vec<Tensor> {
    let n = slots.len();
    let mut fill = |shape: Vec<usize>| {
        let len = shape.iter().product();
        Tensor::f32(shape, (0..len).map(|_| rng.draw() * 0.35).collect())
    };
    vec![
        fill(vec![n, 24, dim]),
        fill(vec![n, 8, dim]),
        fill(vec![n, 8, dim]),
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
    let mut serial = dev.clone();
    serial.knobs.parse("flash_sunk_cuda:spread=0").unwrap();
    let (p_spread, p_serial) = (
        lower(g, 0, sizes, dev).unwrap(),
        lower(g, 0, sizes, &serial).unwrap(),
    );
    let flash = |p: &Plan| {
        p.steps
            .iter()
            .any(|s| s.rule.starts_with("flash_sunk_cuda"))
    };
    assert!(
        flash(&p_spread) && flash(&p_serial),
        "flash_sunk_cuda takes the launch"
    );
    let mut spread = open(p_spread, settings).unwrap();
    let mut walk = open(p_serial, settings).unwrap();
    let mut store = Store::default();
    for (i, inputs) in steps.iter().enumerate() {
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let want = run_kept(g, &[], &mut store, 0, inputs).unwrap();
        let a = spread.run(&views).unwrap().remove(0);
        let b = walk.run(&views).unwrap().remove(0);
        let (a, b) = (a.floats().unwrap(), b.floats().unwrap());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(a),
            bits(b),
            "step {i}: spread differs from serial passes"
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
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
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
    let mut first: Vec<u32> = (0..32).collect();
    first.extend([32; 96]);
    let mut pos = vec![127; 32];
    pos.extend(0..96);
    steps.push(rows_in(&mut rng, 128, first, pos));
    // A prompt first, then decodes inside its last block.
    let mut tail: Vec<u32> = vec![32; 100];
    tail.extend(0..28);
    let mut pos: Vec<u32> = (0..100).collect();
    pos.extend([127; 28]);
    steps.push(rows_in(&mut rng, 128, tail, pos));
    // Three slots in turn: more inner starts than extra blocks.
    let turns = (0..128u32).map(|r| r % 3).collect();
    let pos = (0..128u32).map(|r| 40 + r / 3).collect();
    steps.push(rows_in(&mut rng, 128, turns, pos));
    spread_parity(&settings, (&g, &sizes[..]), &dev, &steps, (0.9995, 2e-2));
    // FP8 D=128: a repeat takes the last extra rank.
    let (mut split, mut pos) = (Vec::new(), Vec::new());
    for (s, from, n) in [
        (33u32, 0u32, 32u32),
        (34, 0, 32),
        (33, 32, 8),
        (34, 32, 8),
        (33, 40, 8),
        (35, 0, 8),
        (36, 0, 32),
    ] {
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
    assert!(!native || entry.as_deref() == Some("cuda_flash_sunk_128_fp8"));
    let one = rows_in(&mut rng, 128, split, pos);
    spread_parity(&settings, (&g, &few[..]), &dev8, &[one], (0.995, 8e-2));

    // FP8 D=256: 130 rows, one inner start at row 129.
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 130, 256, false);
    let sizes256 = [(Context, 256), (Rows, 130), (Segments, 2)];
    let dev256 = dev
        .clone()
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let fill = rows_in(&mut rng, 256, vec![1; 130], (0..130).collect());
    let mut slots = vec![0u32; 129];
    slots.push(1);
    let late = rows_in(&mut rng, 256, slots, (0..130).collect());
    let p256 = lower(&g256, 0, &sizes256, &dev256).unwrap();
    let entry = step(&p256, "flash_sunk_cuda").map(|s| s.kernel.entry());
    assert!(!native || entry.as_deref() == Some("cuda_flash_sunk_256_fp8"));
    let case = (&g256, &sizes256[..]);
    spread_parity(&settings, case, &dev256, &[fill, late], (0.995, 8e-2));
}

#[test]
fn decode_knobs_and_scoping() {
    assert!(tessera_lower::knob_faults().is_empty());
    let dev = Device::guess(&Settings::default()).on(sm_121());
    let g = common::kept_graph_seqs(64, Mask::Causal, 32_768, 64, 128, false);
    let (dec, flash, tc) = (
        "cuda_decode_sunk",
        "flash_sunk_cuda",
        "cuda_decode_verify_tc",
    );

    // max_rows controls decode <-> flash handoff past long_keys.
    assert!(step(&plan(&g, 8192, 20, 1, &dev), flash).is_some());
    let mut d_up = dev.clone();
    d_up.knobs.parse("cuda_decode_sunk:max_rows=24").unwrap();
    assert!(step(&plan(&g, 8192, 20, 1, &d_up), dec).is_some());
    assert!(step(&plan(&g, 8192, 12, 1, &dev), dec).is_some());
    let mut d_dn = dev.clone();
    d_dn.knobs.parse("cuda_decode_sunk:max_rows=8").unwrap();
    assert!(step(&plan(&g, 8192, 12, 1, &d_dn), flash).is_some());

    // long_keys=0 unlocks max_rows below 4096 keys.
    assert!(step(&plan(&g, 2048, 20, 1, &dev), dec).is_some());
    let mut d_lk = dev.clone();
    d_lk.knobs.parse("cuda_decode_sunk:long_keys=0").unwrap();
    assert!(step(&plan(&g, 2048, 20, 1, &d_lk), flash).is_some());

    // grp_max_rows controls cuda_decode_verify_tc <-> flash_sunk_cuda.
    let dev_tc = dev
        .clone()
        .pinned(Pins::default().kept(FP8_FORM))
        .with_compute(Compute::Bf16);
    assert!(step(&plan(&g, 8192, 40, 1, &dev_tc), flash).is_some());
    let mut d_gup = dev_tc.clone();
    d_gup
        .knobs
        .parse("cuda_decode_sunk:grp_max_rows=48")
        .unwrap();
    assert!(step(&plan(&g, 8192, 40, 1, &d_gup), tc).is_some());
    assert!(step(&plan(&g, 8192, 20, 1, &dev_tc), tc).is_some());
    let mut d_gdn = dev_tc.clone();
    d_gdn
        .knobs
        .parse("cuda_decode_sunk:grp_max_rows=16")
        .unwrap();
    assert!(step(&plan(&g, 8192, 20, 1, &d_gdn), flash).is_some());

    // split_keys scales slot-decode split count and max supported keys.
    assert_eq!(splits(&plan(&g, 8192, 64, 64, &dev), dec), 8);
    let mut d_sk = dev.clone();
    d_sk.knobs.parse("cuda_decode_sunk:split_keys=512").unwrap();
    assert_eq!(splits(&plan(&g, 8192, 64, 64, &d_sk), dec), 16);
    assert!(step(&plan(&g, 20_480, 64, 64, &dev), dec).is_some());
    assert!(step(&plan(&g, 20_480, 64, 64, &d_sk), flash).is_some());

    // ROCm decode obeys max_rows and grp_max_rows.
    let rocm =
        Device::guess(&Settings::default()).on(common::test_platform("rocm", "gfx1151", 64 * 1024));
    let gr = common::kept_graph_seqs(2, Mask::Causal, 2048, 64, 128, false);
    assert!(step(&plan(&gr, 256, 20, 1, &rocm), "rocm_decode_sunk").is_none());
    let mut r_mr = rocm.clone();
    r_mr.knobs.parse("rocm_decode_sunk:max_rows=24").unwrap();
    assert!(step(&plan(&gr, 256, 20, 1, &r_mr), "rocm_decode_sunk").is_some());
    assert!(step(&plan(&gr, 1024, 40, 1, &rocm), "rocm_decode_sunk").is_none());
    let mut r_gr = rocm.clone();
    r_gr.knobs
        .parse("rocm_decode_sunk:grp_max_rows=48")
        .unwrap();
    assert!(step(&plan(&gr, 1024, 40, 1, &r_gr), "rocm_decode_sunk").is_some());

    // Plan Rows=10 drives rows=/chip= scoping on a 2*Rows (20-row) graph.
    let g2 = common::doubled_kept_graph(2, 8192, 64, 128);
    for (spec, want_dec) in [
        ("cuda_decode_sunk:max_rows=24,rows=10..10,chip=sm_121", true),
        (
            "cuda_decode_sunk:max_rows=24,rows=20..20,chip=sm_121",
            false,
        ),
        ("cuda_decode_sunk:max_rows=24,rows=10..10,chip=sm_89", false),
    ] {
        let mut d = dev.clone();
        d.knobs.parse(spec).unwrap();
        let p = plan(&g2, 8192, 10, 1, &d);
        assert_eq!(step(&p, dec).is_some(), want_dec, "{spec}");
    }
    let mut d_sp = dev.clone();
    d_sp.knobs
        .parse("cuda_decode_sunk:max_rows=24,rows=10..10")
        .unwrap();
    d_sp.knobs
        .parse("cuda_decode_sunk:splits=3,rows=10..10")
        .unwrap();
    assert_eq!(splits(&plan(&g2, 8192, 10, 1, &d_sp), dec), 3);

    for (spec, want_rocm) in [
        (
            "rocm_decode_sunk:max_rows=24,rows=10..10,chip=gfx1151",
            true,
        ),
        (
            "rocm_decode_sunk:max_rows=24,rows=20..20,chip=gfx1151",
            false,
        ),
    ] {
        let mut d = rocm.clone();
        d.knobs.parse(spec).unwrap();
        let p = plan(&g2, 256, 10, 1, &d);
        assert_eq!(step(&p, "rocm_decode_sunk").is_some(), want_rocm, "{spec}");
    }
}
