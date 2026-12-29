//! The tiled matmul against the CPU interpreter, on the GPU.

// The other matmul rules come from here.
use tessera_kernels as _;

use tessera_codegen::trellis;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};

mod common;
use common::{linear, noise};
use tessera_gpukit::platform::Platform;
use tessera_graph::F16;
use tessera_linear::{BF16, PARTS, SCHEDULES, Schedule};
use tessera_lower::form::{BF16_FORM, LOADS, named};
use tessera_lower::{Compute, Device, Pins, Settings, Weight, lower, select};
use tessera_rule_cases::testing::{codes as code_bytes, names};
use tessera_run::open;
use tessera_run_device::testing::{emulations, host, runs};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// A device on `platform` that can only choose schedule `name`.
fn only(name: &str, settings: &Settings, platform: &Platform) -> Device {
    let others = SCHEDULES
        .iter()
        .chain(&PARTS)
        .chain(&BF16)
        .filter(|s| s.name != name);
    let bar = |d: Device, s: &Schedule| LOADS.iter().fold(d, |d, f| d.without(f.suffixed(s.name)));
    let device = Device::guess(settings).on(platform.clone());
    others.fold(device.favoring("tiled"), bar)
}

/// The platform a runner for `settings` reports.
fn platform(settings: &Settings) -> Platform {
    let plan = lower(&linear(4, 4), 0, &[(Rows, 1)], &Device::guess(settings)).unwrap();
    open(plan, settings).unwrap().platform()
}

/// The sums one output of `plan`'s only step gathers.
fn terms(plan: &tessera_lower::Plan) -> tessera_lower::Terms {
    let step = &plan.steps[0];
    let tessera_lower::Source::Made(body) = step.kernel.source() else {
        panic!("a generated kernel");
    };
    let launch = step.kernel.launches(step).remove(0);
    let mut params = std::collections::HashMap::new();
    for (param, arg) in body.params.iter().zip(&launch.args) {
        let tessera_codegen::ir::Param::Scalar { name, ty } = param else {
            continue;
        };
        let value = match ty {
            tessera_codegen::ir::Ty::F32 => arg.f32().map(f64::from),
            _ => arg.u32().map(f64::from),
        };
        let value = value.unwrap_or_else(|| panic!("{arg:?} is not a scalar"));
        params.insert(name.clone(), value);
    }
    tessera_lower::terms(&body, &params).expect("every loop bound is a parameter")
}

/// Calibrate reads the ways to time each schedule.
#[test]
fn ways_list_schedules() {
    let device = Device::guess(&host());
    let picked = select(&linear(72, 50), 0, &[(Rows, 37)], &device).unwrap();
    assert_eq!(picked.ways["tiled"].len(), SCHEDULES.len());
}

#[test]
fn tiles_match_cpu() {
    let mut draws = Noise(29);
    // Sizes off the block, on it, beyond it, over bands.
    let sizes = [
        (1, 3, 4),
        (37, 50, 72),
        (64, 64, 64),
        (600, 40, 64),
        (256, 512, 1024),
    ];
    let runs = emulations();
    let platforms: Vec<Platform> = runs.iter().map(platform).collect();
    for (m, n, k) in sizes {
        let g = linear(k, n);
        let x = noise(vec![m as usize, k as usize], &mut draws);
        for form in common::forms(k as usize) {
            // The reference sees the weights in the kernel's stored form.
            let w = noise(vec![n as usize, k as usize], &mut draws);
            let rounded = form.roundtrip(w.floats().unwrap());
            let weights = [Tensor::f32(w.shape.clone(), rounded)];
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            // bf16 weights also multiply from parts.
            let parts = PARTS.iter().filter(|_| form.name() == BF16_FORM.name());
            let cases = || runs.iter().zip(&platforms).cycle();
            let listed = SCHEDULES.iter().zip(cases()).chain(parts.zip(cases()));
            for (schedule, (settings, platform)) in listed {
                let is_parts = PARTS.contains(schedule);
                if is_parts && platform.bf16_tile().is_none() {
                    continue;
                }
                // The host skips the largest size and the timing.
                let host = settings.gpu().is_none();
                if host && (m, n, k) == sizes[sizes.len() - 1] {
                    continue;
                }
                let device = only(schedule.name, settings, platform).pinned(Pins::all(form));
                let plan = lower(&g, 0, &[(Rows, m)], &device).unwrap();
                let name = form.suffixed(schedule.name);
                assert_eq!(names(&plan), [name]);
                let terms = terms(&plan);
                let mut runner = open(plan, settings).unwrap();
                runner.load(0, weights[0].view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                let (xs, ws) = (x.floats().unwrap(), weights[0].floats().unwrap());
                let bound = terms.matmul(&runner.precision(), xs, ws, k as usize);
                let label = format!("{m}x{n}x{k} {name} on {}", runner.device());
                assert!(off <= bound, "{label}: off by {off:e}, allowed {bound:e}");
                // A bound past the outputs themselves says nothing.
                let outs = want[0].floats().unwrap().iter();
                let most = outs.fold(0.0f32, |m, v| m.max(v.abs()));
                let small = bound < most / 10.0;
                assert!(small, "{label}: {bound:e} against outputs of {most:e}");
                if host {
                    eprintln!("{label}: off by {off:.2e} of {bound:.2e}");
                    continue;
                }
                let seconds = runner.run_timed(&[x.view()]).unwrap()[0];
                let rate = 2.0 * (m * n * k) as f64 / seconds / 1e12;
                eprintln!("{label}: {rate:.2} TFLOP/s, off by {off:.2e} of {bound:.2e}");
            }
        }
    }
}

#[test]
fn codes_match_decode() {
    let g = linear(512, 256);
    let mut draws = Noise(3);
    let (inp, out) = (512, 256);
    // Rotated files add f16 `suh` and `svh` after the codes.
    let forms = "k2 k3 k4 k2_rot k4_rot k3_mul1 k3_mul1_rot k2_pmcgx k3_pmcgx_rot k4_pmcgx_rot";
    for name in forms.split(' ') {
        let (turned, k) = (name.ends_with("_rot"), name[1..2].parse::<usize>().unwrap());
        let codes = named(&format!("trellis_{}", name.trim_end_matches("_rot"))).unwrap();
        let entries = code_bytes(out * inp * k / 8, &mut draws);
        let mut bytes = trellis::packed(inp, out, 1, &entries);
        let mut form = codes;
        if turned {
            let scale =
                (0..inp + out).flat_map(|i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes());
            bytes.extend(scale);
            form = named(&format!("{}_rot", codes.name())).unwrap();
        }
        let weights = [Tensor::f32(vec![out, inp], form.unpack_all(&bytes))];
        // Few rows take lane or fused kernels, many the tiled.
        let mut cases = Vec::new();
        for settings in runs() {
            for rows in [3usize, 40] {
                cases.push((settings.clone(), rows, false));
                if turned && rows == 3 {
                    cases.push((settings.clone(), rows, true));
                }
            }
        }
        for (settings, rows, fused) in cases {
            let x = noise(vec![rows, inp], &mut draws);
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let mut device = Device::guess(&settings).pinned(Pins::all(form));
            // With no memory to widen into, host plans read codes.
            device.platform.host_memory = 0;
            if fused {
                device = device.favoring("turned");
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            let names = names(&plan);
            let reads = |n: &&str| n.contains(codes.name());
            assert!(names.iter().any(reads), "{names:?} read the codes");
            if fused {
                assert_eq!(names, [codes.suffixed("turned")]);
            }
            let mut runner = open(plan, &settings).unwrap();
            let (compiled, made) = runner.compiled();
            assert_eq!(compiled, made, "{}: every tree compiles", form.name());
            let packed = Weight::Packed(form, bytes.clone());
            runner.load_weight(0, &packed).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos > 0.99999, "{}, {rows} rows: cos {cos}", form.name());
        }
    }
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let (inp, out) = (512usize, 256usize);
    let g = linear(inp as u64, out as u64);
    let mut draws = Noise(41);
    let books = ["", "_mul1", "_pmcgx"];
    for (book, k) in books.iter().flat_map(|b| [2, 3, 4].map(|k| (b, k))) {
        let codes = named(&format!("trellis_k{k}{book}")).unwrap();
        let rot = named(&format!("{}_rot", codes.name())).unwrap();
        let entries = code_bytes(out * inp * k / 8, &mut draws);
        let scale: Vec<u8> = (0..inp + out)
            .flat_map(|i| F16::from(0.5 + (i % 7) as f32 / 8.0).0.to_le_bytes())
            .collect();
        for side in [1u32, trellis::INPUT_SIDE] {
            let plain = trellis::packed(inp, out, side, &entries);
            let mut turned = plain.clone();
            turned.extend(&scale);
            for (form, bytes) in [(codes, &plain), (rot, &turned)] {
                let weights = [Tensor::f32(vec![out, inp], form.unpack_all(bytes))];
                for rows in [1usize, 3, 13, 40] {
                    let x = noise(vec![rows, inp], &mut draws);
                    let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
                    let device = Device::guess(&settings).pinned(Pins::all(form));
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                    let mut runner = open(plan, &settings).unwrap();
                    let packed = Weight::Packed(form, bytes.clone());
                    runner.load_weight(0, &packed).unwrap();
                    let got = runner.run(&[x.view()]).unwrap().remove(0);
                    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                    let label = format!("{} side={side} rows={rows}", form.name());
                    assert!(cos > 0.99999, "{label}: cos {cos}");
                }
            }
        }
    }
}

/// One-pass bf16 tiles match the reference on emulated CUDA.
#[test]
fn bf16_one_pass() {
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let g = linear(64, 64);
    let mut draws = Noise(53);
    let x = noise(vec![64, 64], &mut draws);
    let w = noise(vec![64, 64], &mut draws);
    let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
    let cuda = emulations()
        .into_iter()
        .find(|s| platform(s).bf16_tile().is_some())
        .unwrap();
    let device = only("bf16_64x64", &cuda, &platform(&cuda))
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let plan = lower(&g, 0, &[(Rows, 64)], &device).unwrap();
    assert_eq!(names(&plan), ["bf16_64x64_bf16"]);
    let mut runner = open(plan, &cuda).unwrap();
    runner.load(0, w.view()).unwrap();
    let got = runner.run(&[x.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos > 0.9999, "one-pass bf16 cos {cos}");
}

/// Neighbours gathered while staged, against the interpreter.
#[test]
fn near_matches_cpu() {
    let g =
        tessera_testkit::graphs::neighbours(&[tessera_trace::Dim::bounded(Rows, 64)], [12, 9, 32]);
    let mut draws = Noise(31);
    // Ids past the twelve rows read zeros.
    let ids = (0..12 * 9).map(|i| ((i / 9 + i % 9) % 13) as f32).collect();
    let weights = [
        Tensor::f32(vec![12, 9], ids),
        noise(vec![32, 288], &mut draws),
    ];
    let x = [0, 1].map(|_| noise(vec![2, 12, 32], &mut draws));
    let want = run(&g, &weights, 0, &x).unwrap().remove(1);
    let views = x.each_ref().map(Tensor::view);
    for settings in runs() {
        let plain = |d: Device, s: &Schedule| d.without(s.name);
        let device = SCHEDULES
            .iter()
            .fold(Device::guess(&settings).favoring("tiled"), plain);
        let plan = lower(&g, 0, &[(Rows, 2)], &device).unwrap();
        assert!(names(&plan).iter().any(|n| n.starts_with("near_")));
        let mut runner = open(plan, &settings).unwrap();
        for (at, w) in weights.iter().enumerate() {
            runner.load(at as u32, w.view()).unwrap();
        }
        let got = runner.run(&views).unwrap().remove(1);
        let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
        let most = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let (off, on) = (max_abs_diff(got, want), runner.device());
        assert!(off < most * 1e-4, "{on}: off by {off:e} of {most:e}");
    }
    // One-pass bf16 near path on devices with bf16 tiles.
    let has_tile = |s: &Settings| platform(s).bf16_tile().is_some();
    let Some(cuda) = runs().into_iter().find(has_tile) else {
        return;
    };
    let mut device = Device::guess(&cuda)
        .favoring("tiled")
        .pinned(Pins::default().pin("w", BF16_FORM))
        .with_compute(Compute::Bf16);
    for s in SCHEDULES.iter().chain(&PARTS) {
        device = device
            .without(BF16_FORM.suffixed(s.name))
            .without(BF16_FORM.suffixed(s.near));
    }
    for s in &BF16 {
        device = device.without(BF16_FORM.suffixed(s.name));
    }
    let plan = lower(&g, 0, &[(Rows, 2)], &device).unwrap();
    assert!(names(&plan).iter().any(|n| n.starts_with("near_bf16_")));
    let mut runner = open(plan, &cuda).unwrap();
    runner.load(0, weights[0].view()).unwrap();
    let packed = Weight::Packed(BF16_FORM, BF16_FORM.pack(weights[1].floats().unwrap()));
    runner.load_weight(1, &packed).unwrap();
    let got = runner.run(&views).unwrap().remove(1);
    let cos = cosine_f32(got.floats().unwrap(), want.floats().unwrap());
    assert!(cos > 0.9999, "near bf16 cos {cos}");
}

#[test]
fn linear_selection_knobs() {
    let plans = |rule: &str, g: &tessera_graph::Graph, rows: u64, knob: &str| {
        let mut dev = Device::guess(&host()).favoring(rule);
        let base = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        dev.knobs.parse(knob).unwrap();
        [base, lower(g, 0, &[(Rows, rows)], &dev).unwrap()]
    };
    let tiled = plans("tiled", &linear(64, 64), 8, "tiled:band=16");
    let [base, tuned] = tiled.each_ref().map(|p| &p.steps[0].kernel);
    assert_ne!(base.identity(), tuned.identity());
    for k in [base, tuned] {
        assert!(k.source_key().is_some());
        assert_eq!(k.identity(), tessera_lower::kernel_identity(&**k));
    }
    let lanes = plans("lanes", &linear(8, 32), 4, "lanes:ahead=2");
    let [base, ahead] = lanes.each_ref().map(|p| p.steps[0].kernel.identity());
    assert_ne!(base, ahead);
}

#[test]
fn qualified_linear_knobs() {
    let g = linear(64, 64);
    let mut base_dev = Device::guess(&host()).favoring("tiled");
    base_dev.platform.arch = "sm_121".into();
    let mut unqual = base_dev.clone();
    unqual.knobs.parse("tiled:band=16").unwrap();
    let mut qual = base_dev.clone();
    let scoped = "tiled:band=16,rows=1..4,chip=sm_121";
    qual.knobs.parse(scoped).unwrap();
    let id = |dev: &Device, rows: u64, chip: &str| {
        let mut d = dev.clone();
        d.platform.arch = chip.into();
        let plan = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
        plan.steps[0].kernel.identity()
    };
    let want_on = id(&unqual, 4, "sm_121");
    let want_off_4 = id(&base_dev, 4, "sm_121");
    let want_off_8 = id(&base_dev, 8, "sm_121");
    assert_ne!(want_on, want_off_4);
    assert_eq!(id(&qual, 4, "sm_121"), want_on);
    assert_eq!(id(&qual, 4, "sm_120"), want_off_4);
    assert_eq!(id(&qual, 8, "sm_121"), want_off_8);
}
