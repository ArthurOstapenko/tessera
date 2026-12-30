use ax_sim::exec::{ADDRESS_UNIT, Chip, Kernel, Memory};
use ax_sim::timing::{Costs, simulate};
use ax_tinyc::asm::{parse, write_axmodel};
use ax_tinyc::compile::{Format, MatMul};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_gpukit::{backend::Backend, platform::Asked, platform::Platform};
use tessera_graph::{Dim, DimName::Rows};
use tessera_lower::{Device, Limits, Pins, Source, form, lower};
use tessera_testkit::graphs::chain;

fn ax8860() -> Device {
    let mut limits = Limits::assumed();
    (limits.lanes, limits.group_threads) = (16, 1);
    Device::default().on(Platform::new(Asked {
        backend: "ax8860",
        arch: "neutron-v7".into(),
        name: "AX8860P".into(),
        driver: String::new(),
        limits,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 88 << 30,
    }))
}

/// Runs `asm` on `inputs` and returns its output.
fn run(asm: &str, inputs: &[Vec<u8>]) -> Vec<u8> {
    let kernel = Kernel::from_axmodel(&write_axmodel(&parse(asm).unwrap()).unwrap()).unwrap();
    let (mut memory, mut args, mut inputs) = (Memory::new(), Vec::new(), inputs.iter());
    for region in kernel.inputs().iter().chain(kernel.outputs()) {
        let (at, _) = memory.alloc(region.bytes, ADDRESS_UNIT, false).unwrap();
        // The runtime gives byte offsets of 0.
        if !region.name.ends_with("_offset")
            && let Some(bytes) = inputs.next()
        {
            assert_eq!(bytes.len() as u64, region.bytes);
            memory.write(at, bytes).unwrap();
        }
        args.push(at);
    }
    Chip::default().run(&kernel, &args, &mut memory).unwrap();
    let mut out = vec![0; kernel.outputs()[0].bytes as usize];
    memory.read(args[kernel.inputs().len()], &mut out).unwrap();
    out
}

fn noise(n: usize, mut seed: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push((seed >> 8) as f32 / (1 << 23) as f32 - 1.0);
    }
    out
}

fn matmul(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for a in x.chunks(k) {
        for b in w.chunks(k) {
            out.push(a.iter().zip(b).map(|(a, b)| a * b).sum());
        }
    }
    out
}

#[test]
fn lowered_kernels_multiply() {
    let bf16 = form::named("bf16").unwrap();
    // Rows between the products are bf16.
    let dev = ax8860().pinned(Pins {
        activations: bf16,
        ..Pins::all(bf16)
    });
    // The second product goes back to `k` outputs.
    for (m, k, n) in [(1, 2048, 1024), (5, 528, 400), (48, 8192, 144)] {
        let g = chain(&[Dim::bounded(Rows, 64)], k as u64, n as u64, 1);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let mut want = noise(m * k, 1);
        let mut bytes = plan.steps[0].reads[0].form.pack(&want);
        for (step, inputs) in plan.steps.iter().zip([k, n]) {
            assert_eq!(step.rule, "ax8860_matmul");
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!("the kernel has no text")
            };
            let w = noise(n * k, inputs as u32);
            bytes = run(text[Backend::Ax8860], &[bytes, step.reads[1].form.pack(&w)]);
            want = matmul(&want, &w, inputs);
        }
        let out = plan.steps[1].write.form.unpack_all(&bytes);
        assert!(sqnr_db(&want, &out) > 48.0, "{m}x{k}x{n}");
    }
}

#[test]
fn stitches_two_stages() {
    let w = noise(128, 3);
    assert!(sqnr_db(&w, &unpack_w4_s4(&pack_w4_s4(&w, 4, 32).unwrap())) > 18.0);
    let (_, table, _) = pack_code2(&w, 4, 32, [-3, -1, 1, 3]).unwrap();
    let matmul = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(table),
    };
    let total = |m| {
        simulate(&write_axmodel(m).unwrap(), &Costs::AX8860P)
            .unwrap()
            .total
    };
    let stages = ["gate", "up"].map(|name| StageSpec {
        name: name.into(),
        input: "x".into(),
        weight: format!("w_{name}"),
        output: format!("y_{name}"),
        matmul,
    });
    let both = stitch_monokernel("gate_up", &stages).unwrap();
    // One launch, not two.
    assert!(total(&both) < 2.0 * total(&matmul.module().unwrap()) - 80_000.0);
    assert_eq!(split_batches(130, 2048, 4096, 1).unwrap().len(), 4);
}
