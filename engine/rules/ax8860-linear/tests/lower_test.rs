use ax_sim::{sim_conv_s4_lut_matmul, timing::Costs, timing::simulate};
use ax_tinyc::{
    DEFAULT_S4_LUT_FP8_E4M3,
    asm::{parse, print, read_axmodel, write_axmodel},
    compile::{Format, MatMul},
};
use tessera_ax8860_linear::{monokernel::*, pack::*, tiling::*};
use tessera_gpukit::{backend::Backend, platform::Asked, platform::Platform};
use tessera_graph::{Dim, DimName::Rows};
use tessera_lower::{Device, Limits, Pins, Source, form, lower};
use tessera_testkit::graphs::linear;

#[test]
fn simulates_w4a8_pipeline() {
    let mut limits = Limits::assumed();
    (limits.lanes, limits.group_threads) = (16, 1);
    let asked = Asked {
        backend: "ax8860",
        arch: "neutron-v7".into(),
        name: "AX8860P".into(),
        driver: String::new(),
        limits,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 88 << 30,
    };
    let dev = Device::default()
        .on(Platform::new(asked))
        .pinned(Pins::all(form::named("int4_g32").unwrap()));
    let g = linear(&[Dim::bounded(Rows, 64)], 2048, 4096);
    for m in [1u64, 64] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.entry().as_ref() == "ax8860_matmul_w4a8")
            .unwrap();
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!()
        };
        let asm = text[Backend::Ax8860];
        let blob = write_axmodel(&parse(asm).unwrap()).unwrap();
        let cycles = simulate(&blob, &Costs::AX8860P).unwrap().core_cycles;
        assert!(asm.starts_with(".axasm 1\n") && cycles.len() == 4);
    }
    let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.05).collect();
    let w: Vec<f32> = (0..128).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
    let p = pack_w4_s4(&w, 4, 32).unwrap();
    let ex: Vec<f32> = (0..4)
        .map(|r| (0..32).map(|c| x[c] * w[r * 32 + c]).sum())
        .collect();
    let sc = [p.scale; 4];
    let sim = sim_conv_s4_lut_matmul(&x, &p.bytes, &sc, 4, 32, 32, &DEFAULT_S4_LUT_FP8_E4M3);
    assert!(sqnr_db(&w, &unpack_w4_s4(&p)) > 18.0 && sqnr_db(&ex, &sim) > 18.0);
    assert_eq!(quant_s8(&x).unwrap().0.len(), 32);
    assert_eq!(quant_lut4(&w, &NF4_CENTROIDS, 32).unwrap().1.len(), 4);
    let (c2, tbl, _) = pack_code2(&w, 4, 32, [-3, -1, 1, 3]).unwrap();
    let mm = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(tbl),
    };
    let single_blob = write_axmodel(&mm.module().unwrap()).unwrap();
    let single_ns = simulate(&single_blob, &Costs::AX8860P).unwrap().total;
    let stages = vec![
        StageSpec {
            name: "gate".into(),
            input: "x".into(),
            weight: "w_gate".into(),
            output: "y_gate".into(),
            matmul: mm,
        },
        StageSpec {
            name: "up".into(),
            input: "x".into(),
            weight: "w_up".into(),
            output: "y_up".into(),
            matmul: mm,
        },
    ];
    let mono = stitch_monokernel("qwen4_gate_up", &stages).unwrap();
    assert!(print(&mono).unwrap().starts_with(".axasm 1\n"));
    let mono_blob = write_axmodel(&mono).unwrap();
    assert_eq!(read_axmodel(&mono_blob).unwrap().cores.len(), 4);
    let mono_rep = simulate(&mono_blob, &Costs::AX8860P).unwrap();
    assert_eq!(mono_rep.core_cycles.len(), 4);
    assert!(mono_rep.total < 2.0 * single_ns - 80_000.0);
    println!(
        "MONOKERNEL 2-stage gate+up: {:.1} us vs 2x single {:.1} us (saved {:.1} us)",
        mono_rep.total / 1e3,
        2.0 * single_ns / 1e3,
        (2.0 * single_ns - mono_rep.total) / 1e3
    );
    assert_eq!(c2.len(), 32);
    assert_eq!(split_batches(130, 2048, 4096, 1).unwrap().len(), 4);
    assert_eq!(w4a8_cmm_bytes(64, 2048, 4096, 4).unwrap() % CMM_ALIGN, 0);
}
