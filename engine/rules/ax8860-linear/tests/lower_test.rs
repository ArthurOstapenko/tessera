use ax_tinyc::asm::{parse, write_axmodel};
use ax_tinyc::compile::{Format, MatMul};
use tessera_ax8860_linear::pack::{
    NF4_CENTROIDS, pack_code2, pack_w4_s4, quant_lut4, quant_s8, sqnr_db, unpack_w4_s4,
};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{Dim, DimName::Rows};
use tessera_lower::{Device, Limits, Pins, Source, form, lower};
use tessera_testkit::graphs::linear;

#[test]
fn lowers_and_packs_w4a8() {
    let mut lim = Limits::assumed();
    (lim.lanes, lim.group_threads) = (16, 1);
    let plat = Platform::new(Asked {
        backend: "ax8860",
        arch: "neutron-v7".into(),
        name: "AX8860P".into(),
        driver: String::new(),
        limits: lim,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 88 << 30,
    });
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::all(form::named("int4_g32").unwrap()));
    let g = linear(&[Dim::bounded(Rows, 64)], 2048, 4096);
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.entry().as_ref() == "ax8860_matmul_w4a8")
        .expect("ax8860_matmul_w4a8 selected");
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let asm = text[Backend::Ax8860];
    assert!(asm.starts_with(".axasm 1\n"));
    let axmodel = write_axmodel(&parse(asm).unwrap()).unwrap();
    assert!(axmodel.len() > 1024);

    let vals: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
    let packed = pack_w4_s4(&vals, 2, 32).unwrap();
    assert!(sqnr_db(&vals, &unpack_w4_s4(&packed)) > 18.0);
    assert_eq!(quant_s8(&vals).unwrap().0.len(), 64);
    assert_eq!(quant_lut4(&vals, &NF4_CENTROIDS, 32).unwrap().1.len(), 2);
    let (c2, tbl, _) = pack_code2(&vals, 2, 32, [-3, -1, 1, 3]).unwrap();
    assert_eq!(c2.len(), 16);
    let m2 = MatMul {
        cores: 4,
        batch: 64,
        inputs: 2048,
        outputs: 4096,
        format: Format::S8 { scale: 1.0 },
        codes: Some(tbl),
    };
    assert!(write_axmodel(&m2.module().unwrap()).unwrap().len() > 1024);
}
