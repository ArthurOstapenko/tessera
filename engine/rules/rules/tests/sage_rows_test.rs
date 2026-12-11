//! BF16-PV sage on 3200 rows: pad segment, NaN key.

use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::{EntryKind::Forward, Model, Port, Role};

const N: usize = 3200;
const H: usize = 2;
const D: usize = 256;

#[test]
fn sage_long_rows() {
    let run = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let Some(s) = run.filter(|_| picked() == Some(Cuda)) else {
        return eprintln!("skip: no CUDA device");
    };
    let m = Model::new(vec![Dim::bounded(Rows, 1 << 15)]);
    let p = TT::new(
        vec![Rows.into(), (H as u64).into(), (D as u64).into()],
        DType::Bf16,
    );
    let b = TT::new(vec![Rows.into(), 2u64.into()], DType::U32);
    let (key, b) = (
        Port {
            role: Role::Keys,
            ty: p,
        },
        Port {
            role: Role::Positions,
            ty: b,
        },
    );
    let [q, k, v, b] = m.entry(Forward, [key.clone(), key.clone(), key, b]);
    let o = m.attend_packed(false, 1.0 / 16.0, [&q, &k, &v], &b);
    let g = m.finish([(Role::Logits, &o)]);
    // BF16 values in [-3, 3], NaN in K row 100.
    let w = N * H * D;
    let bits = |i: usize| match i == w + 100 * H * D {
        true => 0x7fc0u16,
        false => ((((i * 7919 % 1543) as f32 / 771.5 - 1.0) * 3.0).to_bits() >> 16) as u16,
    };
    let raw: Vec<u8> = (0..3 * w).flat_map(|i| bits(i).to_le_bytes()).collect();
    let mut ins: Vec<_> = raw
        .chunks(2 * w)
        .map(|c| Tensor::from_bytes(vec![N, H, D], DType::Bf16, c))
        .collect();
    let seg = |i: u32| if i < 37 { [0, 37] } else { [37, N as u32] };
    ins.push(Tensor::u32(
        vec![N, 2],
        (0..N as u32).flat_map(seg).collect(),
    ));
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let mut dev = Device::guess(&s).pinned(pins).with_compute(Compute::Bf16);
    for k in ["enable=1", "fp8_pv=0"] {
        dev.knobs.parse(&format!("flash_sage_d256:{k}")).unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, N as u64)], &dev.favoring("flash_sage_d256")).unwrap();
    assert!(
        plan.steps
            .iter()
            .any(|s| s.kernel.name() == "flash_sage_d256_bf16pv")
    );
    let out = open(plan, &s).unwrap().run(&views).unwrap();
    let half = |c: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
    let y: Vec<f32> = match out[0].dtype() {
        DType::F32 => out[0].floats().unwrap().to_vec(),
        _ => out[0].bytes().chunks(2).map(half).collect(),
    };
    let at = |r: usize, h: usize| &y[(r * H + h) * D..][..D];
    for r in 0..N {
        let (h0, h1) = (at(r, 0), at(r, 1));
        assert!(h1.iter().all(|v| v.is_finite()), "row {r} of head 1");
        let nan = h0.iter().filter(|v| v.is_nan()).count();
        assert_eq!(nan, if r < 37 { 0 } else { D }, "NaN in row {r} of head 0");
    }
}
