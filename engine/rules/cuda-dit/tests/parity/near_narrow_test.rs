//! Selection and parity of `near_narrow_out` and `near_narrow_in`.

use crate::common::{as_f32, check_close, cuda_run, pt, run_with};
use tessera_graph::DimName::Seqs;
use tessera_graph::{DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Platform, lower};
use tessera_trace::{EntryKind::Forward, Linear, Model, PathSeg, Port, Role::Logits, Vector};

const TAPS: u64 = 9;

fn near_conv_graph(pixels: u64, cin: u64, cout: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 1)]);
    let px = Port {
        role: Logits,
        ty: TT::new(vec![Seqs.into(), pixels.into(), cin.into()], dt),
    };
    let pids = Port {
        role: Logits,
        ty: TT::new(vec![pixels.into(), TAPS.into()], DType::U32),
    };
    let [x, ids] = m.entry(Forward, [px, pids]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TT::new(vec![cout.into(), (TAPS * cin).into()], dt),
    ));
    let b = Vector::of(m.weight(
        &[PathSeg::Field("b".into())],
        TT::new(vec![cout.into()], dt),
    ));
    let near = x.permute(&[1, 0, 2]).gather(&ids).permute(&[2, 0, 1, 3]);
    let flat = near.reshape(vec![Seqs.into(), pixels.into(), (TAPS * cin).into()]);
    let y = flat.matmul(&w).add_vector(&b);
    m.finish([(Logits, &y)])
}

/// Each pixel's 3x3 neighbours, `h * w` past the edge.
fn neighbours(h: usize, w: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(h * w * 9);
    for (r, c) in (0..h).flat_map(|r| (0..w).map(move |c| (r, c))) {
        for (dr, dc) in (0..3).flat_map(|dr| (0..3).map(move |dc| (dr, dc))) {
            let (nr, nc) = ((r + dr).checked_sub(1), (c + dc).checked_sub(1));
            let at = nr.zip(nc).filter(|&(nr, nc)| nr < h && nc < w);
            out.push(at.map_or(h * w, |(nr, nc)| nr * w + nc) as u32);
        }
    }
    out
}

#[test]
fn near_narrow_parity() {
    let gpu = cuda_run();
    // 50 rows: half-warps of the last warp straddle the end.
    let (h, w) = (10usize, 5usize);
    let pixels = h * w;
    let ids = Tensor::u32(vec![pixels, 9], neighbours(h, w));
    for (cin, cout, want_name) in [
        (128usize, 3usize, "near_narrow_out"),
        (3, 128, "near_narrow_in"),
    ] {
        for (bf16, form, dt, max_rel) in [
            (false, F32_FORM, DType::F32, 1e-4),
            (true, BF16_FORM, DType::Bf16, 0.1),
        ] {
            let pins = Pins::all(form).activations(form).outputs(form);
            let gb10 = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
            let mut dev = gpu.as_ref().map_or_else(gb10, Device::guess).pinned(pins);
            dev.knobs.parse("near_narrow_cuda:enable=1").unwrap();
            // The 64x64 `fast_mm_bf16_near` tile also takes these sizes.
            let dev = dev.favoring("near_narrow_cuda");
            let g = near_conv_graph(pixels as u64, cin as u64, cout as u64, dt);
            let plan = lower(&g, 0, &[(Seqs, 1)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.contains(&want_name),
                "cin={cin} bf16={bf16}: {names:?}"
            );
            let Some(s) = &gpu else { continue };
            let xv: Vec<f32> = (0..(pixels * cin))
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect();
            let wv: Vec<f32> = (0..(cout * 9 * cin))
                .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.02)
                .collect();
            let bv: Vec<f32> = (0..cout).map(|i| (i as f32 - 1.0) * 0.1).collect();
            let ws = [pt(&[cout, 9 * cin], &wv, false), pt(&[cout], &bv, false)];
            let f32_g = near_conv_graph(pixels as u64, cin as u64, cout as u64, DType::F32);
            let x_in = |bf16| [pt(&[1, pixels, cin], &xv, bf16), ids.clone()];
            let want = interp_run(&f32_g, &ws, 0, &x_in(false)).unwrap();
            let got = run_with(plan, s, form, &[&wv, &bv], &x_in(bf16));
            let tag = format!("{want_name} bf16={bf16}");
            check_close(
                &as_f32(&got[0]),
                want[0].floats().unwrap(),
                0.9999,
                max_rel,
                &tag,
            );
        }
    }
}
