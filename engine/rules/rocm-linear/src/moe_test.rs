use crate::rocm_test::{GpuEnv, picked_trellis_graph, rocm_gpu_setup};
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

#[test]
fn rocm_picked_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let mut env = GpuEnv {
        settings: &settings,
        platform: &platform,
        draws: Noise(42),
    };
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let mix = Some(&mix_w[..]);
    for (fname, widths, opts, m) in [
        ("trellis_k2_pmcgx", None, (true, true, 0u32, 1u32), 1u64),
        ("trellis_k3_pmcgx", None, (true, false, 1, 2), 4),
        ("trellis_k4_pmcgx", None, (true, true, 2, 1), 1),
        ("trellis_k3_pmcgx", None, (false, true, 0, 1), 4),
        ("trellis_k3_mul1", None, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 1),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 4),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 4),
        ("trellis_k3_pmcgx", None, (true, true, 0, 1), 16),
        ("trellis_k4_pmcgx", None, (true, false, 1, 2), 32),
        ("trellis_k2_pmcgx", None, (false, true, 0, 1), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 0, 1), 16),
        ("trellis_mix_pmcgx", mix, (true, false, 1, 2), 32),
        ("trellis_mix_pmcgx", mix, (true, true, 2, 1), 65),
    ] {
        check_picked_trellis(fname, widths, [8, 4, 256, 256], opts, m, &mut env);
    }
}

fn check_picked_trellis(
    fname: &str,
    widths: Option<&[u32]>,
    dims: [usize; 4],
    opts: (bool, bool, u32, u32),
    m: u64,
    env: &mut GpuEnv<'_>,
) {
    let [experts, top_k, inp, out] = dims;
    let (turned, repeat, post, side) = opts;
    let g = picked_trellis_graph(dims.map(|d| d as u64), turned, repeat, post);
    let form = named(fname).unwrap();
    let bytes = if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(inp, out, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            for b in &mut buf[off..off + inp * out * k as usize / 8] {
                *b = (env.draws.word() & 0xFF) as u8;
            }
        }
        buf
    } else {
        let (k, _) = trellis::parse_form(fname).unwrap();
        let entries: Vec<u8> = (0..experts * out * inp * k as usize / 8)
            .map(|_| (env.draws.word() & 0xFF) as u8)
            .collect();
        trellis::packed(inp, out, side, &entries)
    };
    let mut weights = vec![Tensor::f32(
        vec![experts, out, inp],
        form.unpack_all(&bytes),
    )];
    let mut draw_vec = |n: usize| -> Vec<f32> { (0..n).map(|_| env.draws.draw() * 0.5).collect() };
    if turned {
        weights.push(Tensor::f32(vec![experts, inp], draw_vec(experts * inp)));
        weights.push(Tensor::f32(vec![experts, out], draw_vec(experts * out)));
    }
    if post == 1 {
        weights.push(Tensor::f32(vec![out], draw_vec(out)));
    }
    let ms = m as usize;
    let x_sh = if repeat {
        vec![ms, inp]
    } else {
        vec![ms, top_k, inp]
    };
    let x_len: usize = x_sh.iter().product();
    let mut inputs = vec![
        Tensor::f32(x_sh, draw_vec(x_len)),
        Tensor::u32(
            vec![ms, top_k],
            (0..ms * top_k).map(|i| (i % experts) as u32).collect(),
        ),
    ];
    if post == 2 {
        inputs.push(Tensor::f32(
            vec![ms, top_k, out],
            draw_vec(ms * top_k * out),
        ));
    }
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(Pins::default().pin("w", form));
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let want_prefix = if ms * top_k >= 64 && ms * top_k >= experts * 4 {
        "rocm_picked_pf"
    } else {
        "rocm_picked_trellis"
    };
    assert!(
        names.iter().any(|n| n.starts_with(want_prefix)),
        "{fname} m={m} picked {names:?}"
    );
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    for (i, w) in weights.iter().enumerate().skip(1) {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    println!("{fname:18} p={post} s={side} m={m:2} {names:?} cos={cos:.6} max_abs={diff:.3e}");
    assert!(cos >= 0.9999, "{fname} m={m}: cos={cos} (max_abs={diff})");
}
