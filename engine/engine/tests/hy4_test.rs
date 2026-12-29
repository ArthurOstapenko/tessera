//! Hy4 step parity with Engram PLE, and the vision graph.

use tessera_engine::hy4::{Config, Engram, PlainLatent, program, stepper};
use tessera_engine::testing::{argmax_rows, engram_tables, host_settings, open_target, row};
use tessera_engine::{Engine, PleStore, Row, Tensor};
use tessera_testkit::{Noise, Scratch, weights};

#[test]
fn step_matches_forward_engram() {
    let dir = Scratch::new("hy4-parity");
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
        tables: Default::default(),
    });
    let ple_cfg = engram_tables(&dir, 2);
    let fwd = program::<PlainLatent>(&cfg);
    let step = stepper::<PlainLatent>(&cfg);
    let w = weights(&fwd, &mut Noise(17));
    let seq = [1u32, 4, 2, 7, 5, 3];
    let ctx = seq.len();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let all_rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
    let ple_flat = ref_ple.fill(&all_rows, ctx).unwrap();
    let ple_fwd = Tensor::f32(vec![1, ctx, 32], ple_flat.floats().unwrap().to_vec());
    let want = fwd_argmax(&cfg, &w, &seq, Some(ple_fwd));
    let mut eng = open_target(&step, &w, 16, &host_settings());
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    check_steps(&mut eng, &all_rows, &[4], &want);
    // Fused Engram lowers to cuda_hy4_engram on sm_121.
    use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
    use tessera_lower::{Device, Pins, Platform, lower};
    let (bf, mut cf) = (tessera_engine::form::BF16_FORM, Config::hy4_flash(1, 4096));
    let dv = Device::guess(&<_>::default()).on(Platform::preset("cuda", "sm_121").unwrap());
    let dv = dv.pinned(Pins::all(bf).activations(bf).outputs(bf));
    let mut d = [(Rows, 1), (Picks, 1), (Seqs, 1), (Context, 4096)];
    for i in 0..8usize {
        (cf.multimodal, d[0].1) = (i >= 4, [1, 4, 64, 4096][i % 4]);
        let mut p = lower(&stepper::<PlainLatent>(&cf), 0, &d, &dv).unwrap();
        p.steps
            .retain(|s| s.kernel.source().entry() == "tessera_hy4_engram_bf16");
        assert_eq!(p.steps.len(), 4);
    }
}

/// Steps `chunks` of `rows`, then single rows, against `want`.
fn check_steps(eng: &mut Engine, rows: &[Row], chunks: &[usize], want: &[u32]) {
    let mut at = 0;
    for n in chunks.iter().copied().chain(std::iter::repeat(1)) {
        if at == rows.len() {
            break;
        }
        assert_eq!(eng.step(&rows[at..at + n]).unwrap(), want[at..at + n]);
        at += n;
    }
}

/// Forward argmax ids of `seq`, with PLE rows if given.
fn fwd_argmax(cfg: &Config, w: &[Tensor], seq: &[u32], ple: Option<Tensor>) -> Vec<u32> {
    let fwd = program::<PlainLatent>(cfg);
    let ctx = seq.len();
    let mut ins = vec![
        Tensor::u32(vec![1, ctx], seq.to_vec()),
        Tensor::u32(vec![1, ctx], (0..ctx as u32).collect()),
    ];
    ins.extend(ple);
    let out = tessera_interp::run(&fwd, w, 0, &ins).unwrap();
    argmax_rows(out[0].floats().unwrap(), cfg.stack.vocab as usize)
}

/// Dense and paged group sparse steppers match forward past candidate_topk.
#[test]
fn sparse_step_matches_forward() {
    for (paged, ctx, seed, chunks) in [
        (false, 16usize, 41u64, &[10usize][..]),
        (true, 40usize, 43u64, &[16usize, 16][..]),
    ] {
        let mut cfg = Config::hy4_small_sparse();
        cfg.stack.max_context = if paged { 128 } else { 16 };
        let step = stepper::<PlainLatent>(&cfg);
        let w = weights(&program::<PlainLatent>(&cfg), &mut Noise(seed));
        let seq: Vec<u32> = (0..ctx).map(|i| ((i * 5 + 1) % 31) as u32).collect();
        let want = fwd_argmax(&cfg, &w, &seq, None);
        let rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
        let mut eng = if paged {
            let mut r = tessera_engine::Recipe::default();
            r.share_kept(128);
            tessera_engine::testing::open_engine(&step, &w, 128, &r, &host_settings())
        } else {
            open_target(&step, &w, 16, &host_settings())
        };
        check_steps(&mut eng, &rows, chunks, &want);
    }
}

#[test]
fn hy4_vision_runs() {
    use tessera_engine::hy4::{VisionConfig, vision_program};
    use tessera_engine::progress::Progress;
    use tessera_engine::{Linear, Model, Recipe};
    let vc = VisionConfig::small();
    let g = vision_program::<Linear>(&vc);
    let ws = tessera_engine::testing::float_weights(&g, 5);
    let host = host_settings();
    let mut model =
        Model::open_loaded(g, &Recipe::default(), &host, &ws, &Progress::default()).unwrap();
    let d = vc.patch_dim() as usize;
    let ins = [
        Tensor::f32(vec![2, 4, d], vec![0.1f32; 8 * d]),
        Tensor::u32(vec![2, 4, 4], vec![1u32; 32]),
        Tensor::f32(vec![2, 4, 4], vec![0.25f32; 32]),
        Tensor::u32(vec![2, 4, 2], (0..8).flat_map(|_| [0u32, 8]).collect()),
    ];
    assert_eq!(
        model.run(&ins).unwrap()[0].floats().unwrap().len(),
        2 * vc.out_hidden as usize
    );
}

#[test]
fn packed_ple_parity() {
    let dir = Scratch::new("hy4-packed-ple");
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
        tables: Default::default(),
    });
    let ple_cfg = engram_tables(&dir, 2);
    let fwd = program::<PlainLatent>(&cfg);
    let step = stepper::<PlainLatent>(&cfg);
    let w = weights(&fwd, &mut Noise(17));
    let seq = [1u32, 4, 2, 7, 5, 3];
    let ctx = seq.len();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let all_rows: Vec<Row> = (0..ctx).map(|p| row(0, seq[p], p as u32)).collect();
    let ple_flat = ref_ple.fill(&all_rows, ctx).unwrap();
    let ple_fwd = Tensor::f32(vec![1, ctx, 32], ple_flat.floats().unwrap().to_vec());
    let want = fwd_argmax(&cfg, &w, &seq, Some(ple_fwd));
    // Forced packed Role::Ple on CPU matches reference step-for-step.
    let mut rec = tessera_engine::Recipe::default();
    rec.shape.set("ple:packed", 2).unwrap();
    rec.shape.set("ple:cache_rows", 64).unwrap();
    let mut eng_pk = tessera_engine::testing::open_engine(&step, &w, 16, &rec, &host_settings());
    let mut sized_cfg = ple_cfg;
    eng_pk.size_ple(&mut sized_cfg);
    assert_eq!(sized_cfg.cache_rows, 64);
    eng_pk.set_ple(PleStore::open(sized_cfg).unwrap());
    check_steps(&mut eng_pk, &all_rows, &[4], &want);
    assert!(tessera_lower::knob_faults().is_empty());
    // Packed fp8_row96_bf16 lowers on sm_121 without widen.
    use tessera_graph::DimName::{Context, Picks, Rows, Seqs};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Pins, Platform, lower};
    let (bf, f96, mut cf) = (
        tessera_engine::form::BF16_FORM,
        named("fp8_row96_bf16").unwrap(),
        Config::hy4_flash(1, 4096),
    );
    let dv = Device::guess(&<_>::default()).on(Platform::preset("cuda", "sm_121").unwrap());
    let dv = dv.pinned(Pins::all(bf).activations(bf).outputs(bf).ple(f96));
    let mut d = [(Rows, 1), (Picks, 1), (Seqs, 1), (Context, 4096)];
    for i in 0..10usize {
        (cf.multimodal, d[0].1) = (i >= 5, [1, 7, 8, 64, 4096][i % 5]);
        let p = lower(&stepper::<PlainLatent>(&cf), 0, &d, &dv).unwrap();
        let ple_slot = p.inputs[3];
        assert_eq!(ple_slot.form.name(), "fp8_row96_bf16");
        assert_eq!(ple_slot.bytes(), d[0].1 as usize * 6272);
        let rms = p
            .steps
            .iter()
            .filter(|s| s.kernel.source().entry() == "tessera_fp8_row96_rms")
            .count();
        let ple_widen = p
            .steps
            .iter()
            .filter(|s| s.rule == "widen" && s.reads.contains(&ple_slot))
            .count();
        assert_eq!((rms, ple_widen), (4, 0));
    }
}
