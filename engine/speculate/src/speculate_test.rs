use crate::speculate::SharedSum;
use std::cell::RefCell;
use std::rc::Rc;
use tessera_graph::DType;
use tessera_run::{AddNorm, Error as RunError, Sum};

struct StubSum;

impl Sum for StubSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }

    fn sum_add_norm(&mut self, _: AddNorm) -> Result<bool, RunError> {
        Ok(true)
    }
}

#[test]
fn sum_add_norm() {
    let inner: Rc<RefCell<Box<dyn Sum>>> = Rc::new(RefCell::new(Box::new(StubSum)));
    let mut shared = SharedSum(inner, false);
    let args = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: None,
        rows: 1,
        width: 16,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
        io_bf16: false,
    };
    assert!(shared.sum_add_norm(args).unwrap());
}

#[test]
fn warm_drafter_plans() {
    use crate::speculate::{Drafter, TapJob};
    use tessera_engine::{Recipe, Settings};
    use tessera_engine_hooks::TapsIn;
    use tessera_lower::Weight;
    use tessera_models::dflash::{self, TargetSpec};
    use tessera_testkit::{Noise, weights};

    let spec = TargetSpec {
        vocab: 16,
        hidden: 16,
        layers: 2,
        tied: true,
    };
    let cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    let g = dflash::stepper::<()>(&cfg);
    let w: Vec<_> = weights(&g, &mut Noise(31))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut dr = Drafter::open(g, 32, 4, 0, &Recipe::default(), &Settings::default()).unwrap();
    dr.load(&w).unwrap();
    dr.warm(16).unwrap();
    let warmed = dr.cached_plans();
    let width = dr.tap_width();
    let wants = dr.draft_wants();
    let taps4 = vec![0.1f32; 4 * width];
    let taps12 = vec![0.1f32; 12 * width];
    // Rejected tap launches must not mutate tap_stats.
    assert!(matches!(
        dr.run_taps(0, 1, 2, 0, TapsIn::Host(&[]), wants),
        Err(tessera_engine_hooks::Error::Rows)
    ));
    assert_eq!(dr.tap_stats(), (0, 0));
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), wants)
        .unwrap();
    dr.run_taps(0, 1, 12, 0, TapsIn::Host(&taps12), wants)
        .unwrap();
    let jobs: Vec<_> = (0..4u32)
        .map(|slot| TapJob {
            slot,
            anchor: 1,
            start: 4,
            ctx_pos: 0,
            taps: TapsIn::Host(&taps4),
            gumbel: None,
        })
        .collect();
    dr.run_taps_batch(&jobs, wants).unwrap();
    assert_eq!(dr.tap_stats(), (32, 12));
    assert_eq!(dr.cached_plans(), warmed);

    // Non-power-of-two block size warms runtime next-power-of-two buckets.
    let cfg6 = dflash::Config::toy(&spec, 6, 0, 4, 32);
    let g6 = dflash::stepper::<()>(&cfg6);
    let w6: Vec<_> = weights(&g6, &mut Noise(37))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut dr6 = Drafter::open(g6, 32, 6, 0, &Recipe::default(), &Settings::default()).unwrap();
    dr6.load(&w6).unwrap();
    dr6.warm(16).unwrap();
    let warmed6 = dr6.cached_plans();
    let taps8 = vec![0.1f32; 8 * dr6.tap_width()];
    dr6.run_taps(0, 1, 8, 0, TapsIn::Host(&taps8), dr6.draft_wants())
        .unwrap();
    assert_eq!(dr6.cached_plans(), warmed6);
}

#[test]
fn host_embed_drafter_parity() {
    use crate::speculate::{Drafter, TapJob};
    use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
    use tessera_engine::{PleConfig, PleRowFormat, PleStore, Recipe};
    use tessera_engine_hooks::{Error, PleShard, PleTable, TapsIn};
    use tessera_graph::Role;
    use tessera_interp::Tensor;
    use tessera_lower::form::Spot;
    use tessera_lower::{Pins, Weight};
    use tessera_models::dflash::{self, MarkovConfig, TargetSpec};
    use tessera_testkit::{Noise, weights};
    use tessera_trace::Norm;

    let spec = TargetSpec {
        vocab: 32,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let mut cfg = dflash::Config::toy(&spec, 7, 31, 2, 32);
    (cfg.causal, cfg.sample_from_anchor, cfg.sliding_window) = (true, true, Some(4));
    cfg.markov = Some(MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let (gd, gh) = (
        dflash::stepper::<Norm>(&cfg),
        dflash::stepper_host_embed::<Norm>(&cfg),
    );
    let mut raw = weights(&gd, &mut Noise(41));
    // Non-BF16-exact F32 values and signed NaNs verify activation rounding parity.
    let mut emb_f32 = raw[0].floats().unwrap().to_vec();
    for (i, v) in emb_f32.iter_mut().enumerate() {
        *v += if i % 2 == 0 {
            257.0 / 256.0
        } else {
            -1.0 / 3.0
        };
    }
    emb_f32[6 * 16] = f32::from_bits(0x7fff_ffff);
    emb_f32[6 * 16 + 1] = -f32::NAN;
    // Software BF16/FP8 rounding matches ROCm and pre-Ada CUDA.
    let sbf = crate::spec_loop::round_ple(
        Tensor::f32(vec![1, 2], vec![f32::from_bits(0x7fff_ffff), 1.0]),
        PleRowFormat::F32,
        crate::spec_loop::PleRound::Bf16Soft,
    );
    assert_eq!(sbf.floats().unwrap()[0].to_bits(), (-0.0f32).to_bits());
    // BF16 signaling NaN quietens on host/Metal and canonicalizes on CUDA.
    let snan = Tensor::f32(vec![1, 2], vec![f32::from_bits(0x7f81_0000), -f32::NAN]);
    let h_bf = crate::spec_loop::round_ple(
        snan.clone(),
        PleRowFormat::Bf16,
        crate::spec_loop::PleRound::Bf16Hw,
    );
    let c_bf = crate::spec_loop::round_ple(
        snan,
        PleRowFormat::Bf16,
        crate::spec_loop::PleRound::Bf16Cuda,
    );
    assert_eq!(h_bf.floats().unwrap()[0].to_bits(), 0x7fc0_0000);
    assert_eq!(c_bf.floats().unwrap()[1].to_bits(), 0x7fff_0000);
    let sfp = crate::spec_loop::round_ple(
        Tensor::f32(vec![1, 2], vec![f32::NAN, -f32::NAN]),
        PleRowFormat::F32,
        crate::spec_loop::PleRound::Fp8Soft,
    );
    assert_eq!(sfp.floats().unwrap(), [480.0, -480.0]);
    raw[0] = Tensor::f32(raw[0].shape.clone(), emb_f32.clone());
    let emb_bytes: Vec<u8> = emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_path = tessera_testkit::stage("dflash-ple-f32.bin", &emb_bytes);
    let short_path = tessera_testkit::stage("dflash-ple-short.bin", &emb_bytes[..32]);
    let ple_f32 = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 32, 16, 16);
    let wd: Vec<Weight> = raw.into_iter().map(Weight::Floats).collect();
    let mut scoped = Pins::all(F32_FORM);
    scoped.spots.push(Spot {
        at: "head".into(),
        activations: Some(BF16_FORM),
        kept: None,
        sites: Default::default(),
    });
    let recipes = [
        (Pins::all(F32_FORM).activations(BF16_FORM), 5u32),
        (scoped, 5u32),
        (Pins::all(F32_FORM).activations(FP8_FORM), 6u32),
    ];
    for settings in tessera_run_device::testing::runs() {
        for (ri, (pins, anchor)) in recipes.iter().enumerate() {
            let recipe = Recipe {
                pins: pins.clone(),
                ..Recipe::default()
            };
            let mut d_dev = Drafter::open(gd.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            let mut d_host = Drafter::open(gh.clone(), 32, 7, 31, &recipe, &settings).unwrap();
            d_dev.set_causal(true);
            d_host.set_causal(true);
            if ri == 0 {
                assert!(!d_dev.has_ple() && d_host.has_ple());
                assert!(
                    d_dev
                        .set_ple(PleStore::open(ple_f32.clone()).unwrap())
                        .is_err()
                );
                let bad_v = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 31, 16, 16);
                let bad_h = PleConfig::direct(f32_path.clone(), 0, PleRowFormat::F32, 32, 8, 16);
                let bad_e = PleConfig::direct(short_path.clone(), 0, PleRowFormat::F32, 32, 16, 16);
                let ngram = PleConfig::single(
                    PleTable {
                        shards: vec![PleShard::new(f32_path.clone(), 0, 32)],
                        format: PleRowFormat::F32,
                        multipliers: vec![3, 5],
                        offsets: vec![0],
                        vocab_sizes: vec![32],
                        token_map: None,
                        row_dim: None,
                        cache_rows: None,
                    },
                    0,
                    16,
                    16,
                );
                let mut mapped = ple_f32.clone();
                mapped.tables[0].token_map = Some(vec![0; 32]);
                for bad in [bad_v, bad_h, bad_e, ngram, mapped] {
                    assert!(d_host.set_ple(PleStore::open(bad).unwrap()).is_err());
                }
            }
            d_dev.load(&wd).unwrap();
            d_host.load(&wd[1..]).unwrap();
            let (w, wants) = (d_dev.tap_width(), d_dev.draft_wants());
            let taps = vec![0.15f32; 8 * w];
            if ri == 0 {
                assert!(matches!(
                    d_host.run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants),
                    Err(Error::Port {
                        entry: 0,
                        role: Role::Ple
                    })
                ));
            }
            let mut store = PleStore::open(ple_f32.clone()).unwrap();
            store.prewarm_direct().unwrap();
            d_host.set_ple(store).unwrap();
            if ri == 0 {
                d_host.warm(8).unwrap();
            }
            let od = d_dev
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let oh = d_host
                .run_taps(0, *anchor, 8, 0, TapsIn::Host(&taps), wants)
                .unwrap();
            let ((id_h, lp_h), (id_d, lp_d)) = (
                d_host.read_draft(&oh).unwrap(),
                d_dev.read_draft(&od).unwrap(),
            );
            assert_eq!(id_h, id_d);
            match (&lp_h, &lp_d) {
                (Some(a), Some(b)) => assert!(
                    a.iter()
                        .zip(b)
                        .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
                ),
                _ => assert_eq!(lp_h, lp_d),
            }
            if ri == 0 {
                let jobs = [
                    TapJob {
                        slot: 0,
                        anchor: 9,
                        start: 10,
                        ctx_pos: 8,
                        taps: TapsIn::Host(&taps[..2 * w]),
                        gumbel: None,
                    },
                    TapJob {
                        slot: 1,
                        anchor: 32,
                        start: 6,
                        ctx_pos: 0,
                        taps: TapsIn::Host(&taps[..6 * w]),
                        gumbel: None,
                    },
                ];
                let bd = d_dev.run_taps_batch(&jobs, wants).unwrap();
                let bh = d_host.run_taps_batch(&jobs, wants).unwrap();
                assert_eq!(
                    d_host.read_draft_coupled(&bh, &[None, None]).unwrap(),
                    d_dev.read_draft_coupled(&bd, &[None, None]).unwrap()
                );
            }
        }
    }
}
