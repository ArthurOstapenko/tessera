//! Replays packed noise and reference edits on a loaded device.

use std::{env, path::PathBuf};
use tessera_engine::{Pick, Settings, Tensor, gpu, progress::Progress};
use tessera_image::ideogram::Extras;
use tessera_image::ideogram::pipeline::{Ideogram46, IdeogramOptions, MagicMode};
use tessera_images::klein::noise;
use tessera_tasks::{Error, api::ImageRequest, png};

struct Observe;

impl tessera_images::flow::Hook for Observe {
    fn before(&mut self, _: &tessera_images::flow::Step, _: &mut [f32]) -> Result<(), Error> {
        Ok(())
    }
    fn after(
        &mut self,
        _: &mut tessera_images::flow::Step,
        _: &mut [f32],
        _: &mut [f32],
    ) -> Result<(), Error> {
        Ok(())
    }
}

fn main() -> Result<(), Error> {
    let dir = env::args_os().nth(1).ok_or("pass the weights directory")?;
    let settings = Settings {
        backend: Pick::Gpu(gpu().ok_or("a GPU is required")?),
        ..Default::default()
    };
    let opts = IdeogramOptions {
        largest: 512,
        device_euler: true,
        magic_mode: MagicMode::Off,
        ..Default::default()
    };
    let mut pipe = Ideogram46::open(
        PathBuf::from(dir),
        settings,
        Default::default(),
        opts,
        &Progress::default(),
    )?;
    let mut req = ImageRequest {
        prompt: "A copper cup".into(),
        batch: vec![("A blue box".into(), vec![])],
        size: Some((384, 256)),
        steps: Some(1),
        n: 1,
        seed: 18,
        ..Default::default()
    };
    let rows = 24 * 16;
    let mut data = noise(18, rows * 128);
    data.extend(noise(19, rows * 128));
    let input = Tensor::f32(vec![2, rows, 128], data);
    let seeded = pipe.generate_latents(&req, None)?;
    let pics = pipe.generate_images(&req, None)?;
    req.seed = 112;
    let replay = pipe.generate_latents(&req, Some(&input))?;
    assert_eq!(seeded.shape, input.shape);
    assert!(seeded.floats()?.iter().all(|v| v.is_finite()));
    assert!(seeded.bytes() == replay.bytes());
    let repeated = pipe.generate_images(&req, Some(&input))?;
    let decoded = pipe.decode_latents(&replay, (384, 256))?;
    assert_eq!((pics.len(), repeated.len(), decoded.len()), (2, 2, 2));
    for (i, picture) in pics.iter().enumerate() {
        assert!(picture.image == repeated[i].image && decoded[i] == picture.image);
        let actual = picture
            .info
            .get("render")
            .ok_or("missing seeded metadata")?;
        let duplicate = repeated[i].info.get("render");
        let duplicate = duplicate.ok_or("missing replay metadata")?;
        assert_eq!(actual["seed"], 18 + i as u64);
        assert_eq!(duplicate["generator"], "provided");
    }
    assert!(pipe.decode_latents(&replay, (256, 256)).is_err());
    let mut broken = input.clone();
    broken.shape[0] = 3;
    assert!(pipe.decode_latents(&broken, (384, 256)).is_err());
    broken.shape[0] = 2;
    let mut flat = broken.reshaped(vec![input.len()]);
    flat.shape.clone_from(&input.shape);
    assert!(pipe.generate_latents(&req, Some(&flat)).is_err());
    req.batch.clear();
    assert!(pipe.generate_latents(&req, Some(&input)).is_err());

    let neg = "A plain green square".to_string();
    req.prompt = neg.clone();
    let expected = pipe.generate_images(&req, None)?.remove(0).image;
    req.prompt = "Add a small star".into();
    let encoded = pics.iter().map(|p| png::encode(&p.image));
    req.references = encoded.collect::<Result<_, _>>()?;
    req.guidance = Some(1.);
    for steps in [2, 3, 12] {
        req.steps = Some(steps);
        let device = pipe.generate_latents(&req, None)?;
        let saved = pipe.replace_hook(Some(Box::new(Observe)));
        let host = pipe.generate_latents(&req, None)?;
        pipe.replace_hook(saved);
        assert!(
            device.bytes() == host.bytes(),
            "Euler mismatch at {steps} steps"
        );
    }
    req.steps = Some(1);
    let snapback = |on| Extras {
        snapback: Some(on),
        ..Default::default()
    };
    req.extras = snapback(false).into_extras(None)?;
    let raw = pipe.generate_images(&req, None)?.remove(0).image;
    req.extras = snapback(true).into_extras(Some(&png::encode(&raw)?))?;
    let restored = pipe.generate_images(&req, None)?.remove(0).image;
    assert!(restored == pics[0].image);
    // Guidance 0 draws the negative prompt alone, without images.
    (req.references, req.extras) = (Vec::new(), Default::default());
    (req.guidance, req.negative_prompt) = (Some(0.0), Some(neg));
    assert!(expected == pipe.generate_images(&req, None)?.remove(0).image);
    println!("Passed latent replay, image replay, device Euler, CFG and multi-reference snapback.");
    Ok(())
}
