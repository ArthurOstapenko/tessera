//! Two Sparks, one guidance branch each, over a loopback tunnel.

mod ideogram;

use std::net::SocketAddr;
use std::rc::Rc;
use std::time::Instant;
use tessera_checkpoint::hessian::sha256_hex;
use tessera_engine::{Pick, Settings, Tensor, gpu, progress::Progress};
use tessera_image::ideogram::pipeline::{Ideogram46, IdeogramOptions, MagicMode};
use tessera_images::flow::{Hook, Step};
use tessera_tasks::{Error, api::ImageRequest, png};

const USAGE: &str = "ideogram_cfg [--timeout-s N] listen|connect IP:PORT WEIGHTS SIDE STEPS SCALE SEED PROMPT NEGATIVE [OUTPUT.png]
Use a loopback tunnel. Each output path is local and optional.
The default connection and socket timeout is 300 seconds.
Each measurement follows one full warmup with the same inputs.";

struct Pair {
    peer: Rc<ideogram::Peer>,
    positive: bool,
    scale: f32,
    send: Vec<u8>,
    receive: Vec<u8>,
}

impl Hook for Pair {
    fn before(&mut self, step: &Step, x: &mut [f32]) -> Result<(), Error> {
        if step.index == 0 {
            self.send.clear();
            self.send.extend(x.iter().flat_map(|x| x.to_le_bytes()));
            let digest = sha256_hex(&[&self.send]);
            self.peer.agree(digest.as_bytes(), "initial latents")?;
        }
        Ok(())
    }

    fn after(&mut self, step: &mut Step, _: &mut [f32], v: &mut [f32]) -> Result<(), Error> {
        let header = [
            step.index as u64,
            step.sigma.to_bits() as u64,
            step.next.to_bits() as u64,
            v.len() as u64,
        ]
        .map(u64::to_le_bytes);
        let tag = header.as_flattened();
        self.send.clear();
        self.send.extend_from_slice(tag);
        self.send.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.receive.resize(size_of_val(v), 0);
        self.peer.exchange(&mut self.send, tag, &mut self.receive)?;
        for (x, &bytes) in v.iter_mut().zip(self.receive.as_chunks::<4>().0) {
            let remote = f32::from_le_bytes(bytes);
            let (pos, neg) = if self.positive {
                (*x, remote)
            } else {
                (remote, *x)
            };
            *x = neg + self.scale * (pos - neg);
        }
        Ok(())
    }
}

struct Sample {
    latents: Tensor,
    digest: String,
    warmup_s: f64,
    seconds: f64,
}

fn measure(
    pipe: &mut Ideogram46,
    request: &ImageRequest,
    peer: Option<&ideogram::Peer>,
) -> Result<Sample, Error> {
    let start = Instant::now();
    let warmup = pipe.generate_latents(request, None)?;
    let warmup_s = start.elapsed().as_secs_f64();
    if let Some(peer) = peer {
        let digest = sha256_hex(&[warmup.bytes()]);
        peer.agree(digest.as_bytes(), "warmup latents")?;
    }
    drop(warmup);
    let start = Instant::now();
    let latents = pipe.generate_latents(request, None)?;
    let seconds = start.elapsed().as_secs_f64();
    let digest = sha256_hex(&[latents.bytes()]);
    if let Some(peer) = peer {
        peer.agree(digest.as_bytes(), "final latents")?;
    }
    Ok(Sample {
        latents,
        digest,
        warmup_s,
        seconds,
    })
}

fn main() -> Result<(), Error> {
    let Some(opts) = ideogram::Options::parse(USAGE, 300)? else {
        return Ok(());
    };
    let [dir, side, steps, scale, seed, prompt, negative, rest @ ..] = opts.fields.as_slice()
    else {
        return Err(USAGE.into());
    };
    let (side, steps, scale, seed) = (
        side.parse::<usize>()?,
        steps.parse::<usize>()?,
        scale.parse::<f32>()?,
        seed.parse::<u64>()?,
    );
    if !scale.is_finite()
        || scale <= 0.0
        || scale == 1.0
        || rest.len() > 1
        || side == 0
        || steps == 0
    {
        return Err(USAGE.into());
    }
    if !opts.address.parse::<SocketAddr>()?.ip().is_loopback() {
        return Err("use a loopback tunnel".into());
    }
    let peer = Rc::new(opts.connect()?);
    let args = serde_json::to_vec(&("cfg-v2", side, steps, scale, seed, prompt, negative))?;
    peer.agree(sha256_hex(&[&args]).as_bytes(), "CFG inputs")?;
    let mut pipe = Ideogram46::open(
        dir.into(),
        Settings {
            backend: Pick::Gpu(gpu().ok_or("expected GPU")?),
            ..Default::default()
        },
        Default::default(),
        IdeogramOptions {
            largest: side,
            magic_mode: MagicMode::Off,
            ..Default::default()
        },
        &Progress::default(),
    )?;
    peer.agree(b"ready", "model readiness")?;
    let mut req = ImageRequest {
        prompt: prompt.clone(),
        // The guidance 0 branch alone reads the negative prompt.
        negative_prompt: (!opts.listen).then(|| negative.clone()),
        size: Some((side, side)),
        steps: Some(steps),
        guidance: Some(if opts.listen { 1. } else { 0. }),
        seed,
        ..Default::default()
    };
    let pair = Pair {
        peer: Rc::clone(&peer),
        positive: opts.listen,
        scale,
        send: Vec::new(),
        receive: Vec::new(),
    };
    let old = pipe.replace_hook(Some(Box::new(pair)));
    let result = measure(&mut pipe, &req, Some(&peer));
    drop(pipe.replace_hook(old));
    drop(peer);
    let both = result?;
    let role = if opts.listen { "listen" } else { "connect" };
    println!(
        "role={role} paired_s={:.4} sha256={} paired_warmup_s={:.4} warmup_steps={steps}",
        both.seconds, both.digest, both.warmup_s
    );
    if opts.listen {
        (req.guidance, req.negative_prompt) = (Some(scale), Some(negative.clone()));
        let local = measure(&mut pipe, &req, None)?;
        let matched = both.latents.shape == local.latents.shape
            && both.latents.bytes() == local.latents.bytes();
        println!(
            "single_s={:.4} matched={matched} single_warmup_s={:.4} warmup_steps={steps} sha256={}",
            local.seconds, local.warmup_s, local.digest
        );
        if !matched {
            return Err("local CFG differs".into());
        }
    }
    if let Some(path) = rest.first() {
        let images = pipe.decode_latents(&both.latents, (side, side))?;
        let [image] = images.as_slice() else {
            return Err("expected one decoded image".into());
        };
        std::fs::write(path, png::encode(image)?)?;
    }
    Ok(())
}
