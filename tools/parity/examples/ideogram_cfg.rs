//! Two Sparks, one guidance branch each, over a loopback tunnel.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};
use std::{env, thread};
use tessera_checkpoint::hessian::sha256_hex;
use tessera_engine::{Pick, Settings, gpu, progress::Progress};
use tessera_image::ideogram::pipeline::{Ideogram46, IdeogramOptions, MagicMode};
use tessera_tasks::{
    Error,
    api::ImageRequest,
    flow::{Hook, Step},
    png,
};

const USAGE: &str = "ideogram_cfg listen|connect HOST:PORT WEIGHTS SIDE STEPS SCALE SEED PROMPT NEGATIVE [OUTPUT.png]";

struct Pair {
    socket: TcpStream,
    positive: bool,
    scale: f32,
    send: Vec<u8>,
    receive: Vec<u8>,
}

impl Pair {
    fn connect(addr: SocketAddr, positive: bool, scale: f32) -> Result<Self, Error> {
        if !addr.ip().is_loopback() {
            return Err("use a loopback tunnel".into());
        }
        let timeout = Duration::from_secs(300);
        let socket = if positive {
            let listener = TcpListener::bind(addr)?;
            listener.set_nonblocking(true)?;
            eprintln!("listening {}", listener.local_addr()?);
            let start = Instant::now();
            loop {
                match listener.accept() {
                    Ok((socket, _)) => break socket,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && start.elapsed() < timeout =>
                    {
                        thread::sleep(Duration::from_millis(50))
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        } else {
            TcpStream::connect_timeout(&addr, timeout)?
        };
        socket.set_nodelay(true)?;
        socket.set_read_timeout(Some(timeout))?;
        socket.set_write_timeout(Some(timeout))?;
        Ok(Self {
            socket,
            positive,
            scale,
            send: Vec::new(),
            receive: Vec::new(),
        })
    }

    fn agree(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let digest = sha256_hex(&[bytes]);
        self.socket.write_all(digest.as_bytes())?;
        let mut peer = [0; 64];
        self.socket.read_exact(&mut peer)?;
        if digest.as_bytes() != peer {
            return Err("different inputs or latents on the two ranks".into());
        }
        Ok(())
    }
}

impl Hook for Pair {
    fn before(&mut self, step: &Step, x: &mut [f32]) -> Result<(), Error> {
        if step.index == 0 {
            self.agree(&packed(x))?;
        }
        Ok(())
    }
    fn after(&mut self, step: &mut Step, _: &mut [f32], v: &mut [f32]) -> Result<(), Error> {
        self.agree(
            [
                step.index as u64,
                step.sigma.to_bits() as u64,
                step.next.to_bits() as u64,
                v.len() as u64,
            ]
            .map(u64::to_le_bytes)
            .as_flattened(),
        )?;
        self.send.clear();
        self.send.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.receive.resize(self.send.len(), 0);
        let mut tx = &self.socket;
        let mut rx = &self.socket;
        thread::scope(|s| -> Result<(), Error> {
            let handle = s.spawn(|| tx.write_all(&self.send));
            rx.read_exact(&mut self.receive)?;
            handle.join().map_err(|_| "velocity writer stopped")??;
            Ok(())
        })?;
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
    fn integrated(&mut self, step: &Step, x: &mut [f32]) -> Result<(), Error> {
        if step.index + 1 == step.steps {
            self.agree(&packed(x))?;
        }
        Ok(())
    }
}

fn packed(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [
        role,
        addr,
        dir,
        side,
        steps,
        scale,
        seed,
        prompt,
        negative,
        rest @ ..,
    ] = args.as_slice()
    else {
        return Err(USAGE.into());
    };
    let positive = match role.as_str() {
        "listen" => true,
        "connect" => false,
        _ => return Err(USAGE.into()),
    };
    let (side, steps, scale, seed) = (
        side.parse::<usize>()?,
        steps.parse::<usize>()?,
        scale.parse::<f32>()?,
        seed.parse::<u32>()?,
    );
    if !scale.is_finite() || scale <= 0.0 || scale == 1.0 || rest.len() > 1 {
        return Err(USAGE.into());
    }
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
    let mut req = ImageRequest {
        prompt: prompt.clone(),
        negative_prompt: Some(negative.clone()),
        size: Some((side, side)),
        steps: Some(steps),
        guidance: Some(if positive { 1. } else { 0. }),
        seed,
        ..Default::default()
    };
    let mut warm = req.clone();
    warm.steps = Some(1);
    pipe.generate_latents(&warm, None)?;
    let mut pair = Pair::connect(addr.parse()?, positive, scale)?;
    pair.agree(&serde_json::to_vec(&(
        side, steps, scale, seed, prompt, negative,
    ))?)?;
    pipe.replace_hook(Some(Box::new(pair)));
    let start = Instant::now();
    let both = pipe.generate_latents(&req, None)?;
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "role={role} paired_s={seconds:.4} sha256={}",
        sha256_hex(&[both.bytes()])
    );
    if let Some(path) = rest.first() {
        let image = pipe.generate_images(&req, None)?.remove(0).image;
        if positive {
            std::fs::write(path, png::encode(&image))?;
        }
    }
    pipe.replace_hook(None);
    if positive {
        req.guidance = Some(scale);
        let start = Instant::now();
        let local = pipe.generate_latents(&req, None)?;
        if local.bytes() != both.bytes() {
            return Err("local CFG differs".into());
        }
        println!("single_s={:.4} matched=true", start.elapsed().as_secs_f64());
    }
    Ok(())
}
