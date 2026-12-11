//! Time two-rank Ideogram payloads over TCP without model compute.

use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{env, thread};
use tessera_engine::ideogram46::IN_CHANNELS;
use tessera_tasks::Error;
use tessera_testkit::Noise;

const USAGE: &str = "ideogram_exchange listen|connect HOST:PORT cfg IMAGE_ROWS STEPS
ideogram_exchange listen|connect HOST:PORT sequence TOTAL_ROWS STEPS LAYERS
Use identical payload arguments on both hosts. The listener owns the positive CFG pass.
Example sizes at 1024 square: cfg 4096 12, sequence 4160 12 34.";

struct Plan {
    rows: usize,
    steps: usize,
    layers: usize,
    send: usize,
    back: usize,
}

fn plan(fields: &[String]) -> Result<Plan, Error> {
    let (rows, steps, layers) = match fields {
        [mode, rows, steps] if mode == "cfg" => (rows, steps, 0),
        [mode, rows, steps, layers] if mode == "sequence" => {
            let layers: usize = layers.parse()?;
            if layers == 0 {
                return Err("expected at least one layer".into());
            }
            (rows, steps, layers)
        }
        _ => return Err(USAGE.into()),
    };
    let rows: usize = rows.parse()?;
    let steps: usize = steps.parse()?;
    if rows == 0 || steps == 0 {
        return Err("expected positive rows and steps".into());
    }
    let (send, back) = if layers == 0 {
        let bytes = rows
            .checked_mul(IN_CHANNELS as usize * size_of::<f32>())
            .ok_or("CFG size overflow")?;
        (bytes, bytes)
    } else {
        if !rows.is_multiple_of(2) {
            return Err("two equal sequence partitions require even total rows".into());
        }
        // Nine remote heads, 256 BF16 channels each.
        let one = (rows / 2)
            .checked_mul(9 * 256 * 2)
            .ok_or("attention size overflow")?;
        (one.checked_mul(3).ok_or("QKV size overflow")?, one)
    };
    Ok(Plan {
        rows,
        steps,
        layers,
        send,
        back,
    })
}

fn socket(listen: bool, address: &str) -> Result<TcpStream, Error> {
    let stream = if listen {
        let listener = TcpListener::bind(address)?;
        eprintln!("listening {}", listener.local_addr()?);
        listener.accept()?.0
    } else {
        TcpStream::connect(address)?
    };
    stream.set_nodelay(true)?;
    let timeout = Some(Duration::from_secs(60));
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;
    Ok(stream)
}

fn agree(mut stream: &TcpStream, plan: &Plan) -> Result<(), Error> {
    let mut tag = Vec::new();
    for number in [plan.rows, plan.steps, plan.layers, plan.send, plan.back] {
        tag.extend((number as u64).to_be_bytes());
    }
    stream.write_all(&tag)?;
    let mut peer = vec![0; tag.len()];
    stream.read_exact(&mut peer)?;
    if tag != peer {
        return Err("payload arguments differ between hosts".into());
    }
    Ok(())
}

fn cfg(
    mut stream: &TcpStream,
    listen: bool,
    out: &[u8],
    input: &mut [u8],
    steps: usize,
) -> Result<(), Error> {
    for _ in 0..steps {
        if listen {
            stream.read_exact(input)?;
            stream.write_all(out)?;
        } else {
            stream.write_all(out)?;
            stream.read_exact(input)?;
        }
    }
    Ok(())
}

fn sequence(
    mut stream: &TcpStream,
    plan: &Plan,
    out: &[u8],
    input: &mut [u8],
) -> Result<(), Error> {
    let (order, jobs) = mpsc::channel::<usize>();
    let (done, status) = mpsc::channel();
    thread::scope(move |scope| {
        scope.spawn(move || {
            for bytes in jobs {
                if done.send(stream.write_all(&out[..bytes])).is_err() {
                    break;
                }
            }
        });
        for _ in 0..plan.steps {
            for _ in 0..plan.layers {
                for bytes in [plan.send, plan.back] {
                    order.send(bytes)?;
                    stream.read_exact(&mut input[..bytes])?;
                    status.recv()??;
                }
            }
        }
        Ok(())
    })
}

fn main() -> Result<(), Error> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] {
        println!("{USAGE}");
        return Ok(());
    }
    let [role, address, fields @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let listen = match role.as_str() {
        "listen" => true,
        "connect" => false,
        _ => return Err(USAGE.into()),
    };
    let plan = plan(fields)?;
    let rounds = plan
        .steps
        .checked_mul(plan.layers.max(1))
        .ok_or("round count overflow")?;
    let bytes = if plan.layers == 0 {
        plan.send
    } else {
        plan.send
            .checked_add(plan.back)
            .ok_or("payload size overflow")?
    };
    let total = bytes.checked_mul(rounds).ok_or("byte count overflow")?;
    let mut out = Vec::new();
    out.try_reserve_exact(plan.send)?;
    let mut noise = Noise(u64::from(listen));
    for _ in 0..plan.send / 4 {
        out.extend(noise.word().to_le_bytes());
    }
    let mut input = Vec::new();
    input.try_reserve_exact(plan.send)?;
    input.resize(plan.send, 0);
    let stream = socket(listen, address)?;
    agree(&stream, &plan)?;
    let start = Instant::now();
    if plan.layers == 0 {
        cfg(&stream, listen, &out, &mut input, plan.steps)?;
    } else {
        sequence(&stream, &plan, &out, &mut input)?;
    }
    agree(&stream, &plan)?;
    let elapsed = start.elapsed().as_secs_f64();
    let mut peer = Noise(u64::from(!listen));
    for word in input.as_chunks::<4>().0 {
        if *word != peer.word().to_le_bytes() {
            return Err("final payload mismatch".into());
        }
    }
    let report = json!({
        "role": role, "mode": fields[0], "rows": plan.rows,
        "steps": plan.steps, "layers": plan.layers, "phases": 2 * rounds,
        "phase_bytes": [plan.send, plan.back], "bytes_each_way": total,
        "seconds": elapsed, "gbps_each_way": total as f64 * 8e-9 / elapsed,
    });
    println!("{report}");
    Ok(())
}
