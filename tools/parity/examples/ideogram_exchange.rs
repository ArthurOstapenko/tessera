//! Time two-rank Ideogram payloads over TCP without model compute.

mod ideogram;

use serde_json::json;
use std::time::Instant;
use tessera_engine::ideogram46::IN_CHANNELS;
use tessera_tasks::Error;
use tessera_testkit::Noise;

const USAGE: &str =
    "ideogram_exchange [--timeout-s N] listen|connect HOST:PORT cfg IMAGE_ROWS STEPS
ideogram_exchange [--timeout-s N] listen|connect HOST:PORT sequence TOTAL_ROWS STEPS LAYERS
Use identical payload arguments on both hosts. Both CFG ranks send velocity concurrently.
The default connection and socket timeout is 60 seconds.
Example sizes at 1024 square: cfg 4096 12, sequence 4160 12 34.";

struct Plan {
    rows: usize,
    steps: usize,
    layers: usize,
    phases: Vec<usize>,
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
    let phases = if layers == 0 {
        let bytes = rows
            .checked_mul(IN_CHANNELS as usize * size_of::<f32>())
            .ok_or("CFG size overflow")?;
        vec![bytes]
    } else {
        if !rows.is_multiple_of(2) {
            return Err("two equal sequence partitions require even total rows".into());
        }
        // Nine remote heads, 256 BF16 channels each.
        let one = (rows / 2)
            .checked_mul(9 * 256 * 2)
            .ok_or("attention size overflow")?;
        vec![one.checked_mul(3).ok_or("QKV size overflow")?, one]
    };
    Ok(Plan {
        rows,
        steps,
        layers,
        phases,
    })
}

fn main() -> Result<(), Error> {
    let Some(opts) = ideogram::Options::parse(USAGE, 60)? else {
        return Ok(());
    };
    let plan = plan(&opts.fields)?;
    let rounds = plan
        .steps
        .checked_mul(plan.layers.max(1))
        .ok_or("round count overflow")?;
    let bytes = plan
        .phases
        .iter()
        .try_fold(0usize, |n, &size| n.checked_add(size))
        .ok_or("payload size overflow")?;
    let largest = *plan.phases.iter().max().ok_or("empty exchange")?;
    let total = bytes.checked_mul(rounds).ok_or("byte count overflow")?;
    let mut out = Vec::new();
    out.try_reserve_exact(largest)?;
    let mut noise = Noise(u64::from(opts.listen));
    for _ in 0..largest / 4 {
        out.extend(noise.word().to_le_bytes());
    }
    let mut input = Vec::new();
    input.try_reserve_exact(largest)?;
    input.resize(largest, 0);
    let peer = opts.connect()?;
    let tag =
        [2, plan.rows, plan.steps, plan.layers, largest, bytes].map(|n| (n as u64).to_be_bytes());
    peer.agree(tag.as_flattened(), "payload arguments")?;
    let start = Instant::now();
    for _ in 0..rounds {
        for &size in &plan.phases {
            peer.exchange(&mut out, &[], &mut input[..size])?;
        }
    }
    peer.agree(b"finished", "completion")?;
    let elapsed = start.elapsed().as_secs_f64();
    drop(peer);
    let mut peer = Noise(u64::from(!opts.listen));
    for word in input.as_chunks::<4>().0 {
        if *word != peer.word().to_le_bytes() {
            return Err("final payload mismatch".into());
        }
    }
    let report = json!({
        "role": if opts.listen { "listen" } else { "connect" }, "mode": opts.fields[0], "rows": plan.rows,
        "steps": plan.steps, "layers": plan.layers, "phases": plan.phases.len() * rounds,
        "phase_bytes": plan.phases, "bytes_each_way": total,
        "seconds": elapsed, "gbps_each_way": total as f64 * 8e-9 / elapsed,
    });
    println!("{report}");
    Ok(())
}
