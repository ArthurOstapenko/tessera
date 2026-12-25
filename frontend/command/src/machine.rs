//! `machine`: the device and memory of this machine.

#[cfg(test)]
mod machine_test;

use crate::size::specs;
use crate::source::Stop;
use serde_json::json;
use tessera_recipe::v2::{self, Ask, Bundle};
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Sink, Task};

/// Print this machine's device, memory and free memory.
#[derive(Task)]
#[task(example = "show the hardware and memory of this machine")]
pub struct Machine {}

/// Bytes as GiB, to one decimal place.
fn gb(bytes: u64) -> f64 {
    (bytes as f64 * 10.0 / (1u64 << 30) as f64).round() / 10.0
}

/// Reads a single `--flag <value>` pair from `flags`.
pub(crate) fn flag_value(flags: &[String], name: &str) -> Option<String> {
    let idx = flags.iter().rposition(|f| f == name)?;
    flags.get(idx + 1).cloned()
}

/// Reads `--manifest <name>` for the first model in `flags`.
pub(crate) fn manifest_flag(flags: &[String]) -> Option<&str> {
    let end = flags
        .iter()
        .position(|f| f == "--also" || f == "--")
        .unwrap_or(flags.len());
    let head = &flags[..end];
    let idx = head.iter().rposition(|f| f == "--manifest")?;
    head.get(idx + 1).map(String::as_str)
}

/// Reads cluster interconnect fabric from serve flags, if given.
pub(crate) fn fabric_flag(flags: &[String]) -> Option<String> {
    if let Some(shape) = flag_value(flags, "--mentat-shape") {
        return Some(shape);
    }
    if flags.iter().any(|f| f == "--ring") {
        return Some("ring".into());
    }
    if flags.iter().any(|f| f == "--verbs") {
        return Some("mesh".into());
    }
    None
}

/// Counts ranks given by `--peers`, `--ranks`, or mentat env.
pub(crate) fn peers_count(flags: &[String]) -> Option<u32> {
    if let Some(val) = flag_value(flags, "--peers") {
        let n = val.split(',').filter(|s| !s.trim().is_empty()).count();
        return (n > 0).then_some(n as u32);
    }
    if let Some(val) = flag_value(flags, "--ranks") {
        return val.parse::<u32>().ok().filter(|&n| n > 0);
    }
    let env = tessera_frontend_settings::mentat();
    let active = env.addr.is_some() || flags.iter().any(|f| f == "--mentat");
    active.then(|| env.ranks.filter(|&n| n > 0)).flatten()
}

/// Builds a v2 `Ask` with CLI serve overrides.
pub(crate) fn v2_ask(base: &Ask, rest: &[String]) -> Result<Ask, Stop> {
    let mut ask = base.clone();
    // A hand-set pool may use any slot count.
    let by_hand = rest.iter().any(|f| f == "--kv-cache-tokens");
    let mut i = 0;
    while i < rest.len() {
        let next = || rest.get(i + 1).ok_or(Stop::Usage);
        match rest[i].as_str() {
            "--slots" => {
                let n = next()?.parse::<u32>().ok().filter(|&n| n > 0);
                let n = n.ok_or(Stop::Usage)?;
                ask.slots = (!by_hand).then_some(n);
                i += 2;
            }
            "--kv-dtype" => {
                let v = rest.get(i + 1).filter(|s| !s.is_empty());
                ask.kv_dtype = Some(v.ok_or(Stop::Usage)?.clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    Ok(ask)
}

/// Free device bytes, aligned with `size::room`.
pub(crate) fn free_bytes(specs: &crate::size::Specs) -> Option<u64> {
    match specs.integrated {
        true => Some(crate::size::room(specs)),
        false => specs.free,
    }
}

/// Validates a multi-node `:Nx` recipe selector against rank flags.
pub(crate) fn check_spec_count(bundle: &Bundle, peers: Option<u32>) -> Result<(), Stop> {
    let Some(n) = bundle.spec_count.filter(|&n| n > 1) else {
        return Ok(());
    };
    match peers {
        None => Err(Stop::Failed(format!(
            "{}: :{n}x multi-node recipe requires --peers, --ranks, or --mentat",
            bundle.source
        ))),
        Some(p) if u64::from(p) != n => Err(Stop::Failed(format!(
            "{}: selector :{n}x conflicts with {p} ranks from --peers/--ranks",
            bundle.source
        ))),
        Some(_) => Ok(()),
    }
}

/// Agrees on the smallest installed memory across ranks.
pub(crate) fn sync_v2_machine(
    ranks: &mut tessera_serve::ranks::Ranks,
    model: &str,
    rest: &[String],
    bundle: &Bundle,
    progress: &tessera_engine::progress::Progress,
) -> Result<v2::Machine, Stop> {
    let settings = tessera_frontend_settings::read();
    let specs = specs(&settings);
    sync_v2_machine_with(ranks, model, rest, bundle, &specs, &settings, progress)
}

/// Like [`sync_v2_machine`], using explicit `specs` and `settings`.
pub(crate) fn sync_v2_machine_with(
    ranks: &mut tessera_serve::ranks::Ranks,
    model: &str,
    rest: &[String],
    bundle: &Bundle,
    specs: &crate::size::Specs,
    settings: &tessera_engine::Settings,
    progress: &tessera_engine::progress::Progress,
) -> Result<v2::Machine, Stop> {
    let nodes = Some(ranks.count() as u32)
        .filter(|&n| n > 1)
        .or_else(|| peers_count(rest));
    let mut m = v2_machine(specs, nodes, fabric_flag(rest), Some(bundle))?;
    let mine = tessera_serve::ranks::MemoryBounds {
        device_memory_bytes: m.device_memory_bytes,
        host_memory_bytes: m.host_memory_bytes,
    };
    let agreed = ranks
        .sync_memory(model, settings, progress, mine)
        .map_err(Stop::Failed)?;
    if m.fabric.is_none() {
        m.fabric = ranks.fabric_kind().map(String::from);
    }
    m.device_memory_bytes = agreed.device_memory_bytes;
    m.host_memory_bytes = agreed.host_memory_bytes;
    Ok(m)
}

/// Builds a v2 machine description from probed hardware specs.
pub(crate) fn v2_machine(
    specs: &crate::size::Specs,
    nodes: Option<u32>,
    fabric: Option<String>,
    bundle: Option<&Bundle>,
) -> Result<v2::Machine, tessera_recipe::Error> {
    let want_backend = bundle.and_then(|b| b.spec_backend.as_deref());
    let switched = want_backend.is_some_and(|b| b != specs.backend);
    let backend = want_backend.unwrap_or(&specs.backend).to_string();
    let shares = match switched {
        true => v2::shares_host_memory(&backend, ""),
        false => specs.integrated,
    };
    let (device_arch, device) = match switched {
        true => (String::new(), String::new()),
        false => (
            crate::source::kindling_arch(&backend, &specs.arch).into(),
            specs.name.clone(),
        ),
    };
    if let (Some(p), Some(b)) = (nodes, bundle)
        && let Some(s) = b.spec_count
        && u64::from(p) != s
    {
        return Err(tessera_recipe::Error::Kindling(format!(
            "{}: selector :{s}x conflicts with {p} ranks from --peers/--ranks",
            b.source
        )));
    }
    let nodes = nodes
        .or_else(|| bundle.and_then(|b| b.spec_count).map(|n| n as u32))
        .unwrap_or(1)
        .max(1);
    let device_memory_bytes = match switched && shares {
        true => specs.host[0],
        false => specs.memory,
    };
    Ok(v2::Machine {
        backend,
        device_arch,
        device,
        nodes,
        fabric,
        shares_host_memory: shares,
        device_memory_bytes,
        host_memory_bytes: specs.host[0],
        tesserax: crate::source::release().map(String::from),
    })
}

impl Run<()> for Machine {
    fn run(self, _: (), sink: &mut dyn Sink) -> Result<(), Error> {
        let settings = tessera_frontend_settings::read();
        let specs = specs(&settings);
        let v2m = v2_machine(&specs, None, None, None).map_err(crate::source::Stop::from)?;
        let classified = v2::classify(&v2m).map_err(crate::source::Stop::from)?;
        let free = free_bytes(&specs);
        sink.record(json!({
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "device": specs.name,
            "backend": specs.backend,
            "device_arch": specs.arch,
            "driver": specs.driver,
            "shares_host_memory": specs.integrated,
            "device_memory_gb": gb(specs.memory),
            "device_free_gb": free.map(gb),
            "host_memory_gb": gb(specs.host[0]),
            "host_available_gb": gb(specs.host[1]),
            "ram_step": classified.ram_step,
            "class": classified.class,
        }));
        Ok(())
    }
}

crate::task::cli_entry!("machine": Machine, crate::task::OnMachine, false);
