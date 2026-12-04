//! Inspect or compact host memory.
use crate::source::Stop;
use tessera_engine::{CompactOptions, HostStats, compact_memory};

pub(crate) fn options(args: &[String]) -> Result<(CompactOptions, bool), Stop> {
    let mut opts = CompactOptions::default();
    let mut json = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--dry-run" => opts.dry_run = true,
            "--report-only" => opts.report_only = true,
            "--force" => opts.force = true,
            "--headroom-mib" => {
                opts.headroom_mib = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or(Stop::Usage)?
            }
            _ => return Err(Stop::Usage),
        }
    }
    Ok((opts, json))
}

fn summary(label: &str, s: &HostStats) {
    let show = |v: Option<u64>| v.map_or_else(|| "unknown".into(), |v| v.to_string());
    let frag = s.fragmentation.as_ref().map_or_else(
        || "unknown".into(),
        |f| format!("{:?} ({:.1}% below target)", f.level, 100.0 * f.unusable),
    );
    println!(
        "{label}: MemFree={} KiB, MemAvailable={} KiB, SecPageTables={} KiB, HardwareCorrupted={} KiB, {} KiB blocks={}, fragmentation={frag}",
        s.free_kib,
        s.available_kib,
        show(s.sec_page_tables_kib),
        show(s.hardware_corrupted_kib),
        s.block_kib,
        show(s.target_blocks)
    );
}

pub fn run(args: &[String]) -> Result<(), Stop> {
    let (opts, json) = options(args)?;
    let report = compact_memory(&opts).map_err(|e| Stop::Failed(e.to_string()))?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| Stop::Failed(e.to_string()))?
        );
    } else {
        summary("Before", &report.before);
        for pass in report.sweeps {
            println!(
                "{} KiB sweep: allocated {} of {} additional pages",
                pass.page_kib, pass.allocated, pass.requested
            );
        }
        if let Some(after) = report.after {
            summary("After", &after)
        }
        if opts.dry_run {
            println!("Dry run: kernel settings remain unchanged.");
        }
    }
    Ok(())
}
