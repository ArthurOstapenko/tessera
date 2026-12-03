//! The views of `Shown` results.

use serde_json::Value;
use std::path::PathBuf;
use tern_sdk::Node;
use tern_sdk::spans;
use tern_sdk::ui::{self, Column, TableRow, TextAlign, TextCell, Token, Tone, Truncate};
use tessera_tasks::task::Shown;

/// The node for one `Shown` result.
pub(crate) fn view<M>(shown: &Shown<'_>) -> Node<M> {
    match shown {
        Shown::Size(v) => size_view(v).into(),
        Shown::Kernels(v) => kernels_view(v).into(),
        Shown::Markdown(text) => ui::md(text.to_string()).into(),
        Shown::Hosts(rows) => hosts_view(rows),
        Shown::Failed(message, hint) => failed_view(message, hint.as_deref()).into(),
        Shown::Paths(paths) => paths_view(paths),
    }
}

/// One path a row. A builtin recipe has no path.
fn paths_view<M>(paths: &[(String, PathBuf)]) -> Node<M> {
    let mut kv = ui::kv();
    for (key, dir) in paths {
        if !dir.as_os_str().is_empty() {
            let path = ui::span(dir.display().to_string()).style(Token::Path);
            kv = kv.item(key.as_str(), path);
        }
    }
    kv.into()
}

fn gbytes(n: u64) -> String {
    format!("{:.1} GB", n as f64 / 1e9)
}

fn gbytes_signed(n: i64) -> String {
    format!("{:.1} GB", n as f64 / 1e9)
}

fn num(v: Option<&Value>) -> Option<u64> {
    v.and_then(|v| v.as_u64())
}

fn size_view<M>(v: &Value) -> ui::Col<M> {
    let boot = v.get("boot");
    let mut col = match boot {
        Some(boot) => boot_view(boot),
        None => plan_view(v),
    };
    let mut items = Vec::new();
    if let Some(model) = v.get("model").and_then(|m| m.as_str()) {
        items.push(("Model", model.to_owned()));
    }
    if let Some(ctx) = v.get("ctx").and_then(|c| c.as_u64()) {
        items.push(("ctx", ctx.to_string()));
    }
    if let Some(slots) = v.get("slots").and_then(|s| s.as_u64()) {
        items.push(("Slots", slots.to_string()));
    }
    if let Some(device) = v.get("device") {
        let name = device
            .get("name")
            .expect("device.name")
            .as_str()
            .expect("device.name is a string");
        let backend = device
            .get("backend")
            .expect("device.backend")
            .as_str()
            .expect("device.backend is a string");
        items.push(("Device", format!("{name} — {backend}")));
    }
    if boot.is_none() {
        for (key, value) in [
            ("Weights", num(v.get("weights"))),
            ("kv", num(v.get("kv"))),
            ("Scratch", num(v.get("scratch"))),
            ("Load copy", num(v.get("load_copy"))),
            ("Attic", num(v.get("attic"))),
        ] {
            if let Some(value) = value {
                items.push((key, gbytes(value)));
            }
        }
    }
    if let Some(host) = v.get("host") {
        if let Some(total) = num(host.get("total")) {
            items.push(("Host total", gbytes(total)));
        }
        if let Some(available) = num(host.get("available")) {
            items.push(("Host available", gbytes(available)));
        }
    }
    let mut kv = ui::kv();
    for (key, value) in items {
        kv = kv.item(key, value);
    }
    col = col.child(kv);
    col
}

fn plan_view<M>(v: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(need) = num(v.get("need")) {
        items.push(ui::StatItem::new("Need", gbytes(need)));
    }
    if let Some(free) = v
        .get("device")
        .and_then(|d| d.get("free"))
        .and_then(Value::as_u64)
    {
        items.push(ui::StatItem::new("Device free", gbytes(free)));
    }
    if let Some(headroom) = v.get("headroom").and_then(Value::as_i64) {
        let tone = if headroom < 0 {
            Tone::Error
        } else {
            Tone::Success
        };
        items.push(ui::StatItem::new("Headroom", gbytes_signed(headroom)).tone(tone));
    }
    if let Some(fits) = v.get("fits").and_then(Value::as_bool) {
        let tone = if fits { Tone::Success } else { Tone::Error };
        let value = if fits { "yes" } else { "no" };
        items.push(ui::StatItem::new("Fits", value).tone(tone));
    }
    ui::col().gap("lg").child(ui::stats(items))
}

fn boot_view<M>(boot: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(seconds) = boot.get("load_seconds").and_then(Value::as_f64) {
        items.push(ui::StatItem::new("Load", format!("{seconds:.1} s")));
    }
    if let Some(seconds) = boot.get("first_step_seconds").and_then(Value::as_f64) {
        items.push(ui::StatItem::new("First step", format!("{seconds:.1} s")));
    }
    if let Some(rss) = num(boot.get("peak_rss")) {
        items.push(ui::StatItem::new("Peak memory", gbytes(rss)));
    }
    if let Some(used) = num(boot.get("peak_device_used")) {
        items.push(ui::StatItem::new("Peak device", gbytes(used)));
    }
    let mut col = ui::col().gap("lg").child(ui::stats(items));
    if let Some(phases) = boot.get("phases").and_then(Value::as_array) {
        col = col.child(phases_table(phases));
    }
    col
}

fn phases_table<M>(phases: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("name", "Name").grow(1.0));
    table = table.col(
        Column::new("seconds", "Seconds")
            .align(TextAlign::End)
            .mono(true),
    );
    for (i, phase) in phases.iter().enumerate() {
        let name = phase
            .get("name")
            .expect("phase.name")
            .as_str()
            .expect("phase.name is a string");
        let mut row = TableRow::new(format!("phase{i}")).cell("name", TextCell::new(name));
        if let Some(seconds) = phase.get("seconds").and_then(Value::as_f64) {
            row = row.cell("seconds", TextCell::new(format!("{seconds:.1}")));
        }
        table = table.row(row);
    }
    table.into()
}

fn kernels_view<M>(v: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(total) = num(v.get("total")) {
        items.push(ui::StatItem::new("Kernels", total.to_string()));
    }
    if let Some(failed) = num(v.get("failed")) {
        let stat = ui::StatItem::new("Failed", failed.to_string());
        let stat = if failed > 0 {
            stat.tone(Tone::Error)
        } else {
            stat
        };
        items.push(stat);
    }
    if let Some(spilling) = num(v.get("spilling")) {
        let stat = ui::StatItem::new("Spilling", spilling.to_string());
        let stat = if spilling > 0 {
            stat.tone(Tone::Warning)
        } else {
            stat
        };
        items.push(stat);
    }
    let mut col = ui::col().gap("lg").child(ui::stats(items));
    let arch = v
        .get("arch")
        .expect("arch")
        .as_str()
        .expect("arch is a string");
    let mut note = vec![
        ui::span("arch "),
        ui::span(arch.to_owned()).style(Token::Mono),
    ];
    if let Some(nvrtc) = v.get("nvrtc").and_then(|n| n.as_str()) {
        note.push(ui::span(" · nvrtc "));
        note.push(ui::span(nvrtc.to_owned()).style(Token::Mono));
    }
    if let Some(ptxas) = v.get("ptxas").and_then(|p| p.as_str()) {
        note.push(ui::span(" · ptxas "));
        note.push(ui::span(ptxas.to_owned()).style(Token::Mono));
    }
    col = col.child(ui::text(note).tone(Tone::Muted));
    if let Some(kernels) = v.get("kernels").and_then(Value::as_array) {
        col = col.child(kernels_table(kernels));
        for (error, entries) in failures(kernels) {
            let head = match entries.as_slice() {
                [entry] => (*entry).to_owned(),
                _ => format!("{} kernels", entries.len()),
            };
            let mut card = ui::card().head(head).tone(Tone::Error);
            if entries.len() > 1 {
                card = card.meta(names(&entries));
            }
            col = col.child(card.child(ui::code(error.to_owned())));
        }
    }
    col
}

/// Failed kernels grouped by error, in first-seen order.
fn failures(kernels: &[Value]) -> Vec<(&str, Vec<&str>)> {
    let mut out: Vec<(&str, Vec<&str>)> = Vec::new();
    for kernel in kernels {
        let Some(error) = kernel.get("error").and_then(Value::as_str) else {
            continue;
        };
        let entry = kernel["entry"].as_str().expect("kernel.entry is a string");
        match out.iter_mut().find(|(e, _)| *e == error) {
            Some((_, entries)) => entries.push(entry),
            None => out.push((error, vec![entry])),
        }
    }
    out
}

/// Three names or fewer, else two and a count.
fn names(entries: &[&str]) -> String {
    match entries {
        [a, b, c] => format!("{a}, {b}, {c}"),
        [a, b, rest @ ..] if !rest.is_empty() => format!("{a}, {b} and {} more", rest.len()),
        _ => entries.join(", "),
    }
}

fn kernels_table<M>(kernels: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("kernel", "Kernel").grow(1.0));
    table = table.col(Column::new("rule", "Rule"));
    table = table.col(Column::new("kind", "Kind"));
    // Compile stats exist only where the kernels built.
    let built = kernels
        .iter()
        .any(|k| k.get("stats").is_some_and(|s| !s.is_null()));
    if built {
        for (id, head) in [("regs", "Regs"), ("smem", "Shared"), ("spill", "Spill")] {
            table = table.col(Column::new(id, head).align(TextAlign::End).mono(true));
        }
    }
    for (i, kernel) in kernels.iter().enumerate() {
        let entry = kernel
            .get("entry")
            .expect("kernel.entry")
            .as_str()
            .expect("kernel.entry is a string");
        let rule = kernel
            .get("rule")
            .expect("kernel.rule")
            .as_str()
            .expect("kernel.rule is a string");
        let kind = kernel
            .get("kind")
            .expect("kernel.kind")
            .as_str()
            .expect("kernel.kind is a string");
        let failed = kernel.get("error").and_then(|e| e.as_str()).is_some();
        let dot = if failed { Tone::Error } else { Tone::Success };
        let stats = kernel.get("stats");
        let regs = stats.and_then(|s| s.get("regs")).and_then(Value::as_u64);
        let smem = stats.and_then(|s| s.get("smem")).and_then(Value::as_u64);
        let spill = stats
            .and_then(|s| s.get("spill_bytes"))
            .and_then(Value::as_u64);
        let mut row = TableRow::new(format!("kernel{i}"))
            .cell("kernel", TextCell::new(entry).dot(dot))
            .cell("rule", TextCell::new(rule))
            .cell("kind", TextCell::new(kind));
        if let Some(regs) = regs {
            row = row.cell("regs", TextCell::new(regs.to_string()));
        }
        if let Some(smem) = smem {
            row = row.cell("smem", TextCell::new(smem.to_string()));
        }
        if let Some(spill) = spill {
            row = row.cell("spill", TextCell::new(spill.to_string()));
        }
        table = table.row(row);
    }
    table.into()
}

fn hosts_view<M>(rows: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("host", "Host").grow(1.0));
    table = table.col(Column::new("platform", "Platform"));
    table = table.col(Column::new("state", "State"));
    table = table.col(Column::new("path", "Path").truncate(Truncate::Middle));
    table = table.col(Column::new("version", "Version").mono(true));
    for (i, row) in rows.iter().enumerate() {
        let host = row
            .get("host")
            .expect("host.host")
            .as_str()
            .expect("host.host is a string");
        let failed = row.get("error").and_then(|e| e.as_str()).is_some();
        let dot = if failed { Tone::Error } else { Tone::Success };
        let mut table_row =
            TableRow::new(format!("host{i}")).cell("host", TextCell::new(host).dot(dot));
        if let Some(platform) = row.get("platform").and_then(|p| p.as_str()) {
            table_row = table_row.cell("platform", TextCell::new(platform));
        }
        if let Some(error) = row.get("error").and_then(|e| e.as_str()) {
            let state: tern_sdk::ui::Text =
                spans![ui::span(error.to_owned()).style(Token::Error)].into();
            table_row = table_row.cell("state", TextCell::new(state));
        } else if let Some(state) = row.get("state").and_then(|s| s.as_str()) {
            table_row = table_row.cell("state", TextCell::new(state));
        }
        if let Some(path) = row.get("path").and_then(|p| p.as_str()) {
            table_row = table_row.cell("path", TextCell::new(path));
        }
        if let Some(version) = row.get("version").and_then(|v| v.as_str()) {
            table_row = table_row.cell("version", TextCell::new(version));
        }
        table = table.row(table_row);
    }
    table.into()
}

fn failed_view<M>(message: &str, hint: Option<&str>) -> ui::Col<M> {
    let mut col = ui::col().child(
        ui::card()
            .tone(Tone::Error)
            .head("tesserax failed")
            .child(ui::code(message.to_owned())),
    );
    if let Some(hint) = hint {
        col = col.child(
            ui::text(spans![ui::span(hint.to_owned()).style(Token::Muted)]).tone(Tone::Muted),
        );
    }
    col
}
