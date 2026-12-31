//! Capture decoder writers for contrastive extraction.

use crate::source::Source;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use tessera_engine::{Graph, PleStore, Role, Row, Steps, Tensor, Wants, steer};
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Sink, Task};

/// Sum decoder writer outputs over labelled answer spans.
#[derive(Task)]
#[task(name = "steer-dump", kind = "generate")]
pub(crate) struct SteerDump {
    /// Sequence descriptors and answer spans.
    #[arg(value = "<seqs.json>")]
    pub seqs: Option<PathBuf>,
    /// Metadata path beside the binary sums.
    #[arg(value = "<sums.json>")]
    pub out: Option<PathBuf>,
    /// Weight overlay to apply before capture. Repeats.
    #[arg(value = "<spec>")]
    pub overlay: Vec<String>,
    /// Extra model or multi-rank flags (`--rank`, `--peers`, `--verbs`, `--moe`, `--manifest`).
    #[arg(extra)]
    pub flags: Vec<String>,
}
crate::task::cli_entry!("steer-dump":SteerDump,crate::task::OnSource,false);

// Use the steering manifest and payload byte limits.
const MANIFEST: u64 = 1 << 20;
const PAYLOAD: u64 = 64 << 20;

fn bounded(path: &Path, limit: u64) -> Result<String, Error> {
    let meta = path.metadata()?;
    if !meta.is_file() || meta.len() > limit {
        return Err(format!("expected a regular file of at most {limit} bytes").into());
    }
    let mut text = String::with_capacity(meta.len() as usize);
    File::open(path)?
        .take(meta.len() + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 != meta.len() {
        return Err("file length changed while reading".into());
    }
    Ok(text)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Sequences {
    Wrapped { seqs: Vec<Sequence> },
    Bare(Vec<Sequence>),
}

fn sequences(path: &Path) -> Result<Vec<Sequence>, Error> {
    let text = bounded(path, MANIFEST)?;
    let (Sequences::Wrapped { seqs } | Sequences::Bare(seqs)) = serde_json::from_str(&text)?;
    Ok(seqs)
}

#[derive(Deserialize)]
struct Sequence {
    file: PathBuf,
    label: usize,
    tokens: usize,
    start: usize,
    end: usize,
}

impl Sequence {
    fn read(&self, base: &Path) -> Result<Vec<u32>, Error> {
        if self.file.as_os_str().is_empty()
            || !self
                .file
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err("expected a relative token file path without parent components".into());
        }
        let path = base.join(&self.file).canonicalize()?;
        if !path.starts_with(base) {
            return Err("token file outside the sequence directory".into());
        }
        let ids: Vec<u32> = bounded(&path, PAYLOAD)?
            .trim()
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()?;
        if self.label > 1
            || self.tokens != ids.len()
            || self.start >= self.end
            || self.end > ids.len()
            || ids.len() > u32::MAX as usize
        {
            return Err(
                format!("invalid token count, label or range in {}", path.display()).into(),
            );
        }
        Ok(ids)
    }
}

fn inputs(
    graph: &Graph,
    entry: usize,
    ids: &[u32],
    ple: &mut Option<PleStore>,
) -> Result<Vec<Tensor>, Error> {
    let n = ids.len();
    let rows: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &token)| Row {
            slot: 0,
            token,
            position: i as u32,
        })
        .collect();
    let mut feeds = Vec::new();
    for port in &graph.entries[entry].inputs {
        feeds.push(match port.role {
            Role::Tokens => Tensor::u32(vec![n], ids.to_vec()),
            Role::Positions => Tensor::u32(vec![n], (0..n as u32).collect()),
            Role::Slots => Tensor::u32(vec![n], vec![0; n]),
            Role::Ple => {
                let p = ple.as_mut().ok_or("missing PLE store")?;
                p.seed(0, &[]);
                p.fill(&rows, n)?
            }
            Role::Mrope
            | Role::Visual
            | Role::VisualMask
            | Role::FramePositions
            | Role::SlotBias => steer::text_port(graph, port, &rows)?,
            other => return Err(format!("unsupported prefill port {other:?}").into()),
        })
    }
    Ok(feeds)
}

fn save(
    out: &Path,
    sums: &steer::Sums,
    shape: [usize; 3],
    chat: Option<String>,
    weights: Option<&str>,
) -> Result<(), Error> {
    let bin = out.with_extension("bin");
    if bin == out {
        return Err("--out names the JSON metadata file".into());
    }
    let mut w = BufWriter::new(File::create(&bin)?);
    for x in sums.values.iter().chain(&sums.count) {
        w.write_all(&x.to_le_bytes())?
    }
    w.flush()?;
    let meta = json!({
        "file":bin.file_name().and_then(|s|s.to_str()),"dtype":"float64-le",
        "sums":{"shape":shape,"offset":0},"count":{"shape":[2],"offset":8*sums.values.len()},
        "hidden_size":shape[2],"layer_count":shape[1]/2,"chat_template_sha256":chat,"weight_set":weights
    });
    serde_json::to_writer_pretty(File::create(out)?, &meta)?;
    Ok(())
}

impl Run<Source> for SteerDump {
    fn run(self, source: Source, _: &mut dyn Sink) -> Result<(), Error> {
        let seqs = self.seqs.ok_or("missing --seqs")?;
        let out = self.out.ok_or("missing --out")?;
        let specs = sequences(&seqs)?;
        let base = seqs
            .parent()
            .ok_or("invalid --seqs path")?
            .join(".")
            .canonicalize()?;
        let tokens = specs
            .iter()
            .map(|s| s.read(&base))
            .collect::<Result<Vec<_>, _>>()?;
        let n = tokens.iter().map(Vec::len).max().ok_or("empty sequences")?;
        let mut ranks = tessera_serve::ranks::Ranks::default();
        let rest = ranks.parse_flags(&self.flags)?;
        let mut o = source.options(&rest)?;
        o.overlays.extend(self.overlay);
        let overlays = o.overlay_config()?.overlays;
        if tessera_bundle::overlays_touch_embed(&overlays) {
            o.config.device_embed();
        }
        let bundle = tessera_bundle::load_named(
            &o.model,
            [1, n as u64],
            &[],
            Steps::Plain,
            &o.config,
            o.manifest(),
        )?;
        let mut bundle = tessera_bundle::apply_overlays(bundle, &overlays)?;
        let (h, l) = steer::dimensions(&bundle.graph)?;
        let (entry, mut sums) = steer::capture(&mut bundle.graph)?;
        let recipe = o.lowering(bundle.pins);
        let settings = tessera_frontend_settings::read();
        let mut runner = ranks.open_step_runner(bundle.graph, n, (&recipe, &settings))?;
        bundle.weights.each(|at, w| runner.load_one(at, w))?;
        let mut ple = bundle.ple.map(PleStore::open).transpose()?;
        for (spec, ids) in specs.iter().zip(tokens) {
            let feeds = inputs(runner.graph(), entry, &ids, &mut ple)?;
            let outputs =
                runner.run_step(entry, &feeds, ids.len(), ids.len() - 1, 1, Wants::ALL)?;
            if ranks.rank() == 0 {
                sums.add(&outputs, spec.label, spec.start..spec.end)?;
            }
        }
        if ranks.rank() != 0 {
            return Ok(());
        }
        let chat = bundle
            .chat
            .map(|c| tessera_chat::ChatSettings::read(&c.dir, &c.text))
            .transpose()?
            .and_then(|s| s.source)
            .map(|s| {
                use std::fmt::Write;
                let mut hex = String::with_capacity(64);
                for byte in Sha256::digest(s.as_bytes()) {
                    write!(&mut hex, "{byte:02x}").expect("string write");
                }
                hex
            });
        let config = bundle
            .config
            .as_deref()
            .map(serde_json::from_str::<Value>)
            .transpose()?;
        let weights = config.as_ref().and_then(|v| v.get("weight_set")?.as_str());
        save(&out, &sums, [2, 2 * l, h], chat, weights)
    }
}

#[cfg(test)]
mod steer_test;
