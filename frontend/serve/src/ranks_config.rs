//! Cross-rank configuration exchange and parity checks.

use crate::ranks::Links;
use serde::{Deserialize, Serialize};
use tessera_engine::DType;

/// Per-rank serving configuration checked across peers before compilation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankConfig {
    pub slots: usize,
    pub max_model_len: usize,
    pub kv_cache_tokens: Option<usize>,
    pub kv_dtype: Option<String>,
    #[serde(default)]
    pub clamp_kv: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub steering: bool,
    pub sum_wire: Option<DType>,
    pub parts: Vec<u32>,
    pub moe: String,
}

impl RankConfig {
    /// Reads the rank-checked fields from `o`.
    pub fn from_options(o: &crate::start::Options) -> Self {
        Self {
            slots: o.slots,
            max_model_len: o.max_model_len,
            kv_cache_tokens: o.kv_cache_tokens,
            kv_dtype: o.kv_dtype.clone(),
            clamp_kv: o.clamp_kv,
            steering: o.steers(),
            sum_wire: o.ranks.sum_wire(),
            parts: o.ranks.parts().to_vec(),
            moe: format!("{:?}", o.ranks.moe()),
        }
    }
}

/// Requested config and optional local clamp exchanged before load.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct KvSync {
    pub(crate) ok: Option<(RankConfig, Option<usize>)>,
}

/// Checks that every rank's `RankConfig` fields match.
pub(crate) fn diff_configs(configs: &[RankConfig]) -> Result<(), String> {
    if configs.is_empty() {
        return Ok(());
    }
    if configs.iter().any(|c| c.steering != configs[0].steering) {
        return Err("rank configuration mismatch: steering".into());
    }
    let rows = [
        (
            "slots",
            configs
                .iter()
                .map(|c| c.slots.to_string())
                .collect::<Vec<_>>(),
        ),
        (
            "max_model_len",
            configs
                .iter()
                .map(|c| c.max_model_len.to_string())
                .collect(),
        ),
        (
            "kv_cache_tokens",
            configs
                .iter()
                .map(|c| {
                    c.kv_cache_tokens
                        .map_or_else(|| "auto".into(), |n| n.to_string())
                })
                .collect(),
        ),
        (
            "kv_dtype",
            configs
                .iter()
                .map(|c| c.kv_dtype.as_deref().unwrap_or("default").into())
                .collect(),
        ),
        (
            "clamp_kv",
            configs.iter().map(|c| c.clamp_kv.to_string()).collect(),
        ),
        (
            "sum_wire",
            configs
                .iter()
                .map(|c| c.sum_wire.map_or("auto", DType::name).into())
                .collect(),
        ),
        (
            "parts",
            configs.iter().map(|c| format!("{:?}", c.parts)).collect(),
        ),
        ("moe", configs.iter().map(|c| c.moe.clone()).collect()),
    ];
    let mut diffs = Vec::new();
    for (name, vals) in rows {
        if vals.iter().any(|v| v != &vals[0]) {
            let listed: Vec<_> = vals
                .iter()
                .enumerate()
                .map(|(r, v)| format!("rank {r}={v}"))
                .collect();
            diffs.push(format!("{name} ({})", listed.join(", ")));
        }
    }
    if !diffs.is_empty() {
        return Err(format!(
            "rank configuration mismatch before compile: {}",
            diffs.join("; ")
        ));
    }
    Ok(())
}

/// Verifies ranks agree on `RankConfig` before compiling.
pub(crate) fn check_config(
    links: &mut Option<Links>,
    o: &crate::start::Options,
) -> Result<(), String> {
    let Some(([_, control], _, _)) = links.as_mut() else {
        return Ok(());
    };
    let mine = RankConfig::from_options(o);
    let encoded = serde_json::to_vec(&mine).map_err(|e| format!("encoding rank config: {e}"))?;
    let raw = control
        .exchange(&encoded)
        .map_err(|e| format!("rank config sync failed: {e}"))?;
    let mut configs = Vec::with_capacity(raw.len());
    for (r, bytes) in raw.iter().enumerate() {
        let cfg: RankConfig = serde_json::from_slice(bytes)
            .map_err(|e| format!("rank {r} sent invalid rank config: {e}"))?;
        configs.push(cfg);
    }
    diff_configs(&configs)
}
