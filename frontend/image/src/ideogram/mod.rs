//! Ideogram 4.6 pipeline, Magic Prompt, verifier, and safety hooks.

pub(crate) mod intake;
pub(crate) mod latent_norm;
pub(crate) mod magic;
#[cfg(test)]
mod magic_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
pub mod pipeline;
pub(crate) mod queue;
#[cfg(test)]
mod queue_test;
pub(crate) mod request;
#[cfg(test)]
mod request_test;
pub(crate) mod safety;
#[cfg(test)]
mod safety_test;
pub(crate) mod schedule;
#[cfg(test)]
mod schedule_test;
pub(crate) mod step;
#[cfg(test)]
mod step_test;
pub(crate) mod vae;
#[cfg(test)]
mod vae_test;
pub(crate) mod verifier;
#[cfg(test)]
mod verifier_test;

pub use request::Extras;
use schedule::TURBO_STEPS;
use serde::{Deserialize, Serialize};
use tessera_engine::{KNOB_TABLES, Knobs, Platform, Settings, Target};

/// How an edit mask affects the final picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    #[default]
    Auto,
    Luma,
    Strict,
}

/// The expansion of one prompt, before painting.
#[derive(Clone, Debug, Serialize)]
pub struct Revision {
    pub revised_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brief: Option<String>,
    pub seed: u64,
}

/// The Magic Prompt outcome for the prompt of one picture.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(crate) enum MagicStatus {
    /// The picture follows the caption in `revised_prompt`.
    Expanded,
    /// The picture follows the prompt as written, for `reason`.
    Skipped { reason: String },
}

/// The grids and seed used for one rendered picture.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct RenderInfo {
    pub(crate) seed: u64,
    pub(crate) generator: &'static str,
    pub(crate) generated: (usize, usize),
    /// The returned size: `generated`, resized when they differ.
    pub(crate) output: (usize, usize),
    /// The linear factor of that resize, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) upscale: Option<f64>,
    pub(crate) references: Vec<(usize, usize)>,
    /// Caption tokens the transformer read.
    pub(crate) text_tokens: usize,
    pub(crate) snapback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) adapters: Option<tessera_overlay::adapters::Receipt>,
    /// Absent when the request did not use Magic Prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) magic_prompt: Option<MagicStatus>,
    /// The Euler steps ran on the device, under `--device-euler`.
    pub(crate) device_euler: bool,
    /// Absent when the request had no mask.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mask: Option<MaskUse>,
}

/// How an edit mask shaped the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MaskUse {
    /// Transparent pixels change. Each other pixel is the reference pixel.
    KeepOutside,
    /// Bright pixels join the changes that snapback keeps.
    ChangeMap,
    /// Alpha composites the picture over the reference.
    Composite,
}

/// Static shared bytes past which GB10 kernels gained occupancy.
const WIDE_STATIC_SHARED: u32 = 32 * 1024;

/// Fused kernels every Ideogram engine opts in to.
const FUSED: [&str; 11] = [
    "cuda_adaln:enable",
    "cuda_dual_swiglu_mxfp8:enable",
    "cuda_flash_d512:enable",
    "cuda_group_norm:enable",
    "cuda_mm_mxfp8_128_multi:fused_readers",
    "cuda_nvfp4_dual:enable",
    "cuda_nvfp4_tiled:enable",
    "cuda_qkv_norm_mrope:enable",
    "cuda_swiglu_mxfp8:enable",
    "fast_mm_mxfp8_mx8:tile_rereads",
    "near_narrow_cuda:enable",
];

/// Knobs every Ideogram engine sets to 0, as PyTorch computes.
const AS_REFERENCE: [&str; 1] = ["rope:reduce"];

/// Shared kernels that the fused ones replace.
const REPLACED: [&str; 1] = ["cuda_mm_mxfp8_prefill:swiglu_prep"];

/// Split-K groups of the AdaLN matmuls behind the measured PSNR.
const ADALN_GROUPS: (&str, u64) = ("fast_mm_bf16:target_groups", 320);

/// Fused norms that lower MXFP8 PSNR against the PyTorch reference.
const BARRED: [&str; 5] = [
    "adaln",
    "group_norm",
    "group_norm_merge",
    "group_norm_silu",
    "group_norm_stats",
];

/// The kernels that DiT step and VAE plans never choose.
pub(crate) fn barred() -> Vec<String> {
    BARRED.map(String::from).to_vec()
}

/// Fused kernels on, reference knobs off, then `user`'s knobs.
pub(crate) fn fused_knobs(user: &Knobs) -> Result<Knobs, String> {
    let mut on = Knobs::default();
    for spot in FUSED {
        on.set(spot, 1)?;
    }
    for spot in AS_REFERENCE.into_iter().chain(REPLACED) {
        on.set(spot, 0)?;
    }
    on.set(ADALN_GROUPS.0, ADALN_GROUPS.1)?;
    Ok(on.then(user))
}

/// Early and late step plan knobs, `user`'s on top.
pub(crate) fn step_knobs(user: &Knobs, fp8: bool) -> Result<(Knobs, Knobs), String> {
    let mut early = Knobs::default();
    // Measured on GB10: packed flash tiles and LoRA kernels.
    if !fp8 {
        for field in ["full_tiles", "xpre"] {
            early.set(&format!("flash_packed_cuda:{field},chip=sm_121"), 1)?;
        }
    }
    for field in ["projection", "expand"] {
        early.set(&format!("cuda_lora:{field},chip=sm_121"), 1)?;
    }
    // Both attentions write BF16: `o` may take the ws GEMM.
    early.set("cuda_mm_mxfp8_ws:attn_out", 1)?;
    // Measured on GB10 at the 1024x1024 DiT step.
    for name in ["group_square", "group_dual"] {
        early.set(
            &format!("cuda_mm_mxfp8_ws:{name},rows=4160..4224,chip=sm_121"),
            8,
        )?;
    }
    if fp8 {
        early.set("flash_sage_d256:enable", 1)?;
    }
    // The late variant: INT8 QK, BF16 PV.
    let mut late = Knobs::default();
    late.set("flash_sage_d256:enable", 1)?;
    late.set("flash_sage_d256:fp8_pv", 0)?;
    Ok((early.then(user), late.then(user)))
}

/// INT8 QK, BF16 PV held the PSNR gate on GB10.
const LATE_ATTENTION_STEPS: usize = 5;

/// Late plan steps of 12: `given`, else per chip.
pub(crate) fn late_steps(given: Option<usize>, fp8: bool, chip: &str) -> usize {
    match (fp8, given) {
        (true, _) => 0,
        (false, Some(steps)) => steps,
        (false, None) if chip == "sm_121" => LATE_ATTENTION_STEPS,
        (false, None) => 0,
    }
}

/// Sage's PV precision under `knobs` on `platform`, if it lowers.
fn sage_pv(knobs: &Knobs, platform: &Platform) -> Option<&'static str> {
    const SAGE: &str = "flash_sage_d256";
    let table = KNOB_TABLES.iter().find(|t| t.kernel == SAGE)?;
    let target = Target {
        rows: 0,
        chip: &platform.arch,
    };
    let read = |knob| knobs.read_opt(SAGE, knob, Some(&target), table.entries);
    // Sage needs CUDA bf16 tiles. FP8 PV needs mxfp8 tiles.
    if read("enable") != Some(1) || platform.backend != "cuda" || platform.bf16_tile().is_none() {
        return None;
    }
    let fp8 = read("fp8_pv") != Some(0) && platform.mxfp8_tile().is_some();
    Some(if fp8 { "FP8" } else { "BF16" })
}

/// The attention the step plans lower to on `platform`.
pub(crate) fn attention_policy(
    user: &Knobs,
    fp8: bool,
    given: Option<usize>,
    platform: &Platform,
) -> Result<String, String> {
    let late = late_steps(given, fp8, &platform.arch);
    let (early, late_knobs) = step_knobs(user, fp8)?;
    let sage = |pv| format!("INT8 QK / {pv} PV");
    let policy = sage_pv(&early, platform).map_or_else(|| "BF16".into(), sage);
    Ok(match sage_pv(&early.then(&late_knobs), platform) {
        Some(pv) if late > 0 => format!("{policy}, late {} ({late}/{TURBO_STEPS})", sage(pv)),
        _ => policy,
    })
}

/// The widest shared carveout on GB10, where it was measured.
pub(crate) fn widen_carveout(settings: &Settings, chip: &str) -> Result<(), String> {
    match chip {
        "sm_121" => tessera_engine::widen_carveout(settings, WIDE_STATIC_SHARED),
        _ => Ok(()),
    }
}

/// Whether `chip` tiles block weights for the ws GEMM.
pub(crate) fn tiled_blocks(user: &Knobs, chip: &str) -> bool {
    const WS: &str = "cuda_mm_mxfp8_ws";
    let Some(table) = KNOB_TABLES.iter().find(|t| t.kernel == WS) else {
        return false;
    };
    let target = Target { rows: 0, chip };
    user.read_opt(WS, "tile_weights", Some(&target), table.entries) == Some(1)
}

/// Returns the request cancellation once the client has left.
pub(crate) fn wanted(client: Option<&tessera_http::Peer>) -> Result<(), tessera_tasks::Error> {
    if client.is_some_and(tessera_http::Peer::disconnected) {
        return Err(
            crate::http::Refused::new(499, "client_closed_request", "the client left").into(),
        );
    }
    Ok(())
}

/// [`wanted`], and the refusal once the server stops.
pub(crate) fn awaited(client: Option<&tessera_http::Peer>) -> Result<(), tessera_tasks::Error> {
    wanted(client)?;
    if tessera_http::Drain::stopped() {
        let stopping = "the server is stopping";
        return Err(crate::http::Refused::new(503, "server_shutting_down", stopping).into());
    }
    Ok(())
}
