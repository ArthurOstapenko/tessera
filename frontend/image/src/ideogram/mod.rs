//! Ideogram 4.6 pipeline, Magic Prompt, verifier, and safety hooks.

pub(crate) mod intake;
pub(crate) mod latent_norm;
pub(crate) mod magic;
#[doc(hidden)]
pub use magic::local::MagicBench;
#[doc(hidden)]
pub use magic::{Ask, schema::CallKind};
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

use schedule::TURBO_STEPS;
use tessera_engine::{KNOB_TABLES, Knobs, Platform, Settings, Target};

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
    "cuda_nvfp4_mm:enable",
    "cuda_qkv_norm_mrope:enable",
    "cuda_swiglu_mxfp8:enable",
    "fast_mm_mxfp8_mx8:tile_rereads",
    "near_narrow_cuda:enable",
];

/// Knobs every Ideogram engine sets to 0, as PyTorch computes.
const AS_REFERENCE: [&str; 1] = ["rope:reduce"];

/// Fused kernels not yet checked against the PyTorch reference.
const UNCHECKED: [&str; 5] = [
    "adaln",
    "group_norm",
    "group_norm_merge",
    "group_norm_silu",
    "group_norm_stats",
];

/// The kernels that DiT step and VAE plans never choose.
pub(crate) fn barred() -> Vec<String> {
    UNCHECKED.map(String::from).to_vec()
}

tessera_engine::knob_table! {
    kernel "ideogram" as Rounding;
    // 1: BF16 where the PyTorch reference rounds, 0: f32.
    bf16_gates = 0, knob 0..=1;
    bf16_scales = 0, knob 0..=1;
    bf16_velocity = 0, knob 0..=1;
}

/// Fused kernels on, reference knobs off, then `user`'s knobs.
pub(crate) fn fused_knobs(user: &Knobs) -> Result<Knobs, String> {
    let mut on = Knobs::default();
    for spot in FUSED {
        on.set(spot, 1)?;
    }
    for spot in AS_REFERENCE {
        on.set(spot, 0)?;
    }
    Ok(on.then(user))
}

/// Early and late step plan knobs, `user`'s on top.
pub(crate) fn step_knobs(user: &Knobs, fp8: bool) -> Result<(Knobs, Knobs), String> {
    let mut early = Knobs::default();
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
    if client.is_some_and(tessera_http::Peer::left) {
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
