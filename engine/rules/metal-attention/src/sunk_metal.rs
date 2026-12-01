//! Metal bf16 matrix-unit tiles for wide ragged prefill.

use tessera_attention::flash::sunk::{
    FlashSunk, GUESS, LACKS, check_sunk, sited, sunk_accepts, sunk_emits, sunk_launches,
};
use tessera_attention::listed::Sizes;
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::LANES;
use tessera_lower::{Arg, Draft, Kernel, Launch, Needs, Read, Shape, Source, Step, T, Tree, sites};

/// Queries and keys per block.
const BLOCK: usize = 32;
/// Eight SIMD groups per block.
const METAL_THREADS: usize = 256;
/// The one head width the tiles are cut for.
const WIDTH: usize = 128;
/// Width of fused relative-bias projections.
const REL_DIM: usize = 16;
/// Staged bf16 elements per row of `WIDTH`.
const WIDE: usize = 128;
/// Bytes of staged queries, keys, scores, weights, and row state.
const SMEM: usize = BLOCK * (2 * 2 * WIDE + 2 * REL_DIM + 5 * 4) + 1280 * 4 + 1024 * 2 + 8 * 4;
/// bf16 tiles run four times the f32 rate.
const SPEEDUP: f64 = 4.0;
const SOURCE: &str = include_str!("sunk_metal.metal");

/// `FlashSunk` at width 128, optionally fusing `rel_proj`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_sunk_metal",
    order = Order::PerConfig,
    sizes = [self.sunk.0.len, self.sunk.0.keys.most(), self.sunk.seen(), self.sunk.1],
    work = self.sunk.0.len * self.sunk.seen() * self.sunk.1,
    guess = GUESS / SPEEDUP,
    needs = needs(),
    accepts = accepts(self, input, form),
    emits = sunk_emits(&self.sunk, form),
    source = source(),
    launches = launches,
)]
struct SunkMetal {
    sunk: FlashSunk,
    /// Zero for precomputed bias, one bf16, two f32.
    rel_mode: u32,
    /// Zero for f32 KV cache, one for bf16 KV cache.
    kv_bf16: u32,
}

fn source() -> Source {
    Source::metal(SOURCE, "flash_sunk_metal")
}

fn needs() -> Needs {
    Needs {
        lanes: LANES,
        group_bytes: SMEM,
        group_threads: METAL_THREADS,
        tile: true,
        compiler: true,
        msl_bfloat: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn accepts(k: &SunkMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        7 => match k.rel_mode {
            1 => form.name() == BF16_FORM.name(),
            2 => !form.narrow(),
            _ => true,
        },
        _ => sunk_accepts(&k.sunk, input, form),
    }
}

fn launches(k: &SunkMetal, step: &Step) -> Vec<Launch> {
    let mut out = sunk_launches(&k.sunk, step);
    out[0].args.push(Arg::count(k.rel_mode as usize));
    out[0].args.push(Arg::count(k.kv_bf16 as usize));
    if let Shape::Grid { threads, .. } = &mut out[0].shape {
        *threads = METAL_THREADS;
    }
    out
}

/// Peels unshared `rel = q_rel @ k_rel^T` into attention.
pub(crate) fn peel_rel(tree: &Tree, sizes: &Sizes, rel: T) -> Option<(T, T, u32)> {
    if sizes.rel_win == 0 || tree.root(rel) {
        return None;
    }
    let m = tree.site::<sites::Matmul>(rel)?;
    if m.picked.is_some()
        || m.k != REL_DIM
        || m.n != sizes.rel_win
        || m.m != sizes.len / sizes.width
        || tree.node(m.x).form.name() != F32_FORM.name()
    {
        return None;
    }
    let mode = if m.form.name() == BF16_FORM.name() {
        1
    } else if m.form.name() == F32_FORM.name() {
        2
    } else {
        return None;
    };
    Some((m.x, m.w, mode))
}

/// Checks a Metal prefill site and returns `kv_bf16`.
fn check_metal(s: &Sizes) -> Result<u32, String> {
    if s.width != WIDTH {
        return Err(format!("head width {} is not {WIDTH}", s.width));
    }
    if !["dense", "ring"].contains(&s.kept.name()) || s.context == 0 {
        return Err("needs dense or ring kept layout".into());
    }
    if s.k_form.name() != s.v_form.name() {
        return Err("needs matching key and value forms".into());
    }
    let kv_bf16 = if s.k_form.name() == F32_FORM.name() {
        0
    } else if s.k_form.name() == BF16_FORM.name() {
        1
    } else {
        return Err("needs f32 or bf16 keys and values".into());
    };
    let mut plain = *s;
    plain.k_form = F32_FORM;
    plain.v_form = F32_FORM;
    check_sunk(&plain, BLOCK as u32)?;
    Ok(kv_bf16)
}

fn why_not(tree: &Tree, at: T) -> Option<String> {
    let (sunk, _) = sited(tree, at, |s| {
        s.width > 0 && s.heads > 0 && s.len / s.width >= s.heads
    })?;
    check_metal(&sunk.0).err()
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(drafts) = crate::sunk_dec_metal::propose(tree, at) {
        return Some(drafts);
    }
    let (sunk, reads) = sited(tree, at, |s| check_metal(s).is_ok())?;
    let kv_bf16 = check_metal(&sunk.0).ok()?;
    let len = sunk.0.len;
    let [q, k, v, slots, pos, sinks, rel] = reads;
    let (rel_a, rel_b, rel_mode) = match rel {
        Read::Node(t) => match peel_rel(tree, &sunk.0, t) {
            Some((qr, kr, mode)) => (Read::Node(qr), Read::Node(kr), mode),
            None => (rel, rel, 0),
        },
        _ => (rel, rel, 0),
    };
    Some(vec![Draft::new(
        SunkMetal {
            sunk,
            rel_mode,
            kv_bf16,
        },
        [q, k, v, slots, pos, sinks, rel_a, rel_b],
        len,
    )])
}

tessera_lower::rule!("flash_sunk_metal", propose, why = why_not, lacks = LACKS);
