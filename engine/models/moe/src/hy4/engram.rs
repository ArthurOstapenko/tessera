//! Engram n-gram gated injection into HY4 hyper-streams.

use super::{Config, ENGRAM_DIM, ENGRAM_EPS, ENGRAM_HEAD_DIM, ENGRAM_HEADS, HC};
use tessera_models_core::shared::{cat, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    Act, DType, DimExpr, Linear, Model, PathSeg, Shape, Tensor, TensorType, Vector,
};

/// Engram n-gram gated injection into hyper-streams.
pub(super) struct EngramBlock {
    head_norms: Tensor,
    val_w: Linear,
    val_b: Vector,
    key_w: Linear,
    key_b: Tensor,
    norm_key: Tensor,
    norm_query: Tensor,
    pre_gamma: Vector,
    hc_scales: Tensor,
}

impl EngramBlock {
    pub(super) fn declare(m: &Model, p: &mut Vec<PathSeg>, _c: &Config) -> Self {
        let hid: DimExpr = Hidden.into();
        let edim: DimExpr = ENGRAM_DIM.into();
        let wt = |m: &Model, p: &mut Vec<PathSeg>, name: &str, shape: Vec<DimExpr>| {
            p.push(PathSeg::Field(name.into()));
            let t = m.weight(p, TensorType::new(Shape(shape), DType::F32));
            p.pop();
            t
        };
        let hc_hid = || vec![HC.into(), Hidden.into()];
        Self {
            head_norms: wt(
                m,
                p,
                "head_norms",
                vec![ENGRAM_HEADS.into(), ENGRAM_HEAD_DIM.into()],
            ),
            val_w: part(m, p, "val_w", &[edim.clone(), hid.clone()]),
            val_b: part(m, p, "val_b", std::slice::from_ref(&hid)),
            key_w: part(m, p, "key_w", &[edim, HC * Hidden]),
            key_b: wt(m, p, "key_b", hc_hid()),
            norm_key: wt(m, p, "norm_key", hc_hid()),
            norm_query: wt(m, p, "norm_query", hc_hid()),
            pre_gamma: part(m, p, "pre_gamma", &[hid]),
            hc_scales: wt(m, p, "hc_scales", hc_hid()),
        }
    }

    pub(super) fn apply(
        &self,
        c: &Config,
        hyper: &Tensor,
        raw: &Tensor,
        lead: &[DimExpr],
        vis_mask: Option<&Tensor>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let head_shape = cat(lead, [ENGRAM_HEADS.into(), ENGRAM_HEAD_DIM.into()]);
        let emb = raw
            .reshape(head_shape)
            .rms(ENGRAM_EPS)
            .mul(&self.head_norms)
            .reshape(cat(lead, [ENGRAM_DIM.into()]));
        let val = emb.matmul(&self.val_w).add_vector(&self.val_b);
        let main_sig = val.rms(ENGRAM_EPS).mul_vector(&self.pre_gamma);

        let hc_shape = cat(lead, [HC.into(), Hidden.into()]);
        let key = emb.matmul(&self.key_w).reshape(hc_shape).add(&self.key_b);
        let key_n = key.rms(ENGRAM_EPS).mul(&self.norm_key);
        let q_n = hyper.rms(ENGRAM_EPS).mul(&self.norm_query);
        let scale = (c.stack.hidden as f32).sqrt();
        let gate = key_n
            .mul(&q_n)
            .mean(axis + 1)
            .scale(scale)
            .act(Act::SignedSqrt)
            .act(Act::Sigmoid)
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        let main_exp = main_sig
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let branch = main_exp.mul(&self.hc_scales);
        let delta = main_exp.mul(&gate).add(&branch);
        match vis_mask {
            Some(mask) => {
                let mask_exp = mask
                    .reshape(cat(lead, [1u64.into(), Hidden.into()]))
                    .expand(axis, HC);
                hyper.add(&delta.mul(&mask_exp))
            }
            None => hyper.add(&delta),
        }
    }
}

/// Per-layer Engram table sizing.
pub struct EngramTablePlan {
    pub layer_idx: u64,
    pub layer_id: u64,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub total_rows: i64,
}

/// Parsed Engram PLE metadata for all configured layers.
pub struct EngramPlan {
    pub tables: Vec<EngramTablePlan>,
    pub seed: u64,
    pub max_ngram: usize,
    pub pad_token: i32,
    pub row_dim: usize,
    pub stride: usize,
}

/// Engram PLE table sizes from the configured keys.
pub fn parse_engram_plan(eng: &super::Engram) -> Result<EngramPlan, String> {
    let row_dim = eng.head_dim as usize;
    let stride = (row_dim + 2).next_multiple_of(128);
    let t = &eng.tables;
    if !t.fp8_embedding {
        return Err("engram_fp8_embedding is false, but the tables hold E4M3 rows".into());
    }
    if t.ids.len() != eng.layers.len() || t.vocab_sizes.len() != eng.layers.len() {
        return Err(format!(
            "engram tables do not match {} layers",
            eng.layers.len()
        ));
    }
    let mut tables = Vec::with_capacity(eng.layers.len());
    for at in 0..eng.layers.len() {
        let (layer_idx, layer_id) = (eng.layers[at], t.ids[at]);
        let vocab_sizes = t.vocab_sizes[at].clone();
        if vocab_sizes.len() != eng.heads as usize {
            return Err(format!(
                "engram layer {layer_id}: {} != {}",
                vocab_sizes.len(),
                eng.heads
            ));
        }
        let (mut offsets, mut total_rows) = (Vec::with_capacity(vocab_sizes.len()), 0i64);
        for &v in &vocab_sizes {
            offsets.push(total_rows);
            total_rows += v;
        }
        tables.push(EngramTablePlan {
            layer_idx,
            layer_id,
            vocab_sizes,
            offsets,
            total_rows,
        });
    }
    Ok(EngramPlan {
        tables,
        seed: t.seed,
        max_ngram: t.max_ngram as usize,
        pad_token: t.pad_token,
        row_dim,
        stride,
    })
}

/// Exact NumPy `SeedSequence` + `PCG64` (XSL-RR) odd hash multipliers.
pub fn pcg64_odd_multipliers(seed: u64, count: usize, vocab_size: i64) -> Vec<i64> {
    fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
        value ^= *hash_const;
        *hash_const = hash_const.wrapping_mul(0x931e_8875);
        value = value.wrapping_mul(*hash_const);
        value ^ (value >> 16)
    }
    fn mix(x: u32, y: u32) -> u32 {
        let r = 0xca01_f9dd_u32
            .wrapping_mul(x)
            .wrapping_sub(0x4973_f715_u32.wrapping_mul(y));
        r ^ (r >> 16)
    }
    let ent = [seed as u32, (seed >> 32) as u32];
    let n_ent = if ent[1] != 0 { 2 } else { 1 };
    let mut pool = [0u32; 4];
    let mut hc = 0x43b0_d7e5_u32;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(if i < n_ent { ent[i] } else { 0 }, &mut hc);
    }
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                let mixed = hashmix(pool[i], &mut hc);
                pool[j] = mix(pool[j], mixed);
            }
        }
    }
    let mut words = [0u32; 8];
    let mut hc2 = 0x8b51_f9dd_u32;
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hc2;
        hc2 = hc2.wrapping_mul(0x58f3_8ded);
        v = v.wrapping_mul(hc2);
        *w = v ^ (v >> 16);
    }
    let w64 = |k: usize| u64::from(words[2 * k]) | (u64::from(words[2 * k + 1]) << 32);
    let init_state = (u128::from(w64(0)) << 64) | u128::from(w64(1));
    let init_seq = (u128::from(w64(2)) << 64) | u128::from(w64(3));
    const MULT: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;
    let inc = (init_seq << 1) | 1;
    let mut state = 0u128.wrapping_mul(MULT).wrapping_add(inc);
    state = state.wrapping_add(init_state);
    state = state.wrapping_mul(MULT).wrapping_add(inc);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_mul(MULT).wrapping_add(inc);
        let x = ((state >> 64) as u64) ^ (state as u64);
        x.rotate_right((state >> 122) as u32)
    };
    let half_bound = (i64::MAX / vocab_size.max(1) / 2).max(1) as u64;
    let rng = half_bound - 1;
    let span = u128::from(rng) + 1;
    let thresh = (0u64.wrapping_sub(rng + 1)) % (rng + 1);
    (0..count)
        .map(|_| {
            let mut m = u128::from(next_u64()) * span;
            if (m as u64) < rng {
                while (m as u64) < thresh {
                    m = u128::from(next_u64()) * span;
                }
            }
            ((m >> 64) as i64) * 2 + 1
        })
        .collect()
}
