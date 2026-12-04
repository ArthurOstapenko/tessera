//! KFly target-tap melding for Hy4 DFly2.

use super::{Config, LATENT};
use tessera_models_core::shared::{ROPE, each_part, part};
use tessera_trace::DimName::*;
use tessera_trace::{DimExpr, Embed, Linear, Model, PathSeg, Tensor, Vector};

/// KFly tap melding mode parsed from `kfly-meld.safetensors` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KflyMeldMode {
    Step0Linear,
    L3HidOnly,
    L3DualK2,
    L3DualK2Anchor1,
    L3DualK2SignKv,
}

impl KflyMeldMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "step0_linear" => Some(Self::Step0Linear),
            "l3_hid_only" => Some(Self::L3HidOnly),
            "l3_dual_k2" => Some(Self::L3DualK2),
            "l3_dual_k2_anchor1" => Some(Self::L3DualK2Anchor1),
            "l3_dual_k2_signkv" => Some(Self::L3DualK2SignKv),
            _ => None,
        }
    }
}

/// Configuration for Hy4-flash KFly tap melding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KflyMeldConfig {
    pub mode: KflyMeldMode,
    pub tap_layers: Vec<u64>,
}

impl KflyMeldConfig {
    pub fn kv_tap_index(&self, layer: usize) -> Option<usize> {
        self.tap_layers.iter().position(|&l| l == layer as u64)
    }

    pub fn hid_router_layer(&self) -> u64 {
        *self.tap_layers.last().expect("non-empty kfly tap_layers")
    }
}

pub(super) struct KflyKvWeights {
    in_signs: Vector,
    keep_table: Embed,
    swap_table: Embed,
    sign_table: Embed,
}

impl KflyKvWeights {
    fn declare(m: &Model, p: &mut Vec<PathSeg>) -> Self {
        let lat: DimExpr = LATENT.into();
        let exp: DimExpr = Experts.into();
        let one: DimExpr = 1u64.into();
        Self {
            in_signs: part(m, p, "in_signs", std::slice::from_ref(&lat)),
            keep_table: part(m, p, "keep_table", &[exp.clone(), one.clone()]),
            swap_table: part(m, p, "swap_table", &[exp.clone(), one]),
            sign_table: part(m, p, "sign_table", &[exp, lat]),
        }
    }
}

pub(super) struct KflyMeldWeights {
    h128: Linear,
    hid_in_signs: Vector,
    hid_keep_table: Embed,
    hid_swap_table: Embed,
    hid_sign_table: Embed,
    kv: Vec<KflyKvWeights>,
}

impl KflyMeldWeights {
    pub(super) fn declare(
        m: &Model,
        p: &mut Vec<PathSeg>,
        c: &Config,
        kcfg: &KflyMeldConfig,
    ) -> Self {
        let _ = c;
        let hid: DimExpr = Hidden.into();
        let exp: DimExpr = Experts.into();
        let one: DimExpr = 1u64.into();
        let b128: DimExpr = 128u64.into();
        let n_kv = kcfg.tap_layers.len();
        Self {
            h128: part(m, p, "h128", &[b128.clone(), b128]),
            hid_in_signs: part(m, p, "hid_in_signs", std::slice::from_ref(&hid)),
            hid_keep_table: part(m, p, "hid_keep_table", &[exp.clone(), one.clone()]),
            hid_swap_table: part(m, p, "hid_swap_table", &[exp.clone(), one]),
            hid_sign_table: part(m, p, "hid_sign_table", &[exp, hid]),
            kv: each_part(p, "kv", n_kv, |p| KflyKvWeights::declare(m, p)),
        }
    }

    /// Block-diagonal 128x128 orthonormal Walsh-Hadamard transform (H_128 is symmetric).
    fn apply_h128(&self, x: Tensor, width: u64) -> Tensor {
        debug_assert!(width.is_multiple_of(128));
        let blocks = width / 128;
        let rows_x_blocks: DimExpr = DimExpr::Dim(Rows) * blocks;
        x.reshape(vec![rows_x_blocks, 128u64.into()])
            .matmul(&self.h128)
            .reshape(vec![Rows.into(), width.into()])
    }

    /// Transform tapped MLA KV (`[Rows, 576]` =.
    pub(super) fn apply_kv(
        &self,
        m: &Model,
        c: &Config,
        mode: KflyMeldMode,
        kv_flat: &Tensor,
        top1_u32: &Tensor,
        ti: usize,
    ) -> Tensor {
        let lat_dim = c.latent;
        let kv_w = &self.kv[ti];
        let lat = kv_flat.slice(1, 0u64, LATENT);
        let k_pe = kv_flat.slice(1, LATENT, ROPE);
        let lh = self.apply_h128(lat.mul_vector(&kv_w.in_signs), lat_dim);
        let lat_meld = match mode {
            KflyMeldMode::Step0Linear | KflyMeldMode::L3HidOnly => lh,
            KflyMeldMode::L3DualK2SignKv => {
                let sgn = m.embed(top1_u32, &kv_w.sign_table);
                lh.mul(&sgn)
            }
            KflyMeldMode::L3DualK2 => {
                let half = lat_dim / 2;
                let sw = lh.slice(1, half, half).concat(&lh.slice(1, 0u64, half));
                let keep = m.embed(top1_u32, &kv_w.keep_table).expand(1, LATENT);
                let swap = m.embed(top1_u32, &kv_w.swap_table).expand(1, LATENT);
                let sgn = m.embed(top1_u32, &kv_w.sign_table);
                lh.mul(&keep).add(&sw.mul(&swap)).mul(&sgn)
            }
            KflyMeldMode::L3DualK2Anchor1 => {
                let b0 = lh.slice(1, 0u64, 128u64);
                let rest = lat_dim - 128;
                let b123 = lh.slice(1, 128u64, rest);
                let sw123 = b123
                    .slice(1, 128u64, rest - 128)
                    .concat(&b123.slice(1, 0u64, 128u64));
                let keep = m.embed(top1_u32, &kv_w.keep_table).expand(1, rest);
                let swap = m.embed(top1_u32, &kv_w.swap_table).expand(1, rest);
                let mixed = b0.concat(&b123.mul(&keep).add(&sw123.mul(&swap)));
                let sgn = m.embed(top1_u32, &kv_w.sign_table);
                mixed.mul(&sgn)
            }
        };
        lat_meld.concat(&k_pe)
    }

    /// Transform tapped post-norm final hidden state (`[Rows,.
    pub(super) fn apply_hid(
        &self,
        m: &Model,
        c: &Config,
        mode: KflyMeldMode,
        hidden: &Tensor,
        top1_l41_u32: &Tensor,
    ) -> Tensor {
        let hid_dim = c.stack.hidden;
        let xh = self.apply_h128(hidden.mul_vector(&self.hid_in_signs), hid_dim);
        if mode == KflyMeldMode::Step0Linear {
            return xh;
        }
        let half = hid_dim / 2;
        let sw = xh.slice(1, half, half).concat(&xh.slice(1, 0u64, half));
        let keep = m
            .embed(top1_l41_u32, &self.hid_keep_table)
            .expand(1, Hidden);
        let swap = m
            .embed(top1_l41_u32, &self.hid_swap_table)
            .expand(1, Hidden);
        let sgn = m.embed(top1_l41_u32, &self.hid_sign_table);
        xh.mul(&keep).add(&sw.mul(&swap)).mul(&sgn)
    }
}
