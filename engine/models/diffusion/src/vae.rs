//! FLUX.2's VAE encoder and decoder: RGB to latents and back.

use serde_json::json;
use tessera_models_core::keys::Keys;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, EntryKind, Graph, Linear, Mask, Model, PathSeg, Role,
    Tensor, Vector, Weights,
};

/// Channels per transformer token: 32 latent channels in 2x2 patches.
pub const TOKEN: u64 = 128;
pub const LATENT: u64 = 32;
const MOMENTS: u64 = 2 * LATENT;
const GROUPS: u64 = 32;
const EPS: f32 = 1e-6;
/// Neighbours a 3x3 convolution reads.
pub const TAPS: u64 = 9;
/// Resolution levels the graph builds.
const LEVELS: usize = 4;

/// How 2x2 latent patches pack into 128-channel tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchOrder {
    /// Channel-major `[32, 2, 2]`, used by FLUX.2.
    ChannelFirst,
    /// Spatial-major `[2, 2, 32]`, used by Ideogram 4.6.
    SpatialFirst,
}

pub struct Config {
    /// Token grid or latent `[h, w]` dimensions.
    pub grid: [u64; 2],
    /// Channels from deepest block out, decoder order.
    pub widths: Vec<u64>,
    /// Resnets per encoder down block.
    pub layers: u64,
    /// Resnets per decoder up block.
    pub depth: u64,
    /// Batch norm epsilon.
    pub bn_eps: f32,
    /// Token channel packing order.
    pub order: PatchOrder,
    pub max_seqs: u64,
}

impl Config {
    /// The square decoder `k` describes, `side` tokens a side.
    pub fn read(k: &mut Keys, side: u64, max_seqs: u64) -> Self {
        Self::read_rect(k, [side, side], PatchOrder::ChannelFirst, max_seqs)
    }

    /// Rectangular decoder `k` describes, `[grid_h, grid_w]` tokens.
    pub fn read_rect(k: &mut Keys, grid: [u64; 2], order: PatchOrder, max_seqs: u64) -> Self {
        k.fixed("latent_channels", json!(LATENT));
        k.fixed("norm_num_groups", json!(GROUPS));
        k.fixed("patch_size", json!([2, 2]));
        k.fixed("act_fn", json!("silu"));
        k.fixed("out_channels", json!(3));
        k.fixed("mid_block_add_attention", json!(true));
        k.fixed("use_post_quant_conv", json!(true));
        let mut widths: Vec<u64> = k.need(&["block_out_channels"]);
        widths.reverse();
        if widths.len() != LEVELS || widths.iter().any(|w| !w.is_multiple_of(GROUPS)) {
            let why = format!("the graph takes {LEVELS} widths, each split in {GROUPS} groups");
            k.misfit("block_out_channels", why);
        }
        let types: Vec<String> = k.need(&["up_block_types"]);
        if types.len() != widths.len() || types.iter().any(|t| t != "UpDecoderBlock2D") {
            k.misfit(
                "up_block_types",
                "the graph takes one UpDecoderBlock2D per width",
            );
        }
        let layers: u64 = k.need(&["layers_per_block"]);
        Self {
            grid,
            widths,
            layers,
            depth: layers + 1,
            bn_eps: k.need(&["batch_norm_eps"]),
            order,
            max_seqs,
        }
    }

    /// Rectangular encoder `k` describes, `[lat_h, lat_w]` latent pixels.
    pub fn read_encode(k: &mut Keys, latent: [u64; 2], max_seqs: u64) -> Self {
        k.fixed("in_channels", json!(3));
        k.fixed("use_quant_conv", json!(true));
        let mut cfg = Self::read_rect(k, latent, PatchOrder::SpatialFirst, max_seqs);
        let types: Vec<String> = k.need(&["down_block_types"]);
        if types.len() != cfg.widths.len() || types.iter().any(|t| t != "DownEncoderBlock2D") {
            k.misfit(
                "down_block_types",
                "the graph takes one DownEncoderBlock2D per width",
            );
        }
        cfg.grid = latent;
        cfg
    }

    /// Pixels a side per transformer token.
    pub fn scale(&self) -> u64 {
        2 << (self.widths.len() - 1)
    }

    /// Pixels a side per latent pixel.
    pub fn factor(&self) -> u64 {
        1 << (self.widths.len() - 1)
    }

    /// `[h, w]` at each decoder level, latent first.
    pub fn sizes(&self) -> Vec<[u64; 2]> {
        let [gh, gw] = self.grid;
        (0..self.widths.len() as u32)
            .map(|i| [(2 * gh) << i, (2 * gw) << i])
            .collect()
    }

    /// `[h, w]` at each encoder level, RGB image first.
    pub fn enc_sizes(&self) -> Vec<[u64; 2]> {
        let [lh, lw] = self.grid;
        let top = self.widths.len() as u32 - 1;
        (0..self.widths.len() as u32)
            .map(|i| [lh << (top - i), lw << (top - i)])
            .collect()
    }

    /// Square side at each decoder level, latent first.
    pub fn sides(&self) -> Vec<u64> {
        self.sizes().into_iter().map(|[h, _]| h).collect()
    }

    pub fn dims(&self) -> Vec<Dim> {
        vec![Dim::bounded(Seqs, self.max_seqs)]
    }
}

/// A matrix and its bias. 3x3 kernels read 9 pixels.
pub struct Affine {
    pub weight: Linear,
    pub bias: Vector,
}

pub struct GroupNorm {
    pub weight: Vector,
    pub bias: Vector,
}

pub struct Resnet {
    pub norm1: GroupNorm,
    pub conv1: Affine,
    pub norm2: GroupNorm,
    pub conv2: Affine,
    pub shortcut: Option<Affine>,
}

pub struct Attention {
    pub norm: GroupNorm,
    pub q: Affine,
    pub k: Affine,
    pub v: Affine,
    pub out: Affine,
}

pub struct Up {
    pub resnets: Vec<Resnet>,
    pub upsample: Option<Affine>,
}

pub struct Down {
    pub resnets: Vec<Resnet>,
    pub downsample: Option<Affine>,
}

pub struct Decoder {
    /// Latent mean and spread per token channel.
    pub mean: Vector,
    pub std: Vector,
    pub post_quant: Affine,
    pub conv_in: Affine,
    pub mid: [Resnet; 2],
    pub attention: Attention,
    pub ups: Vec<Up>,
    pub norm_out: GroupNorm,
    pub conv_out: Affine,
}

pub struct Encoder {
    pub conv_in: Affine,
    pub downs: Vec<Down>,
    pub mid: [Resnet; 2],
    pub attention: Attention,
    pub norm_out: GroupNorm,
    pub conv_out: Affine,
    pub quant_conv: Affine,
}

/// Declares weights under one path, with diffusers' names.
struct At<'a> {
    m: &'a Model,
    path: Vec<PathSeg>,
}

impl At<'_> {
    fn sub(&self, parts: &[&str]) -> Self {
        let mut path = self.path.clone();
        for p in parts {
            path.push(match p.parse::<u32>() {
                Ok(i) => PathSeg::Index(i),
                Err(_) => PathSeg::Field((*p).into()),
            });
        }
        At { m: self.m, path }
    }

    fn leaf<W: Weights>(&self, name: &str, shape: &[u64]) -> W {
        let shape: Vec<DimExpr> = shape.iter().map(|&n| n.into()).collect();
        W::declare(self.m, &mut self.sub(&[name]).path, &shape)
    }

    /// A convolution `k` wide from `cin` to `cout` channels.
    fn conv(&self, name: &str, k: u64, [cin, cout]: [u64; 2]) -> Affine {
        let at = self.sub(&[name]);
        Affine {
            weight: at.leaf("weight", &[cin * k * k, cout]),
            bias: at.leaf("bias", &[cout]),
        }
    }

    fn norm(&self, name: &str, width: u64) -> GroupNorm {
        let at = self.sub(&[name]);
        GroupNorm {
            weight: at.leaf("weight", &[width]),
            bias: at.leaf("bias", &[width]),
        }
    }

    fn resnet(&self, [cin, cout]: [u64; 2]) -> Resnet {
        Resnet {
            norm1: self.norm("norm1", cin),
            conv1: self.conv("conv1", 3, [cin, cout]),
            norm2: self.norm("norm2", cout),
            conv2: self.conv("conv2", 3, [cout, cout]),
            shortcut: (cin != cout).then(|| self.conv("conv_shortcut", 1, [cin, cout])),
        }
    }

    fn attention(&self, width: u64) -> Attention {
        let dense = |name: &str| self.conv(name, 1, [width, width]);
        Attention {
            norm: self.norm("group_norm", width),
            q: dense("to_q"),
            k: dense("to_k"),
            v: dense("to_v"),
            out: self.sub(&["to_out"]).conv("0", 1, [width, width]),
        }
    }
}

pub fn declare(m: &Model, c: &Config) -> Decoder {
    let root = At {
        m,
        path: Vec::new(),
    };
    let d = root.sub(&["decoder"]);
    let top = c.widths[0];
    let bn = root.sub(&["bn"]);
    let mut ups = Vec::new();
    let mut cin = top;
    for (i, &cout) in c.widths.iter().enumerate() {
        let up = d.sub(&["up_blocks", &i.to_string()]);
        let resnets = (0..c.depth)
            .map(|j| {
                let channels = [if j == 0 { cin } else { cout }, cout];
                up.sub(&["resnets", &j.to_string()]).resnet(channels)
            })
            .collect();
        let last = i + 1 == c.widths.len();
        let upsample = (!last).then(|| up.sub(&["upsamplers", "0"]).conv("conv", 3, [cout, cout]));
        ups.push(Up { resnets, upsample });
        cin = cout;
    }
    let mid = |j: &str| d.sub(&["mid_block", "resnets", j]).resnet([top, top]);
    let last_ch = *c.widths.last().expect("widths");
    Decoder {
        mean: bn.leaf("running_mean", &[TOKEN]),
        std: bn.leaf("std", &[TOKEN]),
        post_quant: root.conv("post_quant_conv", 1, [LATENT, LATENT]),
        conv_in: d.conv("conv_in", 3, [LATENT, top]),
        mid: [mid("0"), mid("1")],
        attention: d.sub(&["mid_block", "attentions", "0"]).attention(top),
        ups,
        norm_out: d.norm("conv_norm_out", last_ch),
        conv_out: d.conv("conv_out", 3, [last_ch, 3]),
    }
}

fn declare_encoder(m: &Model, c: &Config) -> Encoder {
    let root = At {
        m,
        path: Vec::new(),
    };
    let e = root.sub(&["encoder"]);
    let enc_widths: Vec<u64> = c.widths.iter().rev().copied().collect();
    let first = enc_widths[0];
    let top = *enc_widths.last().expect("widths");
    let mut downs = Vec::new();
    let mut cin = first;
    for (i, &cout) in enc_widths.iter().enumerate() {
        let down = e.sub(&["down_blocks", &i.to_string()]);
        let resnets = (0..c.layers)
            .map(|j| {
                let channels = [if j == 0 { cin } else { cout }, cout];
                down.sub(&["resnets", &j.to_string()]).resnet(channels)
            })
            .collect();
        let last = i + 1 == enc_widths.len();
        let downsample = (!last).then(|| {
            down.sub(&["downsamplers", "0"])
                .conv("conv", 3, [cout, cout])
        });
        downs.push(Down {
            resnets,
            downsample,
        });
        cin = cout;
    }
    let mid = |j: &str| e.sub(&["mid_block", "resnets", j]).resnet([top, top]);
    Encoder {
        conv_in: e.conv("conv_in", 3, [3, first]),
        downs,
        mid: [mid("0"), mid("1")],
        attention: e.sub(&["mid_block", "attentions", "0"]).attention(top),
        norm_out: e.norm("conv_norm_out", top),
        conv_out: e.conv("conv_out", 3, [top, MOMENTS]),
        quant_conv: root.conv("quant_conv", 1, [MOMENTS, MOMENTS]),
    }
}

fn shape(dims: &[u64]) -> Vec<DimExpr> {
    std::iter::once(Seqs.into())
        .chain(dims.iter().map(|&n| n.into()))
        .collect()
}

impl Affine {
    fn apply(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.weight).add_vector(&self.bias)
    }

    /// A 3x3 convolution: gather neighbours, then multiply.
    fn conv(&self, x: &Tensor, ids: &Tensor, [out_pixels, width]: [u64; 2]) -> Tensor {
        let near = x.permute(&[1, 0, 2]).gather(ids).permute(&[2, 0, 1, 3]);
        self.apply(&near.reshape(shape(&[out_pixels, TAPS * width])))
    }
}

impl GroupNorm {
    fn apply(&self, x: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
        let per = width / GROUPS;
        let split = x
            .reshape(shape(&[pixels, GROUPS, per]))
            .permute(&[0, 2, 1, 3]);
        let rows = split
            .reshape(shape(&[GROUPS, pixels * per]))
            .center()
            .rms(EPS);
        let back = rows
            .reshape(shape(&[GROUPS, pixels, per]))
            .permute(&[0, 2, 1, 3]);
        let x = back.reshape(shape(&[pixels, width]));
        x.mul_vector(&self.weight).add_vector(&self.bias)
    }
}

impl Resnet {
    fn apply(&self, x: &Tensor, ids: &Tensor, [pixels, cin, cout]: [u64; 3]) -> Tensor {
        let h = self.norm1.apply(x, [pixels, cin]).act(Act::Silu);
        let h = self.conv1.conv(&h, ids, [pixels, cin]);
        let h = self.norm2.apply(&h, [pixels, cout]).act(Act::Silu);
        let h = self.conv2.conv(&h, ids, [pixels, cout]);
        let x = self.shortcut.as_ref().map_or(x.clone(), |s| s.apply(x));
        x.add(&h)
    }
}

impl Attention {
    /// One head over every pixel.
    fn apply(&self, m: &Model, x: &Tensor, [pixels, width]: [u64; 2]) -> Tensor {
        let h = self.norm.apply(x, [pixels, width]);
        let head = |a: &Affine| a.apply(&h).reshape(shape(&[pixels, 1, width]));
        let scale = 1.0 / (width as f32).sqrt();
        let o = m.attend(
            Mask::Bidirectional,
            scale,
            [&head(&self.q), &head(&self.k), &head(&self.v)],
            None,
        );
        x.add(&self.out.apply(&o.reshape(shape(&[pixels, width]))))
    }
}

/// Tokens to latent pixels, twice as many per axis.
fn unpatchify(x: &Tensor, [gh, gw]: [u64; 2], order: PatchOrder) -> Tensor {
    let cells = match order {
        PatchOrder::ChannelFirst => x
            .reshape(shape(&[gh, gw, LATENT, 2, 2]))
            .permute(&[0, 1, 2, 4, 5, 3]),
        PatchOrder::SpatialFirst => x.reshape(shape(&[gh, gw, 2, 2, LATENT])),
    };
    let rows = cells.permute(&[0, 1, 3, 2, 4, 5]);
    rows.reshape(shape(&[4 * gh * gw, LATENT]))
}

/// RGB in `[-1, 1]`, `[Seqs, 256 * gh * gw, 3]`.
pub fn forward(
    m: &Model,
    c: &Config,
    d: &Decoder,
    tokens: &Tensor,
    ids: &[Tensor],
    up_ids: &[Tensor],
) -> Tensor {
    let sizes = c.sizes();
    let x = tokens.mul_vector(&d.std).add_vector(&d.mean);
    let x = d.post_quant.apply(&unpatchify(&x, c.grid, c.order));
    let (mut h, mut w, mut level) = (sizes[0][0], sizes[0][1], 0);
    let top = c.widths[0];
    let x = d.conv_in.conv(&x, &ids[0], [h * w, LATENT]);
    let [mut x] = m.composite(Composite::Layer, || {
        let x = d.mid[0].apply(&x, &ids[0], [h * w, top, top]);
        let x = d.attention.apply(m, &x, [h * w, top]);
        [d.mid[1].apply(&x, &ids[0], [h * w, top, top])]
    });
    let mut cin = top;
    for (up, &cout) in d.ups.iter().zip(&c.widths) {
        [x] = m.composite(Composite::Layer, || {
            for (j, r) in up.resnets.iter().enumerate() {
                let from = if j == 0 { cin } else { cout };
                x = r.apply(&x, &ids[level], [h * w, from, cout]);
            }
            if let Some(conv) = &up.upsample {
                let up_idx = &up_ids[level];
                (h, w, level) = (h * 2, w * 2, level + 1);
                x = conv.conv(&x, up_idx, [h * w, cout]);
            }
            [x]
        });
        cin = cout;
    }
    let x = d.norm_out.apply(&x, [h * w, cin]).act(Act::Silu);
    d.conv_out.conv(&x, &ids[level], [h * w, cin])
}

/// Latent moments `[Seqs, lat_h * lat_w, 64]` from RGB `[-1, 1]`.
fn encode_forward(
    m: &Model,
    c: &Config,
    e: &Encoder,
    rgb: &Tensor,
    ids: &[Tensor],
    down_ids: &[Tensor],
) -> Tensor {
    let sizes = c.enc_sizes();
    let enc_widths: Vec<u64> = c.widths.iter().rev().copied().collect();
    let (mut h, mut w) = (sizes[0][0], sizes[0][1]);
    let mut x = e.conv_in.conv(rgb, &ids[0], [h * w, 3]);
    let mut cin = enc_widths[0];
    for (level, (down, &cout)) in e.downs.iter().zip(&enc_widths).enumerate() {
        [x] = m.composite(Composite::Layer, || {
            for (j, r) in down.resnets.iter().enumerate() {
                let from = if j == 0 { cin } else { cout };
                x = r.apply(&x, &ids[level], [h * w, from, cout]);
            }
            if let Some(conv) = &down.downsample {
                (h, w) = (h / 2, w / 2);
                x = conv.conv(&x, &down_ids[level], [h * w, cout]);
            }
            [x]
        });
        cin = cout;
    }
    let top = *enc_widths.last().expect("widths");
    let last = sizes.len() - 1;
    let [x] = m.composite(Composite::Layer, || {
        let x = e.mid[0].apply(&x, &ids[last], [h * w, top, top]);
        let x = e.attention.apply(m, &x, [h * w, top]);
        [e.mid[1].apply(&x, &ids[last], [h * w, top, top])]
    });
    let x = e.norm_out.apply(&x, [h * w, top]).act(Act::Silu);
    let x = e.conv_out.conv(&x, &ids[last], [h * w, top]);
    e.quant_conv.apply(&x).slice(2, 0u64, LATENT)
}

/// Decoder entry: tokens and neighbour lists in, RGB out.
pub fn program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let d = declare(&m, c);
    let [gh, gw] = c.grid;
    let sizes = c.sizes();
    let mut ports = vec![tessera_models_core::shared::port(
        Role::Tokens,
        shape(&[gh * gw, TOKEN]),
        DType::F32,
    )];
    for &[h, w] in &sizes {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    for &[h, w] in &sizes[1..] {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    let entry = m.entry_many(EntryKind::Forward, &ports);
    let ids = &entry[1..1 + LEVELS];
    let up_ids = &entry[1 + LEVELS..];
    let rgb = forward(&m, c, &d, &entry[0], ids, up_ids);
    m.finish([(Role::Logits, &rgb)])
}

/// Encoder entry: RGB and neighbour lists in, latent moments out.
pub fn encode_program(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let e = declare_encoder(&m, c);
    let sizes = c.enc_sizes();
    let mut ports = vec![tessera_models_core::shared::port(
        Role::Tokens,
        shape(&[sizes[0][0] * sizes[0][1], 3]),
        DType::F32,
    )];
    for &[h, w] in &sizes {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    for &[h, w] in &sizes[1..] {
        ports.push(tessera_models_core::shared::port(
            Role::Keys,
            vec![(h * w).into(), TAPS.into()],
            DType::U32,
        ));
    }
    let entry = m.entry_many(EntryKind::Forward, &ports);
    let ids = &entry[1..1 + LEVELS];
    let down_ids = &entry[1 + LEVELS..];
    let moments = encode_forward(&m, c, &e, &entry[0], ids, down_ids);
    m.finish([(Role::Logits, &moments)])
}

/// 3x3 same-padding neighbour indices for an `h x w` grid.
pub fn neighbours_rect([h, w]: [usize; 2]) -> Vec<u32> {
    let total = h * w;
    let pad = total as u32;
    let mut ids = vec![pad; total * TAPS as usize];
    let slots = ids.as_chunks_mut::<9>().0;
    let hi = h as isize;
    let wi = w as isize;
    let fill = |slot: &mut [u32; 9], r: isize, c: isize| {
        for dr in -1..=1 {
            let nr = r + dr;
            for dc in -1..=1 {
                let nc = c + dc;
                let k = ((dr + 1) * 3 + (dc + 1)) as usize;
                slot[k] = if (0..hi).contains(&nr) && (0..wi).contains(&nc) {
                    (nr * wi + nc) as u32
                } else {
                    pad
                };
            }
        }
    };
    if h < 3 || w < 3 {
        for r in 0..h {
            for c in 0..w {
                fill(&mut slots[r * w + c], r as isize, c as isize);
            }
        }
        return ids;
    }
    for c in 0..w {
        fill(&mut slots[c], 0, c as isize);
        fill(&mut slots[(h - 1) * w + c], hi - 1, c as isize);
    }
    let wu = w as u32;
    for r in 1..h - 1 {
        let row = &mut slots[r * w..(r + 1) * w];
        fill(&mut row[0], r as isize, 0);
        fill(&mut row[w - 1], r as isize, wi - 1);
        let mid = (r as u32) * wu;
        let prev = mid - wu;
        let next = mid + wu;
        for (idx, slot) in row[1..w - 1].iter_mut().enumerate() {
            let c = (idx + 1) as u32;
            let (p, m, n) = (prev + c, mid + c, next + c);
            *slot = [p - 1, p, p + 1, m - 1, m, m + 1, n - 1, n, n + 1];
        }
    }
    ids
}

/// Nearest-2x upsample fused with 3x3 same-padding neighbour indices.
pub fn upsample_ids([h_in, w_in]: [usize; 2]) -> Vec<u32> {
    let (h_out, w_out) = (h_in * 2, w_in * 2);
    let pad = (h_in * w_in) as u32;
    let mut ids = vec![pad; h_out * w_out * TAPS as usize];
    let slots = ids.as_chunks_mut::<9>().0;
    let hi = h_out as isize;
    let wi = w_out as isize;
    for oy in 0..h_out {
        for ox in 0..w_out {
            let slot = &mut slots[oy * w_out + ox];
            for dr in -1..=1 {
                let ny = oy as isize + dr;
                for dc in -1..=1 {
                    let nx = ox as isize + dc;
                    let k = ((dr + 1) * 3 + (dc + 1)) as usize;
                    slot[k] = if (0..hi).contains(&ny) && (0..wi).contains(&nx) {
                        (((ny as usize) / 2) * w_in + ((nx as usize) / 2)) as u32
                    } else {
                        pad
                    };
                }
            }
        }
    }
    ids
}

/// Asymmetric stride-2 downsample indices with right and bottom zero padding.
pub fn downsample_ids([h_in, w_in]: [usize; 2]) -> Vec<u32> {
    let (h_out, w_out) = (h_in / 2, w_in / 2);
    let pad = (h_in * w_in) as u32;
    let mut ids = vec![pad; h_out * w_out * TAPS as usize];
    let slots = ids.as_chunks_mut::<9>().0;
    for oy in 0..h_out {
        for ox in 0..w_out {
            let slot = &mut slots[oy * w_out + ox];
            for dy in 0..3 {
                let r = 2 * oy + dy;
                for dx in 0..3 {
                    let c = 2 * ox + dx;
                    slot[dy * 3 + dx] = if r < h_in && c < w_in {
                        (r * w_in + c) as u32
                    } else {
                        pad
                    };
                }
            }
        }
    }
    ids
}
