//! The Walsh-Hadamard transform of 128-wide blocks.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Kernel, Needs, Source, T, Tree, sites};

/// The block this kernel transforms.
pub const BLOCK: u32 = 128;

/// Values of a block per lane: two or four.
fn per_lane(lanes: usize) -> Option<u32> {
    let per = BLOCK as usize / lanes.max(1);
    (per * lanes == BLOCK as usize && matches!(per, 2 | 4)).then_some(per as u32)
}

/// Lower keeps the sum, upper the difference.
#[kernel]
fn butterfly(a: f32, b: f32, upper: bool) -> f32 {
    if upper { b - a } else { a + b }
}

/// One lane's four values of a block.
#[derive(Group)]
pub struct Four {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
}

/// One value's exchanges across `1 << levels` lanes.
#[kernel]
fn across(v: f32, #[build] levels: u32) -> f32 {
    let mut a = v;
    for level in 0..levels {
        let mask = 1u32 << level;
        a = butterfly(a, shfl_xor(a, mask), (lane() & mask) != 0);
    }
    a
}

/// One lane's two values of a block.
#[derive(Group)]
struct Two {
    a: f32,
    b: f32,
}

/// A SIMD group's block, two values a lane, turned.
#[kernel]
fn spin_pair(x: f32, y: f32, #[build] levels: u32) -> Two {
    let scale = rsqrt((2u32 << levels) as f32);
    let sum = across(x + y, levels);
    let diff = across(x - y, levels);
    Two {
        a: sum * scale,
        b: diff * scale,
    }
}

/// A 32-lane block, four values a lane, turned.
#[kernel]
pub fn spin(x: f32, y: f32, z: f32, w: f32) -> Four {
    // Distances one and two stay in the lane.
    let xy = x + y;
    let xy_minus = x - y;
    let zw = z + w;
    let zw_minus = z - w;
    let mut a = xy + zw;
    let mut b = xy_minus + zw_minus;
    let mut c = xy - zw;
    let mut d = xy_minus - zw_minus;
    // Then five exchanges across the lanes.
    for level in 0..5 {
        let mask = 1u32 << level;
        let upper = (lane() & mask) != 0;
        a = butterfly(a, shfl_xor(a, mask), upper);
        b = butterfly(b, shfl_xor(b, mask), upper);
        c = butterfly(c, shfl_xor(c, mask), upper);
        d = butterfly(d, shfl_xor(d, mask), upper);
    }
    // One over the square root of the block, 128.
    let scale = rsqrt(128.0);
    Four {
        a: a * scale,
        b: b * scale,
        c: c * scale,
        d: d * scale,
    }
}

/// One SIMD group per block.
#[kernel]
fn hadamard(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    #[build] lanes: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let at = block as u64 * BLOCK as u64 + lane() as u64 * 4;
    let v = x.load4(at);
    let t = spin(v.x, v.y, v.z, v.w);
    let mut o = F32x4::zero();
    o.x = t.a;
    o.y = t.b;
    o.z = t.c;
    o.w = t.d;
    out.store4(at, o);
}

/// `hadamard` with two values a lane.
#[kernel]
fn hadamard_pair(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    #[build] lanes: u32,
    #[build] levels: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let at = block as u64 * BLOCK as u64 + lane() as u64 * 2;
    let t = spin_pair(x[at], x[at + 1], levels);
    out[at] = t.a;
    out[at + 1] = t.b;
}

/// `blocks` transforms of `BLOCK` values, one SIMD group each.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hadamard(self.lanes as u32, self.x_form, self.out_form),
    name = "hadamard",
    threads = self.blocks * self.lanes,
    accepts = hadamard_accepts,
    emits = hadamard_emits,
    source = hadamard_source,
    needs = Needs::lanes(self.lanes),
)]
pub struct Hadamard {
    pub blocks: usize,
    pub lanes: usize,
    /// A lane's count of block values.
    pub per: u32,
    pub x_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn hadamard_accepts(k: &Hadamard, _: usize, form: &dyn Stored) -> bool {
    form.name() == k.x_form.name()
}

fn hadamard_emits(k: &Hadamard, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn hadamard_source(k: &Hadamard) -> Source {
    let (lanes, levels) = (k.lanes as u32, k.lanes.trailing_zeros());
    let body = match k.per {
        4 => hadamard_ir(lanes, k.x_form, k.out_form),
        _ => hadamard_pair_ir(lanes, levels, k.x_form, k.out_form),
    };
    let entry = match (k.x_form.name(), k.out_form.name()) {
        ("f32", "f32") => "plan_hadamard".to_string(),
        (x, o) => format!("plan_hadamard_{x}_{o}"),
    };
    Source::named(body, entry)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let Stage::Hadamard { block } = site.stage else {
        return None;
    };
    if block != BLOCK {
        return None;
    }
    let x_form = plain(tree.node(site.x).form);
    let out_form = writable(tree.node(at).form);
    let kernel = Hadamard {
        blocks: site.len / BLOCK as usize,
        lanes: tree.lanes,
        per: per_lane(tree.lanes)?,
        x_form,
        out_form,
    };
    Some(vec![Draft::new(kernel, site.reads(), site.len)])
}

tessera_lower::rule!("hadamard", propose);
