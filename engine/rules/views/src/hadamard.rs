//! The Walsh-Hadamard transform of 128-wide blocks.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::form::{Load as Stored, plain, plan_entry, writable};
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
pub struct Two {
    pub a: f32,
    pub b: f32,
}

/// A SIMD group's block, two values a lane, turned.
#[kernel]
pub fn spin_pair(x: f32, y: f32, #[build] levels: u32) -> Two {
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
    for level in (0..5u32).unroll(5) {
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

/// Maiorana-McFarland Bent (`block == 256`) or Semi-Bent (`block == 128`) sign flip.
#[kernel]
pub fn bent_flip(x: f32, idx: u32, #[build] block: u32) -> f32 {
    let mut s = 0u32;
    if block == 256u32 {
        let t = (idx >> 4u32) & (idx & 15u32);
        let p = (t ^ (t >> 2u32)) & 3u32;
        s = (p ^ (p >> 1u32)) & 1u32;
    } else {
        let t = (idx >> 4u32) & (idx & 7u32);
        let p = (t ^ (t >> 2u32)) & 3u32;
        s = ((p ^ (p >> 1u32)) ^ ((idx >> 3u32) & (idx >> 4u32))) & 1u32;
    }
    f32::from_bits(x.to_bits() ^ (s << 31u32))
}

/// One SIMD group per block.
#[kernel]
fn hadamard(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    #[build] lanes: u32,
    #[build] rad: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let l = lane();
    let at = block as u64 * BLOCK as u64 + l as u64 * 4;
    let v = x.load4(at);
    let mut a = v.x;
    let mut b = v.y;
    let mut c = v.z;
    let mut d = v.w;
    if rad {
        let idx = l * 4u32;
        a = bent_flip(a, idx, 128u32);
        b = bent_flip(b, idx + 1u32, 128u32);
        c = bent_flip(c, idx + 2u32, 128u32);
        d = bent_flip(d, idx + 3u32, 128u32);
    }
    let t = spin(a, b, c, d);
    let mut oa = t.a;
    let mut ob = t.b;
    let mut oc = t.c;
    let mut od = t.d;
    if rad {
        let idx = l * 4u32;
        oa = bent_flip(oa, idx, 128u32);
        ob = bent_flip(ob, idx + 1u32, 128u32);
        oc = bent_flip(oc, idx + 2u32, 128u32);
        od = bent_flip(od, idx + 3u32, 128u32);
    }
    let mut o = F32x4::zero();
    o.x = oa;
    o.y = ob;
    o.z = oc;
    o.w = od;
    out.store4(at, o);
}

/// 256-point Walsh-Hadamard transform, 32 lanes, 8 values per lane.
#[kernel]
fn hadamard_256(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    #[build] lanes: u32,
    #[build] rad: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let l = lane();
    let at0 = block as u64 * 256u64 + l as u64 * 4u64;
    let at1 = at0 + 128u64;
    let v0 = x.load4(at0);
    let v1 = x.load4(at1);
    let mut a0 = v0.x;
    let mut b0 = v0.y;
    let mut c0 = v0.z;
    let mut d0 = v0.w;
    let mut a1 = v1.x;
    let mut b1 = v1.y;
    let mut c1 = v1.z;
    let mut d1 = v1.w;
    if rad {
        let idx0 = l * 4u32;
        let idx1 = idx0 + 128u32;
        a0 = bent_flip(a0, idx0, 256u32);
        b0 = bent_flip(b0, idx0 + 1u32, 256u32);
        c0 = bent_flip(c0, idx0 + 2u32, 256u32);
        d0 = bent_flip(d0, idx0 + 3u32, 256u32);
        a1 = bent_flip(a1, idx1, 256u32);
        b1 = bent_flip(b1, idx1 + 1u32, 256u32);
        c1 = bent_flip(c1, idx1 + 2u32, 256u32);
        d1 = bent_flip(d1, idx1 + 3u32, 256u32);
    }
    let t0 = spin(a0, b0, c0, d0);
    let t1 = spin(a1, b1, c1, d1);
    let r2 = rsqrt(2.0f32);
    let mut oa0 = (t0.a + t1.a) * r2;
    let mut ob0 = (t0.b + t1.b) * r2;
    let mut oc0 = (t0.c + t1.c) * r2;
    let mut od0 = (t0.d + t1.d) * r2;
    let mut oa1 = (t0.a - t1.a) * r2;
    let mut ob1 = (t0.b - t1.b) * r2;
    let mut oc1 = (t0.c - t1.c) * r2;
    let mut od1 = (t0.d - t1.d) * r2;
    if rad {
        let idx0 = l * 4u32;
        let idx1 = idx0 + 128u32;
        oa0 = bent_flip(oa0, idx0, 256u32);
        ob0 = bent_flip(ob0, idx0 + 1u32, 256u32);
        oc0 = bent_flip(oc0, idx0 + 2u32, 256u32);
        od0 = bent_flip(od0, idx0 + 3u32, 256u32);
        oa1 = bent_flip(oa1, idx1, 256u32);
        ob1 = bent_flip(ob1, idx1 + 1u32, 256u32);
        oc1 = bent_flip(oc1, idx1 + 2u32, 256u32);
        od1 = bent_flip(od1, idx1 + 3u32, 256u32);
    }
    out.store4(at0, F32x4::new(oa0, ob0, oc0, od0));
    out.store4(at1, F32x4::new(oa1, ob1, oc1, od1));
}

/// `hadamard` with two values a lane.
#[kernel]
fn hadamard_pair(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    blocks: u32,
    #[build] lanes: u32,
    #[build] levels: u32,
    #[build] rad: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let block = gid() / lanes;
    if block >= blocks {
        return;
    }
    let l = lane();
    let at = block as u64 * BLOCK as u64 + l as u64 * 2;
    let mut a = x[at];
    let mut b = x[at + 1];
    if rad {
        let idx = l * 2u32;
        a = bent_flip(a, idx, 128u32);
        b = bent_flip(b, idx + 1u32, 128u32);
    }
    let t = spin_pair(a, b, levels);
    let mut oa = t.a;
    let mut ob = t.b;
    if rad {
        let idx = l * 2u32;
        oa = bent_flip(oa, idx, 128u32);
        ob = bent_flip(ob, idx + 1u32, 128u32);
    }
    out[at] = oa;
    out[at + 1] = ob;
}

/// `blocks` transforms of `block` values, one SIMD group each.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    hadamard(self.lanes as u32, self.rad, self.x_form, self.out_form),
    name = "hadamard",
    threads = self.blocks * self.lanes,
    accepts = form.name() == self.x_form.name(),
    emits = form.name() == self.out_form.name(),
    source = hadamard_source,
    source_key = tessera_lower::source_key((self.lanes, self.block, self.per, self.rad, self.x_form.name(), self.out_form.name())),
    needs = Needs::lanes(self.lanes),
)]
pub struct Hadamard {
    pub blocks: usize,
    pub block: u32,
    pub lanes: usize,
    /// A lane's count of block values.
    pub per: u32,
    pub rad: bool,
    pub x_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn hadamard_source(k: &Hadamard) -> Source {
    let (lanes, levels) = (k.lanes as u32, k.lanes.trailing_zeros());
    let body = match (k.block, k.per) {
        (256, _) => hadamard_256_ir(lanes, k.rad, k.x_form, k.out_form),
        (_, 4) => hadamard_ir(lanes, k.rad, k.x_form, k.out_form),
        _ => hadamard_pair_ir(lanes, levels, k.rad, k.x_form, k.out_form),
    };
    let stem = match (k.block, k.rad) {
        (128, false) => "hadamard",
        (128, true) => "hadamard_rad",
        (256, false) => "hadamard_256",
        (256, true) => "hadamard_256_rad",
        _ => "hadamard",
    };
    let entry = plan_entry(stem, &[k.x_form.name(), k.out_form.name()]);
    Source::named(body, entry)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let Stage::Hadamard { block } = site.stage else {
        return None;
    };
    let per = match block {
        128 => per_lane(tree.lanes)?,
        256 if tree.lanes == 32 => 8,
        _ => return None,
    };
    let x_form = plain(tree.node(site.x).form);
    let out_form = writable(tree.node(at).form);
    let kernel = Hadamard {
        blocks: site.len / block as usize,
        block,
        lanes: tree.lanes,
        per,
        rad: tree.is_kv_rad(at),
        x_form,
        out_form,
    };
    Some(vec![Draft::new(kernel, site.reads(), site.len)])
}

tessera_lower::rule!("hadamard", propose);
