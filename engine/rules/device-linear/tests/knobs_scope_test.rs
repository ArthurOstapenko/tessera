//! Scoped knob resolution tests across device-linear rules.

mod common;

use common::{cuda_plat, fixed_meta, multi_graph};
use tessera_device_linear as _;
use tessera_graph::DimName::{self, Ffn, Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Op, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_testkit::graphs;

fn dev(arch: &str, bw: f64, pin: &str, rule: &str, spec: &str) -> Device {
    let mut d = Device::default()
        .on(cuda_plat(arch, 48, bw, 99 * 1024))
        .pinned(Pins::all(named(pin).unwrap()));
    if !rule.is_empty() {
        d = d.favoring(rule);
    }
    for part in spec.split(';').filter(|s| !s.is_empty()) {
        d.knobs.parse(part).unwrap();
    }
    d
}

/// 1-row matmul carrying a bounded plan `Rows` dimension.
fn gemv_rows(k: u64, n: u64) -> Graph {
    let mut g = graphs::linear(&[Dim::bounded(Rows, 64)], k, n);
    let x_ty = TensorType::new([Hidden], DType::F32);
    g.entries[0].inputs[0].ty = x_ty.clone();
    let x = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::Input { .. }))
        .unwrap();
    g.nodes[x].ty = x_ty;
    g.nodes[g.entries[0].outputs[0].node.0 as usize].ty = TensorType::new([Ffn], DType::F32);
    g
}

struct Case<'a>(&'a Graph, &'a str, &'a str, &'a str);

impl Case<'_> {
    fn info(&self, sz: &[(DimName, u64)], arch: &str, sp: &str) -> (Option<u64>, Shape, String) {
        let p = lower(self.0, 0, sz, &dev(arch, 273e9, self.1, self.2, sp)).unwrap();
        let s = p.steps.iter().find(|s| s.kernel.name() == self.3).unwrap();
        (
            s.kernel.load_key(),
            s.launches()[0].shape,
            fixed_meta(s).1.to_owned(),
        )
    }

    fn check(
        &self,
        h: &[(DimName, u64)],
        m: &[(DimName, u64)],
        cs: [&str; 2],
        sp: &str,
        sub: &str,
    ) -> Shape {
        let (b, t) = (self.info(h, cs[0], ""), self.info(h, cs[0], sp));
        assert_ne!(b.0, t.0);
        assert!(sub.is_empty() || t.2.contains(sub));
        assert_eq!(self.info(h, cs[1], ""), self.info(h, cs[1], sp));
        assert_eq!(self.info(m, cs[0], ""), self.info(m, cs[0], sp));
        t.1
    }
}

#[test]
fn gemv_scope() {
    let (g, g32) = (gemv_rows(1024, 128), gemv_rows(1024, 32));
    let (h, m, cs) = ([(Rows, 1)], [(Rows, 8)], ["sm_120", "sm_121"]);
    for (gr, pin, nm, blk) in [
        (&g, "bf16", "fast_gemv_bf16", "GEMV_BF16_BLK"),
        (&g, "mxfp8", "fast_gemv_mxfp8", "GEMV_MXFP8_BLK"),
        (&g, "int4_g32", "fast_gemv_int4_g32", "GEMV_INT4_BLK"),
        (&g32, "f32", "fast_gemv_f32", "GEMV_F32_BLK"),
    ] {
        let c = Case(gr, pin, "fast_gemv", nm);
        let sp =
            format!("{nm}:warps=4,rows=1..1,chip=sm_120;{nm}:min_blocks=2,rows=1..1,chip=sm_120");
        assert_ne!(
            c.info(&h, cs[0], "").1,
            c.check(&h, &m, cs, &sp, &format!("#define {blk} 2"))
        );
    }
    let ent = |r, a, bw, sp| {
        let p = lower(&g, 0, &[(Rows, r)], &dev(a, bw, "bf16", "fast_gemv", sp)).unwrap();
        p.steps[0].kernel.source().entry().to_owned()
    };
    let (base, nar) = ("tessera_gemv_bf16", "tessera_gemv_bf16_narrow");
    for (bw, sp, b, t) in [
        (
            273e9,
            "fast_gemv_bf16:narrow_max_n=256,rows=1..1,chip=sm_120",
            base,
            nar,
        ),
        (
            1792e9,
            "fast_gemv_bf16:narrow_max_n=1,rows=1..1,chip=sm_120",
            nar,
            base,
        ),
    ] {
        assert_eq!(
            (ent(1, "sm_120", bw, ""), ent(1, "sm_120", bw, sp)),
            (b.into(), t.into())
        );
        assert_eq!(
            (ent(1, "sm_121", bw, sp), ent(8, "sm_120", bw, sp)),
            (b.into(), b.into())
        );
    }
}

#[test]
fn mm_multi_mx8_scope() {
    let mg = multi_graph(&[Dim::bounded(Rows, 64)], 2304, &[512; 3], None, false);
    let sp = "fast_mm_mxfp8:min_blocks=2,rows=6..6,chip=sm_120";
    Case(&mg, "mxfp8", "fast_mm_multi", "fast_mm_mxfp8_multi").check(
        &[(Rows, 6)],
        &[(Rows, 8)],
        ["sm_120", "sm_121"],
        sp,
        "#define MM_MX_R8_SK_BLK 2",
    );
    let wm = Case(&mg, "mxfp8", "fast_mm_multi", "fast_mm_mxfp8_multi");
    assert!(
        wm.info(&[(Rows, 8)], "sm_121", "")
            .2
            .contains("MM_MX_W8A16")
    );
    assert!(
        !wm.info(&[(Rows, 8)], "sm_120", "")
            .2
            .contains("MM_MX_W8A16")
    );
    wm.check(
        &[(Rows, 8)],
        &[(Rows, 16)],
        ["sm_120", "sm_121"],
        "fast_mm_mxfp8:w8a16_rows=16,rows=8..8,chip=sm_120",
        "#define MM_MX_W8A16 1",
    );
    let off = wm.info(
        &[(Rows, 8)],
        "sm_121",
        "fast_mm_mxfp8:w8a16_rows=0,rows=8..8,chip=sm_121",
    );
    assert!(!off.2.contains("MM_MX_W8A16"));
    // Plan Rows wins over local m in mx8.
    let g = graphs::linear(&[Dim::bounded(Seqs, 4), Dim::bounded(Rows, 128)], 512, 1024);
    let mx = "fast_mm_mxfp8_mx8:prep_min_blocks=2,rows=32..32,chip=sm_120a";
    Case(&g, "mxfp8", "fast_mm_mx8", "fast_mm_mxfp8_prep").check(
        &[(Seqs, 2), (Rows, 32)],
        &[(Seqs, 1), (Rows, 64)],
        ["sm_120a", "sm_121a"],
        mx,
        "#define MM_PREP_BLK 2",
    );
}

#[test]
fn fast_stacked_scope() {
    let g = graphs::blocks(&[Dim::bounded(Rows, 64)], [16, 128, 512]);
    let cs = ["sm_120", "sm_121"];
    for (nm, blk) in [
        ("fast_stacked_wide", "ST_WIDE_BLK"),
        ("fast_stacked_lanes", "ST_TC_BLK"),
    ] {
        let c = Case(&g, "bf16", "fast_stacked", nm);
        let sp = format!("{nm}:min_blocks=2,rows=8..8,chip=sm_120");
        c.check(
            &[(Rows, 8)],
            &[(Rows, 4)],
            cs,
            &sp,
            &format!("#define {blk} 2"),
        );
        let t64 = format!("{nm}:tiled64_min_rows=8,rows=16..16,chip=sm_120");
        c.check(&[(Rows, 16)], &[(Rows, 12)], cs, &t64, "");
    }
}
