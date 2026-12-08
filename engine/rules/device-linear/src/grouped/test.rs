use crate::device_test::{pinned_tree, with_knobs};
use crate::grouped::{cuda_source, propose_picked_bf16, round_bf16, sort_cpu, syrk_tiles_cpu};
use tessera_graph::Graph;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Knobs, Pins, Source, Tree};
use tessera_testkit::Noise;
use tessera_testkit::graphs::picked_ffn;

#[test]
fn calib_cuda_entries() {
    let src = cuda_source();
    for entry in [
        "calib_sort_hist(",
        "calib_sort_prefix(",
        "calib_sort_scatter(",
        "calib_syrk_bf16(",
        "calib_syrk_f32(",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
    for p in ["pbf16_gemm", "pbf16_gemm_bm64", "pbf16_gu", "pbf16_gu_bm64"] {
        for o in ["bf16", "f32"] {
            assert!(
                src.contains(&format!("{p}_bf16_{o}")),
                "missing {p}_bf16_{o}"
            );
        }
    }
}

#[test]
fn calib_syrk_accuracy() {
    let mut rng = Noise(42);
    let (rows, top_k, experts, dim, tile) = (12usize, 2usize, 4usize, 8usize, 4usize);
    let x: Vec<f32> = (0..rows * dim).map(|_| round_bf16(rng.draw())).collect();
    let ids: Vec<u32> = (0..rows * top_k)
        .map(|i| ((i * 3 + 1) % experts) as u32)
        .collect();
    let (offsets, perm, counts) = sort_cpu(&ids, experts, 0);
    assert_eq!(counts.iter().sum::<i64>() as usize, rows * top_k);

    let tiles = (dim / tile) * (dim / tile + 1) / 2;
    let mut acc1 = vec![0.0f64; experts * tiles * tile * tile];
    syrk_tiles_cpu(&x, &perm, &offsets, dim, tile, top_k, &mut acc1);

    // Check packed tiles against float64 reference.
    for e in 0..experts {
        let mut ref64 = vec![0.0f64; dim * dim];
        for (pick, &eid) in ids.iter().enumerate() {
            if eid as usize != e {
                continue;
            }
            let r = pick / top_k;
            for i in 0..dim {
                for j in 0..dim {
                    ref64[i * dim + j] += f64::from(x[r * dim + i]) * f64::from(x[r * dim + j]);
                }
            }
        }
        let mut tidx = 0usize;
        for br in 0..(dim / tile) {
            for bc in br..(dim / tile) {
                let base = (e * tiles + tidx) * tile * tile;
                for lr in 0..tile {
                    for lc in 0..tile {
                        let got = acc1[base + lr * tile + lc];
                        let want = ref64[(br * tile + lr) * dim + (bc * tile + lc)];
                        assert!(
                            (got - want).abs() < 1e-4,
                            "e={e} ({br},{bc}) {got} vs {want}"
                        );
                    }
                }
                tidx += 1;
            }
        }
    }
}

fn moe_graph(fused: bool) -> Graph {
    picked_ffn(64, [256, 8, 6144, 2048], fused)
}

#[test]
fn picked_bf16_selection() {
    let mxfp8 = tessera_lower::form::named("mxfp8").unwrap();
    for (fused, act_form, out_form, want_entry) in [
        (false, BF16_FORM, BF16_FORM, "pbf16_gemm_bf16_bf16"),
        (true, BF16_FORM, BF16_FORM, "pbf16_gu_bf16_bf16"),
        (false, F32_FORM, F32_FORM, "pbf16_gemm_f32_f32"),
        (false, F32_FORM, BF16_FORM, "pbf16_gemm_f32_bf16"),
        (true, F32_FORM, F32_FORM, "pbf16_gu_f32_f32"),
        (true, F32_FORM, BF16_FORM, "pbf16_gu_f32_bf16"),
    ] {
        let g = moe_graph(fused);
        for (w_form, want_smem) in [(BF16_FORM, 41_472), (mxfp8, 45_568)] {
            let pins = Pins::all(w_form).activations(act_form).outputs(out_form);
            let tree = pinned_tree(&g, 16, pins, Knobs::default());
            let drafts =
                propose_picked_bf16(&tree, tree.outputs[0].0).expect("matches picked_bf16");
            assert_eq!(drafts.len(), 4);
            let (src, entry) = fixed_source(&drafts[3]);
            assert_eq!(entry, want_entry);
            assert_eq!(src.contains("PBF16_W_MXFP8 1"), w_form.name() == "mxfp8");
            assert_eq!(drafts[3].kernel.needs().group_bytes, want_smem);
            let load = drafts[3].kernel.load(0).expect("gemm_load");
            assert!(load.trip.loads > 0.0 && load.trip.width == 16.0);
            assert_eq!(load.trip.e4m3 > 0.0, w_form.name() == "mxfp8");
        }
    }
    for (n, tiles) in [(64u64, 1usize), (192, 2), (1856, 15)] {
        let g = picked_ffn(64, [8, 4, 256, n], false);
        for wf in [BF16_FORM, mxfp8] {
            let t = pinned_tree(&g, 16, Pins::all(wf), Knobs::default());
            let ld = propose_picked_bf16(&t, t.outputs[0].0).unwrap()[3]
                .kernel
                .load(0)
                .unwrap();
            assert_eq!(ld.threads / ld.group, tiles * 8);
        }
    }
}

fn build_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[&str]) -> Tree<'a> {
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let mut tree = pinned_tree(g, rows, pins, with_knobs(specs));
    tree.chip = chip.into();
    tree
}

fn fixed_source(draft: &tessera_lower::Draft) -> (&'static str, &'static str) {
    let Source::Fixed { text, entry, .. } = draft.kernel.source() else {
        panic!("fixed cuda source");
    };
    (text[Backend::Cuda], entry)
}

#[test]
fn picked_bf16_knobs() {
    let plain = moe_graph(false);
    let fused = moe_graph(true);
    // Scope `rows=` resolves against plan rows (16).
    let miss = build_tree(
        &plain,
        16,
        "sm_120",
        &["picked_bf16:min_rows_per_expert=1,rows=65..256"],
    );
    assert!(propose_picked_bf16(&miss, miss.outputs[0].0).is_some());
    let gated = build_tree(
        &plain,
        16,
        "sm_120",
        &["picked_bf16:min_rows_per_expert=1,rows=1..64,chip=sm_120"],
    );
    assert!(propose_picked_bf16(&gated, gated.outputs[0].0).is_none());

    // Density BM threshold and explicit BM with scoped qualifiers.
    for (g, spec, want_entry, want_smem) in [
        (&plain, "", "pbf16_gemm_bf16_bf16", 41_472),
        (
            &plain,
            "bm128_rows_per_expert=1,rows=16..16,chip=sm_120",
            "pbf16_gemm_bm64_bf16_bf16",
            30_976,
        ),
        (
            &fused,
            "bm=64,chip=sm_120",
            "pbf16_gu_bm64_bf16_bf16",
            30_976,
        ),
        (&fused, "bm=64,chip=sm_90", "pbf16_gu_bf16_bf16", 41_472),
    ] {
        let full = (!spec.is_empty()).then(|| format!("picked_bf16:{spec}"));
        let specs: Vec<&str> = full.as_deref().into_iter().collect();
        let tree = build_tree(g, 16, "sm_120", &specs);
        let drafts = propose_picked_bf16(&tree, tree.outputs[0].0).expect("matches");
        assert_eq!(drafts[3].kernel.source().entry(), want_entry);
        assert_eq!(drafts[3].kernel.needs().group_bytes, want_smem);
    }

    // Sort and GEMM occupancy defines respect scope qualifiers.
    let defs = [
        "picked_bf16:hist_min_blocks=3,rows=16..16,chip=sm_120",
        "picked_bf16:prefix_min_blocks=2,rows=16..16,chip=sm_120",
        "picked_bf16:scatter_min_blocks=6,rows=16..16,chip=sm_120",
        "picked_bf16:min_blocks=3,rows=16..16,chip=sm_120",
        "picked_bf16:group_m=4,rows=16..16,chip=sm_120",
    ];
    let hit = build_tree(&plain, 16, "sm_120", &defs);
    let h = propose_picked_bf16(&hit, hit.outputs[0].0).expect("hit");
    assert!(fixed_source(&h[0]).0.contains("PBF16_HIST_MIN_BLOCKS 3"));
    assert!(fixed_source(&h[1]).0.contains("PBF16_PREFIX_MIN_BLOCKS 2"));
    assert!(fixed_source(&h[2]).0.contains("PBF16_SCATTER_MIN_BLOCKS 6"));
    assert!(fixed_source(&h[3]).0.contains("PBF16_MIN_BLOCKS 3"));
    assert!(fixed_source(&h[3]).0.contains("PBF16_GM 4"));

    let other = build_tree(&plain, 16, "sm_90", &defs);
    let o = propose_picked_bf16(&other, other.outputs[0].0).expect("other");
    for d in &o {
        assert!(std::ptr::eq(fixed_source(d).0, cuda_source()));
    }
}
