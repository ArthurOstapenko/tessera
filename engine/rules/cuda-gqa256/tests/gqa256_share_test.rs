//! Shared-KV FP8 listed GQA-256 tests.

mod common;

use common::{
    HOST_BIT, SCALE, assert_close, assert_out, find_entry, ragged_gqa256_graph, snap_fp8,
};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_rocm_qsa as _;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, kept, lower};
use tessera_rule_cases::testing::cuda::{cuda_dev, cuda_runs, find_step};
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::{Backed, HostPool, open};
use tessera_testkit::{Noise, fill, x_pair_of};
use tessera_trace::Model;

const IDX_H: DimName = DimName::named("IndexH");
const IDX_D: DimName = DimName::named("IndexD");
const IDX_B: DimName = DimName::named("IndexB");
const IDX_HEADS: u64 = 4;
const IDX_DIM: u64 = 16;
const IDX_BDIM: u64 = 4;

fn share_mode_for(share_rows: usize) -> usize {
    match share_rows {
        2 => 1,
        4 => 2,
        _ => 0,
    }
}

fn share_dev(settings: &Settings, pins: Pins, share_rows: usize) -> Device {
    let mut dev = Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Bf16);
    dev.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
    dev.knobs
        .parse(&format!(
            "fast_gqa256_attend:share_mode={}",
            share_mode_for(share_rows)
        ))
        .unwrap();
    dev
}

fn has_fp8_mma(settings: &Settings) -> bool {
    let dev = Device::guess(settings);
    dev.platform
        .row
        .as_ref()
        .is_some_and(|r| r.mxfp8_tile.is_some())
}

fn port(role: Role, dims: &[DimName], dtype: DType) -> Port {
    let sh = tessera_graph::Shape(dims.iter().map(|&d| d.into()).collect());
    Port {
        role,
        ty: TensorType::new(sh, dtype),
    }
}

#[derive(Clone, Copy)]
struct QsaSpec {
    seqs: u64,
    ctx: u64,
    max_rows: u64,
    heads: u64,
    kv_heads: u64,
    budget: u32,
    with_sinks: bool,
    emit_ids: bool,
}

impl QsaSpec {
    const fn basic(seqs: u64, ctx: u64, max_rows: u64, heads: u64, budget: u32) -> Self {
        Self {
            seqs,
            ctx,
            max_rows,
            heads,
            kv_heads: 2,
            budget,
            with_sinks: false,
            emit_ids: false,
        }
    }
}

fn qsa_gqa256_graph(s: QsaSpec) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, s.seqs),
        Dim::bounded(Context, s.ctx),
        Dim::bounded(Rows, s.max_rows),
        Dim::fixed(Heads, s.heads),
        Dim::fixed(KvHeads, s.kv_heads),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(IDX_H, IDX_HEADS),
        Dim::fixed(IDX_D, IDX_DIM),
        Dim::fixed(IDX_B, IDX_BDIM),
    ];
    let ports = vec![
        port(Role::Tokens, &[Rows, Heads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, KvHeads, HeadDim], DType::F32),
        port(Role::Tokens, &[Rows, IDX_H, IDX_D], DType::F32),
        port(Role::Tokens, &[Rows, IDX_D], DType::F32),
        port(Role::Slots, &[Rows], DType::U32),
        port(Role::Positions, &[Rows], DType::U32),
    ];
    let m = Model::new(dims);
    let e = m.entry_many(EntryKind::Step, &ports);
    let by = [&e[5], &e[6]];
    let kept_kv = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let ka = e[1].append(&m.kept(kept_kv.clone()), by);
    let va = e[2].append(&m.kept(kept_kv), by);
    let kn = m.weight(
        &[PathSeg::Field("kn".into())],
        TensorType::new([IDX_D], DType::F32),
    );
    let ik = e[4].append(
        &m.kept(TensorType::new([Seqs, Context, IDX_D], DType::F32)),
        by,
    );
    let bk = m.kept(TensorType::new([Seqs, Context, IDX_B], DType::F32));
    let op = Qsa {
        compress: 4,
        budget: s.budget,
        rotary: 0,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let ids = m.qsa_rows_cached(op, [&e[3], &ik, &kn], by, &bk);
    let out = if s.with_sinks {
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(
            Mask::Causal,
            SCALE,
            [&e[0], &ka, &va],
            by,
            Some(&ids),
            &sinks,
        )
    } else {
        m.attend_rows(Mask::Causal, SCALE, [&e[0], &ka, &va], by, Some(&ids))
    };
    if s.emit_ids {
        m.finish([(Role::Logits, &out), (Role::Picks, &ids)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn qsa_qkv_fp8(
    g: &Graph,
    sizes: &[(tessera_graph::DimName, u64)],
    seed: u64,
) -> ([Tensor; 5], Tensor) {
    let mut noise = Noise(seed);
    let mut draw = |i: usize| fill(g, &g.entries[0].inputs[i].ty, sizes, &mut noise).unwrap();
    let inputs = [
        draw(0),
        snap_fp8(draw(1)),
        snap_fp8(draw(2)),
        draw(3),
        snap_fp8(draw(4)),
    ];
    let kn = Tensor::f32(vec![IDX_DIM as usize], vec![1.0f32; IDX_DIM as usize]);
    (inputs, kn)
}

fn pack_qsa_feeds(inputs: [Tensor; 5], slots: Vec<u32>, positions: Vec<u32>) -> [Tensor; 7] {
    let r = slots.len();
    let [q, k, v, iq, ik] = inputs;
    [
        q,
        k,
        v,
        iq,
        ik,
        Tensor::u32(vec![r], slots),
        Tensor::u32(vec![r], positions),
    ]
}

fn set_q_dtype(g: &mut Graph, dt: DType) {
    g.entries[0].inputs[0].ty.dtype = dt;
    g.nodes[0].ty.dtype = dt;
}

#[test]
fn gqa256_share_lowering_gates() {
    let base_spec = QsaSpec::basic(1, 128, 16, 16, 64);
    let mut g = qsa_gqa256_graph(base_spec);
    set_q_dtype(&mut g, DType::Bf16);
    let sizes = [(Seqs, 1), (Context, 128), (Rows, 16)];
    let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);

    // Invalid share_mode=3 is rejected instead of silently falling back.
    let mut dev_bad = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
    assert!(
        dev_bad
            .knobs
            .parse("fast_gqa256_attend:share_mode=3")
            .is_err()
    );

    // Default share_mode=0 stays on today's path (no prep step).
    let mut dev_def = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
    dev_def.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
    let p_def = lower(&g, 0, &sizes, &dev_def).unwrap();
    assert_eq!(
        find_entry(&p_def, "fast_gqa256_attend").0,
        "bf16xy_tessera_gqa256_attend_fp8"
    );
    assert!(
        !p_def
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_gqa256_share_prep")
    );

    // Non-QSA input ids stay on the unshared path.
    let mut g_plain = ragged_gqa256_graph(1, 128, 16, 16, 2, 64, false);
    set_q_dtype(&mut g_plain, DType::Bf16);

    // share_mode 1 (R=2) and 2 (R=4) activate shared KV.
    for (mode, r) in [(1usize, 2usize), (2, 4)] {
        let mut dev_sr = cuda_dev("sm_121", Compute::Bf16).pinned(pins.clone());
        dev_sr.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
        dev_sr
            .knobs
            .parse(&format!("fast_gqa256_attend:share_mode={mode}"))
            .unwrap();

        let p_plain = lower(&g_plain, 0, &sizes, &dev_sr).unwrap();
        assert_eq!(
            find_entry(&p_plain, "fast_gqa256_attend").0,
            "bf16xy_tessera_gqa256_attend_fp8"
        );
        assert!(
            !p_plain
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_gqa256_share_prep")
        );

        let p_sr = lower(&g, 0, &sizes, &dev_sr).unwrap();
        assert_eq!(
            find_entry(&p_sr, "fast_gqa256_share_prep").0,
            format!("tessera_gqa256_share{r}_prep")
        );
        assert_eq!(
            find_entry(&p_sr, "fast_gqa256_attend").0,
            format!("bf16xy_tessera_gqa256_attend_fp8_share{r}")
        );
        assert!(
            find_step(&p_sr, "fast_gqa256_attend")
                .kernel
                .needs()
                .mxfp8_tile
        );

        // 1M and 16M contexts lower on the shared path.
        for ctx in [1_048_576u64, 16_777_216u64] {
            let mut g_big = qsa_gqa256_graph(QsaSpec { ctx, ..base_spec });
            set_q_dtype(&mut g_big, DType::Bf16);
            let p_big =
                lower(&g_big, 0, &[(Seqs, 1), (Context, ctx), (Rows, 16)], &dev_sr).unwrap();
            assert_eq!(
                find_entry(&p_big, "fast_gqa256_share_prep").0,
                format!("tessera_gqa256_share{r}_prep")
            );
            assert_eq!(
                find_entry(&p_big, "fast_gqa256_attend").0,
                format!("bf16xy_tessera_gqa256_attend_fp8_share{r}")
            );
        }

        // Context past u32::MAX hits the u32 launch bound.
        let over = u32::MAX as u64 + 1;
        let mut g_over = ragged_gqa256_graph(1, over, 16, 16, 2, 64, false);
        set_q_dtype(&mut g_over, DType::Bf16);
        let p_over = lower(
            &g_over,
            0,
            &[(Seqs, 1), (Context, over), (Rows, 16)],
            &dev_sr,
        )
        .unwrap();
        assert!(!p_over.steps.iter().any(|s| matches!(
            s.kernel.name(),
            "fast_gqa256_attend" | "fast_gqa256_share_prep"
        )));

        // splits > 1 stays on today's path.
        let mut dev_sp = dev_sr.clone();
        dev_sp.knobs.parse("fast_gqa256_attend:splits=2").unwrap();
        let p_sp = lower(&g, 0, &sizes, &dev_sp).unwrap();
        assert_eq!(
            find_entry(&p_sp, "fast_gqa256_attend").0,
            "bf16x_tessera_gqa256_attend_fp8"
        );

        // Sinks stays on today's path.
        let mut g_sink = qsa_gqa256_graph(QsaSpec {
            with_sinks: true,
            ..base_spec
        });
        set_q_dtype(&mut g_sink, DType::Bf16);
        let p_sink = lower(&g_sink, 0, &sizes, &dev_sr).unwrap();
        assert_eq!(
            find_entry(&p_sink, "fast_gqa256_attend").0,
            "bf16xy_tessera_gqa256_attend_fp8"
        );

        // All 4 I/O variants get distinct entries and keys.
        let mut entries = Vec::new();
        let mut keys = Vec::new();
        for (q_dt, y_form, prefix) in [
            (DType::F32, F32_FORM, ""),
            (DType::Bf16, F32_FORM, "bf16x_"),
            (DType::F32, BF16_FORM, "bf16y_"),
            (DType::Bf16, BF16_FORM, "bf16xy_"),
        ] {
            let mut g_io = g.clone();
            set_q_dtype(&mut g_io, q_dt);
            let mut d = cuda_dev("sm_121", Compute::Bf16)
                .pinned(Pins::default().kept(FP8_FORM).outputs(y_form));
            d.knobs.parse("fast_gqa256_attend:splits=1").unwrap();
            d.knobs
                .parse(&format!("fast_gqa256_attend:share_mode={mode}"))
                .unwrap();
            let p = lower(&g_io, 0, &sizes, &d).unwrap();
            let (e, k) = find_entry(&p, "fast_gqa256_attend");
            assert_eq!(e, format!("{prefix}tessera_gqa256_attend_fp8_share{r}"));
            entries.push(e);
            keys.push(k.unwrap());
        }
        entries.sort_unstable();
        entries.dedup();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!((entries.len(), keys.len()), (4, 4));
    }
}

struct ShareRun<'a> {
    graph: &'a Graph,
    sizes: &'a [(DimName, u64)],
    settings: &'a Settings,
    kn: &'a Tensor,
}

impl ShareRun<'_> {
    fn run(
        &self,
        dev: &Device,
        reverse: bool,
        runs: &[&[Tensor]],
        want_entry: &str,
    ) -> Vec<Tensor> {
        let plan = lower(self.graph, 0, self.sizes, dev).unwrap();
        assert_eq!(find_entry(&plan, "fast_gqa256_attend").0, want_entry);
        let mut runner = open(plan, self.settings).unwrap();
        runner.load(0, self.kn.view()).unwrap();
        if reverse {
            reverse_pages(runner.as_mut()).unwrap();
        }
        let mut last = Vec::new();
        for feeds in runs {
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            last = runner.run(&views).unwrap();
        }
        last
    }
}

#[test]
fn gqa256_share_cases() {
    // Mixed slots, tails, remainder row, dense/paged16 via QSA.
    let (seqs, ctx, rows, budget) = (2usize, 130usize, 129usize, 64u32);
    let sizes = [
        (Seqs, seqs as u64),
        (Context, ctx as u64),
        (Rows, rows as u64),
    ];
    let g = qsa_gqa256_graph(QsaSpec::basic(
        seqs as u64,
        ctx as u64,
        rows as u64,
        16,
        budget,
    ));
    let (mut inputs, kn) = qsa_qkv_fp8(&g, &sizes, 1201);

    // Split slots at row 107. Row 128 is remainder.
    let split = 107usize;
    let mut slots = vec![0u32; rows];
    let mut positions = vec![0u32; rows];
    for r in 0..rows {
        if r < split {
            slots[r] = 0;
            positions[r] = r as u32;
        } else {
            slots[r] = 1;
            positions[r] = (r - split) as u32;
        }
    }
    // Directional block keys keep F32/FP8 picks identical.
    let mut iq_vals = vec![0.0f32; rows * (IDX_HEADS * IDX_DIM) as usize];
    for r in 0..rows {
        for h in 0..IDX_HEADS as usize {
            iq_vals[(r * IDX_HEADS as usize + h) * IDX_DIM as usize] = 1.0;
        }
    }
    inputs[3] = Tensor::f32(vec![rows, IDX_HEADS as usize, IDX_DIM as usize], iq_vals);
    let mut ik_vals = vec![0.0f32; rows * IDX_DIM as usize];
    for (r, &p) in positions.iter().enumerate() {
        let blk = (p / 4) as f32;
        ik_vals[r * IDX_DIM as usize] = 0.5 + 0.25 * blk;
        ik_vals[r * IDX_DIM as usize + 1] = 8.0 - 0.1 * blk;
    }
    inputs[4] = snap_fp8(Tensor::f32(vec![rows, IDX_DIM as usize], ik_vals));

    let feeds = pack_qsa_feeds(inputs, slots, positions);
    let want = run_kept(
        &g,
        std::slice::from_ref(&kn),
        &mut Store::default(),
        0,
        &feeds,
    )
    .unwrap();

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        for sr in [2usize, 4] {
            for (label, layout) in [("dense", kept::DENSE), ("paged16", &kept::PAGED16)] {
                let mut dev = share_dev(
                    &settings,
                    Pins::default().kept(FP8_FORM).outputs(BF16_FORM),
                    sr,
                );
                dev.kept = layout;
                let got = ctx_run.run(
                    &dev,
                    label == "paged16",
                    &[&feeds],
                    &format!("bf16y_tessera_gqa256_attend_fp8_share{sr}"),
                );
                assert_out(&format!("share{sr} {label}"), &got, &want, 3.5e-2);
            }
        }
    }
}

#[test]
fn gqa256_share_variants() {
    // gqa=12 + 4 I/O variants + RING + TIER_HOST.
    let (ctx, rows, heads, budget) = (128usize, 64usize, 24usize, 64u32);
    let g_ref = qsa_gqa256_graph(QsaSpec::basic(
        1,
        ctx as u64,
        rows as u64,
        heads as u64,
        budget,
    ));
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let (inputs, kn) = qsa_qkv_fp8(&g_ref, &sizes, 1303);
    let q_vals = inputs[0].floats().unwrap().to_vec();
    let (_, q_bf16) = x_pair_of(vec![rows, heads, 256], q_vals, true);
    let feeds = pack_qsa_feeds(inputs, vec![0u32; rows], (0..rows as u32).collect());
    let want = run_kept(
        &g_ref,
        std::slice::from_ref(&kn),
        &mut Store::default(),
        0,
        &feeds,
    )
    .unwrap();
    let expected = want[0].floats().unwrap();
    let views_f32: Vec<_> = feeds.iter().map(Tensor::view).collect();
    let mut views_bf16 = views_f32.clone();
    views_bf16[0] = q_bf16.view();

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        for sr in [2usize, 4] {
            for (q_dt, y_form, prefix) in [
                (DType::F32, F32_FORM, ""),
                (DType::Bf16, F32_FORM, "bf16x_"),
                (DType::F32, BF16_FORM, "bf16y_"),
                (DType::Bf16, BF16_FORM, "bf16xy_"),
            ] {
                let mut g = g_ref.clone();
                set_q_dtype(&mut g, q_dt);
                let pins = Pins::default().kept(FP8_FORM).outputs(y_form);
                let mut dev = share_dev(&settings, pins, sr);
                if prefix == "bf16xy_" {
                    dev.kept = kept::RING;
                }
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                assert_eq!(
                    find_entry(&plan, "fast_gqa256_attend").0,
                    format!("{prefix}tessera_gqa256_attend_fp8_share{sr}")
                );
                let views = if q_dt == DType::Bf16 {
                    &views_bf16
                } else {
                    &views_f32
                };
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, kn.view()).unwrap();
                let got = runner.run(views).unwrap()[0].view().to_f32().unwrap();
                assert_close(&format!("share{sr} io {prefix}"), &got, expected, 4.0e-2);
            }

            // Mixed TIER_HOST page 0 and VRAM page 1.
            let g_host = qsa_gqa256_graph(QsaSpec::basic(1, 32, 4, 16, 32));
            let h_sizes = [(Seqs, 1), (Context, 32), (Rows, 4)];
            let mut dev = share_dev(&settings, Pins::all(F32_FORM).kept(FP8_FORM), sr);
            dev.kept = &kept::PAGED16;
            dev.index_rows = Some((32, 32));
            let plan = lower(&g_host, 0, &h_sizes, &dev).unwrap();
            assert!(plan.index_table.is_some());
            let mut runner = open(plan.clone(), &settings).unwrap();
            runner.load(0, kn.view()).unwrap();
            if runner.open_host_kv(2, 16, Backed::Lead).unwrap() == HostPool::None {
                continue;
            }
            let upload_table =
                |r: &mut dyn tessera_run::Run, slot: tessera_lower::Slot, pages: &[u32]| {
                    let bytes: Vec<u8> = pages.iter().copied().flat_map(u32::to_le_bytes).collect();
                    r.held_mut().upload(slot, &bytes).unwrap();
                };
            let z4 = |h, val| Tensor::f32(vec![4, h, 256], vec![val; 4 * h * 256]);
            let iq4 = Tensor::f32(
                vec![4, IDX_HEADS as usize, IDX_DIM as usize],
                vec![1.0; 4 * (IDX_HEADS * IDX_DIM) as usize],
            );
            let ik4 = Tensor::f32(vec![4, IDX_DIM as usize], vec![2.0; 4 * IDX_DIM as usize]);
            upload_table(runner.as_mut(), plan.table.unwrap(), &[0, 1]);
            if let Some(idx_tbl) = plan.index_table {
                upload_table(runner.as_mut(), idx_tbl, &[0, 1]);
            }
            let f_p = pack_qsa_feeds(
                [
                    z4(16, 1.0),
                    z4(2, 4.0),
                    z4(2, 8.0),
                    iq4.clone(),
                    ik4.clone(),
                ],
                vec![0; 4],
                vec![0, 1, 2, 3],
            );
            let v_p: Vec<_> = f_p.iter().map(Tensor::view).collect();
            runner.run(&v_p).unwrap();

            // Move KV page 0 to host, keep index on VRAM.
            upload_table(runner.as_mut(), plan.table.unwrap(), &[HOST_BIT, 1]);
            let f_m = pack_qsa_feeds(
                [z4(16, 1.0), z4(2, 0.0), z4(2, 2.0), iq4, ik4],
                vec![0; 4],
                vec![16, 17, 18, 19],
            );
            let v_m: Vec<_> = f_m.iter().map(Tensor::view).collect();
            let got = runner.run(&v_m).unwrap();
            let out = got[0].floats().unwrap();
            let mut want_host = Vec::with_capacity(out.len());
            for r in 0..4usize {
                let val = 2.0 * ((r + 1) as f32) / ((17 + r) as f32);
                want_host.resize(want_host.len() + 16 * 256, val);
            }
            assert_close(&format!("share{sr} tier_host"), out, &want_host, 1.0e-2);
        }
    }
}

#[test]
fn gqa256_share_multiwin() {
    // Multi-window prep parity straddling 32,768 and 65,536 edges.
    let (ctx, rows, budget) = (70_000usize, 32usize, 64u32);
    let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
    let g = qsa_gqa256_graph(QsaSpec {
        emit_ids: true,
        ..QsaSpec::basic(1, ctx as u64, rows as u64, 16, budget)
    });
    let kn = Tensor::f32(vec![IDX_DIM as usize], vec![1.0f32; IDX_DIM as usize]);

    // Populate 8 4-key blocks straddling 32,768 and 65,536.
    let boundary_blks: [u32; 8] = [
        0,      // keys 0..4 (window 0)
        8_191,  // keys 32,764..32,768 (R=4 window 0)
        8_192,  // keys 32,768..32,772 (R=4 window 1)
        8_193,  // keys 32,772..32,776 (R=4 window 1)
        16_383, // keys 65,532..65,536 (R=2 window 0)
        16_384, // keys 65,536..65,540 (R=2 window 1)
        17_490, // keys 69,960..69,964 (R=2 window 1)
        17_491, // keys 69,964..69,968 (R=2 window 1)
    ];
    let mut pos0 = Vec::with_capacity(rows);
    for &b in &boundary_blks {
        for sub in 0..4u32 {
            pos0.push(b * 4 + sub);
        }
    }
    let mut noise = Noise(0x70_000);
    let mut draw_t = |i: usize| fill(&g, &g.entries[0].inputs[i].ty, &sizes, &mut noise).unwrap();
    let ik0 = Tensor::f32(
        vec![rows, IDX_DIM as usize],
        vec![4.0f32; rows * IDX_DIM as usize],
    );
    let iq0 = Tensor::f32(
        vec![rows, IDX_HEADS as usize, IDX_DIM as usize],
        vec![1.0f32; rows * (IDX_HEADS * IDX_DIM) as usize],
    );
    let f0 = pack_qsa_feeds(
        [
            draw_t(0),
            snap_fp8(draw_t(1)),
            snap_fp8(draw_t(2)),
            iq0,
            ik0,
        ],
        vec![0u32; rows],
        pos0,
    );

    // Query at 69,968..70,000 so all 8 blocks are causal.
    let pos1: Vec<u32> = (69_968u32..70_000u32).collect();
    let iq1 = Tensor::f32(
        vec![rows, IDX_HEADS as usize, IDX_DIM as usize],
        vec![1.0f32; rows * (IDX_HEADS * IDX_DIM) as usize],
    );
    let ik1 = Tensor::f32(
        vec![rows, IDX_DIM as usize],
        vec![0.1f32; rows * IDX_DIM as usize],
    );
    let f1 = pack_qsa_feeds(
        [
            draw_t(0),
            snap_fp8(draw_t(1)),
            snap_fp8(draw_t(2)),
            iq1,
            ik1,
        ],
        vec![0u32; rows],
        pos1,
    );

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        let ctx_run = ShareRun {
            graph: &g,
            sizes: &sizes,
            settings: &settings,
            kn: &kn,
        };
        for (label, layout) in [("dense", kept::DENSE), ("paged16", &kept::PAGED16)] {
            let rev = label == "paged16";
            let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);
            let mut base_dev = share_dev(&settings, pins.clone(), 0);
            base_dev
                .knobs
                .parse("fast_gqa256_attend:fp8_mma=0")
                .unwrap();
            base_dev.kept = layout;
            let want = ctx_run.run(
                &base_dev,
                rev,
                &[&f0, &f1],
                "bf16y_tessera_gqa256_attend_fp8",
            );
            let want_f32 = want[0].view().to_f32().unwrap();

            for sr in [2usize, 4] {
                let mut dev = share_dev(&settings, pins.clone(), sr);
                dev.kept = layout;
                let got = ctx_run.run(
                    &dev,
                    rev,
                    &[&f0, &f1],
                    &format!("bf16y_tessera_gqa256_attend_fp8_share{sr}"),
                );
                let picked = got[1].indices().unwrap();
                let ok = picked.iter().any(|id| (32_764..32_768).contains(id))
                    && picked.iter().any(|id| (32_768..32_772).contains(id))
                    && picked.iter().any(|id| (65_532..65_536).contains(id))
                    && picked.iter().any(|id| (65_536..65_540).contains(id));
                assert!(
                    ok,
                    "share{sr} {label}: expected picks across 32K and 64K edges"
                );
                assert_close(
                    &format!("multi_win share{sr} {label}"),
                    &got[0].view().to_f32().unwrap(),
                    &want_f32,
                    3.5e-2,
                );
            }
        }
    }
}

fn assert_unique_ids(ids: &[usize], rows: usize, picks: usize) {
    let mut seen = Vec::with_capacity(picks);
    for r in 0..rows {
        seen.clear();
        for &id in &ids[r * picks..(r + 1) * picks] {
            if id != u32::MAX as usize {
                seen.push(id);
            }
        }
        seen.sort_unstable();
        for pair in seen.windows(2) {
            assert_ne!(pair[0], pair[1], "duplicate key id {} in row {r}", pair[0]);
        }
    }
}

#[test]
#[ignore = "GPU benchmark"]
fn gqa256_share_bench() {
    let cases = [
        ("2K", 2048usize, 2048usize, 2048u32),
        ("8K", 8192usize, 2048usize, 2048u32),
        ("32K", 32768usize, 4096usize, 2048u32),
        ("1M", 1_048_576usize, 512usize, 2048u32),
    ];
    let configs: [(&str, &[&str], &str, Option<&str>); 4] = [
        (
            "base_fp8_mma0",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:fp8_mma=0",
            ],
            "bf16xy_tessera_gqa256_attend_fp8",
            None,
        ),
        (
            "base_fp8_mma1",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:fp8_mma=1",
            ],
            "bf16xy_tessera_gqa256_attend_fp8",
            None,
        ),
        (
            "share2",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:share_mode=1",
            ],
            "bf16xy_tessera_gqa256_attend_fp8_share2",
            Some("tessera_gqa256_share2_prep"),
        ),
        (
            "share4",
            &[
                "fast_gqa256_attend:splits=1",
                "fast_gqa256_attend:share_mode=2",
            ],
            "bf16xy_tessera_gqa256_attend_fp8_share4",
            Some("tessera_gqa256_share4_prep"),
        ),
    ];
    let kn = Tensor::f32(vec![IDX_DIM as usize], vec![1.0f32; IDX_DIM as usize]);

    for settings in cuda_runs() {
        if !has_fp8_mma(&settings) {
            continue;
        }
        let pins = Pins::default().kept(FP8_FORM).outputs(BF16_FORM);
        for (tag, ctx, rows, budget) in cases {
            let sizes = [(Seqs, 1), (Context, ctx as u64), (Rows, rows as u64)];
            let mut g = qsa_gqa256_graph(QsaSpec {
                emit_ids: true,
                ..QsaSpec::basic(1, ctx as u64, rows as u64, 16, budget)
            });
            set_q_dtype(&mut g, DType::Bf16);
            let past = ctx - rows;

            // Correlated group queries produce high-overlap unique QSA blocks.
            let mut noise = Noise(0xB34C_0000 ^ (ctx as u64));
            let mut iq_vals = vec![0.0f32; rows * (IDX_HEADS * IDX_DIM) as usize];
            let mut grp_vec = vec![0.0f32; (IDX_HEADS * IDX_DIM) as usize];
            for r in 0..rows {
                if r % 4 == 0 {
                    for v in &mut grp_vec {
                        *v = noise.draw();
                    }
                }
                let base = r * (IDX_HEADS * IDX_DIM) as usize;
                for (i, &gv) in grp_vec.iter().enumerate() {
                    iq_vals[base + i] = gv + 0.25 * noise.draw();
                }
            }
            let iq_t = Tensor::f32(vec![rows, IDX_HEADS as usize, IDX_DIM as usize], iq_vals);
            let ik_vals: Vec<f32> = (0..rows * IDX_DIM as usize)
                .map(|_| noise.draw() + 0.5)
                .collect();
            let ik_t = snap_fp8(Tensor::f32(vec![rows, IDX_DIM as usize], ik_vals));
            let q_bf16 = x_pair_of(vec![rows, 16, 256], vec![0.125f32; rows * 16 * 256], true).1;
            let k_t = Tensor::f32(vec![rows, 2, 256], vec![0.25f32; rows * 2 * 256]);
            let v_t = Tensor::f32(vec![rows, 2, 256], vec![0.5f32; rows * 2 * 256]);
            let slots = vec![0u32; rows];
            let positions: Vec<u32> = (past as u32..ctx as u32).collect();
            let feeds = pack_qsa_feeds(
                [
                    q_bf16.clone(),
                    k_t.clone(),
                    v_t.clone(),
                    iq_t.clone(),
                    ik_t.clone(),
                ],
                slots.clone(),
                positions,
            );
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();

            // Populate past 4-key blocks across the context.
            let seed_feeds = (past > 0).then(|| {
                let mut seed_pos = Vec::with_capacity(rows);
                let n_blks = rows / 4;
                let stride = (past / 4) / n_blks.max(1);
                for b in 0..n_blks {
                    let blk = b * stride;
                    for sub in 0..4 {
                        seed_pos.push((blk * 4 + sub) as u32);
                    }
                }
                let seed_ik = snap_fp8(Tensor::f32(
                    vec![rows, IDX_DIM as usize],
                    (0..rows * IDX_DIM as usize)
                        .map(|_| noise.draw() + 3.0)
                        .collect(),
                ));
                pack_qsa_feeds([q_bf16, k_t, v_t, iq_t, seed_ik], slots, seed_pos)
            });
            let seed_views: Option<Vec<_>> = seed_feeds
                .as_ref()
                .map(|f| f.iter().map(Tensor::view).collect());

            // Build all four runners once, asserting exact kernel entry names.
            let mut runners: Vec<(&str, &str, Box<dyn tessera_run::Run>, usize)> = Vec::new();
            for (label, knobs, want_attend, want_prep) in configs {
                let mut dev = Device::guess(&settings)
                    .pinned(pins.clone())
                    .with_compute(Compute::Bf16);
                dev.kept = &kept::PAGED16;
                for k in knobs {
                    dev.knobs.parse(k).unwrap();
                }
                let plan = lower(&g, 0, &sizes, &dev).unwrap();
                let (attend_entry, _) = find_entry(&plan, "fast_gqa256_attend");
                assert_eq!(attend_entry, want_attend, "{label}: wrong attend entry");
                if let Some(wp) = want_prep {
                    assert_eq!(
                        find_entry(&plan, "fast_gqa256_share_prep").0,
                        wp,
                        "{label}: wrong prep entry"
                    );
                } else {
                    assert!(
                        !plan
                            .steps
                            .iter()
                            .any(|s| s.kernel.name() == "fast_gqa256_share_prep"),
                        "{label}: unexpected prep step"
                    );
                }
                let fallbacks = plan
                    .steps
                    .iter()
                    .filter(|s| s.kernel.name().contains("fallback"))
                    .count();
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, kn.view()).unwrap();
                if let Some(sv) = &seed_views {
                    runner.run(sv).unwrap();
                }
                runners.push((label, attend_entry, runner, fallbacks));
            }
            for (i, (_, _, r, _)) in runners.iter_mut().enumerate() {
                for w in 0..3 {
                    let out = r.run(&views).unwrap();
                    if i == 0 && w == 0 {
                        let ids = out[1].indices().unwrap();
                        let picks = out[1].shape[1];
                        assert_unique_ids(&ids, rows, picks);
                    }
                }
            }
            let order = [0usize, 1, 2, 3, 3, 2, 1, 0];
            let mut totals = [0.0f64; 4];
            let mut prep_ms = [0.0f64; 4];
            let mut attn_ms = [0.0f64; 4];
            let iters = 10usize;
            for &idx in &order {
                let (_, _, r, _) = &mut runners[idx];
                r.profiling(true);
                for _ in 0..iters {
                    r.run(&views).unwrap();
                }
                let prof = r.take_profile().unwrap();
                for (name, sp) in &prof.spent {
                    let ms = sp.seconds * 1000.0 / (sp.count.max(1) as f64);
                    if name.contains("share_prep") {
                        prep_ms[idx] += ms;
                        totals[idx] += ms;
                    } else if name.contains("gqa256") {
                        attn_ms[idx] += ms;
                        totals[idx] += ms;
                    }
                }
            }
            let picks = (budget as usize) + 3;
            println!(
                "=== ABBA BENCH {tag} (rows={rows}, ctx={ctx}, picks={picks}, 2x{iters} iters, unique_ids=verified) ==="
            );
            for (idx, (label, entry, _, fallbacks)) in runners.iter().enumerate() {
                let tot = totals[idx] / 2.0;
                let pr = prep_ms[idx] / 2.0;
                let at = attn_ms[idx] / 2.0;
                println!(
                    "  {label:14}: total={tot:.3} ms (prep={pr:.3}, attend={at:.3}, fallbacks={fallbacks}, entry={entry})"
                );
            }
        }
    }
}
