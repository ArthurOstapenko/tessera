//! Plan and offline ocloc gates for Intel Xe2 listed_split.

use std::path::Path;
use std::process::Command;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::kept;
use tessera_lower::{Device, Pins, Plan, Platform, Shape, lower};
use tessera_trace::Model;

use crate::{LISTED_KILL, LISTED_WIDTH, MERGE_SLM, MERGE_THREADS, split_slm};

const SCALE: f32 = 0.0625;

fn make_graph(dims: [u64; 6], listed: bool, sinks: bool, out_f32: bool) -> Graph {
    let [seqs, rows, context, heads, kv_heads, picks] = dims;
    let m = Model::new(vec![
        Dim::bounded(Context, context),
        Dim::bounded(Rows, rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, LISTED_WIDTH as u64),
        Dim::fixed(Picks, picks),
    ]);
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::Bf16);
    let p = |role, ty| Port { role, ty };
    let [q_in, k_in, v_in, slots, positions, ids] = m.entry(
        EntryKind::Step,
        [
            p(
                Role::Tokens,
                TensorType::new([Rows, Heads, HeadDim], DType::Bf16),
            ),
            p(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], DType::Bf16),
            ),
            p(
                Role::Tokens,
                TensorType::new([Rows, KvHeads, HeadDim], DType::Bf16),
            ),
            p(Role::Slots, TensorType::new([Rows], DType::U32)),
            p(Role::Positions, TensorType::new([Rows], DType::U32)),
            p(Role::Picks, TensorType::new([Rows, Picks], DType::U32)),
        ],
    );
    let (k_kept, v_kept) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let by = [&slots, &positions];
    let (k, v) = (k_in.append(&k_kept, by), v_in.append(&v_kept, by));
    let keys = listed.then_some(&ids);
    let out = if sinks {
        let sk = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::Bf16),
        );
        m.attend_rows_sinks(Mask::Causal, SCALE, [&q_in, &k, &v], by, keys, &sk)
    } else {
        m.attend_rows(Mask::Causal, SCALE, [&q_in, &k, &v], by, keys)
    };
    let out = if out_f32 { out.cast(DType::F32) } else { out };
    m.finish([(Role::Logits, &out)])
}

fn intel_dev(arch: &str, backend: &str, paged: bool, out_f32: bool, knob: &str) -> Device {
    let mut plat = Platform::preset("intel", "0xe223").expect("0xe223 preset");
    plat.backend = backend.into();
    plat.arch = arch.into();
    let out_form = if out_f32 { F32_FORM } else { BF16_FORM };
    let pins = Pins {
        weights: BF16_FORM,
        activations: BF16_FORM,
        kept: BF16_FORM,
        outputs: out_form,
        ..Pins::all(BF16_FORM)
    };
    let mut dev = Device::default().on(plat).pinned(pins);
    dev.kept = if paged {
        tessera_lower::kept::named("paged").expect("paged layout")
    } else {
        kept::DENSE
    };
    if !knob.is_empty() {
        dev.knobs.parse(knob).unwrap();
    }
    dev
}

fn step_names(plan: &Plan) -> Vec<(String, String, String)> {
    plan.steps
        .iter()
        .map(|s| {
            (
                s.rule.to_string(),
                s.kernel.name().to_string(),
                s.kernel.entry().to_string(),
            )
        })
        .collect()
}

fn has_kernel(plan: &Plan, name: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == name)
}

/// Checks 0xe223 selection, knobs, fallback, and kill switch.
#[allow(clippy::disallowed_methods)]
pub fn listed_plan_gate() {
    let g = make_graph([16, 32, 2048, 24, 2, 2051], true, false, false);
    let b70 = intel_dev("0xe223", "intel", true, false, "");

    for m in [1u64, 2, 4, 8, 16] {
        let plan = lower(&g, 0, &[(Seqs, 16), (Rows, m), (Context, 2048)], &b70).unwrap();
        let split = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_listed_split")
            .unwrap_or_else(|| panic!("m={m}: {:?}", step_names(&plan)));
        let merge = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_listed_merge")
            .unwrap_or_else(|| panic!("m={m}: {:?}", step_names(&plan)));
        assert_eq!(&*split.kernel.entry(), "intel_listed_split_paged_256");
        assert_eq!(&*merge.kernel.entry(), "intel_listed_merge_bf16");
        assert_eq!(split.kernel.needs().group_bytes, split_slm(8));
        assert_eq!(split.kernel.needs().group_threads, 128);
        assert_eq!(
            split.launches()[0].shape,
            Shape::grid((24 * m as usize * 8, 1), 128)
        );
        assert_eq!(merge.kernel.needs().group_bytes, MERGE_SLM);
        assert_eq!(merge.kernel.needs().group_threads, MERGE_THREADS);
        assert_eq!(
            merge.launches()[0].shape,
            Shape::grid((24 * m as usize, 1), MERGE_THREADS)
        );
    }

    // Batch-1 MTP shapes (`rows > seqs`) still choose intel_listed_split.
    for m in [1u64, 4, 8, 16] {
        let g1 = make_graph([1, 32, 2048, 24, 2, 2051], true, false, false);
        let plan = lower(&g1, 0, &[(Seqs, 1), (Rows, m), (Context, 2048)], &b70).unwrap();
        assert!(has_kernel(&plan, "intel_listed_split"), "seqs=1 m={m}");
    }

    // Dense layout and f32 output select their entries.
    let dense_dev = intel_dev("0xe223", "intel", false, false, "");
    let dense = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &dense_dev).unwrap();
    let dsplit = dense
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_listed_split")
        .unwrap();
    assert_eq!(&*dsplit.kernel.entry(), "intel_listed_split_dense_256");

    let f32_dev = intel_dev("0xe223", "intel", true, true, "");
    let f32_plan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &f32_dev).unwrap();
    let fmerge = f32_plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_listed_merge")
        .unwrap();
    assert_eq!(&*fmerge.kernel.entry(), "intel_listed_merge_f32");

    // Non-listed decode and sinked decode also select intel_listed_split.
    let unpicked = make_graph([4, 32, 2048, 24, 2, 2051], false, false, false);
    let uplan = lower(&unpicked, 0, &[(Seqs, 4), (Rows, 4), (Context, 2048)], &b70).unwrap();
    assert!(has_kernel(&uplan, "intel_listed_split"), "unpicked");

    let sinked = make_graph([4, 32, 2048, 24, 2, 2051], true, true, false);
    let splan = lower(&sinked, 0, &[(Seqs, 4), (Rows, 4), (Context, 2048)], &b70).unwrap();
    assert!(has_kernel(&splan, "intel_listed_split"), "sinked");
    assert!(has_kernel(&splan, "intel_listed_merge"), "sinked merge");

    // Knob overrides adjust warps and splits.
    let mut custom = intel_dev("0xe223", "intel", true, false, "intel_listed_split:warps=4");
    custom.knobs.parse("intel_listed_split:splits=16").unwrap();
    let cplan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &custom).unwrap();
    let csplit = cplan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_listed_split")
        .unwrap();
    assert_eq!(&*csplit.kernel.entry(), "intel_listed_split_paged_256_w4");
    assert_eq!(csplit.kernel.needs().group_bytes, split_slm(4));
    assert_eq!(
        csplit.launches()[0].shape,
        Shape::grid((24 * 4 * 16, 1), 64)
    );

    // Row cap and min_keys gate out-of-range shapes.
    let big_rows = lower(&g, 0, &[(Seqs, 16), (Rows, 32), (Context, 2048)], &b70).unwrap();
    assert!(!has_kernel(&big_rows, "intel_listed_split"), "rows=32");
    let small_keys = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 128)], &b70).unwrap();
    assert!(!has_kernel(&small_keys, "intel_listed_split"), "keys=128");

    // Knob off restores generic listed attention cleanly.
    let off_dev = intel_dev(
        "0xe223",
        "intel",
        true,
        false,
        "intel_listed_split:on=0,chip=0xe223",
    );
    let off_plan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &off_dev).unwrap();
    assert!(!has_kernel(&off_plan, "intel_listed_split"));
    assert!(has_kernel(&off_plan, "listed_attend"));

    // Kill switch "1" falls back, "0" keeps fast path.

    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var(LISTED_KILL, "1") };
    let killed_plan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &b70).unwrap();
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::set_var(LISTED_KILL, "0") };
    let zero_plan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &b70).unwrap();
    // SAFETY: nextest isolates each test in its own process.
    unsafe { std::env::remove_var(LISTED_KILL) };
    assert!(!has_kernel(&killed_plan, "intel_listed_split"));
    assert!(has_kernel(&killed_plan, "listed_attend"));
    assert_eq!(step_names(&killed_plan), step_names(&off_plan));
    assert!(has_kernel(&zero_plan, "intel_listed_split"));

    // Non-0xe223 Intel and other backends decline intel_listed_split.
    for (be, arch) in [
        ("intel", "0xe20b"),
        ("cuda", "sm_120"),
        ("rocm", "gfx1151"),
        ("metal", "apple9"),
    ] {
        let other = intel_dev(arch, be, true, false, "");
        let plan = lower(&g, 0, &[(Seqs, 16), (Rows, 4), (Context, 2048)], &other).unwrap();
        assert!(!has_kernel(&plan, "intel_listed_split"), "{be}/{arch}");
    }
}

fn check_ocloc(name: &str, prefix: &str, entry: &str, want_slm: u32) -> bool {
    if Command::new("ocloc").arg("--version").output().is_err() {
        return false;
    }
    let dir = Path::new("/tmp").join(format!("tessera-ils-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let cl = dir.join("kernel.cl");
    let src = format!("{prefix}{}", include_str!("../listed_split.kernel"));
    std::fs::write(&cl, src).unwrap();

    let run = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&cl)
        .args(["-device", "0xe223", "-options", "-cl-std=CL2.0", "-out_dir"])
        .arg(&out_dir)
        .output()
        .unwrap();
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(run.status.success(), "{name}: ocloc failed:\n{log}");
    for line in log.lines() {
        let benign = line.contains("RetryManager");
        assert!(
            benign || (!line.contains("warning:") && !line.contains("error:")),
            "{name}: ocloc diagnostic:\n{log}"
        );
    }
    let bin = std::fs::read_dir(&out_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
        .unwrap_or_else(|| panic!("{name}: missing device binary"));
    let ze = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output()
        .unwrap();
    let info = String::from_utf8_lossy(&ze.stdout).replace("\\n", "\n");
    let field = |key: &str| -> u32 {
        let mut hit = false;
        for line in info.lines().map(str::trim) {
            if let Some(rest) = line.strip_prefix("- name:") {
                hit = rest.trim() == entry;
            } else if hit && let Some(v) = line.strip_prefix(&format!("{key}:")) {
                return v.trim().parse().unwrap_or(0);
            }
        }
        0
    };
    let grf = field("grf_count");
    let simd = field("simd_size");
    let slm = field("slm_size");
    assert!((1..=128).contains(&grf), "{name}: grf_count={grf}");
    assert_eq!(simd, 16, "{name}: simd_size={simd}");
    assert_eq!(slm, want_slm, "{name}: slm_size={slm}");
    for key in [
        "spill_size",
        "spill_mem_size",
        "private_mem_size",
        "scratch_size",
        "scratch_mem_size",
    ] {
        assert_eq!(field(key), 0, "{name}: {key} non-zero");
    }
    eprintln!("{name}: grf={grf} simd={simd} slm={slm} spill=0 scratch=0");
    let _ = std::fs::remove_dir_all(&dir);
    true
}

/// Offline 0xe223 compile gate for split and merge kernels.
pub fn listed_compile_gate() {
    let cases = [
        (
            "split_paged_w8",
            "#define ILS_BUILD_SPLIT 1\n#define ILS_WARPS 8u\n#define ILS_PAGED 1u\n#define ILS_ENTRY intel_listed_split_paged_256\n",
            "intel_listed_split_paged_256",
            split_slm(8) as u32,
        ),
        (
            "split_dense_w8",
            "#define ILS_BUILD_SPLIT 1\n#define ILS_WARPS 8u\n#define ILS_PAGED 0u\n#define ILS_ENTRY intel_listed_split_dense_256\n",
            "intel_listed_split_dense_256",
            split_slm(8) as u32,
        ),
        (
            "split_paged_w4",
            "#define ILS_BUILD_SPLIT 1\n#define ILS_WARPS 4u\n#define ILS_PAGED 1u\n#define ILS_ENTRY intel_listed_split_paged_256_w4\n",
            "intel_listed_split_paged_256_w4",
            split_slm(4) as u32,
        ),
        (
            "merge_bf16",
            "#define ILS_BUILD_MERGE 1\n#define ILM_OBF 1u\n#define ILM_ENTRY intel_listed_merge_bf16\n",
            "intel_listed_merge_bf16",
            MERGE_SLM as u32,
        ),
        (
            "merge_f32",
            "#define ILS_BUILD_MERGE 1\n#define ILM_OBF 0u\n#define ILM_ENTRY intel_listed_merge_f32\n",
            "intel_listed_merge_f32",
            MERGE_SLM as u32,
        ),
    ];
    for (name, prefix, entry, slm) in cases {
        if !check_ocloc(name, prefix, entry, slm) {
            return;
        }
    }
}
