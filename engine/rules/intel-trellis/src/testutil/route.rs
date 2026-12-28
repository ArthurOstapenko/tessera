//! Route simulation, plan-shape, source-marker and ocloc build checks.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The route source, straight from the crate.
pub const ROUTE: &str = include_str!("../route.kernel");
/// The prefill source, straight from the crate.
pub const PRE: &str = include_str!("../prefill.kernel");

const BCHUNK: usize = 256;
const THREADS: usize = 256;

/// One route launch's metadata and slot order.
#[derive(Debug, PartialEq, Eq)]
pub struct Group {
    /// `meta[0]` count, entries, then the order section.
    pub meta: Vec<u32>,
    /// The picked slots, bucket by bucket.
    pub order: Vec<u32>,
}

fn bucket(id: u32, count: usize, first: usize) -> usize {
    if (id as usize) < first || (id as usize) >= first + count {
        count
    } else {
        id as usize - first
    }
}

/// The shipped one-work-item kernel, transcribed.
fn reference(
    ids: &[u32],
    count: usize,
    first: usize,
    bm: usize,
    max_t: usize,
    pair: bool,
) -> Group {
    let stride = if pair { 4 } else { 3 };
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); count + 1];
    for (s, &id) in ids.iter().enumerate() {
        rows[bucket(id, count, first)].push(s as u32);
    }
    let mut entries: Vec<u32> = Vec::new();
    let mut order: Vec<u32> = Vec::new();
    for (b, slot) in rows.iter().enumerate() {
        let n = slot.len();
        let tiles = n.div_ceil(bm);
        if pair {
            for p in 0..tiles.div_ceil(2) {
                let off0 = p * 2 * bm;
                let nr0 = bm.min(n - off0);
                let nr1 = if off0 + bm < n {
                    bm.min(n - off0 - bm)
                } else {
                    0
                };
                entries.extend([
                    b as u32,
                    (order.len() + off0) as u32,
                    nr0 as u32,
                    nr1 as u32,
                ]);
            }
        } else {
            for p in 0..tiles {
                entries.extend([
                    b as u32,
                    (order.len() + p * bm) as u32,
                    bm.min(n - p * bm) as u32,
                ]);
            }
        }
        order.extend(slot);
    }
    let mut meta = vec![0u32; 1 + stride * max_t + ids.len()];
    meta[0] = (entries.len() / stride) as u32;
    meta[1..1 + entries.len()].copy_from_slice(&entries);
    meta[1 + stride * max_t..].copy_from_slice(&order);
    Group { meta, order }
}

/// Which lane publishes a sub-group's bucket count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Publish {
    /// `lane == 0u` publishes for its current bucket.
    Lane,
    /// The lowest lane of each bucket publishes.
    SgRank,
}

/// Reads the publish guard straight out of `route.kernel`.
fn publish_from_source() -> Publish {
    let at = ROUTE
        .find("sg_cnt[sg][k] = (ushort)sg_total;")
        .expect("the publish site");
    let head = &ROUTE[..at];
    let guard = head.rfind("if (in && ").expect("a publish guard");
    let cond = &head[guard + "if (in && ".len()..];
    if cond.starts_with("lane == 0u)") {
        Publish::Lane
    } else if cond.starts_with("sg_rank == 0u)") {
        Publish::SgRank
    } else {
        panic!(
            "unknown publish guard: {}",
            cond.lines().next().unwrap_or("")
        );
    }
}

fn publishes(publish: Publish, lane: usize, rank: usize) -> bool {
    match publish {
        Publish::Lane => lane == 0,
        Publish::SgRank => rank == 0,
    }
}

/// The work-group algorithm, transcribed, with live `sg_cnt` state.
fn parallel(
    ids: &[u32],
    count: usize,
    first: usize,
    bm: usize,
    max_t: usize,
    pair: bool,
    publish: Publish,
) -> Group {
    let stride = if pair { 4 } else { 3 };
    let mut meta = vec![0u32; 1 + stride * max_t + ids.len()];
    let order_off = 1 + stride * max_t;
    let nb_total = count + 1;
    // `sg_cnt[16][GROUP_BCHUNK]` lives across chunks and windows.
    let mut sg_cnt = [[0u16; BCHUNK]; 16];
    let mut ord_off = 0usize;
    let mut tile_off = 0usize;
    let mut t_total = 0usize;
    let tiles_of = |n: usize| n.div_ceil(bm);
    let entries_of = |n: usize| {
        let t = tiles_of(n);
        if pair { t.div_ceil(2) } else { t }
    };
    for b0 in (0..nb_total).step_by(BCHUNK) {
        let nb = BCHUNK.min(nb_total - b0);
        // Pass 1: histogram.
        let mut hist = [0usize; BCHUNK];
        for &id in ids {
            let b = bucket(id, count, first);
            if b >= b0 && b < b0 + nb {
                hist[b - b0] += 1;
            }
        }
        // Pass 2: inclusive prefix scans of rows, then of tiles.
        let mut ord_base = [0usize; BCHUNK];
        let mut tile_base = [0usize; BCHUNK];
        let mut ord_cursor = [0usize; BCHUNK];
        for i in 0..nb {
            ord_base[i] = hist[i];
            ord_cursor[i] = entries_of(hist[i]);
        }
        for i in 1..nb {
            ord_base[i] += ord_base[i - 1];
            ord_cursor[i] += ord_cursor[i - 1];
        }
        for i in 0..nb {
            let n = hist[i];
            ord_base[i] = ord_base[i] - n + ord_off;
            tile_base[i] = ord_cursor[i] - entries_of(n) + tile_off;
            ord_cursor[i] = ord_base[i];
        }
        // Bucket-ordered tile emission.
        for i in 0..nb {
            let b = b0 + i;
            let n = hist[i];
            let base = tile_base[i];
            let ord0 = ord_base[i];
            if pair {
                for p in 0..tiles_of(n).div_ceil(2) {
                    let off0 = p * 2 * bm;
                    let nr0 = bm.min(n - off0);
                    let nr1 = if off0 + bm < n {
                        bm.min(n - off0 - bm)
                    } else {
                        0
                    };
                    let at = 1 + 4 * (base + p);
                    meta[at] = b as u32;
                    meta[at + 1] = (ord0 + off0) as u32;
                    meta[at + 2] = nr0 as u32;
                    meta[at + 3] = nr1 as u32;
                }
            } else {
                for p in 0..tiles_of(n) {
                    let at = 1 + 3 * (base + p);
                    meta[at] = b as u32;
                    meta[at + 1] = (ord0 + p * bm) as u32;
                    meta[at + 2] = bm.min(n - p * bm) as u32;
                }
            }
        }
        // Pass 3: 256-row chunks, sub-group ranks, ascending slot order.
        for chunk in (0..ids.len()).step_by(THREADS) {
            let mut key = [[BCHUNK; 16]; 16];
            let mut inside = [[false; 16]; 16];
            for (sg, krow) in key.iter_mut().enumerate() {
                for (lane, k) in krow.iter_mut().enumerate() {
                    let s = chunk + sg * 16 + lane;
                    if s < ids.len() {
                        let b = bucket(ids[s], count, first);
                        if b >= b0 && b < b0 + nb {
                            inside[sg][lane] = true;
                            *k = b - b0;
                        }
                    }
                }
            }
            // `sg_total` and `sg_rank` from the 16-lane shuffle.
            let mut total = [[0usize; 16]; 16];
            let mut rank = [[0usize; 16]; 16];
            for (sg, krow) in key.iter().enumerate() {
                for (lane, &k) in krow.iter().enumerate() {
                    total[sg][lane] = krow.iter().filter(|&&o| o == k).count();
                    rank[sg][lane] = krow[..lane].iter().filter(|&&o| o == k).count();
                }
            }
            // Publish this chunk's bucket counts, then scatter.
            for (sg, krow) in key.iter().enumerate() {
                for (lane, &k) in krow.iter().enumerate() {
                    if inside[sg][lane] && publishes(publish, lane, rank[sg][lane]) {
                        sg_cnt[sg][k] = total[sg][lane] as u16;
                    }
                }
            }
            for (sg, krow) in key.iter().enumerate() {
                for (lane, &k) in krow.iter().enumerate() {
                    if inside[sg][lane] {
                        let before: usize = sg_cnt[..sg].iter().map(|row| row[k] as usize).sum();
                        let at = order_off + ord_cursor[k] + before + rank[sg][lane];
                        if at < meta.len() {
                            meta[at] = (chunk + sg * 16 + lane) as u32;
                        }
                    }
                }
            }
            for (sg, krow) in key.iter().enumerate() {
                for (lane, &k) in krow.iter().enumerate() {
                    if inside[sg][lane] && publishes(publish, lane, rank[sg][lane]) {
                        ord_cursor[k] += total[sg][lane];
                        sg_cnt[sg][k] = 0;
                    }
                }
            }
        }
        // Carry the window's totals forward.
        let n_last = hist[nb - 1];
        t_total = tile_base[nb - 1] + entries_of(n_last);
        ord_off = ord_base[nb - 1] + n_last;
        tile_off = t_total;
    }
    meta[0] = t_total as u32;
    let order = meta[order_off..].to_vec();
    Group { meta, order }
}

/// Row bound the plan reserves for one group.
fn max_tiles(total_rows: usize, count: usize, bm: usize) -> usize {
    (total_rows / bm + count + 1).min(total_rows.max(1))
}

/// Same-expert tile pairs: two 64-row tiles per entry.
fn max_pairs(total_rows: usize, count: usize) -> usize {
    total_rows.div_ceil(128) + count + 1
}

/// Deterministic ids on this rank and another.
fn ids_for(total_rows: usize, count: usize, first: usize, seed: u64) -> Vec<u32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(total_rows);
    for _ in 0..total_rows {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let draw = (state >> 33) as usize;
        let id = match draw % 16 {
            // Rows the rank does not own.
            0 | 1 => first + count + (draw % 7),
            2 => draw % 5,
            // The rest spread over this rank's experts.
            _ => first + draw % count,
        };
        out.push(id as u32);
    }
    out
}

/// Checks the route source keeps its parallel markers.
pub fn route_source_parallel() {
    for marker in [
        "kernel void INTEL_TRELLIS_PTR_GROUP(",
        "#define GROUP_THREADS 256u",
        "#define GROUP_BCHUNK 256u",
        "reqd_work_group_size(GROUP_THREADS, 1, 1)",
        "intel_reqd_sub_group_size(16)",
        "local uint hist[GROUP_BCHUNK];",
        "local uint ord_base[GROUP_BCHUNK];",
        "local uint tile_base[GROUP_BCHUNK];",
        "local uint ord_cursor[GROUP_BCHUNK];",
        "local ushort sg_cnt[16][GROUP_BCHUNK];",
        "atomic_inc(&hist[b - b0])",
        "atomic_add(&ord_cursor[k], sg_total)",
        "sub_group_shuffle(k, l)",
        "#define PRE_PAIR",
    ] {
        assert!(ROUTE.contains(marker), "route.kernel lost `{marker}`");
    }
    // The exhausted-bucket predicate stays verbatim.
    assert!(ROUTE.contains("if (ids[s] < first || ids[s] >= first + count)"));
    assert!(!ROUTE.contains("__shfl"));
    assert!(!ROUTE.contains("hip"));
    // No serial-only guard: every work-item participates.
    assert!(!ROUTE.contains("get_local_id(0) != 0u"));
    // The publish guard is per sub-group rank, not lane zero.
    assert!(!ROUTE.contains("if (in && lane == 0u)"));
    assert!(ROUTE.contains("if (in && sg_rank == 0u)"));
}

/// Checks the work-group route against the serial reference.
pub fn route_meta_serial() {
    let publish = publish_from_source();
    let mut lane_diverged = false;
    for &total_rows in &[8usize, 255, 256, 8192] {
        for &count in &[72usize, 288] {
            for pair in [false, true] {
                let ids = ids_for(total_rows, count, 0, (total_rows + count) as u64);
                let max_t = if pair {
                    max_pairs(total_rows, count)
                } else {
                    max_tiles(total_rows, count, 64)
                };
                let want = reference(&ids, count, 0, 64, max_t, pair);
                let got = parallel(&ids, count, 0, 64, max_t, pair, publish);
                let tag = format!("rows={total_rows} count={count} pair={pair}");
                assert_eq!(got.meta, want.meta, "{tag}: meta");
                assert_eq!(got.order, want.order, "{tag}: order");
                // Every bucket's slots ascend, and the entry count fits.
                assert!(
                    got.meta[0] as usize <= max_t,
                    "{tag}: {} entries over max_t={max_t}",
                    got.meta[0]
                );
                let stride = if pair { 4 } else { 3 };
                let mut seen = 0usize;
                for e in 0..got.meta[0] as usize {
                    let at = 1 + stride * e;
                    seen += got.meta[at + 2] as usize;
                    if pair {
                        seen += got.meta[at + 3] as usize;
                    }
                }
                assert_eq!(seen, total_rows, "{tag}: tile rows");
                // The `lane == 0u` guard cannot publish mixed buckets.
                let wrong = parallel(&ids, count, 0, 64, max_t, pair, Publish::Lane);
                lane_diverged |= wrong.meta != want.meta;
            }
        }
    }
    assert!(
        lane_diverged,
        "the lane guard must alias mixed-bucket sub-groups"
    );
}

/// Checks every bucket keeps its slots in ascending order.
pub fn route_order_stable() {
    let (total_rows, count) = (8192usize, 288usize);
    let ids = ids_for(total_rows, count, 0, 7);
    let group = parallel(
        &ids,
        count,
        0,
        64,
        max_tiles(total_rows, count, 64),
        false,
        publish_from_source(),
    );
    for b in 0..=count {
        let slots: Vec<u32> = group
            .order
            .iter()
            .copied()
            .filter(|&s| bucket(ids[s as usize], count, 0) == b)
            .collect();
        let mut sorted = slots.clone();
        sorted.sort_unstable();
        assert_eq!(slots, sorted, "bucket {b} lost its ascending order");
    }
}

/// Compiles the route source with `ocloc`.
fn ocloc_route(pair: u32) -> Option<(String, PathBuf, PathBuf)> {
    let dir = tessera_testkit::scratch(&format!("tessera-route-{pair}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let file = dir.join("kernel.cl");
    std::fs::write(&file, format!("#define PRE_PAIR {pair}\n{ROUTE}")).ok()?;
    let out = dir.join("out");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).ok()?;
    let run = Command::new("ocloc")
        .arg("compile")
        .arg("-file")
        .arg(&file)
        .arg("-device")
        .arg("0xe223")
        .arg("-out_dir")
        .arg(&out)
        .arg("-options")
        .arg("-cl-std=CL2.0")
        .output();
    let Ok(run) = run else {
        return None;
    };
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        !log.contains("Build failed"),
        "pair={pair}: ocloc failed:\n{log}"
    );
    for line in log.lines() {
        assert!(
            !line.contains("warning:") && !line.contains("error:"),
            "pair={pair}: ocloc diagnostic:\n{log}"
        );
    }
    assert!(
        log.contains("Build succeeded"),
        "pair={pair}: no build:\n{log}"
    );
    let bin = std::fs::read_dir(&out)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))?;
    Some((log, bin, dir))
}

/// One `field: value` of the kernel's `.ze_info` record.
pub(crate) fn ze_field(text: &str, field: &str) -> Option<u32> {
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{field}:")))?;
    let value = line.split_once(':')?.1.trim();
    let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Compiles the route and checks the binary fits without spills.
pub fn route_build_fits() {
    for pair in [0u32, 1] {
        let Some((_, bin, dir)) = ocloc_route(pair) else {
            return;
        };
        let read = Command::new("readelf")
            .arg("-p")
            .arg(".ze_info")
            .arg(&bin)
            .output()
            .expect("readelf");
        assert!(read.status.success(), "readelf failed on {}", bin.display());
        let text = String::from_utf8_lossy(&read.stdout);
        assert!(
            text.contains("name:            intel_ptr_group"),
            "pair={pair}: no intel_ptr_group record"
        );
        assert_eq!(
            ze_field(&text, "slm_size"),
            Some(12288),
            "pair={pair}: route must stage 12,288 B"
        );
        let grf = ze_field(&text, "grf_count").expect("grf_count");
        assert!(grf <= 128, "pair={pair}: grf_count={grf}");

        // Disassemble and check the register file never spills.
        let dump = dir.join("dump");
        let _ = std::fs::remove_dir_all(&dump);
        let dis = Command::new("ocloc")
            .arg("disasm")
            .arg("-file")
            .arg(&bin)
            .arg("-dump")
            .arg(&dump)
            .output()
            .expect("ocloc disasm");
        assert!(dis.status.success(), "pair={pair}: disasm failed");
        let asm = std::fs::read_dir(&dump)
            .expect("dump dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.contains("ptr_group") && n.ends_with(".asm"))
            })
            .expect("route asm");
        let text = std::fs::read_to_string(&asm).expect("asm text");
        assert!(
            !text.to_lowercase().contains("scratch"),
            "pair={pair}: route spills to scratch:\n{}",
            asm.display()
        );
        assert!(!text.contains("call"), "pair={pair}: route calls a helper");
        assert!(
            text.matches("barrier").count() > 1,
            "pair={pair}: route lost its barriers"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Checks the route step launches one 256-thread group.
pub fn check_route_launch(plan: &tessera_lower::Plan) {
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "intel_ptr_group")
        .expect("a route step");
    let launches = step.launches();
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].shape, tessera_lower::Shape::grid((1, 1), 256));
    let load = step.kernel.load(0).expect("a load");
    assert_eq!(load.threads, 256);
    assert_eq!(load.group, 256);
    assert_eq!(load.group_bytes, 12288.0);
    // One 256-row trip per group.
    let total_rows = step.kernel.sizes()[0];
    assert_eq!(load.trips, total_rows.div_ceil(256) as f64);
}

/// Checks the prefill source keeps its mix and narrow unlocks.
pub fn prefill_source_mix() {
    for marker in [
        "#define PRE_MIX",
        "#define PRE_TE4M3_FAST_F16",
        "#define WT_MAX_K2 8u",
        "#define INTEL_TRELLIS_PTR_PREP1 intel_ptr_prep1",
        "#define PTR_OTHER_BF16 (1u << 29u)",
        "static inline float pre_te4m3_fast_f16(uint h)",
        "#if PRE_MIX",
        "if (!(ek == TRELLIS_K2 || ek == 4u || ek == 6u || ek == 8u)) return;",
        // Both weight passes stop inside the block they load.
        "uint lo = ek < 4u ? ek : 4u;",
        "uint hi = ek > 4u ? ((ek - 4u) < 4u ? (ek - 4u) : 4u) : 0u;",
        // B0: publish block 0 weights before the first tile stages.
        "// B0: publish block 0 weights before the first tile stages.",
        "// B1: A/B for K 0..63 off this block's weight window.",
        "// B4: closes every read of sa, sb and wt.",
        "bool uses_extra = post_op == 1u",
        "tstoref(out, (ulong)row_id * n",
        // The single-slot prep hands `x` in for unturned scales.
        "global const float *sup = turned != 0u ? su + (ulong)e * k : su;",
        // The unturned epilogue scales by the broadcast vector.
        "bool ex_bf = (post & PTR_OTHER_BF16) != 0u;",
        "if (post_op == 1u) v *= tloadf(extra, (ulong)col, ex_bf);",
    ] {
        assert!(PRE.contains(marker), "prefill.kernel lost `{marker}`");
    }
    // Book 4 narrows through the local fast path, not tweight_fast.
    assert!(PRE.contains("#if TRELLIS_BOOK == 4"));
    assert!(!PRE.contains("tweight_fast("));
    // The dead narrowing helper and its book macro are gone.
    assert!(!PRE.contains("narrow_f32"));
    assert!(!PRE.contains("#define BOOK_PMUL1X"));
    // `PRE_PAIR` 0 reads three-word tiles: bucket, offset, rows.
    assert!(PRE.contains("uint b = tiles[3u * t];"));
    assert!(PRE.contains("uint off = tiles[3u * t + 1u];"));
    assert!(PRE.contains("uint nr = tiles[3u * t + 2u];"));
    // The initial weight publish is fenced before any tile reads.
    let b0 = PRE.find("blk_store_k2(nw, tid, ek, wt);").expect("publish");
    let fence = PRE[b0..]
        .find("barrier(CLK_LOCAL_MEM_FENCE);")
        .expect("fence");
    assert!(fence < 200, "B0 barrier missing after the first publish");
    // Both prep entries exist, and prep1 takes eleven args.
    for entry in ["INTEL_TRELLIS_PTR_PREP", "INTEL_TRELLIS_PTR_PREP1"] {
        assert!(PRE.contains(&format!("#define {entry} ")));
        assert!(PRE.contains(&format!("kernel void {entry}(")));
    }
    let prep1 = PRE
        .find("kernel void INTEL_TRELLIS_PTR_PREP1(")
        .expect("prep1");
    let head = &PRE[prep1..];
    let body = &head[..head.find('{').expect("prep1 body")];
    assert_eq!(body.matches(',').count(), 10, "prep1 must take eleven args");
}

/// Whether the Intel offline compiler is present.
pub fn ocloc_ready() -> bool {
    Command::new("ocloc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Compiles one source and checks registers plus scratch spills.
pub fn ocloc_check(dir: &Path, tag: &str, src: &str) {
    std::fs::create_dir_all(dir).expect("out dir");
    let cl = dir.join("pre.cl");
    std::fs::write(&cl, src).expect("write kernel");
    let comp = Command::new("ocloc")
        .args(["compile", "-file"])
        .arg(&cl)
        .args(["-device", "0xe223", "-options", "-cl-std=CL2.0", "-out_dir"])
        .arg(dir)
        .output()
        .expect("ocloc compile");
    let clog =
        String::from_utf8_lossy(&comp.stdout).to_string() + &String::from_utf8_lossy(&comp.stderr);
    assert!(comp.status.success(), "{tag}: ocloc failed: {clog}");
    let bin = std::fs::read_dir(dir)
        .expect("out dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "bin"))
        .expect(".bin output");
    let dis = Command::new("ocloc")
        .args(["disasm", "-file"])
        .arg(&bin)
        .args(["-device", "0xe223", "-dump"])
        .arg(dir)
        .output()
        .expect("ocloc disasm");
    assert!(dis.status.success(), "{tag}: disasm failed");
    let info = std::fs::read_to_string(dir.join(".ze_info")).expect(".ze_info");
    let grf = info
        .lines()
        .find_map(|l| l.split("grf_count:").nth(1)?.trim().parse::<u32>().ok())
        .expect("grf_count");
    assert!(grf <= 128, "{tag}: grf_count {grf} > 128");
    for line in info.lines() {
        if let Some(v) = line
            .split("slm_size:")
            .nth(1)
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            assert!(v <= 32768, "{tag}: slm_size {v} > 32768");
        }
    }
    assert!(!info.contains("spill_size"), "{tag}: spill in .ze_info");
    let asm = std::fs::read_dir(dir)
        .expect("out")
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "asm"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!asm.contains("scratch"), "{tag}: spilled to scratch");
}
