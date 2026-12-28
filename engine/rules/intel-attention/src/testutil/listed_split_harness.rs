//! Host CPU parity harness for Intel Xe2 listed_split kernels.

use super::fibers::FIBER_C;
use std::path::Path;
use std::process::Command;
use tessera_testkit::FIBER_C_HEAD;

/// Kernel variant compiled by the host harness.
#[derive(Clone, Copy, Debug)]
pub struct ListedVariant {
    pub warps: usize,
    pub paged: bool,
    pub out_bf16: bool,
}

/// One host parity scenario.
#[derive(Clone, Copy, Debug)]
pub struct ListedCase {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub keys: usize,
    pub picks: usize,
    pub seqs: usize,
    pub splits: usize,
    pub page: usize,
    pub ragged: bool,
    pub from_list: bool,
    pub sink_mode: usize,
    pub edge_mode: usize,
    pub seed: u32,
}

/// Numerical parity summary for one case.
#[derive(Clone, Copy, Debug)]
pub struct ListedStats {
    pub max_abs: f64,
    pub rowinv_diff: u64,
    pub nan_mismatch: u64,
    pub checked: u64,
}

const SHIM_C: &str = r#"
#include <float.h>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint64_t ulong;
typedef struct { uint s0, s1, s2, s3, s4, s5, s6, s7; } uint8;

static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
#define fma(a, b, c) fmaf((a), (b), (c))
#define fmax(a, b) fmaxf((a), (b))
#define exp(x) expf(x)
#define clamp(x, lo, hi) fminf(fmaxf((x), (lo)), (hi))
#define global
#define local
#define kernel
#define reqd_work_group_size(x, y, z)
#define intel_reqd_sub_group_size(n)
#define CLK_LOCAL_MEM_FENCE 0

#define sub_group_reduce_add sub_group_reduce_add_f

static uint8 intel_sub_group_block_read8(const uint *p) {
    uint l = g_tid & 15u;
    uint8 r = {
        p[0u * 16u + l], p[1u * 16u + l], p[2u * 16u + l], p[3u * 16u + l],
        p[4u * 16u + l], p[5u * 16u + l], p[6u * 16u + l], p[7u * 16u + l],
    };
    return r;
}

static void run_wgs(void (*fn)(void), uint wg_size, uint groups) {
    for (uint g = 0u; g < groups; g++) run_wg(fn, wg_size, g, 0u, 0u);
}
"#;

const DRIVER_C: &str = r#"#include "kernel.cl"

static struct {
    const uint *q, *k, *v, *ids, *slots, *positions, *k_host, *v_host, *table;
    float *parts;
    const float *sinks;
    uchar *out;
    float scale;
    uint lists, queries, keys, heads, kv_heads, picks, splits;
    uint ragged, from_list, before, after, sink_mode;
    uint kept_param, page_shift, page_mask;
} g;

static void call_split(void) {
    ILS_ENTRY(
        g.q, g.k, g.v, g.ids, g.slots, g.positions,
#if ILS_PAGED
        g.k_host, g.v_host, g.table,
#endif
        g.parts, g.scale, g.lists, g.queries, g.keys, g.heads, g.kv_heads,
        g.picks, g.splits, g.ragged, g.from_list, g.before, g.after,
        g.kept_param, g.page_shift, g.page_mask);
}

static void call_merge(void) {
    ILM_ENTRY(g.parts, g.sinks, g.out, g.lists, g.heads, g.splits, g.sink_mode);
}

static uint rng_s = 1u;
static uint next_u32(void) {
    uint x = rng_s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_s = x;
}
static float rand_unit(void) {
    return ((int)(next_u32() & 0xffffu) - 32768) / 65536.0f;
}
static ushort to_bf16(float x) {
    uint b = as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return (ushort)((b >> 16u) | 0x0040u);
    return (ushort)((b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u);
}
static float from_bf16(ushort h) {
    return as_float((uint)h << 16u);
}

static float ref_kv(const ushort *dev, const ushort *host, uint slot, uint j, uint kvh, uint d) {
    uint krow;
    uint tier = 0u;
#if ILS_PAGED
    uint ent = g.table[(size_t)slot * g.kept_param + (j >> g.page_shift)];
    krow = ((ent & 0x3fffffffu) << g.page_shift) | (j & g.page_mask);
    tier = ent >> 30u;
#else
    krow = slot * g.kept_param + j;
#endif
    const ushort *src = (tier != 0u) ? host : dev;
    return from_bf16(src[((size_t)krow * g.kv_heads + kvh) * 256u + d]);
}

static void run_case(
    uint rows, uint heads, uint kv_heads, uint keys, uint picks, uint seqs,
    uint splits, uint page, uint ragged, uint from_list, uint sink_mode,
    uint edge_mode, uint seed) {
    rng_s = seed ? seed : 1u;
    uint queries = ragged ? 1u : (rows / seqs);
    uint pages_per_slot = (keys + page - 1u) / page;
    uint total_pages = seqs * pages_per_slot;
    uint phys_rows = ILS_PAGED ? (total_pages * page) : (seqs * keys);
    uint page_shift = 0u;
    while ((1u << page_shift) < page) page_shift++;
    uint page_mask = page - 1u;

    uint max_rows = (rows < 8u && edge_mode == 0u && ragged) ? 8u : rows;
    size_t q_elems = (size_t)max_rows * heads * 256u;
    size_t kv_elems = (size_t)phys_rows * kv_heads * 256u;
    size_t id_elems = (size_t)max_rows * picks;

    ushort *q_bf = (ushort *)calloc(q_elems, sizeof(ushort));
    ushort *k_bf = (ushort *)calloc(kv_elems, sizeof(ushort));
    ushort *v_bf = (ushort *)calloc(kv_elems, sizeof(ushort));
    ushort *kh_bf = (ushort *)calloc(kv_elems, sizeof(ushort));
    ushort *vh_bf = (ushort *)calloc(kv_elems, sizeof(ushort));
    uint *ids = (uint *)calloc(id_elems > 0 ? id_elems : 1u, sizeof(uint));
    uint *slots = (uint *)calloc(max_rows, sizeof(uint));
    uint *pos = (uint *)calloc(max_rows, sizeof(uint));
    uint *table = (uint *)calloc(total_pages > 0 ? total_pages : 1u, sizeof(uint));
    float *sinks = (float *)calloc((size_t)max_rows * heads, sizeof(float));

    for (size_t i = 0; i < q_elems; i++) q_bf[i] = to_bf16(rand_unit());
    for (size_t i = 0; i < kv_elems; i++) {
        k_bf[i] = to_bf16(rand_unit());
        v_bf[i] = to_bf16(rand_unit());
        kh_bf[i] = to_bf16(rand_unit());
        vh_bf[i] = to_bf16(rand_unit());
    }
    for (size_t i = 0; i < (size_t)max_rows * heads; i++) {
        sinks[i] = (i % 7u == 0u) ? -INFINITY : (rand_unit() * 2.0f);
    }

    // Build shuffled page table with some host-tiered entries.
    uint *perm = (uint *)malloc(total_pages * sizeof(uint));
    for (uint i = 0; i < total_pages; i++) perm[i] = i;
    for (uint i = total_pages; i > 1u; i--) {
        uint j = next_u32() % i;
        uint tmp = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = tmp;
    }
    for (uint i = 0; i < total_pages; i++) {
        uint tier = (ILS_PAGED && (i % 5u == 2u)) ? (1u << 30u) : 0u;
        table[i] = perm[i] | tier;
    }
    free(perm);

    for (uint r = 0; r < max_rows; r++) {
        slots[r] = r % seqs;
        if (edge_mode == 1u) {
            pos[r] = 5u;
        } else if (edge_mode == 2u) {
            pos[r] = keys - 1u;
        } else {
            pos[r] = (keys > 32u) ? (keys / 2u + (next_u32() % (keys / 2u))) : (keys - 1u);
        }
        if (from_list) {
            uint live = (edge_mode == 1u) ? (picks < 12u ? picks : 12u) : (picks * 3u / 4u + 7u);
            if (live > picks) live = picks;
            if (edge_mode == 2u) live = 0u;
            for (uint p = 0; p < picks; p++) {
                if (p < live) {
                    ids[(size_t)r * picks + p] = next_u32() % (pos[r] + 1u);
                } else {
                    ids[(size_t)r * picks + p] = 0xffffffffu;
                }
            }
        }
    }

    // Edge mode 3: force -inf scores via negative K and large scale.
    float scale = 0.0625f;
    if (edge_mode == 3u) {
        scale = 1.0e38f;
        for (size_t i = 0; i < q_elems; i++) q_bf[i] = to_bf16(1.0f);
        for (size_t i = 0; i < kv_elems; i++) {
            k_bf[i] = to_bf16(-1.0f);
            kh_bf[i] = to_bf16(-1.0f);
        }
    }

    uint run_rows[3] = { rows, 1u, 4u };
    uint n_runs = (edge_mode == 0u && ragged && rows >= 4u) ? 3u : 1u;
    if (n_runs == 3u) { run_rows[0] = 1u; run_rows[1] = 4u; run_rows[2] = rows; }

    size_t row0_bytes = (size_t)heads * 256u * (ILM_OBF ? 2u : 4u);
    uchar *row0_snap = (uchar *)calloc(row0_bytes, 1u);
    unsigned long long rowinv_diff = 0ull;
    double max_abs = 0.0;
    unsigned long long nan_mismatch = 0ull;
    unsigned long long checked = 0ull;

    for (uint ri = 0; ri < n_runs; ri++) {
        uint cur_rows = run_rows[ri];
        uint lists = cur_rows * heads;
        size_t parts_len = (size_t)lists * splits * 258u;
        size_t out_bytes = (size_t)lists * 256u * (ILM_OBF ? 2u : 4u);
        float *parts = (float *)calloc(parts_len, sizeof(float));
        uchar *out = (uchar *)calloc(out_bytes, 1u);

        g.q = (const uint *)q_bf;
        g.k = (const uint *)k_bf;
        g.v = (const uint *)v_bf;
        g.ids = ids;
        g.slots = slots;
        g.positions = pos;
        g.k_host = (const uint *)kh_bf;
        g.v_host = (const uint *)vh_bf;
        g.table = table;
        g.parts = parts;
        g.sinks = sinks;
        g.out = out;
        g.scale = scale;
        g.lists = lists;
        g.queries = queries;
        g.keys = keys;
        g.heads = heads;
        g.kv_heads = kv_heads;
        g.picks = picks;
        g.splits = splits;
        g.ragged = ragged;
        g.from_list = from_list;
        g.before = keys;
        g.after = 0u;
        g.sink_mode = sink_mode;
        g.kept_param = ILS_PAGED ? pages_per_slot : keys;
        g.page_shift = page_shift;
        g.page_mask = page_mask;

        run_wgs(call_split, ILS_WARPS * 16u, lists * splits);
        run_wgs(call_merge, 256u, lists);

        if (ri == 0u) {
            memcpy(row0_snap, out, row0_bytes);
        } else {
            for (size_t b = 0; b < row0_bytes; b++) {
                if (out[b] != row0_snap[b]) rowinv_diff++;
            }
        }

        // Check full numerical parity on the target run.
        if (ri + 1u == n_runs) {
            for (uint list = 0; list < lists; list++) {
                uint head = list % heads;
                uint row = list / heads;
                uint kvh = head / (heads / kv_heads);
                uint slot = ragged ? slots[row] : (row / queries);
                uint position = ragged ? pos[row] : (keys - queries + (row % queries));
                uint from = (position > g.before) ? (position - g.before) : 0u;
                uint to = (position + g.after < keys) ? (position + g.after + 1u) : keys;
                uint stop = (from_list == 0u && to < picks) ? to : picks;
                if (from_list && picks > 0u) {
                    size_t base = (size_t)row * picks;
                    if (ids[base + picks - 1u] >= keys) {
                        uint lo = 0u, hi = picks;
                        while (lo < hi) {
                            uint mid = (lo + hi) >> 1u;
                            if (ids[base + mid] < keys) lo = mid + 1u; else hi = mid;
                        }
                        stop = lo;
                    }
                }
                uint start = from_list ? 0u : from;
                float qf[256];
                for (uint d = 0; d < 256u; d++) {
                    qf[d] = from_bf16(q_bf[(size_t)list * 256u + d]);
                }

                float sink_v = -INFINITY;
                if (sink_mode == 1u) sink_v = sinks[head];
                if (sink_mode == 2u) sink_v = sinks[list];
                float best = sink_v;
                uint any_hit = 0u;
                uint saw_neg_inf = 0u;
                float *scores = (float *)malloc((size_t)(stop > start ? (stop - start) : 1u) * sizeof(float));
                uint *js = (uint *)malloc((size_t)(stop > start ? (stop - start) : 1u) * sizeof(uint));
                uint n_valid = 0u;
                for (uint p = start; p < stop; p++) {
                    uint j = from_list ? ids[(size_t)row * picks + p] : p;
                    if (j >= from && j < to) {
                        float dot = 0.0f;
                        for (uint d = 0; d < 256u; d++) {
                            dot += qf[d] * ref_kv(k_bf, kh_bf, slot, j, kvh, d);
                        }
                        float sc = dot * scale;
                        any_hit = 1u;
                        if (as_uint(sc) == 0xff800000u) saw_neg_inf = 1u;
                        else best = fmaxf(best, sc);
                        scores[n_valid] = sc;
                        js[n_valid] = j;
                        n_valid++;
                    }
                }
                double denom = 0.0;
                if (sink_mode != 0u && as_uint(sink_v) != 0xff800000u) {
                    denom = exp((double)sink_v - (double)best);
                }
                for (uint i = 0; i < n_valid; i++) {
                    if (as_uint(scores[i]) != 0xff800000u) {
                        denom += exp((double)scores[i] - (double)best);
                    }
                }
                double acc_ref[256];
                for (uint d = 0; d < 256u; d++) acc_ref[d] = 0.0;
                if (any_hit && denom > 0.0) {
                    for (uint i = 0; i < n_valid; i++) {
                        if (as_uint(scores[i]) != 0xff800000u) {
                            double w = exp((double)scores[i] - (double)best) / denom;
                            for (uint d = 0; d < 256u; d++) {
                                acc_ref[d] += w * (double)ref_kv(v_bf, vh_bf, slot, js[i], kvh, d);
                            }
                        }
                    }
                }
                int expect_nan = (any_hit && denom == 0.0 && saw_neg_inf);
                for (uint d = 0; d < 256u; d++) {
                    float got = ILM_OBF
                        ? from_bf16(((const ushort *)out)[(size_t)list * 256u + d])
                        : ((const float *)out)[(size_t)list * 256u + d];
                    checked++;
                    if (expect_nan) {
                        if (!isnan(got)) nan_mismatch++;
                    } else {
                        if (isnan(got) || isinf(got)) {
                            nan_mismatch++;
                        } else {
                            float ref_f = (float)acc_ref[d];
                            double diff = fabs((double)got - (double)ref_f);
                            if (diff > max_abs) max_abs = diff;
                        }
                    }
                }
                free(scores);
                free(js);
            }
        }
        free(parts);
        free(out);
    }

    printf("RESULT %.9e %llu %llu %llu\n", max_abs, rowinv_diff, nan_mismatch, checked);
    free(row0_snap);
    free(q_bf); free(k_bf); free(v_bf); free(kh_bf); free(vh_bf);
    free(ids); free(slots); free(pos); free(table); free(sinks);
}

int main(int argc, char **argv) {
    for (int i = 1; i + 12 < argc; i += 13) {
        run_case(
            (uint)strtoul(argv[i], NULL, 10),
            (uint)strtoul(argv[i + 1], NULL, 10),
            (uint)strtoul(argv[i + 2], NULL, 10),
            (uint)strtoul(argv[i + 3], NULL, 10),
            (uint)strtoul(argv[i + 4], NULL, 10),
            (uint)strtoul(argv[i + 5], NULL, 10),
            (uint)strtoul(argv[i + 6], NULL, 10),
            (uint)strtoul(argv[i + 7], NULL, 10),
            (uint)strtoul(argv[i + 8], NULL, 10),
            (uint)strtoul(argv[i + 9], NULL, 10),
            (uint)strtoul(argv[i + 10], NULL, 10),
            (uint)strtoul(argv[i + 11], NULL, 10),
            (uint)strtoul(argv[i + 12], NULL, 10));
    }
    return 0;
}
"#;

fn cc_path() -> Option<&'static str> {
    ["clang", "cc", "gcc"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok())
}

/// Compiles and runs `listed_split.kernel` on CPU fibers.
pub fn run_listed(
    v: &ListedVariant,
    cases: &[ListedCase],
    kernel_override: Option<&str>,
) -> Result<Vec<ListedStats>, String> {
    let cc = cc_path().ok_or("no C compiler available")?;
    let tag = format!(
        "tessera-ils-host-{}-w{}-p{}-b{}",
        std::process::id(),
        v.warps,
        u8::from(v.paged),
        u8::from(v.out_bf16)
    );
    let dir = Path::new("/tmp").join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    let prefix = format!(
        "#define ILS_BUILD_SPLIT 1\n#define ILS_BUILD_MERGE 1\n\
         #define ILS_WARPS {}u\n#define ILS_PAGED {}u\n#define ILM_OBF {}u\n\
         #define ILS_ENTRY ils_split_host\n#define ILM_ENTRY ils_merge_host\n",
        v.warps,
        u8::from(v.paged),
        u8::from(v.out_bf16)
    );
    let raw_kernel = kernel_override.unwrap_or(include_str!("../listed_split.kernel"));
    let kernel: String = raw_kernel
        .lines()
        .map(|l| {
            let t = l.trim_start();
            let head = t.split('[').next().unwrap_or(t);
            if t.starts_with("local ") && !head.contains('*') {
                l.replacen("local ", "static ", 1)
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let kpath = dir.join("kernel.cl");
    std::fs::write(&kpath, format!("{prefix}{kernel}\n")).map_err(|e| e.to_string())?;

    let driver = dir.join("driver.c");
    std::fs::write(
        &driver,
        format!("{FIBER_C_HEAD}{FIBER_C}{SHIM_C}{DRIVER_C}"),
    )
    .map_err(|e| e.to_string())?;
    let bin = dir.join("run");

    let build = Command::new(cc)
        .args(["-O2", "-U_FORTIFY_SOURCE", "-I"])
        .arg(&dir)
        .arg(&driver)
        .args(["-lm", "-o"])
        .arg(&bin)
        .output()
        .map_err(|e| e.to_string())?;
    if !build.status.success() {
        return Err(format!(
            "cc failed:\n{}",
            String::from_utf8_lossy(&build.stderr)
        ));
    }

    let mut cmd = Command::new(&bin);
    for c in cases {
        cmd.args([
            c.rows.to_string(),
            c.heads.to_string(),
            c.kv_heads.to_string(),
            c.keys.to_string(),
            c.picks.to_string(),
            c.seqs.to_string(),
            c.splits.to_string(),
            c.page.to_string(),
            usize::from(c.ragged).to_string(),
            usize::from(c.from_list).to_string(),
            c.sink_mode.to_string(),
            c.edge_mode.to_string(),
            c.seed.to_string(),
        ]);
    }
    let out = cmd.output().map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    if !out.status.success() {
        return Err(format!(
            "host run failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut stats = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("RESULT ") {
            let p: Vec<&str> = rest.split_whitespace().collect();
            if p.len() == 4 {
                stats.push(ListedStats {
                    max_abs: p[0].parse().unwrap(),
                    rowinv_diff: p[1].parse().unwrap(),
                    nan_mismatch: p[2].parse().unwrap(),
                    checked: p[3].parse().unwrap(),
                });
            }
        }
    }
    if stats.len() != cases.len() {
        return Err(format!(
            "expected {} results, got {}",
            cases.len(),
            stats.len()
        ));
    }
    Ok(stats)
}
