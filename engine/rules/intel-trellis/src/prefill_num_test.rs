use crate::{COMMON as CRATE_COMMON, PREFILL as CRATE_PREFILL};
use std::{fs, process::Command};

/// The kernel text these tests compile, verbatim.
const PREFILL: &str = include_str!("prefill.kernel");
const COMMON: &str = include_str!("trellis.kernel");
/// The rules that pick the rotated epilogue.
const RULE: &str = include_str!("prefill.rs");
/// OpenCL names and a mutex plus condvar barrier.
const HEAD: &str = r#"#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
typedef unsigned uint; typedef unsigned long ulong; typedef unsigned short ushort; typedef unsigned char uchar; typedef uint uint4 __attribute__((ext_vector_type(4)));
#define local
#define global
#define __attribute__(x)
#define CLK_LOCAL_MEM_FENCE 1
#define THREADS 256
static __thread uint sg, lane, t, ob, nblk, tid, bad_v;
static inline uint get_sub_group_id(void) { return sg; }
static inline uint get_sub_group_local_id(void) { return lane; }
static inline uint4 vload4(int o, const uint *p) { return (uint4){p[4 * o], p[4 * o + 1], p[4 * o + 2], p[4 * o + 3]}; }
static pthread_mutex_t bar_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t bar_cv = PTHREAD_COND_INITIALIZER; static int bar_cnt = 0, bar_gen = 0; static void (*bar_pre)(void), (*bar_post)(void);
static inline void bar_wait(void) { pthread_mutex_lock(&bar_mu); int g = bar_gen; if (++bar_cnt == THREADS) { bar_cnt = 0; bar_gen++; pthread_cond_broadcast(&bar_cv); } else { while (g == bar_gen) pthread_cond_wait(&bar_cv, &bar_mu); } pthread_mutex_unlock(&bar_mu); }
static inline void wg_barrier(void) { if (bar_pre) bar_pre(); bar_wait(); if (bar_post) bar_post(); }
#define barrier(x) wg_barrier()
"#;
/// Host bit-cast builtins over the kernel's own half converter.
const SHIM: &str = r#"#define TRELLIS_BOOK 4
static float half_to_f32(uint h); static inline float as_half(ushort h) { return half_to_f32(h); }
static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }"#;
/// Both drivers, dispatched on the first argument.
const DRIVERS: &str = r#"#define PRE_FRAG 4096u
#define GUARD 128u
#define SENT 0x7f807f80u
#define WT_WORDS 4096u
#define WT_HALF (256u * TRELLIS_K2)
#define POISON 0x7f807f80u
static unsigned rng = 2463534242u; static unsigned next(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static void spawn(void *(*fn)(void *)) { pthread_t th[THREADS]; for (uint i = 0; i < THREADS; i++) pthread_create(&th[i], 0, fn, (void *)(size_t)i); for (uint i = 0; i < THREADS; i++) pthread_join(th[i], 0); }
static ushort xrot[64 * 128]; static uint out[PRE_FRAG + GUARD], ref[PRE_FRAG], gw[4096], wt_sh[WT_WORDS], bad_of[THREADS];
static __thread uint wt_v[WT_WORDS]; static const uint *gexp; static const uchar *gb;
__ROT__
static void *rot_run(void *arg) { uint k = (uint)(size_t)arg; sg = k >> 4u; lane = k & 15u;
    for (uint h = 0u; h < 2u; h++) {
        uint base = h * 32u;
        if (sg < 8u) pre_rot_repack(xrot + base * 128u, out, base);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return 0; }
static int rot_main(uint rows) {
    uint nr = rows < 64u ? rows : 64u, bad = 0u, unwritten = 0u, spill = 0u;
    for (uint r = 0; r < 64u; r++) for (uint j = 0; j < 128u; j++) xrot[r * 128u + j] = r < nr ? (ushort)(0x3c00u + (next() % 0x0200u)) : 0u;
    for (uint i = 0; i < PRE_FRAG; i++) { ref[i] = 0u; out[i] = SENT; } for (uint i = PRE_FRAG; i < PRE_FRAG + GUARD; i++) out[i] = SENT;
    for (uint s = 0; s < 16u; s++) for (uint l = 0; l < 16u; l++) prep_pack(xrot, s, l, ref); spawn(rot_run);
    for (uint i = 0; i < PRE_FRAG; i++) { if (out[i] == SENT) unwritten++; if (out[i] != ref[i]) bad++; } for (uint i = PRE_FRAG; i < PRE_FRAG + GUARD; i++) if (out[i] != SENT) spill++;
    printf("rot rows=%u bad=%u unwritten=%u spill=%u\n", rows, bad, unwritten, spill); return (bad == 0u && unwritten == 0u && spill == 0u) ? 0 : 1;
}
static void stage_pre(void) { for (uint i = 0; i < WT_WORDS; i++) if (wt_v[i] != POISON) wt_sh[i] = wt_v[i]; }
static void stage_post(void) { for (uint i = 0; i < WT_WORDS; i++) wt_v[i] = wt_sh[i]; }
static void *stage_run(void *arg) { tid = (uint)(size_t)arg; uint *wt = wt_v; uint ek = TRELLIS_K2; for (uint i = 0; i < WT_WORDS; i++) wt_v[i] = POISON;
__STAGE__
    bad_v = 0u; for (uint i = 0; i < WT_HALF; i++) if (wt_v[i] != gexp[i]) bad_v++; bad_of[tid] = bad_v; return 0; }
static int stage_main(uint rows, const char *mode) {
    uint nt = (rows + 63u) / 64u, ebase = strcmp(mode, "picked") == 0 ? 2048u : 0u, total = 0u; gexp = gw + ebase; gb = (const uchar *)gexp;
    for (uint i = 0; i < 4096u; i++) gw[i] = (0x3c00u + (next() & 0x01ffu)) | ((0x3c00u + ((next() >> 16) & 0x01ffu)) << 16u);
    bar_pre = stage_pre; bar_post = stage_post;
    for (uint k = 0; k < nt; k++) { for (uint i = 0; i < WT_WORDS; i++) wt_sh[i] = POISON; spawn(stage_run); for (uint i = 0; i < THREADS; i++) total += bad_of[i]; }
    printf("stage rows=%u mode=%s tiles=%u k2=%u bad=%u\n", rows, mode, nt, (uint)TRELLIS_K2, total); return total == 0u ? 0 : 1;
}
static uint dtw[WT_WORDS];
#define BPOISON 0xdeadbeefu
/// Loads and stores one block placed against an unreadable page.
static int blk_main(uint ek) {
    uint bytes = 1024u * ek, words = bytes >> 2u, cov = 0u, bad = 0u, spill = 0u;
    long pg = sysconf(_SC_PAGESIZE); size_t pages = (size_t)(bytes / (uint)pg) + 2u;
    char *map = mmap(0, pages * (size_t)pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map == MAP_FAILED) { printf("blk ek=%u map=0\n", ek); return 2; }
    char *end = map + (pages - 1u) * (size_t)pg;
    if (mprotect(end, (size_t)pg, PROT_NONE) != 0) { printf("blk ek=%u prot=0\n", ek); return 2; }
    uchar *blk = (uchar *)end - bytes;
    uint dst[WT_WORDS + 64];
    for (uint i = 0; i < bytes; i++) blk[i] = (uchar)(i * 37u + 11u);
    for (uint i = 0; i < WT_WORDS + 64u; i++) dst[i] = BPOISON;
    for (uint tid = 0; tid < THREADS; tid++) {
        uint reg[8] = {BPOISON, BPOISON, BPOISON, BPOISON, BPOISON, BPOISON, BPOISON, BPOISON};
        blk_load_k2(blk, tid, ek, reg); blk_store_k2(reg, tid, ek, dst);
    }
    for (uint i = 0; i < words; i++) { uint want; memcpy(&want, blk + 4u * i, 4u); if (dst[i] != BPOISON) { cov++; bad += dst[i] != want; } }
    for (uint i = words; i < WT_WORDS + 64u; i++) spill += dst[i] != BPOISON;
    printf("blk ek=%u bytes=%u cov=%u bad=%u spill=%u\n", ek, bytes, cov, bad, spill); return (bad == 0u && spill == 0u) ? 0 : 1;
}
static int dec_main(void) {
    uint bad = 0u;
    for (uint i = 0; i < WT_WORDS; i++) dtw[i] = next();
    for (uint j = 0; j < 16u; j++) {
        uint wc = 4u * TRELLIS_K2, s = tstart(j, TRELLIS_K2, TRELLIS_BOOK), h = s & 31u, q = s >> 5u;
        uint w0 = dtw[q], w1 = dtw[q + 1u == wc ? 0u : q + 1u];
        bad += as_uint(elem_val(dtw, j, TRELLIS_K2)) != as_uint(tweight((h ? (w0 << h) | (w1 >> (32u - h)) : w0) >> 12u, j & 1u, TRELLIS_BOOK));
    }
    printf("dec bad=%u\n", bad); return bad == 0u ? 0 : 1;
}
int main(int argc, char **argv) { return strcmp(argv[1], "rot") == 0 ? rot_main((uint)atoi(argv[2])) : strcmp(argv[1], "blk") == 0 ? blk_main((uint)atoi(argv[2])) : strcmp(argv[1], "dec") == 0 ? dec_main() : stage_main((uint)atoi(argv[2]), argv[3]); }
"#;

/// The source between `marker` and its matching closing brace.
fn braced(src: &str, marker: &str) -> String {
    let (at, mut depth, mut end) = (src.find(marker).expect("marker"), 0i32, 0);
    for (i, c) in src[at..].char_indices() {
        depth += i32::from(c == '{') - i32::from(c == '}');
        if depth == 0 && i > 0 && c == '}' {
            end = at + i + 1;
            break;
        }
    }
    src[at..end].to_string()
}
/// The initial weight staging plus its fence.
fn stage_block(src: &str) -> String {
    let (store, at) = (
        "blk_store_k2(nw, tid, ek, wt);",
        src.find("    uint nw[8];").unwrap(),
    );
    let cut = at + src[at..].find(store).unwrap() + store.len();
    let mut text = src[at..cut].to_string();
    let mut rest = src[cut..].trim_start();
    while let Some(b) = rest.strip_prefix("//") {
        rest = b.split_once('\n').map_or("", |(_, r)| r.trim_start());
    }
    if rest.starts_with("barrier(CLK_LOCAL_MEM_FENCE);") {
        text.push_str("\n    barrier(CLK_LOCAL_MEM_FENCE);");
    }
    text
}
/// Rewrites `(uint4)(a, b, c, d)` into a compound literal.
fn fix_ctors(body: &str) -> String {
    let (b, mut out, mut i) = (body.as_bytes(), String::new(), 0);
    while i < b.len() {
        if b[i..].starts_with(b"(uint4)(") {
            let (open, mut d, mut c, mut j) = (i + 7, 0, false, i + 7);
            while j < b.len() {
                d += i32::from(b[j] == b'(') - i32::from(b[j] == b')');
                c |= d == 1 && b[j] == b',';
                if d == 0 {
                    break;
                }
                j += 1;
            }
            if c {
                out.push_str(&format!("(uint4){{{}}}", &body[open + 1..j]));
                i = j + 1;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}
/// Compiles and runs one C harness command.
fn run_c(tag: &str, c: &str, flag: &str, cases: &[&[&str]]) -> Vec<String> {
    let id = std::process::id();
    let dir = tessera_testkit::scratch(&format!("{tag}-{id}"));
    fs::create_dir_all(&dir).unwrap();
    let (src, bin) = (dir.join("p.c"), dir.join("p"));
    fs::write(&src, c).unwrap();
    let s = src.to_str().unwrap();
    let b = bin.to_str().unwrap();
    let args = [s, "-O2", "-o", b, "-lm", "-lpthread", flag];
    let ccs = [
        "clang",
        "icx",
        "/opt/intel/oneapi/compiler/latest/bin/icx",
        "gcc",
    ];
    let ok = ccs.iter().any(|cc| {
        Command::new(cc)
            .args(args)
            .output()
            .is_ok_and(|o| o.status.success())
    });
    assert!(ok, "{tag}: the harness needs a C compiler");
    let res = cases.iter().map(|a| {
        let out = Command::new(&bin).args(*a).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    });
    let res: Vec<_> = res.collect();
    let _ = fs::remove_dir_all(&dir);
    res
}
/// The C file both harnesses compile.
fn harness() -> String {
    let prep = braced(PREFILL, "static inline void prep_pack(");
    let load = fix_ctors(&braced(PREFILL, "static inline void blk_load_k2("));
    let store = fix_ctors(&braced(PREFILL, "static inline void blk_store_k2("));
    let defs = &COMMON[COMMON.find("#define INTEL_TRELLIS_COMMON\n").unwrap() + 29
        ..COMMON.find("// fp16 bits").unwrap()];
    let mid = &COMMON
        [COMMON.find("static inline float tf16(").unwrap()..COMMON.find("// Sum of two").unwrap()];
    let code = &PREFILL[PREFILL.find("// trellis.h constants.").unwrap()
        ..PREFILL.find("// Tile element order").unwrap()];
    let rot = braced(
        PREFILL,
        "__attribute__((always_inline)) static inline void\npre_rot_repack(",
    );
    let body = DRIVERS
        .replace("__ROT__", &rot)
        .replace("__STAGE__", &stage_block(PREFILL));
    format!("{HEAD}{defs}\n{SHIM}\n{mid}\n{code}\n{prep}\n{load}\n{store}\n{body}")
}
/// Repack and prep_pack, verbatim from the kernel.
#[test]
fn rot_repack() {
    let out = run_c(
        "rot",
        &harness(),
        "-DTRELLIS_K2=6",
        &[&["rot", "32"], &["rot", "64"]],
    );
    for (rows, text) in ["32", "64"].into_iter().zip(out) {
        assert!(
            text.contains(&format!("rot rows={rows} bad=0 unwritten=0 spill=0")),
            "{text}"
        );
    }
    assert!(PREFILL.contains("uint row = sg * 4u + (lane >> 2u);"));
    assert!(PREFILL.contains("uint quad = (lane & 3u) << 1u;"));
    assert!(RULE.contains("let gate_post = PTR_ROT_OUT") && !RULE.contains("post: PTR_ROT_OUT"));
    // The crate ships the very text these harnesses compile.
    assert!(CRATE_PREFILL.contains(PREFILL) && CRATE_COMMON == COMMON);
}
/// BOOK_PMUL1X tiles decode on the e4m3 pair layout.
#[test]
fn book4_pair_decode() {
    assert!(run_c("dec", &harness(), "-DTRELLIS_K2=6", &[&["dec"]])[0].contains("dec bad=0"));
}
/// Staging, verbatim from the kernel, dense and picked.
#[test]
fn staging_is_fenced() {
    assert!(stage_block(PREFILL).contains("barrier(CLK_LOCAL_MEM_FENCE);"));
    let (c, mut cases) = (harness(), Vec::new());
    for r in ["32", "33", "40", "64"] {
        cases.extend([["stage", r, "dense"], ["stage", r, "picked"]]);
    }
    let refs: Vec<&[&str]> = cases.iter().map(|a| a.as_slice()).collect();
    for k2 in ["4", "6", "8"] {
        for text in run_c("stage", &c, &format!("-DTRELLIS_K2={k2}"), &refs) {
            assert!(text.contains("bad=0"), "k2={k2}: {text}");
        }
    }
}
/// The weight staging stays inside its block at every half-width.
#[test]
fn blk_k2_bounds() {
    let eks = ["2", "3", "4", "5", "6", "8", "9", "12"];
    let cases: Vec<[&str; 2]> = eks.iter().map(|ek| ["blk", ek]).collect();
    let refs: Vec<&[&str]> = cases.iter().map(|a| a.as_slice()).collect();
    let out = run_c("blk", &harness(), "-DTRELLIS_K2=6", &refs);
    for (ek, text) in eks.iter().zip(out) {
        // Two passes stage a wide block in part.
        let bytes = 1024 * ek.parse::<u32>().unwrap();
        let want = format!("bytes={bytes} cov={} bad=0 spill=0", (bytes / 4).min(2048));
        assert!(text.contains(&want), "ek={ek}: {text}");
    }
    // Both passes stop at 64 chunks per width unit.
    assert!(PREFILL.contains("uint hi = ek > 4u ? ((ek - 4u) < 4u ? (ek - 4u) : 4u) : 0u;"));
}
