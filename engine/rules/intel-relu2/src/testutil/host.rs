//! Runs the kernels on the CPU, a fiber per work-item.

use std::fmt::Write;
use std::path::Path;
use std::process::Command;

use tessera_testkit::Scratch;

use super::{Data, LAUNCHES, Product, TOP, four_cards, same_bits};

/// OpenCL calls of the kernels, served by the runtime.
const SHIM: &str = r#"
#define OV __attribute__((overloadable))
extern uint host_group(uint d);
extern uint host_item(void);
extern float host_say(float v, uint lane);
extern float host_most(float v);
extern void host_barrier(void);
extern float host_tanh(float v);
extern float host_fma(float a, float b, float c);
extern const uint *host_2d(const void *b, int w, int h, int p, int x, int y);
#define get_group_id(d) host_group(d)
#define get_sub_group_id() (host_item() >> 4u)
#define get_sub_group_local_id() (host_item() & 15u)
#define barrier(flags) host_barrier()
#define tanh(v) host_tanh(v)
#define fma(a, b, c) host_fma(a, b, c)
#define fmax(a, b) ((a) > (b) ? (a) : (b))
#define fmin(a, b) ((a) < (b) ? (a) : (b))
#define fabs(v) as_float(as_uint(v) & 0x7fffffffu)
#define sub_group_reduce_max(v) host_most(v)
static inline uint max(uint a, uint b) { return a > b ? a : b; }
static inline OV float sub_group_broadcast(float v, uint lane) { return host_say(v, lane); }
static inline OV uint sub_group_broadcast(uint v, uint lane) {
    return as_uint(host_say(as_float(v), lane));
}
#define EIGHT(T, p) (T)((p)[0], (p)[16], (p)[32], (p)[48], (p)[64], (p)[80], (p)[96], (p)[112])
static inline uint8 intel_sub_group_block_read8(const uint *p) {
    p += get_sub_group_local_id();
    return EIGHT(uint8, p);
}
static inline ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    p += get_sub_group_local_id();
    return EIGHT(ushort8, p);
}
static inline void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
    const void *b, int w, int h, int p, int2 c, uint *d) {
    const uint *q = host_2d(b, w, h, p, c.x * 4, c.y) + get_sub_group_local_id() * (p / 4);
    for (int i = 0; i < 8; i++) d[i] = q[i];
}
#define __attribute__(x)
"#;

/// Fibers that take turns until a group has run.
const RUNTIME: &str = r#"
#define _XOPEN_SOURCE 700
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
typedef uint32_t uint;
typedef uint8_t uchar;
#define MOST 1024
static ucontext_t fresh[MOST];
static jmp_buf home, at[MOST];
static char stacks[MOST][32768];
static int begun[MOST], done[MOST], bank[MOST];
static float said[2][MOST];
static uint item, group[2], live, waiting, turn;
static void rest(void) {
    if (!_setjmp(at[item])) _longjmp(home, 1);
}
uint host_group(uint d) { return group[d]; }
uint host_item(void) { return item; }
float host_tanh(float v) { return tanhf(v); }
float host_fma(float a, float b, float c) { return fmaf(a, b, c); }
/* The lanes of a sub-group reach every exchange together. */
static const float *exchange(float v) {
    int b = bank[item];
    bank[item] = !b;
    said[b][item] = v;
    rest();
    return &said[b][item & ~15u];
}
float host_say(float v, uint lane) { return exchange(v)[lane]; }
float host_most(float v) {
    const float *all = exchange(v);
    float most = all[0];
    for (int i = 1; i < 16; i++) most = all[i] > most ? all[i] : most;
    return most;
}
void host_barrier(void) {
    uint mine = turn;
    if (++waiting == live) { waiting = 0; turn++; }
    while (turn == mine) rest();
}
/* The rules of the 2D block reads, and no overhang. */
const uint *host_2d(const void *b, int w, int h, int p, int x, int y) {
    int legal = !((uintptr_t)b & 63u) && w >= 64 && !(w & 3) && h >= 1 && p >= w && !(p & 15);
    if (!legal || x < 0 || (x & 3) || y < 0 || x + 32 > w || y + 16 > h) {
        fprintf(stderr, "illegal read w=%d h=%d p=%d x=%d y=%d\n", w, h, p, x, y);
        exit(5);
    }
    return (const uint *)((const uchar *)b + (size_t)y * p + x);
}
#if MIX
extern void intel_mxfp4_mix(
    const real *, const uchar *, const uint *, const real *, real *);
#else
extern void intel_mxfp4_up(const real *, const uchar *, const uint *, real *);
#endif
static real *x, *gates, *y;
static uchar *w;
static uint *ids;
static void start(void) {
#if MIX
    intel_mxfp4_mix(x, w, ids, gates, y);
#else
    intel_mxfp4_up(x, w, ids, y);
#endif
    done[item] = 1;
    live--;
    _longjmp(home, 1);
}
static void run_group(void) {
    live = THREADS;
    for (int t = 0; t < THREADS; t++) {
        getcontext(&fresh[t]);
        fresh[t].uc_stack.ss_sp = stacks[t];
        fresh[t].uc_stack.ss_size = sizeof stacks[t];
        makecontext(&fresh[t], start, 0);
        begun[t] = done[t] = bank[t] = 0;
    }
    while (live) {
        for (volatile uint t = 0; t < THREADS; t++) {
            if (done[t] || _setjmp(home)) continue;
            item = t;
            if (begun[t]++) _longjmp(at[t], 1);
            setcontext(&fresh[t]);
        }
    }
}
/* Runs `rows` token rows into a guarded buffer. */
static void launch(int rows, FILE *out) {
    size_t len = (size_t)rows * TOP / X_ROWS * N, guard = 64;
    y = malloc((len + guard) * sizeof(real));
    memset(y, 0x5a, (len + guard) * sizeof(real));
    for (group[0] = 0; group[0] < len / N; group[0]++)
        for (group[1] = 0; group[1] < N / 16; group[1]++) run_group();
    for (size_t i = len * sizeof(real); i < (len + guard) * sizeof(real); i++) {
        if (((uchar *)y)[i] != 0x5a) { fprintf(stderr, "wrote past the end\n"); exit(6); }
    }
    fwrite(y, sizeof(real), len, out);
    free(y);
}
static void *part(FILE *f, size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 127) / 64 * 64);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short input\n"); exit(7); }
    return p;
}
int main(int argc, char **argv) {
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    x = part(in, (size_t)ROWS * X_ROWS * K * sizeof(real));
    w = part(in, (size_t)COUNT * STRIDE * (K / 32) * 17);
    ids = part(in, ROWS * TOP * 4);
    gates = part(in, ROWS * TOP * sizeof(real));
    for (int i = 3; i < argc; i++) launch(atoi(argv[i]), out);
    fclose(out);
    return 0;
}
"#;

/// Runs a tool, printing what it said if it fails.
fn tool(program: &str, args: &[&str], dir: &Path) {
    let (ok, log) = tessera_testkit::tools::run(program, args, dir);
    assert!(ok, "{program} {args:?}:\n{log}");
}

fn has(program: &str) -> bool {
    let found = Command::new(program).arg("--version").output().is_ok();
    if !found {
        println!("no {program}: skipped");
    }
    found
}

fn stored(vals: &[f32], bf16: bool) -> Vec<u8> {
    let keep = if bf16 { 2..4 } else { 0..4 };
    let bytes = vals.iter().map(|v| v.to_le_bytes());
    bytes.flat_map(|b| b[keep.clone()].to_vec()).collect()
}

fn floats(raw: &[u8], bf16: bool) -> Vec<f32> {
    match bf16 {
        true => (raw.as_chunks::<2>().0.iter())
            .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
            .collect(),
        false => (raw.as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    }
}

/// The kernel and a driver for `rows` token rows, compiled.
fn compiled(p: &Product, rows: usize) -> Option<Scratch> {
    if !has("clang") {
        return None;
    }
    let dir = Scratch::new(&format!("intel-relu2-{}-{}-{}", p.mix, p.k, p.bf16));
    let mut head = String::new();
    let real = if p.bf16 { "uint16_t" } else { "float" };
    for (name, value) in [
        ("MIX", usize::from(p.mix)),
        ("N", p.n),
        ("K", p.k),
        ("COUNT", p.count),
        ("STRIDE", p.stride()),
        ("TOP", TOP),
        ("X_ROWS", p.x_rows()),
        ("ROWS", rows),
        ("THREADS", p.experts().threads()),
    ] {
        let _ = writeln!(head, "#define {name} {value}");
    }
    let _ = writeln!(head, "#define real {real}");
    let text = p.experts().text(&p.forms());
    std::fs::write(dir.join("kernel.cl"), format!("{SHIM}{text}")).expect("a kernel");
    std::fs::write(dir.join("main.c"), format!("{head}{RUNTIME}")).expect("a driver");
    let flags = ["-O2", "-ffp-contract=off", "-c"];
    let front = ["-x", "cl", "-cl-std=CL2.0", "-S", "-emit-llvm", "-O2"];
    tool(
        "clang",
        &[
            &front[..],
            &["-ffp-contract=off", "kernel.cl", "-o", "kernel.ll"],
        ]
        .concat(),
        &dir,
    );
    let ir = std::fs::read_to_string(dir.join("kernel.ll")).expect("the kernel's code");
    let ir = ir.replace("spir_kernel ", "");
    std::fs::write(dir.join("kernel.ll"), ir).expect("the kernel's code");
    tool(
        "clang",
        &[&flags[..], &["kernel.ll", "-o", "kernel.o"]].concat(),
        &dir,
    );
    tool(
        "clang",
        &[
            "-O2",
            "-ffp-contract=off",
            "main.c",
            "kernel.o",
            "-lm",
            "-o",
            "run",
        ],
        &dir,
    );
    Some(dir)
}

/// The outputs of each launch size.
fn outputs(dir: &Path, p: &Product, d: &Data, launches: &[usize]) -> Vec<Vec<f32>> {
    let bytes = [
        stored(&d.x, p.bf16),
        d.w[..p.count * p.stride() * p.row_bytes()].to_vec(),
        d.ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stored(&d.gates, p.bf16),
    ];
    std::fs::write(dir.join("in"), bytes.concat()).expect("inputs");
    let sizes: Vec<String> = launches.iter().map(ToString::to_string).collect();
    let mut args = vec!["in", "out"];
    args.extend(sizes.iter().map(String::as_str));
    tool(dir.join("run").to_str().expect("a path"), &args, dir);
    let raw = std::fs::read(dir.join("out")).expect("outputs");
    let mut all = floats(&raw, p.bf16).into_iter();
    let each = launches.iter();
    each.map(|n| all.by_ref().take(n * p.outs()).collect())
        .collect()
}

/// Every launch of `p` must give the reference's bits.
fn check(p: Product, launches: &[usize]) {
    let rows = launches.iter().copied().max().expect("a launch");
    let d = p.data(rows, 11 + p.n as u64, true);
    let want = p.expected(&d);
    let Some(dir) = compiled(&p, rows) else {
        return;
    };
    let got = outputs(&dir, &p, &d, launches);
    for (got, rows) in got.iter().zip(launches) {
        same_bits(
            got,
            &want[..rows * p.outs()],
            &format!("{p:?} at {rows} rows"),
        );
    }
    // Other scales in one expert must show there only.
    let mut broken = d;
    let raw = broken.ids[broken.ids.len() - 1];
    let from = (raw as usize - p.first) * p.stride() * p.row_bytes();
    for row in broken.w[from..].chunks_mut(p.row_bytes()).take(p.stride()) {
        row[0] = 130;
    }
    let got = outputs(&dir, &p, &broken, &[rows]);
    let pairs = got[0].chunks(p.n).zip(want.chunks(p.n));
    let picks = broken.ids.chunks(p.x_rows());
    for (row, ((got, want), ids)) in pairs.zip(picks).enumerate() {
        assert_eq!(got != want, ids.contains(&raw), "{p:?}: row {row}");
    }
}

/// Rows never depend on the launch, in both number formats.
pub fn rows_agree() {
    for bf16 in [false, true] {
        let [up, down] = four_cards(5, bf16);
        check(
            Product {
                n: 32,
                clamp: bf16,
                ..up
            },
            &LAUNCHES,
        );
        check(
            Product {
                n: 32,
                first: 128,
                skip: 8,
                ..down
            },
            &LAUNCHES,
        );
        check(Product { count: 2, ..up }, &[1]);
        check(Product { count: 2, ..down }, &[1]);
    }
}

/// Numbers after `key` in a binary's notes.
fn numbers(info: &str, key: &str) -> Vec<usize> {
    let values = info.lines().filter_map(|line| line.split_once(key));
    let digits = values.map(|(_, v)| {
        let mut parts = v.split(|c: char| !c.is_ascii_digit());
        parts.find(|p| !p.is_empty())
    });
    digits.filter_map(|v| v?.parse().ok()).collect()
}

/// Every kernel fits 128 registers without spills.
pub fn compile_gate() {
    if !has("ocloc") || !has("readelf") {
        return;
    }
    for bf16 in [false, true] {
        let [up, down] = four_cards(512, bf16);
        for p in [
            up,
            Product { clamp: true, ..up },
            Product { n: 4096, ..up },
            down,
        ] {
            let dir = Scratch::new("intel-relu2-ocloc");
            let text = p.experts().text(&p.forms());
            std::fs::write(dir.join("kernel.cl"), text).expect("a kernel");
            let args = ["compile", "-file", "kernel.cl", "-device", "0xe223"];
            tool("ocloc", &args, &dir);
            let files = std::fs::read_dir(&*dir).expect("outputs").flatten();
            let mut files = files.map(|f| f.path());
            let bin = files.find(|f| f.extension().is_some_and(|e| e == "bin"));
            let bin = bin.expect("a binary");
            let bin = bin.to_str().expect("a path");
            let (ok, info) = tessera_testkit::tools::run("readelf", &["-p", ".ze_info", bin], &dir);
            assert!(ok, "{info}");
            let [grf, spill, slm] =
                ["grf_count:", "spill_size:", "slm_size:"].map(|key| numbers(&info, key));
            println!("{p:?}: registers {grf:?}, spills {spill:?}, group bytes {slm:?}");
            assert_eq!(grf, [128], "{p:?}");
            assert!(spill.iter().all(|s| *s == 0), "{p:?}");
            assert!(!info.contains("scratch"), "{p:?}");
        }
    }
}
