//! The SIMD32 top-k against the generic `top_k`.

use std::process::Command;
use std::time::Instant;

use tessera_gpukit::LowerPlatform;
use tessera_graph::DimName::{Context, Rows, TopK};
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend, Device, Dialect, Pins, Plan, Platform, Source, lower};
use tessera_run_device::open;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, Scratch};
use tessera_trace::{EntryKind, Model, Role};

use super::gemv_mxfp8_v2::ze_compile_pair;
use crate::top_k::KILL;

const NAME: &str = "intel_top_k";
const OFF: &str = "intel_top_k:on=0";
/// Rows, width and picks of the served router.
const ROUTER: [usize; 3] = [4, 512, 10];

fn graph([rows, width, k]: [usize; 3]) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows as u64),
        Dim::bounded(Context, width as u64),
        Dim::fixed(TopK, k as u64),
    ]);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Context])]);
    m.finish([(Role::Tokens, &x.top_k(TopK))])
}

/// The plan of `dims` on `plat`, with `knob` parsed in.
fn plan(dims: [usize; 3], plat: impl Into<LowerPlatform>, bf16: bool, knob: &str) -> Plan {
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let mut dev = Device::default()
        .on(plat)
        .pinned(Pins::all(form).activations(form));
    if !knob.is_empty() {
        dev.knobs.parse(knob).expect("knob");
    }
    let sizes = [(Rows, dims[0] as u64), (Context, dims[1] as u64)];
    lower(&graph(dims), 0, &sizes, &dev).expect("plan")
}

fn chip(arch: &str) -> Platform {
    let mut plat = Platform::preset("intel", "0xe223").expect("preset");
    plat.arch = arch.into();
    plat
}

fn names(p: &Plan) -> Vec<&'static str> {
    p.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Fires on the chip only, with its knob and switch.
pub fn plan_gate() {
    for rows in [1, 4, 16, 2048] {
        for bf16 in [false, true] {
            let on = plan([rows, 512, 10], chip("0xe223"), bf16, "");
            assert_eq!(names(&on), [NAME], "rows={rows} bf16={bf16}");
            let off = plan([rows, 512, 10], chip("0xe223"), bf16, OFF);
            assert_eq!(names(&off).last(), Some(&"top_k"), "rows={rows}");
        }
    }
    let generic = |dims, arch| {
        let p = plan(dims, chip(arch), true, "");
        assert!(!names(&p).contains(&NAME), "{dims:?} {arch}");
    };
    generic(ROUTER, "0xe20b");
    // Wider than the registers, then more picks than lanes.
    generic([4, 513, 10], "0xe223");
    generic([4, 512, 33], "0xe223");
    generic([4, 512, 1], "0xe223");
    // SAFETY: each test runs in its own process.
    unsafe { std::env::set_var(KILL, "1") };
    generic(ROUTER, "0xe223");
    unsafe { std::env::remove_var(KILL) };
}

/// Built-ins of both kernels. A pthread stands for a lane.
const SHIM: &str = r#"
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint32_t uint; typedef uint16_t ushort; typedef uint8_t uchar; typedef uint64_t ulong;
typedef uint32_t u32; typedef uint64_t u64;
#define __attribute__(x)
#define global
#define __global
#define kernel
#define __kernel
static __thread uint t_id, t_group, t_lane;
static pthread_barrier_t g_bar;
static uint g_red[32];
#define get_global_id(d) t_id
#define get_group_id(d) t_group
#define get_sub_group_local_id() t_lane
static uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
#define f_asbits(v) as_uint(v)
#define get_local_id(d) 0u
static uint max(uint a, uint b) { return a > b ? a : b; }
static uint reduce(uint v, int high) {
    g_red[t_lane] = v;
    pthread_barrier_wait(&g_bar);
    for (uint l = 0; l < 32; l++) v = (g_red[l] > v) == high ? g_red[l] : v;
    pthread_barrier_wait(&g_bar);
    return v;
}
#define sub_group_reduce_max(v) reduce(v, 1)
#define sub_group_reduce_min(v) reduce(v, 0)
"#;

/// Runs both kernels and prints how many picks differ.
const DRIVER: &str = r#"
static uint g_rng = 0x5EED2901u;
static uint next_u32(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng;
}
/* Eight kinds of row, from full mantissas to nothing pickable. */
static uint draw(uint row, uint i) {
    uint a = next_u32(), special[4] = {0x7fc10000u, 0xff800000u, 0x7f800000u, 0x80000000u};
    switch (row % 8u) {
    case 0: return (a & 0x807fffffu) | (96u + next_u32() % 32u) << 23;
    case 1: return 0x3a000000u + (a % 7u << 16);      /* a few values, all tied */
    case 2: return a % 97u ? 0u : 0x3f000000u;        /* mostly zeros */
    case 3: return a % 128u ? 0xff800000u : a % 9u << 20;  /* fewer than k */
    case 4: return special[a >> 30];
    case 5: return (a & 1u) << 31 | (a & 0x7f0000u);  /* subnormals and both zeros */
    case 6: return 0x3b000000u;                       /* one tie across the row */
    default: return i % 3u ? 0xff800000u : 0x7fc10000u;
    }
}
static uint X32[ROWS * WIDTH], WANT[ROWS * K + 32], GOT[ROWS * K + 32];
static ushort X16[ROWS * WIDTH];
static void *lane_main(void *arg) {
    t_lane = (uint)(uintptr_t)arg;
    for (t_group = 0; t_group < ROWS; t_group++)
        intel_top_k(BF16 ? (uchar *)X16 : (uchar *)X32, GOT, ACTIVE, WIDTH, K, 7u, 9999u, BF16);
    return 0;
}
int main(void) {
    for (uint i = 0; i < ROWS * WIDTH; i++) {
        X32[i] = draw(i / WIDTH, i % WIDTH);
        if (BF16) { X16[i] = (ushort)(X32[i] >> 16); X32[i] = (uint)X16[i] << 16; }
    }
    memset(WANT, 0xA5, sizeof WANT); memset(GOT, 0xA5, sizeof GOT);
    uint span = WIDTH > K ? WIDTH : K;
    for (t_id = 0; t_id < ROWS * span; t_id++) GENERIC((float *)X32, WANT, ACTIVE, WIDTH, K, 7u, 9999u);
    pthread_t th[32];
    pthread_barrier_init(&g_bar, 0, 32);
    for (uintptr_t l = 0; l < 32; l++) pthread_create(&th[l], 0, lane_main, (void *)l);
    for (int l = 0; l < 32; l++) pthread_join(th[l], 0);
    uint bad = 0;
    for (uint i = 0; i < ROWS * K + 32; i++) bad += WANT[i] != GOT[i];
    printf("%u\n", bad);
    return 0;
}
"#;

/// Picks that differ from the generic kernel.
fn wrong([rows, width, k]: [usize; 3], active: usize, bf16: bool, edit: [&str; 2]) -> usize {
    let dims = [rows, width, k];
    let was = plan(dims, chip("0xe223"), false, OFF);
    let now = plan(dims, chip("0xe223"), bf16, "");
    let Source::Made(body) = was.steps[0].kernel.source() else {
        panic!("the generic kernel is generated");
    };
    let Source::Fixed { text, .. } = now.steps[0].kernel.source() else {
        panic!("the thread kernel is fixed text");
    };
    let text = text[Backend::Intel];
    assert!(text.contains(edit[0]), "the control edits nothing");
    // The kernel itself, past the shared helpers.
    let generic = body.text().render(Dialect::OpenCl);
    let from = generic.rfind("kernel void").expect("one kernel");
    let src = format!(
        "{SHIM}{}\n{}\n#define ROWS {rows}u\n#define WIDTH {width}u\n#define K {k}u\n\
         #define ACTIVE {active}u\n#define BF16 {}u\n#define GENERIC {}\n{DRIVER}",
        &generic[from..],
        text.replace(edit[0], edit[1]),
        u32::from(bf16),
        was.steps[0].kernel.entry()
    );
    let dir = Scratch::new("top-k");
    let (file, bin) = (dir.join("host.c"), dir.join("host"));
    std::fs::write(&file, src).expect("host text");
    let out = Command::new("clang")
        .args(["-O2", "-w", "-pthread", "-o"])
        .args([&bin, &file])
        .output()
        .expect("clang");
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "clang: {log}");
    let ran = Command::new(&bin).output().expect("host program");
    assert!(ran.status.success(), "host program {}", ran.status);
    let count = String::from_utf8_lossy(&ran.stdout);
    count.trim().parse().expect("a count")
}

/// Equal to the generic kernel with ties, and never blind.
pub fn host_parity() {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping");
        return;
    }
    let same = ["key[j] > best", "key[j] > best"];
    for (dims, active) in [
        ([40, 512, 10], 40),
        ([1, 512, 10], 1),
        // Fewer rows than planned, a ragged width, both limits.
        ([16, 512, 8], 11),
        ([16, 333, 32], 16),
        ([16, 64, 2], 16),
        // More picks than entries.
        ([16, 5, 9], 16),
    ] {
        for bf16 in [false, true] {
            assert_eq!(wrong(dims, active, bf16, same), 0, "{dims:?} bf16={bf16}");
        }
    }
    // Ties go to a later slot, then a later lane.
    for edit in [
        ["key[j] > best", "key[j] >= best"],
        [
            "reduce_min(best == top ? mine : 0xffffffffu)",
            "reduce_max(best == top ? mine : 0u)",
        ],
    ] {
        let bad = wrong([40, 512, 10], 40, true, edit);
        assert!(bad > 20, "blind to {}: {bad}", edit[1]);
    }
}

/// Compiles for the chip without spills or shared memory.
pub fn compile_gate() {
    let p = plan(ROUTER, chip("0xe223"), true, "");
    let Source::Fixed { text, .. } = p.steps[0].kernel.source() else {
        panic!("the thread kernel is fixed text");
    };
    ze_compile_pair(text[Backend::Intel], NAME, "top-k-ze", 0, 32);
}

/// Equal picks on a card, with both kernels' times.
pub fn device_parity() {
    let (settings, plat) = super::intel_gpu();
    let mut noise = Noise(77);
    for (dims, bf16) in [
        ([1, 512, 10], true),
        ([4, 512, 10], true),
        ([16, 512, 10], true),
        ([2048, 512, 10], true),
        ([4, 512, 10], false),
        ([7, 333, 32], false),
    ] {
        let [rows, width, _] = dims;
        // Coarse values tie often and keep their bf16 bits.
        let vals = (0..rows * width).map(|i| match i / width % 2 {
            0 => (noise.draw() * 16.0).round() / 16.0,
            _ => f32::from_bits(noise.draw().to_bits() & 0xffff_0000),
        });
        let x = Tensor::f32(vec![rows, width], vals.collect());
        let want = run(&graph(dims), &[], 0, std::slice::from_ref(&x)).expect("reference");
        let mut took = [0u128; 2];
        for (knob, us) in ["", OFF].into_iter().zip(&mut took) {
            let p = plan(dims, plat.clone(), bf16, knob);
            assert_eq!(names(&p).contains(&NAME), knob.is_empty(), "{dims:?}");
            let mut runner = open(p, &settings).expect("runner");
            let mut times = Vec::new();
            for _ in 0..200 {
                let start = Instant::now();
                let got = runner.run(&[x.view()]).expect("launch").remove(0);
                times.push(start.elapsed().as_micros());
                assert_eq!(got, want[0], "{dims:?} bf16={bf16} {knob}");
            }
            times.sort_unstable();
            *us = times[times.len() / 2];
        }
        println!(
            "top_k {dims:?} bf16={bf16}: {} us, generic {} us",
            took[0], took[1]
        );
    }
}
