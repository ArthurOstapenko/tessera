//! Shared builders for Intel Xe2 rule and parity tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Role};
use tessera_interp::{Store, Tensor, run, run_kept};
pub use tessera_lower::form::named;
pub use tessera_lower::{Device, Pins};
use tessera_lower::{Limits, Pick, Settings, Shape, View, lower};
use tessera_run::{Run, open};
pub use tessera_testkit::Noise;
pub use tessera_testkit::graphs::{linear, ragged_delta, with_stage};
use tessera_testkit::{cosine_f32, delta_inputs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn b70_limits(group_bytes: usize) -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = group_bytes;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

fn b70() -> Platform {
    b70_limits(64 << 10)
}

pub fn b70_platform() -> Platform {
    b70_limits(128 * 1024)
}

fn plan_of(g: &Graph, rows: u64) -> tessera_lower::Plan {
    let dev = Device::default().on(b70());
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

pub fn picks(g: &Graph, rows: u64) -> Vec<String> {
    plan_of(g, rows)
        .steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

pub fn across(g: &Graph, rows: u64) -> usize {
    match plan_of(g, rows).steps[0].launches()[0].shape {
        Shape::Grid { across, .. } => across,
        _ => panic!("delta runs a grid"),
    }
}

pub fn conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let ids = TensorType::new([Rows], DType::U32);
    let tok = TensorType::new([Rows, Hidden], DType::F32);
    let [x, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: tok,
            },
            Port {
                role: Role::Slots,
                ty: ids.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids,
            },
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let hist = (taps - 1) * dilation;
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(hist),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let out = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

pub fn intel_gpu() -> (Settings, tessera_gpukit::LowerPlatform) {
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    (settings, plat)
}

pub fn check_linear_parity(
    dev: &Device,
    settings: &Settings,
    prefix: &str,
    forms: &[(&str, f32)],
    shapes: &[(u64, usize, usize)],
    seed: u64,
    max_rows: u64,
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &(fname, tol) in forms {
        let form = named(fname).unwrap();
        let dev = dev.clone().pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix)),
                "{fname} {m}x{n}x{k} got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let x = Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(
                cos >= tol,
                "{prefix} {fname} {m}x{n}x{k}: cos={cos} max_abs={diff}"
            );
        }
    }
}

/// Runs ragged GDN batches against the exact CPU recurrence.
pub fn check_delta_parity(
    dev: &Device,
    settings: &Settings,
    seqs: u64,
    dims: [u64; 4],
    batches: &[(Vec<u32>, Vec<u32>)],
    seed: u64,
    tol: f32,
) {
    let [_, _, dk, _] = dims;
    let g = ragged_delta(seqs, dims, 32);
    let mut draws = Noise(seed);
    let mut store = Store::default();
    let mut runner: Option<Box<dyn Run>> = None;
    for (slots, pos) in batches {
        let n = slots.len();
        let inputs = delta_inputs(dims, slots.clone(), pos.clone(), &mut draws);
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
        let plan = lower(&g, 0, &[(Seqs, seqs), (Rows, n as u64)], dev).unwrap();
        let want_entry = match (dk, n as u64) {
            (64, _) => "intel_delta_64",
            (_, rows) if rows <= 16 => "intel_delta_dec_128",
            _ => "intel_delta_128",
        };
        assert!(
            plan.steps.iter().any(|s| &*s.kernel.entry() == want_entry),
            "{want_entry} at rows {n}"
        );
        let r = match runner.as_mut() {
            Some(r) => {
                r.replan(&plan).unwrap();
                r
            }
            None => runner.insert(open(plan, settings).unwrap()),
        };
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < tol, "delta {dk} n={n}: off {off:e}");
    }
}

const STEP4_HEAD: &str = r#"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned uint;
#define local
static inline float4 vload4(int o, const float *p) {
    float4 v = {p[4 * o], p[4 * o + 1], p[4 * o + 2], p[4 * o + 3]};
    return v;
}
static inline float4 fma4(float4 a, float4 b, float4 c) {
    return a * b + c;
}
#define fma(a, b, c) fma4((a), (b), (c))
static float g_lane_val[16];
static pthread_mutex_t g_bar_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bar_cv = PTHREAD_COND_INITIALIZER;
static int g_bar_cnt = 0, g_bar_gen = 0;
static inline void lane_bar_wait(void) {
    pthread_mutex_lock(&g_bar_mu);
    int gen = g_bar_gen;
    if (++g_bar_cnt == 16) {
        g_bar_cnt = 0;
        g_bar_gen++;
        pthread_cond_broadcast(&g_bar_cv);
    } else {
        while (gen == g_bar_gen) {
            pthread_cond_wait(&g_bar_cv, &g_bar_mu);
        }
    }
    pthread_mutex_unlock(&g_bar_mu);
}
static __thread int g_lane = -1;
static inline float sub_group_shuffle_xor(float x, unsigned m) {
    g_lane_val[g_lane] = x;
    lane_bar_wait();
    float r = g_lane_val[g_lane ^ (int)m];
    lane_bar_wait();
    return r;
}
"#;

const STEP4_DRIVER: &str = r#"
#define LANES 16
#define I_PER 8
#define DK 128
#define COLS 4
typedef struct {
    int id;
    float4 s[I_PER];
    float k[I_PER];
    float q[I_PER];
} Lane;
static float4 g_v;
static float g_fade, g_beta, g_scale;
static float4 g_out[LANES];
static void *lane_run(void *arg) {
    Lane *lane = arg;
    g_lane = lane->id;
    g_out[g_lane] = idl_step4(lane->s, lane->k, lane->q, g_v, g_fade, g_beta, g_scale, I_PER);
    return 0;
}
static unsigned rng = 12345u;
static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return (float)(rng >> 8) / 16777216.0f - 0.5f;
}
static double span_diff(double a, double b) {
    return a > b ? a - b : b - a;
}
int main(void) {
    static float sg[DK][COLS];
    static double ref[DK][COLS];
    float k[DK], q[DK], v[COLS];
    float fade = 0.9f + 0.05f * frand();
    float beta = 0.5f + 0.25f * (frand() + 1.0f);
    float scale = 0.088f;
    for (int i = 0; i < DK; i++) {
        k[i] = frand();
        q[i] = frand();
        for (int c = 0; c < COLS; c++) {
            sg[i][c] = frand();
            ref[i][c] = (double)sg[i][c];
        }
    }
    for (int c = 0; c < COLS; c++) {
        v[c] = frand();
    }
    g_v = (float4){v[0], v[1], v[2], v[3]};
    g_fade = fade;
    g_beta = beta;
    g_scale = scale;
    double chg[COLS], want[COLS];
    for (int c = 0; c < COLS; c++) {
        double p = 0.0;
        for (int i = 0; i < DK; i++) {
            ref[i][c] *= (double)fade;
            p += ref[i][c] * (double)k[i];
        }
        chg[c] = ((double)v[c] - p) * (double)beta;
    }
    for (int i = 0; i < DK; i++) {
        for (int c = 0; c < COLS; c++) {
            ref[i][c] += (double)k[i] * chg[c];
        }
    }
    for (int c = 0; c < COLS; c++) {
        double r = 0.0;
        for (int i = 0; i < DK; i++) {
            r += ref[i][c] * (double)q[i];
        }
        want[c] = r * (double)scale;
    }
    Lane lanes[LANES];
    pthread_t th[LANES];
    for (int l = 0; l < LANES; l++) {
        lanes[l].id = l;
        for (int u = 0; u < I_PER; u++) {
            float *srow = sg[l * I_PER + u];
            lanes[l].s[u] = (float4){srow[0], srow[1], srow[2], srow[3]};
            lanes[l].k[u] = k[l * I_PER + u];
            lanes[l].q[u] = q[l * I_PER + u];
        }
    }
    for (int l = 0; l < LANES; l++) {
        pthread_create(&th[l], 0, lane_run, &lanes[l]);
    }
    for (int l = 0; l < LANES; l++) {
        pthread_join(th[l], 0);
    }
    float got[COLS];
    got[0] = g_out[0].x;
    got[1] = g_out[0].y;
    got[2] = g_out[0].z;
    got[3] = g_out[0].w;
    double worst_out = 0.0, worst_state = 0.0;
    for (int c = 0; c < COLS; c++) {
        double d = span_diff((double)got[c], want[c]);
        if (d > worst_out) {
            worst_out = d;
        }
    }
    for (int l = 0; l < LANES; l++) {
        for (int u = 0; u < I_PER; u++) {
            float *srow = (float *)&lanes[l].s[u];
            for (int c = 0; c < COLS; c++) {
                double d = span_diff((double)srow[c], ref[l * I_PER + u][c]);
                if (d > worst_state) {
                    worst_state = d;
                }
            }
        }
    }
    printf("step4 cpu out_max_abs=%.3e state_max_abs=%.3e\n", worst_out, worst_state);
    if (worst_out > 1e-3 || worst_state > 1e-3) {
        return 1;
    }
    return 0;
}
"#;

/// Rewrites multi-arg vector constructors into compound literals.
fn fix_constructors(body: &str) -> String {
    let b = body.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"(float4)(") {
            let open = i + 8;
            let (mut depth, mut comma, mut j) = (0, false, open);
            while j < b.len() {
                match b[j] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    b',' if depth == 1 => comma = true,
                    _ => {}
                }
                j += 1;
            }
            if comma {
                out.push_str("(float4){");
                out.push_str(&body[open + 1..j]);
                out.push('}');
                i = j + 1;
                continue;
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// Guards the loop 4 swizzle pairing in `idl_step4`.
fn check_step4_swizzles() {
    let step = include_str!("delta.kernel")
        .split("#define IDL_SIG")
        .next()
        .unwrap();
    let lanes = ["x", "y", "z", "w"];
    let mut pairs = 0usize;
    for line in step
        .lines()
        .filter(|l| l.contains("k4.") || l.contains("q4."))
    {
        for (at, _) in line.match_indices("S[g + ") {
            if !line[at..].contains("4.") {
                continue;
            }
            let idx: usize = line[at + 6..]
                .split_once('u')
                .map(|(n, _)| n.parse().unwrap())
                .unwrap();
            let letter = line[at..].split_once("4.").map(|(_, r)| &r[..1]).unwrap();
            assert_eq!(
                lanes.iter().position(|s| *s == letter).unwrap(),
                idx % 4,
                "{line}"
            );
            pairs += 1;
        }
    }
    assert!(pairs >= 12, "step4 swizzle pairs {pairs}");
}

/// Compiles `idl_step4` and runs it on the CPU.
pub fn check_step4_cpu(dir: &std::path::Path) {
    let src = include_str!("delta.kernel");
    let start = src
        .find("static inline float idl_grp_sum")
        .expect("grp sum");
    let end = src.find("#define IDL_SIG").expect("sig macro");
    let body = fix_constructors(&src[start..end]);
    let dir = dir.join(format!("tessera-step4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = dir.join("step4.c");
    std::fs::write(&c, format!("{STEP4_HEAD}{body}{STEP4_DRIVER}")).unwrap();
    let bin = dir.join("step4");
    let mut built = false;
    for cc in ["clang", "icx", "/opt/intel/oneapi/compiler/latest/bin/icx"] {
        if let Ok(out) = std::process::Command::new(cc)
            .arg(&c)
            .arg("-O2")
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .arg("-lpthread")
            .output()
            && out.status.success()
        {
            built = true;
            break;
        }
    }
    assert!(built, "clang builds the step4 harness");
    let run = std::process::Command::new(&bin).output().unwrap();
    let text = String::from_utf8_lossy(&run.stdout);
    let _ = std::fs::remove_dir_all(&dir);
    println!("{text}");
    assert!(
        run.status.success(),
        "step4 diverged: {text}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    check_step4_swizzles();
}
