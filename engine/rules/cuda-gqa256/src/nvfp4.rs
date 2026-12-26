//! Dense NVFP4 weights with a shared FP32 scale.

use tessera_cuda_linear::check_grid;
use tessera_device::{Backend, MatmulSite, flag, match_matmul, needs};
use tessera_graph::Order;
use tessera_linear::Projections;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, T, Tree, load_key,
};

tessera_lower::rule::register! {
    [tessera_lower::module::HEADERS]: ByName<tessera_lower::module::Header>,
    "cuda-gqa256/linear_util.cuh" => tessera_lower::module::Header {
        krate: tessera_lower::module::home(file!()),
        file: "linear_util.cuh",
        raw: tessera_cuda_linear::LINEAR_UTIL[0].1,
    }
}

const SK_MAX_SPLITS: usize = 8;
const SK_MAX_BYTES: usize = 8 * 1024 * 1024;

tessera_lower::knob_table! {
    kernel "nvfp4_route" as Route;
    mma_rows = 5, knob 1..=4294967295;
    mma_rows = 2, chip "sm_121";
    sk_target = 0, knob 0..=1024;
    sk_min_k = 2048, knob 512..=65536;
}

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        kernel "nvfp4";
        abstract {}
        concrete {
            multi: NV4_MULTI = 0, knob 0..=1;
            a4: NV4_A4 = 0, knob 0..=1;
            warps: NV4_WARPS = 4, knob 1..=16;
            rows: NV4_ROWS = 1, knob 1..=4;
            tiles: NV4_TILES = 1, knob 1..=8;
            kwarps: NV4_KWARPS = 1, knob 1..=8;
            ntiles: NV4_NTILES = 1, knob 1..=4;
            evict: NV4_EVICT = 0, knob 0..=2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "multi", "a4", "warps", "rows", "tiles", "kwarps", "ntiles", "evict",
        ]
    }

    pub(super) fn eff_kwarps(tune: Tune) -> usize {
        let (w, kw) = (tune.warps(), tune.kwarps());
        if w.is_multiple_of(kw) { kw } else { 1 }
    }

    pub(super) fn cols_cta(tune: Tune) -> usize {
        tune.warps() / eff_kwarps(tune)
    }

    pub(super) fn pick_sk(
        m: usize,
        n: usize,
        k: usize,
        cols: usize,
        kw: usize,
        target: usize,
        min_k: usize,
    ) -> usize {
        if target == 0 || k < min_k || !k.is_multiple_of(64) {
            return 1;
        }
        let base_ctas = n.div_ceil(cols);
        if base_ctas >= target {
            return 1;
        }
        let max_k = (k / 64) / (8 * kw).max(1);
        let max_mem = SK_MAX_BYTES / m.saturating_mul(n).saturating_mul(4).max(1);
        let cap = max_k.min(max_mem).min(SK_MAX_SPLITS);
        if cap < 2 {
            return 1;
        }
        target.div_ceil(base_ctas).clamp(1, cap)
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let site = match_matmul(tree, at, "nvfp4", 16)?;
        let (m, k) = (site.m, site.k);
        let target = Target {
            rows: m as u64,
            chip: &tree.chip,
        };
        let exact = tree.compute_at(at) == Compute::Exact;
        let mut tune = port.tune(&tree.knobs, &target);
        if exact {
            // Preserve base single-K-warp reduction order on Compute::Exact.
            (tune.0).0[5] = Some(1);
        }
        let route = Route::at(&tree.knobs, target);
        let calibrated = tune.a4() != 0
            && tree.compute_at(at) == Compute::Bf16
            && k.is_multiple_of(64)
            && matches!(target.chip, "sm_120" | "sm_121" | "sm_120a" | "sm_121a");
        let scale = calibrated
            .then(|| tree.input_scale(site.w_t))
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0);
        let mma =
            scale.is_some() || (m >= route.mma_rows() && tree.compute_at(at) == Compute::Bf16);
        let align = if mma { 8 * tune.ntiles() } else { 8 };
        let group = Projections::from_site(&site, tree, at, (tune.multi() != 0).then_some(align));
        let n = group.checked_width(m, k)?;
        let flags = flag(site.x_bf16, 1) | flag(site.y_bf16, 2);
        let widths = group.widths();
        if !exact && !mma && widths[1] == 0 {
            let sk = pick_sk(
                m,
                n,
                k,
                cols_cta(tune),
                eff_kwarps(tune),
                route.sk_target(),
                route.sk_min_k(),
            );
            if sk > 1
                && let Some(drafts) = try_sk(m, n, k, sk, flags, &site, tune)
            {
                return Some(Ok(drafts));
            }
        }
        let kernel = Nv4 {
            widths,
            weight_bytes: group.weight_bytes(site.form, k),
            m,
            n,
            k,
            form: site.form,
            scale,
            mma,
            flags,
            tune,
        };
        check_grid(kernel.grid())?;
        if let Some(scale) = scale {
            let groups = m * k / 16;
            u32::try_from(groups).ok()?;
            let pack = Pack {
                groups,
                scale,
                bf: site.x_bf16,
                tune,
            };
            let words = groups / 4 * 9;
            return Some(Ok(vec![
                Draft::new(pack, [site.x_t], words),
                group.draft(kernel, Read::Draft(0), m),
            ]));
        }
        Some(Ok(vec![group.draft(kernel, Read::Node(site.x_t), m)]))
    }
}

fn try_sk(
    m: usize,
    n: usize,
    k: usize,
    sk: usize,
    flags: u32,
    site: &MatmulSite,
    tune: base::Tune,
) -> Option<Vec<Draft>> {
    let mn = m.checked_mul(n)?;
    let part = mn.checked_mul(sk)?;
    u32::try_from(mn).ok()?;
    part.checked_mul(4)?;
    let stage = Sk {
        m,
        n,
        k,
        sk,
        flags,
        weight_bytes: site.form.bytes(n * k),
        form: site.form,
        tune,
    };
    let red = SkRed {
        mn,
        sk,
        flags,
        form: site.form,
        tune,
    };
    check_grid(stage.grid())?;
    check_grid(red.grid())?;
    Some(vec![
        Draft::new(stage, [site.x_t, site.w_t], part),
        Draft::new(red, [Read::Draft(0), Read::Node(site.w_t)], mn),
    ])
}

tessera_lower::kernel_module! {
    file = "nvfp4.cu",
    base = base,
    rule = "cuda_nvfp4_mm",
    over = [
        rows = 2, rows 2..=2;
        rows = 4, rows 3..=4294967295;
        tiles = 2, rows 17..=32;
        tiles = 4, rows 33..=64;
        tiles = 8, rows 65..=4294967295;
        evict = 1, rows 1..=1, chip "sm_121";
        kwarps = 4, rows 1..=1, chip "sm_121";
        warps = 8, rows 17..=4294967295, chip "sm_121";
        ntiles = 2, rows 5..=4294967295, chip "sm_121";
        tiles = 4, rows 65..=4294967295, chip "sm_121";
    ],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_mm",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs { bf16_tile: self.mma, mxfp8_tile: self.scale.is_some(), ..needs(Backend::Cuda, self.smem(), self.tune.warps() * 32) },
    accepts = weight_x_accepts(input.min(1), self.scale.is_none() && self.flags & 1 != 0, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    emits_at = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source(self.tune, if self.scale.is_some() { "tessera_nvfp4_a4" } else if self.mma { "tessera_nvfp4_mma" } else { "tessera_nvfp4_mm" }),
    launches = launches(Projections::launch(step, [self.m, self.k], self.widths, self.flags, self.tune.multi() != 0, self.grid()), self.scale),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.widths, self.k, self.flags, self.mma, self.scale.is_some(), self.tune)),
)]
struct Nv4 {
    widths: [usize; 4],
    weight_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mma: bool,
    scale: Option<f32>,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl Nv4 {
    fn smem(&self) -> usize {
        if self.scale.is_some() {
            2 * 16 * self.tune.tiles() * 9 * 4
        } else if self.mma {
            2 * 16 * self.tune.tiles() * 32 * 4
        } else if base::eff_kwarps(self.tune) > 1 {
            self.tune.warps() * self.tune.rows() * 4
        } else {
            0
        }
    }

    fn grid(&self) -> Shape {
        let warps = self.tune.warps();
        let grid = if self.mma {
            let rows = 16 * self.tune.tiles();
            let cols = 8 * self.tune.ntiles();
            (self.n.div_ceil(warps * cols), self.m.div_ceil(rows))
        } else {
            (
                self.n.div_ceil(base::cols_cta(self.tune)),
                self.m.div_ceil(self.tune.rows()),
            )
        };
        Shape::grid(grid, warps * 32)
    }

    fn traffic(&self) -> Load {
        let group = self.tune.warps() * 32;
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let y = if self.flags & 2 != 0 { 2 } else { 4 };
        let tiles_m = self.tune.tiles();
        let ntiles = self.tune.ntiles();
        let rows = self.tune.rows();
        let kw = base::eff_kwarps(self.tune);
        let mut trip = Ops {
            fresh: 1.0,
            ..Ops::default()
        };
        let (stride, loads, bytes, ctas) = if self.scale.is_some() {
            trip.int = (12 * ntiles) as f64;
            let ctas =
                self.n.div_ceil(self.tune.warps() * 8 * ntiles) * self.m.div_ceil(16 * tiles_m);
            (
                64,
                3 * ntiles + 3 * tiles_m,
                9 * ntiles + 12 * tiles_m,
                ctas,
            )
        } else if self.mma {
            trip.float = (4 * ntiles) as f64;
            trip.int = (12 * ntiles) as f64;
            trip.e4m3 = ntiles as f64;
            let ctas =
                self.n.div_ceil(self.tune.warps() * 8 * ntiles) * self.m.div_ceil(16 * tiles_m);
            if self.k.is_multiple_of(64) {
                (
                    64,
                    3 * ntiles + 4 * tiles_m,
                    9 * ntiles + 16 * tiles_m,
                    ctas,
                )
            } else {
                (
                    16,
                    3 * ntiles + 4 * tiles_m,
                    3 * ntiles + 8 * x * tiles_m,
                    ctas,
                )
            }
        } else {
            trip.float = (16 + 16 * rows) as f64;
            trip.int = 8.0;
            trip.e4m3 = 1.0;
            let ctas = self.n.div_ceil(base::cols_cta(self.tune)) * self.m.div_ceil(rows);
            let x_loads = if self.flags & 1 != 0 {
                2 * rows
            } else {
                4 * rows
            };
            (512 * kw, 3 + x_loads, 9 + 16 * x * rows, ctas)
        };
        trip.loads = loads as f64;
        trip.width = bytes as f64 / trip.loads;
        if self.mma {
            let k_mul = if self.k.is_multiple_of(64) { 4 } else { 1 };
            trip.bf16_flops = (128 * tiles_m * ntiles * k_mul) as f64;
        }
        let bytes_per_group = if self.scale.is_some() { 9 } else { 16 * x };
        let bytes_x = self.m * self.k / 16 * bytes_per_group;
        Load {
            group,
            threads: ctas * group,
            trips: if !self.mma && kw > 1 {
                self.k as f64 / stride as f64
            } else {
                self.k.div_ceil(stride) as f64
            },
            trip,
            reads: vec![self.weight_bytes as f64, bytes_x as f64],
            written: (y * self.m * self.n) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

fn launches(mut launch: Launch, scale: Option<f32>) -> Vec<Launch> {
    if let Some(s) = scale {
        launch.args.push(Arg::value(&s));
    }
    vec![launch]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_sk",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.14,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.tune.warps() * 32),
    accepts = weight_x_accepts(input, self.flags & 1 != 0, self.form, form),
    emits = x_accepts(false, form),
    source = PORT.source(self.tune, "tessera_nvfp4_sk"),
    launches = vec![Launch::plain(step, &[self.m, self.n, self.k, self.flags as usize, self.sk], self.grid())],
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.n, self.k, self.sk, self.flags, self.tune)),
)]
struct Sk {
    m: usize,
    n: usize,
    k: usize,
    sk: usize,
    flags: u32,
    weight_bytes: usize,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl Sk {
    fn smem(&self) -> usize {
        if base::eff_kwarps(self.tune) > 1 {
            self.tune.warps() * self.tune.rows() * 4
        } else {
            0
        }
    }

    fn grid(&self) -> Shape {
        let grid = (
            self.n.div_ceil(base::cols_cta(self.tune)),
            self.m.div_ceil(self.tune.rows()) * self.sk,
        );
        Shape::grid(grid, self.tune.warps() * 32)
    }

    fn traffic(&self) -> Load {
        let group = self.tune.warps() * 32;
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let rows = self.tune.rows();
        let kw = base::eff_kwarps(self.tune);
        let ctas = self.n.div_ceil(base::cols_cta(self.tune)) * self.m.div_ceil(rows) * self.sk;
        let x_loads = if self.flags & 1 != 0 {
            2 * rows
        } else {
            4 * rows
        };
        let loads = 3 + x_loads;
        let bytes = 9 + 16 * x * rows;
        let trip = Ops {
            fresh: 1.0,
            float: (16 + 16 * rows) as f64,
            int: 8.0,
            e4m3: 1.0,
            loads: loads as f64,
            width: bytes as f64 / loads as f64,
            ..Ops::default()
        };
        Load {
            group,
            threads: ctas * group,
            trips: self.k.div_ceil(512 * kw * self.sk) as f64,
            trip,
            reads: vec![self.weight_bytes as f64, (self.m * self.k * x) as f64],
            written: (4 * self.m * self.n * self.sk) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_sk_red",
    sizes = [self.mn, self.sk],
    work = self.mn as f64 * self.sk as f64,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, self.tune.warps() * 32),
    accepts = weight_x_accepts(input, false, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source(self.tune, "tessera_nvfp4_red"),
    launches = vec![Launch::plain(step, &[self.mn, self.sk, self.flags as usize], self.grid())],
    shape = self.grid(),
)]
struct SkRed {
    mn: usize,
    sk: usize,
    flags: u32,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl SkRed {
    fn grid(&self) -> Shape {
        let threads = self.tune.warps() * 32;
        Shape::grid((self.mn.div_ceil(threads), 1), threads)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_pack",
    sizes = [self.groups],
    work = self.groups as f64 * 16.0,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, self.tune.warps() * 32),
    accepts = x_accepts(self.bf, form),
    emits = x_accepts(false, form),
    source = PORT.source(self.tune, "tessera_nvfp4_pack"),
    launches = launches(Launch::plain(step, &[self.groups, usize::from(self.bf)], self.grid()), Some(self.scale)),
    shape = self.grid(),
)]
struct Pack {
    groups: usize,
    scale: f32,
    bf: bool,
    tune: base::Tune,
}

impl Pack {
    fn grid(&self) -> Shape {
        let threads = self.tune.warps() * 32;
        Shape::grid((self.groups.div_ceil(threads), 1), threads)
    }
}
