//! Bits, distances and times of both kernels on a card.

use std::collections::BTreeSet;

use tessera_lower::{Backend, Pick, Settings};
use tessera_mem::{DType, Tensor};
use tessera_run_device::{Run, open};

use super::{Data, LAUNCHES, OFF, Product, TOP, four_cards, same_bits, spread};

/// Token rows of the timed launches.
const TIMED: [usize; 9] = [1, 2, 3, 4, 8, 16, 32, 64, 512];
/// Busy seconds that raise the clock, then counted passes.
const WARM: f64 = 0.1;
const SAMPLES: usize = 15;

/// A product whose weights stay on the card.
struct Bench {
    run: Box<dyn Run>,
    p: Product,
}

impl Bench {
    fn open(p: Product, d: &Data) -> Self {
        let settings = Settings {
            backend: Pick::Gpu(Backend::Intel),
            ..Settings::default()
        };
        let plan = p.plan(d.ids.len() / TOP, None);
        let mut run = open(plan, &settings).expect("a card");
        run.load_packed(0, &d.w).expect("weights");
        Self { run, p }
    }

    /// The outputs of one launch over `ids`.
    fn outputs(&mut self, d: &Data, ids: &[u32], knob: Option<&str>) -> Vec<f32> {
        let rows = ids.len() / TOP;
        let plan = self.p.plan(rows, knob);
        assert_eq!(self.p.step(&plan).is_some(), knob.is_none(), "{knob:?}");
        self.run.replan(&plan).expect("a plan");
        let fed = inputs(&self.p, d, rows, ids);
        let views: Vec<_> = fed.iter().map(Tensor::view).collect();
        let out = self.run.run(&views).expect("a launch").remove(0);
        out.view().to_f32().expect("floats")
    }

    /// Median kernel microseconds of a launch, weights uncached.
    fn time(&mut self, d: &Data, rows: usize, knob: Option<&str>) -> f64 {
        // One pass reads more experts than fit in the caches.
        let sheets = (64 / rows).clamp(1, 8);
        let plan = self.p.sheets(sheets, rows, knob);
        self.run.replan(&plan).expect("a plan");
        let ids = 0..sheets * rows * TOP;
        let ids: Vec<_> = ids.map(|i| (i * 181 % self.p.count) as u32).collect();
        let fed = inputs(&self.p, d, rows, &ids);
        let views: Vec<_> = fed.iter().map(Tensor::view).collect();
        self.run.feed(&views).expect("inputs");
        self.run.profiling(true);
        // The host does nothing else, so the card stays busy.
        let mut pass = || {
            self.run.submit(0..plan.steps.len()).expect("launches");
            let spent = self.run.take_profile().expect("a profile").spent;
            spent.values().map(|s| s.seconds).sum::<f64>()
        };
        let mut busy = 0.0;
        while busy < WARM {
            busy += pass();
        }
        let mut took = [0.0; SAMPLES].map(|_: f64| pass());
        self.run.profiling(false);
        took.sort_unstable_by(f64::total_cmp);
        took[SAMPLES / 2] * 1e6 / sheets as f64
    }
}

/// The first rows of `d`, then each launch's `ids`.
fn inputs(p: &Product, d: &Data, rows: usize, ids: &[u32]) -> Vec<Tensor> {
    let real = |shape: Vec<usize>, from: &[f32]| {
        let vals = &from[..shape.iter().product()];
        let bytes = vals.iter().flat_map(|v| v.to_le_bytes());
        match p.bf16 {
            false => Tensor::f32(shape, vals.to_vec()),
            true => {
                let high = bytes.enumerate().filter(|(i, _)| i % 4 >= 2);
                let high: Vec<u8> = high.map(|(_, b)| b).collect();
                Tensor::from_bytes(shape, DType::Bf16, &high)
            }
        }
    };
    let mut fed = match p.mix {
        true => vec![
            real(vec![rows, TOP, p.k], &d.x),
            real(vec![rows, TOP], &d.gates),
        ],
        false => vec![real(vec![rows, p.k], &d.x)],
    };
    let sheets = ids.chunks(rows * TOP);
    fed.extend(sheets.map(|ids| Tensor::u32(vec![rows, TOP], ids.to_vec())));
    fed
}

/// Every row has the reference's bits in every launch.
pub fn rows_agree() {
    for bf16 in [false, true] {
        for p in four_cards(64, bf16) {
            let d = p.data(64, 77, true);
            let (want, mut bench) = (p.expected(&d), Bench::open(p, &d));
            for rows in LAUNCHES.into_iter().chain([64]) {
                let got = bench.outputs(&d, &d.ids[..rows * TOP], None);
                same_bits(
                    &got,
                    &want[..rows * p.outs()],
                    &format!("{p:?} at {rows} rows"),
                );
            }
            println!("{p:?}: the reference's bits at 1 to 64 rows");
        }
    }
}

/// The card's tanh may round the other way once.
pub fn clamp_agrees() {
    let [up, _] = four_cards(64, true);
    let p = Product { clamp: true, ..up };
    let d = p.data(16, 78, true);
    let got = Bench::open(p, &d).outputs(&d, &d.ids, None);
    let want = p.expected(&d);
    let steps = |(a, b): (&f32, &f32)| (a.to_bits() >> 16).abs_diff(b.to_bits() >> 16);
    let far = got.iter().zip(&want).map(steps);
    let (off, most) = far.fold((0, 0), |(n, m), s| (n + usize::from(s > 0), m.max(s)));
    println!(
        "clamped: {off} of {} values off, by {most} bf16 steps",
        want.len()
    );
    assert!(most <= 1, "{most} steps");
}

/// Both kernels against exact sums.
pub fn print_distances() {
    let [_, p] = four_cards(64, false);
    let d = p.data(16, 79, false);
    let (exact, mut bench) = (p.exact(&d), Bench::open(p, &d));
    let [new, old] = [None, Some(OFF)].map(|k| spread(&bench.outputs(&d, &d.ids, k), &exact));
    println!("rms distance to exact sums: {new:.3e}, generic kernel {old:.3e}");
    assert!(new <= old, "{new:e} against {old:e}");
}

/// Every expert of a whole matrix, in one launch.
pub fn experts_agree() {
    for p in four_cards(512, true) {
        let rows = p.count.div_ceil(TOP);
        let mut d = p.data(rows, 80, false);
        let odd = (0..rows * TOP).map(|i| (i * 181 % p.count) as u32);
        d.ids = odd.collect();
        assert_eq!(d.ids.iter().collect::<BTreeSet<_>>().len(), p.count);
        let (want, mut bench) = (p.expected(&d), Bench::open(p, &d));
        let whole = bench.outputs(&d, &d.ids, None);
        same_bits(&whole, &want, &format!("{p:?} at {rows} rows"));
        // Two experts swapped must show in their rows alone.
        let (mut ids, last) = (d.ids.clone(), rows * TOP - 1);
        ids.swap(0, last);
        let got = bench.outputs(&d, &ids, None);
        let pairs = got.chunks(p.n).zip(want.chunks(p.n)).enumerate();
        let off: Vec<_> = pairs.filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
        assert_eq!(off, [0, want.len() / p.n - 1], "{p:?}");
        println!("{p:?}: all {} experts have the reference's bits", p.count);
    }
}

/// Kernel times of the generic and the new kernel.
pub fn print_times() {
    for p in four_cards(512, true) {
        let p = Product { clamp: !p.mix, ..p };
        let d = p.data(512, 81, false);
        let mut bench = Bench::open(p, &d);
        let side = if p.mix { "down" } else { "up" };
        println!("{side}: rows, generic us, new us");
        for rows in TIMED {
            let [old, new] = [Some(OFF), None].map(|k| bench.time(&d, rows, k));
            println!("{side}: {rows:3} {old:9.1} {new:9.1}");
        }
    }
}
