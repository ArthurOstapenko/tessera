//! Host parity of multi-row dense decode against one-row launches.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis::testutil::multi_host::{self, SERVED, Stripes, dense_form, stripes_in};
use tessera_intel_trellis::testutil::{b70_preset, ocloc_multi_gate};
use tessera_lower::form::{BF16_FORM, Pins, named};
use tessera_lower::{Device, Shape, Step, lower};
use tessera_testkit::graphs::linear;

macro_rules! parity_test {
    ($($name:ident),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                tessera_intel_trellis::testutil::$name();
            }
        )+
    };
}

parity_test!(wht_window_parity, ocloc_ze_info_gates);

/// Each step's entry and `grid.y`, served bf16 activations.
fn planned_entries(k2: u32, book: u32, m: usize, k: u64, n: u64) -> Vec<(String, usize)> {
    let form = named(&dense_form(k2, book)).expect("a trellis form");
    let pins = Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::default()
        .on(b70_preset())
        .pinned(pins)
        .favoring("intel_trellis_mma");
    let g = linear(&[Dim::bounded(Rows, 16)], k, n);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("a plan");
    let y = |s: &Step| match s.launches()[0].shape {
        Shape::Grid { down, .. } => down,
        _ => 0,
    };
    let steps = plan.steps.iter();
    steps
        .map(|s| (s.kernel.entry().to_string(), y(s)))
        .collect()
}

/// Stripes per served shape, checking each plan's row groups.
fn plan_stripes(k2: u32, book: u32) -> Stripes {
    SERVED.map(|(_, k, n)| {
        let one = planned_entries(k2, book, 1, k, n);
        let s = stripes_in(&one[0].0);
        let suffix = if s > 1 {
            format!("_s{s}")
        } else {
            String::new()
        };
        assert_eq!(
            one[0].0,
            format!("intel_trellis_k{k2}_b{book}_r1{suffix}"),
            "one-row entry k={k} n={n}"
        );
        assert_eq!(one.len() == 2, s > 1, "one-row reduce k={k} n={n}");
        let chunk = if book <= 1 && k2 == 6 { 2 } else { 4 };
        for m in 2usize..=16 {
            let multi = planned_entries(k2, book, m, k, n);
            let (entry, y) = &multi[0];
            let rows = m.next_power_of_two();
            assert!(
                entry.contains(&format!("_r{rows}")) && entry.contains(&format!("_m{rows}")),
                "multi entry m={m} k={k} n={n}: {multi:?}"
            );
            assert_eq!(stripes_in(entry), s, "stripes m={m} k={k} n={n}");
            assert_eq!(multi.len() == 2, s > 1, "reduce m={m} k={k} n={n}");
            let want = if s > 1 { s } else { m.div_ceil(chunk) };
            assert_eq!(*y, want, "grid.y m={m} k={k} n={n}");
        }
        s
    })
}

/// One host-parity test per width, book and flag set.
macro_rules! host_test {
    ($($name:ident: $k2:literal, $book:literal, $flag:literal;)*) => {
        $(
            #[test]
            fn $name() {
                host_parity(&[($k2, $book, $flag)]);
            }
        )*
    };
}

// Flags: 1 bf16 in, 2 bf16 out, 4 rotated.
host_test! {
    host_k4_pmcgx: 4, 2, 0;
    host_k6_pmcgx: 6, 2, 0;
    host_k8_pmcgx: 8, 2, 0;
    host_k8_mcg: 8, 0, 0;
    host_k6_mul1: 6, 1, 0;
    host_k8_mul1: 8, 1, 0;
    host_k8_served: 8, 2, 7;
    host_k6_mcg: 6, 0, 4;
    host_k8_pmcgx_rot: 8, 2, 4;
    host_k8_shared: 8, 2, 5;
}

fn host_parity(combos: &[(u32, u32, u32)]) {
    let jobs: Vec<_> = combos
        .iter()
        .map(|&(k2, book, flag)| (k2, book, flag, plan_stripes(k2, book)))
        .collect();
    let out = multi_host::run_host_parity(&jobs);
    eprint!("{out}");
    // One-row unsplit outputs, compiled with the pair decode off.
    for &(k2, book, flags, hash) in &PINS {
        if out.is_empty() || !combos.contains(&(k2, book, flags)) {
            continue;
        }
        let want = format!(
            "PASS k2={k2} book={book} flags={flags} shape=k128_n2560 checks=69120 ref={hash}"
        );
        assert!(out.contains(&want), "{want}:\n{out}");
    }
}

/// Reference hashes, pinned from the one-row decode with pair off.
const PINS: [(u32, u32, u32, &str); 9] = [
    (4, 2, 0, "082b7da1"),
    (6, 2, 0, "788a40ac"),
    (8, 2, 0, "99a3c14d"),
    (8, 0, 0, "3ef73fd1"),
    (8, 1, 0, "2f03c262"),
    (8, 2, 4, "7b1359ab"),
    (8, 2, 7, "8a1b113e"),
    (6, 0, 4, "512db2bd"),
    (8, 2, 5, "240ebb85"),
];

/// A reordered row five must fail the parity check.
#[test]
fn multi_stripes_host_control() {
    multi_host::run_host_control();
}

#[test]
fn multi_stripes_ocloc_gate() {
    ocloc_multi_gate();
}

/// Checks one sweep over `pairs` state pairs.
fn check_sweep(full: bool, pairs: u64) {
    let Some(out) = multi_host::decoder_sweep(false, full) else {
        return;
    };
    for book in 0..=4u64 {
        let n = if book < 2 { pairs } else { 1 << 20 };
        let want = format!("book={book} inputs={n} bad=0");
        assert!(out.contains(&want), "{want}:\n{out}");
    }
    assert!(out.contains("pairs=2688 moved=0"), "{out}");
    assert!(out.contains("halves=48642 bad=0"), "{out}");
}

/// Fast and `tweight` decoders agree, 64 partners per state.
#[test]
fn decoder_pair_states() {
    check_sweep(false, 1 << 23);
}

/// The same over all 2^32 state pairs.
#[test]
#[ignore = "over a minute of host CPU, selected separately"]
fn decoder_pair_exhaustive() {
    check_sweep(true, 1 << 32);
}

/// The sweep sees one weight moved by one ulp.
#[test]
fn decoder_pair_control() {
    let Some(out) = multi_host::decoder_sweep(true, false) else {
        return;
    };
    assert_eq!(out.matches(" bad=1\n").count(), 6, "{out}");
    assert!(out.contains("pairs=2688 moved=1\n"), "{out}");
}
