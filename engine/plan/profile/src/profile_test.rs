use crate::{Profile, Ranks, Spent};
use tessera_gpukit::device::KernelAttrs;
use tessera_lower::{ByBackend, Kernel, KernelRef, Launch, Slot, Source, Step};

/// Kernel `fast_mm` with entry `.0`.
#[derive(Debug)]
struct Tag(&'static str);

impl Kernel for Tag {
    fn name(&self) -> &'static str {
        "fast_mm"
    }
    fn source(&self) -> Source {
        let (entry, text) = (self.0, ByBackend::default());
        Source::Fixed { entry, text }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn rates_round_trip() {
    let mut profile = Profile::default();
    let mm = Spent {
        seconds: 0.5,
        count: 4,
        work: 1e12,
        bytes: 2e11,
        attrs: None,
    };
    profile.spent.insert("mm 32x1024".into(), mm);
    profile.add("engine: plan", 0.25);
    for i in 0..40 {
        profile.add(&format!("small {i}"), 1e-6);
    }
    let text = profile.report(2).to_string();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 42, "{text}");
    assert!(lines[1].contains("2000.0    400.0  mm 32x1024"), "{text}");
    assert!(lines[2].contains("-        -  engine: plan"), "{text}");
    assert!(lines[41].ends_with("other (2 rows)"), "{text}");
    let bytes = profile.to_bytes();
    assert_eq!(Profile::from_bytes(&bytes), Some(profile));
    assert_eq!(Profile::from_bytes(&bytes[..bytes.len() - 1]), None);
    let key = |kernel, r, w| {
        Profile::key(&tessera_lower::Step {
            kernel,
            reads: vec![tessera_lower::Slot::floats(0, r)],
            write: tessera_lower::Slot::floats(1, w),
            also: vec![],
            covers: vec![],
            zone: 0,
            rule: "collective",
            site: None,
            lane: 0,
            table: None,
            index_table: None,
        })
    };
    let rs = |start| {
        let k = tessera_lower::kernels::ReduceScatter {
            start,
            total: 1024,
            wire: tessera_lower::DType::Bf16,
            bf16: false,
        };
        key(tessera_lower::KernelRef::new(k), 1024, 512)
    };
    let gr = |start| {
        let k = tessera_lower::kernels::GatherRows {
            len: 1024,
            start,
            wire: tessera_lower::DType::Bf16,
            bf16: false,
        };
        key(tessera_lower::KernelRef::new(k), 512, 1024)
    };
    assert_eq!(rs(0), rs(512));
    assert_eq!(gr(0), gr(512));
}

#[test]
fn attrs_flag_spills() {
    let mut profile = Profile::default();
    let clean = KernelAttrs {
        regs: 48,
        local_bytes: 0,
        shared_bytes: 16384,
        ctas_per_sm: 6,
    };
    let spill = KernelAttrs {
        regs: 128,
        local_bytes: 64,
        shared_bytes: 1536,
        ctas_per_sm: 2,
    };
    profile.spent.insert(
        "gemv 1x1024".into(),
        Spent {
            seconds: 0.2,
            count: 2,
            work: 1e9,
            bytes: 2e9,
            attrs: Some(clean),
        },
    );
    profile.spent.insert(
        "attn 1x1024".into(),
        Spent {
            seconds: 0.1,
            count: 2,
            work: 1e9,
            bytes: 1e9,
            attrs: Some(spill),
        },
    );
    profile.add("gpu: graph", 0.3);
    for i in 0..39 {
        let attrs = (i == 38).then_some(spill);
        profile.spent.insert(
            format!("tail {i}"),
            Spent {
                seconds: (40 - i) as f64 * 1e-6,
                count: 1,
                attrs,
                ..Spent::default()
            },
        );
    }
    let text = profile.report(1).to_string();
    let lines: Vec<&str> = text.lines().collect();
    assert!(
        lines[0].contains("regs   smem   lmem cta  name")
            || lines[0].contains("regs   smem   lmem  cta  name"),
        "{text}"
    );
    assert!(
        lines[1].contains("-      -      -   -  gpu: graph"),
        "{text}"
    );
    assert!(
        lines[2].contains("48    16K      0   6  gemv 1x1024"),
        "{text}"
    );
    assert!(!lines[2].contains("SPILL"), "{text}");
    assert!(
        lines[3].contains("128   1.5K    64B   2  attn 1x1024  SPILL"),
        "{text}"
    );
    assert!(
        lines.last().unwrap().ends_with("other (2 rows)  SPILL"),
        "{text}"
    );
    let bytes = profile.to_bytes();
    assert_eq!(Profile::from_bytes(&bytes), Some(profile));
}

#[test]
fn key_and_ranks_attrs() {
    let mk = |entry, rule, site: &str| {
        let kernel = KernelRef::new(Tag(entry));
        Step {
            site: Some(site.into()),
            ..Step::new(kernel, rule, Vec::new(), Slot::floats(0, 8))
        }
    };
    let k0 = Profile::key(&mk("mm_r8", "fast", "matmul [8]"));
    let k1 = Profile::key(&mk("mm_r16", "fast", "matmul [8]"));
    let k2 = Profile::key(&mk("mm_r8", "alt", "matmul [8]"));
    let k3 = Profile::key(&mk("mm_r8", "fast", "matmul [16]"));
    assert_eq!(k0.split(' ').next(), Some("fast_mm"));
    assert!(k0 != k1 && k0 != k2 && k0 != k3);
    assert!(k0.contains("mm_r8 | fast | matmul [8]"), "{k0}");
    let mut r0 = Profile::default();
    let mut r1 = Profile::default();
    let spill = KernelAttrs {
        regs: 96,
        local_bytes: 32,
        shared_bytes: 4096,
        ctas_per_sm: 3,
    };
    let s = |sec, attrs| Spent {
        seconds: sec,
        count: 4,
        work: 4e8,
        bytes: 8e8,
        attrs,
    };
    r0.spent.insert(k0.clone(), s(0.2, None));
    r1.spent.insert(k0.clone(), s(0.2, Some(spill)));
    let text = Ranks {
        launches: 2,
        profiles: vec![Some(r0), Some(r1)],
    }
    .to_string();
    assert!(
        text.contains("count    us each      G/s     GB/s regs   smem   lmem cta"),
        "{text}"
    );
    assert!(
        text.contains("2.0    50000.0      2.0      4.0   96     4K    32B   3"),
        "{text}"
    );
    assert!(text.contains(&format!("  {k0}  SPILL")), "{text}");
}
