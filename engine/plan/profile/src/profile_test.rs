use crate::{Profile, Ranks, Spent};
use tessera_gpukit::device::KernelAttrs;
use tessera_lower::kernels::{GatherRows, ReduceScatter};
use tessera_lower::{ByBackend, DType, Kernel, KernelRef, Launch, Slot, Source, Step};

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

fn spent(seconds: f64, count: u64, work: f64, bytes: f64, attrs: Option<KernelAttrs>) -> Spent {
    Spent {
        seconds,
        count,
        work,
        bytes,
        attrs,
    }
}

fn attrs(regs: u32, local_bytes: u32, shared_bytes: u32, ctas_per_sm: u32) -> KernelAttrs {
    KernelAttrs {
        regs,
        local_bytes,
        shared_bytes,
        ctas_per_sm,
    }
}

#[test]
fn rates_round_trip() {
    let mut profile = Profile::default();
    let mm = spent(0.5, 4, 1e12, 2e11, None);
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
        let (reads, write) = (vec![Slot::floats(0, r)], Slot::floats(1, w));
        Profile::key(&Step::new(kernel, "collective", reads, write))
    };
    let (wire, bf16) = (DType::Bf16, false);
    let rs = |start| {
        let k = ReduceScatter {
            start,
            total: 1024,
            wire,
            bf16,
        };
        key(KernelRef::new(k), 1024, 512)
    };
    let gr = |start| {
        let k = GatherRows {
            len: 1024,
            start,
            wire,
            bf16,
        };
        key(KernelRef::new(k), 512, 1024)
    };
    assert_eq!(rs(0), rs(512));
    assert_eq!(gr(0), gr(512));
}

#[test]
fn attrs_flag_spills() {
    let mut profile = Profile::default();
    let (clean, spill) = (attrs(48, 0, 16384, 6), attrs(128, 64, 1536, 2));
    let gemv = spent(0.2, 2, 1e9, 2e9, Some(clean));
    profile.spent.insert("gemv 1x1024".into(), gemv);
    let attn = spent(0.1, 2, 1e9, 1e9, Some(spill));
    profile.spent.insert("attn 1x1024".into(), attn);
    profile.add("gpu: graph", 0.3);
    for i in 0..39 {
        let tail = spent(
            (40 - i) as f64 * 1e-6,
            1,
            0.0,
            0.0,
            (i == 38).then_some(spill),
        );
        profile.spent.insert(format!("tail {i}"), tail);
    }
    let text = profile.report(1).to_string();
    let lines: Vec<&str> = text.lines().collect();
    let has = |i: usize, want| assert!(lines[i].contains(want), "{text}");
    has(0, "regs   smem   lmem cta  name");
    has(1, "-      -      -   -  gpu: graph");
    has(2, "48    16K      0   6  gemv 1x1024");
    assert!(!lines[2].contains("SPILL"), "{text}");
    has(3, "128   1.5K    64B   2  attn 1x1024  SPILL");
    assert!(
        lines[lines.len() - 1].ends_with("other (2 rows)  SPILL"),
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
    let (mut r0, mut r1) = (Profile::default(), Profile::default());
    let s = |attrs| spent(0.2, 4, 4e8, 8e8, attrs);
    r0.spent.insert(k0.clone(), s(None));
    r1.spent.insert(k0.clone(), s(Some(attrs(96, 32, 4096, 3))));
    let profiles = vec![Some(r0), Some(r1)];
    let text = Ranks {
        launches: 2,
        profiles,
    }
    .to_string();
    let has = |want: &str| assert!(text.contains(want), "{text}");
    has("count    us each      G/s     GB/s regs   smem   lmem cta");
    has("2.0    50000.0      2.0      4.0   96     4K    32B   3");
    has(&format!("  {k0}  SPILL"));
}
