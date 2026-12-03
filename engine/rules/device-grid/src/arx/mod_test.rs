use super::{KERNEL, SELF_COPY, WIRE, pipe_align, send_fit, sum_chunk, wire_elems};
use tessera_engine_comm::ArxLink;
use tessera_mem::DType;

#[test]
fn arx_kernel_flattens() {
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    let text = tessera_device::flatten(
        "arx.cu",
        KERNEL,
        &|name| match name {
            "self_copy.cuh" => Some(SELF_COPY.to_string()),
            "arx_wire.cuh" => Some(WIRE.to_string()),
            _ => None,
        },
        &options,
    )
    .unwrap()
    .text;
    assert!(
        text.contains("copy_self_one")
            && text.contains("copy_self_rows")
            && text.contains("ranges_disjoint")
            && text.contains("tessera_arx_one_norm_fp8")
            && text.contains("tessera_arx_one_bf16io_fp8")
            && text.contains("tessera_arx_one_norm_bf16io_fp8")
            && text.contains("tessera_arx_two_bf16io_fp8")
            && text.contains("tessera_arx_allgather_bf16io")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8")
            && text.contains("scatter_round")
            && text.contains("SEND_BYTES = 64ull << 20")
            && text.contains("PIECES = 16")
            && text.contains("direct_dst")
            && text.contains("for (u64 off = 0ull; off < u64(len);)")
            && text.contains("off += u64(chunk);")
    );
    for wire in [DType::F32, DType::Bf16, DType::Fp8] {
        let align = pipe_align(wire);
        let max_part = ((send_fit(wire, 4) / 4) / align) * align;
        assert!(max_part > 0 && max_part.is_multiple_of(align));
        assert!(max_part * 4 <= send_fit(wire, 4));
    }
    let disjoint =
        |a: u64, al: u64, b: u64, bl: u64| (a <= b && al <= b - a) || (b <= a && bl <= a - b);
    assert!(disjoint(0x1000, 0x400, 0x1400, 0x400));
    assert!(disjoint(0x1400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(0x1000, 0x800, 0x1400, 0x400));
    assert!(!disjoint(0x1000, 0x401, 0x1400, 0x400));
    assert!(disjoint(u64::MAX - 0x400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(u64::MAX - 0x400, 0x400, u64::MAX - 0x200, 0x200));
}

#[test]
fn sum_chunk_bounds() {
    for wire in [DType::F32, DType::Bf16, DType::Fp8] {
        let one_max = match wire {
            DType::Fp8 => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
            _ => wire_elems(wire, ArxLink::SLOT_BYTES),
        };
        for ranks in [2usize, 4] {
            let align = match wire {
                DType::Fp8 => ranks * 1024,
                _ => ranks * 8,
            };
            let two_max = (send_fit(wire, ranks) / align) * align;
            let high = ArxLink::SLOT_BYTES + (8 << 20);
            let over = (wire_elems(wire, ArxLink::SLOT_BYTES + (2 << 20)) / align) * align;
            let under = (wire_elems(wire, ArxLink::SLOT_BYTES - (4 << 20)) / align) * align;
            if over <= two_max && over > one_max {
                assert_eq!(sum_chunk(over, wire, ranks, true, high), (over, true));
            }
            let (step, two) = sum_chunk(under, wire, ranks, true, high);
            assert!(!two && step <= one_max && step == under);
            assert_eq!(
                sum_chunk(one_max + align, wire, ranks, false, 256 << 10),
                (one_max, false)
            );
            assert_eq!(
                sum_chunk(one_max + 3, wire, ranks, true, 256 << 10),
                (one_max, false)
            );
        }
    }
}

#[test]
fn rs_offset_bounds() {
    // Near u32::MAX aligned to 1024 without allocating.
    let len = u32::MAX - (u32::MAX % 1024);
    let max_part = 16u32 << 20;
    let (mut off, mut rounds) = (0u64, 0usize);
    while off < u64::from(len) {
        let chunk = (u64::from(len) - off).min(u64::from(max_part)) as u32;
        assert!(chunk > 0);
        off += u64::from(chunk);
        rounds += 1;
        assert!(rounds <= 300);
    }
    assert_eq!(off, u64::from(len));
    assert_eq!(
        rounds,
        u64::from(len).div_ceil(u64::from(max_part)) as usize
    );
}
