use super::chunk::*;
use tessera_engine_comm::ArxLink;
use tessera_mem::DType;
use tessera_p2p_ce::grid::forward_overlap;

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
            let want_body = ((one_max + 3).min(two_max) / align) * align;
            assert_eq!(
                sum_chunk(one_max + 3, wire, ranks, true, 256 << 10),
                (want_body, true)
            );
        }
    }
    // Six-rank unaligned shapes split a two-shot body plus tail.
    let ts6 = default_two_shot(6);
    assert_eq!(ts6, 192 << 10);
    // Unaligned 224 KiB stays one-shot to skip tail RTT.
    assert!(!prefers_two_shot(16 * 7168, DType::Bf16, 6, ts6));
    // Aligned 252 KiB takes zero-tail two-shot.
    assert!(prefers_two_shot(18 * 7168, DType::Bf16, 6, ts6));
    assert_eq!(
        sum_chunk(18 * 7168, DType::Bf16, 6, true, ts6),
        (18 * 7168, true)
    );
    // Unaligned 448 KiB takes two-shot plus 32-elem tail.
    assert!(prefers_two_shot(32 * 7168, DType::Bf16, 6, ts6));
    assert_eq!(
        sum_chunk(32 * 7168, DType::Bf16, 6, true, ts6),
        (32 * 7168 - 32, true)
    );
    assert_eq!(sum_chunk(32, DType::Bf16, 6, true, ts6), (32, false));
    assert!(!forward_overlap(0x1000, 0x1000, 64));
    assert!(!forward_overlap(0x1000, 0x1040, 64));
    assert!(!forward_overlap(0x1010, 0x1000, 64));
    assert!(forward_overlap(0x1000, 0x1010, 64));
    assert_eq!((fp4_bytes(1024, 1), fp4_bytes(1027, 1)), (640, 652));
    assert_eq!((fp4_bytes(1024, 4), fp4_bytes(1027, 4)), (896, 908));
    assert_eq!(fp4_elems(ArxLink::SLOT_BYTES, 1), 26_214 * 1024);
    assert_eq!(fp4_elems(ArxLink::SLOT_BYTES, 4), 18_724 * 1024);
    for mode in [1u8, 4] {
        for r in [2usize, 4, 8] {
            let big = (fp4_send_fit(r, mode) / (r * 1024)) * r * 1024;
            assert!(fp4_bytes(big, mode) <= ArxLink::SEND_BYTES);
            assert!(fp4_bytes(big / r, mode) <= ArxLink::SLOT_BYTES);
            let ck = |n| sum_chunk_fit(n, DType::Fp8, r, true, 512 << 10, mode);
            assert_eq!((ck(big), ck(8192)), ((big, true), (8192, false)));
        }
    }
}
