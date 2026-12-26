use crate::DEFAULT_MIN_BYTES;
use crate::ce::{eligible, source};
use crate::wire::{I8_GROUP, WireCodec};
use tessera_device::{Backend, Options, flatten};
use tessera_mem::DType;

const MAX_BYTES: usize = 16 << 20;

#[test]
fn p2p_ce_flatten() {
    for codec in WireCodec::ALL {
        let max_e = codec.max_ring_elems(MAX_BYTES);
        assert!(max_e > 0 && max_e.is_multiple_of(codec.align()));
        assert!(codec.ring_bytes(max_e) <= MAX_BYTES);
    }
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, true, 0),
        Some(WireCodec::I8)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, false, 0),
        Some(WireCodec::Fp8)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, true, 1),
        Some(WireCodec::Fp4)
    );
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, false, 2),
        Some(WireCodec::Rfp4)
    );
    assert_eq!(WireCodec::I8.ring_bytes(I8_GROUP * 8), 1024 + 16);
    assert_eq!(WireCodec::Rfp4.ring_bytes(128), 64 + 16);
    assert_eq!(
        eligible(
            5,
            5 * 512 * 128,
            2,
            DType::Fp8,
            (true, 0),
            DEFAULT_MIN_BYTES
        ),
        Some((WireCodec::I8, 512 * 128))
    );
    assert_eq!(
        eligible(
            2,
            2 * 512 * 128,
            2,
            DType::Fp8,
            (false, 2),
            DEFAULT_MIN_BYTES
        ),
        Some((WireCodec::Rfp4, 512 * 128))
    );
    assert_eq!(
        eligible(5, 5 * 128, 2, DType::Fp8, (true, 0), DEFAULT_MIN_BYTES),
        None
    );
    for backend in [Backend::Cuda, Backend::Rocm] {
        let opts = Options::plain(backend);
        let flat = flatten("p2p_ce.kernel", source(), &|_| None, &opts).unwrap();
        for sym in [
            "tessera_p2p_ce_begin",
            "tessera_p2p_ce_sync",
            "tessera_p2p_ce_ack",
            "tessera_p2p_ce_drain",
            "tessera_p2p_ce_sig",
            "tessera_p2p_ce_wait",
            "P2P_CE_KERNELS(F32, f32)",
            "P2P_CE_KERNELS(Bf16, bf16)",
            "P2P_CE_KERNELS(F16, f16)",
            "P2P_CE_KERNELS(Fp8, fp8)",
            "P2P_CE_KERNELS(I8, i8)",
            "P2P_CE_KERNELS(Fp4, fp4)",
            "P2P_CE_KERNELS(Rfp4, rfp4)",
        ] {
            assert!(flat.text.contains(sym), "missing {sym}");
        }
        let flat_sm = flatten("sm_i8.kernel", crate::sm_i8::SOURCE, &|_| None, &opts).unwrap();
        for sym in ["tessera_p2p_i8_rs", "tessera_p2p_i8_gr"] {
            assert!(flat_sm.text.contains(sym), "missing {sym}");
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device with two execution lanes"]
fn lossy_rank_parity() {
    use crate::{CeConfig, P2pCe};
    use tessera_gpukit::cuda::Context;
    use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};

    let ctx = cached_context::<Context>().unwrap();
    let alloc = |bytes| {
        let buf = DeviceBuffer::alloc(ctx, bytes).unwrap();
        buf.zero().unwrap();
        buf
    };
    let seq = alloc(8);
    seq.write_bytes(&1u64.to_ne_bytes()).unwrap();
    let fault = alloc(4);
    let input = |r: usize, i: usize| (i + 1 + r * 41) as f32 / 37.0;
    let src = [0, 1].map(|r| {
        let buf = alloc(1024);
        let data: Vec<_> = (0..256).flat_map(|i| input(r, i).to_ne_bytes()).collect();
        buf.write_bytes(&data).unwrap();
        buf
    });
    let timeout = (5.0 * ctx.ticks()) as u64;
    for (prefer_i8, wire_fp4) in [(false, 0u8), (true, 0), (false, 1), (false, 2)] {
        let inbox = [alloc(6144), alloc(6144)];
        let mut table = [0; 8];
        table[..2].copy_from_slice(&[inbox[0].device_ptr(), inbox[1].device_ptr()]);
        let areas = alloc(64);
        areas
            .write_bytes(&table.map(u64::to_ne_bytes).concat())
            .unwrap();
        let ce = [0, 1].map(|rank| {
            P2pCe::open(
                ctx,
                CeConfig {
                    table,
                    areas: areas.device_ptr(),
                    p2p_seq: seq.device_ptr(),
                    base_seq: 0,
                    max_bytes: 1024,
                    slot_bytes: 1024,
                    ack_off: 4096,
                    rank,
                    ranks: 2,
                    grid: 1,
                    min_bytes: 0,
                    prefer_i8,
                    wire_fp4,
                    ring_mode: false,
                    shm: true,
                },
            )
            .unwrap()
            .unwrap()
        });
        let mut decoded = [0; 1024];
        for (gather, scatter) in [(false, false), (true, false), (false, true)] {
            let dst = [alloc(1024), alloc(1024)];
            ctx.finish().unwrap();
            for r in 0..2 {
                ctx.set_lane(1 + r as u8);
                let (from, to, f) = (src[r].device_ptr(), dst[r].device_ptr(), fault.device_ptr());
                let hit = if scatter {
                    ce[r].try_reduce_scatter(
                        ctx,
                        from,
                        to,
                        (128 * r, 128, 256),
                        DType::Fp8,
                        false,
                        f,
                        timeout,
                    )
                } else if gather {
                    // Gather the slices each rank sends during reduce-scatter.
                    ce[r].try_gather_rows(
                        ctx,
                        from + (1 - r as u64) * 512,
                        to,
                        (128 * r, 128, 256),
                        DType::Fp8,
                        false,
                        f,
                        timeout,
                    )
                } else {
                    ce[r].try_all_reduce(ctx, from, to, 256, DType::Fp8, false, f, timeout)
                };
                assert!(hit.unwrap());
                ce[r].drain_war(ctx, f, timeout).unwrap();
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();
            let mut status = [0; 4];
            fault.read_bytes(&mut status).unwrap();
            assert_eq!(status, [0; 4]);
            let [a, b] = dst.map(|buf| {
                let mut bytes = [0; 1024];
                buf.read_bytes(&mut bytes).unwrap();
                bytes
            });
            assert_ne!(a, [0; 1024]);
            if scatter {
                for (r, out) in [a, b].iter().enumerate() {
                    for i in 0..128 {
                        let j = (1 - r) * 512 + i * 4;
                        let peer = f32::from_ne_bytes(decoded[j..j + 4].try_into().unwrap());
                        let sum = input(r, r * 128 + i) + peer;
                        assert_eq!(out[i * 4..i * 4 + 4], sum.to_ne_bytes());
                    }
                }
            } else {
                assert_eq!(
                    a, b,
                    "gather={gather}, prefer_i8={prefer_i8}, fp4={wire_fp4}"
                );
                if gather {
                    decoded = a;
                }
            }
        }
    }
}
