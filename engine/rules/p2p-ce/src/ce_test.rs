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
    assert_eq!(WireCodec::from_dtype(DType::Fp8, true), Some(WireCodec::I8));
    assert_eq!(
        WireCodec::from_dtype(DType::Fp8, false),
        Some(WireCodec::Fp8)
    );
    assert_eq!(WireCodec::I8.ring_bytes(I8_GROUP * 8), 1024 + 16);
    assert_eq!(
        eligible(5, 5 * 512 * 128, 2, DType::Fp8, true, DEFAULT_MIN_BYTES),
        Some((WireCodec::I8, 512 * 128))
    );
    assert_eq!(
        eligible(2, 2 * 512 * 128, 2, DType::Fp8, true, DEFAULT_MIN_BYTES),
        Some((WireCodec::I8, 512 * 128))
    );
    assert_eq!(
        eligible(5, 5 * 128, 2, DType::Fp8, true, DEFAULT_MIN_BYTES),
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
        ] {
            assert!(flat.text.contains(sym), "missing {sym}");
        }
    }
}
