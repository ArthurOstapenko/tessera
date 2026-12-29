use crate::{Backend, Options, flatten, sm_arch};
use tessera_codegen::block::{LoadCode, LoadScale};
use tessera_codegen::prelude::*;
use tessera_codegen::trellis::{LoadBook, book};
use tessera_codegen::{Precision, form::F32_FORM};
use tessera_gpukit::backend::{OnGpu, dispatch, picked};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_graph::{E2M1, E4M3, E8M0, F16};
use tessera_host::exec::{self, ArgVal, Grid};
use tessera_mem::block::{Code, Crumb, F32Scale, I8, I8Sym, Nibble, Scale};
use tessera_mem::trellis::{Codebook, HEAD, drawn, form_for_half, form_for_quarter, packed};
use tessera_testkit::{Noise, cosine_f32};

/// Lanes the tests run with.
const LANES: usize = 32;

const MUL1_SCALE: f32 = 1774.0 / 262_144.0;

/// Half, pair, mul1 and mul1-f16 tiles `trellis_k2_words` decodes.
const TILES: usize = 14;

const HAND: &str = r#"#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

// pmcgx, mcg, mul1, pmul1x-f16 integer, pmul1x and mul1-f16 pairs.
extern "C" __global__ void trellis_states(u32* out) {
    u32 s = blockIdx.x * blockDim.x + threadIdx.x;
    out[s] = trellis::decode_pmcgx(s);
    out[1179648u + s] = trellis::decode_pmul1x_f16_int_f16x2(s);
    out[2228224u + s] = trellis::decode_state<trellis::BOOK_PMUL1X>(s);
    if (s < 65536u) {
        out[1048576u + s] = trellis::decode_pair<trellis::BOOK_MCG>(s, 65535u - s);
        out[1114112u + s] = trellis::decode_pair<trellis::BOOK_MUL1>(s, 65535u - s);
        out[3276800u + s] = trellis::decode_pair<trellis::BOOK_MUL1_F16>(s, 65535u - s);
    }
}
"#;
/// pmcgx, mcg, mul1, pmul1x-f16, pmul1x and mul1-f16 pairs.
const WORDS: usize = 3 * (1 << 20) + 3 * (1 << 16);

const K2_WORD: &str = r#"#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

template <u32 K2, u32 BOOK>
TESSERA_FN void run_tile(const u32* tile, float* out) {
    u32 lane = threadIdx.x;
    bool whole = BOOK == trellis::BOOK_MUL1_F16 || BOOK == trellis::BOOK_MUL1;
    auto wm = whole ? trellis::map_word<K2 / 2u>(lane) : trellis::map_word_pair<K2>(lane);
    u32 frag[4];
    trellis::decode_tile_k2<K2, BOOK>(tile, wm, frag);
    float s = trellis::book_scale<BOOK>();
    u32 c0 = lane >> 2u, r0 = (lane & 3u) * 2u;
    const u32 cols[4] = {c0, c0 + 8u, c0, c0 + 8u};
    const u32 rows[4] = {r0, r0, r0 + 8u, r0 + 8u};
    for (u32 q = 0u; q < 4u; q++) {
        u32 base = cols[q] * 16u + rows[q];
        out[base] = trellis::half_to_f32(frag[q] & 0xFFFFu) * s;
        out[base + 1u] = trellis::half_to_f32(frag[q] >> 16u) * s;
    }
}

// Decodes 14 half, pair, mul1 and mul1-f16 tiles and checks form_kind decoders (0..80).
extern "C" __global__ void trellis_k2_words(const u32* tiles, float* out, u32* kinds) {
    run_tile<3u, trellis::BOOK_PMCGX>(tiles, out);
    run_tile<5u, trellis::BOOK_PMCGX>(tiles + 12u, out + 256u);
    run_tile<3u, trellis::BOOK_PMUL1X_F16>(tiles + 32u, out + 512u);
    run_tile<4u, trellis::BOOK_PMUL1X_F16>(tiles + 44u, out + 768u);
    run_tile<5u, trellis::BOOK_PMUL1X_F16>(tiles + 60u, out + 1024u);
    run_tile<3u, trellis::BOOK_PMUL1X>(tiles + 80u, out + 1280u);
    run_tile<4u, trellis::BOOK_PMUL1X>(tiles + 92u, out + 1536u);
    run_tile<5u, trellis::BOOK_PMUL1X>(tiles + 108u, out + 1792u);
    run_tile<8u, trellis::BOOK_MUL1_F16>(tiles + 128u, out + 2048u);
    run_tile<10u, trellis::BOOK_MUL1_F16>(tiles + 160u, out + 2304u);
    run_tile<12u, trellis::BOOK_MUL1_F16>(tiles + 200u, out + 2560u);
    run_tile<9u, trellis::BOOK_PMUL1X_F16>(tiles + 248u, out + 2816u);
    run_tile<10u, trellis::BOOK_MUL1>(tiles + 284u, out + 3072u);
    run_tile<12u, trellis::BOOK_MUL1>(tiles + 324u, out + 3328u);
    for (u32 fk = threadIdx.x; fk < 80u; fk += 32u) {
        u32 k = 0x55u, b = 0xAAu, k2 = 0x55u, b2 = 0xAAu;
        u32 ok1 = trellis::from_form_kind(fk, &k, &b) ? 1u : 0u;
        u32 ok2 = trellis::from_form_kind_k2(fk, &k2, &b2) ? 1u : 0u;
        kinds[fk] = (ok1 << 16u) | (k << 8u) | b;
        kinds[80u + fk] = (ok2 << 16u) | (k2 << 8u) | b2;
    }
}
"#;

/// Every weight of each of `n` states.
#[kernel]
fn weights<B: LoadBook>(mut out: BufMut<F32>, n: u32) {
    let s = gid();
    if s < n {
        let stride = if B::GROUP == 4 { 4u64 } else { 2u64 };
        out[stride * s as u64] = B::weight(s, 0);
        out[stride * s as u64 + 1] = B::weight(s, 1);
        if B::GROUP == 4 {
            out[stride * s as u64 + 2] = B::weight(s, 2);
            out[stride * s as u64 + 3] = B::weight(s, 3);
        }
    }
}

/// The hand decode's words, on a CUDA device.
struct Hand(String);

impl OnGpu for Hand {
    type Out = Vec<u32>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Vec<u32> {
        let ctx = cached_context::<D>().expect("a device");
        let kernel = ctx.compile(&self.0, "trellis_states").expect("compiles");
        let out = DeviceBuffer::alloc(ctx, 4 * WORDS).expect("allocates");
        let mut args = KernelArgs::new();
        args.device_ptr(out.device_ptr());
        let grid = ((1 << 20) / 256, 1, 1);
        ctx.launch(&kernel, grid, (256, 1, 1), 0, &mut args)
            .expect("launches");
        ctx.finish().expect("finishes");
        let mut bytes = vec![0; 4 * WORDS];
        out.read_bytes(&mut bytes).expect("reads");
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }
}

/// Every state: kernel text and hand GPU match the host.
#[test]
fn trellis_states_match() {
    let cuda_text = flatten(
        "trellis_states.cu",
        HAND,
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .expect("flattens cuda")
    .text;
    let rocm_text = flatten(
        "trellis_states.kernel",
        HAND,
        &|_| None,
        &Options::plain(Backend::Rocm),
    )
    .expect("flattens rocm")
    .text;
    tessera_gpukit::testing::require_gpu();
    let hand = match picked() {
        Some(Backend::Cuda) => dispatch(Some(Backend::Cuda), Hand(cuda_text)).ok(),
        Some(Backend::Rocm) => dispatch(Some(Backend::Rocm), Hand(rocm_text)).ok(),
        _ => None,
    };
    let half = |w: u32, high: bool| f32::from(F16((w >> (16 * u32::from(high))) as u16));
    macro_rules! each_book {
        ($(($b:ident, $name:literal, $suffix:literal, $bits:literal, $group:literal,
            $weight:ident),)*) => {$({
            let codebook = Codebook::$b;
            let n = 1u32 << $bits;
            let stride: u32 = if $group == 4 { 4 } else { 2 };
            let mut out = vec![0u8; 4 * stride as usize * n as usize];
            let args = [
                ArgVal::Buf { at: 0, skip: 0, form: F32_FORM },
                ArgVal::U32(n),
            ];
            let grid = Grid { groups: n as usize / 4096, threads: 4096 };
            let body = weights_ir::<book::$b>();
            exec::run(&body, &args, &mut [&mut out], grid, LANES, Precision::EXACT);
            let (got, _) = out.as_chunks::<4>();
            for s in 0..n {
                for sub in 0..stride {
                    let want = codebook.weight_at(s, if $group > 1 { sub } else { 0 });
                    let kernel = f32::from_le_bytes(got[(stride * s + sub) as usize]);
                    assert_eq!(kernel.to_bits(), want.to_bits(), "{codebook:?} {s:#x} {sub}");
                }
                let Some(words) = &hand else { continue };
                let (at, other, scale) = match codebook {
                    Codebook::Pmcgx => (s as usize, s, 1.0),
                    Codebook::Mcg => (1 << 20 | s as usize, 65535 - s, 1.0),
                    Codebook::Mul1 => ((1 << 20) + (1 << 16) + s as usize, 65535 - s, 1.0),
                    Codebook::Pmul1xF16 => {
                        ((1 << 20) + 2 * (1 << 16) + s as usize, s, MUL1_SCALE)
                    }
                    Codebook::Pmul1x => ((2 << 20) + 2 * (1 << 16) + s as usize, s, 1.0),
                    Codebook::Mul1F16 => {
                        ((3 << 20) + 2 * (1 << 16) + s as usize, 65535 - s, MUL1_SCALE)
                    }
                    Codebook::Q7x => continue,
                };
                let pair = [
                    codebook.weight_at(s, 0),
                    codebook.weight_at(other, u32::from($group == 2)),
                ];
                let cuda = [
                    half(words[at], false) * scale,
                    half(words[at], true) * scale,
                ];
                let [cuda, pair] = [cuda, pair].map(|p| p.map(f32::to_bits));
                assert_eq!(cuda, pair, "CUDA {codebook:?} {s:#x}");
            }
        })*};
    }
    tessera_mem::codebooks!(each_book);
}

/// Decoded half, pair and mul1-f16 tiles on GPU.
struct K2Words {
    text: String,
    tiles: Vec<u8>,
}

impl OnGpu for K2Words {
    type Out = (Vec<f32>, Vec<u32>);

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        let ctx = cached_context::<D>().expect("a device");
        let kernel = ctx
            .compile(&self.text, "trellis_k2_words")
            .expect("compiles");
        let inp = DeviceBuffer::alloc(ctx, self.tiles.len()).expect("allocates");
        inp.write_bytes(&self.tiles).expect("writes");
        let out = DeviceBuffer::alloc(ctx, 4 * TILES * 256).expect("allocates");
        let kinds = DeviceBuffer::alloc(ctx, 4 * 160).expect("allocates");
        let mut args = KernelArgs::new();
        args.device_ptr(inp.device_ptr());
        args.device_ptr(out.device_ptr());
        args.device_ptr(kinds.device_ptr());
        ctx.launch(&kernel, (1, 1, 1), (32, 1, 1), 0, &mut args)
            .expect("launches");
        ctx.finish().expect("finishes");
        let mut bytes = vec![0u8; 4 * TILES * 256];
        out.read_bytes(&mut bytes).expect("reads");
        let (words, _) = bytes.as_chunks::<4>();
        let floats = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        let mut kbytes = vec![0u8; 4 * 160];
        kinds.read_bytes(&mut kbytes).expect("reads");
        let (kwords, _) = kbytes.as_chunks::<4>();
        let kout = kwords.iter().map(|w| u32::from_le_bytes(*w)).collect();
        (floats, kout)
    }
}

/// Half-width, pmul1x-f16 and mul1-f16 tiles match the host exactly.
#[test]
fn trellis_k2_word_match() {
    let cuda_text = flatten(
        "trellis_k2_words.cu",
        K2_WORD,
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .expect("flattens cuda")
    .text;
    let rocm_text = flatten(
        "trellis_k2_words.kernel",
        K2_WORD,
        &|_| None,
        &Options::plain(Backend::Rocm),
    )
    .expect("flattens rocm")
    .text;
    let cases = [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (4, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
        (3, Codebook::Pmul1x),
        (4, Codebook::Pmul1x),
        (5, Codebook::Pmul1x),
        (8, Codebook::Mul1F16),
        (10, Codebook::Mul1F16),
        (12, Codebook::Mul1F16),
        (9, Codebook::Pmul1xF16),
        (10, Codebook::Mul1),
        (12, Codebook::Mul1),
    ];
    let mut tiles = Vec::new();
    let mut want = Vec::new();
    for (k2, book) in cases {
        let tile: Vec<u8> = (0..16 * k2 as usize).map(|j| (37 * j + 11) as u8).collect();
        let form = form_for_half(k2, book).expect("form");
        let buf = packed(16, 16, 1, &tile);
        want.extend(form.unpack_all(&buf));
        tiles.extend_from_slice(&tile);
    }
    tessera_gpukit::testing::require_gpu();
    let got = match picked() {
        Some(Backend::Cuda) => dispatch(
            Some(Backend::Cuda),
            K2Words {
                text: cuda_text,
                tiles,
            },
        )
        .ok(),
        Some(Backend::Rocm) => dispatch(
            Some(Backend::Rocm),
            K2Words {
                text: rocm_text,
                tiles,
            },
        )
        .ok(),
        _ => None,
    };
    let Some((got, kinds)) = got else { return };
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "elem {i}: got={g} want={w}");
    }
    let sentinel = (0x55u32 << 8) | 0xAA;
    for fk in 0u32..80 {
        let want1 = match fk {
            8..=16 => (1 << 16) | ((2 + (fk - 8) % 3) << 8) | ((fk - 8) / 3),
            _ => sentinel,
        };
        let want2 = match fk {
            8..=16 => (1 << 16) | ((2 * (2 + (fk - 8) % 3)) << 8) | ((fk - 8) / 3),
            23..=25 => (1 << 16) | ((2 * (2 + (fk - 23))) << 8) | 3,
            27 => (1 << 16) | (3 << 8) | 2,
            28 => (1 << 16) | (5 << 8) | 2,
            29 => (1 << 16) | (3 << 8) | 3,
            30 => (1 << 16) | (5 << 8) | 3,
            33..=35 => (1 << 16) | ((2 * (fk - 31)) << 8) | 4,
            36 => (1 << 16) | (3 << 8) | 4,
            37 => (1 << 16) | (5 << 8) | 4,
            43..=47 => (1 << 16) | ((2 * (fk - 41)) << 8) | 5,
            52 => (1 << 16) | (9 << 8) | 3,
            73 => (1 << 16) | (10 << 8) | 1,
            74 => (1 << 16) | (12 << 8) | 1,
            _ => sentinel,
        };
        assert_eq!(kinds[fk as usize], want1, "from_form_kind({fk})");
        assert_eq!(kinds[80 + fk as usize], want2, "from_form_kind_k2({fk})");
    }
}

/// Each code at bit 4 of `s << 4 | 5`.
#[kernel]
fn codes<C: LoadCode>(mut out: BufMut<F32>, n: u32) {
    let s = gid();
    if s < n {
        out[s as u64] = C::field((s << 4) | 5, 4);
    }
}

/// Scale `s`, read from its bytes in `p`.
#[kernel]
fn scales<S: LoadScale>(mut out: BufMut<F32>, p: Buf<U8>, n: u32) {
    let s = gid();
    if s < n {
        let at = p + s as u64 * S::BYTES as u64;
        out[s as u64] = S::load(at);
    }
}

/// `n` floats from `body` on the host, after `bytes`.
fn host_run(body: &tessera_codegen::ir::Body, bytes: &mut [u8], n: u32) -> Vec<u32> {
    let mut out = vec![0u8; 4 * n as usize];
    let mut args = vec![
        ArgVal::Buf {
            at: 0,
            skip: 0,
            form: F32_FORM,
        },
        ArgVal::U32(n),
    ];
    if !bytes.is_empty() {
        args.insert(
            1,
            ArgVal::Buf {
                at: 1,
                skip: 0,
                form: <U8 as Form>::FORM,
            },
        );
    }
    let threads = (n as usize).min(4096);
    let grid = Grid {
        groups: n as usize / threads,
        threads,
    };
    exec::run(
        body,
        &args,
        &mut [&mut out, bytes],
        grid,
        LANES,
        Precision::EXACT,
    );
    let (got, _) = out.as_chunks::<4>();
    got.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Every code and scale word: kernel text matches the host.
#[test]
fn block_reads_match() {
    macro_rules! each_read {
        (scales: $(($s:ident, $repr:ty, $smax:literal, $get:ident)),*;
         codes: $(($c:ident, $bits:literal, $cmax:literal, $field:ident)),*;) => {
            $({
                let (n, stride): (u32, u32) = match <$s as Scale>::BYTES {
                    1 => (256, 1),
                    2 => (65536, 1),
                    _ => (65536, 0x0001_0001),
                };
                let mut bytes = Vec::new();
                for s in 0..n {
                    let word = s.wrapping_mul(stride).to_le_bytes();
                    bytes.extend_from_slice(&word[..<$s as Scale>::BYTES]);
                }
                let got = host_run(&scales_ir::<$s>(), &mut bytes, n);
                for s in 0..n as usize {
                    let at = s * <$s as Scale>::BYTES;
                    let want = <$s as Scale>::get(&bytes[at..]).to_bits();
                    assert_eq!(got[s], want, "{} {s:#x}", stringify!($s));
                }
            })*
            $({
                let got = host_run(&codes_ir::<$c>(), &mut [], 256);
                for s in 0..256u32 {
                    let want = <$c as Code>::decode((s << 4) | 5, 4).to_bits();
                    assert_eq!(got[s as usize], want, "{} {s:#x}", stringify!($c));
                }
            })*
        };
    }
    tessera_mem::block_reads!(each_read);
}

const Q7X_NVF4_PROBE: &str = r#"#include <tessera/1/core>
#include <tessera/1/trellis>

using namespace tessera;

#if TESSERA_TRELLIS_NATIVE_MX8
template <u32 K4, bool DIRECT, u32 NT, bool PARTIAL>
TESSERA_FN void run_q7x_nvf4(const u8* w_blk, const float* x, u32 active_ti, float* out) {
    __shared__ u32 btab[NT * trellis::MX8_TILE];
    __shared__ u32 wtiles[128u * K4];
    u32 tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    u32 g = lane >> 2u, t = lane & 3u;
    for (u32 ti = 0u; ti < NT; ti++) {
        u32 row = (ti << 3u) + warp;
        float v[4] = {};
        if (!PARTIAL || ti < active_ti) {
            const float* xp = x + row * 128u + (lane << 2u);
            v[0] = xp[0]; v[1] = xp[1]; v[2] = xp[2]; v[3] = xp[3];
        }
        trellis::store_bfrag_mx4(btab + ti * trellis::MX8_TILE, warp, lane, v);
    }
    if constexpr (!DIRECT) {
        u32 reg[4];
        trellis::blk_load_q7x<K4>(w_blk, tid, true, reg);
        trellis::blk_store_q7x<K4>(reg, tid, wtiles);
    }
    prim::block_sync();
    float acc[NT][4];
#pragma unroll
    for (u32 ti = 0u; ti < NT; ti++) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;
    trellis::word_map wm = trellis::map_word_q7x<K4>(lane);
    if constexpr (DIRECT) {
        const u8* wg = trellis::q7x_warp_ptr<K4>(w_blk, warp, lane);
        u32 raw[trellis::q7x_reg_count<K4>];
        trellis::q7x_load_blk<K4>(wg, lane, trellis::q7x_wpol(false), raw);
        trellis::blk_mma_mx4_q7x_direct<K4, NT, PARTIAL>(
            wg, false, 0ull, btab, lane, wm, raw, acc, active_ti);
    } else {
        trellis::blk_mma_mx4_q7x<K4, NT, PARTIAL>(wtiles, btab, warp, lane, wm, acc, active_ti);
    }
    u32 c0 = warp * 16u + g, c1 = c0 + 8u;
    for (u32 ti = 0u; ti < NT; ti++) {
        if (PARTIAL && ti >= active_ti) continue;
        u32 r0 = ti * 8u + t * 2u, r1 = r0 + 1u;
        out[r0 * 128u + c0] = acc[ti][0]; out[r1 * 128u + c0] = acc[ti][1];
        out[r0 * 128u + c1] = acc[ti][2]; out[r1 * 128u + c1] = acc[ti][3];
    }
}

// Exercises direct and staged q7x NVFP4 4X UE4M3 MMA paths.
extern "C" __global__ void q7x_nvf4_probe(
    const u8* w3, const u8* w4, const u8* w5, const float* x, float* out) {
    float* dst = out + u64(blockIdx.x) * (64u * 128u);
    switch (blockIdx.x) {
        case 0u: run_q7x_nvf4<3u, true, 8u, false>(w3, x, 8u, dst); break;
        case 1u: run_q7x_nvf4<3u, false, 8u, false>(w3, x, 8u, dst); break;
        case 2u: run_q7x_nvf4<4u, true, 8u, false>(w4, x, 8u, dst); break;
        case 3u: run_q7x_nvf4<4u, false, 8u, false>(w4, x, 8u, dst); break;
        case 4u: run_q7x_nvf4<5u, true, 8u, false>(w5, x, 8u, dst); break;
        case 5u: run_q7x_nvf4<5u, false, 8u, false>(w5, x, 8u, dst); break;
        case 6u: run_q7x_nvf4<4u, true, 8u, true>(w4, x, 5u, dst); break;
        case 7u: run_q7x_nvf4<4u, false, 8u, true>(w4, x, 5u, dst); break;
        default: break;
    }
}
#endif
"#;

#[derive(Debug)]
struct Q7xNvf4 {
    text: String,
    w: [Vec<u8>; 3],
    x: Vec<u8>,
}

impl OnGpu for Q7xNvf4 {
    type Out = Option<Vec<f32>>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        let ctx = cached_context::<D>().expect("a device");
        if sm_arch(&ctx.platform().arch).is_none_or(|v| v < 120) {
            return None;
        }
        let kernel = ctx.compile(&self.text, "q7x_nvf4_probe").expect("compiles");
        let upload = |b: &[u8]| {
            let d = DeviceBuffer::alloc(ctx, b.len()).expect("allocates");
            d.write_bytes(b).expect("writes");
            d
        };
        let (d3, d4, d5, dx) = (
            upload(&self.w[0]),
            upload(&self.w[1]),
            upload(&self.w[2]),
            upload(&self.x),
        );
        let bytes_out = 4 * 8 * 64 * 128;
        let d_out = DeviceBuffer::alloc(ctx, bytes_out).expect("allocates");
        ctx.zero(d_out.device_ptr(), bytes_out).expect("zeros");
        let mut args = KernelArgs::new();
        for ptr in [
            d3.device_ptr(),
            d4.device_ptr(),
            d5.device_ptr(),
            dx.device_ptr(),
            d_out.device_ptr(),
        ] {
            args.device_ptr(ptr);
        }
        ctx.launch(&kernel, (8, 1, 1), (256, 1, 1), 0, &mut args)
            .expect("launches");
        ctx.finish().expect("finishes");
        let mut out = vec![0u8; bytes_out];
        d_out.read_bytes(&mut out).expect("reads");
        let (words, _) = out.as_chunks::<4>();
        Some(words.iter().map(|w| f32::from_le_bytes(*w)).collect())
    }
}

/// Exact E2M1 activations with non-uniform 16-K UE4M3 clique scales.
fn q7x_nvf4_x() -> Vec<f32> {
    const VALS: [f32; 14] = [
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    ];
    // Exact UE4M3 scales times 2^-5, covering sub-unit and zero cliques.
    const SCALES: [f32; 8] = [
        0.007_812_5 * 1.25, // 0.009765625 (sub-unit, UE4M3 0.3125)
        0.031_25 * 1.75,    // 0.0546875 (UE4M3 1.75)
        0.062_5 * 1.5,      // 0.09375 (UE4M3 3.0)
        0.125 * 1.125,      // 0.140625 (UE4M3 4.5)
        0.25 * 1.375,       // 0.34375 (UE4M3 11.0)
        0.5 * 1.625,        // 0.8125 (UE4M3 26.0)
        2.0 * 1.25,         // 2.5 (UE4M3 80.0)
        0.0,                // zero clique
    ];
    let mut x = vec![0.0f32; 64 * 128];
    for r in 0..64 {
        for c in 0..8 {
            let scale = SCALES[(r + c) & 7];
            let peak_slot = (r * 3 + c * 5) & 15;
            let ks32 = c >> 1;
            let odd = c & 1;
            for slot in 0..16 {
                let sub = ((slot >> 2) << 1) | odd;
                let k = (ks32 << 5) | (sub << 2) | (slot & 3);
                let v = if slot == peak_slot {
                    if (r + c) & 1 == 0 { 6.0 } else { -6.0 }
                } else {
                    VALS[(r * 13 + c * 7 + slot * 3) % VALS.len()]
                };
                x[r * 128 + k] = v * scale;
            }
        }
    }
    x
}

/// Host reference for `q7x` NVFP4 matmul rows.
fn q7x_nvf4_ref(w: &[f32], x: &[f32], active: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 64 * 128];
    for r in 0..active {
        for c in 0..128 {
            out[r * 128 + c] = x[r * 128..(r + 1) * 128]
                .iter()
                .zip(&w[c * 128..(c + 1) * 128])
                .map(|(&a, &b)| a * b)
                .sum();
        }
    }
    out
}

/// Non-uniform 16-K UE4M3 scales verify zero-shuffle `scale_vec::4X` parity.
#[test]
fn trellis_q7x_nvf4() {
    let text = flatten(
        "q7x_nvf4_probe.cu",
        Q7X_NVF4_PROBE,
        &|_| None,
        &Options::plain(Backend::Cuda),
    )
    .expect("flattens cuda")
    .text;
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mut rng = Noise(0x97F4_2026);
    let make_w = |k4: u32, rng: &mut Noise| {
        let buf = drawn(k4, [1, 128, 128], 1, &mut || rng.word());
        let w = form_for_quarter(k4, Codebook::Q7x)
            .expect("q7x")
            .unpack_all(&buf);
        (buf[HEAD..].to_vec(), w)
    };
    let ((w3_raw, w3), (w4_raw, w4), (w5_raw, w5)) = (
        make_w(3, &mut rng),
        make_w(4, &mut rng),
        make_w(5, &mut rng),
    );
    let x = q7x_nvf4_x();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let Some(got_all) = dispatch(
        Some(Backend::Cuda),
        Q7xNvf4 {
            text,
            w: [w3_raw, w4_raw, w5_raw],
            x: x_bytes,
        },
    )
    .expect("cuda dispatch") else {
        return;
    };
    let cases = [
        ("k0p75_direct", &w3, 64),
        ("k0p75_staged", &w3, 64),
        ("k1_direct", &w4, 64),
        ("k1_staged", &w4, 64),
        ("k1p25_direct", &w5, 64),
        ("k1p25_staged", &w5, 64),
        ("k1_direct_partial", &w4, 40),
        ("k1_staged_partial", &w4, 40),
    ];
    let mut fails = Vec::new();
    for (idx, (label, w, active)) in cases.into_iter().enumerate() {
        let (got, want) = (
            &got_all[idx * 8192..(idx + 1) * 8192],
            q7x_nvf4_ref(w, &x, active),
        );
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos = cosine_f32(&got[..active * 128], &want[..active * 128]);
        if max_err != 0.0 || cos <= 0.999_999 {
            fails.push(format!("{label}: max_abs_err={max_err:.6} cos={cos:.6}"));
        }
    }
    assert!(
        fails.is_empty(),
        "q7x NVFP4 4X parity failures:\n{}",
        fails.join("\n")
    );
}
