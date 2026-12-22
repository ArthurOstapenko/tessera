#include <tessera/1/core>
#include <tessera/1/trellis>
#if defined(TESSERA_CUDA)
using namespace tessera;

template <u32 K2, u32 BOOK>
static __device__ __forceinline__ trellis::word_map r2_dec_map(u32 lane) {
    if constexpr (trellis::e4m3_pair(BOOK) || BOOK == trellis::BOOK_PMUL1X_F16) {
        return trellis::map_word_pair<K2>(lane);
    } else {
        return trellis::map_word<K2 / 2u>(lane);
    }
}

template <template <u32, u32> class Run, class... A>
static __device__ void r2_dispatch(u32 k2, u32 book, A&&... a) {
    switch ((book << 4u) | k2) {
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 8u: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 4u: Run<4u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 6u: Run<6u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1 << 4u) | 8u: Run<8u, trellis::BOOK_MUL1>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 4u: Run<4u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 6u: Run<6u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MCG << 4u) | 8u: Run<8u, trellis::BOOK_MCG>::run(static_cast<A&&>(a)...); break;
        default: __trap();
    }
}

#if defined(R2_ONLY_K2) && defined(R2_ONLY_BOOK)
constexpr u32 R2_K2_WT = 256u * R2_ONLY_K2;
constexpr bool R2_K2_BATCH = (R2_ONLY_K2 <= 6u);
#define R2_RUN_ATTR __forceinline__
template <template <u32, u32> class Run, class... A>
static __device__ __forceinline__ void r2_k2_dispatch(u32, u32, A&&... a) { Run<R2_ONLY_K2, R2_ONLY_BOOK>::run(static_cast<A&&>(a)...); }
#else
constexpr u32 R2_K2_WT = 2048u;
constexpr bool R2_K2_BATCH = false;
#define R2_RUN_ATTR __noinline__
template <template <u32, u32> class Run, class... A>
static __device__ void r2_k2_dispatch(u32 k2, u32 book, A&&... a) {
    if (book != trellis::BOOK_PMUL1X_F16 && book != trellis::BOOK_MUL1_F16 && !trellis::e4m3_pair(book)) {
        r2_dispatch<Run>(k2, book, static_cast<A&&>(a)...); return;
    }
    switch ((book << 4u) | k2) {
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 3u: Run<3u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 5u: Run<5u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X_F16 << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 3u: Run<3u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 4u: Run<4u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 5u: Run<5u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 6u: Run<6u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 3u: Run<3u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 4u: Run<4u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 5u: Run<5u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 6u: Run<6u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMUL1X << 4u) | 8u: Run<8u, trellis::BOOK_PMUL1X>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_PMCGX << 4u) | 8u: Run<8u, trellis::BOOK_PMCGX>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 4u: Run<4u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 6u: Run<6u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        case (trellis::BOOK_MUL1_F16 << 4u) | 8u: Run<8u, trellis::BOOK_MUL1_F16>::run(static_cast<A&&>(a)...); break;
        default: __trap();
    }
}
#endif

#endif
