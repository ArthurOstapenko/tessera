// tessera:safe_math
// Top-k, top-p, min-p and temperature sampler.

#include <metal_stdlib>
using namespace metal;

// Threads of one row, and bins of one radix digit.
#define SAMPLE_THREADS 256u
#define SAMPLE_NONE 0xffffffffu
// Finite logits have keys from `LOW` up to `INF`.
#define SAMPLE_LOW 0x00800000u
#define SAMPLE_INF 0xff800000u
// A select sums weights or counts, by id or key.
#define SAMPLE_BY_MASS 1u
#define SAMPLE_BY_ID 2u
#define SAMPLE_TIES 4u

struct SampleParam {
    float temp;
    float top_p;
    // The host's `min_p.ln()`, or minus infinity without min_p.
    float min_p_ln;
    float unit;
    uint top_k;
};

// A verify row: settings, logits row and the draft.
struct VerifyParam {
    SampleParam p;
    uint draft;
    uint row;
};

// One row's pick, its kept total and the draft's weight.
struct SampleOut {
    ulong total;
    ulong held;
    uint id;
    uint pad;
};

static_assert(sizeof(SampleParam) == 20 && sizeof(VerifyParam) == 28, "the host's layout");
static_assert(sizeof(SampleOut) == 24, "the host's layout");

// Group memory of one row. Bin sums split in halves.
struct SampleMem {
    atomic_uint lo[SAMPLE_THREADS];
    atomic_uint hi[SAMPLE_THREADS];
    atomic_uint best;
    atomic_uint arg;
    uint key;
    // Sums of all, before `key`, at it, and to reach.
    ulong total;
    ulong above;
    ulong at;
    ulong need;
};

static inline void sample_sync() { threadgroup_barrier(mem_flags::mem_threadgroup); }
static inline void sample_put(threadgroup atomic_uint& at, uint n) {
    atomic_store_explicit(&at, n, memory_order_relaxed);
}
static inline uint sample_get(threadgroup atomic_uint& at) {
    return atomic_load_explicit(&at, memory_order_relaxed);
}

// Order-preserving keys. Integer order ignores flushed subnormals.
template <class I, class U>
static inline U sample_key(U bits) { return bits ^ (U(as_type<I>(bits) >> 31) | 0x80000000u); }

// The float whose key is `k`.
static inline float sample_unkey(uint k) {
    return as_type<float>((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// Keys of one or four raw F32 or BF16 logits.
static inline uint sample_load(const device uint* p) { return sample_key<int>(*p); }
static inline uint sample_load(const device ushort* p) { return sample_key<int>(uint(*p) << 16u); }
static inline uint4 sample_load4(const device uint* p) {
    return sample_key<int4>(uint4(*reinterpret_cast<const device packed_uint4*>(p)));
}
static inline uint4 sample_load4(const device ushort* p) {
    ushort4 raw = ushort4(*reinterpret_cast<const device packed_ushort4*>(p));
    return sample_key<int4>(uint4(raw) << 16u);
}

// Calls `f.see(key, id)` on every logit via vector loads.
template <class T, class F>
static inline void sample_each(const device T* row, uint vocab, uint tid, thread F& f) {
    uint whole = vocab & ~3u;
    for (uint i = tid << 2u; i < whole; i += SAMPLE_THREADS << 2u) {
        uint4 k = sample_load4(row + i);
        f.see(k.x, i); f.see(k.y, i + 1u); f.see(k.z, i + 2u); f.see(k.w, i + 3u);
    }
    if (tid < vocab - whole) f.see(sample_load(row + whole + tid), whole + tid);
}

// Unfused F32 steps: each product, sum, or quotient rounds alone.
static inline float sample_mul(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
static inline float sample_add(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
static inline float sample_sub(float a, float b) {
#pragma clang fp contract(off)
    return a - b;
}
static inline float sample_div(float a, float b) {
#pragma clang fp contract(off)
    return a / b;
}

// The lowest candidate key for floor `v`. Both zeros pass.
static inline uint sample_bar(float v) {
    uint k = sample_key<int>(as_type<uint>(v));
    return max((k == 0x80000000u) ? 0x7fffffffu : k, SAMPLE_LOW);
}

// The host's floor as a key, with its `min_p` logarithm.
static inline uint sample_floor(float top, float temp, float min_p_ln) {
    uint bar = sample_bar(sample_sub(top, sample_mul(20.0f, temp)));
    if (min_p_ln == -INFINITY) return bar;
    // A zero logarithm keeps a subnormal top as it is.
    float at = (min_p_ln == 0.0f) ? top : sample_add(top, sample_mul(temp, min_p_ln));
    return max(bar, sample_bar(at));
}

// The host's `exp_f32`: Cephes `expf` in unfused steps.
static inline float sample_exp(float x) {
    x = max(x, -87.0f);
    float n = floor(sample_add(sample_mul(x, 1.442695f), 0.5f));
    float r = sample_sub(sample_sub(x, sample_mul(n, 0.6933594f)), sample_mul(n, -2.1219444e-4f));
    float y = 1.9875691e-4f;
    y = sample_add(sample_mul(y, r), 1.3981999e-3f);
    y = sample_add(sample_mul(y, r), 8.333452e-3f);
    y = sample_add(sample_mul(y, r), 4.1665796e-2f);
    y = sample_add(sample_mul(y, r), 0.16666666f);
    y = sample_add(sample_mul(y, r), 0.5f);
    y = sample_add(sample_add(sample_mul(y, sample_mul(r, r)), r), 1.0f);
    return sample_mul(y, as_type<float>(uint(int(n) + 127) << 23u));
}

// `w * 2^rise`, rounded down, for `w <= 1`.
static inline ulong sample_fix(float w, int rise) {
    uint u = as_type<uint>(w);
    ulong m = ulong((u & 0x7fffffu) | 0x800000u);
    int up = int(u >> 23u) - 150 + rise;
    if (up >= 0) return m << ulong(up);
    // Subnormal weights end here too.
    return (up > -24) ? m >> ulong(-up) : 0ul;
}

// `hi:lo` in 53 bits, ties to even, `drop` bits short.
static inline ulong sample_round(ulong hi, ulong lo, thread int& drop) {
    int bits = (hi != 0ul) ? 128 - int(clz(hi)) : 64 - int(clz(lo));
    drop = max(bits - 53, 0);
    if (drop == 0) return lo;
    ulong kept = (hi << ulong(64 - drop)) | (lo >> ulong(drop));
    // An odd `kept` breaks the tie upward.
    ulong rest = (lo << ulong(64 - drop)) | (kept & 1ul);
    return kept + ((rest > (1ul << 63ul)) ? 1ul : 0ul);
}

// The host's F64 `x * total`, rounded down or up.
static inline ulong sample_part(float x, ulong total, bool up) {
    if (as_type<int>(x) <= 0) return 0ul;
    // Subnormal shares reach only 0 or 1.
    uint u = as_type<uint>(x);
    ulong m = ulong((u & 0x7fffffu) | 0x800000u);
    int drop = 0;
    ulong t = sample_round(0ul, total, drop);
    t <<= ulong(drop);
    ulong q = sample_round(mulhi(m, t), m * t, drop);
    int rise = drop + int(u >> 23u) - 150;
    if (rise >= 0) return q << ulong(rise);
    ulong whole = (rise > -64) ? q >> ulong(-rise) : 0ul;
    ulong rest = (rise > -64) ? q << ulong(64 + rise) : q;
    return whole + ((up && rest != 0ul) ? 1ul : 0ul);
}

// The host's draw target and top-p need.
static inline ulong sample_goal(float unit, ulong total) {
    return min(sample_part(unit, total, false), total - min(total, 1ul));
}
static inline ulong sample_need(float share, ulong total) {
    return sample_part(share, total, true);
}

// Kept keys: above `t`, and ties through id `last`.
struct SampleSet {
    uint t, last, end, skip;
    float top, temp;
    int rise;
    bool holds(uint key, uint id) {
        return key < end && id != skip && (key > t || (key == t && id <= last));
    }
    // The host's `weight` in fixed point.
    ulong mass(uint key) {
        float v = sample_unkey(key);
        if (v == top) return sample_fix(1.0f, rise);
        return sample_fix(sample_exp(sample_div(sample_sub(v, top), temp)), rise);
    }
};

// Adds a held sum to its bin.
static inline void sample_flush(threadgroup SampleMem& sm, uint bin, ulong w) {
    if (w == 0ul) return;
    uint low = uint(w);
    uint old = atomic_fetch_add_explicit(&sm.lo[bin], low, memory_order_relaxed);
    // The low half's wrap carries into the high half once.
    uint carry = (old + low < old) ? 1u : 0u;
    atomic_fetch_add_explicit(&sm.hi[bin], uint(w >> 32ul) + carry, memory_order_relaxed);
}

static inline ulong sample_bin(threadgroup SampleMem& sm, uint bin) {
    return (ulong(sample_get(sm.hi[bin])) << 32ul) | ulong(sample_get(sm.lo[bin]));
}

// The largest finite logit's key and its first id.
struct SampleTop {
    uint best, arg;
    void see(uint key, uint id) {
        // Both zeros rank alike.
        uint k = (key == 0x7fffffffu) ? 0x80000000u : key;
        if (k >= SAMPLE_LOW && k < SAMPLE_INF && k > best) { best = k; arg = id; }
    }
};

// Sums by one digit. Four held bins spare the atomics.
struct SampleScan {
    threadgroup SampleMem* sm;
    SampleSet s;
    uint vocab, by, shift, mask, prefix;
    uint4 bins;
    ulong4 sums;
    void see(uint key, uint id) {
        // Descending order puts low ids first.
        uint at = (by & SAMPLE_BY_ID) ? vocab - 1u - id : key;
        if ((at & mask) != prefix || !s.holds(key, id)) return;
        uint bin = (at >> shift) & 255u;
        ulong w = (by & SAMPLE_BY_MASS) ? s.mass(key) : 1ul;
        bool4 hit = bins == bin;
        if (any(hit)) { sums += select(ulong4(0ul), ulong4(w), hit); return; }
        sample_flush(*sm, bins.w, sums.w);
        bins = uint4(bin, bins.xyz);
        sums = ulong4(w, sums.xyz);
    }
};

// Radix passes to the key where sums reach the need.
template <class T>
static inline void sample_select(
    const device T* row, uint vocab, uint tid, SampleParam p, SampleSet s, uint by,
    threadgroup SampleMem& sm) {
    uint shift = (by & SAMPLE_BY_ID) ? (31u - clz(vocab)) & 24u : 24u;
    uint mask = 0u;
    uint prefix = 0u;
    while (true) {
        sample_put(sm.lo[tid], 0u);
        sample_put(sm.hi[tid], 0u);
        sample_sync();
        SampleScan scan = {
            &sm, s, vocab, by, shift, mask, prefix, uint4(SAMPLE_NONE), ulong4(0ul),
        };
        sample_each(row, vocab, tid, scan);
        for (uint j = 0u; j < 4u; ++j) sample_flush(sm, scan.bins[j], scan.sums[j]);
        sample_sync();
        if (tid == 0u) {
            if (mask == 0u) sm.key = 0u;
            // Ties go on from the sums at their key.
            if (mask == 0u && !(by & SAMPLE_TIES)) {
                ulong total = 0ul;
                for (uint b = 0u; b < SAMPLE_THREADS; ++b) total += sample_bin(sm, b);
                sm.total = total;
                sm.above = 0ul;
                if (by == SAMPLE_BY_MASS) {
                    sm.need = max(sample_need(p.top_p, total), 1ul);
                } else if (by & SAMPLE_BY_MASS) {
                    sm.need = sample_goal(p.unit, total) + 1ul;
                } else {
                    sm.need = min(ulong(p.top_k), total);
                }
            }
            for (uint b = SAMPLE_THREADS; b-- > 0u;) {
                sm.at = sample_bin(sm, b);
                if (sm.above + sm.at >= sm.need) {
                    sm.key |= b << shift;
                    break;
                }
                sm.above += sm.at;
            }
        }
        sample_sync();
        if (shift == 0u) return;
        prefix = sm.key;
        mask |= 255u << shift;
        shift -= 8u;
    }
}

// Keeps the first `top_k` candidates, or `top_p` of the weight.
template <class T>
static inline void sample_cut(
    const device T* row, uint vocab, uint tid, SampleParam p, uint by, thread SampleSet& s,
    threadgroup SampleMem& sm) {
    sample_select(row, vocab, tid, p, s, by, sm);
    if (sm.key != s.t) s.last = SAMPLE_NONE;
    s.t = sm.key;
    // Ties past the need drop out, last ids first.
    ulong w = (by & SAMPLE_BY_MASS) ? s.mass(s.t) : 1ul;
    if (sm.above + sm.at - sm.need < w) return;
    SampleSet ties = s;
    ties.end = s.t + 1u;
    sample_select(row, vocab, tid, p, ties, by | SAMPLE_BY_ID | SAMPLE_TIES, sm);
    s.last = vocab - 1u - sm.key;
}

// Draws one row. Without a draft, `draft` is all ones.
template <class T>
static inline SampleOut sample_core(
    const device T* row, SampleParam p, uint vocab, uint draft, uint tid,
    threadgroup SampleMem& sm) {
    if (tid == 0u) {
        sample_put(sm.best, 0u);
        sample_put(sm.arg, SAMPLE_NONE);
    }
    SampleTop top = {0u, 0u};
    sample_each(row, vocab, tid, top);
    sample_sync();
    atomic_fetch_max_explicit(&sm.best, top.best, memory_order_relaxed);
    sample_sync();
    uint best = sample_get(sm.best);
    if (top.best == best) atomic_fetch_min_explicit(&sm.arg, top.arg, memory_order_relaxed);
    sample_sync();
    uint arg = sample_get(sm.arg);
    // Greedy rows, and rows without a candidate, weigh one.
    SampleOut one = {1ul, (arg == draft) ? 1ul : 0ul, arg, 0u};
    if (p.temp <= 0.0f || best == 0u) return one;
    float v = sample_unkey(best);
    uint bar = sample_floor(v, p.temp, p.min_p_ln);
    if (bar > best) return one;

    // Scale so `vocab` weights of one fit in 63 bits.
    int rise = 31 + int(clz(vocab));
    SampleSet s = {bar, SAMPLE_NONE, SAMPLE_INF, SAMPLE_NONE, v, p.temp, rise};
    if (p.top_k > 0u && p.top_k < vocab) sample_cut(row, vocab, tid, p, 0u, s, sm);
    if (p.top_p < 1.0f) sample_cut(row, vocab, tid, p, SAMPLE_BY_MASS, s, sm);

    // The redraw leaves the draft out, unless it holds all.
    uint key = (draft < vocab) ? sample_load(row + draft) : 0u;
    ulong held = s.holds(key, draft) ? s.mass(key) : 0ul;
    s.skip = draft;
    sample_select(row, vocab, tid, p, s, SAMPLE_BY_MASS | SAMPLE_BY_ID, sm);
    uint id = (sm.total > 0ul) ? vocab - 1u - sm.key : draft;
    return SampleOut{sm.total + held, held, id, 0u};
}

#define SAMPLE_ENTRIES(SUFFIX, T)                                                                 \
    kernel void sample_##SUFFIX(                                                                  \
        const device T* logits [[buffer(0)]], const device SampleParam* params [[buffer(1)]],     \
        device uint* out [[buffer(2)]], constant uint& vocab [[buffer(3)]],                       \
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {    \
        threadgroup SampleMem sm;                                                                 \
        SampleParam p = params[row];                                                              \
        const device T* at = logits + ulong(row) * ulong(vocab);                                  \
        SampleOut res = sample_core(at, p, vocab, SAMPLE_NONE, tid, sm);                          \
        if (tid == 0u) out[row] = res.id;                                                         \
    }                                                                                             \
    kernel void verify_##SUFFIX(                                                                  \
        const device T* logits [[buffer(0)]], const device VerifyParam* params [[buffer(1)]],     \
        device SampleOut* out [[buffer(2)]], constant uint& vocab [[buffer(3)]],                  \
        uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {    \
        threadgroup SampleMem sm;                                                                 \
        VerifyParam v = params[row];                                                              \
        const device T* at = logits + ulong(v.row) * ulong(vocab);                                \
        SampleOut res = sample_core(at, v.p, vocab, v.draft, tid, sm);                            \
        if (tid == 0u) out[row] = res;                                                            \
    }

// F32 logits bind as raw bits, so no load flushes.
SAMPLE_ENTRIES(f32, uint)
SAMPLE_ENTRIES(bf16, ushort)
