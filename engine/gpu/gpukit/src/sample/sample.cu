// Vectorized on-GPU top-k/top-p/min-p/temperature sampler for F32 logits.

#define SAMPLE_THREADS 256u
#define SAMPLE_WARPS 8u
#define SAMPLE_EXACT 256u
#define SAMPLE_BINS 256u

struct SampleParam {
    float temp;
    float top_p;
    float min_p;
    float unit;
    unsigned int top_k;
};

__device__ __forceinline__ float sample_neg_inf() {
    return __builtin_bit_cast(float, 0xff800000u);
}

__device__ __forceinline__ void sample_max_upd(
    float v, unsigned int i, float& best, unsigned int& arg) {
    bool better = isfinite(v) && ((v > best) || (v == best && i < arg));
    if (better) {
        best = v;
        arg = i;
    }
}

// Reads `v` from lane `lane + off`, else keeps it.
__device__ __forceinline__ int sample_down(int v, unsigned int lane, unsigned int off) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    unsigned int src = (lane + off < 32u) ? lane + off : lane;
    return __builtin_amdgcn_ds_bpermute(int(src << 2u), v);
#else
    (void)lane;
    return __shfl_down_sync(0xffffffffu, v, off);
#endif
}

__device__ __forceinline__ void sample_wave_max(float& v, unsigned int& i, unsigned int lim) {
    unsigned int lane = threadIdx.x & 31u;
    for (unsigned int off = lim; off > 0u; off >>= 1u) {
        float ov = __builtin_bit_cast(float, sample_down(__builtin_bit_cast(int, v), lane, off));
        unsigned int oi = static_cast<unsigned int>(sample_down(int(i), lane, off));
        sample_max_upd(ov, oi, v, i);
    }
}

__device__ __forceinline__ void sample_block_max(
    float& v, unsigned int& i, unsigned int tid, unsigned int width,
    float* sm_v, unsigned int* sm_i) {
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    sample_wave_max(v, i, 16u);
    if (lane == 0u) {
        sm_v[warp] = v;
        sm_i[warp] = i;
    }
    __syncthreads();
    if (warp == 0u) {
        v = (lane < SAMPLE_WARPS) ? sm_v[lane] : sample_neg_inf();
        i = (lane < SAMPLE_WARPS) ? sm_i[lane] : width;
        sample_wave_max(v, i, 4u);
    }
}

// Logits before the first 16-byte boundary of the row.
__device__ __forceinline__ unsigned int sample_lead(const float* row_ptr, unsigned int vocab) {
    unsigned int rem = static_cast<unsigned int>((reinterpret_cast<unsigned long long>(row_ptr) & 15u) >> 2u);
    unsigned int lead = (rem == 0u) ? 0u : (4u - rem);
    return (lead > vocab) ? vocab : lead;
}

// Calls `f(v, i)` on every logit, in coalesced vector loads.
template <class F>
__device__ __forceinline__ void sample_each(
    const float* row_ptr, unsigned int vocab, unsigned int tid, F f) {
    unsigned int lead = sample_lead(row_ptr, vocab);
    if (tid < lead) f(row_ptr[tid], tid);
    unsigned int count = (vocab - lead) >> 2u;
    const float4* vptr = reinterpret_cast<const float4*>(row_ptr + lead);
#pragma unroll 4
    for (unsigned int v = tid; v < count; v += SAMPLE_THREADS) {
        float4 d = vptr[v];
        unsigned int base = lead + (v << 2u);
        f(d.x, base);
        f(d.y, base + 1u);
        f(d.z, base + 2u);
        f(d.w, base + 3u);
    }
    unsigned int tail = lead + (count << 2u);
    if (tid < vocab - tail) f(row_ptr[tail + tid], tail + tid);
}

// Calls `f` over this thread's ids in order, until true.
template <class F>
__device__ __forceinline__ void sample_chunk(
    const float* row_ptr, unsigned int vocab, unsigned int tid, F f) {
    unsigned int lead = sample_lead(row_ptr, vocab);
    unsigned int count = (vocab - lead) >> 2u;
    if (tid == 0u) {
        for (unsigned int i = 0u; i < lead; ++i) {
            if (f(row_ptr[i], i)) return;
        }
    }
    unsigned int per = (count + SAMPLE_THREADS - 1u) / SAMPLE_THREADS;
    unsigned int v0 = tid * per;
    unsigned int v1 = (v0 + per < count) ? v0 + per : count;
    const float4* vptr = reinterpret_cast<const float4*>(row_ptr + lead);
    for (unsigned int v = v0; v < v1; ++v) {
        float4 d = vptr[v];
        unsigned int base = lead + (v << 2u);
        if (f(d.x, base) || f(d.y, base + 1u) || f(d.z, base + 2u) || f(d.w, base + 3u)) return;
    }
    if (tid == SAMPLE_THREADS - 1u) {
        for (unsigned int i = lead + (count << 2u); i < vocab; ++i) {
            if (f(row_ptr[i], i)) return;
        }
    }
}

// The host's floor: each product and sum rounds alone.
__device__ __forceinline__ float sample_floor(float max_val, float temp, float min_p) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#pragma clang fp contract(off)
    float floor_v = max_val - 20.0f * temp;
    if (min_p > 0.0f) floor_v = fmaxf(floor_v, max_val + temp * logf(min_p));
#else
    float floor_v = __fsub_rn(max_val, __fmul_rn(20.0f, temp));
    if (min_p > 0.0f) floor_v = fmaxf(floor_v, __fadd_rn(max_val, __fmul_rn(temp, logf(min_p))));
#endif
    return floor_v;
}

// The host's target: `unit` times the weight, rounded to F32.
__device__ __forceinline__ double sample_target(float unit, double total) {
    return static_cast<double>(static_cast<float>(static_cast<double>(unit) * total));
}

// Order-preserving unsigned key of a float.
__device__ __forceinline__ unsigned int sample_key(float v) {
    unsigned int u = __builtin_bit_cast(unsigned int, v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The float whose key is `k`.
__device__ __forceinline__ float sample_unkey(unsigned int k) {
    unsigned int u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return __builtin_bit_cast(float, u);
}

// Descending key, then ascending id, as the host's `total_cmp`.
__device__ __forceinline__ bool sample_before(
    float va, unsigned int ia, float vb, unsigned int ib) {
    unsigned int ka = sample_key(va);
    unsigned int kb = sample_key(vb);
    return (ka > kb) || (ka == kb && ia < ib);
}

// Bitonic sort of 256 pairs descending by value.
__device__ __forceinline__ void sample_sort_256(
    float* sm_val, unsigned int* sm_id, unsigned int tid) {
    for (unsigned int k = 2u; k <= SAMPLE_EXACT; k <<= 1u) {
        for (unsigned int j = k >> 1u; j > 0u; j >>= 1u) {
            unsigned int ixj = tid ^ j;
            if (ixj > tid) {
                float va = sm_val[tid];
                unsigned int ia = sm_id[tid];
                float vb = sm_val[ixj];
                unsigned int ib = sm_id[ixj];
                bool desc = (tid & k) == 0u;
                bool swap = desc ? !sample_before(va, ia, vb, ib)
                                 : sample_before(va, ia, vb, ib);
                if (swap) {
                    sm_val[tid] = vb;
                    sm_id[tid] = ib;
                    sm_val[ixj] = va;
                    sm_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Weight in fixed point: integer sums ignore thread order.
__device__ __forceinline__ unsigned long long sample_fix(float w, float scale) {
    return static_cast<unsigned long long>(w * scale);
}

// Radix select over candidate keys, by count or by weight.
struct SampleSel {
    unsigned int key;
    unsigned int above;
    unsigned int at;
    unsigned int need;
    unsigned long long above_w;
    unsigned long long need_w;
    float share;
    float scale;
};

// Adds one bin's held count and weight to the histogram.
__device__ __forceinline__ void sample_flush(
    unsigned int bin, unsigned int c, unsigned long long w, bool by_weight,
    unsigned int* hcnt, unsigned long long* hw) {
    if (c == 0u) return;
    atomicAdd(&hcnt[bin], c);
    if (by_weight) atomicAdd(&hw[bin], w);
}

// Radix passes: members above `lo`, plus `lo_n` ties at `lo`.
__device__ void sample_select(
    const float* row_ptr, unsigned int vocab, unsigned int tid, float floor_v,
    float max_val, float temp, bool by_weight, unsigned int lo, unsigned int lo_n,
    unsigned int* hcnt, unsigned long long* hw, SampleSel* s) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        unsigned int mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        unsigned int prefix = s->key & mask;
        hcnt[tid] = 0u;
        hw[tid] = 0ull;
        __syncthreads();
        // Three bins held in registers spare the shared atomics.
        unsigned int b0 = 0u, b1 = 0u, b2 = 0u;
        unsigned int c0 = 0u, c1 = 0u, c2 = 0u;
        unsigned long long w0 = 0ull, w1 = 0ull, w2 = 0ull;
        sample_each(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (!isfinite(v) || v < floor_v) return;
            unsigned int key = sample_key(v);
            if (key <= lo || (key & mask) != prefix) return;
            unsigned int bin = (key >> shift) & 255u;
            unsigned long long w = by_weight ? sample_fix(expf((v - max_val) / temp), s->scale) : 0ull;
            if (c0 > 0u && b0 == bin) {
                ++c0;
                w0 += w;
            } else if (c1 > 0u && b1 == bin) {
                ++c1;
                w1 += w;
            } else if (c2 > 0u && b2 == bin) {
                ++c2;
                w2 += w;
            } else {
                sample_flush(b2, c2, w2, by_weight, hcnt, hw);
                b2 = b1;
                c2 = c1;
                w2 = w1;
                b1 = b0;
                c1 = c0;
                w1 = w0;
                b0 = bin;
                c0 = 1u;
                w0 = w;
            }
        });
        sample_flush(b0, c0, w0, by_weight, hcnt, hw);
        sample_flush(b1, c1, w1, by_weight, hcnt, hw);
        sample_flush(b2, c2, w2, by_weight, hcnt, hw);
        __syncthreads();
        if (tid == 0u) {
            if (lo_n > 0u && (lo & mask) == prefix) {
                unsigned int bin = (lo >> shift) & 255u;
                hcnt[bin] += lo_n;
                hw[bin] += lo_n * sample_fix(expf((sample_unkey(lo) - max_val) / temp), s->scale);
            }
            // First pass: the limit as an F32 product, like host.
            if (shift == 24 && by_weight) {
                unsigned long long total = 0ull;
                for (unsigned int b = 0u; b < SAMPLE_BINS; ++b) total += hw[b];
                float limit = s->share * static_cast<float>(static_cast<double>(total) / s->scale);
                double need = ceil(static_cast<double>(limit) * s->scale);
                s->need_w = (need > 0.0) ? static_cast<unsigned long long>(need) : 0ull;
            }
            unsigned int acc = s->above;
            unsigned long long acc_w = s->above_w;
            unsigned int pick = SAMPLE_BINS;
            for (int b = SAMPLE_BINS - 1; b >= 0; --b) {
                if (hcnt[b] == 0u) continue;
                bool reach = by_weight ? (acc_w + hw[b] >= s->need_w) : (acc + hcnt[b] >= s->need);
                if (reach) {
                    pick = static_cast<unsigned int>(b);
                    break;
                }
                acc += hcnt[b];
                acc_w += hw[b];
            }
            if (pick < SAMPLE_BINS) {
                s->key = prefix | (pick << shift);
                s->above = acc;
                s->above_w = acc_w;
                s->at = hcnt[pick];
            }
        }
        __syncthreads();
    }
}

// Whether `v` stays: above `t`, or within `allow` ties.
__device__ __forceinline__ bool sample_kept(
    float v, float floor_v, unsigned int t, unsigned int allow, unsigned int& seen) {
    if (!isfinite(v) || v < floor_v) return false;
    unsigned int key = sample_key(v);
    if (key != t) return key > t;
    return seen++ < allow;
}

extern "C" __global__ void sample_f32(
    const float* __restrict__ logits,
    const SampleParam* __restrict__ params,
    unsigned int* __restrict__ out,
    unsigned int vocab) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row_ptr =
        logits + static_cast<unsigned long long>(row) * static_cast<unsigned long long>(vocab);
    SampleParam p = params[row];

    __shared__ float sm_val[SAMPLE_EXACT];
    __shared__ unsigned int sm_id[SAMPLE_EXACT];
    __shared__ unsigned int sm_hcnt[SAMPLE_BINS];
    __shared__ float sm_hw[SAMPLE_BINS];
    __shared__ unsigned long long sm_hq[SAMPLE_BINS];
    __shared__ float sm_red_v[SAMPLE_WARPS];
    __shared__ unsigned int sm_red_i[SAMPLE_WARPS];
    __shared__ float sm_max;
    __shared__ unsigned int sm_arg;
    __shared__ unsigned int sm_cnt;
    __shared__ unsigned int sm_pos;
    __shared__ SampleSel sm_sel;
    __shared__ unsigned int sm_win;
    __shared__ double sm_rem;

    float best = sample_neg_inf();
    unsigned int arg = vocab;
    sample_each(row_ptr, vocab, tid, [&](float v, unsigned int i) { sample_max_upd(v, i, best, arg); });
    sample_block_max(best, arg, tid, vocab, sm_red_v, sm_red_i);
    if (tid == 0u) {
        sm_max = best;
        sm_arg = (arg < vocab) ? arg : 0u;
        sm_cnt = 0u;
        sm_pos = 0u;
    }
    __syncthreads();

    float max_val = sm_max;
    unsigned int argmax_id = sm_arg;
    if (p.temp <= 0.0f || !isfinite(p.temp) || !isfinite(max_val)) {
        if (tid == 0u) out[row] = argmax_id;
        return;
    }

    float temp = p.temp;
    // Scale so `vocab` weights of one fit in 63 bits.
    int bits = 0;
    while (bits < 32 && (vocab >> bits) != 0u) ++bits;
    float scale = ldexpf(1.0f, 63 - bits);
    float floor_v = sample_floor(max_val, temp, p.min_p);

    // Large path: radix cut at key `t`, keeping `m` ties.
    unsigned int t = 0u;
    unsigned int m = 0xffffffffu;
    unsigned int ties = 0u;
    // Without top_k or top_p, every candidate stays.
    if (p.top_k > 0u || p.top_p < 1.0f) {
        unsigned int mine = 0u;
        sample_each(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (isfinite(v) && v >= floor_v) ++mine;
        });
        atomicAdd(&sm_cnt, mine);
        __syncthreads();

        unsigned int n = sm_cnt;
        if (n <= 1u) {
            if (tid == 0u) out[row] = argmax_id;
            return;
        }

        // A top_k at or past the count cuts nothing.
        bool cuts = (p.top_k > 0u && n > p.top_k) || p.top_p < 1.0f;
        unsigned int kept = n;
        bool small = cuts && n <= SAMPLE_EXACT;
        if (cuts && !small && p.top_k > 0u && n > p.top_k) {
            if (tid == 0u) sm_sel = SampleSel{0u, 0u, 0u, p.top_k, 0ull, 0ull, 0.0f, scale};
            __syncthreads();
            sample_select(row_ptr, vocab, tid, floor_v, max_val, temp, false, 0u, 0u,
                          sm_hcnt, sm_hq, &sm_sel);
            t = sm_sel.key;
            m = p.top_k - sm_sel.above;
            ties = sm_sel.at;
            kept = p.top_k;
            // A small top_k set joins the exact path.
            small = p.top_k - m + ties <= SAMPLE_EXACT;
        }

        // Exact path: gather, sort and cut like the host.
        if (small) {
            unsigned int lo = t;
            sample_each(row_ptr, vocab, tid, [&](float v, unsigned int i) {
                if (isfinite(v) && v >= floor_v && sample_key(v) >= lo) {
                    unsigned int pos = atomicAdd(&sm_pos, 1u);
                    sm_val[pos] = v;
                    sm_id[pos] = i;
                }
            });
            __syncthreads();
            unsigned int g = sm_pos;
            if (tid >= g) {
                sm_val[tid] = sample_neg_inf();
                sm_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            sample_sort_256(sm_val, sm_id, tid);
            if (tid == 0u) {
                unsigned int keep = g;
                if (p.top_k > 0u && p.top_k < keep) keep = p.top_k;
                float total = 0.0f;
                for (unsigned int i = 0u; i < keep; ++i) {
                    float w = expf((sm_val[i] - max_val) / temp);
                    sm_hw[i] = w;
                    total += w;
                }
                if (p.top_p < 1.0f && keep > 1u) {
                    float limit = p.top_p * total;
                    float acc = 0.0f;
                    for (unsigned int i = 0u; i < keep; ++i) {
                        acc += sm_hw[i];
                        if (acc >= limit) {
                            keep = i + 1u;
                            break;
                        }
                    }
                }
                // A double sum keeps tails that F32 rounds away.
                double sum = 0.0;
                for (unsigned int i = 0u; i < keep; ++i) sum += sm_hw[i];
                double target = sample_target(p.unit, sum);
                double acc = 0.0;
                unsigned int pick = argmax_id;
                for (unsigned int i = 0u; i < keep; ++i) {
                    if (sm_hw[i] <= 0.0f) continue;
                    pick = sm_id[i];
                    acc += sm_hw[i];
                    if (target < acc) break;
                }
                out[row] = pick;
            }
            return;
        }

        if (cuts && p.top_p < 1.0f && kept > 1u) {
            unsigned int lo_n = (t == 0u) ? 0u : m;
            __syncthreads();
            if (tid == 0u) sm_sel = SampleSel{0u, 0u, 0u, 0u, 0ull, 0ull, p.top_p, scale};
            __syncthreads();
            sample_select(row_ptr, vocab, tid, floor_v, max_val, temp, true, t, lo_n,
                          sm_hcnt, sm_hq, &sm_sel);
            unsigned long long w = sample_fix(expf((sample_unkey(sm_sel.key) - max_val) / temp), scale);
            unsigned long long gap = (sm_sel.need_w > sm_sel.above_w) ? sm_sel.need_w - sm_sel.above_w : 0ull;
            unsigned long long q = (w > 0ull) ? (gap + w - 1ull) / w : gap;
            unsigned int at = sm_sel.at;
            unsigned int mp = (q >= at) ? at : static_cast<unsigned int>(q > 0ull ? q : 1ull);
            if (sm_sel.key != t || t == 0u) ties = at;
            t = sm_sel.key;
            m = mp;
        }
    }

    // Ties at `t` stay in id order, as on host.
    unsigned int allow = 0xffffffffu;
    if (m < ties) {
        unsigned int here = 0u;
        sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int) {
            if (isfinite(v) && v >= floor_v && sample_key(v) == t) ++here;
            return false;
        });
        sm_hcnt[tid] = here;
        __syncthreads();
        if (tid == 0u) {
            unsigned int before = 0u;
            for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) {
                unsigned int c = sm_hcnt[k];
                unsigned int left = (m > before) ? m - before : 0u;
                sm_hcnt[k] = (left < c) ? left : c;
                before += c;
            }
        }
        __syncthreads();
        allow = sm_hcnt[tid];
    }

    float my_w = 0.0f;
    unsigned int seen = 0u;
    sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int) {
        if (sample_kept(v, floor_v, t, allow, seen)) my_w += expf((v - max_val) / temp);
        return false;
    });
    sm_hw[tid] = my_w;
    __syncthreads();

    if (tid == 0u) {
        double total = 0.0;
        for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) {
            total += sm_hw[k];
        }
        double target = sample_target(p.unit, total);
        double acc = 0.0;
        unsigned int win = SAMPLE_THREADS;
        double rem = 0.0;
        unsigned int last = SAMPLE_THREADS;
        for (unsigned int k = 0u; k < SAMPLE_THREADS; ++k) {
            if (sm_hw[k] <= 0.0f) continue;
            last = k;
            double next = acc + sm_hw[k];
            if (target < next) {
                win = k;
                rem = target - acc;
                break;
            }
            acc = next;
        }
        // Rounding past the end draws from the last weighted run.
        if (win == SAMPLE_THREADS && last < SAMPLE_THREADS) {
            win = last;
            rem = sm_hw[last];
        }
        sm_win = win;
        sm_rem = rem;
        if (win == SAMPLE_THREADS) out[row] = argmax_id;
    }
    __syncthreads();

    if (tid == sm_win) {
        float acc = 0.0f;
        unsigned int pick = argmax_id;
        double rem = sm_rem;
        seen = 0u;
        sample_chunk(row_ptr, vocab, tid, [&](float v, unsigned int i) {
            if (!sample_kept(v, floor_v, t, allow, seen)) return false;
            float w = expf((v - max_val) / temp);
            if (w <= 0.0f) return false;
            pick = i;
            acc += w;
            return rem < static_cast<double>(acc);
        });
        out[row] = pick;
    }
}
