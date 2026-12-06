#include <tessera/1/core>
#include "self_copy.cuh"
#include "arx_wire.cuh"
#include "split.cuh"

using namespace tessera;

#define ARX_THREADS 256
#ifdef ARX_MIN_BLOCKS
#define ARX_BOUNDS __launch_bounds__(ARX_THREADS, ARX_MIN_BLOCKS)
#else
#define ARX_BOUNDS
#endif

#define ARX_DEF(NAME, BODY, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 to_p, u32 n, u32 me, u32 nr, u32 lanes, \
        u64 timeout) { TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, \
        flag_p, ctl_p, state, blocks, from_p, to_p, n, me, nr, lanes, timeout); }

#define ARX_SEND1_DEF(NAME, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 ctl_p, u64* state, u32* blocks, \
        u64 from_p, u32 n, u32 lanes) { TESSERA_PDL_WAIT(); \
        arx::one_send_body<arx::Wire::WIRE, LOCAL_BF16>(send_p, ctl_p, state, blocks, from_p, n, \
        lanes); }

#define ARX_NORM_DEF(NAME, BODY, WIRE, LOCAL_BF16) \
    extern "C" __global__ ARX_BOUNDS void NAME(u64 send_p, u64 recv_p, u64 flag_p, u64 ctl_p, \
        u64* state, u32* blocks, u64 from_p, u64 resid_p, u64 weight_p, u64 out_p, u64 save_p, \
        u32 rows, u32 width, u32 eps_bits, u32 w_bf16_u, u32 me, u32 nr, u32 lanes, u64 timeout) { \
        TESSERA_PDL_WAIT(); arx::BODY<arx::Wire::WIRE, LOCAL_BF16>(send_p, recv_p, flag_p, ctl_p, \
        state, blocks, from_p, resid_p, weight_p, out_p, save_p, rows, width, eps_bits, w_bf16_u, \
        me, nr, lanes, timeout); }

ARX_SEND1_DEF(tessera_arx_one_send_bf16, Bf16, false)
ARX_SEND1_DEF(tessera_arx_one_send_f32, F32, false)
ARX_SEND1_DEF(tessera_arx_one_send_fp8, Fp8, false)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_bf16, Bf16, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_f32, F32, true)
ARX_SEND1_DEF(tessera_arx_one_send_bf16io_fp8, Fp8, true)

ARX_DEF(tessera_arx_one_wait_bf16, one_wait_body, Bf16, false)
ARX_DEF(tessera_arx_one_wait_f32, one_wait_body, F32, false)
ARX_DEF(tessera_arx_one_wait_fp8, one_wait_body, Fp8, false)
ARX_DEF(tessera_arx_one_wait_bf16io_bf16, one_wait_body, Bf16, true)
ARX_DEF(tessera_arx_one_wait_bf16io_f32, one_wait_body, F32, true)
ARX_DEF(tessera_arx_one_wait_bf16io_fp8, one_wait_body, Fp8, true)

ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16, one_wait_norm_body, Bf16, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_f32, one_wait_norm_body, F32, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_fp8, one_wait_norm_body, Fp8, false)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_bf16, one_wait_norm_body, Bf16, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_f32, one_wait_norm_body, F32, true)
ARX_NORM_DEF(tessera_arx_one_wait_norm_bf16io_fp8, one_wait_norm_body, Fp8, true)
