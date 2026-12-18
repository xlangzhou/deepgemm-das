// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM256 x BN256 x BK64, 512 threads (8 waves x 2 blocks/CU = 16 waves/CU on gfx936/gfx938).
// High-MFU branch-free RAW-free rolling-LDS W4A8 contiguous GEMM kernel (mode 1007):
// - RAW-free mma_m4 (all k_half=0 before k_half=1) eliminates accumulator RAW stalls.
// - Rolling double-buffered a[0..3]/a[4..7] overlaps ds_read_b128 with MMAC chunks.
// - Hoisted load_a/load_b before INT4 decode overlaps VMEM issue with unpack VALU.
// - Branch-free steady-state K-loop (peeled stage 0 and final stage).
// - B keeps native HIPC W4 shuffle [E, K/64, N/32, 4, 32, 8]; B scales are pre-divided by 16.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <torch/extension.h>
#include <cstdint>
#include <string>

namespace gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_contiguous_wasp_bm256_bn256_bk64 {

using bhalf_t   = __hip_bfloat16;
using vec2_fp32 = __attribute__((__vector_size__(2 * sizeof(float)))) float;
using vec8_int8 = __attribute__((__vector_size__(8 * sizeof(int8_t)))) int8_t;
using vec4_int  = __attribute__((__vector_size__(4 * sizeof(int32_t)))) int32_t;
using vec2_bf16 = __attribute__((__vector_size__(2 * sizeof(unsigned short)))) unsigned short;
using bf16x8_bits = __attribute__((__vector_size__(8 * sizeof(uint16_t)))) uint16_t;
union bf16x8_pair_bits { bf16x8_bits u16x8; vec2_bf16 pair[4]; };

typedef int32_t dword2_t __attribute__((ext_vector_type(2)));
typedef int32_t dword4_t __attribute__((ext_vector_type(4)));
typedef int32_t buffer_rsrc_t __attribute__((ext_vector_type(4)));

struct DeepGemmParamsBM256 {
    const int8_t* __restrict__ a_ptr;
    const int8_t* __restrict__ b_ptr;
    bhalf_t* __restrict__ d_ptr;
    const float* __restrict__ scale_a_ptr;
    const float* __restrict__ scale_b_ptr;
    const int32_t* __restrict__ m_indices;
    int m;
    int n;
    int k;
    int d_stride;
    int experts;
};

__device__ __forceinline__ vec4_int mmac_4interleave_i8(
    const vec8_int8& v1, const vec8_int8& v2, const vec4_int& v3) {
    return __builtin_hcu_mmac_i32_16x16x32_i8(v1, v2, v3);
}

__host__ __device__ __forceinline__ vec2_bf16 down_cast_pair_f32_bf16(const vec2_fp32& source) {
#if defined(__gfx92a__) || defined(__gfx938__)
    auto result = __builtin_hcu_cvt_pk_bf16_f32(source[0], source[1], false);
    return *(vec2_bf16*)(&result);
#else
    uint32_t ua, ub;
    float a = source[0], b = source[1];
    __builtin_memcpy(&ua, &a, sizeof(uint32_t));
    __builtin_memcpy(&ub, &b, sizeof(uint32_t));
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    uint32_t packed = (ua >> 16) | (ub & 0xffff0000u);
    return *(vec2_bf16*)(&packed);
#endif
}

__device__ __forceinline__ buffer_rsrc_t make_buffer_rsrc(const void* ptr, uint32_t size_bytes) {
    buffer_rsrc_t r;
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    r[0] = (int32_t)(addr & 0xffffffff);
    r[1] = (int32_t)(addr >> 32);
    r[2] = (int32_t)size_bytes;
    r[3] = 0x00020000;
    return r;
}

__device__ __forceinline__ void barrier() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__global__ __launch_bounds__(512, 2)
void w4a8_m3_bf_bm256_kernel(DeepGemmParamsBM256 p) {
    constexpr int M_TILES = 16;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int base = by * 256;
    if (base >= p.m) return;
    const int expert = __builtin_hcu_readfirstlane(p.m_indices[base]);
    if (expert < 0 || expert >= p.experts) return;

    const int tid = threadIdx.x;
    const int wave = __builtin_hcu_readfirstlane(tid >> 6); // 0..7
    const int lane = tid & 63;
    const int row = lane & 15;
    const int cg  = lane >> 4;
    const int wn  = wave; // 0..7 -> 8 x N32 = BN256

    extern __shared__ int8_t smem[];
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem));
    const uint32_t lds_read_base = lds_base + uint32_t(row * 64 + ((cg ^ (row & 3)) * 16));

    const uint32_t a_span = uint32_t(min(256, p.m - base)) * uint32_t(p.k);
    const buffer_rsrc_t ar = make_buffer_rsrc(p.a_ptr + int64_t(base) * p.k, a_span);
    const uint32_t k_swiz = uint32_t(((lane & 3) ^ ((lane >> 2) & 3)) << 4);

    const int t0 = wave * 2;
    const int t1 = wave * 2 + 1;
    const int r0 = t0 * 16 + (lane >> 2);
    const int r1 = t1 * 16 + (lane >> 2);
    uint32_t av0 = 0x80000000u, av1 = 0x80000000u;
    if (base + r0 < p.m && p.m_indices[base + r0] == expert) {
        av0 = uint32_t(r0) * uint32_t(p.k) + k_swiz;
    }
    if (base + r1 < p.m && p.m_indices[base + r1] == expert) {
        av1 = uint32_t(r1) * uint32_t(p.k) + k_swiz;
    }

    const char* be = reinterpret_cast<const char*>(p.b_ptr) + int64_t(expert) * p.n * p.k / 2;
    const buffer_rsrc_t br = make_buffer_rsrc(be, 0x80000000u);
    const int n32 = p.n >> 5;
    const uint32_t b_lane = uint32_t(cg * 256 + row * 16);

    vec4_int acc[M_TILES][2];
    dword4_t packed[2];
    union Reg8 { dword2_t d2; vec8_int8 i8; } bd[4];
    union Reg16 { dword4_t d4; vec8_int8 i8[2]; } a[8];

    auto load_a = [&]<int STAGE_BUF>(int stage) {
        const uint32_t off = uint32_t(stage * 64);
        const uint32_t m0_0 = uint32_t(STAGE_BUF * 16384 + t0 * 1024);
        const uint32_t m0_1 = uint32_t(STAGE_BUF * 16384 + t1 * 1024);
        asm volatile(
            "s_mov_b32 m0, %2\n\t"
            "buffer_load_dwordx4 %0, %4, %5 offen lds\n\t"
            "s_mov_b32 m0, %3\n\t"
            "buffer_load_dwordx4 %1, %4, %5 offen lds\n"
            :: "v"(av0), "v"(av1), "s"(m0_0), "s"(m0_1), "s"(ar), "s"(off) : "m0", "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto load_b = [&]<int BUF>(int stage) {
        auto* pr = packed;
        const uint32_t soff = __builtin_hcu_readfirstlane(uint32_t((stage * n32 + bx * 8 + wn) * 1024));
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
                     : "=&v"(pr[BUF]) : "v"(b_lane), "s"(br), "s"(soff) : "memory");
        __builtin_hcu_sched_barrier(0);
    };

    auto read_a_q = [&]<int STAGE_BUF, int Q, int A_OFF>() {
        auto* r = a + A_OFF;
        const uint32_t off = lds_read_base + uint32_t(STAGE_BUF * 16384 + Q * 4096);
        asm volatile(
            "ds_read_b128 %0, %4 offset:0\n\t"
            "ds_read_b128 %1, %4 offset:1024\n\t"
            "ds_read_b128 %2, %4 offset:2048\n\t"
            "ds_read_b128 %3, %4 offset:3072\n"
            : "=&v"(r[0].d4), "=&v"(r[1].d4), "=&v"(r[2].d4), "=&v"(r[3].d4)
            : "v"(off) : "memory");
    };

    auto decode = [&]<int BUF>() {
        auto* pr = packed;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            union Pair { uint64_t q; uint32_t d[2]; } src, shift;
            src.d[0] = uint32_t(pr[BUF][nt * 2]);
            src.d[1] = uint32_t(pr[BUF][nt * 2 + 1]);
            asm volatile("v_lshlrev_b64 %0,4,%1\n" : "=v"(shift.q) : "v"(src.q));
            bd[nt * 2].d2     = {int32_t(src.d[0] & 0xf0f0f0f0u), int32_t(shift.d[0] & 0xf0f0f0f0u)};
            bd[nt * 2 + 1].d2 = {int32_t(src.d[1] & 0xf0f0f0f0u), int32_t(shift.d[1] & 0xf0f0f0f0u)};
        }
    };

    auto mma_m4 = [&]<int M_OFF, int A_OFF, bool FIRST>() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mi = M_OFF + i;
            const int ai = A_OFF + i;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if constexpr (FIRST) {
                    vec4_int zero = {};
                    auto* c = acc; auto* ar_r = a; auto* br_r = bd;
                    asm volatile("v_mmac_i32_16x16x32_i8 %0,%1,%2,%3\n"
                                 : "=&v"(c[mi][nt])
                                 : "v"(ar_r[ai].i8[0]), "v"(br_r[nt * 2].i8), "v"(zero));
                } else {
                    acc[mi][nt] = mmac_4interleave_i8(a[ai].i8[0], bd[nt * 2].i8, acc[mi][nt]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mi = M_OFF + i;
            const int ai = A_OFF + i;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mi][nt] = mmac_4interleave_i8(a[ai].i8[1], bd[nt * 2 + 1].i8, acc[mi][nt]);
            }
        }
    };

    const int stages = p.k >> 6;
    load_a.template operator()<0>(0);
    load_b.template operator()<0>(0);
    asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(packed[0]) :: "memory");
    barrier();

    auto step_body = [&]<int CUR, bool FIRST, bool HAS_NEXT>(int stage) {
        constexpr int NXT = CUR ^ 1;
        read_a_q.template operator()<CUR, 0, 0>();
        read_a_q.template operator()<CUR, 1, 4>();
        auto* pr = packed;
        asm volatile("s_waitcnt vmcnt(0)\n" : "+v"(pr[CUR]) :: "memory");
        __builtin_hcu_sched_barrier(0);
        if constexpr (HAS_NEXT) {
            load_a.template operator()<NXT>(stage + 1);
            load_b.template operator()<NXT>(stage + 1);
        }
        decode.template operator()<CUR>();

        asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);
        mma_m4.template operator()<0, 0, FIRST>();

        read_a_q.template operator()<CUR, 2, 0>();
        asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);
        mma_m4.template operator()<4, 4, FIRST>();

        read_a_q.template operator()<CUR, 3, 4>();
        asm volatile("s_waitcnt lgkmcnt(4)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);
        mma_m4.template operator()<8, 0, FIRST>();

        asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
        __builtin_hcu_sched_barrier(0);
        mma_m4.template operator()<12, 4, FIRST>();

        if constexpr (HAS_NEXT) {
            asm volatile("s_waitcnt vmcnt(1)\n" ::: "memory");
            __builtin_hcu_sched_barrier(0);
            barrier();
        }
    };

    step_body.template operator()<0, true, true>(0);
#pragma unroll 1
    for (int k = 1; k < stages - 1; k += 2) {
        step_body.template operator()<1, false, true>(k);
        step_body.template operator()<0, false, true>(k + 1);
    }
    step_body.template operator()<1, false, false>(stages - 1);

    const float* sa = p.scale_a_ptr;
    const float* sb = p.scale_b_ptr + int64_t(expert) * p.n;
    float bs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bs[i] = sb[bx * 256 + wn * 32 + cg * 8 + i];
    }

    const uint32_t col_base = uint32_t(bx * 256 + wn * 32 + cg * 8);
    const uint64_t d_span = uint64_t(min(256, p.m - base)) * uint64_t(p.d_stride) * sizeof(bhalf_t);
    const bool use_buf_store = (d_span <= 0x7fffffffull);
    const buffer_rsrc_t dr = make_buffer_rsrc(p.d_ptr + int64_t(base) * p.d_stride, uint32_t(d_span));

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int local_r = mi * 16 + row;
        const int mr = base + local_r;
        if (mr < p.m && p.m_indices[mr] == expert) {
            const float as = sa[mr];
            bf16x8_pair_bits bits;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                vec2_fp32 v = {float(acc[mi][0][r]), float(acc[mi][1][r])};
                v = v * vec2_fp32{as, as};
                v = v * vec2_fp32{bs[2 * r], bs[2 * r + 1]};
                bits.pair[r] = down_cast_pair_f32_bf16(v);
            }
            if (use_buf_store) {
                const uint32_t boff = uint32_t((uint64_t(local_r) * uint64_t(p.d_stride) + col_base) * sizeof(bhalf_t));
                asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                             :: "v"(bits.u16x8), "v"(boff), "s"(dr) : "memory");
            } else {
                *reinterpret_cast<bf16x8_bits*>(p.d_ptr + int64_t(mr) * p.d_stride + col_base) = bits.u16x8;
            }
        }
    }
}

inline bool is_gfx936_gfx938() {
    int device_id = 0;
    TORCH_CHECK(hipGetDevice(&device_id) == hipSuccess, "failed to get HIP device");
    hipDeviceProp_t prop{};
    TORCH_CHECK(hipGetDeviceProperties(&prop, device_id) == hipSuccess, "failed to query HIP device properties");
    const std::string arch_name(prop.gcnArchName);
    return arch_name.rfind("gfx936", 0) == 0 || arch_name.rfind("gfx938", 0) == 0;
}

inline torch::Tensor run(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor output,
    torch::Tensor input_scale,
    torch::Tensor weight_scale,
    torch::Tensor m_indices) {
    const c10::OptionalDeviceGuard device_guard(device_of(input));
    TORCH_CHECK(is_gfx936_gfx938(), "unsupported GPU architecture for W4A8 mode 1007");
    TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() && output.is_cuda() &&
                    input_scale.is_cuda() && weight_scale.is_cuda() && m_indices.is_cuda(),
                "all tensors must be CUDA/HIP tensors");
    TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() && output.is_contiguous() &&
                    input_scale.is_contiguous() && weight_scale.is_contiguous() && m_indices.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(input.scalar_type() == at::kChar, "input must be int8");
    TORCH_CHECK(packed_weight.scalar_type() == at::kChar, "packed_weight must be int8");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "W4A8 M3-BF mode 1007 currently supports BF16 output");
    TORCH_CHECK(input_scale.scalar_type() == at::kFloat, "input_scale must be float32");
    TORCH_CHECK(weight_scale.scalar_type() == at::kFloat, "weight_scale must be float32");
    TORCH_CHECK(m_indices.scalar_type() == at::kInt, "m_indices must be int32");

    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int n = static_cast<int>(output.size(1));
    const int e = static_cast<int>(packed_weight.size(0));
    TORCH_CHECK(m > 0 && n > 0 && k > 0, "empty tensor");
    TORCH_CHECK(n % 256 == 0, "W4A8 mode 1007 requires N % 256 == 0, got N=", n);
    TORCH_CHECK(k >= 128 && k % 128 == 0, "W4A8 mode 1007 requires K >= 128 and K % 128 == 0, got K=", k);
    TORCH_CHECK(m % 64 == 0, "W4A8 mode 1007 requires M % 64 == 0, got M=", m);

    DeepGemmParamsBM256 params{};
    params.a_ptr = input.data_ptr<int8_t>();
    params.b_ptr = packed_weight.data_ptr<int8_t>();
    params.d_ptr = reinterpret_cast<bhalf_t*>(output.data_ptr());
    params.scale_a_ptr = input_scale.data_ptr<float>();
    params.scale_b_ptr = weight_scale.data_ptr<float>();
    params.m_indices = m_indices.data_ptr<int32_t>();
    params.m = m;
    params.n = n;
    params.k = k;
    params.d_stride = n;
    params.experts = e;

    const hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    dim3 grid(n / 256, (m + 255) / 256, 1);
    dim3 block(512, 1, 1);
    hipLaunchKernelGGL(w4a8_m3_bf_bm256_kernel, grid, block, 32768, stream, params);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "w4a8_m3_bf_bm256_kernel launch failed");
    return output;
}

} // namespace gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_contiguous_wasp_bm256_bn256_bk64
