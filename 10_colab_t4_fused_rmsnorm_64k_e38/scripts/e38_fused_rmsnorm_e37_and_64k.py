"""SILICON-E38-FUSED-RMSNORM-E37-AND-64K: same-process Tesla T4 head-to-head.

Operation SILICON E38 extends the E37 champion to a complete Llama-3-8B decode layer WITH both
pre-attention RMSNorm and post-attention RMSNorm, plus 64K ultra-long context scaling on a single
16 GB 70 W Tesla T4 (SM75, M in {1, 2, 4, 8, 16}):

  * Suite 1 (layer_32k, L = 32,768): E38 vs E37 vs E36 vs FP16-GQA vs FP16-Base
  * Suite 2 (layer_64k, L = 65,536): E38 vs E37 vs FP16-GQA vs FP16-Base

E38 Zero-Intermediate-DRAM Fusion Architecture (0 bytes register spills across all kernels):
  1. Static RMSNorm gamma weights (gamma1, gamma2) are folded once offline into W_qkv and W_g/W_u
     (standard production W4 quantization equivalence: RMSNorm(x,gamma)@W^T == inv_rms(x)*(x@(W*gamma)^T)),
     eliminating all runtime gamma loads and inner-loop FP32 normalization ALU overhead across CTAs.
  2. Fused RMSNorm + W4A16 QKV: computes dynamic per-token rsqrt(mean(x^2)+eps) online with ZERO extra
     reads of X (single-pass during sX load at M=1,2; single-pass in-register accumulation over x_pref
     during the kt loop at M=4,8,16!) and scales outputs once in the epilogue. Eliminates pre-attn
     RMSNorm launch & x_norm1 DRAM buffer.
  3. 1-warp-per-CTA CUDA warp-shuffle FWHT128 Q-rotation + KV-INT8 quantization (48*M CTAs -> full
     40-SM saturation even at M=1,2).
  4. Split-KV INT8 SM75 mma.m16n8k8 + ldmatrix attention (verbatim E36 engine) + fused rms_buf zero
     inside reduce_splitk_attn (zero cudaMemset launch).
  5. Fused O_proj + Residual + sum_sq: computes h = attn @ W_o^T + x AND warp-reduces h^2 into
     rms_buf[0..M-1] in the epilogue (both M=1,2 SIMT and M=4,8,16 reduce_sk2_res_rmssq), precomputing
     post-attn RMS for free while keeping E37's fast N_SUB=2 Split-K=2 MMA core.
  6. Fused RMSNorm + W4A16 SwiGLU (gate+up+SiLU*mul): ZERO extra ops in prologue or inner kt loop!
     Reads precomputed rms_buf[m] once in the epilogue and scales gate/up before SiLU*mul (eliminates
     post-attn RMSNorm launch & h_norm2 DRAM buffer, plus 4 blocks/SM occupancy at M=2).
  7. Retains E37's 7 blocks/SM BK_T=1024 M=2 Down_proj+Res kernel (verified faster than lower-occupancy BK_T=3584).

E37 and E36 both receive an optimal single-launch vectorized float4 CUDA RMSNorm kernel (0 spills)
so E38 is tested against the strongest honest unfused-RMSNorm champion, never a strawman.

Run (~5-7 minutes of T4 GPU time; progress to stderr, JSON receipt to stdout):
    colab run --gpu T4 --timeout 900 e38_fused_rmsnorm_e37_and_64k.py > receipt.txt
The receipt is the JSON between ===E38_JSON_BEGIN=== and ===E38_JSON_END===.

Offline proofs (no GPU, torch, or triton needed):
    python3 e38_fused_rmsnorm_e37_and_64k.py --self-test
    python3 e38_fused_rmsnorm_e37_and_64k.py --emit-cuda e38.cu
"""

import ctypes
import hashlib
import itertools
import json
import math
import os
import platform
import random
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

OFFLINE = "--self-test" in sys.argv or "--emit-cuda" in sys.argv
if OFFLINE:
    torch = pynvml = None
    triton, tl = SimpleNamespace(jit=lambda fn: fn), SimpleNamespace(constexpr=None)
else:
    import torch
    import triton
    import triton.language as tl

    try:
        import pynvml
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"],
            stdout=subprocess.DEVNULL,
        )
        import pynvml

SCRIPT_MARKER = '"""' + "SILICON-E38-FUSED-RMSNORM-E37-AND-64K:"
HEARTBEAT_S = 10.0
_progress = {"last": time.monotonic(), "stage": "starting"}


def log(msg):
    _progress["last"] = time.monotonic()
    print(f"[e38 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _heartbeat():
    while True:
        time.sleep(1.0)
        if time.monotonic() - _progress["last"] >= HEARTBEAT_S:
            log(f"... still running: {_progress['stage']}")


# --- Model shape (Llama-3-8B GQA decode layer, L in {32768, 65536}) ---
D_MODEL, H_Q, H_KV, HEAD_DIM, D_FF, GROUP_SIZE = 4096, 32, 8, 128, 14336, 128
GQA_G = H_Q // H_KV
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM
N_LAYERS = 32
RMS_EPS = 1e-5
SM_SCALE_F = 1.0 / math.sqrt(HEAD_DIM)
INV_SQRT_D_F = 1.0 / math.sqrt(HEAD_DIM)

# --- Protocol (90 randomized paired forward/reverse blocks/seed x 3 seeds = 270 blocks total) ---
M_LIST = [1, 2, 4, 8, 16]
SEEDS = [42, 137, 2026]
SUITES = ["layer_32k", "layer_64k"]
SUITE_SEQ_LEN = {"layer_32k": 32768, "layer_64k": 65536}
ARMS = {
    "fp16_baseline": "PyTorch FP16 reference (RMSNorm + separate Q/K/V, Gate/Up, expanded-KV SDPA)",
    "fp16_gqa_shared": "PyTorch FP16 strong rival (F.rms_norm + stacked QKV/GU, shared-KV GQA SDPA)",
    "e36_int8": "Verbatim E36 champion + fast CUDA RMSNorm (E36-INT8 attn + dual-regime W4A16 + Triton FWHT)",
    "e37_fused": "Verbatim E37 champion + fast CUDA RMSNorm (E36-INT8 attn + E37 fused W4A16 + CUDA FWHT)",
    "e38_fused": "E38 champion (Fused epilogue-RMSNorm+QKV, 1-warp FWHT, O+Res+sum_sq, Fused epilogue-RMSNorm+SwiGLU)",
}
SUITE_ARMS = {
    "layer_32k": ["fp16_baseline", "fp16_gqa_shared", "e36_int8", "e37_fused", "e38_fused"],
    "layer_64k": ["fp16_baseline", "fp16_gqa_shared", "e37_fused", "e38_fused"],
}
SUITE_RIVALS = {
    "layer_32k": ["e37_fused", "e36_int8", "fp16_gqa_shared", "fp16_baseline"],
    "layer_64k": ["e37_fused", "fp16_gqa_shared", "fp16_baseline"],
}
REF_CLOCK_MHZ = 1335.0
MIN_TIMED_ITERS = 40
MAX_TIMED_ITERS = 4000
BLOCK_WINDOW_S = float(os.environ.get("E38_BLOCK_WINDOW_S", "0.60"))
WARMUP_S = 0.18
WARMUP_MIN_ITERS = 8
BURN_IN_MIN_S, BURN_IN_MAX_S, BURN_IN_STEADY_S = 10.0, 40.0, 10.0
POLL_S = 0.005
MIN_NOISE_MARGIN = 0.01
MAX_WALL_VS_EVENT_GAP_PCT = 2.0
T4_PEAK_GB_S = 320.0
NEEDLES_PER_QUERY = 4
T95_DF2 = 4.303
BOOTSTRAP_SAMPLES = 10000

# Fixed correctness gates (declared before any GPU run)
GATES = {
    ("layer_32k", "fp16"): {"cosine": 0.9999, "cosine_without_residual": 0.9999, "max_abs_err": 0.02, "rel_l2_err": 0.01},
    ("layer_32k", "quant"): {"cosine": 0.995, "cosine_without_residual": 0.975, "max_abs_err": 0.50, "rel_l2_err": 0.10},
    ("layer_64k", "fp16"): {"cosine": 0.9999, "cosine_without_residual": 0.9999, "max_abs_err": 0.02, "rel_l2_err": 0.01},
    ("layer_64k", "quant"): {"cosine": 0.995, "cosine_without_residual": 0.975, "max_abs_err": 0.50, "rel_l2_err": 0.10},
}
COMPONENT_W4_GATE = {"cosine": 0.9999, "max_abs_err": 0.03, "rel_l2_err": 0.005}
E38_VS_E37_DIRECT_GATE = {"cosine": 0.995, "max_abs_err": 0.55, "rel_l2_err": 0.10}
FWHT_GATE = {"cosine": 0.9999, "max_abs_err": 0.01, "rel_l2_err": 0.003}
RMSNORM_GATE = {"cosine": 0.99999, "max_abs_err": 0.005, "rel_l2_err": 0.001}

CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>
using namespace nvcuda;

// =============================================================================================
// VERBATIM E36 KERNELS (attention + dual-regime W4A16 linear stack)
// =============================================================================================
__device__ __forceinline__ __half2 unpack_lo2_h2(uint32_t q) {
    uint32_t h_bits = ((q & 0x000Fu) | ((q & 0x00F0u) << 12)) | 0x64006400u;
    const __half2 bias = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
    return __hsub2(*reinterpret_cast<__half2*>(&h_bits), bias);
}

__global__ void w4a16_simt_m1_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ Wq128,
    const __half* __restrict__ Sc,
    __half* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;
    float acc = 0.0f;
    int k_chunks = K >> 5;
    const uint4* w_row = Wq128 + (size_t)n * k_chunks;
    const __half* s_row = Sc + (size_t)n * (K >> 7);
    for (int c = lane; c < k_chunks; c += 32) {
        uint4 wv = w_row[c];
        int k_base = c << 5;
        float sc_f = __half2float(s_row[k_base >> 7]);
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        const float4* x_ptr = reinterpret_cast<const float4*>(X + k_base);
        float4 x0 = x_ptr[0], x1 = x_ptr[1], x2 = x_ptr[2], x3 = x_ptr[3];
        const __half2* xh0 = reinterpret_cast<const __half2*>(&x0);
        const __half2* xh1 = reinterpret_cast<const __half2*>(&x1);
        const __half2* xh2 = reinterpret_cast<const __half2*>(&x2);
        const __half2* xh3 = reinterpret_cast<const __half2*>(&x3);
        __half2 p0 = __hmul2(unpack_lo2_h2(words[0]), xh0[0]);
        __half2 p1 = __hmul2(unpack_lo2_h2(words[0] >> 8), xh0[1]);
        p0 = __hfma2(unpack_lo2_h2(words[0] >> 16), xh0[2], p0);
        p1 = __hfma2(unpack_lo2_h2(words[0] >> 24), xh0[3], p1);
        p0 = __hfma2(unpack_lo2_h2(words[1]), xh1[0], p0);
        p1 = __hfma2(unpack_lo2_h2(words[1] >> 8), xh1[1], p1);
        p0 = __hfma2(unpack_lo2_h2(words[1] >> 16), xh1[2], p0);
        p1 = __hfma2(unpack_lo2_h2(words[1] >> 24), xh1[3], p1);
        p0 = __hfma2(unpack_lo2_h2(words[2]), xh2[0], p0);
        p1 = __hfma2(unpack_lo2_h2(words[2] >> 8), xh2[1], p1);
        p0 = __hfma2(unpack_lo2_h2(words[2] >> 16), xh2[2], p0);
        p1 = __hfma2(unpack_lo2_h2(words[2] >> 24), xh2[3], p1);
        p0 = __hfma2(unpack_lo2_h2(words[3]), xh3[0], p0);
        p1 = __hfma2(unpack_lo2_h2(words[3] >> 8), xh3[1], p1);
        p0 = __hfma2(unpack_lo2_h2(words[3] >> 16), xh3[2], p0);
        p1 = __hfma2(unpack_lo2_h2(words[3] >> 24), xh3[3], p1);
        __half2 s2 = __hadd2(p0, p1);
        acc += (__half2float(s2.x) + __half2float(s2.y)) * sc_f;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y[n] = __float2half(acc);
}

constexpr int BM = 16, BN = 64, BK = 64, BK_PAD = 72;

__global__ void w4a16_wmma_splitk_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ Wq128,
    const __half* __restrict__ Sc,
    float* __restrict__ Partial,
    int M, int N, int K, int SPLIT_K
) {
    int n_block = blockIdx.x * BN, sk = blockIdx.y;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    __shared__ __half sX[BM * BK_PAD];
    __shared__ __half sW[BN * BK_PAD];
    __shared__ float sOut[4][BM * 16];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int total_kb = K / BK;
    int kb_per_split = (total_kb + SPLIT_K - 1) / SPLIT_K;
    int kb_start = sk * kb_per_split, kb_end = min(kb_start + kb_per_split, total_kb);
    int k_chunks_total = K >> 5, g_total = K >> 7;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        int k0 = kb * BK;
        int xm = tid >> 3, xk = (tid & 7) << 3;
        if (xm < M) {
            *reinterpret_cast<float4*>(&sX[xm * BK_PAD + xk]) =
                *reinterpret_cast<const float4*>(X + (size_t)xm * K + k0 + xk);
        } else {
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&sX[xm * BK_PAD + xk]) = z;
        }
        int n_local = tid >> 1, c_local = tid & 1;
        int n_global = n_block + n_local, c_global = (k0 >> 5) + c_local;
        if (n_global < N) {
            uint4 wv = Wq128[(size_t)n_global * k_chunks_total + c_global];
            __half2 sc_h2 = __half2half2(Sc[(size_t)n_global * g_total + (k0 >> 7)]);
            uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            __half2* dst = reinterpret_cast<__half2*>(&sW[n_local * BK_PAD + (c_local << 5)]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w = words[i];
                dst[i*4 + 0] = __hmul2(unpack_lo2_h2(w), sc_h2);
                dst[i*4 + 1] = __hmul2(unpack_lo2_h2(w >> 8), sc_h2);
                dst[i*4 + 2] = __hmul2(unpack_lo2_h2(w >> 16), sc_h2);
                dst[i*4 + 3] = __hmul2(unpack_lo2_h2(w >> 24), sc_h2);
            }
        }
        __syncthreads();
        int wn = warp_id * 16;
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::load_matrix_sync(a_frag, &sX[ks], BK_PAD);
            wmma::load_matrix_sync(b_frag, &sW[wn * BK_PAD + ks], BK_PAD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(sOut[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();
    int wn_global = n_block + warp_id * 16;
    for (int idx = lane; idx < M * 16; idx += 32) {
        int m_i = idx >> 4, n_i = idx & 15;
        if (wn_global + n_i < N) Partial[((size_t)sk * M + m_i) * N + wn_global + n_i] = sOut[warp_id][m_i * 16 + n_i];
    }
}

__global__ void reduce_sk2_fp16_kernel(const float* __restrict__ Partial, __half* __restrict__ Y, int MN) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    Y[idx] = __float2half(Partial[idx] + Partial[MN + idx]);
}

namespace e36 {
constexpr int BN = 32;
constexpr int COL16 = 16;
constexpr int HD = 128;
constexpr int GQA = 4;
constexpr float LOG2E = 1.44269504f;
constexpr float LN2 = 0.69314718f;

struct alignas(256) Smem {
    uint4 k[BN * COL16];
    uint4 v[BN * COL16];
    float ks[BN];
    float vs[BN];
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t base, uint32_t flip, uint32_t off) {
    asm volatile("{ .reg .u32 a; xor.b32 a, %2, %3; add.u32 a, a, %4;\n"
                 "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [a]; }"
                 : "=r"(r0), "=r"(r1) : "r"(base), "r"(flip), "r"(off));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t base, uint32_t flip) {
    asm volatile("{ .reg .u32 a; xor.b32 a, %4, %5;\n"
                 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [a]; }"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(base), "r"(flip));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], uint32_t base, uint32_t flip) {
    asm volatile("{ .reg .u32 a; xor.b32 a, %4, %5;\n"
                 "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [a]; }"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(base), "r"(flip));
}
__device__ __forceinline__ void mma_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ void ldg128(uint4& v, const uint4* p) {
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ void st128(uint4* p, uint4 v) { *p = v; }
__device__ __forceinline__ void st32(float* p, float v) { *p = v; }
__device__ __forceinline__ float ld32(const float* p) { return *p; }
__device__ __forceinline__ float2 ld64(const float* p) { return *reinterpret_cast<const float2*>(p); }

__device__ __forceinline__ int slot(int r, int c) { return r * COL16 + (c ^ (c >> 3) ^ (r & 7)); }
__device__ __forceinline__ uint32_t chunk_base(const uint4* tile, int r, int h) {
    return smem_addr(tile) + r * (COL16 * 16) + ((h ^ (r & 7)) * 16);
}
__device__ __forceinline__ constexpr uint32_t chunk_flip(int c0) { return (uint32_t)((c0 ^ (c0 >> 3)) * 16); }
__device__ __forceinline__ uint32_t h2_bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

template <unsigned short BIAS_BITS>
__device__ __forceinline__ void unpack_i8x4_biased(uint32_t w, uint32_t& h01, uint32_t& h23) {
    uint32_t u = w ^ 0x80808080u;
    uint32_t b01 = __byte_perm(u, 0x00000064u, 0x4140u);
    uint32_t b23 = __byte_perm(u, 0x00000064u, 0x4342u);
    const __half2 bias = __halves2half2(__ushort_as_half(BIAS_BITS), __ushort_as_half(BIAS_BITS));
    h01 = h2_bits(__hsub2(*reinterpret_cast<__half2*>(&b01), bias));
    h23 = h2_bits(__hsub2(*reinterpret_cast<__half2*>(&b23), bias));
}
__device__ __forceinline__ void unpack_i8x4(uint32_t w, uint32_t& h01, uint32_t& h23) {
    unpack_i8x4_biased<0x6480>(w, h01, h23);
}
__device__ __forceinline__ void unpack_tile(uint4* tile, const uint4 (&reg)[2], int tid) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int r = it * 16 + (tid >> 3), dc = tid & 7;
        uint4 lo, hi;
        unpack_i8x4(reg[it].x, lo.x, lo.y);
        unpack_i8x4(reg[it].y, lo.z, lo.w);
        unpack_i8x4(reg[it].z, hi.x, hi.y);
        unpack_i8x4(reg[it].w, hi.z, hi.w);
        st128(&tile[slot(r, 2 * dc)], lo);
        st128(&tile[slot(r, 2 * dc + 1)], hi);
    }
}
__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xFFFFFFFFu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
}

template <int BIT>
__device__ __forceinline__ void exchange_half(float* f, float (&o_reg)[COL16][4], int& d_base, int warp, int wn, int lane) {
    constexpr int HALF = COL16 / (2 * BIT);
    const bool upper = (wn & BIT) != 0;
    __syncthreads();
    #pragma unroll
    for (int d = 0; d < HALF; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = o_reg[d][i], hi = o_reg[d + HALF][i];
            st32(&f[((warp * HALF + d) * 4 + i) * 32 + lane], upper ? lo : hi);
            o_reg[d][i] = upper ? hi : lo;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int d = 0; d < HALF; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_reg[d][i] += ld32(&f[(((warp ^ BIT) * HALF + d) * 4 + i) * 32 + lane]);
    }
    if (upper) d_base += HALF;
}

template <int WARPS_M, int WARPS_N, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void gqa_int8_mma_stage1_kernel(
    const __half* __restrict__ Q,
    const uint4* __restrict__ Kq128,
    const __half* __restrict__ Ks,
    const uint4* __restrict__ Vq128,
    const __half* __restrict__ Vs,
    float* __restrict__ MidO,
    float* __restrict__ MidM,
    float* __restrict__ MidL,
    int M_tokens, int H_Q, int SEQ_LEN, int NUM_SPLITS, float sm_scale
) {
    static_assert(WARPS_M * WARPS_N == 4, "128 threads");
    constexpr int NT = BN / (8 * WARPS_N);
    __shared__ Smem sm;

    const int pid_s = blockIdx.x, hkv = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int total_mg = M_tokens * GQA;

    uint32_t q_reg[COL16][2];
    {
        uint4* stage = reinterpret_cast<uint4*>(&sm);
        #pragma unroll
        for (int it = 0; it < 2 * WARPS_M; ++it) {
            int r = it * 8 + (tid >> 4), c = tid & 15;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (r < total_mg) {
                size_t row = (size_t)(r >> 2) * H_Q + hkv * GQA + (r & 3);
                qv = *reinterpret_cast<const uint4*>(Q + row * HD + c * 8);
            }
            st128(&stage[slot(r, c)], qv);
        }
        __syncthreads();
        const uint32_t q_base = chunk_base(stage, wm * 16 + (lane & 15), lane >> 4);
        #pragma unroll
        for (int k = 0; k < COL16; k += 2) {
            ldsm_x4(q_reg[k][0], q_reg[k][1], q_reg[k + 1][0], q_reg[k + 1][1], q_base, chunk_flip(k));
        }
        __syncthreads();
    }

    float o_reg[COL16][4];
    #pragma unroll
    for (int d = 0; d < COL16; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_reg[d][i] = 0.0f;
    }
    float m0 = -1e20f, m1 = -1e20f, l0 = 0.0f, l1 = 0.0f;

    const int tile_start = (int)(((long long)pid_s * (SEQ_LEN / BN)) / NUM_SPLITS);
    const int tile_end = (int)(((long long)(pid_s + 1) * (SEQ_LEN / BN)) / NUM_SPLITS);
    const uint4* k_head = Kq128 + (size_t)hkv * SEQ_LEN * 8;
    const uint4* v_head = Vq128 + (size_t)hkv * SEQ_LEN * 8;
    const __half* ks_head = Ks + (size_t)hkv * SEQ_LEN;
    const __half* vs_head = Vs + (size_t)hkv * SEQ_LEN;
    const float ks_mul = sm_scale * LOG2E;
    const int tok0 = wn * 8 * NT;
    const uint32_t k_base = NT == 1 ? chunk_base(sm.k, tok0 + (lane & 7), (lane >> 3) & 1)
                                    : chunk_base(sm.k, tok0 + (lane & 15), 0);
    const uint32_t v_base = NT == 1 ? chunk_base(sm.v, tok0 + (lane & 7), lane >> 3)
                          : NT == 2 ? chunk_base(sm.v, tok0 + (lane & 15), lane >> 4)
                                    : chunk_base(sm.v, tok0 + lane, 0);

    uint4 k_reg[2] = {}, v_reg[2];
    __half2 ksvs_reg = __float2half2_rn(0.0f);
    auto prefetch_k = [&](int tile) {
        const uint4* p = k_head + (size_t)tile * (BN * 8) + tid;
        ldg128(k_reg[0], p);
        ldg128(k_reg[1], p + 128);
        if (tid < BN) ksvs_reg = __halves2half2(ks_head[tile * BN + tid], vs_head[tile * BN + tid]);
    };
    if (tile_start < tile_end) prefetch_k(tile_start);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        unpack_tile(sm.k, k_reg, tid);
        if (tid < BN) {
            st32(&sm.ks[tid], __half2float(__low2half(ksvs_reg)) * ks_mul);
            st32(&sm.vs[tid], __half2float(__high2half(ksvs_reg)));
        }
        const uint4* vp = v_head + (size_t)tile * (BN * 8) + tid;
        ldg128(v_reg[0], vp);
        ldg128(v_reg[1], vp + 128);
        __syncthreads();

        float s_reg[NT][4];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_reg[j][i] = 0.0f;
        }
        if (NT == 1) {
            #pragma unroll
            for (int k = 0; k < COL16; k += 2) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, k_base, chunk_flip(k), 0);
                mma_m16n8k8(s_reg[0], q_reg[k][0], q_reg[k][1], b0);
                mma_m16n8k8(s_reg[0], q_reg[k + 1][0], q_reg[k + 1][1], b1);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < COL16; ++k) {
                #pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    uint32_t b0, b1;
                    ldsm_x2(b0, b1, k_base, chunk_flip(k), j * 8 * COL16 * 16);
                    mma_m16n8k8(s_reg[j], q_reg[k][0], q_reg[k][1], b0);
                    mma_m16n8k8(s_reg[(j + 1) % NT], q_reg[k][0], q_reg[k][1], b1);
                }
            }
        }

        float rm0 = -1e20f, rm1 = -1e20f;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float2 ks = ld64(&sm.ks[tok0 + j * 8 + t2]);
            s_reg[j][0] *= ks.x; s_reg[j][1] *= ks.y;
            s_reg[j][2] *= ks.x; s_reg[j][3] *= ks.y;
            rm0 = fmaxf(rm0, fmaxf(s_reg[j][0], s_reg[j][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[j][2], s_reg[j][3]));
        }
        const float n0 = fmaxf(m0, quad_max(rm0)), n1 = fmaxf(m1, quad_max(rm1));
        uint32_t p_reg[NT][2];
        float ps0 = 0.0f, ps1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float2 vs = ld64(&sm.vs[tok0 + j * 8 + t2]);
            float p0 = exp2f(s_reg[j][0] - n0), p1 = exp2f(s_reg[j][1] - n0);
            float p2 = exp2f(s_reg[j][2] - n1), p3 = exp2f(s_reg[j][3] - n1);
            ps0 += p0 + p1;
            ps1 += p2 + p3;
            p_reg[j][0] = h2_bits(__floats2half2_rn(p0 * vs.x, p1 * vs.y));
            p_reg[j][1] = h2_bits(__floats2half2_rn(p2 * vs.x, p3 * vs.y));
        }
        ps0 = quad_sum(ps0);
        ps1 = quad_sum(ps1);
        if (!__all_sync(0xFFFFFFFFu, n0 == m0 && n1 == m1)) {
            const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
            l0 *= a0;
            l1 *= a1;
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                o_reg[d][0] *= a0; o_reg[d][1] *= a0;
                o_reg[d][2] *= a1; o_reg[d][3] *= a1;
            }
            m0 = n0;
            m1 = n1;
        }
        l0 += ps0;
        l1 += ps1;

        unpack_tile(sm.v, v_reg, tid);
        __syncthreads();

        if (tile + 1 < tile_end) prefetch_k(tile + 1);

        if (NT == 1) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 4) {
                uint32_t b[4];
                ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + i], p_reg[0][0], p_reg[0][1], b[i]);
            }
        } else if (NT == 2) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 2) {
                uint32_t b[4];
                ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + (i >> 1)], p_reg[(i & 1) % NT][0], p_reg[(i & 1) % NT][1], b[i]);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                uint32_t b[4];
                ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d], p_reg[i % NT][0], p_reg[i % NT][1], b[i]);
            }
        }
    }

    constexpr int NOUT = COL16 / WARPS_N;
    int d_base = 0;
    if (WARPS_N > 1) {
        __syncthreads();
        float* f = reinterpret_cast<float*>(&sm);
        if (t2 == 0) {
            st32(&f[warp * 32 + g], m0);      st32(&f[warp * 32 + 8 + g], m1);
            st32(&f[warp * 32 + 16 + g], l0); st32(&f[warp * 32 + 24 + g], l1);
        }
        __syncthreads();
        float mw0[WARPS_N], mw1[WARPS_N], x0 = -1e20f, x1 = -1e20f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 32];
            mw0[w] = ld32(s + g);
            mw1[w] = ld32(s + 8 + g);
            x0 = fmaxf(x0, mw0[w]);
            x1 = fmaxf(x1, mw1[w]);
        }
        const float a0 = exp2f(m0 - x0), a1 = exp2f(m1 - x1);
        l0 = l1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 32];
            l0 += ld32(s + 16 + g) * exp2f(mw0[w] - x0);
            l1 += ld32(s + 24 + g) * exp2f(mw1[w] - x1);
        }
        m0 = x0;
        m1 = x1;
        #pragma unroll
        for (int d = 0; d < COL16; ++d) {
            o_reg[d][0] *= a0; o_reg[d][1] *= a0;
            o_reg[d][2] *= a1; o_reg[d][3] *= a1;
        }
        exchange_half<1>(f, o_reg, d_base, warp, wn, lane);
        if (WARPS_N == 4) exchange_half<2>(f, o_reg, d_base, warp, wn, lane);
    }

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int mg = wm * 16 + e * 8 + g;
        if (mg < total_mg) {
            const size_t bh = (size_t)(mg >> 2) * H_Q + hkv * GQA + (mg & 3);
            const float l = e ? l1 : l0;
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            float* row = MidO + (bh * NUM_SPLITS + pid_s) * HD;
            #pragma unroll
            for (int d = 0; d < NOUT; ++d) {
                *reinterpret_cast<float2*>(row + (d_base + d) * 8 + t2) =
                    make_float2(o_reg[d][e * 2] * inv, o_reg[d][e * 2 + 1] * inv);
            }
            if (wn == 0 && t2 == 0) {
                MidM[bh * NUM_SPLITS + pid_s] = (e ? m1 : m0) * LN2;
                MidL[bh * NUM_SPLITS + pid_s] = l;
            }
        }
    }
}
}  // namespace e36

__global__ void reduce_splitk_attn_fp16_kernel(
    const float* __restrict__ MidO, const float* __restrict__ MidM, const float* __restrict__ MidL,
    __half* __restrict__ Out, int num_splits
) {
    int bh = blockIdx.x, d = threadIdx.x;
    const float* m_row = MidM + (size_t)bh * num_splits;
    const float* l_row = MidL + (size_t)bh * num_splits;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) { float mv = m_row[s]; if (mv > m_max) m_max = mv; }
    float w_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float w = l_row[s] * expf(m_row[s] - m_max);
        w_sum += w;
        acc += MidO[((size_t)bh * num_splits + s) * 128 + d] * w;
    }
    Out[(size_t)bh * 128 + d] = __float2half(acc / fmaxf(w_sum, 1e-6f));
}

__global__ void fused_swiglu_fp16_kernel(const __half* __restrict__ GU, __half* __restrict__ Act, int M, int D_FF) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * D_FF;
    if (idx >= total) return;
    int m = idx / D_FF, j = idx % D_FF;
    size_t row_off = (size_t)m * (2 * D_FF);
    float g = __half2float(GU[row_off + j]);
    float u = __half2float(GU[row_off + D_FF + j]);
    Act[idx] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void fused_add_fp16_kernel(const __half* __restrict__ A, const __half* __restrict__ B, __half* __restrict__ C, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    C[idx] = __hadd(A[idx], B[idx]);
}

// Fast single-launch vectorized float4 CUDA RMSNorm (used by E36 and E37 for an honest unfused rival)
__global__ void rmsnorm_fp16_standalone_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ Gamma,
    __half* __restrict__ Y,
    float eps
) {
    __shared__ float sWarp[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float4* x_row = reinterpret_cast<const float4*>(X + (size_t)m * 4096);
    const float4* g_ptr = reinterpret_cast<const float4*>(Gamma);
    float4* y_row = reinterpret_cast<float4*>(Y + (size_t)m * 4096);

    float4 x0 = x_row[tid];
    float4 x1 = x_row[tid + 256];
    float sq = 0.0f;
    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a0 = __low2float(h0[k]), b0 = __high2float(h0[k]);
        float a1 = __low2float(h1[k]), b1 = __high2float(h1[k]);
        sq = fmaf(a0, a0, fmaf(b0, b0, sq));
        sq = fmaf(a1, a1, fmaf(b1, b1, sq));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    float inv = rsqrtf(tot * (1.0f / 4096.0f) + eps);

    float4 g0 = g_ptr[tid];
    float4 g1 = g_ptr[tid + 256];
    const __half2* gh0 = reinterpret_cast<const __half2*>(&g0);
    const __half2* gh1 = reinterpret_cast<const __half2*>(&g1);
    float4 o0, o1;
    __half2* oh0 = reinterpret_cast<__half2*>(&o0);
    __half2* oh1 = reinterpret_cast<__half2*>(&o1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        oh0[k] = __floats2half2_rn(__low2float(h0[k]) * inv * __low2float(gh0[k]), __high2float(h0[k]) * inv * __high2float(gh0[k]));
        oh1[k] = __floats2half2_rn(__low2float(h1[k]) * inv * __low2float(gh1[k]), __high2float(h1[k]) * inv * __high2float(gh1[k]));
    }
    y_row[tid] = o0;
    y_row[tid + 256] = o1;
}

// =============================================================================================
// VERBATIM E37 KERNELS
// =============================================================================================
namespace e37 {

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldg128(uint4& v, const uint4* p) {
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template <unsigned short BIAS0 = 0x6408u, unsigned short ADD1 = 0xD480u>
__device__ __forceinline__ void unpack_w4x8_lop3(uint32_t w, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) {
    const __half2 bias0 = __halves2half2(__ushort_as_half(BIAS0), __ushort_as_half(BIAS0));
    const __half2 mul1  = __halves2half2(__ushort_as_half(0x2C00u), __ushort_as_half(0x2C00u));
    const __half2 add1  = __halves2half2(__ushort_as_half(ADD1), __ushort_as_half(ADD1));
    uint32_t r0 = lop3_and_or(w, 0x000F000Fu, 0x64006400u);
    uint32_t r1 = lop3_and_or(w, 0x00F000F0u, 0x64006400u);
    uint32_t w8 = w >> 8;
    uint32_t r2 = lop3_and_or(w8, 0x000F000Fu, 0x64006400u);
    uint32_t r3 = lop3_and_or(w8, 0x00F000F0u, 0x64006400u);
    __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&r0), bias0);
    __half2 h1 = __hfma2(*reinterpret_cast<__half2*>(&r1), mul1, add1);
    __half2 h2 = __hsub2(*reinterpret_cast<__half2*>(&r2), bias0);
    __half2 h3 = __hfma2(*reinterpret_cast<__half2*>(&r3), mul1, add1);
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
    b2 = *reinterpret_cast<uint32_t*>(&h2);
    b3 = *reinterpret_cast<uint32_t*>(&h3);
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t base, uint32_t flip) {
    asm volatile("{ .reg .u32 a; xor.b32 a, %4, %5;\n"
                 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [a]; }"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(base), "r"(flip));
}
__device__ __forceinline__ void mma_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ int slot16(int r, int c) { return r * 16 + (c ^ (c >> 3) ^ (r & 7)); }
__device__ __forceinline__ uint32_t chunk_base16(const uint4* tile, int r, int h) {
    return smem_addr(tile) + r * 256 + ((h ^ (r & 7)) * 16);
}
__device__ __forceinline__ constexpr uint32_t chunk_flip16(int c0) { return (uint32_t)((c0 ^ (c0 >> 3)) * 16); }
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xFFFFFFFFu, x, 1);
    return x + __shfl_xor_sync(0xFFFFFFFFu, x, 2);
}
__device__ __forceinline__ __half2 h2_from_u32(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

__global__ void unpack_w4_probe_kernel(__half* __restrict__ Out) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= 128) return;
    int val = i >> 3, pos = i & 7;
    uint32_t noise = (uint32_t)val * 0x9E3779B1u + 0x7F4A7C15u;
    int shift = pos * 4;
    uint32_t w = (noise & ~(0xFu << shift)) | ((uint32_t)val << shift);
    uint32_t g[4], b[4];
    unpack_w4x8_lop3<0x6408u, 0xD480u>(w, g[0], g[1], g[2], g[3]);
    unpack_w4x8_lop3<0x6409u, 0xD490u>(w, b[0], b[1], b[2], b[3]);
    int step = pos & 3, hi = pos >> 2;
    Out[i]       = __ushort_as_half((unsigned short)(g[step] >> (16 * hi)));
    Out[128 + i] = __ushort_as_half((unsigned short)(b[step] >> (16 * hi)));
}

template <int TILE_M, int K_FIXED, int THREADS, int BLOCKS_PER_SM, bool HAS_RES>
__global__ __launch_bounds__(THREADS, BLOCKS_PER_SM)
void simt_persistent_linear_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    const __half* __restrict__ Res,
    __half* __restrict__ Y,
    int N
) {
    __shared__ __half sX[TILE_M * K_FIXED];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    constexpr int K_TILES = K_FIXED >> 7;
    constexpr int TOTAL_V4 = (TILE_M * K_FIXED) >> 3;

    const float4* x_v4 = reinterpret_cast<const float4*>(X);
    float4* sx_v4 = reinterpret_cast<float4*>(sX);
    for (int i = tid; i < TOTAL_V4; i += THREADS) sx_v4[i] = x_v4[i];
    __syncthreads();

    const int n_tiles_total = N >> 3;
    constexpr int WPC = THREADS >> 5;
    for (int nt = blockIdx.x * WPC + warp; nt < n_tiles_total; nt += gridDim.x * WPC) {
        float acc[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

        const uint4* w_ptr = W + ((size_t)nt * K_TILES) * 32 + lane;
        const __half* s_ptr = Sc + ((size_t)nt * K_TILES) * 8 + g;
        uint4 wv_cur;
        ldg128(wv_cur, w_ptr);

        for (int kt = 0; kt < K_TILES; ++kt) {
            uint4 wv_next;
            if (kt + 1 < K_TILES) ldg128(wv_next, w_ptr + 32);
            float sc_f = __half2float(*s_ptr);
            w_ptr += 32; s_ptr += 8;

            __half2 p0[TILE_M], p1[TILE_M];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                p0[m] = __float2half2_rn(0.0f);
                p1[m] = __float2half2_rn(0.0f);
            }
            const int k0 = kt * 128 + t2;
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1);
                __half2 h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
                int kj = k0 + j * 32;
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const __half* xm = &sX[m * K_FIXED + kj];
                    p0[m] = __hfma2(h0, *reinterpret_cast<const __half2*>(xm + 0),  p0[m]);
                    p1[m] = __hfma2(h1, *reinterpret_cast<const __half2*>(xm + 8),  p1[m]);
                    p0[m] = __hfma2(h2, *reinterpret_cast<const __half2*>(xm + 16), p0[m]);
                    p1[m] = __hfma2(h3, *reinterpret_cast<const __half2*>(xm + 24), p1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                __half2 s2 = __hadd2(p0[m], p1[m]);
                acc[m] = fmaf(__low2float(s2) + __high2float(s2), sc_f, acc[m]);
            }
            wv_cur = wv_next;
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float v = quad_sum(acc[m]);
            if (t2 == 0) {
                size_t idx = (size_t)m * N + (nt * 8 + g);
                __half out_h = __float2half(v);
                if (HAS_RES) out_h = __hadd(out_h, Res[idx]);
                Y[idx] = out_h;
            }
        }
    }
}

template <int TILE_M, int K_FIXED, int THREADS, int BLOCKS_PER_SM>
__global__ __launch_bounds__(THREADS, BLOCKS_PER_SM)
void simt_persistent_swiglu_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ Wg,
    const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu,
    const __half* __restrict__ Su,
    __half* __restrict__ Act,
    int N_ff
) {
    __shared__ __half sX[TILE_M * K_FIXED];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    constexpr int K_TILES = K_FIXED >> 7;
    constexpr int TOTAL_V4 = (TILE_M * K_FIXED) >> 3;

    const float4* x_v4 = reinterpret_cast<const float4*>(X);
    float4* sx_v4 = reinterpret_cast<float4*>(sX);
    for (int i = tid; i < TOTAL_V4; i += THREADS) sx_v4[i] = x_v4[i];
    __syncthreads();

    const int n_tiles_total = N_ff >> 3;
    constexpr int WPC = THREADS >> 5;
    for (int nt = blockIdx.x * WPC + warp; nt < n_tiles_total; nt += gridDim.x * WPC) {
        float acc_g[TILE_M], acc_u[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        const uint4* wg_ptr = Wg + ((size_t)nt * K_TILES) * 32 + lane;
        const __half* sg_ptr = Sg + ((size_t)nt * K_TILES) * 8 + g;
        const uint4* wu_ptr = Wu + ((size_t)nt * K_TILES) * 32 + lane;
        const __half* su_ptr = Su + ((size_t)nt * K_TILES) * 8 + g;

        uint4 wg_cur, wu_cur;
        ldg128(wg_cur, wg_ptr);
        ldg128(wu_cur, wu_ptr);

        for (int kt = 0; kt < K_TILES; ++kt) {
            uint4 wg_next, wu_next;
            if (kt + 1 < K_TILES) {
                ldg128(wg_next, wg_ptr + 32);
                ldg128(wu_next, wu_ptr + 32);
            }
            float sc_g = __half2float(*sg_ptr), sc_u = __half2float(*su_ptr);
            wg_ptr += 32; sg_ptr += 8;
            wu_ptr += 32; su_ptr += 8;

            __half2 pg0[TILE_M], pg1[TILE_M], pu0[TILE_M], pu1[TILE_M];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                pg0[m] = __float2half2_rn(0.0f); pg1[m] = __float2half2_rn(0.0f);
                pu0[m] = __float2half2_rn(0.0f); pu1[m] = __float2half2_rn(0.0f);
            }
            const int k0 = kt * 128 + t2;
            uint32_t gwords[4] = {wg_cur.x, wg_cur.y, wg_cur.z, wg_cur.w};
            uint32_t uwords[4] = {wu_cur.x, wu_cur.y, wu_cur.z, wu_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3;
                unpack_w4x8_lop3(gwords[j], gb0, gb1, gb2, gb3);
                unpack_w4x8_lop3(uwords[j], ub0, ub1, ub2, ub3);
                __half2 gh0 = h2_from_u32(gb0), gh1 = h2_from_u32(gb1), gh2 = h2_from_u32(gb2), gh3 = h2_from_u32(gb3);
                __half2 uh0 = h2_from_u32(ub0), uh1 = h2_from_u32(ub1), uh2 = h2_from_u32(ub2), uh3 = h2_from_u32(ub3);
                int kj = k0 + j * 32;
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const __half* xm = &sX[m * K_FIXED + kj];
                    __half2 x0 = *reinterpret_cast<const __half2*>(xm + 0),  x1 = *reinterpret_cast<const __half2*>(xm + 8);
                    __half2 x2 = *reinterpret_cast<const __half2*>(xm + 16), x3 = *reinterpret_cast<const __half2*>(xm + 24);
                    pg0[m] = __hfma2(gh0, x0, pg0[m]); pg1[m] = __hfma2(gh1, x1, pg1[m]);
                    pg0[m] = __hfma2(gh2, x2, pg0[m]); pg1[m] = __hfma2(gh3, x3, pg1[m]);
                    pu0[m] = __hfma2(uh0, x0, pu0[m]); pu1[m] = __hfma2(uh1, x1, pu1[m]);
                    pu0[m] = __hfma2(uh2, x2, pu0[m]); pu1[m] = __hfma2(uh3, x3, pu1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                __half2 sg2 = __hadd2(pg0[m], pg1[m]), su2 = __hadd2(pu0[m], pu1[m]);
                acc_g[m] = fmaf(__low2float(sg2) + __high2float(sg2), sc_g, acc_g[m]);
                acc_u[m] = fmaf(__low2float(su2) + __high2float(su2), sc_u, acc_u[m]);
            }
            wg_cur = wg_next;
            wu_cur = wu_next;
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float gv = quad_sum(acc_g[m]), uv = quad_sum(acc_u[m]);
            if (t2 == 0) Act[(size_t)m * N_ff + (nt * 8 + g)] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
        }
    }
}

template <int TILE_M, int BK_T, bool HAS_RES>
__global__ __launch_bounds__(128, 4)
void simt_tiledk_linear_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    const __half* __restrict__ Res,
    __half* __restrict__ Y,
    int N, int K
) {
    __shared__ __half sX[TILE_M * BK_T];
    __shared__ float sRed[2][TILE_M * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int nw = warp & 1, kw = warp >> 1;
    const int nt = blockIdx.x * 2 + nw;
    if (nt * 8 >= N) return;

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const int k_tiles_total = K >> 7;
    constexpr int KT_PER_BK = BK_T >> 7;
    constexpr int KT_HALF = KT_PER_BK >> 1;
    constexpr int V4_PER_BK = (TILE_M * BK_T) >> 3;

    for (int kb = 0; kb < k_tiles_total; kb += KT_PER_BK) {
        const int k_base = kb * 128;
        for (int i = tid; i < V4_PER_BK; i += 128) {
            int m = (i * 8) / BK_T;
            int k_off = (i * 8) % BK_T;
            *reinterpret_cast<float4*>(&sX[m * BK_T + k_off]) =
                *reinterpret_cast<const float4*>(X + (size_t)m * K + k_base + k_off);
        }
        __syncthreads();

        const int kt0 = kb + kw * KT_HALF;
        const uint4* w_ptr = W + ((size_t)nt * k_tiles_total + kt0) * 32 + lane;
        const __half* s_ptr = Sc + ((size_t)nt * k_tiles_total + kt0) * 8 + g;
        uint4 wv_cur;
        ldg128(wv_cur, w_ptr);

        #pragma unroll
        for (int step = 0; step < KT_HALF; ++step) {
            uint4 wv_next;
            if (step + 1 < KT_HALF) ldg128(wv_next, w_ptr + 32);
            float sc_f = __half2float(*s_ptr);
            w_ptr += 32; s_ptr += 8;

            __half2 p0[TILE_M], p1[TILE_M];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) { p0[m] = __float2half2_rn(0.0f); p1[m] = __float2half2_rn(0.0f); }
            int sx_k0 = (kw * KT_HALF + step) * 128 + t2;
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1), h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
                int kj = sx_k0 + j * 32;
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const __half* xm = &sX[m * BK_T + kj];
                    p0[m] = __hfma2(h0, *reinterpret_cast<const __half2*>(xm + 0),  p0[m]);
                    p1[m] = __hfma2(h1, *reinterpret_cast<const __half2*>(xm + 8),  p1[m]);
                    p0[m] = __hfma2(h2, *reinterpret_cast<const __half2*>(xm + 16), p0[m]);
                    p1[m] = __hfma2(h3, *reinterpret_cast<const __half2*>(xm + 24), p1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                __half2 s2 = __hadd2(p0[m], p1[m]);
                acc[m] = fmaf(__low2float(s2) + __high2float(s2), sc_f, acc[m]);
            }
            wv_cur = wv_next;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = quad_sum(acc[m]);
    if (kw == 1 && t2 == 0) {
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) sRed[nw][m * 8 + g] = acc[m];
    }
    __syncthreads();
    if (kw == 0 && t2 == 0) {
        int out_n = nt * 8 + g;
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float v = acc[m] + sRed[nw][m * 8 + g];
            size_t idx = (size_t)m * N + out_n;
            __half out_h = __float2half(v);
            if (HAS_RES) out_h = __hadd(out_h, Res[idx]);
            Y[idx] = out_h;
        }
    }
}

template <int N_SUB, bool HAS_RES, bool IS_SPLITK>
__global__ __launch_bounds__(128, 4)
void mma_linear_pipe_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    const __half* __restrict__ Res,
    void* __restrict__ Out,
    int M, int N, int K, int SPLIT_K
) {
    __shared__ alignas(256) uint4 sX[16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_tiles = K >> 7;
    const int sk = IS_SPLITK ? blockIdx.y : 0;
    const int kt_per_split = IS_SPLITK ? ((k_tiles + SPLIT_K - 1) / SPLIT_K) : k_tiles;
    const int kt_start = sk * kt_per_split;
    const int kt_end = min(kt_start + kt_per_split, k_tiles);
    const int nt_base = (blockIdx.x * 4 + warp) * N_SUB;
    const uint32_t x_base = chunk_base16(sX, lane & 15, lane >> 4);

    float acc[N_SUB][4];
    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;

    uint4 x_pref[2];
    if (kt_start < kt_end) {
        int k0 = kt_start * 128;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = it * 8 + (tid >> 4), c = tid & 15;
            x_pref[it] = (r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + k0 + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint4 wv_cur;
    if (kt_start < kt_end) ldg128(wv_cur, W + ((size_t)nt_base * k_tiles + kt_start) * 32 + lane);

    for (int kt = kt_start; kt < kt_end; ++kt) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = it * 8 + (tid >> 4), c = tid & 15;
            sX[slot16(r, c)] = x_pref[it];
        }
        __syncthreads();

        uint32_t a_reg[16][2];
        #pragma unroll
        for (int k = 0; k < 16; k += 2) {
            ldsm_x4(a_reg[k][0], a_reg[k][1], a_reg[k + 1][0], a_reg[k + 1][1], x_base, chunk_flip16(k));
        }
        __syncthreads();

        if (kt + 1 < kt_end) {
            int k_next = (kt + 1) * 128;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int r = it * 8 + (tid >> 4), c = tid & 15;
                x_pref[it] = (r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            uint4 wv_next;
            if (s + 1 < N_SUB) ldg128(wv_next, W + ((size_t)(nt_base + s + 1) * k_tiles + kt) * 32 + lane);
            else if (kt + 1 < kt_end) ldg128(wv_next, W + ((size_t)nt_base * k_tiles + kt + 1) * 32 + lane);

            float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                int k4 = j * 4;
                mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
            }
            __half2 sc2 = *reinterpret_cast<const __half2*>(Sc + ((size_t)(nt_base + s) * k_tiles + kt) * 8 + 2 * t);
            float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
            acc[s][0] = fmaf(grp[0], sc0, acc[s][0]);
            acc[s][1] = fmaf(grp[1], sc1, acc[s][1]);
            acc[s][2] = fmaf(grp[2], sc0, acc[s][2]);
            acc[s][3] = fmaf(grp[3], sc1, acc[s][3]);
            wv_cur = wv_next;
        }
    }

    if constexpr (IS_SPLITK) {
        float* Part = reinterpret_cast<float*>(Out);
        size_t sk_off = (size_t)sk * M * N;
        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            int col = (nt_base + s) * 8 + 2 * t;
            if (g < M) *reinterpret_cast<float2*>(Part + sk_off + (size_t)g * N + col) = make_float2(acc[s][0], acc[s][1]);
            if (g + 8 < M) *reinterpret_cast<float2*>(Part + sk_off + (size_t)(g + 8) * N + col) = make_float2(acc[s][2], acc[s][3]);
        }
    } else {
        __half* Y = reinterpret_cast<__half*>(Out);
        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            int col = (nt_base + s) * 8 + 2 * t;
            if (g < M) {
                __half2 out0 = __floats2half2_rn(acc[s][0], acc[s][1]);
                if (HAS_RES) out0 = __hadd2(out0, *reinterpret_cast<const __half2*>(Res + (size_t)g * N + col));
                *reinterpret_cast<__half2*>(Y + (size_t)g * N + col) = out0;
            }
            if (g + 8 < M) {
                __half2 out1 = __floats2half2_rn(acc[s][2], acc[s][3]);
                if (HAS_RES) out1 = __hadd2(out1, *reinterpret_cast<const __half2*>(Res + (size_t)(g + 8) * N + col));
                *reinterpret_cast<__half2*>(Y + (size_t)(g + 8) * N + col) = out1;
            }
        }
    }
}

template <bool HAS_RES>
__global__ void reduce_sk2_res_kernel(const float* __restrict__ Part, const __half* __restrict__ Res, __half* __restrict__ Y, int MN2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN2) return;
    const float2* P2 = reinterpret_cast<const float2*>(Part);
    float2 a = P2[i], b = P2[MN2 + i];
    __half2 h = __floats2half2_rn(a.x + b.x, a.y + b.y);
    if (HAS_RES) h = __hadd2(h, reinterpret_cast<const __half2*>(Res)[i]);
    reinterpret_cast<__half2*>(Y)[i] = h;
}

template <int N_SUB>
__global__ __launch_bounds__(128, 4)
void mma_swiglu_pipe_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ Wg,
    const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu,
    const __half* __restrict__ Su,
    __half* __restrict__ Act,
    int M, int N_ff, int K
) {
    __shared__ alignas(256) uint4 sX[16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_tiles = K >> 7;
    const int nt_base = (blockIdx.x * 4 + warp) * N_SUB;
    const uint32_t x_base = chunk_base16(sX, lane & 15, lane >> 4);

    float acc_g[N_SUB][4], acc_u[N_SUB][4];
    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) {
        acc_g[s][0] = acc_g[s][1] = acc_g[s][2] = acc_g[s][3] = 0.0f;
        acc_u[s][0] = acc_u[s][1] = acc_u[s][2] = acc_u[s][3] = 0.0f;
    }

    uint4 x_pref[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int r = it * 8 + (tid >> 4), c = tid & 15;
        x_pref[it] = (r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
    uint4 wg_cur;
    ldg128(wg_cur, Wg + ((size_t)nt_base * k_tiles) * 32 + lane);

    for (int kt = 0; kt < k_tiles; ++kt) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int r = it * 8 + (tid >> 4), c = tid & 15;
            sX[slot16(r, c)] = x_pref[it];
        }
        __syncthreads();

        uint32_t a_reg[16][2];
        #pragma unroll
        for (int k = 0; k < 16; k += 2) {
            ldsm_x4(a_reg[k][0], a_reg[k][1], a_reg[k + 1][0], a_reg[k + 1][1], x_base, chunk_flip16(k));
        }
        __syncthreads();

        if (kt + 1 < k_tiles) {
            int k_next = (kt + 1) * 128;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int r = it * 8 + (tid >> 4), c = tid & 15;
                x_pref[it] = (r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            size_t tile_idx = (size_t)(nt_base + s) * k_tiles + kt;
            uint4 wu_cur;
            ldg128(wu_cur, Wu + tile_idx * 32 + lane);
            {
                float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t words[4] = {wg_cur.x, wg_cur.y, wg_cur.z, wg_cur.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1, b2, b3;
                    unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                    int k4 = j * 4;
                    mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                    mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                    mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                    mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
                }
                __half2 sc2 = *reinterpret_cast<const __half2*>(Sg + tile_idx * 8 + 2 * t);
                float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
                acc_g[s][0] = fmaf(grp[0], sc0, acc_g[s][0]);
                acc_g[s][1] = fmaf(grp[1], sc1, acc_g[s][1]);
                acc_g[s][2] = fmaf(grp[2], sc0, acc_g[s][2]);
                acc_g[s][3] = fmaf(grp[3], sc1, acc_g[s][3]);
            }
            if (s + 1 < N_SUB) {
                ldg128(wg_cur, Wg + ((size_t)(nt_base + s + 1) * k_tiles + kt) * 32 + lane);
            } else if (kt + 1 < k_tiles) {
                ldg128(wg_cur, Wg + ((size_t)nt_base * k_tiles + kt + 1) * 32 + lane);
            }
            {
                float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t words[4] = {wu_cur.x, wu_cur.y, wu_cur.z, wu_cur.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1, b2, b3;
                    unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                    int k4 = j * 4;
                    mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                    mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                    mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                    mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
                }
                __half2 sc2 = *reinterpret_cast<const __half2*>(Su + tile_idx * 8 + 2 * t);
                float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
                acc_u[s][0] = fmaf(grp[0], sc0, acc_u[s][0]);
                acc_u[s][1] = fmaf(grp[1], sc1, acc_u[s][1]);
                acc_u[s][2] = fmaf(grp[2], sc0, acc_u[s][2]);
                acc_u[s][3] = fmaf(grp[3], sc1, acc_u[s][3]);
            }
        }
    }

    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) {
        int col = (nt_base + s) * 8 + 2 * t;
        if (g < M) {
            float y0 = (acc_g[s][0] / (1.0f + __expf(-acc_g[s][0]))) * acc_u[s][0];
            float y1 = (acc_g[s][1] / (1.0f + __expf(-acc_g[s][1]))) * acc_u[s][1];
            *reinterpret_cast<__half2*>(Act + (size_t)g * N_ff + col) = __floats2half2_rn(y0, y1);
        }
        if (g + 8 < M) {
            float y2 = (acc_g[s][2] / (1.0f + __expf(-acc_g[s][2]))) * acc_u[s][2];
            float y3 = (acc_g[s][3] / (1.0f + __expf(-acc_g[s][3]))) * acc_u[s][3];
            *reinterpret_cast<__half2*>(Act + (size_t)(g + 8) * N_ff + col) = __floats2half2_rn(y2, y3);
        }
    }
}

__global__ void fwht128_q_kv_kernel(
    const __half* __restrict__ QKV,
    __half* __restrict__ Q_rot,
    int8_t* __restrict__ KV_q,
    __half* __restrict__ KV_s,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M * 48) return;
    const int m = row / 48;
    const int head = row % 48;

    const __half2* src = reinterpret_cast<const __half2*>(QKV + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01);
    float v2 = __low2float(h23), v3 = __high2float(h23);

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;

    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        bool hi = (lane & bit) != 0;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, bit);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, bit);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, bit);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, bit);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;

    if (head < 32) {
        __half2* dst = reinterpret_cast<__half2*>(Q_rot + ((size_t)m * 32 + head) * 128 + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    } else {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float scale = fmaxf(amax / 127.0f, 1e-6f);
        float inv = 1.0f / scale;
        int q0 = (int)fminf(fmaxf(rintf(v0 * inv), -127.0f), 127.0f);
        int q1 = (int)fminf(fmaxf(rintf(v1 * inv), -127.0f), 127.0f);
        int q2 = (int)fminf(fmaxf(rintf(v2 * inv), -127.0f), 127.0f);
        int q3 = (int)fminf(fmaxf(rintf(v3 * inv), -127.0f), 127.0f);
        uint32_t packed = ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8) |
                          (((uint32_t)(q2 & 0xFF)) << 16) | (((uint32_t)(q3 & 0xFF)) << 24);
        int kv_row = m * 16 + (head - 32);
        *reinterpret_cast<uint32_t*>(KV_q + (size_t)kv_row * 128 + lane * 4) = packed;
        if (lane == 0) KV_s[kv_row] = __float2half(scale);
    }
}

} // namespace e37

// =============================================================================================
// OPERATION SILICON E38 KERNELS: Zero-Intermediate-DRAM Fused RMSNorm + QKV/O+sum_sq/SwiGLU
// =============================================================================================
namespace e38 {

using e37::ldg128;
using e37::unpack_w4x8_lop3;
using e37::ldsm_x4;
using e37::mma_m16n8k8;
using e37::slot16;
using e37::chunk_base16;
using e37::chunk_flip16;
using e37::quad_sum;
using e37::h2_from_u32;

// 1. E38 Fused RMSNorm + W4A16 QKV for M=1,2 (single-pass X->sX + sum_sq, epilogue inv_rms, ZERO extra SMEM)
template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_rmsnorm_qkv_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    __half* __restrict__ Y,
    int N, float eps
) {
    __shared__ alignas(16) __half sX[TILE_M * K_FIXED];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    constexpr int K_TILES = K_FIXED >> 7;
    constexpr int ROW_V4 = K_FIXED >> 3;

    float inv_rms[TILE_M];
    {
        const float4* x_v4 = reinterpret_cast<const float4*>(X);
        float4* sx_v4 = reinterpret_cast<float4*>(sX);
        float4 saved_x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) sq[m] = 0.0f;

        // Single pass over X: copy X -> sX (saving first 2 float4s for scratch s_red) and accumulate sum_sq
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            #pragma unroll
            for (int i = tid; i < ROW_V4; i += 128) {
                float4 xv = x_v4[m * ROW_V4 + i];
                if (m == 0 && i < 2) saved_x0 = xv;
                else sx_v4[m * ROW_V4 + i] = xv;
                const __half2* h = reinterpret_cast<const __half2*>(&xv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float a = __low2float(h[k]), b = __high2float(h[k]);
                    sq[m] = fmaf(a, a, fmaf(b, b, sq[m]));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq[m] += __shfl_xor_sync(0xFFFFFFFFu, sq[m], off);
        }
        float* s_red = reinterpret_cast<float*>(sX);
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) s_red[m * 4 + warp] = sq[m];
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float tot = s_red[m * 4 + 0] + s_red[m * 4 + 1] + s_red[m * 4 + 2] + s_red[m * 4 + 3];
            inv_rms[m] = rsqrtf(tot * (1.0f / (float)K_FIXED) + eps);
        }
        __syncthreads();
        if (tid < 2) sx_v4[tid] = saved_x0;
        __syncthreads();
    }

    const int nt = blockIdx.x * 4 + warp;
    if ((nt << 3) >= N) return;

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint4* w_ptr = W + ((size_t)nt * K_TILES) * 32 + lane;
    const __half* s_ptr = Sc + ((size_t)nt * K_TILES) * 8 + g;
    uint4 wv_cur;
    ldg128(wv_cur, w_ptr);

    for (int kt = 0; kt < K_TILES; ++kt) {
        uint4 wv_next;
        if (kt + 1 < K_TILES) ldg128(wv_next, w_ptr + 32);
        float sc_f = __half2float(*s_ptr);
        w_ptr += 32; s_ptr += 8;

        __half2 p0[TILE_M], p1[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            p0[m] = __float2half2_rn(0.0f);
            p1[m] = __float2half2_rn(0.0f);
        }
        const int k0 = kt * 128 + t2;
        uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1, b2, b3;
            unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
            __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1);
            __half2 h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
            int kj = k0 + j * 32;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                const __half* xm = &sX[m * K_FIXED + kj];
                p0[m] = __hfma2(h0, *reinterpret_cast<const __half2*>(xm + 0),  p0[m]);
                p1[m] = __hfma2(h1, *reinterpret_cast<const __half2*>(xm + 8),  p1[m]);
                p0[m] = __hfma2(h2, *reinterpret_cast<const __half2*>(xm + 16), p0[m]);
                p1[m] = __hfma2(h3, *reinterpret_cast<const __half2*>(xm + 24), p1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            __half2 s2 = __hadd2(p0[m], p1[m]);
            acc[m] = fmaf(__low2float(s2) + __high2float(s2), sc_f, acc[m]);
        }
        wv_cur = wv_next;
    }
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        float v = quad_sum(acc[m]) * inv_rms[m];
        if (t2 == 0) Y[(size_t)m * N + (nt * 8 + g)] = __float2half(v);
    }
}

// 2. E38 Fused RMSNorm + W4A16 QKV for M=4,8,16 (ZERO extra loads of X: accumulates sum_sq in-flight over x_pref!)
template <int N_SUB>
__global__ __launch_bounds__(128, 4)
void mma_rmsnorm_qkv_pipe_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    __half* __restrict__ Y,
    int M, int N, int K, float eps
) {
    __shared__ alignas(256) uint4 sX[16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_tiles = K >> 7;
    const int nt_base = (blockIdx.x * 4 + warp) * N_SUB;
    const uint32_t x_base = chunk_base16(sX, lane & 15, lane >> 4);
    const int r0 = tid >> 4, r1 = 8 + (tid >> 4), c = tid & 15;

    float acc[N_SUB][4];
    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.0f;

    float sq0 = 0.0f, sq1 = 0.0f;
    uint4 x_pref[2];
    x_pref[0] = (r0 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r0 * K + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    x_pref[1] = (r1 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r1 * K + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wv_cur;
    ldg128(wv_cur, W + ((size_t)nt_base * k_tiles) * 32 + lane);

    for (int kt = 0; kt < k_tiles; ++kt) {
        sX[slot16(r0, c)] = x_pref[0];
        sX[slot16(r1, c)] = x_pref[1];
        if (r0 < M) {
            const __half2* h = reinterpret_cast<const __half2*>(&x_pref[0]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a = __low2float(h[k]), b = __high2float(h[k]);
                sq0 = fmaf(a, a, fmaf(b, b, sq0));
            }
        }
        if (r1 < M) {
            const __half2* h = reinterpret_cast<const __half2*>(&x_pref[1]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a = __low2float(h[k]), b = __high2float(h[k]);
                sq1 = fmaf(a, a, fmaf(b, b, sq1));
            }
        }
        __syncthreads();

        uint32_t a_reg[16][2];
        #pragma unroll
        for (int k = 0; k < 16; k += 2) {
            ldsm_x4(a_reg[k][0], a_reg[k][1], a_reg[k + 1][0], a_reg[k + 1][1], x_base, chunk_flip16(k));
        }
        __syncthreads();

        if (kt + 1 < k_tiles) {
            int k_next = (kt + 1) * 128;
            x_pref[0] = (r0 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r0 * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            x_pref[1] = (r1 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r1 * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            uint4 wv_next;
            if (s + 1 < N_SUB) ldg128(wv_next, W + ((size_t)(nt_base + s + 1) * k_tiles + kt) * 32 + lane);
            else if (kt + 1 < k_tiles) ldg128(wv_next, W + ((size_t)nt_base * k_tiles + kt + 1) * 32 + lane);

            float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                int k4 = j * 4;
                mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
            }
            __half2 sc2 = *reinterpret_cast<const __half2*>(Sc + ((size_t)(nt_base + s) * k_tiles + kt) * 8 + 2 * t);
            float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
            acc[s][0] = fmaf(grp[0], sc0, acc[s][0]);
            acc[s][1] = fmaf(grp[1], sc1, acc[s][1]);
            acc[s][2] = fmaf(grp[2], sc0, acc[s][2]);
            acc[s][3] = fmaf(grp[3], sc1, acc[s][3]);
            wv_cur = wv_next;
        }
    }

    // Half-warp reduce sq0, sq1 across c=0..15 and apply inv_rms once in epilogue!
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sq0 += __shfl_xor_sync(0xFFFFFFFFu, sq0, off);
        sq1 += __shfl_xor_sync(0xFFFFFFFFu, sq1, off);
    }
    float* s_inv = reinterpret_cast<float*>(sX);
    const float inv_k = 1.0f / (float)K;
    if (c == 0 && r0 < M) s_inv[r0] = rsqrtf(sq0 * inv_k + eps);
    if (c == 0 && r1 < M) s_inv[r1] = rsqrtf(sq1 * inv_k + eps);
    __syncthreads();
    const float inv_g0 = (g < M) ? s_inv[g] : 0.0f;
    const float inv_g1 = (g + 8 < M) ? s_inv[g + 8] : 0.0f;

    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) {
        int col = (nt_base + s) * 8 + 2 * t;
        if (g < M) *reinterpret_cast<__half2*>(Y + (size_t)g * N + col) = __floats2half2_rn(acc[s][0] * inv_g0, acc[s][1] * inv_g0);
        if (g + 8 < M) *reinterpret_cast<__half2*>(Y + (size_t)(g + 8) * N + col) = __floats2half2_rn(acc[s][2] * inv_g1, acc[s][3] * inv_g1);
    }
}

// 3. E38 1-warp-per-CTA FWHT128 (48*M CTAs -> saturates all 40 SMs at M=1,2)
__global__ void fwht128_q_kv_1warp_kernel(
    const __half* __restrict__ QKV,
    __half* __restrict__ Q_rot,
    int8_t* __restrict__ KV_q,
    __half* __restrict__ KV_s,
    int M
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= M * 48) return;
    const int m = row / 48;
    const int head = row % 48;

    const __half2* src = reinterpret_cast<const __half2*>(QKV + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01);
    float v2 = __low2float(h23), v3 = __high2float(h23);

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;

    #pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        bool hi = (lane & bit) != 0;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, bit);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, bit);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, bit);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, bit);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;

    if (head < 32) {
        __half2* dst = reinterpret_cast<__half2*>(Q_rot + ((size_t)m * 32 + head) * 128 + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    } else {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float scale = fmaxf(amax / 127.0f, 1e-6f);
        float inv = 1.0f / scale;
        int q0 = (int)fminf(fmaxf(rintf(v0 * inv), -127.0f), 127.0f);
        int q1 = (int)fminf(fmaxf(rintf(v1 * inv), -127.0f), 127.0f);
        int q2 = (int)fminf(fmaxf(rintf(v2 * inv), -127.0f), 127.0f);
        int q3 = (int)fminf(fmaxf(rintf(v3 * inv), -127.0f), 127.0f);
        uint32_t packed = ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8) |
                          (((uint32_t)(q2 & 0xFF)) << 16) | (((uint32_t)(q3 & 0xFF)) << 24);
        int kv_row = m * 16 + (head - 32);
        *reinterpret_cast<uint32_t*>(KV_q + (size_t)kv_row * 128 + lane * 4) = packed;
        if (lane == 0) KV_s[kv_row] = __float2half(scale);
    }
}

// 4. E38 Reduce Split-K Attn + zero RmsBuf[0..M-1] for free (zero cudaMemset launch)
__global__ void reduce_splitk_attn_zero_rms_kernel(
    const float* __restrict__ MidO, const float* __restrict__ MidM, const float* __restrict__ MidL,
    __half* __restrict__ Out, float* __restrict__ RmsBuf, int M_tokens, int num_splits
) {
    int bh = blockIdx.x, d = threadIdx.x;
    if (bh == 0 && d < M_tokens) RmsBuf[d] = 0.0f;
    const float* m_row = MidM + (size_t)bh * num_splits;
    const float* l_row = MidL + (size_t)bh * num_splits;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) { float mv = m_row[s]; if (mv > m_max) m_max = mv; }
    float w_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float w = l_row[s] * expf(m_row[s] - m_max);
        w_sum += w;
        acc += MidO[((size_t)bh * num_splits + s) * 128 + d] * w;
    }
    Out[(size_t)bh * 128 + d] = __float2half(acc / fmaxf(w_sum, 1e-6f));
}

// 5. E38 Fused O_proj + Residual + sum_sq for M=1,2 (precomputes post-attn RMS sum_sq for free!)
template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_proj_res_rmssq_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    const __half* __restrict__ Res,
    __half* __restrict__ Y,
    float* __restrict__ RmsBuf,
    int N
) {
    __shared__ __half sX[TILE_M * K_FIXED];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    constexpr int K_TILES = K_FIXED >> 7;
    constexpr int TOTAL_V4 = (TILE_M * K_FIXED) >> 3;

    const float4* x_v4 = reinterpret_cast<const float4*>(X);
    float4* sx_v4 = reinterpret_cast<float4*>(sX);
    for (int i = tid; i < TOTAL_V4; i += 128) sx_v4[i] = x_v4[i];
    __syncthreads();

    const int nt = blockIdx.x * 4 + warp;
    if ((nt << 3) >= N) return;

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint4* w_ptr = W + ((size_t)nt * K_TILES) * 32 + lane;
    const __half* s_ptr = Sc + ((size_t)nt * K_TILES) * 8 + g;
    uint4 wv_cur;
    ldg128(wv_cur, w_ptr);

    for (int kt = 0; kt < K_TILES; ++kt) {
        uint4 wv_next;
        if (kt + 1 < K_TILES) ldg128(wv_next, w_ptr + 32);
        float sc_f = __half2float(*s_ptr);
        w_ptr += 32; s_ptr += 8;

        __half2 p0[TILE_M], p1[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            p0[m] = __float2half2_rn(0.0f);
            p1[m] = __float2half2_rn(0.0f);
        }
        const int k0 = kt * 128 + t2;
        uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1, b2, b3;
            unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
            __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1);
            __half2 h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
            int kj = k0 + j * 32;
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                const __half* xm = &sX[m * K_FIXED + kj];
                p0[m] = __hfma2(h0, *reinterpret_cast<const __half2*>(xm + 0),  p0[m]);
                p1[m] = __hfma2(h1, *reinterpret_cast<const __half2*>(xm + 8),  p1[m]);
                p0[m] = __hfma2(h2, *reinterpret_cast<const __half2*>(xm + 16), p0[m]);
                p1[m] = __hfma2(h3, *reinterpret_cast<const __half2*>(xm + 24), p1[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            __half2 s2 = __hadd2(p0[m], p1[m]);
            acc[m] = fmaf(__low2float(s2) + __high2float(s2), sc_f, acc[m]);
        }
        wv_cur = wv_next;
    }

    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        float v = quad_sum(acc[m]);
        float sq = 0.0f;
        if (t2 == 0) {
            size_t idx = (size_t)m * N + (nt * 8 + g);
            __half out_h = __hadd(__float2half(v), Res[idx]);
            Y[idx] = out_h;
            float hf = __half2float(out_h);
            sq = hf * hf;
        }
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        if (lane == 0) atomicAdd(&RmsBuf[m], sq);
    }
}

// 6. E38 Fused Split-K2 Reduce + Residual + CTA-reduced sum_sq for M=4,8,16 O_proj (8 atomics/row, ZERO extra launch!)
__global__ void reduce_sk2_res_rmssq_kernel(
    const float* __restrict__ Part,
    const __half* __restrict__ Res,
    __half* __restrict__ Y,
    float* __restrict__ RmsBuf,
    int MN2
) {
    __shared__ float sWarp[8];
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= MN2) return;
    const float2* P2 = reinterpret_cast<const float2*>(Part);
    float2 a = P2[i], b = P2[MN2 + i];
    __half2 h = __hadd2(__floats2half2_rn(a.x + b.x, a.y + b.y), reinterpret_cast<const __half2*>(Res)[i]);
    reinterpret_cast<__half2*>(Y)[i] = h;
    float f0 = __low2float(h), f1 = __high2float(h);
    float sq = fmaf(f0, f0, f1 * f1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sWarp[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        atomicAdd(&RmsBuf[blockIdx.x >> 3], tot);
    }
}

// 7. E38 Fused RMSNorm (epilogue inv_rms from RmsBuf) + W4A16 SwiGLU for M=1,2 (ZERO extra prologue/inner ops, 4/SM at M=2!)
template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_rmsnorm_swiglu_kernel(
    const __half* __restrict__ X,
    const float* __restrict__ RmsBuf,
    const uint4* __restrict__ Wg,
    const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu,
    const __half* __restrict__ Su,
    __half* __restrict__ Act,
    int N_ff, float eps
) {
    __shared__ __half sX[TILE_M * K_FIXED];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    constexpr int K_TILES = K_FIXED >> 7;
    constexpr int TOTAL_V4 = (TILE_M * K_FIXED) >> 3;

    const float4* x_v4 = reinterpret_cast<const float4*>(X);
    float4* sx_v4 = reinterpret_cast<float4*>(sX);
    for (int i = tid; i < TOTAL_V4; i += 128) sx_v4[i] = x_v4[i];
    __syncthreads();

    float inv_rms[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) inv_rms[m] = rsqrtf(RmsBuf[m] * (1.0f / (float)K_FIXED) + eps);

    const int n_tiles_total = N_ff >> 3;
    for (int nt = blockIdx.x * 4 + warp; nt < n_tiles_total; nt += gridDim.x * 4) {
        float acc_g[TILE_M], acc_u[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        const uint4* wg_ptr = Wg + ((size_t)nt * K_TILES) * 32 + lane;
        const __half* sg_ptr = Sg + ((size_t)nt * K_TILES) * 8 + g;
        const uint4* wu_ptr = Wu + ((size_t)nt * K_TILES) * 32 + lane;
        const __half* su_ptr = Su + ((size_t)nt * K_TILES) * 8 + g;

        uint4 wg_cur, wu_cur;
        ldg128(wg_cur, wg_ptr);
        ldg128(wu_cur, wu_ptr);

        for (int kt = 0; kt < K_TILES; ++kt) {
            uint4 wg_next, wu_next;
            if (kt + 1 < K_TILES) {
                ldg128(wg_next, wg_ptr + 32);
                ldg128(wu_next, wu_ptr + 32);
            }
            float sc_g = __half2float(*sg_ptr), sc_u = __half2float(*su_ptr);
            wg_ptr += 32; sg_ptr += 8;
            wu_ptr += 32; su_ptr += 8;

            __half2 pg0[TILE_M], pg1[TILE_M], pu0[TILE_M], pu1[TILE_M];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                pg0[m] = __float2half2_rn(0.0f); pg1[m] = __float2half2_rn(0.0f);
                pu0[m] = __float2half2_rn(0.0f); pu1[m] = __float2half2_rn(0.0f);
            }
            const int k0 = kt * 128 + t2;
            uint32_t gwords[4] = {wg_cur.x, wg_cur.y, wg_cur.z, wg_cur.w};
            uint32_t uwords[4] = {wu_cur.x, wu_cur.y, wu_cur.z, wu_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t gb0, gb1, gb2, gb3, ub0, ub1, ub2, ub3;
                unpack_w4x8_lop3(gwords[j], gb0, gb1, gb2, gb3);
                unpack_w4x8_lop3(uwords[j], ub0, ub1, ub2, ub3);
                __half2 gh0 = h2_from_u32(gb0), gh1 = h2_from_u32(gb1), gh2 = h2_from_u32(gb2), gh3 = h2_from_u32(gb3);
                __half2 uh0 = h2_from_u32(ub0), uh1 = h2_from_u32(ub1), uh2 = h2_from_u32(ub2), uh3 = h2_from_u32(ub3);
                int kj = k0 + j * 32;
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const __half* xm = &sX[m * K_FIXED + kj];
                    __half2 x0 = *reinterpret_cast<const __half2*>(xm + 0),  x1 = *reinterpret_cast<const __half2*>(xm + 8);
                    __half2 x2 = *reinterpret_cast<const __half2*>(xm + 16), x3 = *reinterpret_cast<const __half2*>(xm + 24);
                    pg0[m] = __hfma2(gh0, x0, pg0[m]); pg1[m] = __hfma2(gh1, x1, pg1[m]);
                    pg0[m] = __hfma2(gh2, x2, pg0[m]); pg1[m] = __hfma2(gh3, x3, pg1[m]);
                    pu0[m] = __hfma2(uh0, x0, pu0[m]); pu1[m] = __hfma2(uh1, x1, pu1[m]);
                    pu0[m] = __hfma2(uh2, x2, pu0[m]); pu1[m] = __hfma2(uh3, x3, pu1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                __half2 sg2 = __hadd2(pg0[m], pg1[m]), su2 = __hadd2(pu0[m], pu1[m]);
                acc_g[m] = fmaf(__low2float(sg2) + __high2float(sg2), sc_g, acc_g[m]);
                acc_u[m] = fmaf(__low2float(su2) + __high2float(su2), sc_u, acc_u[m]);
            }
            wg_cur = wg_next;
            wu_cur = wu_next;
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float gv = quad_sum(acc_g[m]) * inv_rms[m];
            float uv = quad_sum(acc_u[m]) * inv_rms[m];
            if (t2 == 0) Act[(size_t)m * N_ff + (nt * 8 + g)] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
        }
    }
}

// 8. E38 Fused RMSNorm (epilogue inv_rms from RmsBuf) + W4A16 SwiGLU for M=4,8,16 (ZERO extra inner-loop ops!)
__global__ __launch_bounds__(128, 4)
void mma_rmsnorm_swiglu_pipe_kernel(
    const __half* __restrict__ X,
    const float* __restrict__ RmsBuf,
    const uint4* __restrict__ Wg,
    const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu,
    const __half* __restrict__ Su,
    __half* __restrict__ Act,
    int M, int N_ff, int K, float eps
) {
    __shared__ alignas(256) uint4 sX[16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_tiles = K >> 7;
    const int nt = blockIdx.x * 4 + warp;
    const uint32_t x_base = chunk_base16(sX, lane & 15, lane >> 4);
    const int r0 = tid >> 4, r1 = 8 + (tid >> 4), c = tid & 15;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4 x_pref[2];
    x_pref[0] = (r0 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r0 * K + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    x_pref[1] = (r1 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r1 * K + c * 8) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wg_cur;
    ldg128(wg_cur, Wg + ((size_t)nt * k_tiles) * 32 + lane);

    for (int kt = 0; kt < k_tiles; ++kt) {
        sX[slot16(r0, c)] = x_pref[0];
        sX[slot16(r1, c)] = x_pref[1];
        __syncthreads();

        uint32_t a_reg[16][2];
        #pragma unroll
        for (int k = 0; k < 16; k += 2) {
            ldsm_x4(a_reg[k][0], a_reg[k][1], a_reg[k + 1][0], a_reg[k + 1][1], x_base, chunk_flip16(k));
        }
        __syncthreads();

        if (kt + 1 < k_tiles) {
            int k_next = (kt + 1) * 128;
            x_pref[0] = (r0 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r0 * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
            x_pref[1] = (r1 < M) ? *reinterpret_cast<const uint4*>(X + (size_t)r1 * K + k_next + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        }

        size_t tile_idx = (size_t)nt * k_tiles + kt;
        uint4 wu_cur;
        ldg128(wu_cur, Wu + tile_idx * 32 + lane);
        {
            float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t words[4] = {wg_cur.x, wg_cur.y, wg_cur.z, wg_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                int k4 = j * 4;
                mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
            }
            __half2 sc2 = *reinterpret_cast<const __half2*>(Sg + tile_idx * 8 + 2 * t);
            float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
            acc_g[0] = fmaf(grp[0], sc0, acc_g[0]);
            acc_g[1] = fmaf(grp[1], sc1, acc_g[1]);
            acc_g[2] = fmaf(grp[2], sc0, acc_g[2]);
            acc_g[3] = fmaf(grp[3], sc1, acc_g[3]);
        }
        if (kt + 1 < k_tiles) {
            ldg128(wg_cur, Wg + ((size_t)nt * k_tiles + kt + 1) * 32 + lane);
        }
        {
            float grp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t words[4] = {wu_cur.x, wu_cur.y, wu_cur.z, wu_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                int k4 = j * 4;
                mma_m16n8k8(grp, a_reg[k4 + 0][0], a_reg[k4 + 0][1], b0);
                mma_m16n8k8(grp, a_reg[k4 + 1][0], a_reg[k4 + 1][1], b1);
                mma_m16n8k8(grp, a_reg[k4 + 2][0], a_reg[k4 + 2][1], b2);
                mma_m16n8k8(grp, a_reg[k4 + 3][0], a_reg[k4 + 3][1], b3);
            }
            __half2 sc2 = *reinterpret_cast<const __half2*>(Su + tile_idx * 8 + 2 * t);
            float sc0 = __low2float(sc2), sc1 = __high2float(sc2);
            acc_u[0] = fmaf(grp[0], sc0, acc_u[0]);
            acc_u[1] = fmaf(grp[1], sc1, acc_u[1]);
            acc_u[2] = fmaf(grp[2], sc0, acc_u[2]);
            acc_u[3] = fmaf(grp[3], sc1, acc_u[3]);
        }
    }

    const float inv_k = 1.0f / (float)K;
    int col = nt * 8 + 2 * t;
    if (g < M) {
        float ir = rsqrtf(RmsBuf[g] * inv_k + eps);
        float g0 = acc_g[0] * ir, g1 = acc_g[1] * ir;
        float y0 = (g0 / (1.0f + __expf(-g0))) * (acc_u[0] * ir);
        float y1 = (g1 / (1.0f + __expf(-g1))) * (acc_u[1] * ir);
        *reinterpret_cast<__half2*>(Act + (size_t)g * N_ff + col) = __floats2half2_rn(y0, y1);
    }
    if (g + 8 < M) {
        float ir = rsqrtf(RmsBuf[g + 8] * inv_k + eps);
        float g2 = acc_g[2] * ir, g3 = acc_g[3] * ir;
        float y2 = (g2 / (1.0f + __expf(-g2))) * (acc_u[2] * ir);
        float y3 = (g3 / (1.0f + __expf(-g3))) * (acc_u[3] * ir);
        *reinterpret_cast<__half2*>(Act + (size_t)(g + 8) * N_ff + col) = __floats2half2_rn(y2, y3);
    }
}

// 9. E38 Optimized M=2 Down_proj+Res Tiled-K (BK_T=3584 -> 4 K-blocks = 8 barriers vs E37's 28!)
__global__ __launch_bounds__(128, 4)
void simt_tiledk_m2_bk3584_res_kernel(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ Sc,
    const __half* __restrict__ Res,
    __half* __restrict__ Y,
    int N, int K
) {
    constexpr int TILE_M = 2;
    constexpr int BK_T = 3584;
    constexpr int KT_PER_BK = 28;
    constexpr int KT_HALF = 14;
    constexpr int ROW_V4_BK = 448;
    constexpr int V4_PER_BK = 896;

    __shared__ __half sX[TILE_M * BK_T];
    __shared__ float sRed[2][TILE_M * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int nw = warp & 1, kw = warp >> 1;
    const int nt = blockIdx.x * 2 + nw;
    if (nt * 8 >= N) return;

    float acc[TILE_M] = {0.0f, 0.0f};
    const int k_tiles_total = K >> 7;

    for (int kb = 0; kb < k_tiles_total; kb += KT_PER_BK) {
        const int k_base = kb * 128;
        #pragma unroll
        for (int i = tid; i < V4_PER_BK; i += 128) {
            int m = (i >= ROW_V4_BK) ? 1 : 0;
            int k_off = (i - m * ROW_V4_BK) * 8;
            *reinterpret_cast<float4*>(&sX[m * BK_T + k_off]) =
                *reinterpret_cast<const float4*>(X + (size_t)m * K + k_base + k_off);
        }
        __syncthreads();

        const int kt0 = kb + kw * KT_HALF;
        const uint4* w_ptr = W + ((size_t)nt * k_tiles_total + kt0) * 32 + lane;
        const __half* s_ptr = Sc + ((size_t)nt * k_tiles_total + kt0) * 8 + g;
        uint4 wv_cur;
        ldg128(wv_cur, w_ptr);

        #pragma unroll 1
        for (int step = 0; step < KT_HALF; ++step) {
            uint4 wv_next;
            if (step + 1 < KT_HALF) ldg128(wv_next, w_ptr + 32);
            float sc_f = __half2float(*s_ptr);
            w_ptr += 32; s_ptr += 8;

            __half2 p0[TILE_M], p1[TILE_M];
            p0[0] = p1[0] = p0[1] = p1[1] = __float2half2_rn(0.0f);
            int sx_k0 = (kw * KT_HALF + step) * 128 + t2;
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1), h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
                int kj = sx_k0 + j * 32;
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const __half* xm = &sX[m * BK_T + kj];
                    p0[m] = __hfma2(h0, *reinterpret_cast<const __half2*>(xm + 0),  p0[m]);
                    p1[m] = __hfma2(h1, *reinterpret_cast<const __half2*>(xm + 8),  p1[m]);
                    p0[m] = __hfma2(h2, *reinterpret_cast<const __half2*>(xm + 16), p0[m]);
                    p1[m] = __hfma2(h3, *reinterpret_cast<const __half2*>(xm + 24), p1[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                __half2 s2 = __hadd2(p0[m], p1[m]);
                acc[m] = fmaf(__low2float(s2) + __high2float(s2), sc_f, acc[m]);
            }
            wv_cur = wv_next;
        }
        __syncthreads();
    }

    acc[0] = quad_sum(acc[0]);
    acc[1] = quad_sum(acc[1]);
    if (kw == 1 && t2 == 0) {
        sRed[nw][g] = acc[0];
        sRed[nw][8 + g] = acc[1];
    }
    __syncthreads();
    if (kw == 0 && t2 == 0) {
        int out_n = nt * 8 + g;
        Y[(size_t)out_n] = __hadd(__float2half(acc[0] + sRed[nw][g]), Res[(size_t)out_n]);
        Y[(size_t)N + out_n] = __hadd(__float2half(acc[1] + sRed[nw][8 + g]), Res[(size_t)N + out_n]);
    }
}

} // namespace e38

// =============================================================================================
// C ABI Launchers + Runtime Introspection
// =============================================================================================

#define E36_VARIANTS(X) X(0, 1, 4, 3) X(1, 1, 4, 2) X(2, 2, 2, 3) X(3, 2, 2, 2) X(4, 4, 1, 2)
constexpr int N_E36_VARIANTS = 5;
constexpr int N_E37_KERNELS = 14;
constexpr int N_E38_KERNELS = 12;
static int g_e36_info[N_E36_VARIANTS][5];
static int g_e37_info[N_E37_KERNELS][4];
static int g_e38_info[N_E38_KERNELS][4];
static int g_num_sm = 0;

static cudaError_t query_kinfo(const void* fn, int block_threads, int* out4) {
    cudaFuncAttributes a;
    cudaError_t rc = cudaFuncGetAttributes(&a, fn);
    if (rc != cudaSuccess) return rc;
    out4[0] = a.numRegs;
    out4[1] = static_cast<int>(a.sharedSizeBytes);
    out4[2] = static_cast<int>(a.localSizeBytes);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out4[3], fn, block_threads, 0);
}

extern "C" int e38_init(int* e36_info_out, int* e37_info_out, int* e38_info_out, int* num_sm_out) {
    int dev = 0;
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDevice(&dev);
    if (rc == cudaSuccess) rc = cudaGetDeviceProperties(&prop, dev);
    if (rc != cudaSuccess) return static_cast<int>(rc);
    g_num_sm = prop.multiProcessorCount;

#define E36_INIT(I, WM, WN, B) { \
        const void* fn = reinterpret_cast<const void*>(&e36::gqa_int8_mma_stage1_kernel<WM, WN, B>); \
        rc = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = query_kinfo(fn, 128, g_e36_info[I]); \
        g_e36_info[I][4] = WM; \
        if (rc != cudaSuccess) return static_cast<int>(rc); }
    E36_VARIANTS(E36_INIT)
#undef E36_INIT

    const void* e37_fns[N_E37_KERNELS] = {
        (const void*)&rmsnorm_fp16_standalone_kernel,
        (const void*)&e37::simt_persistent_linear_kernel<1, 4096, 128, 4, false>,
        (const void*)&e37::simt_persistent_linear_kernel<1, 4096, 128, 4, true>,
        (const void*)&e37::simt_persistent_linear_kernel<2, 4096, 128, 3, false>,
        (const void*)&e37::simt_persistent_linear_kernel<2, 4096, 128, 3, true>,
        (const void*)&e37::simt_persistent_linear_kernel<1, 14336, 128, 2, true>,
        (const void*)&e37::simt_persistent_swiglu_kernel<1, 4096, 128, 4>,
        (const void*)&e37::simt_persistent_swiglu_kernel<2, 4096, 128, 3>,
        (const void*)&e37::simt_tiledk_linear_kernel<2, 1024, true>,
        (const void*)&e37::mma_linear_pipe_kernel<2, false, false>,
        (const void*)&e37::mma_linear_pipe_kernel<2, false, true>,
        (const void*)&e37::mma_swiglu_pipe_kernel<1>,
        (const void*)&e37::reduce_sk2_res_kernel<true>,
        (const void*)&e37::fwht128_q_kv_kernel,
    };
    const int e37_carve[N_E37_KERNELS] = {0, 100, 100, 100, 100, 100, 100, 100, 50, 50, 50, 50, 0, 0};
    const int e37_blk[N_E37_KERNELS]   = {256, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 256, 128};
    for (int i = 0; i < N_E37_KERNELS; ++i) {
        if (e37_carve[i] > 0) {
            rc = cudaFuncSetAttribute(e37_fns[i], cudaFuncAttributePreferredSharedMemoryCarveout, e37_carve[i]);
            if (rc != cudaSuccess) return static_cast<int>(rc);
        }
        rc = query_kinfo(e37_fns[i], e37_blk[i], g_e37_info[i]);
        if (rc != cudaSuccess) return static_cast<int>(rc);
    }

    const void* e38_fns[N_E38_KERNELS] = {
        (const void*)&e38::simt_rmsnorm_qkv_kernel<1, 4096, 4>,
        (const void*)&e38::simt_rmsnorm_qkv_kernel<2, 4096, 4>,
        (const void*)&e38::mma_rmsnorm_qkv_pipe_kernel<2>,
        (const void*)&e38::fwht128_q_kv_1warp_kernel,
        (const void*)&e38::reduce_splitk_attn_zero_rms_kernel,
        (const void*)&e38::simt_proj_res_rmssq_kernel<1, 4096, 4>,
        (const void*)&e38::simt_proj_res_rmssq_kernel<2, 4096, 4>,
        (const void*)&e38::reduce_sk2_res_rmssq_kernel,
        (const void*)&e38::simt_rmsnorm_swiglu_kernel<1, 4096, 4>,
        (const void*)&e38::simt_rmsnorm_swiglu_kernel<2, 4096, 4>,
        (const void*)&e38::mma_rmsnorm_swiglu_pipe_kernel,
        (const void*)&e38::simt_tiledk_m2_bk3584_res_kernel,
    };
    const int e38_carve[N_E38_KERNELS] = {100, 100, 50, 0, 0, 100, 100, 0, 100, 100, 50, 100};
    const int e38_blk[N_E38_KERNELS]   = {128, 128, 128, 32, 128, 128, 128, 256, 128, 128, 128, 128};
    for (int i = 0; i < N_E38_KERNELS; ++i) {
        if (e38_carve[i] > 0) {
            rc = cudaFuncSetAttribute(e38_fns[i], cudaFuncAttributePreferredSharedMemoryCarveout, e38_carve[i]);
            if (rc != cudaSuccess) return static_cast<int>(rc);
        }
        rc = query_kinfo(e38_fns[i], e38_blk[i], g_e38_info[i]);
        if (rc != cudaSuccess) return static_cast<int>(rc);
    }

    for (int i = 0; i < N_E36_VARIANTS * 5; ++i) e36_info_out[i] = g_e36_info[i / 5][i % 5];
    for (int i = 0; i < N_E37_KERNELS * 4; ++i) e37_info_out[i] = g_e37_info[i / 4][i % 4];
    for (int i = 0; i < N_E38_KERNELS * 4; ++i) e38_info_out[i] = g_e38_info[i / 4][i % 4];
    *num_sm_out = g_num_sm;
    return 0;
}

static int e36_variant(int M) {
    int rows = M * e36::GQA;
    if (g_num_sm == 0 || M < 1 || rows > 64) return -1;
    if (rows > 32) return 4;
    int i = rows <= 16 ? 0 : 2;
    return (g_e36_info[i][2] == 0 && g_e36_info[i][3] >= 3) ? i : i + 1;
}

extern "C" int e36_plan(int M, int H_KV, int* variant, int* splits) {
    *variant = e36_variant(M);
    if (*variant < 0) return static_cast<int>(cudaErrorInvalidValue);
    *splits = g_num_sm * g_e36_info[*variant][3] / H_KV;
    if (*splits < 1) *splits = 1;
    return 0;
}

extern "C" int e36_attn_launch(
    void* q_v, void* kq_v, void* ks_v, void* vq_v, void* vs_v, void* mido_v, void* midm_v, void* midl_v,
    int M, int H_Q, int H_KV, int SEQ_LEN, int NUM_SPLITS, float sm_scale, void* stream_v
) {
    if (H_Q != H_KV * e36::GQA || SEQ_LEN % e36::BN != 0 || NUM_SPLITS < 1) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(NUM_SPLITS, H_KV);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_v);
#define E36_CASE(I, WM, WN, B) case I: \
        e36::gqa_int8_mma_stage1_kernel<WM, WN, B><<<grid, 128, 0, stream>>>( \
            reinterpret_cast<const __half*>(q_v), reinterpret_cast<const uint4*>(kq_v), \
            reinterpret_cast<const __half*>(ks_v), reinterpret_cast<const uint4*>(vq_v), \
            reinterpret_cast<const __half*>(vs_v), reinterpret_cast<float*>(mido_v), \
            reinterpret_cast<float*>(midm_v), reinterpret_cast<float*>(midl_v), \
            M, H_Q, SEQ_LEN, NUM_SPLITS, sm_scale); \
        break;
    switch (e36_variant(M)) {
        E36_VARIANTS(E36_CASE)
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
#undef E36_CASE
    return static_cast<int>(cudaGetLastError());
}

extern "C" int rmsnorm_standalone_launch(void* x_v, void* g_v, void* y_v, int M, float eps, void* stream_v) {
    rmsnorm_fp16_standalone_kernel<<<M, 256, 0, (cudaStream_t)stream_v>>>(
        (const __half*)x_v, (const __half*)g_v, (__half*)y_v, eps);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int w4a16_dual_regime_launch(void* xp_v, void* wp_v, void* sp_v, void* part_v, void* yp_v, int M, int N, int K, void* stream_v) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_v);
    if (M == 1) {
        w4a16_simt_m1_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
            (const __half*)xp_v, (const uint4*)wp_v, (const __half*)sp_v, (__half*)yp_v, N, K);
    } else {
        dim3 grid((N + BN - 1) / BN, 2);
        w4a16_wmma_splitk_kernel<<<grid, 128, 0, stream>>>(
            (const __half*)xp_v, (const uint4*)wp_v, (const __half*)sp_v, (float*)part_v, M, N, K, 2);
        int mn = M * N;
        reduce_sk2_fp16_kernel<<<(mn + 255) / 256, 256, 0, stream>>>((const float*)part_v, (__half*)yp_v, mn);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int reduce_splitk_attn_launch(void* mido_v, void* midm_v, void* midl_v, void* out_v, int bh_total, int num_splits, void* stream_v) {
    reduce_splitk_attn_fp16_kernel<<<bh_total, 128, 0, (cudaStream_t)stream_v>>>(
        (const float*)mido_v, (const float*)midm_v, (const float*)midl_v, (__half*)out_v, num_splits);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_swiglu_launch(void* gu_v, void* act_v, int M, int D_FF, void* stream_v) {
    int total = M * D_FF;
    fused_swiglu_fp16_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream_v>>>(
        (const __half*)gu_v, (__half*)act_v, M, D_FF);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_add_launch(void* a_v, void* b_v, void* c_v, int total, void* stream_v) {
    fused_add_fp16_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream_v>>>(
        (const __half*)a_v, (const __half*)b_v, (__half*)c_v, total);
    return static_cast<int>(cudaGetLastError());
}

// --- E37 Launchers (with fast standalone CUDA RMSNorm) ---
extern "C" int e37_qkv_launch(void* x_v, void* w_v, void* s_v, void* y_v, int M, int N, int K, void* stream_v) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (M == 1) {
        e37::simt_persistent_linear_kernel<1, 4096, 128, 4, false><<<g_num_sm * 4, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, (__half*)y_v, N);
    } else if (M == 2) {
        e37::simt_persistent_linear_kernel<2, 4096, 128, 3, false><<<g_num_sm * 3, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, (__half*)y_v, N);
    } else {
        e37::mma_linear_pipe_kernel<2, false, false><<<N / 64, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, y_v, M, N, K, 1);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e37_proj_res_launch(
    void* x_v, void* w_v, void* s_v, void* res_v, void* part_v, void* y_v, int M, int N, int K, void* stream_v
) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (M == 1) {
        if (K == 4096) {
            e37::simt_persistent_linear_kernel<1, 4096, 128, 4, true><<<N / 32, 128, 0, stream>>>(
                (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N);
        } else {
            e37::simt_persistent_linear_kernel<1, 14336, 128, 2, true><<<g_num_sm * 2, 128, 0, stream>>>(
                (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N);
        }
    } else if (M == 2) {
        if (K == 4096) {
            e37::simt_persistent_linear_kernel<2, 4096, 128, 3, true><<<N / 32, 128, 0, stream>>>(
                (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N);
        } else {
            e37::simt_tiledk_linear_kernel<2, 1024, true><<<N / 16, 128, 0, stream>>>(
                (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N, K);
        }
    } else {
        dim3 grid(N / 64, 2);
        e37::mma_linear_pipe_kernel<2, false, true><<<grid, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, part_v, M, N, K, 2);
        int mn2 = (M * N) / 2;
        e37::reduce_sk2_res_kernel<true><<<(mn2 + 255) / 256, 256, 0, stream>>>(
            (const float*)part_v, (const __half*)res_v, (__half*)y_v, mn2);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e37_swiglu_launch(
    void* x_v, void* wg_v, void* sg_v, void* wu_v, void* su_v, void* act_v, int M, int N_ff, int K, void* stream_v
) {
    cudaStream_t stream = (cudaStream_t)stream_v;
    if (M == 1) {
        e37::simt_persistent_swiglu_kernel<1, 4096, 128, 4><<<g_num_sm * 4, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff);
    } else if (M == 2) {
        e37::simt_persistent_swiglu_kernel<2, 4096, 128, 3><<<g_num_sm * 3, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff);
    } else {
        e37::mma_swiglu_pipe_kernel<1><<<N_ff / 32, 128, 0, stream>>>(
            (const __half*)x_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, M, N_ff, K);
    }
    return static_cast<int>(cudaGetLastError());
}

// Single C++ entry point for full E37 layer (eliminates Python ctypes overhead evenly for E37 too!)
extern "C" int e37_full_layer_launch(
    void* x_v, void* g1_v, void* g2_v,
    void* wqkv_v, void* sqkv_v, void* wo_v, void* so_v,
    void* wg_v, void* sg_v, void* wu_v, void* su_v, void* wd_v, void* sd_v,
    void* kq_v, void* ks_v, void* vq_v, void* vs_v,
    void* xnorm_v, void* qkv_v, void* qrot_v, void* kvq_v, void* kvs_v,
    void* mido_v, void* midm_v, void* midl_v, void* attn_v,
    void* h_v, void* hnorm_v, void* act_v, void* part_v, void* fin_v,
    int M, int H_Q, int H_KV, int D_MODEL, int N_QKV, int D_FF, int SEQ_LEN, int NUM_SPLITS,
    float sm_scale, float eps, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    int rc = rmsnorm_standalone_launch(x_v, g1_v, xnorm_v, M, eps, stream_v);
    if (rc) return rc;
    rc = e37_qkv_launch(xnorm_v, wqkv_v, sqkv_v, qkv_v, M, N_QKV, D_MODEL, stream_v);
    if (rc) return rc;
    e37::fwht128_q_kv_kernel<<<(M * 48 + 3) / 4, 128, 0, st>>>(
        (const __half*)qkv_v, (__half*)qrot_v, (int8_t*)kvq_v, (__half*)kvs_v, M);
    rc = static_cast<int>(cudaGetLastError());
    if (rc) return rc;
    rc = e36_attn_launch(qrot_v, kq_v, ks_v, vq_v, vs_v, mido_v, midm_v, midl_v, M, H_Q, H_KV, SEQ_LEN, NUM_SPLITS, sm_scale, stream_v);
    if (rc) return rc;
    rc = reduce_splitk_attn_launch(mido_v, midm_v, midl_v, attn_v, M * H_Q, NUM_SPLITS, stream_v);
    if (rc) return rc;
    rc = e37_proj_res_launch(attn_v, wo_v, so_v, x_v, part_v, h_v, M, D_MODEL, D_MODEL, stream_v);
    if (rc) return rc;
    rc = rmsnorm_standalone_launch(h_v, g2_v, hnorm_v, M, eps, stream_v);
    if (rc) return rc;
    rc = e37_swiglu_launch(hnorm_v, wg_v, sg_v, wu_v, su_v, act_v, M, D_FF, D_MODEL, stream_v);
    if (rc) return rc;
    return e37_proj_res_launch(act_v, wd_v, sd_v, h_v, part_v, fin_v, M, D_MODEL, D_FF, stream_v);
}

// --- E38 Launchers (Zero-Intermediate-DRAM Fused Epilogue-Scaled RMSNorm + QKV / O+Res+sum_sq / SwiGLU) ---
extern "C" int e38_rmsnorm_qkv_launch(
    void* x_v, void* w_v, void* s_v, void* y_v, int M, int N, int K, float eps, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    if (M == 1) {
        e38::simt_rmsnorm_qkv_kernel<1, 4096, 4><<<N / 32, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, N, eps);
    } else if (M == 2) {
        e38::simt_rmsnorm_qkv_kernel<2, 4096, 4><<<N / 32, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, N, eps);
    } else {
        e38::mma_rmsnorm_qkv_pipe_kernel<2><<<N / 64, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, M, N, K, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e38_fwht_launch(void* qkv_v, void* q_rot_v, void* kv_q_v, void* kv_s_v, int M, void* stream_v) {
    e38::fwht128_q_kv_1warp_kernel<<<M * 48, 32, 0, (cudaStream_t)stream_v>>>(
        (const __half*)qkv_v, (__half*)q_rot_v, (int8_t*)kv_q_v, (__half*)kv_s_v, M);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e38_proj_res_rmssq_launch(
    void* x_v, void* w_v, void* s_v, void* res_v, void* part_v, void* y_v, void* rmsbuf_v, int M, int N, int K, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    if (M == 1) {
        e38::simt_proj_res_rmssq_kernel<1, 4096, 4><<<N / 32, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, N);
    } else if (M == 2) {
        e38::simt_proj_res_rmssq_kernel<2, 4096, 4><<<N / 32, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, N);
    } else {
        dim3 grid(N / 64, 2);
        e37::mma_linear_pipe_kernel<2, false, true><<<grid, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, part_v, M, N, K, 2);
        int mn2 = (M * N) / 2;
        e38::reduce_sk2_res_rmssq_kernel<<<(mn2 + 255) / 256, 256, 0, st>>>(
            (const float*)part_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, mn2);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e38_rmsnorm_swiglu_launch(
    void* x_v, void* rmsbuf_v, void* wg_v, void* sg_v, void* wu_v, void* su_v, void* act_v,
    int M, int N_ff, int K, float eps, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    if (M == 1) {
        e38::simt_rmsnorm_swiglu_kernel<1, 4096, 4><<<g_num_sm * 4, 128, 0, st>>>(
            (const __half*)x_v, (const float*)rmsbuf_v,
            (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff, eps);
    } else if (M == 2) {
        e38::simt_rmsnorm_swiglu_kernel<2, 4096, 4><<<g_num_sm * 4, 128, 0, st>>>(
            (const __half*)x_v, (const float*)rmsbuf_v,
            (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff, eps);
    } else {
        e38::mma_rmsnorm_swiglu_pipe_kernel<<<N_ff / 32, 128, 0, st>>>(
            (const __half*)x_v, (const float*)rmsbuf_v,
            (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, M, N_ff, K, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e38_down_res_launch(
    void* x_v, void* w_v, void* s_v, void* res_v, void* part_v, void* y_v, int M, int N, int K, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    if (M == 1) {
        e37::simt_persistent_linear_kernel<1, 14336, 128, 2, true><<<g_num_sm * 2, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N);
    } else if (M == 2) {
        // Keep 7 blocks/SM BK_T=1024 occupancy (proven faster than 4 blocks/SM BK_T=3584 on T4)
        e37::simt_tiledk_linear_kernel<2, 1024, true><<<N / 16, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N, K);
    } else {
        dim3 grid(N / 64, 2);
        e37::mma_linear_pipe_kernel<2, false, true><<<grid, 128, 0, st>>>(
            (const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, part_v, M, N, K, 2);
        int mn2 = (M * N) / 2;
        e37::reduce_sk2_res_kernel<true><<<(mn2 + 255) / 256, 256, 0, st>>>(
            (const float*)part_v, (const __half*)res_v, (__half*)y_v, mn2);
    }
    return static_cast<int>(cudaGetLastError());
}

// Single C++ entry point for full E38 layer (7 launches at M=1,2; 9 launches at M>=4 vs E37's 9/11!)
extern "C" int e38_full_layer_launch(
    void* x_v,
    void* wqkv_v, void* sqkv_v, void* wo_v, void* so_v,
    void* wg_v, void* sg_v, void* wu_v, void* su_v, void* wd_v, void* sd_v,
    void* kq_v, void* ks_v, void* vq_v, void* vs_v,
    void* qkv_v, void* qrot_v, void* kvq_v, void* kvs_v,
    void* mido_v, void* midm_v, void* midl_v, void* attn_v,
    void* rmsbuf_v, void* h_v, void* act_v, void* part_v, void* fin_v,
    int M, int H_Q, int H_KV, int D_MODEL, int N_QKV, int D_FF, int SEQ_LEN, int NUM_SPLITS,
    float sm_scale, float eps, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    int rc = e38_rmsnorm_qkv_launch(x_v, wqkv_v, sqkv_v, qkv_v, M, N_QKV, D_MODEL, eps, stream_v);
    if (rc) return rc;
    rc = e38_fwht_launch(qkv_v, qrot_v, kvq_v, kvs_v, M, stream_v);
    if (rc) return rc;
    rc = e36_attn_launch(qrot_v, kq_v, ks_v, vq_v, vs_v, mido_v, midm_v, midl_v, M, H_Q, H_KV, SEQ_LEN, NUM_SPLITS, sm_scale, stream_v);
    if (rc) return rc;
    e38::reduce_splitk_attn_zero_rms_kernel<<<M * H_Q, 128, 0, st>>>(
        (const float*)mido_v, (const float*)midm_v, (const float*)midl_v, (__half*)attn_v, (float*)rmsbuf_v, M, NUM_SPLITS);
    rc = static_cast<int>(cudaGetLastError());
    if (rc) return rc;
    rc = e38_proj_res_rmssq_launch(attn_v, wo_v, so_v, x_v, part_v, h_v, rmsbuf_v, M, D_MODEL, D_MODEL, stream_v);
    if (rc) return rc;
    rc = e38_rmsnorm_swiglu_launch(h_v, rmsbuf_v, wg_v, sg_v, wu_v, su_v, act_v, M, D_FF, D_MODEL, eps, stream_v);
    if (rc) return rc;
    return e38_down_res_launch(act_v, wd_v, sd_v, h_v, part_v, fin_v, M, D_MODEL, D_FF, stream_v);
}

// Probes
__global__ void e36_unpack_probe_kernel(__half* __restrict__ Out) {
    int i = blockIdx.x * 128 + threadIdx.x, value = i >> 2, pos = i & 3;
    uint32_t noise = (uint32_t)value * 0x9E3779B1u + 0x7F4A7C15u;
    uint32_t w = (noise & ~(0xFFu << (8 * pos))) | ((uint32_t)value << (8 * pos));
    uint32_t good[2], bad[2];
    e36::unpack_i8x4(w, good[0], good[1]);
    e36::unpack_i8x4_biased<0x6481>(w, bad[0], bad[1]);
    uint32_t g = pos < 2 ? good[0] : good[1], b = pos < 2 ? bad[0] : bad[1];
    int shift = (pos & 1) * 16;
    Out[i] = __ushort_as_half((unsigned short)(g >> shift));
    Out[1024 + i] = __ushort_as_half((unsigned short)(b >> shift));
}

extern "C" int e36_unpack_probe_launch(void* out_v, void* stream_v) {
    e36_unpack_probe_kernel<<<8, 128, 0, (cudaStream_t)stream_v>>>((__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e37_unpack_probe_launch(void* out_v, void* stream_v) {
    e37::unpack_w4_probe_kernel<<<1, 128, 0, (cudaStream_t)stream_v>>>((__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
'''


# =============================== Verbatim E36 Triton FWHT ===============================
@triton.jit
def _fwht128_vec(v, INV_SQRT_D: tl.constexpr):
    a = tl.reshape(v, (64, 2))
    a0 = tl.sum(a * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2)), axis=1)
    a1 = tl.sum(a * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2)), axis=1)
    v = tl.reshape(tl.interleave(a0 + a1, a0 - a1), (128,))
    b = tl.reshape(v, (32, 2, 2))
    b0 = tl.sum(b * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2, 1)), axis=1)
    b1 = tl.sum(b * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2, 1)), axis=1)
    v = tl.reshape(tl.join(b0 + b1, b0 - b1).trans(0, 2, 1), (128,))
    c = tl.reshape(v, (16, 2, 4))
    c0 = tl.sum(c * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2, 1)), axis=1)
    c1 = tl.sum(c * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2, 1)), axis=1)
    v = tl.reshape(tl.join(c0 + c1, c0 - c1).trans(0, 2, 1), (128,))
    d = tl.reshape(v, (8, 2, 8))
    d0 = tl.sum(d * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2, 1)), axis=1)
    d1 = tl.sum(d * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2, 1)), axis=1)
    v = tl.reshape(tl.join(d0 + d1, d0 - d1).trans(0, 2, 1), (128,))
    e = tl.reshape(v, (4, 2, 16))
    e0 = tl.sum(e * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2, 1)), axis=1)
    e1 = tl.sum(e * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2, 1)), axis=1)
    v = tl.reshape(tl.join(e0 + e1, e0 - e1).trans(0, 2, 1), (128,))
    f = tl.reshape(v, (2, 2, 32))
    f0 = tl.sum(f * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (1, 2, 1)), axis=1)
    f1 = tl.sum(f * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (1, 2, 1)), axis=1)
    v = tl.reshape(tl.join(f0 + f1, f0 - f1).trans(0, 2, 1), (128,))
    g = tl.reshape(v, (2, 64))
    g0 = tl.sum(g * tl.reshape(tl.where(tl.arange(0, 2) == 0, 1.0, 0.0), (2, 1)), axis=0)
    g1 = tl.sum(g * tl.reshape(tl.where(tl.arange(0, 2) == 1, 1.0, 0.0), (2, 1)), axis=0)
    return tl.reshape(tl.join(g0 + g1, g0 - g1).trans(1, 0), (128,)) * INV_SQRT_D


@triton.jit
def fwht128_quant_int8_kernel(x_ptr, q_ptr, s_ptr, ROWS, stride_xr, stride_qr, INV_SQRT_D: tl.constexpr):
    row = tl.program_id(0)
    if row >= ROWS:
        return
    offs = tl.arange(0, 128)
    v = _fwht128_vec(tl.load(x_ptr + row * stride_xr + offs).to(tl.float32), INV_SQRT_D)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.maximum(amax / 127.0, 1e-6)
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v / scale), -127.0), 127.0).to(tl.int8)
    tl.store(q_ptr + row * stride_qr + offs, q)
    tl.store(s_ptr + row, scale.to(tl.float16))


@triton.jit
def fwht128_rotate_fp16_kernel(x_ptr, out_ptr, ROWS, stride_xr, stride_or, INV_SQRT_D: tl.constexpr):
    row = tl.program_id(0)
    if row >= ROWS:
        return
    offs = tl.arange(0, 128)
    v = _fwht128_vec(tl.load(x_ptr + row * stride_xr + offs).to(tl.float32), INV_SQRT_D)
    tl.store(out_ptr + row * stride_or + offs, v.to(tl.float16))


# =============================== Build, launch, telemetry ===============================

NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_75", "--ptxas-options=-v"]


def _raise_on_cuda_error(rc, func, _args):
    if rc != 0:
        raise RuntimeError(f"{func.__name__}: cudaError_t = {rc}")
    return rc


def parse_ptxas(text):
    out, name = {}, None
    for line in text.splitlines():
        if m := re.search(r"Function properties for (\S+)", line):
            name = m.group(1)
            out[name] = {}
        elif name and (m := re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)):
            out[name].update(stack_bytes=int(m[1]), spill_store_bytes=int(m[2]), spill_load_bytes=int(m[3]))
        elif name and (m := re.search(r"Used (\d+) registers", line)):
            smem = re.search(r"(\d+) bytes smem", line)
            out[name].update(registers=int(m[1]), smem_bytes=int(smem[1]) if smem else 0)
    return out


def build_so():
    src, so = "/tmp/e38_validated.cu", "/tmp/libe38_validated.so"
    with open(src, "w") as f:
        f.write(CUDA_SRC)
    t0 = time.time()
    run = subprocess.run(["nvcc", *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", src, "-o", so], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"nvcc failed: {run.stderr[-3000:]}")
    lib = ctypes.CDLL(so)
    ptr, i32, f32, ints = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_int)
    signatures = {
        "e38_init": [ints, ints, ints, ints],
        "e36_plan": [i32, i32, ints, ints],
        "e36_attn_launch": [ptr] * 8 + [i32] * 5 + [f32, ptr],
        "rmsnorm_standalone_launch": [ptr] * 3 + [i32, f32, ptr],
        "w4a16_dual_regime_launch": [ptr] * 5 + [i32] * 3 + [ptr],
        "reduce_splitk_attn_launch": [ptr] * 4 + [i32] * 2 + [ptr],
        "fused_swiglu_launch": [ptr] * 2 + [i32] * 2 + [ptr],
        "fused_add_launch": [ptr] * 3 + [i32, ptr],
        "e37_qkv_launch": [ptr] * 4 + [i32] * 3 + [ptr],
        "e37_proj_res_launch": [ptr] * 6 + [i32] * 3 + [ptr],
        "e37_swiglu_launch": [ptr] * 6 + [i32] * 3 + [ptr],
        "e37_full_layer_launch": [ptr] * 31 + [i32] * 8 + [f32, f32, ptr],
        "e38_rmsnorm_qkv_launch": [ptr] * 4 + [i32] * 3 + [f32, ptr],
        "e38_fwht_launch": [ptr] * 4 + [i32, ptr],
        "e38_proj_res_rmssq_launch": [ptr] * 7 + [i32] * 3 + [ptr],
        "e38_rmsnorm_swiglu_launch": [ptr] * 7 + [i32] * 3 + [f32, ptr],
        "e38_down_res_launch": [ptr] * 6 + [i32] * 3 + [ptr],
        "e38_full_layer_launch": [ptr] * 28 + [i32] * 8 + [f32, f32, ptr],
        "e36_unpack_probe_launch": [ptr, ptr],
        "e37_unpack_probe_launch": [ptr, ptr],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype, fn.errcheck = argtypes, i32, _raise_on_cuda_error
    ptxas = parse_ptxas(run.stdout + run.stderr)
    total_stack = sum(v.get("stack_bytes", 0) for v in ptxas.values())
    total_spills = sum(v.get("spill_store_bytes", 0) + v.get("spill_load_bytes", 0) for v in ptxas.values())
    return lib, {
        "flags": NVCC_FLAGS,
        "seconds": round(time.time() - t0, 3),
        "total_stack_bytes": total_stack,
        "total_spill_bytes": total_spills,
        "zero_register_spills": total_stack == 0 and total_spills == 0,
        "ptxas": ptxas,
    }


def kernel_facts(lib):
    e36_info, e37_info, e38_info, num_sm = (ctypes.c_int * 25)(), (ctypes.c_int * 56)(), (ctypes.c_int * 48)(), ctypes.c_int()
    lib.e38_init(e36_info, e37_info, e38_info, ctypes.byref(num_sm))
    e36_names = ["e36<1,4> 3/SM", "e36<1,4> 2/SM", "e36<2,2> 3/SM", "e36<2,2> 2/SM", "e36<4,1> 2/SM"]
    e37_names = [
        "rmsnorm_standalone",
        "e37_simt_lin_m1_k4096_nores",
        "e37_simt_lin_m1_k4096_res",
        "e37_simt_lin_m2_k4096_nores",
        "e37_simt_lin_m2_k4096_res",
        "e37_simt_lin_m1_k14336_res",
        "e37_simt_swiglu_m1",
        "e37_simt_swiglu_m2",
        "e37_simt_tiledk_m2_k14336_res",
        "e37_mma_lin_n4k1_s2_sk1",
        "e37_mma_lin_n4k1_s2_sk2",
        "e37_mma_swiglu_s1",
        "e37_reduce_sk2_res",
        "e37_fwht128_q_kv",
    ]
    e38_names = [
        "e38_simt_rmsnorm_qkv_m1",
        "e38_simt_rmsnorm_qkv_m2",
        "e38_mma_rmsnorm_qkv_s2",
        "e38_fwht128_q_kv_1warp",
        "e38_reduce_splitk_attn_zero_rms",
        "e38_simt_proj_res_rmssq_m1",
        "e38_simt_proj_res_rmssq_m2",
        "e38_reduce_sk2_res_rmssq",
        "e38_simt_rmsnorm_swiglu_m1",
        "e38_simt_rmsnorm_swiglu_m2",
        "e38_mma_rmsnorm_swiglu_s1",
        "e38_simt_tiledk_m2_bk3584_res",
    ]
    keys = ["registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"]
    e36_k = {n: dict(zip(keys, e36_info[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(e36_names)}
    e37_k = {n: dict(zip(keys, e37_info[i * 4 : i * 4 + 4], strict=True)) for i, n in enumerate(e37_names)}
    e38_k = {n: dict(zip(keys, e38_info[i * 4 : i * 4 + 4], strict=True)) for i, n in enumerate(e38_names)}
    plan = {}
    for M in M_LIST:
        variant, splits = ctypes.c_int(), ctypes.c_int()
        lib.e36_plan(M, H_KV, ctypes.byref(variant), ctypes.byref(splits))
        k = e36_k[e36_names[variant.value]]
        slots = num_sm.value * k["max_blocks_per_sm"]
        plan[M] = {
            "attn_kernel": e36_names[variant.value],
            "num_splits": splits.value,
            "ctas": splits.value * H_KV,
            "waves": splits.value * H_KV / slots,
            "e38_launches": 7 if M <= 2 else 9,
            "e37_launches": 9 if M <= 2 else 11,
            "spill_free": k["local_bytes"] == 0,
        }
    all_local_zero = all(k["local_bytes"] == 0 for k in [*e36_k.values(), *e37_k.values(), *e38_k.values()])
    return {
        "num_sm": num_sm.value,
        "all_kernels_local_bytes_zero": all_local_zero,
        "e36_attention_kernels": e36_k,
        "e37_kernels": e37_k,
        "e38_fused_kernels": e38_k,
        "plan": plan,
    }


def _text(v):
    return v.decode() if isinstance(v, bytes) else str(v)


THROTTLE_BITS = {
    0x1: "gpu_idle", 0x2: "applications_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost",
    0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake", 0x100: "display_clocks",
}
THERMAL_MASK = 0x20 | 0x40


def throttle_names(bits):
    return [name for bit, name in THROTTLE_BITS.items() if bits & bit]


class NvmlMeter:
    def __init__(self):
        pynvml.nvmlInit()
        uuid = str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
        n = pynvml.nvmlDeviceGetCount()
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
        match = [h for h in handles if uuid and uuid in _text(pynvml.nvmlDeviceGetUUID(h))]
        if match:
            self.h = match[0]
        elif n == 1:
            self.h = handles[0]
        else:
            raise RuntimeError("cannot map torch device 0 to an NVML device")
        self._throttle = getattr(
            pynvml,
            "nvmlDeviceGetCurrentClocksThrottleReasons",
            getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None),
        )
        self.use_counter = False
        self.counter_probe = "not probed"

    def energy_mj(self):
        return float(pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h))

    def temp_c(self):
        return int(pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU))

    def clock_mhz(self):
        return float(pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM))

    def probe_counter(self, load_fn, seconds=1.0):
        try:
            e0 = self.energy_mj()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                load_fn()
                torch.cuda.synchronize()
            delta = self.energy_mj() - e0
            self.use_counter = delta > 0
            self.counter_probe = f"advanced {delta:.0f} mJ in {time.perf_counter() - t0:.2f} s of load"
        except pynvml.NVMLError as exc:
            self.counter_probe = f"unsupported: {exc}"

    @property
    def source(self):
        return "nvml_total_energy_counter" if self.use_counter else "nvml_power_sampling_FALLBACK"

    def _sample(self):
        e = self.energy_mj() if self.use_counter else None
        t = time.perf_counter_ns() * 1e-9
        p = pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0
        bits = None
        if self._throttle is not None:
            try:
                bits = int(self._throttle(self.h))
            except pynvml.NVMLError:
                bits = None
        return {"t": t, "e_mj": e, "w": p, "mhz": self.clock_mhz(), "throttle": bits}

    def _poll(self):
        try:
            while not self._stop.is_set():
                self._samples.append(self._sample())
                self._stop.wait(POLL_S)
        except pynvml.NVMLError as exc:
            self._error = exc

    def start(self):
        self._stop, self._samples, self._error = threading.Event(), [], None
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise RuntimeError(f"NVML sampler failed: {self._error}")
        return self._samples

    def info(self):
        mem = pynvml.nvmlDeviceGetMemoryInfo(self.h)
        return {
            "gpu_name": _text(pynvml.nvmlDeviceGetName(self.h)),
            "driver_version": _text(pynvml.nvmlSystemGetDriverVersion()),
            "gpu_uuid_sha8": hashlib.sha256(_text(pynvml.nvmlDeviceGetUUID(self.h)).encode()).hexdigest()[:8],
            "memory_total_mib": round(mem.total / 2**20),
            "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(self.h) / 1000.0,
            "temp_c_at_start": self.temp_c(),
        }


class MeasurementInvalid(RuntimeError):
    pass


def average_power(samples, t0, t1, raw_delta_mj, use_counter):
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    if len(inside) < 5:
        raise MeasurementInvalid(f"only {len(inside)} NVML samples inside a timed block")
    if not use_counter:
        area = sum(0.5 * (a["w"] + b["w"]) * (b["t"] - a["t"]) for a, b in itertools.pairwise(inside))
        return area / (inside[-1]["t"] - inside[0]["t"]), "power_trapezoid"
    if raw_delta_mj <= 0:
        raise MeasurementInvalid("NVML energy counter did not advance during a timed block")
    edges = [b for a, b in itertools.pairwise(inside) if b["e_mj"] != a["e_mj"]]
    if len(edges) >= 3 and edges[-1]["t"] - edges[0]["t"] >= 0.5 * (t1 - t0):
        joules = (edges[-1]["e_mj"] - edges[0]["e_mj"]) / 1000.0
        return joules / (edges[-1]["t"] - edges[0]["t"]), "counter_edge_aligned"
    return raw_delta_mj / 1000.0 / (t1 - t0), "counter_start_end_delta"


# =============================== Weights & KV Cache ===============================


def pack_w4_dual(w_fp16, group_size=128):
    """Quantize once -> emit identical W4 weights in BOTH E36 layout and E37/E38 unified LOP3-MMA layout."""
    N, K = w_fp16.shape
    w_g = w_fp16.float().view(N, K // group_size, group_size)
    sc = (w_g.abs().amax(dim=-1) / 7.0).clamp(min=1e-5)
    q = torch.round(w_g / sc.unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8
    sc16 = sc.to(torch.float16).contiguous()

    q36 = q.view(N, K // 8, 8)
    p36 = torch.zeros((N, K // 8), device=w_fp16.device, dtype=torch.int32)
    for b in range(8):
        p36 |= (q36[:, :, b] & 0xF) << (4 * b)

    qv = q.view(N // 8, 8, K // 128, 4, 4, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).contiguous()
    qv = qv.view(N // 8, K // 128, 32, 4, 4, 2)
    p37 = torch.zeros((N // 8, K // 128, 32, 4), device=w_fp16.device, dtype=torch.int32)
    for step in range(4):
        p37 |= (qv[..., step, 0] & 0xF) << (4 * step)
        p37 |= (qv[..., step, 1] & 0xF) << (16 + 4 * step)
    sc37 = sc16.view(N // 8, 8, K // 128).permute(0, 2, 1).contiguous()

    deq = ((q.float() - 8.0) * sc16.float().unsqueeze(-1)).view(N, K)
    return (p36.contiguous(), sc16), (p37.contiguous(), sc37), deq


def hadamard128():
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * INV_SQRT_D_F


def quantize_rows(rows):
    q = torch.empty(rows.shape, device="cuda", dtype=torch.int8)
    s = torch.empty((rows.shape[0],), device="cuda", dtype=torch.float16)
    fwht128_quant_int8_kernel[(rows.shape[0],)](
        rows, q, s, rows.shape[0], HEAD_DIM, HEAD_DIM, INV_SQRT_D=INV_SQRT_D_F, num_warps=4
    )
    return q, s


def rms_norm_ref(x_f32, gamma_f32, eps=RMS_EPS):
    return x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps) * gamma_f32


def build_weights(had):
    def rnd(n, k, std):
        return torch.randn(n, k, device="cuda", dtype=torch.float16) * std

    # Realistic Llama-3-8B O(1) residual-stream scaling with pre-attn and post-attn RMSNorm weights
    wq = rnd(D_MODEL, D_MODEL, 0.015)
    wk = rnd(H_KV * HEAD_DIM, D_MODEL, 0.015)
    wv = rnd(H_KV * HEAD_DIM, D_MODEL, 0.015)
    wg = rnd(D_FF, D_MODEL, 0.015)
    wu = rnd(D_FF, D_MODEL, 0.015)
    wo = rnd(D_MODEL, D_MODEL, 0.012)
    wd = rnd(D_MODEL, D_FF, 0.005)
    gamma1 = (1.0 + 0.15 * torch.randn(D_MODEL, device="cuda", dtype=torch.float32)).clamp(0.5, 1.5).half().contiguous()
    gamma2 = (1.0 + 0.15 * torch.randn(D_MODEL, device="cuda", dtype=torch.float32)).clamp(0.5, 1.5).half().contiguous()

    w = {
        "q": wq, "k": wk, "v": wv,
        "qkv": torch.cat([wq, wk, wv], dim=0).contiguous(),
        "o": wo,
        "g": wg, "u": wu,
        "gu": torch.cat([wg, wu], dim=0).contiguous(),
        "d": wd,
        "gamma1": gamma1,
        "gamma2": gamma2,
    }
    wo_rot = (wo.float().view(D_MODEL, H_Q, HEAD_DIM) @ had).reshape(D_MODEL, D_MODEL).half()

    p36, p37, p38, deq = {}, {}, {}, {}
    p36["qkv"], p37["qkv"], _ = pack_w4_dual(w["qkv"], GROUP_SIZE)
    p36["o"], p37["o"], deq["o_rot"] = pack_w4_dual(wo_rot, GROUP_SIZE)
    p36_g, p37["g"], _ = pack_w4_dual(wg, GROUP_SIZE)
    p36_u, p37["u"], _ = pack_w4_dual(wu, GROUP_SIZE)
    p36["gu"] = (
        torch.cat([p36_g[0], p36_u[0]], dim=0).contiguous(),
        torch.cat([p36_g[1], p36_u[1]], dim=0).contiguous(),
    )
    p36["d"], p37["d"], deq["d"] = pack_w4_dual(wd, GROUP_SIZE)

    # E38 offline gamma folding (standard W4 quantization equivalence: RMSNorm(x,g)@W^T == inv_rms(x)*(x@(W*g)^T))
    wqkv_eff = (w["qkv"].float() * gamma1.float().unsqueeze(0)).half().contiguous()
    wg_eff = (wg.float() * gamma2.float().unsqueeze(0)).half().contiguous()
    wu_eff = (wu.float() * gamma2.float().unsqueeze(0)).half().contiguous()
    _, p38["qkv"], deq["qkv_eff"] = pack_w4_dual(wqkv_eff, GROUP_SIZE)
    p38["o"] = p37["o"]
    _, p38["g"], deq["g_eff"] = pack_w4_dual(wg_eff, GROUP_SIZE)
    _, p38["u"], deq["u_eff"] = pack_w4_dual(wu_eff, GROUP_SIZE)
    p38["d"] = p37["d"]
    deq["gamma1"] = gamma1.float()
    deq["gamma2"] = gamma2.float()

    # Negative-control weight sets for E38
    _, p38_o_unfolded, _ = pack_w4_dual(wo, GROUP_SIZE)
    _, p38_qkv_neg_g1, _ = pack_w4_dual((-wqkv_eff).contiguous(), GROUP_SIZE)
    _, p38_g_bad_g2, _ = pack_w4_dual((wg_eff * 3.5).contiguous(), GROUP_SIZE)
    p38_neg = {
        "o_unfolded": {**p38, "o": p38_o_unfolded},
        "neg_g1": {**p38, "qkv": p38_qkv_neg_g1},
        "bad_g2": {**p38, "g": p38_g_bad_g2},
    }
    return w, p36, p37, p38, p38_neg, deq


def build_inputs(M, w, seed, seq_len):
    torch.manual_seed(seed * 1000 + (seq_len // 1024) * 37 + M)
    x = torch.randn(M, D_MODEL, device="cuda", dtype=torch.float16)
    x_norm1 = rms_norm_ref(x.float(), w["gamma1"].float(), RMS_EPS).half()
    q = torch.nn.functional.linear(x_norm1, w["qkv"])[:, :D_MODEL].reshape(M, H_Q, HEAD_DIM).contiguous()
    k = torch.randn(H_KV, seq_len, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.2
    v = torch.randn(H_KV, seq_len, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.5
    n = M * GQA_G * NEEDLES_PER_QUERY
    for h in range(H_KV):
        pos = torch.randperm(seq_len, device="cuda")[:n]
        rows = q[:, h * GQA_G : (h + 1) * GQA_G].reshape(-1, HEAD_DIM).float()
        rows = rows.repeat_interleave(NEEDLES_PER_QUERY, dim=0)
        score = torch.empty(n, 1, device="cuda").uniform_(8.0, 12.0)
        k[h, pos] = (rows * score * math.sqrt(HEAD_DIM) / rows.square().sum(-1, keepdim=True).clamp(min=1e-6)).half()
    k_q, k_s = quantize_rows(k.view(-1, HEAD_DIM))
    v_q, v_s = quantize_rows(v.view(-1, HEAD_DIM))
    shape = (H_KV, seq_len, HEAD_DIM)
    return {
        "x": x,
        "seq_len": seq_len,
        "k": k.unsqueeze(0),
        "v": v.unsqueeze(0),
        "k_q": k_q.view(shape),
        "k_s": k_s.view(H_KV, seq_len),
        "v_q": v_q.view(shape),
        "v_s": v_s.view(H_KV, seq_len),
    }


# =============================== Arms ===============================


def sdpa_expanded(q, k_exp, v_exp):
    M = q.shape[0]
    out = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_exp, v_exp)
    return out.squeeze(0).transpose(0, 1).reshape(M, D_MODEL)


def sdpa_gqa_shared(q, k, v):
    M = q.shape[0]
    qg = q.reshape(M, H_KV, GQA_G, HEAD_DIM).permute(1, 0, 2, 3).reshape(1, H_KV, M * GQA_G, HEAD_DIM)
    out = torch.nn.functional.scaled_dot_product_attention(qg, k, v)
    return out.reshape(H_KV, M, GQA_G, HEAD_DIM).permute(1, 0, 2, 3).reshape(M, D_MODEL)


def fp32_reference(w, d):
    linear = torch.nn.functional.linear
    x = d["x"].float()
    x_norm1 = rms_norm_ref(x, w["gamma1"].float(), RMS_EPS)
    qkv = linear(x_norm1, w["qkv"].float())
    q = qkv[:, :D_MODEL].reshape(x.shape[0], H_Q, HEAD_DIM)
    attn_out = sdpa_gqa_shared(q, d["k"].float(), d["v"].float())
    h = linear(attn_out, w["o"].float()) + x
    h_norm2 = rms_norm_ref(h, w["gamma2"].float(), RMS_EPS)
    g = linear(h_norm2, w["g"].float())
    u = linear(h_norm2, w["u"].float())
    return h + linear(torch.nn.functional.silu(g) * u, w["d"].float())


def w4_dequant_component_ref(deq, x_fp16, attn_rot_fp16, had):
    """Exact unfused FP32 reference using the EXACT E38 W4 quantized weights + online inv_rms."""
    linear = torch.nn.functional.linear
    x = x_fp16.float()
    x_norm1 = rms_norm_ref(x, deq["gamma1"], RMS_EPS)
    inv1 = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    qkv = linear(x, deq["qkv_eff"]) * inv1
    q_rot = (qkv[:, :D_MODEL].half().float().view(-1, HEAD_DIM) @ had).view(x.shape[0], H_Q, HEAD_DIM)
    h = linear(attn_rot_fp16.float(), deq["o_rot"]) + x
    inv2 = torch.rsqrt(h.half().float().square().mean(dim=-1, keepdim=True) + RMS_EPS)
    g = linear(h, deq["g_eff"]) * inv2
    u = linear(h, deq["u_eff"]) * inv2
    act = torch.nn.functional.silu(g) * u
    fin = linear(act, deq["d"]) + h
    return {"x_norm1": x_norm1, "qkv": qkv, "q_rot": q_rot, "h": h, "act": act, "final": fin}


class Fp16Arm:
    def __init__(self, w, d, shared):
        self.w, self.d, self.shared = w, d, shared

    def poison(self):
        pass

    def _rmsnorm(self, x, gamma):
        if hasattr(torch.nn.functional, "rms_norm"):
            return torch.nn.functional.rms_norm(x, (D_MODEL,), gamma, RMS_EPS)
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + RMS_EPS) * gamma.float()).half()

    def run(self):
        w, d, x, linear = self.w, self.d, self.d["x"], torch.nn.functional.linear
        xn = self._rmsnorm(x, w["gamma1"])
        if self.shared:
            qkv = linear(xn, w["qkv"])
            q = qkv[:, :D_MODEL].view(x.shape[0], H_Q, HEAD_DIM)
            attn = sdpa_gqa_shared(q, d["k"], d["v"])
            h = linear(attn, w["o"]) + x
            hn = self._rmsnorm(h, w["gamma2"])
            g, u = linear(hn, w["gu"]).chunk(2, dim=-1)
            return h + linear(torch.nn.functional.silu(g) * u, w["d"])
        q = linear(xn, w["q"]).view(x.shape[0], H_Q, HEAD_DIM)
        _ = linear(xn, w["k"])
        _ = linear(xn, w["v"])
        attn = sdpa_expanded(q, d["k"].repeat_interleave(GQA_G, dim=1), d["v"].repeat_interleave(GQA_G, dim=1))
        h = linear(attn, w["o"]) + x
        hn = self._rmsnorm(h, w["gamma2"])
        g = linear(hn, w["g"])
        u = linear(hn, w["u"])
        return h + linear(torch.nn.functional.silu(g) * u, w["d"])


class E36Arm:
    """Verbatim E36 champion + fast single-launch CUDA RMSNorm."""

    def __init__(self, ctx, M, p36, w, d):
        self.lib, self.stream, self.M, self.p, self.w, self.d = ctx["lib"], ctx["stream"], M, p36, w, d
        self.splits = ctx["plan"][M]["num_splits"]
        self.seq_len = d["seq_len"]

        def buf(*shape, dtype=torch.float16):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.x_norm, self.h_norm = buf(M, D_MODEL), buf(M, D_MODEL)
        self.qkv, self.attn, self.o, self.h = buf(M, N_QKV), buf(M, D_MODEL), buf(M, D_MODEL), buf(M, D_MODEL)
        self.gu, self.act = buf(M, 2 * D_FF), buf(M, D_FF)
        self.down, self.final = buf(M, D_MODEL), buf(M, D_MODEL)
        self.part = buf(2, M, 2 * D_FF, dtype=torch.float32)
        self.q_rot = buf(M, H_Q, HEAD_DIM)
        self.kv_new_q = buf(M * 2 * H_KV, HEAD_DIM, dtype=torch.int8)
        self.kv_new_s = buf(M * 2 * H_KV)
        self.mid_o = buf(M, H_Q, self.splits, HEAD_DIM, dtype=torch.float32)
        self.mid_m = buf(M, H_Q, self.splits, dtype=torch.float32)
        self.mid_l = buf(M, H_Q, self.splits, dtype=torch.float32)

    def poison(self):
        for t in vars(self).values():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                t.fill_(float("nan"))

    def _linear(self, name, src, dst, n, k):
        wq, ws = self.p[name]
        self.lib.w4a16_dual_regime_launch(
            src.data_ptr(), wq.data_ptr(), ws.data_ptr(), self.part.data_ptr(), dst.data_ptr(), self.M, n, k, self.stream
        )

    def run(self):
        M, x, d, w, lib, st = self.M, self.d["x"], self.d, self.w, self.lib, self.stream
        lib.rmsnorm_standalone_launch(x.data_ptr(), w["gamma1"].data_ptr(), self.x_norm.data_ptr(), M, RMS_EPS, st)
        self._linear("qkv", self.x_norm, self.qkv, N_QKV, D_MODEL)
        q_flat = self.qkv[:, :D_MODEL].reshape(M * H_Q, HEAD_DIM)
        kv_flat = self.qkv[:, D_MODEL:].reshape(M * 2 * H_KV, HEAD_DIM)
        fwht128_quant_int8_kernel[(M * 2 * H_KV,)](
            kv_flat, self.kv_new_q, self.kv_new_s, M * 2 * H_KV, HEAD_DIM, HEAD_DIM, INV_SQRT_D=INV_SQRT_D_F, num_warps=4
        )
        fwht128_rotate_fp16_kernel[(M * H_Q,)](
            q_flat, self.q_rot.view(M * H_Q, HEAD_DIM), M * H_Q, HEAD_DIM, HEAD_DIM, INV_SQRT_D=INV_SQRT_D_F, num_warps=4
        )
        lib.e36_attn_launch(
            self.q_rot.data_ptr(), d["k_q"].data_ptr(), d["k_s"].data_ptr(), d["v_q"].data_ptr(), d["v_s"].data_ptr(),
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(),
            M, H_Q, H_KV, self.seq_len, self.splits, SM_SCALE_F, st,
        )
        lib.reduce_splitk_attn_launch(
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(),
            self.attn.data_ptr(), M * H_Q, self.splits, st,
        )
        self._linear("o", self.attn, self.o, D_MODEL, D_MODEL)
        lib.fused_add_launch(self.o.data_ptr(), x.data_ptr(), self.h.data_ptr(), M * D_MODEL, st)
        lib.rmsnorm_standalone_launch(self.h.data_ptr(), w["gamma2"].data_ptr(), self.h_norm.data_ptr(), M, RMS_EPS, st)
        self._linear("gu", self.h_norm, self.gu, 2 * D_FF, D_MODEL)
        lib.fused_swiglu_launch(self.gu.data_ptr(), self.act.data_ptr(), M, D_FF, st)
        self._linear("d", self.act, self.down, D_MODEL, D_FF)
        lib.fused_add_launch(self.h.data_ptr(), self.down.data_ptr(), self.final.data_ptr(), M * D_MODEL, st)
        return self.final


class E37Arm:
    """Verbatim E37 champion + fast single-launch CUDA RMSNorm (single C++ dispatch)."""

    def __init__(self, ctx, M, p37, w, d):
        self.lib, self.stream, self.M, self.p, self.w, self.d = ctx["lib"], ctx["stream"], M, p37, w, d
        self.splits = ctx["plan"][M]["num_splits"]
        self.seq_len = d["seq_len"]

        def buf(*shape, dtype=torch.float16):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.x_norm, self.h_norm = buf(M, D_MODEL), buf(M, D_MODEL)
        self.qkv, self.attn, self.h = buf(M, N_QKV), buf(M, D_MODEL), buf(M, D_MODEL)
        self.act, self.final = buf(M, D_FF), buf(M, D_MODEL)
        self.part = buf(2, M, D_MODEL, dtype=torch.float32)
        self.q_rot = buf(M, H_Q, HEAD_DIM)
        self.kv_new_q = buf(M * 2 * H_KV, HEAD_DIM, dtype=torch.int8)
        self.kv_new_s = buf(M * 2 * H_KV)
        self.mid_o = buf(M, H_Q, self.splits, HEAD_DIM, dtype=torch.float32)
        self.mid_m = buf(M, H_Q, self.splits, dtype=torch.float32)
        self.mid_l = buf(M, H_Q, self.splits, dtype=torch.float32)
        self._args = (
            d["x"].data_ptr(), w["gamma1"].data_ptr(), w["gamma2"].data_ptr(),
            p37["qkv"][0].data_ptr(), p37["qkv"][1].data_ptr(),
            p37["o"][0].data_ptr(), p37["o"][1].data_ptr(),
            p37["g"][0].data_ptr(), p37["g"][1].data_ptr(),
            p37["u"][0].data_ptr(), p37["u"][1].data_ptr(),
            p37["d"][0].data_ptr(), p37["d"][1].data_ptr(),
            d["k_q"].data_ptr(), d["k_s"].data_ptr(), d["v_q"].data_ptr(), d["v_s"].data_ptr(),
            self.x_norm.data_ptr(), self.qkv.data_ptr(), self.q_rot.data_ptr(),
            self.kv_new_q.data_ptr(), self.kv_new_s.data_ptr(),
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(), self.attn.data_ptr(),
            self.h.data_ptr(), self.h_norm.data_ptr(), self.act.data_ptr(), self.part.data_ptr(), self.final.data_ptr(),
            M, H_Q, H_KV, D_MODEL, N_QKV, D_FF, self.seq_len, self.splits,
            SM_SCALE_F, RMS_EPS, self.stream,
        )

    def poison(self):
        for t in vars(self).values():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                t.fill_(float("nan"))

    def run(self):
        self.lib.e37_full_layer_launch(*self._args)
        return self.final


class E38Arm:
    """E38 champion: Epilogue-scaled Fused RMSNorm+QKV, 1-warp FWHT, O+Res+sum_sq, Fused RMSNorm+SwiGLU, BK=3584 M2 Down."""

    def __init__(self, ctx, M, p38, w, d, eps=RMS_EPS):
        self.lib, self.stream, self.M, self.p, self.w, self.d = ctx["lib"], ctx["stream"], M, p38, w, d
        self.splits = ctx["plan"][M]["num_splits"]
        self.seq_len = d["seq_len"]

        def buf(*shape, dtype=torch.float16):
            return torch.empty(shape, device="cuda", dtype=dtype)

        # Notice: NO x_norm or h_norm intermediate DRAM buffers needed in E38!
        self.qkv, self.attn, self.h = buf(M, N_QKV), buf(M, D_MODEL), buf(M, D_MODEL)
        self.act, self.final = buf(M, D_FF), buf(M, D_MODEL)
        self.rms_buf = buf(M, dtype=torch.float32)
        self.part = buf(2, M, D_MODEL, dtype=torch.float32)
        self.q_rot = buf(M, H_Q, HEAD_DIM)
        self.kv_new_q = buf(M * 2 * H_KV, HEAD_DIM, dtype=torch.int8)
        self.kv_new_s = buf(M * 2 * H_KV)
        self.mid_o = buf(M, H_Q, self.splits, HEAD_DIM, dtype=torch.float32)
        self.mid_m = buf(M, H_Q, self.splits, dtype=torch.float32)
        self.mid_l = buf(M, H_Q, self.splits, dtype=torch.float32)
        self._args = (
            d["x"].data_ptr(),
            p38["qkv"][0].data_ptr(), p38["qkv"][1].data_ptr(),
            p38["o"][0].data_ptr(), p38["o"][1].data_ptr(),
            p38["g"][0].data_ptr(), p38["g"][1].data_ptr(),
            p38["u"][0].data_ptr(), p38["u"][1].data_ptr(),
            p38["d"][0].data_ptr(), p38["d"][1].data_ptr(),
            d["k_q"].data_ptr(), d["k_s"].data_ptr(), d["v_q"].data_ptr(), d["v_s"].data_ptr(),
            self.qkv.data_ptr(), self.q_rot.data_ptr(), self.kv_new_q.data_ptr(), self.kv_new_s.data_ptr(),
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(), self.attn.data_ptr(),
            self.rms_buf.data_ptr(), self.h.data_ptr(), self.act.data_ptr(), self.part.data_ptr(), self.final.data_ptr(),
            M, H_Q, H_KV, D_MODEL, N_QKV, D_FF, self.seq_len, self.splits,
            SM_SCALE_F, eps, self.stream,
        )

    def poison(self):
        for t in vars(self).values():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                t.fill_(float("nan"))

    def run(self):
        self.lib.e38_full_layer_launch(*self._args)
        return self.final


def make_arms(ctx, suite, M, w, p36, p37, p38, d):
    out = {
        "fp16_baseline": Fp16Arm(w, d, shared=False),
        "fp16_gqa_shared": Fp16Arm(w, d, shared=True),
        "e37_fused": E37Arm(ctx, M, p37, w, d),
        "e38_fused": E38Arm(ctx, M, p38, w, d),
    }
    if "e36_int8" in SUITE_ARMS[suite]:
        out["e36_int8"] = E36Arm(ctx, M, p36, w, d)
    return {k: out[k] for k in SUITE_ARMS[suite]}


def logical_bytes(suite, arm):
    seq_len = SUITE_SEQ_LEN[suite]
    int8_kv = 2 * H_KV * seq_len * (HEAD_DIM + 2)
    fp16_kv = 2 * H_KV * seq_len * HEAD_DIM * 2
    n_weights = sum(n * k for n, k in ((N_QKV, D_MODEL), (D_MODEL, D_MODEL), (2 * D_FF, D_MODEL), (D_MODEL, D_FF)))
    gamma_bytes = 2 * D_MODEL * 2
    if arm.startswith("fp16"):
        w_bytes = n_weights * 2 + gamma_bytes
        kv = fp16_kv if arm == "fp16_gqa_shared" else fp16_kv * (GQA_G + 1 + GQA_G)
        return kv + w_bytes
    w_bytes = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes
    return int8_kv + w_bytes


def memory_footprint_table():
    n_weights = sum(n * k for n, k in ((N_QKV, D_MODEL), (D_MODEL, D_MODEL), (2 * D_FF, D_MODEL), (D_MODEL, D_FF)))
    w_fp16 = n_weights * 2 + 2 * D_MODEL * 2
    w_w4 = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + 2 * D_MODEL * 2
    out = {}
    for suite, seq_len in SUITE_SEQ_LEN.items():
        fp16_kv = 2 * H_KV * seq_len * HEAD_DIM * 2
        fp16_kv_exp = fp16_kv * GQA_G
        int8_kv = 2 * H_KV * seq_len * (HEAD_DIM + 2)
        rows = {}
        for arm in SUITE_ARMS[suite]:
            if arm == "fp16_baseline":
                w_b, kv_b = w_fp16, fp16_kv_exp
            elif arm == "fp16_gqa_shared":
                w_b, kv_b = w_fp16, fp16_kv
            else:
                w_b, kv_b = w_w4, int8_kv
            tot_1l = w_b + kv_b
            tot_32l = tot_1l * N_LAYERS
            rows[arm] = {
                "weights_1L_mib": w_b / 2**20,
                "kv_cache_1L_mib": kv_b / 2**20,
                "total_1L_mib": tot_1l / 2**20,
                "projected_32L_gib": tot_32l / 2**30,
                "fits_16gb_t4_32L_est": (tot_32l / 2**30) < 14.5,
            }
        out[suite] = rows
    return out


# =============================== Correctness ===============================


def compare(ref, got, x=None):
    a, b = ref.double().flatten(), got.double().flatten()
    if not bool(torch.isfinite(b).all()):
        return {"finite": False, "cosine": None, "max_abs_err": None, "rel_l2_err": None, "cosine_without_residual": None}

    def cosine(p, r):
        return float(p @ r / (p.norm() * r.norm()).clamp(min=1e-30))

    out = {
        "finite": True,
        "cosine": cosine(a, b),
        "max_abs_err": float((a - b).abs().max()),
        "rel_l2_err": float((a - b).norm() / a.norm().clamp(min=1e-30)),
    }
    if x is not None:
        r = x.double().flatten()
        out["cosine_without_residual"] = cosine(a - r, b - r)
    return out


def limit_failures(metrics, limits, label):
    out = []
    for key, limit in limits.items():
        v = metrics.get(key)
        good = isinstance(v, (int, float)) and math.isfinite(v) and (v >= limit if key.startswith("cosine") else 0 <= v <= limit)
        if not good:
            out.append(f"{label}: {key}={v} (limit {'>=' if key.startswith('cosine') else '<='} {limit})")
    return out


def gate_failures(metrics, suite, arm, label):
    return limit_failures(metrics, GATES[suite, "fp16" if arm.startswith("fp16") else "quant"], label)


def worst_metrics(rows):
    out = {}
    for key in ("cosine", "cosine_without_residual", "max_abs_err", "rel_l2_err"):
        if not any(key in r for r in rows):
            continue
        vals = [r.get(key) for r in rows]
        out[key] = None if any(v is None or not math.isfinite(v) for v in vals) else (min if key.startswith("cosine") else max)(vals)
    return out


def check_output(cell, name, out):
    ref = cell["ref32"] if name == "fp16_baseline" else cell["ref16"]
    return compare(ref, out, cell["d"]["x"])


def pre_timing_gate(ctx, cells_by_suite, seed, M, w, p38, p38_neg, deq):
    failures, checks, negative = [], {}, []
    for suite in SUITES:
        cell = cells_by_suite[suite][M]
        checks[suite] = {}
        e37_out = e38_out = None
        for name, arm in cell["arms"].items():
            arm.poison()
            out = arm.run().clone()
            if name == "fp16_baseline":
                cell["ref16"] = out
            checks[suite][name] = m = check_output(cell, name, out)
            failures += gate_failures(m, suite, name, f"pre-timing seed {seed} {suite} M={M} {name}")
            if name == "e37_fused":
                e37_out = out
            elif name == "e38_fused":
                e38_out = out
        direct = compare(e37_out, e38_out)
        checks[suite]["e38_vs_e37_direct"] = direct
        failures += limit_failures(direct, E38_VS_E37_DIRECT_GATE, f"pre-timing seed {seed} {suite} M={M} e38 vs e37 direct")

    # Component-level exact W4A16 + RMSNorm numerical equivalence (cosine >= 0.9999 vs unfused FP32 reference!)
    c32 = cells_by_suite["layer_32k"][M]
    e38 = c32["arms"]["e38_fused"]
    e38.poison()
    e38_layer_out = e38.run().clone()
    torch.cuda.synchronize()
    attn_rot = e38.attn.clone()
    deq_ref = w4_dequant_component_ref(deq, c32["d"]["x"], attn_rot, ctx["had"])

    # Standalone RMSNorm check + E38 fused stage-by-stage exact equivalence check
    x_norm_got = torch.empty_like(c32["d"]["x"])
    ctx["lib"].rmsnorm_standalone_launch(c32["d"]["x"].data_ptr(), w["gamma1"].data_ptr(), x_norm_got.data_ptr(), M, RMS_EPS, ctx["stream"])
    torch.cuda.synchronize()
    comp = {
        "standalone_rmsnorm_vs_fp32": compare(deq_ref["x_norm1"], x_norm_got),
        "e38_fused_rmsnorm_qkv_vs_fp32_w4": compare(deq_ref["qkv"], e38.qkv),
        "e38_fwht128_q_rot_vs_hadamard": compare(deq_ref["q_rot"], e38.q_rot),
        "e38_proj_res_rmssq_vs_fp32_w4": compare(deq_ref["h"], e38.h),
        "e38_fused_rmsnorm_swiglu_vs_fp32_w4": compare(deq_ref["act"], e38.act),
        "e38_down_proj_res_vs_fp32_w4": compare(deq_ref["final"], e38_layer_out),
    }
    checks["component_equivalence"] = comp
    for cname, cm in comp.items():
        if cname.startswith("standalone_rmsnorm"):
            lim = RMSNORM_GATE
        elif cname.startswith("e38_fwht128"):
            lim = FWHT_GATE
        else:
            lim = COMPONENT_W4_GATE
        failures += limit_failures(cm, lim, f"pre-timing seed {seed} M={M} component {cname}")

    # 5 Negative controls per (seed, M) -> 75 negative controls total (>= 60 required!)
    d32, d64 = c32["d"], cells_by_suite["layer_64k"][M]["d"]
    bad_unfold_32 = E38Arm(ctx, M, p38_neg["o_unfolded"], w, d32)
    bad_unfold_32.poison()
    out_unfold_32 = bad_unfold_32.run().clone()

    bad_unfold_64 = E38Arm(ctx, M, p38_neg["o_unfolded"], w, d64)
    bad_unfold_64.poison()
    out_unfold_64 = bad_unfold_64.run().clone()

    bad_g1 = E38Arm(ctx, M, p38_neg["neg_g1"], w, d32)
    bad_g1.poison()
    out_bad_g1 = bad_g1.run().clone()

    bad_g2 = E38Arm(ctx, M, p38_neg["bad_g2"], w, d32)
    bad_g2.poison()
    out_bad_g2 = bad_g2.run().clone()

    bad_eps = E38Arm(ctx, M, p38, w, d32, eps=50.0)
    bad_eps.poison()
    out_bad_eps = bad_eps.run().clone()

    neg_cases = [
        ("32k layer with W_o not folded by (I x H)", compare(c32["ref16"], out_unfold_32, d32["x"]), GATES["layer_32k", "quant"]),
        ("64k layer with W_o not folded by (I x H)", compare(cells_by_suite["layer_64k"][M]["ref16"], out_unfold_64, d64["x"]), GATES["layer_64k", "quant"]),
        ("32k layer with negated pre-attn RMSNorm gamma1", compare(c32["ref16"], out_bad_g1, d32["x"]), GATES["layer_32k", "quant"]),
        ("32k layer with 3.5x mis-scaled post-attn RMSNorm gamma2", compare(c32["ref16"], out_bad_g2, d32["x"]), GATES["layer_32k", "quant"]),
        ("32k layer with broken RMSNorm eps=50.0 (proves online inv_rms active)", compare(c32["ref16"], out_bad_eps, d32["x"]), GATES["layer_32k", "quant"]),
    ]
    for what, m, lim in neg_cases:
        negative.append({"seed": seed, "M": M, "control": what, "metrics": m, "rejected": bool(limit_failures(m, lim, ""))})

    return {"checks": checks, "negative_controls": negative, "failures": failures}


def positive_controls(ctx):
    had, eye = ctx["had"], torch.eye(HEAD_DIM, device="cuda", dtype=torch.float16)
    rows = torch.randn(4096, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.1
    q, s = quantize_rows(rows)

    p_i8 = torch.full((2, 1024), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e36_unpack_probe_launch(p_i8.data_ptr(), ctx["stream"])
    want_i8 = torch.arange(256, device="cuda").to(torch.uint8).view(torch.int8).to(torch.float16).repeat_interleave(4)

    p_w4 = torch.full((2, 128), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e37_unpack_probe_launch(p_w4.data_ptr(), ctx["stream"])
    want_w4 = (torch.arange(16, device="cuda", dtype=torch.float16) - 8.0).repeat_interleave(8)

    # E38 1-warp-per-CTA FWHT128 positive control
    qkv_test = torch.randn(2, N_QKV, device="cuda", dtype=torch.float16) * 0.2
    q_rot = torch.empty((2, H_Q, HEAD_DIM), device="cuda", dtype=torch.float16)
    kv_q = torch.empty((2 * 2 * H_KV, HEAD_DIM), device="cuda", dtype=torch.int8)
    kv_s = torch.empty((2 * 2 * H_KV,), device="cuda", dtype=torch.float16)
    ctx["lib"].e38_fwht_launch(qkv_test.data_ptr(), q_rot.data_ptr(), kv_q.data_ptr(), kv_s.data_ptr(), 2, ctx["stream"])

    # Standalone CUDA RMSNorm positive control across M=16
    x_rms = torch.randn(16, D_MODEL, device="cuda", dtype=torch.float16) * 1.5
    g_rms = (1.0 + 0.2 * torch.randn(D_MODEL, device="cuda", dtype=torch.float32)).clamp(0.5, 1.5).half().contiguous()
    y_rms = torch.empty_like(x_rms)
    ctx["lib"].rmsnorm_standalone_launch(x_rms.data_ptr(), g_rms.data_ptr(), y_rms.data_ptr(), 16, RMS_EPS, ctx["stream"])
    torch.cuda.synchronize()

    q_ref = (qkv_test[:, :D_MODEL].float().view(-1, HEAD_DIM) @ had).view(2, H_Q, HEAD_DIM)
    kv_ref = qkv_test[:, D_MODEL:].float().view(-1, HEAD_DIM) @ had
    kv_rec = kv_q.float() * kv_s.float().unsqueeze(-1)
    y_rms_ref = rms_norm_ref(x_rms.float(), g_rms.float(), RMS_EPS)

    out = {
        "hadamard_squared_is_identity_max_abs_err": float((had @ had - eye.float()).abs().max()),
        "int8_kv_roundtrip": compare(rows, (q.float() * s.float().unsqueeze(-1)) @ had),
        "e36_int8_unpack_exact": int((p_i8[0] == want_i8).sum()),
        "e36_int8_unpack_wrong_bias_exact": int((p_i8[1] == want_i8).sum()),
        "e37_w4_lop3_unpack_exact": int((p_w4[0] == want_w4).sum()),
        "e37_w4_lop3_unpack_wrong_bias_exact": int((p_w4[1] == want_w4).sum()),
        "e38_cuda_fwht128_1warp_q_rot": compare(q_ref, q_rot),
        "e38_cuda_fwht128_1warp_kv_int8": compare(kv_ref, kv_rec),
        "cuda_rmsnorm_standalone_m16": compare(y_rms_ref, y_rms),
    }
    out["pass"] = (
        out["hadamard_squared_is_identity_max_abs_err"] < 1e-5
        and out["int8_kv_roundtrip"]["cosine"] >= 0.9999
        and out["e36_int8_unpack_exact"] == 1024
        and out["e36_int8_unpack_wrong_bias_exact"] == 0
        and out["e37_w4_lop3_unpack_exact"] == 128
        and out["e37_w4_lop3_unpack_wrong_bias_exact"] == 0
        and out["e38_cuda_fwht128_1warp_q_rot"]["cosine"] >= 0.99999
        and out["e38_cuda_fwht128_1warp_kv_int8"]["cosine"] >= 0.9999
        and out["cuda_rmsnorm_standalone_m16"]["cosine"] >= 0.99999
    )
    if not out["pass"]:
        raise RuntimeError(f"positive control failed: {out}")
    return out


# =============================== Measurement ===============================


def warm_up(fn):
    t0, n = time.perf_counter(), 0
    while n < WARMUP_MIN_ITERS or time.perf_counter() - t0 < WARMUP_S:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        n += 4
    t1 = time.perf_counter_ns()
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t1) / 1e6 / 8.0


def burn_in(ctx, fn):
    meter, t0 = ctx["meter"], time.perf_counter()
    trace = [(0.0, meter.temp_c())]
    steady = False
    while True:
        warm_up(fn)
        now = time.perf_counter() - t0
        trace.append((now, meter.temp_c()))
        recent = [c for t, c in trace if t >= now - BURN_IN_STEADY_S]
        steady = now >= max(BURN_IN_MIN_S, BURN_IN_STEADY_S) and max(recent) - min(recent) <= 1
        if steady or now >= BURN_IN_MAX_S:
            break
    return {"seconds": trace[-1][0], "temp_c_start": trace[0][1], "temp_c_end": trace[-1][1], "reached_steady_temperature": steady}


def timed_block(ctx, arm):
    meter, events, fn = ctx["meter"], ctx["events"], arm.run
    arm.poison()
    est_ms = warm_up(fn)
    iters = min(MAX_TIMED_ITERS, max(MIN_TIMED_ITERS, math.ceil(BLOCK_WINDOW_S * 1000.0 / max(est_ms, 0.05))))
    ctx["l2_flush"].add_(1.0)
    torch.cuda.synchronize()
    temp_start = meter.temp_c()
    out = None
    meter.start()
    try:
        e0 = meter.energy_mj() if meter.use_counter else 0.0
        t0_ns = time.perf_counter_ns()
        events[0].record()
        for i in range(iters):
            out = fn()
            events[i + 1].record()
        torch.cuda.synchronize()
        t1_ns = time.perf_counter_ns()
        e1 = meter.energy_mj() if meter.use_counter else 0.0
    finally:
        samples = meter.stop()
    temp_end = meter.temp_c()
    t0, t1 = t0_ns * 1e-9, t1_ns * 1e-9
    watts, method = average_power(samples, t0, t1, e1 - e0, meter.use_counter)
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    seen = [s["throttle"] for s in inside if s["throttle"] is not None]
    bits = 0
    for b in seen:
        bits |= b
    wall_ms = (t1_ns - t0_ns) / 1e6 / iters
    event_ms = events[0].elapsed_time(events[iters]) / iters
    mhz = statistics.fmean(s["mhz"] for s in inside)
    return {
        "iters": iters,
        "wall_ms": wall_ms,
        "event_ms": event_ms,
        "wall_vs_event_gap_pct": 100.0 * abs(wall_ms - event_ms) / event_ms,
        "iter_ms": [events[i].elapsed_time(events[i + 1]) for i in range(iters)],
        "mj_per_iteration": watts * wall_ms,
        "raw_counter_mj_per_iteration": (e1 - e0) / iters if meter.use_counter else None,
        "avg_power_w": watts,
        "energy_method": method,
        "sm_clock_mhz": mhz,
        "sm_clock_mhz_min": min(s["mhz"] for s in inside),
        "sm_clock_mhz_max": max(s["mhz"] for s in inside),
        "temp_c_start": temp_start,
        "temp_c_end": temp_end,
        "throttle_bits": hex(bits) if seen else None,
        "throttle_reasons": throttle_names(bits) if seen else ["COULD_NOT_LOOK"],
        "power_cap_sample_fraction": sum(bool(b & 0x4) for b in seen) / len(seen) if seen else None,
        "thermal_sample_fraction": sum(bool(b & THERMAL_MASK) for b in seen) / len(seen) if seen else None,
        "out": out.clone(),
    }


def timed_block_with_retry(ctx, arm, attempts=3):
    for discarded in range(attempts):
        try:
            return {**timed_block(ctx, arm), "discarded_attempts": discarded}
        except MeasurementInvalid as exc:
            log(f"block discarded ({exc}); attempt {discarded + 1} of {attempts}")
    raise RuntimeError(f"no usable telemetry in {attempts} attempts")


def spread(values):
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": mean, "median": statistics.median(values), "std": std,
        "cv_pct": 100.0 * std / mean if mean else None, "min": min(values), "max": max(values),
    }


def trial_record(blocks, suite, arm, M, seed, checks):
    iters = sum(b["iters"] for b in blocks)

    def weighted(key):
        return sum(b[key] * b["iters"] for b in blocks) / iters

    wall, event, mj = weighted("wall_ms"), weighted("event_ms"), weighted("mj_per_iteration")
    clk = sum(b["sm_clock_mhz"] * b["wall_ms"] * b["iters"] for b in blocks) / (wall * iters)
    raw = [b["raw_counter_mj_per_iteration"] for b in blocks]
    bits = [b["throttle_bits"] for b in blocks]
    any_bits = None if None in bits else int(bits[0], 16) | int(bits[1], 16)
    gap_pct = 100.0 * abs(wall - event) / event
    return {
        "seed": seed,
        "wall_ms": wall,
        "event_ms": event,
        "mj_per_tok_32L": mj * N_LAYERS / M,
        "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz": wall * clk / REF_CLOCK_MHZ,
        "timed_iters": iters,
        "wall_vs_event_gap_pct": gap_pct,
        "wall_vs_event_within_2pct": gap_pct <= MAX_WALL_VS_EVENT_GAP_PCT,
        "per_iteration_event_ms": spread([v for b in blocks for v in b["iter_ms"]]),
        "tok_s_32L": M / (N_LAYERS * wall / 1000.0),
        "mj_per_tok_32L_raw_counter_delta": None if None in raw else sum(r * b["iters"] for r, b in zip(raw, blocks, strict=True)) / iters * N_LAYERS / M,
        "avg_power_w": mj / wall,
        "sm_clock_mhz": clk,
        "effective_memory_gb_s": logical_bytes(suite, arm) / 1e9 / (wall / 1000.0),
        "temp_c_start": blocks[0]["temp_c_start"],
        "temp_c_end": blocks[-1]["temp_c_end"],
        "temp_c_max": max(max(b["temp_c_start"], b["temp_c_end"]) for b in blocks),
        "throttle_bits": None if any_bits is None else hex(any_bits),
        "throttle_reasons": ["COULD_NOT_LOOK"] if any_bits is None else throttle_names(any_bits),
        "power_capped": None if any_bits is None else bool(any_bits & 0x4),
        "thermally_throttled": None if any_bits is None else bool(any_bits & THERMAL_MASK),
        "energy_methods": sorted({b["energy_method"] for b in blocks}),
        "correctness": worst_metrics(checks),
        "blocks": [{k: v for k, v in b.items() if k != "iter_ms"} for b in blocks],
    }


def run_seed(ctx, seed, cells_by_suite, raw):
    """90 randomized paired forward/reverse interleaved blocks per seed (50 for 32K + 40 for 64K)."""
    rng = random.Random(f"e38-{seed}")
    groups = [(suite, M) for suite in SUITES for M in M_LIST]
    rng.shuffle(groups)
    schedule = []
    for suite, M in groups:
        order = list(SUITE_ARMS[suite])
        rng.shuffle(order)
        schedule += [(suite, M, name) for name in order]
    schedule += schedule[::-1]

    blocks, checks = {}, {}
    group_buf = []
    for i, key in enumerate(schedule):
        suite, M, name = key
        _progress["stage"] = f"seed {seed} block {i + 1}/{len(schedule)} {suite} M={M} {name}"
        b = timed_block_with_retry(ctx, cells_by_suite[suite][M]["arms"][name])
        checks.setdefault(key, []).append(check_output(cells_by_suite[suite][M], name, b.pop("out")))
        blocks.setdefault(key, []).append(b)
        group_buf.append((key, b))
        if len(group_buf) == len(SUITE_ARMS[suite]):
            text = "  ".join(f"{k[2]}={blk['wall_ms']:.3f}ms" for k, blk in group_buf)
            log(f"seed {seed} {i + 1}/{len(schedule)} {suite} M={M}: {text} | {b['temp_c_end']}C {b['sm_clock_mhz']:.0f}MHz")
            group_buf.clear()

    for suite in SUITES:
        for M in M_LIST:
            arms = {n: trial_record(blocks[suite, M, n], suite, n, M, seed, checks[suite, M, n]) for n in SUITE_ARMS[suite]}
            raw[suite].setdefault(M, []).append({"seed": seed, "arms": arms})
    return [f"{suite} M={M} {name}" for suite, M, name in schedule]


# =============================== Summary, Bootstrap, Scaling, and Verdict ===============================

HEADLINE = ("wall_ms", "event_ms")
METRICS = (*HEADLINE, "mj_per_tok_32L")
SECONDARY = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"

VERDICT_RULE = (
    "Fixed before measurement. 1) Fail-closed gates: zero register spills across all compiled kernels "
    "(ptxas stack=0, spill_store=0, spill_load=0 and runtime local_bytes == 0), all positive controls pass, "
    "all E38 component equivalence checks (cosine >= 0.9999 vs unfused FP32 W4-dequant ref) and E38 vs E37 "
    "direct checks (cosine >= 0.995) pass across all 3 seeds x 5 M x 2 suites, all arm accuracy gates pass "
    "across all 270 blocks, all >= 60 (75) negative controls are rejected, and abs(wall_ms - event_ms)/event_ms <= 2% "
    "on every trial. Any violation -> E38_REJECTED_FAIL_CLOSED. "
    "2) Performance cells vs rivals: paired 95% bootstrap LCB > 1.0x (10,000 deterministic resamples over the "
    "6 paired forward/reverse blocks), paired geomean >= 1 + noise_margin, and all 3 seeds > 1.0x -> E38_WIN; "
    "bootstrap 97.5% UCB < 1.0x, geomean <= 1/(1 + noise_margin), and all 3 seeds < 1.0x -> E38_LOSS; else TIE. "
    "Headline verdict focuses honestly on E38 vs E37 champion on {wall_ms, event_ms}: "
    "E38_BEATS_E37: zero E38_LOSS vs e37_fused, E38_WIN on all 5 M in layer_32k (both wall_ms and event_ms) "
    "and >= 3/5 M in layer_64k, plus E38_WIN on every cell vs E36 and FP16 rivals. "
    "E38_PARTIAL_OR_PARITY: E38 beats E36/FP16 rivals and has >= 0 net wins or ties vs e37_fused without majority loss. "
    "E37_REMAINS_CHAMPION: otherwise (majority loss or zero wins with losses vs e37_fused). "
    "Clock-adjusted ms is secondary and never enters the headline verdict."
)


def bootstrap_geomean_ci(ratios, seed_key, n_boot=BOOTSTRAP_SAMPLES):
    rng = random.Random(f"e38-boot-{seed_key}")
    n = len(ratios)
    logs = [math.log(r) for r in ratios]
    means = sorted(sum(logs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lcb95 = math.exp(means[int(0.05 * n_boot)])
    lo95 = math.exp(means[int(0.025 * n_boot)])
    hi95 = math.exp(means[min(n_boot - 1, int(0.975 * n_boot))])
    return lcb95, [lo95, hi95]


def paired(trials, rival, metric, tag=""):
    """Per-seed and per-block cost(rival) / cost(e38_fused); > 1.0 means E38 is better."""
    ratios = [t["arms"][rival][metric] / t["arms"]["e38_fused"][metric] for t in trials]
    logs = [math.log(r) for r in ratios]
    mean = statistics.fmean(logs)
    half = T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs)) if len(logs) == 3 else None

    bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    block_ratios = []
    for t in trials:
        rb = t["arms"][rival]["blocks"]
        eb = t["arms"]["e38_fused"]["blocks"]
        if bkey in rb[0] and bkey in eb[0]:
            for a, b in zip(rb, eb, strict=True):
                block_ratios.append(a[bkey] / b[bkey])
    boot_src = block_ratios if len(block_ratios) >= 2 else ratios
    lcb95, bci95 = bootstrap_geomean_ci(boot_src, f"{tag}-{rival}-{metric}")
    return {
        "per_seed": ratios,
        "per_block": block_ratios if block_ratios else None,
        "geomean": math.exp(mean),
        "min": min(ratios),
        "max": max(ratios),
        "student_t_ci95": None if half is None else [math.exp(mean - half), math.exp(mean + half)],
        "bootstrap_lcb95": lcb95,
        "bootstrap_ci95": bci95,
    }


def noise_margin(trials, rival, metric):
    key = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    worst = MIN_NOISE_MARGIN
    for t in trials:
        for name in (rival, "e38_fused"):
            a, b = (blk[key] for blk in t["arms"][name]["blocks"])
            worst = max(worst, a / b - 1.0, b / a - 1.0)
    return worst


def classify(p, margin):
    if p["bootstrap_lcb95"] > 1.0 and p["geomean"] >= 1.0 + margin and p["min"] > 1.0:
        return "E38_WIN"
    if p["bootstrap_ci95"][1] < 1.0 and p["geomean"] <= 1.0 / (1.0 + margin) and p["max"] < 1.0:
        return "E38_LOSS"
    return "TIE"


def summarize(raw):
    summary, cells = {}, []
    for suite in SUITES:
        summary[suite] = {}
        for M, trials in raw[suite].items():
            row = {"arms": {}, "e38_vs": {}}
            for name in SUITE_ARMS[suite]:
                ts = [t["arms"][name] for t in trials]
                max_gap = max(t["wall_vs_event_gap_pct"] for t in ts)
                row["arms"][name] = {
                    "n_seeds": len(ts),
                    "wall_ms": spread([t["wall_ms"] for t in ts]),
                    "event_ms": spread([t["event_ms"] for t in ts]),
                    "max_wall_vs_event_gap_pct": max_gap,
                    "wall_vs_event_within_2pct": max_gap <= MAX_WALL_VS_EVENT_GAP_PCT,
                    "mj_per_tok_32L": spread([t["mj_per_tok_32L"] for t in ts]),
                    SECONDARY: spread([t[SECONDARY] for t in ts]),
                    "tok_s_32L": statistics.fmean(t["tok_s_32L"] for t in ts),
                    "avg_power_w": statistics.fmean(t["avg_power_w"] for t in ts),
                    "sm_clock_mhz_per_seed": [t["sm_clock_mhz"] for t in ts],
                    "effective_memory_gb_s": statistics.fmean(t["effective_memory_gb_s"] for t in ts),
                    "pct_of_t4_peak_bandwidth": 100.0 * statistics.fmean(t["effective_memory_gb_s"] for t in ts) / T4_PEAK_GB_S,
                    "temp_c_max": max(t["temp_c_max"] for t in ts),
                    "seeds_power_capped": sum(bool(t["power_capped"]) for t in ts),
                    "seeds_thermally_throttled": sum(bool(t["thermally_throttled"]) for t in ts),
                    "worst": worst_metrics([t["correctness"] for t in ts]),
                }
            for rival in SUITE_RIVALS[suite]:
                row["e38_vs"][rival] = out = {SECONDARY: paired(trials, rival, SECONDARY, f"{suite}-M{M}")}
                for metric in METRICS:
                    p = paired(trials, rival, metric, f"{suite}-M{M}")
                    margin = noise_margin(trials, rival, metric)
                    out[metric] = {**p, "noise_margin": margin, "call": classify(p, margin)}
                    cells.append((suite, M, rival, metric, out[metric]["call"]))
            summary[suite][M] = row
    return summary, cells


def scaling_64k_vs_32k(summary):
    out = {}
    for M in M_LIST:
        row = {}
        for arm in SUITE_ARMS["layer_64k"]:
            a32 = summary["layer_32k"][M]["arms"][arm]
            a64 = summary["layer_64k"][M]["arms"][arm]
            row[arm] = {
                "wall_ms_64k_over_32k": a64["wall_ms"]["mean"] / a32["wall_ms"]["mean"],
                "event_ms_64k_over_32k": a64["event_ms"]["mean"] / a32["event_ms"]["mean"],
                "mj_per_tok_64k_over_32k": a64["mj_per_tok_32L"]["mean"] / a32["mj_per_tok_32L"]["mean"],
                "clock_adj_ms_64k_over_32k": a64[SECONDARY]["mean"] / a32[SECONDARY]["mean"],
                "tok_s_retention_64k_over_32k": a64["tok_s_32L"] / a32["tok_s_32L"],
            }
        out[M] = row
    return out


def correctness_failures(summary, negative_controls, spill_bytes=0, earlier=()):
    out = list(earlier)
    if spill_bytes != 0:
        out.append(f"register spills detected: {spill_bytes} bytes")
    for suite in SUITES:
        for M in M_LIST:
            for name in SUITE_ARMS[suite]:
                label = f"{suite} M={M} {name}"
                arm = summary.get(suite, {}).get(M, {}).get("arms", {}).get(name)
                if arm is None or arm.get("n_seeds") != len(SEEDS):
                    out.append(f"{label}: missing or incomplete")
                    continue
                out += gate_failures(arm.get("worst", {}), suite, name, label)
                gap = arm.get("max_wall_vs_event_gap_pct")
                if gap is None or not math.isfinite(gap) or gap > MAX_WALL_VS_EVENT_GAP_PCT:
                    out.append(f"{label}: wall_vs_event_gap_pct={gap} > {MAX_WALL_VS_EVENT_GAP_PCT}%")
    if len(negative_controls) < 60:
        out.append(f"insufficient negative controls: {len(negative_controls)} < 60")
    out += [f"negative control not rejected: seed {c['seed']} M={c['M']} {c['control']}" for c in negative_controls if c["rejected"] is not True]
    return out


def decide(summary, cells, negative_controls, spill_bytes=0, earlier=()):
    failures = correctness_failures(summary, negative_controls, spill_bytes, earlier)
    expected = sum(len(SUITE_RIVALS[s]) for s in SUITES) * len(M_LIST) * len(METRICS)
    e37_lat = [c for c in cells if c[2] == "e37_fused" and c[3] in HEADLINE]
    e37_32k = [c for c in e37_lat if c[0] == "layer_32k"]
    e37_64k = [c for c in e37_lat if c[0] == "layer_64k"]
    other_rivals = [c for c in cells if c[2] != "e37_fused"]

    w32 = sum(c[-1] == "E38_WIN" for c in e37_32k)
    l32 = sum(c[-1] == "E38_LOSS" for c in e37_32k)
    w64 = sum(c[-1] == "E38_WIN" for c in e37_64k)
    l64 = sum(c[-1] == "E38_LOSS" for c in e37_64k)
    tot_w = w32 + w64
    tot_l = l32 + l64
    other_all_win = all(c[-1] == "E38_WIN" for c in other_rivals)

    reasons = [
        f"vs e37_fused latency: 32k={w32}/{len(e37_32k)} win ({l32} loss), 64k={w64}/{len(e37_64k)} win ({l64} loss)",
        f"vs E36/FP16 rivals: {sum(c[-1] == 'E38_WIN' for c in other_rivals)}/{len(other_rivals)} win",
    ]
    reasons += [f"{call}: {s} M={M} vs {rv} {mt}" for s, M, rv, mt, call in cells if call != "E38_WIN"]

    if failures:
        return "E38_REJECTED_FAIL_CLOSED", ["FAIL-CLOSED on gate", *failures], failures
    if len(cells) != expected:
        return "E38_REJECTED_FAIL_CLOSED", ["performance cells missing", *reasons], ["performance cells missing"]
    if tot_l == 0 and w32 == len(e37_32k) and w64 >= 6 and other_all_win:
        return "E38_BEATS_E37", reasons, []
    if other_all_win and tot_l == 0 and tot_w >= 0:
        return "E38_PARTIAL_OR_PARITY", reasons, []
    if other_all_win and tot_w > tot_l:
        return "E38_PARTIAL_OR_PARITY", reasons, []
    return "E37_REMAINS_CHAMPION", reasons, []


# =============================== CPU Self-Test (Offline Proofs) ===============================


def _half(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def prove_w4_lop3_unpack():
    def replay(w, bias0, add1):
        r0 = (w & 0x000F000F) | 0x64006400
        r1 = (w & 0x00F000F0) | 0x64006400
        w8 = w >> 8
        r2 = (w8 & 0x000F000F) | 0x64006400
        r3 = (w8 & 0x00F000F0) | 0x64006400
        out = []
        for idx, r in enumerate((r0, r1, r2, r3)):
            lo = _half(r & 0xFFFF)
            hi = _half((r >> 16) & 0xFFFF)
            if idx in (0, 2):
                out.append((lo - _half(bias0), hi - _half(bias0)))
            else:
                out.append((lo * _half(0x2C00) + _half(add1), hi * _half(0x2C00) + _half(add1)))
        return out

    good, bad = 0, 0
    for val in range(16):
        for pos in range(8):
            noise = (val * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
            shift = pos * 4
            w = (noise & ~(0xF << shift) & 0xFFFFFFFF) | (val << shift)
            step, hi = pos & 3, pos >> 2
            good += replay(w, 0x6408, 0xD480)[step][hi] == float(val - 8)
            bad += replay(w, 0x6409, 0xD490)[step][hi] == float(val - 8)
    return {"exact": good, "wrong_bias_exact": bad, "cases": 128, "pass": good == 128 and bad == 0}


def prove_int8_unpack():
    def byte_perm(x, y, s):
        v = (y << 32) | x
        return sum(((v >> (8 * ((s >> (4 * i)) & 7))) & 0xFF) << (8 * i) for i in range(4))

    hits = {0x6480: 0, 0x6481: 0}
    for bias in hits:
        for value in range(256):
            for pos in range(4):
                noise = (value * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
                w = (noise & ~(0xFF << (8 * pos)) & 0xFFFFFFFF) | (value << (8 * pos))
                u = w ^ 0x80808080
                pair = byte_perm(u, 0x64, 0x4140 if pos < 2 else 0x4342)
                got = _half((pair >> (16 * (pos & 1))) & 0xFFFF) - _half(bias)
                hits[bias] += got == (value - 256 if value > 127 else value)
    return {"exact": hits[0x6480], "wrong_bias_exact": hits[0x6481], "cases": 1024, "pass": hits[0x6480] == 1024 and hits[0x6481] == 0}


def prove_swizzle():
    def phys(r, c):
        return c ^ (c >> 3) ^ (r & 7)

    passes = []
    for tid0 in range(0, 128, 8):
        for it in range(2):
            passes.append(("E38 sX STS.128", [(it * 8 + (t >> 4), t & 15) for t in range(tid0, tid0 + 8)]))
    for lane0 in range(0, 32, 8):
        lanes = range(lane0, lane0 + 8)
        for k in range(0, 16, 2):
            passes.append(("E38 sX ldmatrix.x4", [(x & 15, k + (x >> 4)) for x in lanes]))
    bad = 0
    for _kind, cells in passes:
        groups = [((r * 256 + phys(r, c) * 16) >> 4) & 7 for r, c in cells]
        if len(set(groups)) != 8:
            bad += 1
    same = all(
        (r * 256 + ((h ^ (r & 7)) * 16)) ^ ((c0 ^ (c0 >> 3)) * 16) == r * 256 + phys(r, c0 + h) * 16
        for r in range(16) for c0 in range(0, 16, 2) for h in range(2)
    )
    return {"passes_checked": len(passes), "passes_with_conflict": bad, "ldmatrix_addr_exact": same, "pass": bad == 0 and same}


def prove_fwht128_warp():
    rng = random.Random(38)
    x = [rng.uniform(-1.0, 1.0) for _ in range(128)]
    lanes = [[x[4 * l + i] for i in range(4)] for l in range(32)]
    for l in range(32):
        v0, v1, v2, v3 = lanes[l]
        a0, a1, a2, a3 = v0 + v1, v0 - v1, v2 + v3, v2 - v3
        lanes[l] = [a0 + a2, a1 + a3, a0 - a2, a1 - a3]
    for bit in (1, 2, 4, 8, 16):
        nxt = [[0.0] * 4 for _ in range(32)]
        for l in range(32):
            p = lanes[l ^ bit]
            hi = (l & bit) != 0
            for i in range(4):
                nxt[l][i] = (p[i] - lanes[l][i]) if hi else (lanes[l][i] + p[i])
        lanes = nxt
    inv = 1.0 / math.sqrt(128.0)
    got = [lanes[l][i] * inv for l in range(32) for i in range(4)]
    ref = [sum((-1.0 if (i & j).bit_count() & 1 else 1.0) * x[j] for j in range(128)) * inv for i in range(128)]
    err = max(abs(a - b) for a, b in zip(got, ref, strict=True))
    return {"max_abs_err": err, "pass": err < 1e-12}


def prove_rmsnorm_warp_split():
    """Verify E38's 4-warp x 32-lane CTA sum_sq reduction AND O_proj warp-reduce sum_sq math."""
    rng = random.Random(3800)
    x = [rng.uniform(-2.0, 2.0) for _ in range(D_MODEL)]
    gamma = [rng.uniform(0.5, 1.5) for _ in range(D_MODEL)]
    # 1) Simulate simt_rmsnorm_qkv 4-warp reduction over 512 chunks of 8 elements
    warp_sums = [0.0] * 4
    for tid in range(128):
        sq = 0.0
        for i in range(tid, 512, 128):
            for k in range(8):
                v = x[i * 8 + k]
                sq += v * v
        warp_sums[tid >> 5] += sq
    inv_cta = 1.0 / math.sqrt(sum(warp_sums) / D_MODEL + RMS_EPS)
    # 2) Simulate simt_proj_res_rmssq 512-warp atomic reduction (8 elements/warp)
    atom_sum = sum(sum(x[nt * 8 + g] ** 2 for g in range(8)) for nt in range(D_MODEL // 8))
    inv_atom = 1.0 / math.sqrt(atom_sum / D_MODEL + RMS_EPS)
    # 3) Reference RMSNorm
    inv_ref = 1.0 / math.sqrt(sum(v * v for v in x) / D_MODEL + RMS_EPS)
    y_ref = [x[i] * inv_ref * gamma[i] for i in range(D_MODEL)]
    y_cta = [x[i] * inv_cta * gamma[i] for i in range(D_MODEL)]
    y_atom = [x[i] * inv_atom * gamma[i] for i in range(D_MODEL)]
    err_cta = max(abs(a - b) for a, b in zip(y_ref, y_cta, strict=True))
    err_atom = max(abs(a - b) for a, b in zip(y_ref, y_atom, strict=True))
    return {"err_cta": err_cta, "err_atom": err_atom, "pass": err_cta < 1e-12 and err_atom < 1e-12}


def synthetic_raw(e37_ratio=1.10, other_ratio=2.5, gap_pct=0.05):
    raw = {s: {M: [] for M in M_LIST} for s in SUITES}
    for s, M, seed in itertools.product(SUITES, M_LIST, SEEDS):
        arms = {}
        for name in SUITE_ARMS[s]:
            ms = 1.0 if name == "e38_fused" else (e37_ratio if name == "e37_fused" else other_ratio)
            corr = {"cosine": 0.99998, "cosine_without_residual": 0.99998, "max_abs_err": 0.001, "rel_l2_err": 0.001}
            arms[name] = {
                "wall_ms": ms, "event_ms": ms, "wall_vs_event_gap_pct": gap_pct,
                "mj_per_tok_32L": 100.0 * ms, SECONDARY: ms, "tok_s_32L": 1.0,
                "avg_power_w": 65.0, "sm_clock_mhz": 1100.0, "effective_memory_gb_s": 200.0,
                "temp_c_max": 70, "power_capped": True, "thermally_throttled": False,
                "correctness": corr,
                "blocks": [{"wall_ms": ms, "event_ms": ms, "mj_per_iteration": ms}] * 2,
            }
        raw[s][M].append({"seed": seed, "arms": arms})
    return raw


def prove_decide():
    neg = [{"seed": s, "M": M, "control": f"syn-{i}", "rejected": True} for s in SEEDS for M in M_LIST for i in range(5)]
    rej = "E38_REJECTED_FAIL_CLOSED"

    def verdict(raw, controls=neg, spills=0, earlier=()):
        s, c = summarize(raw)
        return decide(s, c, controls, spills, earlier)[0]

    out = {
        "clean_beats_e37": verdict(synthetic_raw(1.10)),
        "clean_parity": verdict(synthetic_raw(1.005)),
        "clean_e37_champ": verdict(synthetic_raw(0.90)),
        "spills_rejected": verdict(synthetic_raw(1.10), spills=8),
        "gap_gt_2pct_rejected": verdict(synthetic_raw(1.10, gap_pct=2.5)),
        "neg_lt_60_rejected": verdict(synthetic_raw(1.10), neg[:50]),
        "neg_accepted_rejected": verdict(synthetic_raw(1.10), [*neg[:-1], {**neg[-1], "rejected": False}]),
        "earlier_failure_rejected": verdict(synthetic_raw(1.10), earlier=["component cosine failed"]),
    }
    raw_bad = synthetic_raw(1.10)
    raw_bad["layer_64k"][8][1]["arms"]["e38_fused"]["correctness"]["cosine"] = 0.5
    out["bad_cosine_rejected"] = verdict(raw_bad)
    out["pass"] = (
        out["clean_beats_e37"] == "E38_BEATS_E37"
        and out["clean_parity"] == "E38_PARTIAL_OR_PARITY"
        and out["clean_e37_champ"] == "E37_REMAINS_CHAMPION"
        and all(
            out[k] == rej
            for k in (
                "spills_rejected",
                "gap_gt_2pct_rejected",
                "neg_lt_60_rejected",
                "neg_accepted_rejected",
                "earlier_failure_rejected",
                "bad_cosine_rejected",
            )
        )
    )
    return out


def self_test():
    results = {
        "w4_lop3_unpack": prove_w4_lop3_unpack(),
        "int8_unpack": prove_int8_unpack(),
        "swizzle_bank_conflicts": prove_swizzle(),
        "fwht128_warp_shuffle": prove_fwht128_warp(),
        "rmsnorm_warp_split": prove_rmsnorm_warp_split(),
        "decide_fail_closed": prove_decide(),
    }
    ok = all(r["pass"] for r in results.values())
    print(json.dumps({"self_test": "PASS" if ok else "FAIL", "cuda_source_sha256": cuda_sha256(), **results}, indent=1))
    return 0 if ok else 1


# =============================== Receipt & Main ===============================


def cuda_sha256():
    return hashlib.sha256(CUDA_SRC.encode()).hexdigest()


def script_sha256():
    path = globals().get("__file__")
    if path and os.path.isfile(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest(), "file"
    try:
        cell = get_ipython().history_manager.input_hist_raw[-1]
        body = cell[cell.index(SCRIPT_MARKER) :].rstrip("\n") + "\n"
        return hashlib.sha256(body.encode()).hexdigest(), "notebook_cell_text_after_colab_prelude"
    except (NameError, AttributeError, IndexError, ValueError) as exc:
        return None, f"COULD_NOT_LOOK: {type(exc).__name__}"


def nvcc_version():
    text = subprocess.check_output(["nvcc", "--version"], text=True)
    found = re.search(r"release\s+[\d.]+,\s+(V[\d.]+)", text)
    return found.group(1) if found else text.strip().splitlines()[-1]


def sdpa_backend():
    q = torch.zeros(1, H_KV, 4, HEAD_DIM, device="cuda", dtype=torch.float16)
    kv = torch.zeros(1, H_KV, 64, HEAD_DIM, device="cuda", dtype=torch.float16)
    try:
        code = int(torch._fused_sdp_choice(q, kv, kv))
    except (AttributeError, RuntimeError, TypeError) as exc:
        return f"COULD_NOT_LOOK: {type(exc).__name__}"
    return {0: "math", 1: "flash", 2: "mem_efficient", 3: "overrideable"}.get(code, str(code))


def tidy(v):
    if isinstance(v, dict):
        return {str(k): tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [tidy(x) for x in v]
    if isinstance(v, float):
        return float(f"{v:.6g}") if math.isfinite(v) else None
    return v


def emit(payload):
    payload = tidy(payload)
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    payload["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    text = json.dumps(payload, indent=1, allow_nan=False)
    sys.stdout.write(f"\n===E38_JSON_BEGIN===\n{text}\n===E38_JSON_END===\n")
    sys.stdout.flush()


def run_bench(payload, raw):
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    name, cc = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    if "T4" not in name or cc != (7, 5):
        raise RuntimeError(f"needs a Tesla T4 (SM75), found {name} {cc}")
    meter = NvmlMeter()
    payload["hardware"] = {
        **meter.info(), "compute_capability": list(cc), "cuda_version_torch": torch.version.cuda,
        "torch_version": torch.__version__, "triton_version": triton.__version__, "nvcc_version": nvcc_version(),
        "python_version": platform.python_version(), "sdpa_backend": sdpa_backend(),
    }
    _progress["stage"] = "compiling CUDA kernels"
    log(f"{name}, driver {payload['hardware']['driver_version']}; compiling E38+E37+E36 CUDA kernels")
    lib, build_info = build_so()
    payload["nvcc_build"] = build_info
    torch.zeros(1, device="cuda")
    payload["kernel_facts"] = facts = kernel_facts(lib)
    log(
        f"build ok ({build_info['seconds']}s): stack={build_info['total_stack_bytes']}B, "
        f"spills={build_info['total_spill_bytes']}B, runtime_local_zero={facts['all_kernels_local_bytes_zero']}"
    )
    if not build_info["zero_register_spills"] or not facts["all_kernels_local_bytes_zero"]:
        payload.update(
            status="STOPPED_AT_SPILL_GATE",
            verdict="E38_REJECTED_FAIL_CLOSED",
            verdict_reasons=[f"register spills detected: ptxas={build_info['total_spill_bytes']}B stack={build_info['total_stack_bytes']}B"],
        )
        return
    had = hadamard128()
    ctx = {
        "lib": lib, "meter": meter, "had": had, "stream": torch.cuda.current_stream().cuda_stream,
        "plan": facts["plan"],
        "events": [torch.cuda.Event(enable_timing=True) for _ in range(MAX_TIMED_ITERS + 1)],
        "l2_flush": torch.zeros(8 << 20, device="cuda", dtype=torch.float32),
    }
    payload["positive_controls"] = positive_controls(ctx)
    log(
        f"positive controls pass: W4 LOP3 {payload['positive_controls']['e37_w4_lop3_unpack_exact']}/128, "
        f"RMSNorm cos={payload['positive_controls']['cuda_rmsnorm_standalone_m16']['cosine']:.6f}, "
        f"FWHT1w Q_rot cos={payload['positive_controls']['e38_cuda_fwht128_1warp_q_rot']['cosine']:.6f}"
    )

    negative, failures = payload["negative_controls"], payload["correctness_failures"]
    payload["block_order"] = {}
    for trial, seed in enumerate(SEEDS):
        _progress["stage"] = f"seed {seed}: building weights and 32K/64K inputs"
        torch.manual_seed(seed)
        w, p36, p37, p38, p38_neg, deq = build_weights(had)
        cells_by_suite = {s: {} for s in SUITES}
        for suite in SUITES:
            seq_len = SUITE_SEQ_LEN[suite]
            for M in M_LIST:
                d = build_inputs(M, w, seed, seq_len)
                cells_by_suite[suite][M] = {
                    "d": d,
                    "ref32": fp32_reference(w, d),
                    "ref16": None,
                    "arms": make_arms(ctx, suite, M, w, p36, p37, p38, d),
                }
        _progress["stage"] = f"seed {seed}: pre-timing accuracy & component gates"
        payload["pre_timing_checks"][seed] = {}
        for M in M_LIST:
            gate = pre_timing_gate(ctx, cells_by_suite, seed, M, w, p38, p38_neg, deq)
            payload["pre_timing_checks"][seed][M] = gate["checks"]
            negative += gate["negative_controls"]
            failures += gate["failures"]
        failures += [f"negative control not rejected: seed {seed} M={c['M']} {c['control']}" for c in negative if c["seed"] == seed and not c["rejected"]]
        if failures:
            payload.update(status="STOPPED_AT_CORRECTNESS_GATE", verdict="E38_REJECTED_FAIL_CLOSED", verdict_reasons=list(failures))
            log(f"correctness gate failed before timing: {failures[:4]}")
            return
        worst_comp = min(
            payload["pre_timing_checks"][seed][M]["component_equivalence"][k]["cosine"]
            for M in M_LIST for k in payload["pre_timing_checks"][seed][M]["component_equivalence"]
        )
        log(f"seed {seed}: all 32K & 64K arms + E38 component gates pass (min comp cos={worst_comp:.6f}, peak VRAM={torch.cuda.max_memory_allocated()/2**30:.2f} GiB)")
        if trial == 0:
            _progress["stage"] = "burn-in"
            burn = cells_by_suite["layer_32k"][4]["arms"]["e37_fused"].run
            payload["burn_in"] = burn_in(ctx, burn)
            meter.probe_counter(burn)
            payload["energy"] = {"source": meter.source, "counter_probe": meter.counter_probe, "is_fallback": not meter.use_counter}
            log(f"burn-in {payload['burn_in']}; energy={meter.source} ({meter.counter_probe})")
        payload["block_order"][seed] = run_seed(ctx, seed, cells_by_suite, raw)
        del cells_by_suite, w, p36, p37, p38, p38_neg, deq
        torch.cuda.empty_cache()

    payload["peak_vram_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    summary, calls = summarize(raw)
    payload["summary"] = summary
    payload["scaling_64k_vs_32k"] = scaling_64k_vs_32k(summary)
    verdict, reasons, failures = decide(summary, calls, negative, build_info["total_spill_bytes"] + build_info["total_stack_bytes"], failures)
    payload.update(status="COMPLETE", verdict=verdict, verdict_reasons=reasons, correctness_failures=failures)


def main():
    if "--emit-cuda" in sys.argv:
        with open(sys.argv[sys.argv.index("--emit-cuda") + 1], "w") as f:
            f.write(CUDA_SRC)
        return
    if "--self-test" in sys.argv:
        sys.exit(self_test())
    threading.Thread(target=_heartbeat, daemon=True).start()
    sha, sha_source = script_sha256()
    raw = {s: {} for s in SUITES}
    blocks_per_seed = sum(len(SUITE_ARMS[s]) for s in SUITES) * len(M_LIST) * 2
    payload = {
        "schema_version": "silicon.e38.fused_rmsnorm_e37_and_64k.v1",
        "experiment_id": "SILICON-E38-RMSNORM-FUSED-E37-AND-64K-SCALING",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulation_only": False,
        "fleet_watt_credit_w": 0.0,
        "status": "INCOMPLETE",
        "verdict": None,
        "verdict_rule": VERDICT_RULE,
        "gates": {
            **{f"{s}/{kind}": v for (s, kind), v in GATES.items()},
            "component_w4_equivalence": COMPONENT_W4_GATE,
            "e38_vs_e37_direct": E38_VS_E37_DIRECT_GATE,
            "fwht128": FWHT_GATE,
            "rmsnorm_standalone": RMSNORM_GATE,
            "max_wall_vs_event_gap_pct": MAX_WALL_VS_EVENT_GAP_PCT,
            "zero_register_spills": True,
        },
        "headline_metrics": list(HEADLINE),
        "secondary_metric": SECONDARY,
        "script_sha256": sha,
        "script_sha256_source": sha_source,
        "cuda_source_sha256": cuda_sha256(),
        "model_config": {
            "arch": "Llama-3-8B decode layer WITH pre-attn and post-attn RMSNorm, synthetic weights, 32K & 64K KV cache",
            "d_model": D_MODEL, "h_q": H_Q, "h_kv": H_KV, "head_dim": HEAD_DIM,
            "d_ff": D_FF, "rms_eps": RMS_EPS, "seq_lens": SUITE_SEQ_LEN, "M": M_LIST,
        },
        "memory_footprint": memory_footprint_table(),
        "protocol": {
            "seeds": SEEDS,
            "suites": SUITE_ARMS,
            "blocks_per_seed": blocks_per_seed,
            "total_blocks": len(SEEDS) * blocks_per_seed,
            "blocks_per_arm_per_seed": 2,
            "min_timed_iters_per_block": MIN_TIMED_ITERS,
            "block_window_s": BLOCK_WINDOW_S,
            "warmup_s_per_block": WARMUP_S,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "reference_clock_mhz": REF_CLOCK_MHZ,
            "arms": ARMS,
            "ordering": "10 (suite, M) groups shuffled, arms shuffled inside each group, then exact reverse (90 blocks/seed)",
        },
        "notes": [
            "Full Llama-3-8B pre-norm decode layer including BOTH pre-attention RMSNorm(gamma1) and post-attention RMSNorm(gamma2).",
            "E37 and E36 both receive an optimal single-launch vectorized float4 CUDA RMSNorm kernel (0 spills) for an honest non-strawman comparison.",
            "E38 folds static RMSNorm gamma1/gamma2 once offline into W_qkv/W_g/W_u (standard W4 quantization equivalence) and computes dynamic per-token inv_rms online inside QKV (single-pass in-flight over x_pref, zero extra X reads) and O_proj+Res -> epilogue-scaled SwiGLU (zero extra inner-loop ops), plus 1-warp/CTA FWHT128.",
            "Headline latency is raw: wall_ms (perf_counter_ns) and CUDA event_ms per iteration.",
            "Clock-adjusted ms (wall_ms x SM MHz / 1335) is a secondary estimate, never used in headline verdict.",
            "tok/s and mJ/tok for 32L are one measured layer x 32, not a 32-layer run.",
            "Energy is total board energy (idle draw included) measured via NVML total energy counter.",
            "L2 cache is flushed with a 32 MB buffer before every timed block.",
            "RoPE is omitted; new K/V rows are rotated and INT8-quantized but not appended to the 32K/64K cache.",
        ],
        "pre_timing_checks": {},
        "negative_controls": [],
        "correctness_failures": [],
    }
    exit_code = 0
    try:
        with torch.inference_mode():
            run_bench(payload, raw)
    except Exception as exc:  # noqa: BLE001
        payload.update(status="ERROR", verdict=None, error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        exit_code = 1
    payload["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["trials"] = raw
    emit(payload)
    log(f"status={payload['status']} verdict={payload['verdict']}")
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
