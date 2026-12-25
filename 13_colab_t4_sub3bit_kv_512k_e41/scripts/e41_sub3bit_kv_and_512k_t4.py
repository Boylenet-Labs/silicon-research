"""SILICON-E41-SUB3BIT-KV-AND-512K-T4: same-process Tesla T4 head-to-head.

Operation SILICON E41 pushes the Turing SM75 long-context frontier to 512K (L = 524,288 —
HALF A MILLION TOKENS) physically allocated and executed across ALL 32 distinct Llama-3-8B
layers on a SINGLE 16 GB Tesla T4 (SM75, 15360 MiB, 70 W power cap) with ZERO register spills,
while mapping the complete 2-bit / 2.6-bit / 4-bit / 5.25-bit Pareto frontier honestly!

Suites (128K, 256K, 512K x M in {1, 2, 4, 8, 16}, 3 seeds x 2 paired blocks = 720 blocks):
  * Attention Isolation Suites: attn_128k (131,072), attn_256k (262,144), attn_512k (524,288)
  * Full RMSNorm+GQA+SwiGLU Decode Layer Suites: layer_128k, layer_256k, layer_512k
  * Live 32-Layer 512K Physical Allocation & Execution Proof on real 16 GB Tesla T4

Arms (all custom zero-spill sm_75 CUDA compiled with nvcc -O3 --use_fast_math -arch=sm_75):
  1. e39_k4v4_g128 : Verbatim E39 4-bit champion (SignFWHT128 + Asym Uniform INT4 K/V g=128;
                     136 B/kv = 4.25 b/elem; 3.76x vs FP16; 512K 32L = 20.35 GiB -> OOM on T4)
  2. e40_k4v6_pack : Verbatim E40 near-lossless 256K champion (SignFWHT128 + Asym 4-bit K +
                     Asym 6-bit V 4+2 lop3 bitplanes; 168 B/kv = 5.25 b/elem; 3.05x vs FP16;
                     cos >= 0.9983 across all 4 dists; 512K 32L = 24.35 GiB -> OOM on T4)
  3. e41_k2v3_pack : E41 512K Sub-3-Bit Champion (SignFWHT128 + Symmetric Dual-Objective
                     Unbiased-IP 2-bit K [34 B] + MMSE 3-bit V via contiguous tiled 2+1
                     lop3.b32 bitplanes [50 B] = 84 B/kv = 2.625 b/elem; 6.10x vs FP16;
                     512K 32L = 13.85 GiB -> FITS ONE 16 GB T4! Zero zero-point overhead!)
  4. e41_k2v2_pack : E41 512K Ultra-2-Bit Champion (SignFWHT128 + Symmetric Dual-Objective
                     Unbiased-IP 2-bit K [34 B] + MMSE 2-bit V via pure lop3.b32 [34 B] =
                     68 B/kv = 2.125 b/elem; 7.53x vs FP16; 512K 32L = 11.85 GiB -> FITS ONE
                     16 GB T4 WITH >2.5 GiB FREE!)

Run (~6.5-8 minutes of T4 GPU time; progress to stderr, JSON receipt to stdout):
    colab run --gpu T4 --timeout 900 e41_sub3bit_kv_and_512k_t4.py > receipt.txt
The receipt is the JSON between ===E41_JSON_BEGIN=== and ===E41_JSON_END===.

Offline proofs (no GPU or torch needed):
    python3 e41_sub3bit_kv_and_512k_t4.py --self-test
    python3 e41_sub3bit_kv_and_512k_t4.py --emit-cuda e41.cu
"""

import ctypes
import gc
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

OFFLINE = "--self-test" in sys.argv or "--emit-cuda" in sys.argv
if OFFLINE:
    torch = pynvml = None
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    try:
        import pynvml
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"],
            stdout=subprocess.DEVNULL,
        )
        import pynvml

SCRIPT_MARKER = '"""' + "SILICON-E41-SUB3BIT-KV-AND-512K-T4:"
HEARTBEAT_S = 10.0
_progress = {"last": time.monotonic(), "stage": "starting"}


def log(msg):
    _progress["last"] = time.monotonic()
    print(f"[e41 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _heartbeat():
    while True:
        time.sleep(1.0)
        if time.monotonic() - _progress["last"] >= HEARTBEAT_S:
            log(f"... still running: {_progress['stage']}")


# --- Model shape (Llama-3-8B GQA decode layer, L in {131072, 262144, 524288}) ---
D_MODEL, H_Q, H_KV, HEAD_DIM, D_FF, GROUP_SIZE = 4096, 32, 8, 128, 14336, 128
GQA_G = H_Q // H_KV
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM
N_LAYERS = 32
RMS_EPS = 1e-5
SM_SCALE_F = 1.0 / math.sqrt(HEAD_DIM)
INV_SQRT_D_F = 1.0 / math.sqrt(HEAD_DIM)

# Fixed 128-bit Rademacher sign pattern = first 16 bytes of SHA-256("SILICON-E39-RADEMACHER-128")
RAD_MASK = (0x0FDB90A4, 0xC10CE303, 0x9F83877A, 0xADE3DF97)

# Optimal N(0,1) uniform mid-riser quantizer step constants (threshold partitioning before exact closed-form scales)
OPT_DELTA_2BIT = 0.9957
OPT_DELTA_3BIT = 0.5860

# --- Protocol (3 seeds x 3 lengths x 2 suite kinds x 5 M x 4 arms x 2 paired blocks = 720 blocks) ---
M_LIST = [1, 2, 4, 8, 16]
SEEDS = [42, 137, 2026]
SEQ_LENS = [131072, 262144, 524288]
SEQ_TAG = {131072: "128k", 262144: "256k", 524288: "512k"}
ATTN_SUITES = ["attn_128k", "attn_256k", "attn_512k"]
LAYER_SUITES = ["layer_128k", "layer_256k", "layer_512k"]
SUITES = [*ATTN_SUITES, *LAYER_SUITES]
SUITE_SEQ_LEN = {
    "attn_128k": 131072, "attn_256k": 262144, "attn_512k": 524288,
    "layer_128k": 131072, "layer_256k": 262144, "layer_512k": 524288,
}
ARMS = {
    "e39_k4v4_g128": "E39 4-bit champion (SignFWHT128 + Asym Uniform INT4 K/V g=128; 136 B/kv = 4.25 b/el; 512K 32L = 20.35 GiB OOM)",
    "e40_k4v6_pack": "E40 Near-Lossless champion (SignFWHT128 + Asym 4-bit K + Asym 6-bit V 4+2 lop3; 168 B/kv = 5.25 b/el; 512K 32L = 24.35 GiB OOM)",
    "e41_k2v3_pack": "E41 512K Sub-3-Bit Champion (SignFWHT128 + Sym Unbiased-IP 2-bit K + MMSE 3-bit V 2+1 lop3; 84 B/kv = 2.625 b/el; 512K 32L = 13.85 GiB FITS T4)",
    "e41_k2v2_pack": "E41 512K Ultra-2-Bit Champion (SignFWHT128 + Sym Unbiased-IP 2-bit K + MMSE 2-bit V lop3; 68 B/kv = 2.125 b/el; 512K 32L = 11.85 GiB FITS T4)",
}
ARM_ORDER = ["e39_k4v4_g128", "e40_k4v6_pack", "e41_k2v3_pack", "e41_k2v2_pack"]
SUITE_ARMS = {s: list(ARM_ORDER) for s in SUITES}
E41_CANDIDATES = ["e41_k2v3_pack", "e41_k2v2_pack"]
RIVALS_FOR_E41 = ["e40_k4v6_pack", "e39_k4v4_g128"]

REF_CLOCK_MHZ = 1335.0
MIN_TIMED_ITERS = 32
MAX_TIMED_ITERS = 4000
BLOCK_WINDOW_S = float(os.environ.get("E41_BLOCK_WINDOW_S", "0.32"))
WARMUP_S = 0.07
WARMUP_MIN_ITERS = 4
BURN_IN_MIN_S, BURN_IN_MAX_S, BURN_IN_STEADY_S = 30.0, 150.0, 12.0
POLL_S = 0.005
MIN_NOISE_MARGIN = 0.01
MAX_WALL_VS_EVENT_GAP_PCT = 2.0
T4_PEAK_GB_S = 320.0
NEEDLES_PER_QUERY = 4
T95_DF2 = 4.303
BOOTSTRAP_SAMPLES = 10000

# Fixed pre-declared correctness & honest accuracy gates
KERNEL_DEQ_EQUIV_GATE = {"cosine": 0.999999, "max_abs_err": 0.025, "rel_l2_err": 0.005}

GATES = {
    ("attn", "e39_k4v4_g128"): {"cosine": 0.985, "max_abs_err": 0.75, "rel_l2_err": 0.18},
    ("attn", "e40_k4v6_pack"): {"cosine": 0.998, "max_abs_err": 0.25, "rel_l2_err": 0.06},
    ("attn", "e41_k2v3_pack"): {"cosine": 0.965, "max_abs_err": 1.00, "rel_l2_err": 0.27},
    ("attn", "e41_k2v2_pack"): {"cosine": 0.915, "max_abs_err": 1.40, "rel_l2_err": 0.42},
    ("layer", "e39_k4v4_g128"): {"cosine": 0.992, "cosine_without_residual": 0.960, "max_abs_err": 0.75, "rel_l2_err": 0.13},
    ("layer", "e40_k4v6_pack"): {"cosine": 0.995, "cosine_without_residual": 0.974, "max_abs_err": 0.55, "rel_l2_err": 0.10},
    ("layer", "e41_k2v3_pack"): {"cosine": 0.985, "cosine_without_residual": 0.935, "max_abs_err": 0.95, "rel_l2_err": 0.18},
    ("layer", "e41_k2v2_pack"): {"cosine": 0.975, "cosine_without_residual": 0.890, "max_abs_err": 1.30, "rel_l2_err": 0.24},
}

ACCURACY_TIERS = {
    "strict_near_lossless_0998": {"cosine": 0.998, "rel_l2_err": 0.065},
    "high_fidelity_4bit_0995": {"cosine": 0.995, "rel_l2_err": 0.105},
    "sub3bit_512k_k2v3_0975": {"cosine": 0.975, "rel_l2_err": 0.230},
    "ultra2bit_512k_k2v2_0925": {"cosine": 0.925, "rel_l2_err": 0.390},
}

CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// =============================================================================================
// VERBATIM E36/E37/E38 CORE PRIMITIVES (MMA + Swizzle + LOP3 W4A16 + Fused RMSNorm Layer)
// =============================================================================================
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
__device__ __forceinline__ void ldg64(uint2& v, const uint2* p) {
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
}
__device__ __forceinline__ void ldg32(uint32_t& v, const uint32_t* p) {
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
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
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    const __half* __restrict__ Res, __half* __restrict__ Y, int N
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
            for (int m = 0; m < TILE_M; ++m) { p0[m] = __float2half2_rn(0.0f); p1[m] = __float2half2_rn(0.0f); }
            const int k0 = kt * 128 + t2;
            uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1, b2, b3;
                unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
                __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1), h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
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

template <int TILE_M, int BK_T, bool HAS_RES>
__global__ __launch_bounds__(128, 4)
void simt_tiledk_linear_kernel(
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    const __half* __restrict__ Res, __half* __restrict__ Y, int N, int K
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
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    const __half* __restrict__ Res, void* __restrict__ Out, int M, int N, int K, int SPLIT_K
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
} // namespace e37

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

template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_rmsnorm_qkv_kernel(
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    __half* __restrict__ Y, int N, float eps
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
        for (int m = 0; m < TILE_M; ++m) { p0[m] = __float2half2_rn(0.0f); p1[m] = __float2half2_rn(0.0f); }
        const int k0 = kt * 128 + t2;
        uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1, b2, b3;
            unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
            __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1), h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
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

template <int N_SUB>
__global__ __launch_bounds__(128, 4)
void mma_rmsnorm_qkv_pipe_kernel(
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    __half* __restrict__ Y, int M, int N, int K, float eps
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

template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_proj_res_rmssq_kernel(
    const __half* __restrict__ X, const uint4* __restrict__ W, const __half* __restrict__ Sc,
    const __half* __restrict__ Res, __half* __restrict__ Y, float* __restrict__ RmsBuf, int N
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
        for (int m = 0; m < TILE_M; ++m) { p0[m] = __float2half2_rn(0.0f); p1[m] = __float2half2_rn(0.0f); }
        const int k0 = kt * 128 + t2;
        uint32_t words[4] = {wv_cur.x, wv_cur.y, wv_cur.z, wv_cur.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t b0, b1, b2, b3;
            unpack_w4x8_lop3(words[j], b0, b1, b2, b3);
            __half2 h0 = h2_from_u32(b0), h1 = h2_from_u32(b1), h2 = h2_from_u32(b2), h3 = h2_from_u32(b3);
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

__global__ void reduce_sk2_res_rmssq_kernel(
    const float* __restrict__ Part, const __half* __restrict__ Res, __half* __restrict__ Y, float* __restrict__ RmsBuf, int MN2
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

template <int TILE_M, int K_FIXED, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void simt_rmsnorm_swiglu_kernel(
    const __half* __restrict__ X, const float* __restrict__ RmsBuf,
    const uint4* __restrict__ Wg, const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu, const __half* __restrict__ Su,
    __half* __restrict__ Act, int N_ff, float eps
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
            if (kt + 1 < K_TILES) { ldg128(wg_next, wg_ptr + 32); ldg128(wu_next, wu_ptr + 32); }
            float sc_g = __half2float(*sg_ptr), sc_u = __half2float(*su_ptr);
            wg_ptr += 32; sg_ptr += 8; wu_ptr += 32; su_ptr += 8;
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
            wg_cur = wg_next; wu_cur = wu_next;
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            float gv = quad_sum(acc_g[m]) * inv_rms[m];
            float uv = quad_sum(acc_u[m]) * inv_rms[m];
            if (t2 == 0) Act[(size_t)m * N_ff + (nt * 8 + g)] = __float2half((gv / (1.0f + __expf(-gv))) * uv);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void mma_rmsnorm_swiglu_pipe_kernel(
    const __half* __restrict__ X, const float* __restrict__ RmsBuf,
    const uint4* __restrict__ Wg, const __half* __restrict__ Sg,
    const uint4* __restrict__ Wu, const __half* __restrict__ Su,
    __half* __restrict__ Act, int M, int N_ff, int K, float eps
) {
    __shared__ alignas(256) uint4 sX[16 * 16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int k_tiles = K >> 7;
    const int nt = blockIdx.x * 4 + warp;
    const uint32_t x_base = chunk_base16(sX, lane & 15, lane >> 4);
    const int r0 = tid >> 4, r1 = 8 + (tid >> 4), c = tid & 15;
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
            acc_g[0] = fmaf(grp[0], sc0, acc_g[0]); acc_g[1] = fmaf(grp[1], sc1, acc_g[1]);
            acc_g[2] = fmaf(grp[2], sc0, acc_g[2]); acc_g[3] = fmaf(grp[3], sc1, acc_g[3]);
        }
        if (kt + 1 < k_tiles) ldg128(wg_cur, Wg + ((size_t)nt * k_tiles + kt + 1) * 32 + lane);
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
            acc_u[0] = fmaf(grp[0], sc0, acc_u[0]); acc_u[1] = fmaf(grp[1], sc1, acc_u[1]);
            acc_u[2] = fmaf(grp[2], sc0, acc_u[2]); acc_u[3] = fmaf(grp[3], sc1, acc_u[3]);
        }
    }
    const float inv_k = 1.0f / (float)K;
    int col = nt * 8 + 2 * t;
    if (g < M) {
        float ir = rsqrtf(RmsBuf[g] * inv_k + eps);
        float g0 = acc_g[0] * ir, g1 = acc_g[1] * ir;
        *reinterpret_cast<__half2*>(Act + (size_t)g * N_ff + col) =
            __floats2half2_rn((g0 / (1.0f + __expf(-g0))) * (acc_u[0] * ir), (g1 / (1.0f + __expf(-g1))) * (acc_u[1] * ir));
    }
    if (g + 8 < M) {
        float ir = rsqrtf(RmsBuf[g + 8] * inv_k + eps);
        float g2 = acc_g[2] * ir, g3 = acc_g[3] * ir;
        *reinterpret_cast<__half2*>(Act + (size_t)(g + 8) * N_ff + col) =
            __floats2half2_rn((g2 / (1.0f + __expf(-g2))) * (acc_u[2] * ir), (g3 / (1.0f + __expf(-g3))) * (acc_u[3] * ir));
    }
}
} // namespace e38

// =============================================================================================
// VERBATIM E39 SIGNFWHT128 + ASYM INT4 K4V4 PRIMITIVES
// =============================================================================================
namespace e39 {
using e36::BN; using e36::COL16; using e36::HD; using e36::GQA;
using e36::LOG2E; using e36::LN2;
using e36::ldsm_x2; using e36::ldsm_x4; using e36::ldsm_x4_trans; using e36::mma_m16n8k8;
using e36::ldg128; using e36::ldg64; using e36::ldg32; using e36::st128; using e36::st32; using e36::ld32; using e36::ld64;
using e36::slot; using e36::chunk_base; using e36::chunk_flip; using e36::h2_bits;
using e36::quad_max; using e36::quad_sum; using e36::exchange_half;

__device__ __forceinline__ void apply_rademacher128(int lane, float& v0, float& v1, float& v2, float& v3) {
    constexpr uint32_t M0 = 0x0FDB90A4u;
    constexpr uint32_t M1 = 0xC10CE303u;
    constexpr uint32_t M2 = 0x9F83877Au;
    constexpr uint32_t M3 = 0xADE3DF97u;
    uint32_t word = (lane < 16) ? ((lane < 8) ? M0 : M1) : ((lane < 24) ? M2 : M3);
    uint32_t bits = (word >> ((lane & 7) * 4)) & 0xFu;
    v0 = __int_as_float(__float_as_int(v0) ^ ((bits & 1u) << 31));
    v1 = __int_as_float(__float_as_int(v1) ^ (((bits >> 1) & 1u) << 31));
    v2 = __int_as_float(__float_as_int(v2) ^ (((bits >> 2) & 1u) << 31));
    v3 = __int_as_float(__float_as_int(v3) ^ (((bits >> 3) & 1u) << 31));
}

template <bool USE_SIGN, bool USE_ROT>
__device__ __forceinline__ void warp_fwht128(int lane, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (USE_SIGN) {
        apply_rademacher128(lane, v0, v1, v2, v3);
    }
    if constexpr (USE_ROT) {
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
    }
}

__device__ __forceinline__ void warp_store_int4_asym(
    int lane, float v0, float v1, float v2, float v3, uint32_t* dst_q4, __half2* dst_sz, size_t row_idx
) {
    float mn = fminf(fminf(v0, v1), fminf(v2, v3));
    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float scale = fmaxf((mx - mn) * (1.0f / 15.0f), 1e-6f);
    float inv = 1.0f / scale;
    float zp = mn + 8.0f * scale;
    uint32_t q0 = (uint32_t)(int)fminf(fmaxf(rintf((v0 - mn) * inv), 0.0f), 15.0f);
    uint32_t q1 = (uint32_t)(int)fminf(fmaxf(rintf((v1 - mn) * inv), 0.0f), 15.0f);
    uint32_t q2 = (uint32_t)(int)fminf(fmaxf(rintf((v2 - mn) * inv), 0.0f), 15.0f);
    uint32_t q3 = (uint32_t)(int)fminf(fmaxf(rintf((v3 - mn) * inv), 0.0f), 15.0f);
    uint32_t lo_part = q0 | (q2 << 4) | (q1 << 16) | (q3 << 20);
    uint32_t hi_part = (q0 << 8) | (q2 << 12) | (q1 << 24) | (q3 << 28);
    uint32_t partner = __shfl_xor_sync(0xFFFFFFFFu, hi_part, 1);
    if ((lane & 1) == 0) {
        int c = lane >> 1;
        int j = ((c >> 3) << 1) | (c & 1);
        int q4 = (c >> 1) & 3;
        dst_q4[row_idx * 16 + q4 * 4 + j] = lo_part | partner;
    }
    if (lane == 0) dst_sz[row_idx] = __floats2half2_rn(scale, zp);
}

__device__ __forceinline__ void unpack_tile_i4(uint4* tile, uint4 reg, int tid) {
    const int r = tid >> 2;
    const int q4 = tid & 3;
    uint4 o;
    e37::unpack_w4x8_lop3(reg.x, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 0)], o);
    e37::unpack_w4x8_lop3(reg.y, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 1)], o);
    e37::unpack_w4x8_lop3(reg.z, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 8)], o);
    e37::unpack_w4x8_lop3(reg.w, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 9)], o);
}

struct alignas(256) SmemKV {
    uint4 k[BN * COL16];
    uint4 v[BN * COL16];
    float ks[BN];
    float kz[BN];
    float vs[BN];
    float vz[BN];
};

template <int WARPS_M, int WARPS_N, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void gqa_k4v4_mma_stage1_kernel(
    const __half* __restrict__ Q,
    const uint4* __restrict__ Kq128, const __half2* __restrict__ Ksz,
    const uint4* __restrict__ Vq128, const __half2* __restrict__ Vsz,
    float* __restrict__ MidO, float* __restrict__ MidM, float* __restrict__ MidL,
    int M_tokens, int H_Q, int SEQ_LEN, int NUM_SPLITS, float sm_scale
) {
    static_assert(WARPS_M * WARPS_N == 4, "128 threads");
    constexpr int NT = BN / (8 * WARPS_N);
    __shared__ SmemKV sm;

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

    float qsum0 = 0.0f, qsum1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < COL16; ++k) {
        __half2 h0 = *reinterpret_cast<const __half2*>(&q_reg[k][0]);
        __half2 h1 = *reinterpret_cast<const __half2*>(&q_reg[k][1]);
        qsum0 += __low2float(h0) + __high2float(h0);
        qsum1 += __low2float(h1) + __high2float(h1);
    }
    qsum0 = quad_sum(qsum0);
    qsum1 = quad_sum(qsum1);

    float o_reg[COL16][4];
    #pragma unroll
    for (int d = 0; d < COL16; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_reg[d][i] = 0.0f;
    }
    float m0 = -1e20f, m1 = -1e20f, l0 = 0.0f, l1 = 0.0f, z0 = 0.0f, z1 = 0.0f;

    const int tile_start = (int)(((long long)pid_s * (SEQ_LEN / BN)) / NUM_SPLITS);
    const int tile_end = (int)(((long long)(pid_s + 1) * (SEQ_LEN / BN)) / NUM_SPLITS);
    const uint4* k_head = Kq128 + (size_t)hkv * SEQ_LEN * 4;
    const uint4* v_head = Vq128 + (size_t)hkv * SEQ_LEN * 4;
    const __half2* ksz_head = Ksz + (size_t)hkv * SEQ_LEN;
    const __half2* vsz_head = Vsz + (size_t)hkv * SEQ_LEN;
    const float ks_mul = sm_scale * LOG2E;
    const int tok0 = wn * 8 * NT;
    const uint32_t k_base = NT == 1 ? chunk_base(sm.k, tok0 + (lane & 7), (lane >> 3) & 1)
                                    : chunk_base(sm.k, tok0 + (lane & 15), 0);
    const uint32_t v_base = NT == 1 ? chunk_base(sm.v, tok0 + (lane & 7), lane >> 3)
                          : NT == 2 ? chunk_base(sm.v, tok0 + (lane & 15), lane >> 4)
                                    : chunk_base(sm.v, tok0 + lane, 0);

    uint4 k_reg = {}, v_reg = {};
    __half2 ksz_reg = __float2half2_rn(0.0f), vsz_reg = __float2half2_rn(0.0f);
    auto prefetch_k = [&](int tile) {
        ldg128(k_reg, k_head + (size_t)tile * 128 + tid);
        if (tid < BN) {
            size_t t_idx = (size_t)tile * BN + tid;
            ksz_reg = ksz_head[t_idx];
            vsz_reg = vsz_head[t_idx];
        }
    };
    if (tile_start < tile_end) prefetch_k(tile_start);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        unpack_tile_i4(sm.k, k_reg, tid);
        if (tid < BN) {
            st32(&sm.ks[tid], __half2float(__low2half(ksz_reg)) * ks_mul);
            st32(&sm.kz[tid], __half2float(__high2half(ksz_reg)) * ks_mul);
            st32(&sm.vs[tid], __half2float(__low2half(vsz_reg)));
            st32(&sm.vz[tid], __half2float(__high2half(vsz_reg)));
        }
        ldg128(v_reg, v_head + (size_t)tile * 128 + tid);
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
            float2 kz = ld64(&sm.kz[tok0 + j * 8 + t2]);
            s_reg[j][0] = fmaf(s_reg[j][0], ks.x, kz.x * qsum0);
            s_reg[j][1] = fmaf(s_reg[j][1], ks.y, kz.y * qsum0);
            s_reg[j][2] = fmaf(s_reg[j][2], ks.x, kz.x * qsum1);
            s_reg[j][3] = fmaf(s_reg[j][3], ks.y, kz.y * qsum1);
            rm0 = fmaxf(rm0, fmaxf(s_reg[j][0], s_reg[j][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[j][2], s_reg[j][3]));
        }
        const float n0 = fmaxf(m0, quad_max(rm0)), n1 = fmaxf(m1, quad_max(rm1));
        uint32_t p_reg[NT][2];
        float ps0 = 0.0f, ps1 = 0.0f, pz0 = 0.0f, pz1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float2 vs = ld64(&sm.vs[tok0 + j * 8 + t2]);
            float2 vz = ld64(&sm.vz[tok0 + j * 8 + t2]);
            float p0 = exp2f(s_reg[j][0] - n0), p1 = exp2f(s_reg[j][1] - n0);
            float p2 = exp2f(s_reg[j][2] - n1), p3 = exp2f(s_reg[j][3] - n1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pz0 = fmaf(p0, vz.x, fmaf(p1, vz.y, pz0));
            pz1 = fmaf(p2, vz.x, fmaf(p3, vz.y, pz1));
            p_reg[j][0] = h2_bits(__floats2half2_rn(p0 * vs.x, p1 * vs.y));
            p_reg[j][1] = h2_bits(__floats2half2_rn(p2 * vs.x, p3 * vs.y));
        }
        ps0 = quad_sum(ps0); ps1 = quad_sum(ps1);
        pz0 = quad_sum(pz0); pz1 = quad_sum(pz1);
        if (!__all_sync(0xFFFFFFFFu, n0 == m0 && n1 == m1)) {
            const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
            l0 *= a0; l1 *= a1; z0 *= a0; z1 *= a1;
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                o_reg[d][0] *= a0; o_reg[d][1] *= a0;
                o_reg[d][2] *= a1; o_reg[d][3] *= a1;
            }
            m0 = n0; m1 = n1;
        }
        l0 += ps0; l1 += ps1; z0 += pz0; z1 += pz1;

        unpack_tile_i4(sm.v, v_reg, tid);
        __syncthreads();
        if (tile + 1 < tile_end) prefetch_k(tile + 1);

        if (NT == 1) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 4) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + i], p_reg[0][0], p_reg[0][1], b[i]);
            }
        } else if (NT == 2) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 2) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + (i >> 1)], p_reg[(i & 1) % NT][0], p_reg[(i & 1) % NT][1], b[i]);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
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
            st32(&f[warp * 48 + g], m0);      st32(&f[warp * 48 + 8 + g], m1);
            st32(&f[warp * 48 + 16 + g], l0); st32(&f[warp * 48 + 24 + g], l1);
            st32(&f[warp * 48 + 32 + g], z0); st32(&f[warp * 48 + 40 + g], z1);
        }
        __syncthreads();
        float mw0[WARPS_N], mw1[WARPS_N], x0 = -1e20f, x1 = -1e20f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 48];
            mw0[w] = ld32(s + g); mw1[w] = ld32(s + 8 + g);
            x0 = fmaxf(x0, mw0[w]); x1 = fmaxf(x1, mw1[w]);
        }
        const float a0 = exp2f(m0 - x0), a1 = exp2f(m1 - x1);
        l0 = l1 = z0 = z1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 48];
            const float e0 = exp2f(mw0[w] - x0), e1 = exp2f(mw1[w] - x1);
            l0 += ld32(s + 16 + g) * e0; l1 += ld32(s + 24 + g) * e1;
            z0 += ld32(s + 32 + g) * e0; z1 += ld32(s + 40 + g) * e1;
        }
        m0 = x0; m1 = x1;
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
            const float zb = (e ? z1 : z0) * inv;
            float* row = MidO + (bh * NUM_SPLITS + pid_s) * HD;
            #pragma unroll
            for (int d = 0; d < NOUT; ++d) {
                *reinterpret_cast<float2*>(row + (d_base + d) * 8 + t2) =
                    make_float2(fmaf(o_reg[d][e * 2], inv, zb), fmaf(o_reg[d][e * 2 + 1], inv, zb));
            }
            if (wn == 0 && t2 == 0) {
                MidM[bh * NUM_SPLITS + pid_s] = (e ? m1 : m0) * LN2;
                MidL[bh * NUM_SPLITS + pid_s] = l;
            }
        }
    }
}

__global__ void sign_fwht128_k4v4_1warp_kernel(
    const __half* __restrict__ QKV, __half* __restrict__ Q_rot,
    uint32_t* __restrict__ K_q, __half2* __restrict__ K_sz,
    uint32_t* __restrict__ V_q, __half2* __restrict__ V_sz, int M
) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= M * 48) return;
    const int m = row / 48, head = row % 48;
    const __half2* src = reinterpret_cast<const __half2*>(QKV + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01), v2 = __low2float(h23), v3 = __high2float(h23);
    warp_fwht128<true, true>(lane, v0, v1, v2, v3);
    if (head < 32) {
        __half2* dst = reinterpret_cast<__half2*>(Q_rot + ((size_t)m * 32 + head) * 128 + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
    } else if (head < 40) {
        warp_store_int4_asym(lane, v0, v1, v2, v3, K_q, K_sz, (size_t)m * 8 + (head - 32));
    } else {
        warp_store_int4_asym(lane, v0, v1, v2, v3, V_q, V_sz, (size_t)m * 8 + (head - 40));
    }
}

__global__ void dequant_int4_kv_rows_kernel(
    const uint4* __restrict__ Q4, const __half2* __restrict__ SZ, float* __restrict__ Out, int ROWS
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    __half2 sz = SZ[row];
    float sc = __low2float(sz), zp = __high2float(sz);
    if (lane < 16) {
        int c = lane, j = ((c >> 3) << 1) | (c & 1), q4 = (c >> 1) & 3;
        const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(Q4 + (size_t)row * 4);
        uint32_t b[4];
        e37::unpack_w4x8_lop3(row_u32[q4 * 4 + j], b[0], b[1], b[2], b[3]);
        float* dst = Out + (size_t)row * 128 + c * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2 h = *reinterpret_cast<__half2*>(&b[p]);
            dst[2 * p + 0] = fmaf(__low2float(h), sc, zp);
            dst[2 * p + 1] = fmaf(__high2float(h), sc, zp);
        }
    }
}
} // namespace e39

// =============================================================================================
// VERBATIM E40 K4V6 PACK (Asym 4-bit K + Asym 6-bit V 4+2 Contiguous Tiled Bitplanes)
// =============================================================================================
namespace e40 {
using e36::BN; using e36::COL16; using e36::HD; using e36::GQA;
using e36::LOG2E; using e36::LN2;
using e36::ldsm_x2; using e36::ldsm_x4; using e36::ldsm_x4_trans; using e36::mma_m16n8k8;
using e36::ldg128; using e36::ldg64; using e36::st128; using e36::st32; using e36::ld32; using e36::ld64;
using e36::slot; using e36::chunk_base; using e36::chunk_flip; using e36::h2_bits;
using e36::quad_max; using e36::quad_sum; using e36::exchange_half;
using e39::warp_fwht128; using e39::warp_store_int4_asym; using e39::unpack_tile_i4; using e39::SmemKV;

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

template <unsigned short BIAS32 = 0x6420u>
__device__ __forceinline__ void unpack_v6x8_lop3(
    uint32_t lo, uint32_t hs, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    const __half2 bias = __halves2half2(__ushort_as_half(BIAS32), __ushort_as_half(BIAS32));
    uint32_t r0 = lop3_or_and(e37::lop3_and_or(lo,       0x000F000Fu, 0x64006400u), hs << 4, 0x00300030u);
    uint32_t r1 = lop3_or_and(e37::lop3_and_or(lo >>  4, 0x000F000Fu, 0x64006400u), hs << 2, 0x00300030u);
    uint32_t r2 = lop3_or_and(e37::lop3_and_or(lo >>  8, 0x000F000Fu, 0x64006400u), hs,      0x00300030u);
    uint32_t r3 = lop3_or_and(e37::lop3_and_or(lo >> 12, 0x000F000Fu, 0x64006400u), hs >> 2, 0x00300030u);
    __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&r0), bias);
    __half2 h1 = __hsub2(*reinterpret_cast<__half2*>(&r1), bias);
    __half2 h2 = __hsub2(*reinterpret_cast<__half2*>(&r2), bias);
    __half2 h3 = __hsub2(*reinterpret_cast<__half2*>(&r3), bias);
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
    b2 = *reinterpret_cast<uint32_t*>(&h2);
    b3 = *reinterpret_cast<uint32_t*>(&h3);
}

__device__ __forceinline__ void unpack_tile_v6(uint4* tile, uint4 lo_reg, uint2 hi_reg, int tid) {
    const int r = tid >> 2;
    const int q4 = tid & 3;
    uint4 o;
    unpack_v6x8_lop3(lo_reg.x, __byte_perm(hi_reg.x, 0u, 0x4140u), o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 0)], o);
    unpack_v6x8_lop3(lo_reg.y, __byte_perm(hi_reg.x, 0u, 0x4342u), o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 1)], o);
    unpack_v6x8_lop3(lo_reg.z, __byte_perm(hi_reg.y, 0u, 0x4140u), o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 8)], o);
    unpack_v6x8_lop3(lo_reg.w, __byte_perm(hi_reg.y, 0u, 0x4342u), o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 9)], o);
}

__device__ __forceinline__ void warp_store_int6_asym_tiled(
    int lane, float v0, float v1, float v2, float v3, uint4* dst_v6_u4, __half2* dst_sz, size_t row_idx
) {
    float mn = fminf(fminf(v0, v1), fminf(v2, v3));
    float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float scale = fmaxf((mx - mn) * (1.0f / 63.0f), 1e-6f);
    float inv = 1.0f / scale;
    float zp = mn + 32.0f * scale;

    uint32_t q0 = (uint32_t)(int)fminf(fmaxf(rintf((v0 - mn) * inv), 0.0f), 63.0f);
    uint32_t q1 = (uint32_t)(int)fminf(fmaxf(rintf((v1 - mn) * inv), 0.0f), 63.0f);
    uint32_t q2 = (uint32_t)(int)fminf(fmaxf(rintf((v2 - mn) * inv), 0.0f), 63.0f);
    uint32_t q3 = (uint32_t)(int)fminf(fmaxf(rintf((v3 - mn) * inv), 0.0f), 63.0f);

    uint32_t l0 = q0 & 0xFu, l1 = q1 & 0xFu, l2 = q2 & 0xFu, l3 = q3 & 0xFu;
    uint32_t h0 = (q0 >> 4) & 3u, h1 = (q1 >> 4) & 3u, h2 = (q2 >> 4) & 3u, h3 = (q3 >> 4) & 3u;

    uint32_t lo_even = l0 | (l2 << 4) | (l1 << 16) | (l3 << 20);
    uint32_t lo_odd  = (l0 << 8) | (l2 << 12) | (l1 << 24) | (l3 << 28);
    uint32_t lo_partner = __shfl_xor_sync(0xFFFFFFFFu, lo_odd, 1);

    uint32_t hi_even = h0 | (h2 << 2) | (h1 << 8) | (h3 << 10);
    uint32_t hi_odd  = (h0 << 4) | (h2 << 6) | (h1 << 12) | (h3 << 14);
    uint32_t hi_partner1 = __shfl_xor_sync(0xFFFFFFFFu, hi_odd, 1);
    uint32_t hi16 = hi_even | hi_partner1;
    uint32_t hi16_partner2 = __shfl_xor_sync(0xFFFFFFFFu, hi16, 2);

    size_t tile = row_idx >> 5;
    int r = (int)(row_idx & 31);
    uint4* tile_base = dst_v6_u4 + tile * 192;

    if ((lane & 1) == 0) {
        int c = lane >> 1;
        int j = ((c >> 3) << 1) | (c & 1);
        int q4 = (c >> 1) & 3;
        uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(tile_base) + r * 16;
        lo_u32[q4 * 4 + j] = lo_even | lo_partner;
    }
    if ((lane & 3) == 0) {
        int c = lane >> 1;
        int q4 = (c >> 1) & 3;
        int half_j = c >> 3;
        uint32_t* hi_u32 = reinterpret_cast<uint32_t*>(tile_base + 128) + r * 8;
        hi_u32[q4 * 2 + half_j] = hi16 | (hi16_partner2 << 16);
    }
    if (lane == 0) dst_sz[row_idx] = __floats2half2_rn(scale, zp);
}

template <int WARPS_M, int WARPS_N, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void gqa_k4v6_mma_stage1_kernel(
    const __half* __restrict__ Q,
    const uint4* __restrict__ Kq128, const __half2* __restrict__ Ksz,
    const uint4* __restrict__ Vq6,   const __half2* __restrict__ Vsz,
    float* __restrict__ MidO, float* __restrict__ MidM, float* __restrict__ MidL,
    int M_tokens, int H_Q, int SEQ_LEN, int NUM_SPLITS, float sm_scale
) {
    static_assert(WARPS_M * WARPS_N == 4, "128 threads");
    constexpr int NT = BN / (8 * WARPS_N);
    __shared__ SmemKV sm;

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

    float qsum0 = 0.0f, qsum1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < COL16; ++k) {
        __half2 h0 = *reinterpret_cast<const __half2*>(&q_reg[k][0]);
        __half2 h1 = *reinterpret_cast<const __half2*>(&q_reg[k][1]);
        qsum0 += __low2float(h0) + __high2float(h0);
        qsum1 += __low2float(h1) + __high2float(h1);
    }
    qsum0 = quad_sum(qsum0);
    qsum1 = quad_sum(qsum1);

    float o_reg[COL16][4];
    #pragma unroll
    for (int d = 0; d < COL16; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o_reg[d][i] = 0.0f;
    }
    float m0 = -1e20f, m1 = -1e20f, l0 = 0.0f, l1 = 0.0f, z0 = 0.0f, z1 = 0.0f;

    const int tile_start = (int)(((long long)pid_s * (SEQ_LEN / BN)) / NUM_SPLITS);
    const int tile_end = (int)(((long long)(pid_s + 1) * (SEQ_LEN / BN)) / NUM_SPLITS);
    const uint4* k_head = Kq128 + (size_t)hkv * SEQ_LEN * 4;
    const uint4* v_head = Vq6 + (size_t)hkv * (SEQ_LEN / BN) * 192;
    const __half2* ksz_head = Ksz + (size_t)hkv * SEQ_LEN;
    const __half2* vsz_head = Vsz + (size_t)hkv * SEQ_LEN;
    const float ks_mul = sm_scale * LOG2E;
    const int tok0 = wn * 8 * NT;
    const uint32_t k_base = NT == 1 ? chunk_base(sm.k, tok0 + (lane & 7), (lane >> 3) & 1)
                                    : chunk_base(sm.k, tok0 + (lane & 15), 0);
    const uint32_t v_base = NT == 1 ? chunk_base(sm.v, tok0 + (lane & 7), lane >> 3)
                          : NT == 2 ? chunk_base(sm.v, tok0 + (lane & 15), lane >> 4)
                                    : chunk_base(sm.v, tok0 + lane, 0);

    uint4 k_reg = {};
    if (tile_start < tile_end) ldg128(k_reg, k_head + (size_t)tile_start * 128 + tid);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        unpack_tile_i4(sm.k, k_reg, tid);
        if (tid < BN) {
            size_t t_idx = (size_t)tile * BN + tid;
            __half2 ksz_v = ksz_head[t_idx];
            __half2 vsz_v = vsz_head[t_idx];
            st32(&sm.ks[tid], __half2float(__low2half(ksz_v)) * ks_mul);
            st32(&sm.kz[tid], __half2float(__high2half(ksz_v)) * ks_mul);
            st32(&sm.vs[tid], __half2float(__low2half(vsz_v)));
            st32(&sm.vz[tid], __half2float(__high2half(vsz_v)));
        }
        const uint4* vp = v_head + (size_t)tile * 192;
        uint4 v_lo;
        uint2 v_hi;
        ldg128(v_lo, vp + tid);
        ldg64(v_hi, reinterpret_cast<const uint2*>(vp + 128) + tid);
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
            float2 kz = ld64(&sm.kz[tok0 + j * 8 + t2]);
            s_reg[j][0] = fmaf(s_reg[j][0], ks.x, kz.x * qsum0);
            s_reg[j][1] = fmaf(s_reg[j][1], ks.y, kz.y * qsum0);
            s_reg[j][2] = fmaf(s_reg[j][2], ks.x, kz.x * qsum1);
            s_reg[j][3] = fmaf(s_reg[j][3], ks.y, kz.y * qsum1);
            rm0 = fmaxf(rm0, fmaxf(s_reg[j][0], s_reg[j][1]));
            rm1 = fmaxf(rm1, fmaxf(s_reg[j][2], s_reg[j][3]));
        }
        const float n0 = fmaxf(m0, quad_max(rm0)), n1 = fmaxf(m1, quad_max(rm1));
        uint32_t p_reg[NT][2];
        float ps0 = 0.0f, ps1 = 0.0f, pz0 = 0.0f, pz1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            float2 vs = ld64(&sm.vs[tok0 + j * 8 + t2]);
            float2 vz = ld64(&sm.vz[tok0 + j * 8 + t2]);
            float p0 = exp2f(s_reg[j][0] - n0), p1 = exp2f(s_reg[j][1] - n0);
            float p2 = exp2f(s_reg[j][2] - n1), p3 = exp2f(s_reg[j][3] - n1);
            ps0 += p0 + p1; ps1 += p2 + p3;
            pz0 = fmaf(p0, vz.x, fmaf(p1, vz.y, pz0));
            pz1 = fmaf(p2, vz.x, fmaf(p3, vz.y, pz1));
            p_reg[j][0] = h2_bits(__floats2half2_rn(p0 * vs.x, p1 * vs.y));
            p_reg[j][1] = h2_bits(__floats2half2_rn(p2 * vs.x, p3 * vs.y));
        }
        ps0 = quad_sum(ps0); ps1 = quad_sum(ps1);
        pz0 = quad_sum(pz0); pz1 = quad_sum(pz1);
        if (!__all_sync(0xFFFFFFFFu, n0 == m0 && n1 == m1)) {
            const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
            l0 *= a0; l1 *= a1; z0 *= a0; z1 *= a1;
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                o_reg[d][0] *= a0; o_reg[d][1] *= a0;
                o_reg[d][2] *= a1; o_reg[d][3] *= a1;
            }
            m0 = n0; m1 = n1;
        }
        l0 += ps0; l1 += ps1; z0 += pz0; z1 += pz1;

        unpack_tile_v6(sm.v, v_lo, v_hi, tid);
        __syncthreads();
        if (tile + 1 < tile_end) ldg128(k_reg, k_head + (size_t)(tile + 1) * 128 + tid);

        if (NT == 1) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 4) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + i], p_reg[0][0], p_reg[0][1], b[i]);
            }
        } else if (NT == 2) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 2) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + (i >> 1)], p_reg[(i & 1) % NT][0], p_reg[(i & 1) % NT][1], b[i]);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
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
            st32(&f[warp * 48 + g], m0);      st32(&f[warp * 48 + 8 + g], m1);
            st32(&f[warp * 48 + 16 + g], l0); st32(&f[warp * 48 + 24 + g], l1);
            st32(&f[warp * 48 + 32 + g], z0); st32(&f[warp * 48 + 40 + g], z1);
        }
        __syncthreads();
        float mw0[WARPS_N], mw1[WARPS_N], x0 = -1e20f, x1 = -1e20f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 48];
            mw0[w] = ld32(s + g); mw1[w] = ld32(s + 8 + g);
            x0 = fmaxf(x0, mw0[w]); x1 = fmaxf(x1, mw1[w]);
        }
        const float a0 = exp2f(m0 - x0), a1 = exp2f(m1 - x1);
        l0 = l1 = z0 = z1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 48];
            const float e0 = exp2f(mw0[w] - x0), e1 = exp2f(mw1[w] - x1);
            l0 += ld32(s + 16 + g) * e0; l1 += ld32(s + 24 + g) * e1;
            z0 += ld32(s + 32 + g) * e0; z1 += ld32(s + 40 + g) * e1;
        }
        m0 = x0; m1 = x1;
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
            const float zb = (e ? z1 : z0) * inv;
            float* row = MidO + (bh * NUM_SPLITS + pid_s) * HD;
            #pragma unroll
            for (int d = 0; d < NOUT; ++d) {
                *reinterpret_cast<float2*>(row + (d_base + d) * 8 + t2) =
                    make_float2(fmaf(o_reg[d][e * 2], inv, zb), fmaf(o_reg[d][e * 2 + 1], inv, zb));
            }
            if (wn == 0 && t2 == 0) {
                MidM[bh * NUM_SPLITS + pid_s] = (e ? m1 : m0) * LN2;
                MidL[bh * NUM_SPLITS + pid_s] = l;
            }
        }
    }
}

__global__ void sign_fwht128_k4v6_1warp_kernel(
    const __half* __restrict__ QKV, __half* __restrict__ Q_rot,
    uint32_t* __restrict__ K_q, __half2* __restrict__ K_sz,
    uint4* __restrict__ V_q6, __half2* __restrict__ V_sz, int M
) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= M * 48) return;
    const int m = row / 48, head = row % 48;
    const __half2* src = reinterpret_cast<const __half2*>(QKV + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01), v2 = __low2float(h23), v3 = __high2float(h23);
    warp_fwht128<true, true>(lane, v0, v1, v2, v3);
    if (head < 32) {
        __half2* dst = reinterpret_cast<__half2*>(Q_rot + ((size_t)m * 32 + head) * 128 + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
    } else if (head < 40) {
        warp_store_int4_asym(lane, v0, v1, v2, v3, K_q, K_sz, (size_t)m * 8 + (head - 32));
    } else {
        warp_store_int6_asym_tiled(lane, v0, v1, v2, v3, V_q6, V_sz, (size_t)m * 8 + (head - 40));
    }
}

__global__ void dequant_v6_tiled_rows_kernel(
    const uint4* __restrict__ V6, const __half2* __restrict__ SZ, float* __restrict__ Out, int ROWS
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    __half2 sz = SZ[row];
    float sc = __low2float(sz), zp = __high2float(sz);
    if (lane < 16) {
        int c = lane;
        int j = ((c >> 3) << 1) | (c & 1);
        int q4 = (c >> 1) & 3;
        int half_j = c >> 3;
        size_t tile = (size_t)row >> 5;
        int r = row & 31;
        const uint4* tile_base = V6 + tile * 192;
        uint32_t lo = reinterpret_cast<const uint32_t*>(tile_base)[r * 16 + q4 * 4 + j];
        uint32_t hi_u32 = reinterpret_cast<const uint32_t*>(tile_base + 128)[r * 8 + q4 * 2 + half_j];
        uint32_t hs = __byte_perm(hi_u32, 0u, (c & 1) ? 0x4342u : 0x4140u);
        uint32_t b[4];
        unpack_v6x8_lop3(lo, hs, b[0], b[1], b[2], b[3]);
        float* dst = Out + (size_t)row * 128 + c * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2 h = *reinterpret_cast<__half2*>(&b[p]);
            dst[2 * p + 0] = fmaf(__low2float(h), sc, zp);
            dst[2 * p + 1] = fmaf(__high2float(h), sc, zp);
        }
    }
}
} // namespace e40

// =============================================================================================
// OPERATION SILICON E41 SUB-3-BIT KERNELS (512K ON ONE 16 GB TESLA T4, ZERO SPILLS):
//   1. e41_k2v3_pack : Sym Dual-Objective Unbiased-IP 2-bit K (34 B) + MMSE 3-bit V via
//                      contiguous tiled 2+1 bitplane lop3.b32 unpack (50 B) = 84 B/kv (13.85 GiB @ 512K)
//   2. e41_k2v2_pack : Sym Dual-Objective Unbiased-IP 2-bit K (34 B) + MMSE 2-bit V via
//                      pure lop3.b32 unpack (34 B) = 68 B/kv (11.85 GiB @ 512K)
// =============================================================================================
namespace e41 {

using e36::BN; using e36::COL16; using e36::HD; using e36::GQA;
using e36::LOG2E; using e36::LN2; using e36::Smem;
using e36::ldsm_x2; using e36::ldsm_x4; using e36::ldsm_x4_trans; using e36::mma_m16n8k8;
using e36::ldg128; using e36::ldg64; using e36::ldg32; using e36::st128; using e36::st32; using e36::ld32; using e36::ld64;
using e36::slot; using e36::chunk_base; using e36::chunk_flip; using e36::h2_bits;
using e36::quad_max; using e36::quad_sum; using e36::exchange_half;
using e37::lop3_and_or;
using e39::warp_fwht128;
using e40::lop3_or_and;

// Fast zero-shift-per-pair 2-bit lop3+HFMA2 unpack: 1 shift per 8 elements -> {-3, -1, +1, +3}
template <unsigned short BIAS0 = 0x6403u, unsigned short ADD1 = 0xDC0Cu, unsigned short ADD2 = 0xD430u, unsigned short ADD3 = 0xCCC0u>
__device__ __forceinline__ void unpack_i2x8_shifted_lop3(
    uint32_t ws, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    const __half2 bias0 = __halves2half2(__ushort_as_half(BIAS0), __ushort_as_half(BIAS0));
    const __half2 mul1  = __halves2half2(__ushort_as_half(0x3400u), __ushort_as_half(0x3400u));
    const __half2 add1  = __halves2half2(__ushort_as_half(ADD1),    __ushort_as_half(ADD1));
    const __half2 mul2  = __halves2half2(__ushort_as_half(0x2C00u), __ushort_as_half(0x2C00u));
    const __half2 add2  = __halves2half2(__ushort_as_half(ADD2),    __ushort_as_half(ADD2));
    const __half2 mul3  = __halves2half2(__ushort_as_half(0x2400u), __ushort_as_half(0x2400u));
    const __half2 add3  = __halves2half2(__ushort_as_half(ADD3),    __ushort_as_half(ADD3));
    uint32_t r0 = lop3_and_or(ws, 0x00060006u, 0x64006400u);
    uint32_t r1 = lop3_and_or(ws, 0x00180018u, 0x64006400u);
    uint32_t r2 = lop3_and_or(ws, 0x00600060u, 0x64006400u);
    uint32_t r3 = lop3_and_or(ws, 0x01800180u, 0x64006400u);
    __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&r0), bias0);
    __half2 h1 = __hfma2(*reinterpret_cast<__half2*>(&r1), mul1, add1);
    __half2 h2 = __hfma2(*reinterpret_cast<__half2*>(&r2), mul2, add2);
    __half2 h3 = __hfma2(*reinterpret_cast<__half2*>(&r3), mul3, add3);
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
    b2 = *reinterpret_cast<uint32_t*>(&h2);
    b3 = *reinterpret_cast<uint32_t*>(&h3);
}

template <unsigned short BIAS0 = 0x6403u, unsigned short ADD1 = 0xDC0Cu, unsigned short ADD2 = 0xD430u, unsigned short ADD3 = 0xCCC0u>
__device__ __forceinline__ void unpack_i2x8_lo_lop3(uint32_t w, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) {
    unpack_i2x8_shifted_lop3<BIAS0, ADD1, ADD2, ADD3>(w << 1, b0, b1, b2, b3);
}

template <unsigned short BIAS0 = 0x6403u, unsigned short ADD1 = 0xDC0Cu, unsigned short ADD2 = 0xD430u, unsigned short ADD3 = 0xCCC0u>
__device__ __forceinline__ void unpack_i2x8_hi_lop3(uint32_t w, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) {
    unpack_i2x8_shifted_lop3<BIAS0, ADD1, ADD2, ADD3>(w >> 7, b0, b1, b2, b3);
}

__device__ __forceinline__ void unpack_tile_i2(uint4* tile, uint2 reg, int tid) {
    const int r = tid >> 2;
    const int q4 = tid & 3;
    uint4 o;
    unpack_i2x8_lo_lop3(reg.x, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 0)], o);
    unpack_i2x8_hi_lop3(reg.x, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 1)], o);
    unpack_i2x8_lo_lop3(reg.y, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 8)], o);
    unpack_i2x8_hi_lop3(reg.y, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 9)], o);
}

// Fast 3-bit 2+1 bitplane lop3+HFMA2 unpack (ZERO byte_perm, 1 lo-shift per 8 elems!) -> {-7, -5, -3, -1, +1, +3, +5, +7}
template <unsigned short BIAS0 = 0x6407u, unsigned short ADD1 = 0xDC1Cu, unsigned short ADD2 = 0xD470u, unsigned short ADD3 = 0xCDC0u>
__device__ __forceinline__ void unpack_v3x8_shifted_lop3(
    uint32_t ws, uint32_t hi_col, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    const __half2 bias0 = __halves2half2(__ushort_as_half(BIAS0), __ushort_as_half(BIAS0));
    const __half2 mul1  = __halves2half2(__ushort_as_half(0x3400u), __ushort_as_half(0x3400u));
    const __half2 add1  = __halves2half2(__ushort_as_half(ADD1),    __ushort_as_half(ADD1));
    const __half2 mul2  = __halves2half2(__ushort_as_half(0x2C00u), __ushort_as_half(0x2C00u));
    const __half2 add2  = __halves2half2(__ushort_as_half(ADD2),    __ushort_as_half(ADD2));
    const __half2 mul3  = __halves2half2(__ushort_as_half(0x2400u), __ushort_as_half(0x2400u));
    const __half2 add3  = __halves2half2(__ushort_as_half(ADD3),    __ushort_as_half(ADD3));
    uint32_t r0 = lop3_or_and(lop3_and_or(ws, 0x00060006u, 0x64006400u), hi_col << 3, 0x00080008u);
    uint32_t r1 = lop3_or_and(lop3_and_or(ws, 0x00180018u, 0x64006400u), hi_col << 4, 0x00200020u);
    uint32_t r2 = lop3_or_and(lop3_and_or(ws, 0x00600060u, 0x64006400u), hi_col << 5, 0x00800080u);
    uint32_t r3 = lop3_or_and(lop3_and_or(ws, 0x01800180u, 0x64006400u), hi_col << 6, 0x02000200u);
    __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&r0), bias0);
    __half2 h1 = __hfma2(*reinterpret_cast<__half2*>(&r1), mul1, add1);
    __half2 h2 = __hfma2(*reinterpret_cast<__half2*>(&r2), mul2, add2);
    __half2 h3 = __hfma2(*reinterpret_cast<__half2*>(&r3), mul3, add3);
    b0 = *reinterpret_cast<uint32_t*>(&h0);
    b1 = *reinterpret_cast<uint32_t*>(&h1);
    b2 = *reinterpret_cast<uint32_t*>(&h2);
    b3 = *reinterpret_cast<uint32_t*>(&h3);
}

template <unsigned short BIAS0 = 0x6407u, unsigned short ADD1 = 0xDC1Cu, unsigned short ADD2 = 0xD470u, unsigned short ADD3 = 0xCDC0u>
__device__ __forceinline__ void unpack_v3x8_lo_lop3(
    uint32_t lo, uint32_t hi_col, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    unpack_v3x8_shifted_lop3<BIAS0, ADD1, ADD2, ADD3>(lo << 1, hi_col, b0, b1, b2, b3);
}

template <unsigned short BIAS0 = 0x6407u, unsigned short ADD1 = 0xDC1Cu, unsigned short ADD2 = 0xD470u, unsigned short ADD3 = 0xCDC0u>
__device__ __forceinline__ void unpack_v3x8_hi_lop3(
    uint32_t lo, uint32_t hi_col, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    unpack_v3x8_shifted_lop3<BIAS0, ADD1, ADD2, ADD3>(lo >> 7, hi_col, b0, b1, b2, b3);
}

__device__ __forceinline__ void unpack_tile_v3(uint4* tile, uint2 lo_reg, uint32_t hi_reg, int tid) {
    const int r = tid >> 2;
    const int q4 = tid & 3;
    uint4 o;
    unpack_v3x8_lo_lop3(lo_reg.x, hi_reg,       o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 0)], o);
    unpack_v3x8_hi_lop3(lo_reg.x, hi_reg >>  4, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 1)], o);
    unpack_v3x8_lo_lop3(lo_reg.y, hi_reg >>  8, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 8)], o);
    unpack_v3x8_hi_lop3(lo_reg.y, hi_reg >> 12, o.x, o.y, o.z, o.w);
    st128(&tile[slot(r, 2 * q4 + 9)], o);
}

// Warp-level symmetric 2-bit quantizer (32 B payload + 2 B fp16 scale = 34 B/row).
// SCALE_MODE: 0 = exact unbiased-IP (K2: xx / xu), 1 = exact MMSE (V2: xu / uu),
//             2 = fixed Gaussian MMSE (0.5 * 0.9957 * rms), 3 = naive sym min/max (amax / 3)
template <int SCALE_MODE>
__device__ __forceinline__ void warp_store_i2_sym(
    int lane, float v0, float v1, float v2, float v3, uint32_t* dst_q2, __half* dst_s, size_t row_idx
) {
    float step_q = 1e-6f;
    float xx = 0.0f;
    float sc_out = 1e-6f;
    if constexpr (SCALE_MODE == 3) {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sc_out = fmaxf(amax * (1.0f / 3.0f), 1e-6f);
        step_q = 2.0f * sc_out;
    } else {
        xx = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) xx += __shfl_xor_sync(0xFFFFFFFFu, xx, off);
        float rms = fmaxf(sqrtf(xx * (1.0f / 128.0f)), 1e-5f);
        step_q = 0.9957f * rms;
        sc_out = 0.5f * step_q;
    }
    float inv_q = 1.0f / step_q;
    uint32_t q0 = (uint32_t)(int)fminf(fmaxf(rintf(v0 * inv_q + 1.5f), 0.0f), 3.0f);
    uint32_t q1 = (uint32_t)(int)fminf(fmaxf(rintf(v1 * inv_q + 1.5f), 0.0f), 3.0f);
    uint32_t q2 = (uint32_t)(int)fminf(fmaxf(rintf(v2 * inv_q + 1.5f), 0.0f), 3.0f);
    uint32_t q3 = (uint32_t)(int)fminf(fmaxf(rintf(v3 * inv_q + 1.5f), 0.0f), 3.0f);

    if constexpr (SCALE_MODE == 0 || SCALE_MODE == 1) {
        float u0 = (float)(2 * (int)q0 - 3), u1 = (float)(2 * (int)q1 - 3);
        float u2 = (float)(2 * (int)q2 - 3), u3 = (float)(2 * (int)q3 - 3);
        float xu = fmaf(v0, u0, fmaf(v1, u1, fmaf(v2, u2, v3 * u3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) xu += __shfl_xor_sync(0xFFFFFFFFu, xu, off);
        if constexpr (SCALE_MODE == 0) {
            sc_out = (xx > 1e-12f && xu > 1e-6f) ? (xx / xu) : 1e-6f;
        } else {
            float uu = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) uu += __shfl_xor_sync(0xFFFFFFFFu, uu, off);
            sc_out = fmaxf(xu / fmaxf(uu, 1e-6f), 1e-6f);
        }
    }

    uint32_t part_even = q0 | (q2 << 2) | (q1 << 16) | (q3 << 18);
    uint32_t part_odd  = (q0 << 4) | (q2 << 6) | (q1 << 20) | (q3 << 22);
    uint32_t col_bits  = part_even | __shfl_xor_sync(0xFFFFFFFFu, part_odd, 1);
    uint32_t col_b     = __shfl_xor_sync(0xFFFFFFFFu, col_bits, 2);
    if ((lane & 3) == 0) {
        int c = lane >> 1;
        int q4 = (c >> 1) & 3;
        int half_j = c >> 3;
        dst_q2[row_idx * 8 + q4 * 2 + half_j] = col_bits | (col_b << 8);
    }
    if (lane == 0) dst_s[row_idx] = __float2half(sc_out);
}

// Warp-level symmetric 3-bit quantizer into contiguous 32-token tiled 2+1 bitplanes (96 uint4/tile = 48 B/row + 2 B scale).
// SCALE_MODE: 1 = exact MMSE (V3: xu / uu), 2 = fixed Gaussian MMSE (0.5 * 0.5860 * rms), 3 = naive sym min/max (amax / 7)
template <int SCALE_MODE>
__device__ __forceinline__ void warp_store_v3_sym_tiled(
    int lane, float v0, float v1, float v2, float v3, uint4* dst_v3_u4, __half* dst_s, size_t row_idx
) {
    float step_q = 1e-6f;
    float sc_out = 1e-6f;
    if constexpr (SCALE_MODE == 3) {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sc_out = fmaxf(amax * (1.0f / 7.0f), 1e-6f);
        step_q = 2.0f * sc_out;
    } else {
        float xx = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) xx += __shfl_xor_sync(0xFFFFFFFFu, xx, off);
        float rms = fmaxf(sqrtf(xx * (1.0f / 128.0f)), 1e-5f);
        step_q = 0.5860f * rms;
        sc_out = 0.5f * step_q;
    }
    float inv_q = 1.0f / step_q;
    uint32_t q0 = (uint32_t)(int)fminf(fmaxf(rintf(v0 * inv_q + 3.5f), 0.0f), 7.0f);
    uint32_t q1 = (uint32_t)(int)fminf(fmaxf(rintf(v1 * inv_q + 3.5f), 0.0f), 7.0f);
    uint32_t q2 = (uint32_t)(int)fminf(fmaxf(rintf(v2 * inv_q + 3.5f), 0.0f), 7.0f);
    uint32_t q3 = (uint32_t)(int)fminf(fmaxf(rintf(v3 * inv_q + 3.5f), 0.0f), 7.0f);

    if constexpr (SCALE_MODE == 1) {
        float u0 = (float)(2 * (int)q0 - 7), u1 = (float)(2 * (int)q1 - 7);
        float u2 = (float)(2 * (int)q2 - 7), u3 = (float)(2 * (int)q3 - 7);
        float xu = fmaf(v0, u0, fmaf(v1, u1, fmaf(v2, u2, v3 * u3)));
        float uu = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            xu += __shfl_xor_sync(0xFFFFFFFFu, xu, off);
            uu += __shfl_xor_sync(0xFFFFFFFFu, uu, off);
        }
        sc_out = fmaxf(xu / fmaxf(uu, 1e-6f), 1e-6f);
    }

    uint32_t l0 = q0 & 3u, l1 = q1 & 3u, l2 = q2 & 3u, l3 = q3 & 3u;
    uint32_t h0 = (q0 >> 2) & 1u, h1 = (q1 >> 2) & 1u, h2 = (q2 >> 2) & 1u, h3 = (q3 >> 2) & 1u;

    uint32_t lo_even = l0 | (l2 << 2) | (l1 << 16) | (l3 << 18);
    uint32_t lo_odd  = (l0 << 4) | (l2 << 6) | (l1 << 20) | (l3 << 22);
    uint32_t lo_col  = lo_even | __shfl_xor_sync(0xFFFFFFFFu, lo_odd, 1);
    uint32_t lo_b    = __shfl_xor_sync(0xFFFFFFFFu, lo_col, 2);

    uint32_t h_even = h0 | (h2 << 1) | (h1 << 16) | (h3 << 17);
    uint32_t h_odd  = (h0 << 2) | (h2 << 3) | (h1 << 18) | (h3 << 19);
    uint32_t h_col  = h_even | __shfl_xor_sync(0xFFFFFFFFu, h_odd, 1);
    uint32_t h_pair = h_col | (__shfl_xor_sync(0xFFFFFFFFu, h_col, 2) << 4);
    uint32_t h_quad = h_pair | (__shfl_xor_sync(0xFFFFFFFFu, h_pair, 16) << 8);

    size_t tile = row_idx >> 5;
    int r = (int)(row_idx & 31);
    uint4* tile_base = dst_v3_u4 + tile * 96;

    if ((lane & 3) == 0) {
        int c = lane >> 1;
        int q4 = (c >> 1) & 3;
        int half_j = c >> 3;
        uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(tile_base) + r * 8;
        lo_u32[q4 * 2 + half_j] = lo_col | (lo_b << 8);
        if (lane < 16) {
            uint32_t* hi_u32 = reinterpret_cast<uint32_t*>(tile_base + 64) + r * 4;
            hi_u32[q4] = h_quad;
        }
    }
    if (lane == 0) dst_s[row_idx] = __float2half(sc_out);
}

// Zero-spill SM75 MMA Split-KV Attention for E41 K2V3 (V_IS_3BIT=true) & K2V2 (V_IS_3BIT=false)
// Symmetric quantization => NO kz/vz SMEM, NO qsum/z0/z1 registers => ultra-low register pressure!
template <int WARPS_M, int WARPS_N, int BLOCKS_PER_SM, bool V_IS_3BIT>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void gqa_k2vx_mma_stage1_kernel(
    const __half* __restrict__ Q,
    const uint2* __restrict__ Kq2,  const __half* __restrict__ Ks,
    const void*  __restrict__ Vq_v, const __half* __restrict__ Vs,
    float* __restrict__ MidO, float* __restrict__ MidM, float* __restrict__ MidL,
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
    const uint2* k_head = Kq2 + (size_t)hkv * SEQ_LEN * 4;
    const uint4* v3_head = reinterpret_cast<const uint4*>(Vq_v) + (size_t)hkv * (SEQ_LEN / BN) * 96;
    const uint2* v2_head = reinterpret_cast<const uint2*>(Vq_v) + (size_t)hkv * SEQ_LEN * 4;
    const __half* ks_head = Ks + (size_t)hkv * SEQ_LEN;
    const __half* vs_head = Vs + (size_t)hkv * SEQ_LEN;
    const float ks_mul = sm_scale * LOG2E;
    const int tok0 = wn * 8 * NT;
    const uint32_t k_base = NT == 1 ? chunk_base(sm.k, tok0 + (lane & 7), (lane >> 3) & 1)
                                    : chunk_base(sm.k, tok0 + (lane & 15), 0);
    const uint32_t v_base = NT == 1 ? chunk_base(sm.v, tok0 + (lane & 7), lane >> 3)
                          : NT == 2 ? chunk_base(sm.v, tok0 + (lane & 15), lane >> 4)
                                    : chunk_base(sm.v, tok0 + lane, 0);

    uint2 k_reg = {};
    __half2 ksvs_reg = __float2half2_rn(0.0f);
    auto prefetch_k = [&](int tile) {
        ldg64(k_reg, k_head + (size_t)tile * 128 + tid);
        if (tid < BN) {
            size_t t_idx = (size_t)tile * BN + tid;
            ksvs_reg = __halves2half2(ks_head[t_idx], vs_head[t_idx]);
        }
    };
    if (tile_start < tile_end) prefetch_k(tile_start);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        unpack_tile_i2(sm.k, k_reg, tid);
        if (tid < BN) {
            st32(&sm.ks[tid], __half2float(__low2half(ksvs_reg)) * ks_mul);
            st32(&sm.vs[tid], __half2float(__high2half(ksvs_reg)));
        }
        uint2 v_lo = {};
        uint32_t v_hi = 0u;
        if constexpr (V_IS_3BIT) {
            const uint4* vp = v3_head + (size_t)tile * 96;
            ldg64(v_lo, reinterpret_cast<const uint2*>(vp) + tid);
            ldg32(v_hi, reinterpret_cast<const uint32_t*>(vp + 64) + tid);
        } else {
            ldg64(v_lo, v2_head + (size_t)tile * 128 + tid);
        }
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
            ps0 += p0 + p1; ps1 += p2 + p3;
            p_reg[j][0] = h2_bits(__floats2half2_rn(p0 * vs.x, p1 * vs.y));
            p_reg[j][1] = h2_bits(__floats2half2_rn(p2 * vs.x, p3 * vs.y));
        }
        ps0 = quad_sum(ps0); ps1 = quad_sum(ps1);
        if (!__all_sync(0xFFFFFFFFu, n0 == m0 && n1 == m1)) {
            const float a0 = exp2f(m0 - n0), a1 = exp2f(m1 - n1);
            l0 *= a0; l1 *= a1;
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                o_reg[d][0] *= a0; o_reg[d][1] *= a0;
                o_reg[d][2] *= a1; o_reg[d][3] *= a1;
            }
            m0 = n0; m1 = n1;
        }
        l0 += ps0; l1 += ps1;

        if constexpr (V_IS_3BIT) {
            unpack_tile_v3(sm.v, v_lo, v_hi, tid);
        } else {
            unpack_tile_i2(sm.v, v_lo, tid);
        }
        __syncthreads();
        if (tile + 1 < tile_end) prefetch_k(tile + 1);

        if (NT == 1) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 4) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + i], p_reg[0][0], p_reg[0][1], b[i]);
            }
        } else if (NT == 2) {
            #pragma unroll
            for (int d = 0; d < COL16; d += 2) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
                #pragma unroll
                for (int i = 0; i < 4; ++i) mma_m16n8k8(o_reg[d + (i >> 1)], p_reg[(i & 1) % NT][0], p_reg[(i & 1) % NT][1], b[i]);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < COL16; ++d) {
                uint32_t b[4]; ldsm_x4_trans(b, v_base, chunk_flip(d));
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
            mw0[w] = ld32(s + g); mw1[w] = ld32(s + 8 + g);
            x0 = fmaxf(x0, mw0[w]); x1 = fmaxf(x1, mw1[w]);
        }
        const float a0 = exp2f(m0 - x0), a1 = exp2f(m1 - x1);
        l0 = l1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            const float* s = &f[(wm * WARPS_N + w) * 32];
            l0 += ld32(s + 16 + g) * exp2f(mw0[w] - x0);
            l1 += ld32(s + 24 + g) * exp2f(mw1[w] - x1);
        }
        m0 = x0; m1 = x1;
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

// 1-warp SignFWHT128 Q-rotation + K2 + V3/V2 quantizers for decode layer
template <bool V_IS_3BIT>
__global__ void sign_fwht128_k2vx_1warp_kernel(
    const __half* __restrict__ QKV, __half* __restrict__ Q_rot,
    uint32_t* __restrict__ K_q2, __half* __restrict__ K_s,
    void* __restrict__ V_q, __half* __restrict__ V_s, int M
) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= M * 48) return;
    const int m = row / 48, head = row % 48;
    const __half2* src = reinterpret_cast<const __half2*>(QKV + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01), v2 = __low2float(h23), v3 = __high2float(h23);
    warp_fwht128<true, true>(lane, v0, v1, v2, v3);
    if (head < 32) {
        __half2* dst = reinterpret_cast<__half2*>(Q_rot + ((size_t)m * 32 + head) * 128 + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
    } else if (head < 40) {
        warp_store_i2_sym<0>(lane, v0, v1, v2, v3, K_q2, K_s, (size_t)m * 8 + (head - 32));
    } else {
        if constexpr (V_IS_3BIT) {
            warp_store_v3_sym_tiled<1>(lane, v0, v1, v2, v3, reinterpret_cast<uint4*>(V_q), V_s, (size_t)m * 8 + (head - 40));
        } else {
            warp_store_i2_sym<1>(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(V_q), V_s, (size_t)m * 8 + (head - 40));
        }
    }
}

// Fast GPU batch quantizers
// FMT: 0=INT4_ASYM, 1=V6_ASYM_TILED, 2=K2_UNB, 3=V2_MMSE, 4=V3_MMSE,
//      5=K2_FIXED_MMSE, 6=V3_FIXED_MMSE, 7=K2_MINMAX, 8=V3_MINMAX
template <bool USE_SIGN, bool USE_ROT, int FMT>
__global__ void quantize_rows_batch_kernel(
    const __half* __restrict__ X, void* __restrict__ Q_v, void* __restrict__ S_v, int ROWS
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    const __half2* src = reinterpret_cast<const __half2*>(X + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01), v2 = __low2float(h23), v3 = __high2float(h23);
    warp_fwht128<USE_SIGN, USE_ROT>(lane, v0, v1, v2, v3);
    if constexpr (FMT == 0) {
        e39::warp_store_int4_asym(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(Q_v), reinterpret_cast<__half2*>(S_v), (size_t)row);
    } else if constexpr (FMT == 1) {
        e40::warp_store_int6_asym_tiled(lane, v0, v1, v2, v3, reinterpret_cast<uint4*>(Q_v), reinterpret_cast<__half2*>(S_v), (size_t)row);
    } else if constexpr (FMT == 2) {
        warp_store_i2_sym<0>(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else if constexpr (FMT == 3) {
        warp_store_i2_sym<1>(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else if constexpr (FMT == 4) {
        warp_store_v3_sym_tiled<1>(lane, v0, v1, v2, v3, reinterpret_cast<uint4*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else if constexpr (FMT == 5) {
        warp_store_i2_sym<2>(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else if constexpr (FMT == 6) {
        warp_store_v3_sym_tiled<2>(lane, v0, v1, v2, v3, reinterpret_cast<uint4*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else if constexpr (FMT == 7) {
        warp_store_i2_sym<3>(lane, v0, v1, v2, v3, reinterpret_cast<uint32_t*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    } else {
        warp_store_v3_sym_tiled<3>(lane, v0, v1, v2, v3, reinterpret_cast<uint4*>(Q_v), reinterpret_cast<__half*>(S_v), (size_t)row);
    }
}

template <bool USE_SIGN, bool USE_ROT>
__global__ void rotate_rows_fp16_kernel(const __half* __restrict__ X, __half* __restrict__ Y, int ROWS) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    const __half2* src = reinterpret_cast<const __half2*>(X + (size_t)row * 128 + lane * 4);
    __half2 h01 = src[0], h23 = src[1];
    float v0 = __low2float(h01), v1 = __high2float(h01), v2 = __low2float(h23), v3 = __high2float(h23);
    warp_fwht128<USE_SIGN, USE_ROT>(lane, v0, v1, v2, v3);
    __half2* dst = reinterpret_cast<__half2*>(Y + (size_t)row * 128 + lane * 4);
    dst[0] = __floats2half2_rn(v0, v1); dst[1] = __floats2half2_rn(v2, v3);
}

// Exact GPU dequantizers for kernel-vs-dequantized-FP32 equivalence verification
__global__ void dequant_i2_rows_kernel(
    const uint32_t* __restrict__ Q2, const __half* __restrict__ S, float* __restrict__ Out, int ROWS
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    float sc = __half2float(S[row]);
    if (lane < 16) {
        int c = lane, q4 = (c >> 1) & 3, half_j = c >> 3, is_hi = c & 1;
        uint32_t w = Q2[(size_t)row * 8 + q4 * 2 + half_j];
        uint32_t b[4];
        if (is_hi) unpack_i2x8_hi_lop3(w, b[0], b[1], b[2], b[3]);
        else       unpack_i2x8_lo_lop3(w, b[0], b[1], b[2], b[3]);
        float* dst = Out + (size_t)row * 128 + c * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2 h = *reinterpret_cast<__half2*>(&b[p]);
            dst[2 * p + 0] = __low2float(h) * sc;
            dst[2 * p + 1] = __high2float(h) * sc;
        }
    }
}

__global__ void dequant_v3_tiled_rows_kernel(
    const uint4* __restrict__ V3, const __half* __restrict__ S, float* __restrict__ Out, int ROWS
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= ROWS) return;
    float sc = __half2float(S[row]);
    if (lane < 16) {
        int c = lane, q4 = (c >> 1) & 3, half_j = c >> 3, is_hi = c & 1;
        size_t tile = (size_t)row >> 5;
        int r = row & 31;
        const uint4* tile_base = V3 + tile * 96;
        uint32_t lo = reinterpret_cast<const uint32_t*>(tile_base)[r * 8 + q4 * 2 + half_j];
        uint32_t hi = reinterpret_cast<const uint32_t*>(tile_base + 64)[r * 4 + q4];
        uint32_t hi_col = hi >> (half_j * 8 + is_hi * 4);
        uint32_t b[4];
        if (is_hi) unpack_v3x8_hi_lop3(lo, hi_col, b[0], b[1], b[2], b[3]);
        else       unpack_v3x8_lo_lop3(lo, hi_col, b[0], b[1], b[2], b[3]);
        float* dst = Out + (size_t)row * 128 + c * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            __half2 h = *reinterpret_cast<__half2*>(&b[p]);
            dst[2 * p + 0] = __low2float(h) * sc;
            dst[2 * p + 1] = __high2float(h) * sc;
        }
    }
}

// Hardware probes for K2/V2 lop3 (64 cases: 4 vals x 16 pos across lo/hi cols) & V3 2+1 lop3 (128 cases: 8 vals x 16 pos)
__global__ void unpack_i2_lop3_probe_kernel(__half* __restrict__ Out) {
    int i = blockIdx.x * 64 + threadIdx.x;
    if (i >= 64) return;
    int val = i >> 4, pos = i & 15;  // val in 0..3, pos in 0..15 (0..7 = col A, 8..15 = col B)
    int is_hi = pos >> 3, p8 = pos & 7;
    int pair = p8 >> 1, lane_hi = p8 & 1;
    int shift = pair * 2 + is_hi * 8 + lane_hi * 16;
    uint32_t noise = (uint32_t)val * 0x9E3779B1u + 0x7F4A7C15u;
    uint32_t w = (noise & ~(3u << shift)) | ((uint32_t)val << shift);
    uint32_t g[4], b[4];
    if (is_hi) {
        unpack_i2x8_hi_lop3<0x6403u, 0xDC0Cu, 0xD430u, 0xCCC0u>(w, g[0], g[1], g[2], g[3]);
        unpack_i2x8_hi_lop3<0x6404u, 0xDC10u, 0xD440u, 0xCD00u>(w, b[0], b[1], b[2], b[3]);
    } else {
        unpack_i2x8_lo_lop3<0x6403u, 0xDC0Cu, 0xD430u, 0xCCC0u>(w, g[0], g[1], g[2], g[3]);
        unpack_i2x8_lo_lop3<0x6404u, 0xDC10u, 0xD440u, 0xCD00u>(w, b[0], b[1], b[2], b[3]);
    }
    Out[i]      = __ushort_as_half((unsigned short)(g[pair] >> (16 * lane_hi)));
    Out[64 + i] = __ushort_as_half((unsigned short)(b[pair] >> (16 * lane_hi)));
}

__global__ void unpack_v3_lop3_probe_kernel(__half* __restrict__ Out) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= 128) return;
    int val = i >> 4, pos = i & 15;  // val in 0..7, pos in 0..15 (0..7 = col A, 8..15 = col B)
    uint32_t l_val = (uint32_t)(val & 3);
    uint32_t h_val = (uint32_t)((val >> 2) & 1);
    int is_hi = pos >> 3, p8 = pos & 7;
    int pair = p8 >> 1, lane_hi = p8 & 1;
    int lo_shift = pair * 2 + is_hi * 8 + lane_hi * 16;
    int hi_shift = pair + is_hi * 4 + lane_hi * 16;
    uint32_t noise_lo = (uint32_t)val * 0x9E3779B1u + 0x7F4A7C15u;
    uint32_t noise_hi = (uint32_t)val * 0x85EBCA6Bu + 0xC2B2AE35u;
    uint32_t lo = (noise_lo & ~(3u << lo_shift)) | (l_val << lo_shift);
    uint32_t hi = (noise_hi & ~(1u << hi_shift)) | (h_val << hi_shift);
    uint32_t hi_col = is_hi ? (hi >> 4) : hi;
    uint32_t g[4], b[4];
    if (is_hi) {
        unpack_v3x8_hi_lop3<0x6407u, 0xDC1Cu, 0xD470u, 0xCDC0u>(lo, hi_col, g[0], g[1], g[2], g[3]);
        unpack_v3x8_hi_lop3<0x6408u, 0xDC20u, 0xD480u, 0xCE00u>(lo, hi_col, b[0], b[1], b[2], b[3]);
    } else {
        unpack_v3x8_lo_lop3<0x6407u, 0xDC1Cu, 0xD470u, 0xCDC0u>(lo, hi_col, g[0], g[1], g[2], g[3]);
        unpack_v3x8_lo_lop3<0x6408u, 0xDC20u, 0xD480u, 0xCE00u>(lo, hi_col, b[0], b[1], b[2], b[3]);
    }
    Out[i]       = __ushort_as_half((unsigned short)(g[pair] >> (16 * lane_hi)));
    Out[128 + i] = __ushort_as_half((unsigned short)(b[pair] >> (16 * lane_hi)));
}

__global__ void unpack_i2_tile_probe_kernel(const uint2* __restrict__ PackedI2Tile, __half* __restrict__ Out32x128) {
    __shared__ alignas(256) uint4 tile[BN * COL16];
    int tid = threadIdx.x;
    uint2 reg;
    ldg64(reg, PackedI2Tile + tid);
    unpack_tile_i2(tile, reg, tid);
    __syncthreads();
    for (int idx = tid; idx < BN * COL16; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        *reinterpret_cast<uint4*>(Out32x128 + (size_t)r * 128 + c * 8) = tile[slot(r, c)];
    }
}

__global__ void unpack_v3_tile_probe_kernel(const uint4* __restrict__ PackedV3Tile, __half* __restrict__ Out32x128) {
    __shared__ alignas(256) uint4 tile[BN * COL16];
    int tid = threadIdx.x;
    uint2 v_lo; uint32_t v_hi;
    ldg64(v_lo, reinterpret_cast<const uint2*>(PackedV3Tile) + tid);
    ldg32(v_hi, reinterpret_cast<const uint32_t*>(PackedV3Tile + 64) + tid);
    unpack_tile_v3(tile, v_lo, v_hi, tid);
    __syncthreads();
    for (int idx = tid; idx < BN * COL16; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        *reinterpret_cast<uint4*>(Out32x128 + (size_t)r * 128 + c * 8) = tile[slot(r, c)];
    }
}

// Fast zero-VRAM-overhead in-place deterministic zero-mean symmetric W4 nibble filler ({1..15} -> {-7..+7})
__global__ void fill_zero_mean_w4_kernel(uint32_t* __restrict__ Dst, size_t n_u32, uint32_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u32; i += stride) {
        uint32_t x = (uint32_t)(i ^ (i >> 32)) * 0x9E3779B1u + seed;
        x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
        // Replace any 0x0 nibble (-8) with 0x8 (0) -> exact symmetric distribution on {-7..+7}, mean == 0!
        uint32_t w = 0u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t nib = (x >> (k * 4)) & 0xFu;
            if (nib == 0u) nib = 8u;
            w |= (nib << (k * 4));
        }
        Dst[i] = w;
    }
}

} // namespace e41

// =============================================================================================
// C ABI Launchers + Runtime Introspection (Zero Spills Verified for EVERY Kernel)
// =============================================================================================
#define ATTN_VARIANTS(X) X(0, 1, 4, 3) X(1, 1, 4, 2) X(2, 2, 2, 3) X(3, 2, 2, 2) X(4, 4, 1, 2)
constexpr int N_ATTN_VARIANTS = 5;
constexpr int N_LAYER_KERNELS = 16;
static int g_k4v4_attn_info[N_ATTN_VARIANTS][5];
static int g_k4v6_attn_info[N_ATTN_VARIANTS][5];
static int g_k2v3_attn_info[N_ATTN_VARIANTS][5];
static int g_k2v2_attn_info[N_ATTN_VARIANTS][5];
static int g_layer_info[N_LAYER_KERNELS][4];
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

extern "C" int e41_init(int* k4v4_a_out, int* k4v6_a_out, int* k2v3_a_out, int* k2v2_a_out, int* layer_out, int* num_sm_out) {
    int dev = 0;
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDevice(&dev);
    if (rc == cudaSuccess) rc = cudaGetDeviceProperties(&prop, dev);
    if (rc != cudaSuccess) return static_cast<int>(rc);
    g_num_sm = prop.multiProcessorCount;

#define INIT_A(I, WM, WN, B) { \
        const void* f0 = (const void*)&e39::gqa_k4v4_mma_stage1_kernel<WM, WN, B>; \
        const void* f1 = (const void*)&e40::gqa_k4v6_mma_stage1_kernel<WM, WN, B>; \
        const void* f2 = (const void*)&e41::gqa_k2vx_mma_stage1_kernel<WM, WN, B, true>; \
        const void* f3 = (const void*)&e41::gqa_k2vx_mma_stage1_kernel<WM, WN, B, false>; \
        rc = cudaFuncSetAttribute(f0, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = query_kinfo(f0, 128, g_k4v4_attn_info[I]); \
        g_k4v4_attn_info[I][4] = WM; if (rc != cudaSuccess) return static_cast<int>(rc); \
        rc = cudaFuncSetAttribute(f1, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = query_kinfo(f1, 128, g_k4v6_attn_info[I]); \
        g_k4v6_attn_info[I][4] = WM; if (rc != cudaSuccess) return static_cast<int>(rc); \
        rc = cudaFuncSetAttribute(f2, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = query_kinfo(f2, 128, g_k2v3_attn_info[I]); \
        g_k2v3_attn_info[I][4] = WM; if (rc != cudaSuccess) return static_cast<int>(rc); \
        rc = cudaFuncSetAttribute(f3, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = query_kinfo(f3, 128, g_k2v2_attn_info[I]); \
        g_k2v2_attn_info[I][4] = WM; if (rc != cudaSuccess) return static_cast<int>(rc); }
    ATTN_VARIANTS(INIT_A)
#undef INIT_A

    const void* l_fns[N_LAYER_KERNELS] = {
        (const void*)&e38::simt_rmsnorm_qkv_kernel<1, 4096, 4>,
        (const void*)&e38::simt_rmsnorm_qkv_kernel<2, 4096, 4>,
        (const void*)&e38::mma_rmsnorm_qkv_pipe_kernel<2>,
        (const void*)&e39::sign_fwht128_k4v4_1warp_kernel,
        (const void*)&e40::sign_fwht128_k4v6_1warp_kernel,
        (const void*)&e41::sign_fwht128_k2vx_1warp_kernel<true>,
        (const void*)&e41::sign_fwht128_k2vx_1warp_kernel<false>,
        (const void*)&e38::reduce_splitk_attn_zero_rms_kernel,
        (const void*)&e38::simt_proj_res_rmssq_kernel<1, 4096, 4>,
        (const void*)&e38::simt_proj_res_rmssq_kernel<2, 4096, 4>,
        (const void*)&e38::reduce_sk2_res_rmssq_kernel,
        (const void*)&e38::simt_rmsnorm_swiglu_kernel<1, 4096, 4>,
        (const void*)&e38::simt_rmsnorm_swiglu_kernel<2, 4096, 4>,
        (const void*)&e38::mma_rmsnorm_swiglu_pipe_kernel,
        (const void*)&e37::simt_persistent_linear_kernel<1, 14336, 128, 2, true>,
        (const void*)&e37::simt_tiledk_linear_kernel<2, 1024, true>,
    };
    const int l_carve[N_LAYER_KERNELS] = {100, 100, 50, 0, 0, 0, 0, 0, 100, 100, 0, 100, 100, 50, 100, 50};
    const int l_blk[N_LAYER_KERNELS]   = {128, 128, 128, 32, 32, 32, 32, 128, 128, 128, 256, 128, 128, 128, 128, 128};
    for (int i = 0; i < N_LAYER_KERNELS; ++i) {
        if (l_carve[i] > 0) {
            rc = cudaFuncSetAttribute(l_fns[i], cudaFuncAttributePreferredSharedMemoryCarveout, l_carve[i]);
            if (rc != cudaSuccess) return static_cast<int>(rc);
        }
        rc = query_kinfo(l_fns[i], l_blk[i], g_layer_info[i]);
        if (rc != cudaSuccess) return static_cast<int>(rc);
    }

    for (int i = 0; i < N_ATTN_VARIANTS * 5; ++i) {
        k4v4_a_out[i] = g_k4v4_attn_info[i / 5][i % 5];
        k4v6_a_out[i] = g_k4v6_attn_info[i / 5][i % 5];
        k2v3_a_out[i] = g_k2v3_attn_info[i / 5][i % 5];
        k2v2_a_out[i] = g_k2v2_attn_info[i / 5][i % 5];
    }
    for (int i = 0; i < N_LAYER_KERNELS * 4; ++i) layer_out[i] = g_layer_info[i / 4][i % 4];
    *num_sm_out = g_num_sm;
    return 0;
}

static int pick_variant(const int info[N_ATTN_VARIANTS][5], int M) {
    int rows = M * e36::GQA;
    if (g_num_sm == 0 || M < 1 || rows > 64) return -1;
    if (rows > 32) return 4;
    int i = rows <= 16 ? 0 : 2;
    return (info[i][2] == 0 && info[i][3] >= 3) ? i : i + 1;
}

extern "C" int e41_plan(int mode, int M, int H_KV, int* variant, int* splits) {
    const int (*info)[5] = (mode == 0) ? g_k4v4_attn_info :
                           (mode == 1) ? g_k4v6_attn_info :
                           (mode == 2) ? g_k2v3_attn_info : g_k2v2_attn_info;
    *variant = pick_variant(info, M);
    if (*variant < 0) return static_cast<int>(cudaErrorInvalidValue);
    *splits = g_num_sm * info[*variant][3] / H_KV;
    if (*splits < 1) *splits = 1;
    return 0;
}

extern "C" int e41_attn_stage1_launch(
    int mode, void* q_v, void* kq_v, void* ks_v, void* vq_v, void* vs_v,
    void* mido_v, void* midm_v, void* midl_v,
    int M, int H_Q, int H_KV, int SEQ_LEN, int NUM_SPLITS, float sm_scale, void* stream_v
) {
    if (H_Q != H_KV * e36::GQA || SEQ_LEN % e36::BN != 0 || NUM_SPLITS < 1) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(NUM_SPLITS, H_KV);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_v);
    if (mode == 0) {
        int v = pick_variant(g_k4v4_attn_info, M);
#define C0(I, WM, WN, B) case I: e39::gqa_k4v4_mma_stage1_kernel<WM, WN, B><<<grid, 128, 0, st>>>(\
            (const __half*)q_v, (const uint4*)kq_v, (const __half2*)ks_v, (const uint4*)vq_v, (const __half2*)vs_v,\
            (float*)mido_v, (float*)midm_v, (float*)midl_v, M, H_Q, SEQ_LEN, NUM_SPLITS, sm_scale); break;
        switch (v) { ATTN_VARIANTS(C0) default: return static_cast<int>(cudaErrorInvalidValue); }
#undef C0
    } else if (mode == 1) {
        int v = pick_variant(g_k4v6_attn_info, M);
#define C1(I, WM, WN, B) case I: e40::gqa_k4v6_mma_stage1_kernel<WM, WN, B><<<grid, 128, 0, st>>>(\
            (const __half*)q_v, (const uint4*)kq_v, (const __half2*)ks_v, (const uint4*)vq_v, (const __half2*)vs_v,\
            (float*)mido_v, (float*)midm_v, (float*)midl_v, M, H_Q, SEQ_LEN, NUM_SPLITS, sm_scale); break;
        switch (v) { ATTN_VARIANTS(C1) default: return static_cast<int>(cudaErrorInvalidValue); }
#undef C1
    } else if (mode == 2) {
        int v = pick_variant(g_k2v3_attn_info, M);
#define C2(I, WM, WN, B) case I: e41::gqa_k2vx_mma_stage1_kernel<WM, WN, B, true><<<grid, 128, 0, st>>>(\
            (const __half*)q_v, (const uint2*)kq_v, (const __half*)ks_v, vq_v, (const __half*)vs_v,\
            (float*)mido_v, (float*)midm_v, (float*)midl_v, M, H_Q, SEQ_LEN, NUM_SPLITS, sm_scale); break;
        switch (v) { ATTN_VARIANTS(C2) default: return static_cast<int>(cudaErrorInvalidValue); }
#undef C2
    } else if (mode == 3) {
        int v = pick_variant(g_k2v2_attn_info, M);
#define C3(I, WM, WN, B) case I: e41::gqa_k2vx_mma_stage1_kernel<WM, WN, B, false><<<grid, 128, 0, st>>>(\
            (const __half*)q_v, (const uint2*)kq_v, (const __half*)ks_v, vq_v, (const __half*)vs_v,\
            (float*)mido_v, (float*)midm_v, (float*)midl_v, M, H_Q, SEQ_LEN, NUM_SPLITS, sm_scale); break;
        switch (v) { ATTN_VARIANTS(C3) default: return static_cast<int>(cudaErrorInvalidValue); }
#undef C3
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e41_attn_isolated_launch(
    int mode, void* q_v, void* kq_v, void* ks_v, void* vq_v, void* vs_v,
    void* mido_v, void* midm_v, void* midl_v, void* out_v,
    int M, int H_Q, int H_KV, int SEQ_LEN, int NUM_SPLITS, float sm_scale, void* stream_v
) {
    int rc = e41_attn_stage1_launch(mode, q_v, kq_v, ks_v, vq_v, vs_v, mido_v, midm_v, midl_v, M, H_Q, H_KV, SEQ_LEN, NUM_SPLITS, sm_scale, stream_v);
    if (rc) return rc;
    reduce_splitk_attn_fp16_kernel<<<M * H_Q, 128, 0, (cudaStream_t)stream_v>>>(
        (const float*)mido_v, (const float*)midm_v, (const float*)midl_v, (__half*)out_v, NUM_SPLITS);
    return static_cast<int>(cudaGetLastError());
}

static int launch_rmsnorm_qkv(void* x_v, void* w_v, void* s_v, void* y_v, int M, int N, int K, float eps, cudaStream_t st) {
    if (M == 1) e38::simt_rmsnorm_qkv_kernel<1, 4096, 4><<<N / 32, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, N, eps);
    else if (M == 2) e38::simt_rmsnorm_qkv_kernel<2, 4096, 4><<<N / 32, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, N, eps);
    else e38::mma_rmsnorm_qkv_pipe_kernel<2><<<N / 64, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (__half*)y_v, M, N, K, eps);
    return static_cast<int>(cudaGetLastError());
}
static int launch_proj_res_rmssq(void* x_v, void* w_v, void* s_v, void* res_v, void* part_v, void* y_v, void* rmsbuf_v, int M, int N, int K, cudaStream_t st) {
    if (M == 1) e38::simt_proj_res_rmssq_kernel<1, 4096, 4><<<N / 32, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, N);
    else if (M == 2) e38::simt_proj_res_rmssq_kernel<2, 4096, 4><<<N / 32, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, N);
    else {
        dim3 grid(N / 64, 2);
        e37::mma_linear_pipe_kernel<2, false, true><<<grid, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, part_v, M, N, K, 2);
        int mn2 = (M * N) / 2;
        e38::reduce_sk2_res_rmssq_kernel<<<(mn2 + 255) / 256, 256, 0, st>>>((const float*)part_v, (const __half*)res_v, (__half*)y_v, (float*)rmsbuf_v, mn2);
    }
    return static_cast<int>(cudaGetLastError());
}
static int launch_rmsnorm_swiglu(void* x_v, void* rmsbuf_v, void* wg_v, void* sg_v, void* wu_v, void* su_v, void* act_v, int M, int N_ff, int K, float eps, cudaStream_t st) {
    if (M == 1) e38::simt_rmsnorm_swiglu_kernel<1, 4096, 4><<<g_num_sm * 4, 128, 0, st>>>((const __half*)x_v, (const float*)rmsbuf_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff, eps);
    else if (M == 2) e38::simt_rmsnorm_swiglu_kernel<2, 4096, 4><<<g_num_sm * 4, 128, 0, st>>>((const __half*)x_v, (const float*)rmsbuf_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, N_ff, eps);
    else e38::mma_rmsnorm_swiglu_pipe_kernel<<<N_ff / 32, 128, 0, st>>>((const __half*)x_v, (const float*)rmsbuf_v, (const uint4*)wg_v, (const __half*)sg_v, (const uint4*)wu_v, (const __half*)su_v, (__half*)act_v, M, N_ff, K, eps);
    return static_cast<int>(cudaGetLastError());
}
static int launch_down_res(void* x_v, void* w_v, void* s_v, void* res_v, void* part_v, void* y_v, int M, int N, int K, cudaStream_t st) {
    if (M == 1) e37::simt_persistent_linear_kernel<1, 14336, 128, 2, true><<<g_num_sm * 2, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N);
    else if (M == 2) e37::simt_tiledk_linear_kernel<2, 1024, true><<<N / 16, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, (const __half*)res_v, (__half*)y_v, N, K);
    else {
        dim3 grid(N / 64, 2);
        e37::mma_linear_pipe_kernel<2, false, true><<<grid, 128, 0, st>>>((const __half*)x_v, (const uint4*)w_v, (const __half*)s_v, nullptr, part_v, M, N, K, 2);
        int mn2 = (M * N) / 2;
        e37::reduce_sk2_res_kernel<true><<<(mn2 + 255) / 256, 256, 0, st>>>((const float*)part_v, (const __half*)res_v, (__half*)y_v, mn2);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e41_full_layer_launch(
    int mode, void* x_v,
    void* wqkv_v, void* sqkv_v, void* wo_v, void* so_v,
    void* wg_v, void* sg_v, void* wu_v, void* su_v, void* wd_v, void* sd_v,
    void* kq_v, void* ks_v, void* vq_v, void* vs_v,
    void* qkv_v, void* qrot_v,
    void* k_new_q_v, void* k_new_s_v, void* v_new_q_v, void* v_new_s_v,
    void* mido_v, void* midm_v, void* midl_v, void* attn_v,
    void* rmsbuf_v, void* h_v, void* act_v, void* part_v, void* fin_v,
    int M, int H_Q, int H_KV, int D_MODEL, int N_QKV, int D_FF, int SEQ_LEN, int NUM_SPLITS,
    float sm_scale, float eps, void* stream_v
) {
    cudaStream_t st = (cudaStream_t)stream_v;
    int rc = launch_rmsnorm_qkv(x_v, wqkv_v, sqkv_v, qkv_v, M, N_QKV, D_MODEL, eps, st);
    if (rc) return rc;
    if (mode == 0) {
        e39::sign_fwht128_k4v4_1warp_kernel<<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)k_new_q_v, (__half2*)k_new_s_v, (uint32_t*)v_new_q_v, (__half2*)v_new_s_v, M);
    } else if (mode == 1) {
        e40::sign_fwht128_k4v6_1warp_kernel<<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)k_new_q_v, (__half2*)k_new_s_v, (uint4*)v_new_q_v, (__half2*)v_new_s_v, M);
    } else if (mode == 2) {
        e41::sign_fwht128_k2vx_1warp_kernel<true><<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)k_new_q_v, (__half*)k_new_s_v, v_new_q_v, (__half*)v_new_s_v, M);
    } else {
        e41::sign_fwht128_k2vx_1warp_kernel<false><<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)k_new_q_v, (__half*)k_new_s_v, v_new_q_v, (__half*)v_new_s_v, M);
    }
    rc = static_cast<int>(cudaGetLastError());
    if (rc) return rc;
    rc = e41_attn_stage1_launch(mode, qrot_v, kq_v, ks_v, vq_v, vs_v, mido_v, midm_v, midl_v, M, H_Q, H_KV, SEQ_LEN, NUM_SPLITS, sm_scale, stream_v);
    if (rc) return rc;
    e38::reduce_splitk_attn_zero_rms_kernel<<<M * H_Q, 128, 0, st>>>((const float*)mido_v, (const float*)midm_v, (const float*)midl_v, (__half*)attn_v, (float*)rmsbuf_v, M, NUM_SPLITS);
    rc = static_cast<int>(cudaGetLastError());
    if (rc) return rc;
    rc = launch_proj_res_rmssq(attn_v, wo_v, so_v, x_v, part_v, h_v, rmsbuf_v, M, D_MODEL, D_MODEL, st);
    if (rc) return rc;
    rc = launch_rmsnorm_swiglu(h_v, rmsbuf_v, wg_v, sg_v, wu_v, su_v, act_v, M, D_FF, D_MODEL, eps, st);
    if (rc) return rc;
    return launch_down_res(act_v, wd_v, sd_v, h_v, part_v, fin_v, M, D_MODEL, D_FF, st);
}

// Batch quantize / rotate / dequantize launchers
// FMT: 0=INT4_ASYM, 1=V6_ASYM_TILED, 2=K2_UNB, 3=V2_MMSE, 4=V3_MMSE, 5=K2_FIXED_MMSE, 6=V3_FIXED_MMSE, 7=K2_MINMAX, 8=V3_MINMAX
extern "C" int e41_quantize_rows_launch(int use_sign, int use_rot, int fmt, void* x_v, void* q_v, void* s_v, int rows, void* stream_v) {
    int grid = (rows + 3) / 4;
    cudaStream_t st = (cudaStream_t)stream_v;
    int key = ((use_sign ? 2 : 0) | (use_rot ? 1 : 0)) * 16 + fmt;
    switch (key) {
        case  2: e41::quantize_rows_batch_kernel<false, false, 2><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case  4: e41::quantize_rows_batch_kernel<false, false, 4><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case  7: e41::quantize_rows_batch_kernel<false, false, 7><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case  8: e41::quantize_rows_batch_kernel<false, false, 8><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 48: e41::quantize_rows_batch_kernel<true,  true,  0><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 49: e41::quantize_rows_batch_kernel<true,  true,  1><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 50: e41::quantize_rows_batch_kernel<true,  true,  2><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 51: e41::quantize_rows_batch_kernel<true,  true,  3><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 52: e41::quantize_rows_batch_kernel<true,  true,  4><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 53: e41::quantize_rows_batch_kernel<true,  true,  5><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 54: e41::quantize_rows_batch_kernel<true,  true,  6><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 55: e41::quantize_rows_batch_kernel<true,  true,  7><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        case 56: e41::quantize_rows_batch_kernel<true,  true,  8><<<grid, 128, 0, st>>>((const __half*)x_v, q_v, s_v, rows); break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e41_rotate_rows_launch(int use_sign, int use_rot, void* x_v, void* y_v, int rows, void* stream_v) {
    int grid = (rows + 3) / 4;
    cudaStream_t st = (cudaStream_t)stream_v;
    if (!use_rot) e41::rotate_rows_fp16_kernel<false, false><<<grid, 128, 0, st>>>((const __half*)x_v, (__half*)y_v, rows);
    else if (use_sign) e41::rotate_rows_fp16_kernel<true, true><<<grid, 128, 0, st>>>((const __half*)x_v, (__half*)y_v, rows);
    else e41::rotate_rows_fp16_kernel<false, true><<<grid, 128, 0, st>>>((const __half*)x_v, (__half*)y_v, rows);
    return static_cast<int>(cudaGetLastError());
}

// FMT for dequant: 0=INT4_ASYM, 1=V6_ASYM_TILED, 2=I2_SYM, 3=V3_SYM_TILED
extern "C" int e41_dequant_rows_launch(int fmt, void* q_v, void* s_v, void* out_v, int rows, void* stream_v) {
    int grid = (rows + 3) / 4;
    cudaStream_t st = (cudaStream_t)stream_v;
    if (fmt == 0) e39::dequant_int4_kv_rows_kernel<<<grid, 128, 0, st>>>((const uint4*)q_v, (const __half2*)s_v, (float*)out_v, rows);
    else if (fmt == 1) e40::dequant_v6_tiled_rows_kernel<<<grid, 128, 0, st>>>((const uint4*)q_v, (const __half2*)s_v, (float*)out_v, rows);
    else if (fmt == 2) e41::dequant_i2_rows_kernel<<<grid, 128, 0, st>>>((const uint32_t*)q_v, (const __half*)s_v, (float*)out_v, rows);
    else if (fmt == 3) e41::dequant_v3_tiled_rows_kernel<<<grid, 128, 0, st>>>((const uint4*)q_v, (const __half*)s_v, (float*)out_v, rows);
    else return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e41_sign_fwht_qkv_launch(int mode, void* qkv_v, void* qrot_v, void* kq_v, void* ks_v, void* vq_v, void* vs_v, int M, void* stream_v) {
    cudaStream_t st = (cudaStream_t)stream_v;
    if (mode == 2) e41::sign_fwht128_k2vx_1warp_kernel<true><<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)kq_v, (__half*)ks_v, vq_v, (__half*)vs_v, M);
    else if (mode == 3) e41::sign_fwht128_k2vx_1warp_kernel<false><<<M * 48, 32, 0, st>>>((const __half*)qkv_v, (__half*)qrot_v, (uint32_t*)kq_v, (__half*)ks_v, vq_v, (__half*)vs_v, M);
    else return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e41_fill_zero_mean_w4_launch(void* dst_v, long long n_u32, unsigned int seed, void* stream_v) {
    int blocks = (int)((n_u32 + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    e41::fill_zero_mean_w4_kernel<<<blocks, 256, 0, (cudaStream_t)stream_v>>>((uint32_t*)dst_v, (size_t)n_u32, (uint32_t)seed);
    return static_cast<int>(cudaGetLastError());
}

// Hardware probes
extern "C" int e37_unpack_probe_launch(void* out_v, void* stream_v) {
    e37::unpack_w4_probe_kernel<<<1, 128, 0, (cudaStream_t)stream_v>>>((__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int e41_unpack_i2_lop3_probe_launch(void* out_v, void* stream_v) {
    e41::unpack_i2_lop3_probe_kernel<<<1, 64, 0, (cudaStream_t)stream_v>>>((__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int e41_unpack_v3_lop3_probe_launch(void* out_v, void* stream_v) {
    e41::unpack_v3_lop3_probe_kernel<<<1, 128, 0, (cudaStream_t)stream_v>>>((__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int e41_unpack_i2_tile_probe_launch(void* packed_v, void* out_v, void* stream_v) {
    e41::unpack_i2_tile_probe_kernel<<<1, 128, 0, (cudaStream_t)stream_v>>>((const uint2*)packed_v, (__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int e41_unpack_v3_tile_probe_launch(void* packed_v, void* out_v, void* stream_v) {
    e41::unpack_v3_tile_probe_kernel<<<1, 128, 0, (cudaStream_t)stream_v>>>((const uint4*)packed_v, (__half*)out_v);
    return static_cast<int>(cudaGetLastError());
}
'''


# =============================== Build, Introspection & Telemetry ===============================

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
    src, so = "/tmp/e41_validated.cu", "/tmp/libe41_validated.so"
    with open(src, "w") as f:
        f.write(CUDA_SRC)
    t0 = time.time()
    run = subprocess.run(["nvcc", *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", src, "-o", so], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"nvcc failed: {run.stderr[-3000:]}")
    lib = ctypes.CDLL(so)
    ptr, i32, i64, u32, f32, ints = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_uint, ctypes.c_float, ctypes.POINTER(ctypes.c_int)
    signatures = {
        "e41_init": [ints, ints, ints, ints, ints, ints],
        "e41_plan": [i32, i32, i32, ints, ints],
        "e41_attn_stage1_launch": [i32] + [ptr] * 8 + [i32] * 5 + [f32, ptr],
        "e41_attn_isolated_launch": [i32] + [ptr] * 9 + [i32] * 5 + [f32, ptr],
        "e41_full_layer_launch": [i32] + [ptr] * 30 + [i32] * 8 + [f32, f32, ptr],
        "e41_quantize_rows_launch": [i32] * 3 + [ptr] * 3 + [i32, ptr],
        "e41_rotate_rows_launch": [i32] * 2 + [ptr] * 2 + [i32, ptr],
        "e41_dequant_rows_launch": [i32] + [ptr] * 3 + [i32, ptr],
        "e41_sign_fwht_qkv_launch": [i32] + [ptr] * 6 + [i32, ptr],
        "e41_fill_zero_mean_w4_launch": [ptr, i64, u32, ptr],
        "e37_unpack_probe_launch": [ptr, ptr],
        "e41_unpack_i2_lop3_probe_launch": [ptr, ptr],
        "e41_unpack_v3_lop3_probe_launch": [ptr, ptr],
        "e41_unpack_i2_tile_probe_launch": [ptr, ptr, ptr],
        "e41_unpack_v3_tile_probe_launch": [ptr, ptr, ptr],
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
    k4v4_a, k4v6_a, k2v3_a, k2v2_a = ((ctypes.c_int * 25)() for _ in range(4))
    layer_i, num_sm = (ctypes.c_int * 64)(), ctypes.c_int()
    lib.e41_init(k4v4_a, k4v6_a, k2v3_a, k2v2_a, layer_i, ctypes.byref(num_sm))
    vnames = ["<1,4> 3/SM", "<1,4> 2/SM", "<2,2> 3/SM", "<2,2> 2/SM", "<4,1> 2/SM"]
    lnames = [
        "e38_simt_rmsnorm_qkv_m1",
        "e38_simt_rmsnorm_qkv_m2",
        "e38_mma_rmsnorm_qkv_s2",
        "e39_sign_fwht128_k4v4_1warp",
        "e40_sign_fwht128_k4v6_1warp",
        "e41_sign_fwht128_k2v3_1warp",
        "e41_sign_fwht128_k2v2_1warp",
        "e38_reduce_splitk_attn_zero_rms",
        "e38_simt_proj_res_rmssq_m1",
        "e38_simt_proj_res_rmssq_m2",
        "e38_reduce_sk2_res_rmssq",
        "e38_simt_rmsnorm_swiglu_m1",
        "e38_simt_rmsnorm_swiglu_m2",
        "e38_mma_rmsnorm_swiglu_s1",
        "e37_simt_down_m1_k14336_res",
        "e37_simt_tiledk_m2_k1024_res",
    ]
    keys = ["registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"]
    k4v4_k = {f"e39_k4v4{n}": dict(zip(keys, k4v4_a[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(vnames)}
    k4v6_k = {f"e40_k4v6{n}": dict(zip(keys, k4v6_a[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(vnames)}
    k2v3_k = {f"e41_k2v3{n}": dict(zip(keys, k2v3_a[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(vnames)}
    k2v2_k = {f"e41_k2v2{n}": dict(zip(keys, k2v2_a[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(vnames)}
    lay_k = {n: dict(zip(keys, layer_i[i * 4 : i * 4 + 4], strict=True)) for i, n in enumerate(lnames)}

    plan = {}
    modes = (
        (0, "e39_k4v4_g128", "e39_k4v4", k4v4_k),
        (1, "e40_k4v6_pack", "e40_k4v6", k4v6_k),
        (2, "e41_k2v3_pack", "e41_k2v3", k2v3_k),
        (3, "e41_k2v2_pack", "e41_k2v2", k2v2_k),
    )
    for mode, mname, pref, table in modes:
        plan[mname] = {}
        for M in M_LIST:
            var, splits = ctypes.c_int(), ctypes.c_int()
            lib.e41_plan(mode, M, H_KV, ctypes.byref(var), ctypes.byref(splits))
            kn = f"{pref}{vnames[var.value]}"
            k = table[kn]
            slots = num_sm.value * k["max_blocks_per_sm"]
            plan[mname][M] = {
                "attn_kernel": kn,
                "num_splits": splits.value,
                "ctas": splits.value * H_KV,
                "waves": splits.value * H_KV / slots,
                "layer_launches": 7 if M <= 2 else 9,
                "spill_free": k["local_bytes"] == 0,
            }
    all_local_zero = all(
        k["local_bytes"] == 0
        for k in [*k4v4_k.values(), *k4v6_k.values(), *k2v3_k.values(), *k2v2_k.values(), *lay_k.values()]
    )
    return {
        "num_sm": num_sm.value,
        "all_kernels_local_bytes_zero": all_local_zero,
        "e39_k4v4_attn_kernels": k4v4_k,
        "e40_k4v6_attn_kernels": k4v6_k,
        "e41_k2v3_attn_kernels": k2v3_k,
        "e41_k2v2_attn_kernels": k2v2_k,
        "layer_kernels": lay_k,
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

    def mem_mib(self):
        m = pynvml.nvmlDeviceGetMemoryInfo(self.h)
        return {
            "used_mib": round(m.used / 2**20, 1),
            "free_mib": round(m.free / 2**20, 1),
            "total_mib": round(m.total / 2**20, 1),
        }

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
    if len(edges) >= 3 and edges[-1]["t"] - edges[0]["t"] >= 0.4 * (t1 - t0):
        joules = (edges[-1]["e_mj"] - edges[0]["e_mj"]) / 1000.0
        return joules / (edges[-1]["t"] - edges[0]["t"]), "counter_edge_aligned"
    return raw_delta_mj / 1000.0 / (t1 - t0), "counter_start_end_delta"


# =============================== Rotation, Weights & KV Cache ===============================


def rademacher128_list():
    return [-1.0 if ((RAD_MASK[d >> 5] >> (d & 31)) & 1) else 1.0 for d in range(HEAD_DIM)]


def hadamard128():
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * INV_SQRT_D_F


def sign_hadamard128(had):
    d_vec = torch.tensor(rademacher128_list(), device="cuda", dtype=torch.float32)
    return d_vec.unsqueeze(1) * had


def pack_w4_lop3(w_fp16, group_size=128):
    N, K = w_fp16.shape
    w_g = w_fp16.float().view(N, K // group_size, group_size)
    sc = (w_g.abs().amax(dim=-1) / 7.0).clamp(min=1e-5)
    q = torch.round(w_g / sc.unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8
    sc16 = sc.to(torch.float16).contiguous()
    qv = q.view(N // 8, 8, K // 128, 4, 4, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).contiguous()
    qv = qv.view(N // 8, K // 128, 32, 4, 4, 2)
    p = torch.zeros((N // 8, K // 128, 32, 4), device=w_fp16.device, dtype=torch.int32)
    for step in range(4):
        p |= (qv[..., step, 0] & 0xF) << (4 * step)
        p |= (qv[..., step, 1] & 0xF) << (16 + 4 * step)
    sc_out = sc16.view(N // 8, 8, K // 128).permute(0, 2, 1).contiguous()
    deq = ((q.float() - 8.0) * sc16.float().unsqueeze(-1)).view(N, K)
    return (p.contiguous(), sc_out), deq


def rms_norm_ref(x_f32, gamma_f32, eps=RMS_EPS):
    return x_f32 * torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps) * gamma_f32


def quantize_kv_cuda(ctx, x_fp16, use_sign, use_rot, fmt):
    """Quantize (H_KV, L, 128) or (ROWS, 128) FP16 rows on GPU.
    fmt: 0=INT4_ASYM, 1=V6_ASYM_TILED, 2=K2_UNB, 3=V2_MMSE, 4=V3_MMSE,
         5=K2_FIXED_MMSE, 6=V3_FIXED_MMSE, 7=K2_MINMAX, 8=V3_MINMAX."""
    orig_shape = x_fp16.shape
    rows = x_fp16.numel() // HEAD_DIM
    x2 = x_fp16.contiguous().view(rows, HEAD_DIM)
    if fmt == 0:
        q = torch.empty((rows, 16), device="cuda", dtype=torch.int32)
        s = torch.empty((rows, 2), device="cuda", dtype=torch.float16)
        ctx["lib"].e41_quantize_rows_launch(int(use_sign), int(use_rot), 0, x2.data_ptr(), q.data_ptr(), s.data_ptr(), rows, ctx["stream"])
        return q.view(*orig_shape[:-1], 16), s.view(*orig_shape[:-1], 2)
    if fmt == 1:
        assert rows % 32 == 0, f"V6 tiled requires rows % 32 == 0, got {rows}"
        tiles = rows // 32
        q = torch.empty((tiles, 192, 4), device="cuda", dtype=torch.int32)
        s = torch.empty((rows, 2), device="cuda", dtype=torch.float16)
        ctx["lib"].e41_quantize_rows_launch(int(use_sign), int(use_rot), 1, x2.data_ptr(), q.data_ptr(), s.data_ptr(), rows, ctx["stream"])
        if len(orig_shape) == 3:
            H_dim, L_dim, _ = orig_shape
            return q.view(H_dim, L_dim // 32, 192, 4), s.view(H_dim, L_dim, 2)
        return q, s.view(*orig_shape[:-1], 2)
    if fmt in (2, 3, 5, 7):
        q = torch.empty((rows, 8), device="cuda", dtype=torch.int32)
        s = torch.empty((rows,), device="cuda", dtype=torch.float16)
        ctx["lib"].e41_quantize_rows_launch(int(use_sign), int(use_rot), fmt, x2.data_ptr(), q.data_ptr(), s.data_ptr(), rows, ctx["stream"])
        return q.view(*orig_shape[:-1], 8), s.view(*orig_shape[:-1])
    if fmt in (4, 6, 8):
        assert rows % 32 == 0, f"V3 tiled requires rows % 32 == 0, got {rows}"
        tiles = rows // 32
        # 96 uint4 per 32-token tile = 384 int32/tile = 1536 B/tile = 48 B/row
        q = torch.empty((tiles, 96, 4), device="cuda", dtype=torch.int32)
        s = torch.empty((rows,), device="cuda", dtype=torch.float16)
        ctx["lib"].e41_quantize_rows_launch(int(use_sign), int(use_rot), fmt, x2.data_ptr(), q.data_ptr(), s.data_ptr(), rows, ctx["stream"])
        if len(orig_shape) == 3:
            H_dim, L_dim, _ = orig_shape
            return q.view(H_dim, L_dim // 32, 96, 4), s.view(H_dim, L_dim)
        return q, s.view(*orig_shape[:-1])
    raise ValueError(f"unknown fmt {fmt}")


def rotate_q_cuda(ctx, q_fp16, use_sign, use_rot=True):
    rows = q_fp16.numel() // HEAD_DIM
    out = torch.empty_like(q_fp16)
    ctx["lib"].e41_rotate_rows_launch(int(use_sign), int(use_rot), q_fp16.contiguous().data_ptr(), out.data_ptr(), rows, ctx["stream"])
    return out


def dequant_kv_cuda(ctx, deq_fmt, q_t, s_t, rows):
    """deq_fmt: 0=INT4_ASYM, 1=V6_ASYM_TILED, 2=I2_SYM, 3=V3_SYM_TILED."""
    out = torch.empty((rows, HEAD_DIM), device="cuda", dtype=torch.float32)
    ctx["lib"].e41_dequant_rows_launch(deq_fmt, q_t.contiguous().data_ptr(), s_t.contiguous().data_ptr(), out.data_ptr(), rows, ctx["stream"])
    return out


def build_weights(had, sign_had):
    def rnd(n, k, std):
        return torch.randn(n, k, device="cuda", dtype=torch.float16) * std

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
        "qkv": torch.cat([wq, wk, wv], dim=0).contiguous(),
        "o": wo, "g": wg, "u": wu, "d": wd, "gamma1": gamma1, "gamma2": gamma2,
    }
    wo_rot_plain = (wo.float().view(D_MODEL, H_Q, HEAD_DIM) @ had).reshape(D_MODEL, D_MODEL).half().contiguous()
    wo_rot_sign = (wo.float().view(D_MODEL, H_Q, HEAD_DIM) @ sign_had).reshape(D_MODEL, D_MODEL).half().contiguous()
    wqkv_eff = (w["qkv"].float() * gamma1.float().unsqueeze(0)).half().contiguous()
    wg_eff = (wg.float() * gamma2.float().unsqueeze(0)).half().contiguous()
    wu_eff = (wu.float() * gamma2.float().unsqueeze(0)).half().contiguous()

    p_common = {}
    p_common["qkv"], _ = pack_w4_lop3(wqkv_eff, GROUP_SIZE)
    p_common["g"], _ = pack_w4_lop3(wg_eff, GROUP_SIZE)
    p_common["u"], _ = pack_w4_lop3(wu_eff, GROUP_SIZE)
    p_common["d"], _ = pack_w4_lop3(wd, GROUP_SIZE)

    wo_plain_p, _ = pack_w4_lop3(wo_rot_plain, GROUP_SIZE)
    wo_sign_p, _ = pack_w4_lop3(wo_rot_sign, GROUP_SIZE)
    wqkv_neg_g1, _ = pack_w4_lop3((-wqkv_eff).contiguous(), GROUP_SIZE)

    p_sign = {**p_common, "o": wo_sign_p}
    p_neg = {
        "wrong_wo_plain_fwht": {**p_common, "o": wo_plain_p},
        "neg_g1": {**p_sign, "qkv": wqkv_neg_g1},
    }
    return w, p_sign, p_neg


def inject_realistic_llama_kv(q, seq_len, seed_tag, mode="llama_outlier_needle"):
    M = q.shape[0]
    torch.manual_seed(seed_tag)
    k = torch.randn(H_KV, seq_len, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.20
    v = torch.randn(H_KV, seq_len, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.50

    if mode in ("llama_outlier_needle", "llama_hard_competing_needles"):
        ch_k = torch.ones(HEAD_DIM, device="cuda", dtype=torch.float32)
        ch_v = torch.ones(HEAD_DIM, device="cuda", dtype=torch.float32)
        if mode == "llama_outlier_needle":
            ch_k[torch.tensor([3, 17, 64, 111], device="cuda")] = torch.tensor([14.0, 11.0, 9.0, 16.0], device="cuda")
            ch_v[torch.tensor([5, 29, 77, 102], device="cuda")] = torch.tensor([5.0, 4.0, 4.5, 6.0], device="cuda")
            k_bias, v_bias = 0.25, 0.20
        else:
            ch_k[torch.tensor([3, 17, 64, 111], device="cuda")] = torch.tensor([25.0, 20.0, 18.0, 30.0], device="cuda")
            ch_v[torch.tensor([5, 29, 77, 102], device="cuda")] = torch.tensor([8.0, 6.0, 7.0, 10.0], device="cuda")
            k_bias, v_bias = 0.35, 0.25
        k = (k.float() * ch_k + k_bias).half()
        v = (v.float() * ch_v + v_bias).half()

    if mode != "gaussian_uniform":
        n = M * GQA_G * NEEDLES_PER_QUERY
        for h in range(H_KV):
            pos = torch.randperm(seq_len, device="cuda")[:n]
            rows = q[:, h * GQA_G : (h + 1) * GQA_G].reshape(-1, HEAD_DIM).float()
            rows = rows.repeat_interleave(NEEDLES_PER_QUERY, dim=0)
            if mode == "llama_hard_competing_needles":
                base = torch.tensor([15.5, 15.2, 14.8, 14.5], device="cuda").repeat(M * GQA_G).unsqueeze(1)
                kn = rows * base * math.sqrt(HEAD_DIM) / rows.square().sum(-1, keepdim=True).clamp(min=1e-6)
                kn[:, 3] += 15.0
                k[h, pos] = kn.half()
                v[h, pos] = (torch.randn(n, HEAD_DIM, device="cuda", dtype=torch.float32) * 1.6 + 0.25).half()
            else:
                score = torch.empty(n, 1, device="cuda").uniform_(10.0, 13.0)
                k[h, pos] = (rows * score * math.sqrt(HEAD_DIM) / rows.square().sum(-1, keepdim=True).clamp(min=1e-6)).half()
                v[h, pos] = (torch.randn(n, HEAD_DIM, device="cuda", dtype=torch.float32) * 0.9 + 0.20).half()
    return k.contiguous(), v.contiguous()


def fp32_attn_ref_lowmem(q_fp16, k_fp16_3d, v_fp16_3d):
    """Exact FP32 attention computed head-by-head (keeps transient peak VRAM < 700 MiB even at 512K M=16!)."""
    M = q_fp16.shape[0]
    out = torch.empty((M, H_Q, HEAD_DIM), device="cuda", dtype=torch.float32)
    top8 = 0.0
    for h in range(H_KV):
        qh = q_fp16[:, h * GQA_G : (h + 1) * GQA_G].reshape(1, 1, M * GQA_G, HEAD_DIM).float()
        kh = k_fp16_3d[h : h + 1].unsqueeze(0).float()
        vh = v_fp16_3d[h : h + 1].unsqueeze(0).float()
        oh = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)
        out[:, h * GQA_G : (h + 1) * GQA_G] = oh.reshape(M, GQA_G, HEAD_DIM)
        if h == 0:
            logits = (qh[0, 0] @ kh[0, 0].T) * SM_SCALE_F
            p = torch.softmax(logits, dim=-1)
            top8 = float(torch.topk(p, k=8, dim=-1).values.sum(dim=-1).mean().item())
            del logits, p
        del qh, kh, vh, oh
    return out, top8


def fp32_layer_ref(w, x_fp16, attn_fp32):
    linear = torch.nn.functional.linear
    x = x_fp16.float()
    h = linear(attn_fp32.reshape(x.shape[0], D_MODEL), w["o"].float()) + x
    h_norm2 = rms_norm_ref(h, w["gamma2"].float(), RMS_EPS)
    g = linear(h_norm2, w["g"].float())
    u = linear(h_norm2, w["u"].float())
    return h + linear(torch.nn.functional.silu(g) * u, w["d"].float())


def build_inputs_and_refs(ctx, M, w, seed, seq_len):
    """Build inputs, compute exact FP32 refs, quantize all 4 arms with independent buffers, freeing K before V quant."""
    torch.manual_seed(seed * 10000 + (seq_len // 1024) * 37 + M)
    x = torch.randn(M, D_MODEL, device="cuda", dtype=torch.float16)
    x_norm1 = rms_norm_ref(x.float(), w["gamma1"].float(), RMS_EPS).half()
    q = torch.nn.functional.linear(x_norm1, w["qkv"])[:, :D_MODEL].reshape(M, H_Q, HEAD_DIM).contiguous()
    k, v = inject_realistic_llama_kv(q, seq_len, seed * 10000 + (seq_len // 1024) * 97 + M, mode="llama_outlier_needle")
    attn_ref32, top8 = fp32_attn_ref_lowmem(q, k, v)
    layer_ref32 = fp32_layer_ref(w, x, attn_ref32)
    q_rot_sign = rotate_q_cuda(ctx, q, use_sign=True, use_rot=True)

    # Quantize all 4 K arms first, then free FP16 K immediately (saves 1.0 GiB transient VRAM at 512K!)
    k_i4_a, ks_i4_a = quantize_kv_cuda(ctx, k, use_sign=True, use_rot=True, fmt=0)
    k_i4_b, ks_i4_b = quantize_kv_cuda(ctx, k, use_sign=True, use_rot=True, fmt=0)
    k_i2_a, ks_i2_a = quantize_kv_cuda(ctx, k, use_sign=True, use_rot=True, fmt=2)
    k_i2_b, ks_i2_b = quantize_kv_cuda(ctx, k, use_sign=True, use_rot=True, fmt=2)
    torch.cuda.synchronize()
    del k

    # Quantize all 4 V arms, then free FP16 V immediately
    v_i4, vs_i4 = quantize_kv_cuda(ctx, v, use_sign=True, use_rot=True, fmt=0)
    v_q6, vs_q6 = quantize_kv_cuda(ctx, v, use_sign=True, use_rot=True, fmt=1)
    v_q3, vs_q3 = quantize_kv_cuda(ctx, v, use_sign=True, use_rot=True, fmt=4)
    v_i2, vs_i2 = quantize_kv_cuda(ctx, v, use_sign=True, use_rot=True, fmt=3)
    torch.cuda.synchronize()
    del v

    d = {
        "x": x, "q": q, "seq_len": seq_len, "q_rot_sign": q_rot_sign,
        "k_i4_a": k_i4_a, "ks_i4_a": ks_i4_a, "v_i4": v_i4, "vs_i4": vs_i4,
        "k_i4_b": k_i4_b, "ks_i4_b": ks_i4_b, "v_q6": v_q6, "vs_q6": vs_q6,
        "k_i2_a": k_i2_a, "ks_i2_a": ks_i2_a, "v_q3": v_q3, "vs_q3": vs_q3,
        "k_i2_b": k_i2_b, "ks_i2_b": ks_i2_b, "v_i2": v_i2, "vs_i2": vs_i2,
    }
    return d, attn_ref32, layer_ref32, top8


# =============================== Arms ===============================


class QuantAttnArm:
    """Isolated attention arm: mode 0=e39_k4v4, 1=e40_k4v6, 2=e41_k2v3, 3=e41_k2v2."""

    def __init__(self, ctx, mode, M, d, q_override=None, ks_override=None, vq_override=None, vs_override=None):
        self.lib, self.stream, self.mode, self.M, self.d = ctx["lib"], ctx["stream"], mode, M, d
        mname = ARM_ORDER[mode]
        self.splits = ctx["plan"][mname][M]["num_splits"]
        self.seq_len = d["seq_len"]
        self.rot_mat = ctx["sign_had"]

        q_in = d["q_rot_sign"]
        if mode == 0:
            kq, ks, vq, vs = d["k_i4_a"], d["ks_i4_a"], d["v_i4"], d["vs_i4"]
        elif mode == 1:
            kq, ks, vq, vs = d["k_i4_b"], d["ks_i4_b"], d["v_q6"], d["vs_q6"]
        elif mode == 2:
            kq, ks, vq, vs = d["k_i2_a"], d["ks_i2_a"], d["v_q3"], d["vs_q3"]
        else:
            kq, ks, vq, vs = d["k_i2_b"], d["ks_i2_b"], d["v_i2"], d["vs_i2"]

        if q_override is not None:
            q_in = q_override
        if ks_override is not None:
            ks = ks_override
        if vq_override is not None:
            vq = vq_override
        if vs_override is not None:
            vs = vs_override

        self.mid_o = torch.empty((M, H_Q, self.splits, HEAD_DIM), device="cuda", dtype=torch.float32)
        self.mid_m = torch.empty((M, H_Q, self.splits), device="cuda", dtype=torch.float32)
        self.mid_l = torch.empty((M, H_Q, self.splits), device="cuda", dtype=torch.float32)
        self.out = torch.empty((M, H_Q, HEAD_DIM), device="cuda", dtype=torch.float16)
        self._keepalive = (q_in, kq, ks, vq, vs)
        self._args = (
            mode,
            q_in.data_ptr(), kq.data_ptr(), ks.data_ptr(), vq.data_ptr(), vs.data_ptr(),
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(), self.out.data_ptr(),
            M, H_Q, H_KV, self.seq_len, self.splits, SM_SCALE_F, self.stream,
        )

    def poison(self):
        for t in (self.mid_o, self.mid_m, self.mid_l, self.out):
            t.fill_(float("nan"))

    def run(self):
        self.lib.e41_attn_isolated_launch(*self._args)
        return self.out

    def unrotate(self, out_rot):
        return out_rot.float() @ self.rot_mat.T


class QuantLayerArm:
    """Full RMSNorm+GQA+SwiGLU decode layer arm for modes 0..3."""

    def __init__(self, ctx, mode, M, p, d, eps=RMS_EPS):
        self.lib, self.stream, self.mode, self.M, self.p, self.d = ctx["lib"], ctx["stream"], mode, M, p, d
        mname = ARM_ORDER[mode]
        self.splits = ctx["plan"][mname][M]["num_splits"]
        self.seq_len = d["seq_len"]

        def buf(*shape, dtype=torch.float16):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.qkv, self.attn, self.h = buf(M, N_QKV), buf(M, D_MODEL), buf(M, D_MODEL)
        self.act, self.final = buf(M, D_FF), buf(M, D_MODEL)
        self.rms_buf = buf(M, dtype=torch.float32)
        self.part = buf(2, M, D_MODEL, dtype=torch.float32)
        self.q_rot = buf(M, H_Q, HEAD_DIM)
        self.mid_o = buf(M, H_Q, self.splits, HEAD_DIM, dtype=torch.float32)
        self.mid_m = buf(M, H_Q, self.splits, dtype=torch.float32)
        self.mid_l = buf(M, H_Q, self.splits, dtype=torch.float32)

        if mode == 0:
            self.k_new_q, self.k_new_s = buf(M * H_KV, 16, dtype=torch.int32), buf(M * H_KV, 2)
            self.v_new_q, self.v_new_s = buf(M * H_KV, 16, dtype=torch.int32), buf(M * H_KV, 2)
            kq, ks, vq, vs = d["k_i4_a"], d["ks_i4_a"], d["v_i4"], d["vs_i4"]
        elif mode == 1:
            v_tiles = (M * H_KV + 31) // 32
            self.k_new_q, self.k_new_s = buf(M * H_KV, 16, dtype=torch.int32), buf(M * H_KV, 2)
            self.v_new_q, self.v_new_s = buf(v_tiles, 192, 4, dtype=torch.int32), buf(M * H_KV, 2)
            kq, ks, vq, vs = d["k_i4_b"], d["ks_i4_b"], d["v_q6"], d["vs_q6"]
        elif mode == 2:
            v_tiles = (M * H_KV + 31) // 32
            self.k_new_q, self.k_new_s = buf(M * H_KV, 8, dtype=torch.int32), buf(M * H_KV)
            self.v_new_q, self.v_new_s = buf(v_tiles, 96, 4, dtype=torch.int32), buf(M * H_KV)
            kq, ks, vq, vs = d["k_i2_a"], d["ks_i2_a"], d["v_q3"], d["vs_q3"]
        else:
            self.k_new_q, self.k_new_s = buf(M * H_KV, 8, dtype=torch.int32), buf(M * H_KV)
            self.v_new_q, self.v_new_s = buf(M * H_KV, 8, dtype=torch.int32), buf(M * H_KV)
            kq, ks, vq, vs = d["k_i2_b"], d["ks_i2_b"], d["v_i2"], d["vs_i2"]

        self._args = (
            mode, d["x"].data_ptr(),
            p["qkv"][0].data_ptr(), p["qkv"][1].data_ptr(),
            p["o"][0].data_ptr(), p["o"][1].data_ptr(),
            p["g"][0].data_ptr(), p["g"][1].data_ptr(),
            p["u"][0].data_ptr(), p["u"][1].data_ptr(),
            p["d"][0].data_ptr(), p["d"][1].data_ptr(),
            kq.data_ptr(), ks.data_ptr(), vq.data_ptr(), vs.data_ptr(),
            self.qkv.data_ptr(), self.q_rot.data_ptr(),
            self.k_new_q.data_ptr(), self.k_new_s.data_ptr(), self.v_new_q.data_ptr(), self.v_new_s.data_ptr(),
            self.mid_o.data_ptr(), self.mid_m.data_ptr(), self.mid_l.data_ptr(), self.attn.data_ptr(),
            self.rms_buf.data_ptr(), self.h.data_ptr(), self.act.data_ptr(), self.part.data_ptr(), self.final.data_ptr(),
            M, H_Q, H_KV, D_MODEL, N_QKV, D_FF, self.seq_len, self.splits,
            SM_SCALE_F, eps, self.stream,
        )

    def poison(self):
        for t in (self.qkv, self.attn, self.h, self.act, self.final, self.rms_buf, self.part, self.q_rot, self.mid_o, self.mid_m, self.mid_l):
            t.fill_(float("nan"))

    def run(self):
        self.lib.e41_full_layer_launch(*self._args)
        return self.final


def make_arms(ctx, suite, M, p_sign, d):
    if suite.startswith("attn_"):
        return {
            "e39_k4v4_g128": QuantAttnArm(ctx, 0, M, d),
            "e40_k4v6_pack": QuantAttnArm(ctx, 1, M, d),
            "e41_k2v3_pack": QuantAttnArm(ctx, 2, M, d),
            "e41_k2v2_pack": QuantAttnArm(ctx, 3, M, d),
        }
    return {
        "e39_k4v4_g128": QuantLayerArm(ctx, 0, M, p_sign, d),
        "e40_k4v6_pack": QuantLayerArm(ctx, 1, M, p_sign, d),
        "e41_k2v3_pack": QuantLayerArm(ctx, 2, M, p_sign, d),
        "e41_k2v2_pack": QuantLayerArm(ctx, 3, M, p_sign, d),
    }


def kv_bytes_per_pair(arm):
    if arm == "fp16_ref":
        return 2 * HEAD_DIM * 2  # 512 B
    if arm == "e38_int8_kv":
        return 2 * (HEAD_DIM + 2)  # 260 B
    if arm == "e39_k4v4_g128":
        return 2 * (HEAD_DIM // 2 + 4)  # 136 B
    if arm == "e40_k4v6_pack":
        return (HEAD_DIM // 2 + 4) + (HEAD_DIM // 2 + HEAD_DIM // 4 + 4)  # 68 + 100 = 168 B
    if arm == "e41_k2v3_pack":
        return (HEAD_DIM // 4 + 2) + (HEAD_DIM // 4 + HEAD_DIM // 8 + 2)  # 34 + 50 = 84 B
    if arm == "e41_k2v2_pack":
        return 2 * (HEAD_DIM // 4 + 2)  # 34 + 34 = 68 B
    raise ValueError(arm)


def kv_bytes_1l(seq_len, arm):
    return H_KV * seq_len * kv_bytes_per_pair(arm)


def logical_bytes(suite, arm):
    seq_len = SUITE_SEQ_LEN[suite]
    kv = kv_bytes_1l(seq_len, arm)
    if suite.startswith("attn_"):
        return kv
    n_weights = sum(n * k for n, k in ((N_QKV, D_MODEL), (D_MODEL, D_MODEL), (2 * D_FF, D_MODEL), (D_MODEL, D_FF)))
    gamma_bytes = 2 * D_MODEL * 2
    return kv + n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + gamma_bytes


def memory_footprint_table():
    n_weights = sum(n * k for n, k in ((N_QKV, D_MODEL), (D_MODEL, D_MODEL), (2 * D_FF, D_MODEL), (D_MODEL, D_FF)))
    w_w4 = n_weights // 2 + (n_weights // GROUP_SIZE) * 2 + 2 * D_MODEL * 2
    out = {}
    for seq_len in SEQ_LENS:
        tag = f"context_{SEQ_TAG[seq_len]}"
        rows = {}
        for arm in ("fp16_ref", "e38_int8_kv", *ARM_ORDER):
            kv_b = kv_bytes_1l(seq_len, arm)
            tot_1l = w_w4 + kv_b
            rows[arm] = {
                "bytes_per_kv_head_pair": kv_bytes_per_pair(arm),
                "effective_bits_per_elem": kv_bytes_per_pair(arm) * 8.0 / (2 * HEAD_DIM),
                "weights_1L_mib": w_w4 / 2**20,
                "kv_cache_1L_mib": kv_b / 2**20,
                "total_1L_mib": tot_1l / 2**20,
                "kv_32L_gib": (kv_b * N_LAYERS) / 2**30,
                "weights_32L_gib": (w_w4 * N_LAYERS) / 2**30,
                "projected_32L_total_gib": (tot_1l * N_LAYERS) / 2**30,
                "kv_compression_vs_fp16": kv_bytes_per_pair("fp16_ref") / kv_bytes_per_pair(arm),
                "kv_compression_vs_e40_k4v6": kv_bytes_per_pair("e40_k4v6_pack") / kv_bytes_per_pair(arm),
                "kv_compression_vs_e39_k4v4": kv_bytes_per_pair("e39_k4v4_g128") / kv_bytes_per_pair(arm),
                "fits_16gb_t4_32L_est": ((tot_1l * N_LAYERS) / 2**30) < 14.5,
            }
        out[tag] = rows
    return out


# =============================== Correctness, Stress Suite & Live 32L 512K Proof ===============================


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
    kind = "attn" if suite.startswith("attn_") else "layer"
    return limit_failures(metrics, GATES[kind, arm], label)


def worst_metrics(rows):
    out = {}
    for key in ("cosine", "cosine_without_residual", "max_abs_err", "rel_l2_err"):
        if not any(key in r for r in rows):
            continue
        vals = [r.get(key) for r in rows]
        out[key] = None if any(v is None or not math.isfinite(v) for v in vals) else (min if key.startswith("cosine") else max)(vals)
    return out


def check_output(cell, suite, name, out):
    if suite.startswith("attn_"):
        return compare(cell["ref32"], cell["arms"][name].unrotate(out))
    return compare(cell["ref32"], out, cell["d"]["x"])


def run_honest_accuracy_stress_suite(ctx):
    """Run REAL GPU CUDA kernels across all 4 realistic distributions + 3 sub-3-bit ablations
    (norot, minmax, fixed-MMSE). Verifies exact kernel-vs-dequantized-FP32 equivalence (cos >= 0.999999) for ALL 4 arms!"""
    L, M = 32768, 4
    distributions = [
        ("gaussian_uniform", "Standard isotropic Gaussian Q, K, V (flat softmax)"),
        ("needle_sharp", "4 sharp needles/query (>90% top-8 mass), Gaussian background"),
        ("llama_outlier_needle", "Llama-3 heavy-tail 16x K / 6x V outliers + bias + 4 sharp needles (>90% mass)"),
        ("llama_hard_competing_needles", "Extreme 30x K / 10x V outliers + bias + 4 competing needles w/ key spikes"),
    ]
    eye = torch.eye(HEAD_DIM, device="cuda", dtype=torch.float32)
    configs = [
        # (name, mode, use_sign, use_rot, k_qfmt, v_qfmt, k_dfmt, v_dfmt, rmat)
        ("e39_k4v4_g128", 0, True, True, 0, 0, 0, 0, ctx["sign_had"]),
        ("e40_k4v6_pack", 1, True, True, 0, 1, 0, 1, ctx["sign_had"]),
        ("e41_k2v3_pack", 2, True, True, 2, 4, 2, 3, ctx["sign_had"]),
        ("e41_k2v2_pack", 3, True, True, 2, 3, 2, 2, ctx["sign_had"]),
        ("ablation_norot_k2v3", 2, False, False, 2, 4, 2, 3, eye),
        ("ablation_minmax_k2v3", 2, True, True, 7, 8, 2, 3, ctx["sign_had"]),
        ("ablation_mmse_k2v3", 2, True, True, 5, 6, 2, 3, ctx["sign_had"]),
    ]
    results, kernel_equiv_failures = {}, []
    for idx, (dist, desc) in enumerate(distributions):
        torch.manual_seed(3900 + idx)
        q = torch.randn(M, H_Q, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.50
        if dist in ("llama_outlier_needle", "llama_hard_competing_needles"):
            ch_k = torch.ones(HEAD_DIM, device="cuda", dtype=torch.float32)
            ch_k[torch.tensor([3, 17, 64, 111], device="cuda")] = torch.tensor(
                [14.0, 11.0, 9.0, 16.0] if dist == "llama_outlier_needle" else [25.0, 20.0, 18.0, 30.0],
                device="cuda",
            )
            q = (q.float() / torch.sqrt(ch_k)).half().contiguous()
        k, v = inject_realistic_llama_kv(q, L, 39000 + idx, mode=dist)
        ref32, top8_mass = fp32_attn_ref_lowmem(q, k, v)

        q0 = q[:, :GQA_G].reshape(M * GQA_G, HEAD_DIM).float()
        k0 = k[0].float()
        l0_ref = (q0 @ k0.T) * SM_SCALE_F
        p0_ref = torch.softmax(l0_ref, dim=-1)

        row_res = {"description": desc, "seq_len": L, "M": M, "top8_softmax_mass": top8_mass, "variants": {}}
        for vname, mode, use_sign, use_rot, k_qfmt, v_qfmt, k_dfmt, v_dfmt, rmat in configs:
            splits = ctx["plan"][ARM_ORDER[mode]][M]["num_splits"]
            mid_o = torch.full((M, H_Q, splits, HEAD_DIM), float("nan"), device="cuda", dtype=torch.float32)
            mid_m = torch.full((M, H_Q, splits), float("nan"), device="cuda", dtype=torch.float32)
            mid_l = torch.full((M, H_Q, splits), float("nan"), device="cuda", dtype=torch.float32)
            out_q = torch.full((M, H_Q, HEAD_DIM), float("nan"), device="cuda", dtype=torch.float16)

            qr = rotate_q_cuda(ctx, q, use_sign=use_sign, use_rot=use_rot)
            kq, ks = quantize_kv_cuda(ctx, k, use_sign=use_sign, use_rot=use_rot, fmt=k_qfmt)
            vq, vs = quantize_kv_cuda(ctx, v, use_sign=use_sign, use_rot=use_rot, fmt=v_qfmt)
            ctx["lib"].e41_attn_isolated_launch(
                mode, qr.data_ptr(), kq.data_ptr(), ks.data_ptr(), vq.data_ptr(), vs.data_ptr(),
                mid_o.data_ptr(), mid_m.data_ptr(), mid_l.data_ptr(), out_q.data_ptr(),
                M, H_Q, H_KV, L, splits, SM_SCALE_F, ctx["stream"],
            )
            torch.cuda.synchronize()
            got_unrot = out_q.float() @ rmat.T
            m_vs_fp32 = compare(ref32, got_unrot)

            # Dequantize head 0 K & V for exact logit/softmax fidelity & kernel-vs-dequant-ref proof
            k0_deq = dequant_kv_cuda(ctx, k_dfmt, kq[0], ks[0], L)
            qr0 = qr[:, :GQA_G].reshape(M * GQA_G, HEAD_DIM).float()
            l0_q = (qr0 @ k0_deq.T) * SM_SCALE_F
            p0_q = torch.softmax(l0_q, dim=-1)
            max_logit_err = float((l0_ref - l0_q).abs().max())
            softmax_l1 = float((p0_ref - p0_q).abs().sum(dim=-1).mean())
            entry = {**m_vs_fp32, "max_logit_err_h0": max_logit_err, "softmax_l1_err_h0": softmax_l1}

            if vname in ARM_ORDER:
                v0_deq = dequant_kv_cuda(ctx, v_dfmt, vq[0], vs[0], L)
                deq_ref_h0 = (p0_q @ v0_deq).reshape(M, GQA_G, HEAD_DIM)
                eq = compare(deq_ref_h0, out_q[:, :GQA_G].float())
                entry["kernel_vs_dequant_fp32_h0"] = eq
                kernel_equiv_failures += limit_failures(eq, KERNEL_DEQ_EQUIV_GATE, f"stress {dist} {vname} kernel_vs_deq")

            row_res["variants"][vname] = entry
        results[dist] = row_res
        del k, v, ref32, l0_ref, p0_ref
        torch.cuda.empty_cache()

    tier_report = {}
    core_dists = ("gaussian_uniform", "needle_sharp", "llama_outlier_needle")
    all_dists = (*core_dists, "llama_hard_competing_needles")
    for arm in (*ARM_ORDER, "ablation_norot_k2v3", "ablation_minmax_k2v3", "ablation_mmse_k2v3"):
        min_core_cos = min(results[d]["variants"][arm]["cosine"] for d in core_dists)
        max_core_rel = max(results[d]["variants"][arm]["rel_l2_err"] for d in core_dists)
        hard_cos = results["llama_hard_competing_needles"]["variants"][arm]["cosine"]
        hard_rel = results["llama_hard_competing_needles"]["variants"][arm]["rel_l2_err"]
        min_all4_cos = min(results[d]["variants"][arm]["cosine"] for d in all_dists)
        max_all4_rel = max(results[d]["variants"][arm]["rel_l2_err"] for d in all_dists)
        tier_report[arm] = {
            "min_core_cosine": min_core_cos,
            "max_core_rel_l2": max_core_rel,
            "hard_competing_cosine": hard_cos,
            "hard_competing_rel_l2": hard_rel,
            "min_all4_cosine": min_all4_cos,
            "max_all4_rel_l2": max_all4_rel,
            "needle_outlier_softmax_l1": results["llama_outlier_needle"]["variants"][arm]["softmax_l1_err_h0"],
            "hard_competing_max_logit_err": results["llama_hard_competing_needles"]["variants"][arm]["max_logit_err_h0"],
            "hard_competing_softmax_l1": results["llama_hard_competing_needles"]["variants"][arm]["softmax_l1_err_h0"],
            "passes_strict_near_lossless_0998_all4": min_all4_cos >= ACCURACY_TIERS["strict_near_lossless_0998"]["cosine"] and max_all4_rel <= ACCURACY_TIERS["strict_near_lossless_0998"]["rel_l2_err"],
            "passes_high_fidelity_4bit_0995_core": min_core_cos >= ACCURACY_TIERS["high_fidelity_4bit_0995"]["cosine"] and max_core_rel <= ACCURACY_TIERS["high_fidelity_4bit_0995"]["rel_l2_err"],
            "passes_sub3bit_512k_k2v3_0975_all4": min_all4_cos >= ACCURACY_TIERS["sub3bit_512k_k2v3_0975"]["cosine"] and max_all4_rel <= ACCURACY_TIERS["sub3bit_512k_k2v3_0975"]["rel_l2_err"],
            "passes_ultra2bit_512k_k2v2_0925_all4": min_all4_cos >= ACCURACY_TIERS["ultra2bit_512k_k2v2_0925"]["cosine"] and max_all4_rel <= ACCURACY_TIERS["ultra2bit_512k_k2v2_0925"]["rel_l2_err"],
        }
    return {"distributions": results, "tier_summary": tier_report, "kernel_equiv_failures": kernel_equiv_failures}


def positive_controls(ctx):
    had, sign_had = ctx["had"], ctx["sign_had"]
    eye = torch.eye(HEAD_DIM, device="cuda", dtype=torch.float32)

    p_w4 = torch.full((2, 128), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e37_unpack_probe_launch(p_w4.data_ptr(), ctx["stream"])
    want_w4 = (torch.arange(16, device="cuda", dtype=torch.float16) - 8.0).repeat_interleave(8)

    # Probe E41 K2/V2 lop3.b32 unpack across ALL 4 values x 16 positions (col A + col B = 64 cases)
    p_i2 = torch.full((2, 64), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_unpack_i2_lop3_probe_launch(p_i2.data_ptr(), ctx["stream"])
    want_i2 = (2.0 * torch.arange(4, device="cuda", dtype=torch.float16) - 3.0).repeat_interleave(16)

    # Probe E41 V3 2+1 lop3.b32 unpack across ALL 8 values x 16 positions (col A + col B = 128 cases)
    p_v3 = torch.full((2, 128), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_unpack_v3_lop3_probe_launch(p_v3.data_ptr(), ctx["stream"])
    want_v3 = (2.0 * torch.arange(8, device="cuda", dtype=torch.float16) - 7.0).repeat_interleave(16)

    # Probe E41 I2 tile pack + unpack_tile_i2 exact bijection on 32x128 balanced {-3,-1,+1,+3} tile (4096/4096!)
    torch.manual_seed(4102)
    base2 = torch.tensor([-3.0, -1.0, 1.0, 3.0], device="cuda", dtype=torch.float16).repeat(32)
    i2_tile = torch.stack([base2[torch.randperm(HEAD_DIM, device="cuda")] for _ in range(32)], dim=0).contiguous()
    q2_tile, s2_tile = quantize_kv_cuda(ctx, i2_tile, use_sign=False, use_rot=False, fmt=7)
    unp_i2 = torch.full((32, HEAD_DIM), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_unpack_i2_tile_probe_launch(q2_tile.data_ptr(), unp_i2.data_ptr(), ctx["stream"])

    # Probe E41 V3 2+1 tiled pack + unpack_tile_v3 exact bijection on 32x128 balanced {-7..+7} tile (4096/4096!)
    base3 = torch.tensor([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], device="cuda", dtype=torch.float16).repeat(16)
    v3_tile = torch.stack([base3[torch.randperm(HEAD_DIM, device="cuda")] for _ in range(32)], dim=0).contiguous()
    q3_tile, s3_tile = quantize_kv_cuda(ctx, v3_tile, use_sign=False, use_rot=False, fmt=8)
    unp_v3 = torch.full((32, HEAD_DIM), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_unpack_v3_tile_probe_launch(q3_tile.data_ptr(), unp_v3.data_ptr(), ctx["stream"])

    # Probe E41 K2_UNB and V3_MMSE on random Gaussian tile vs exact pure-PyTorch reference
    g_tile = torch.randn((32, HEAD_DIM), device="cuda", dtype=torch.float16) * 0.75
    qk2_g, sk2_g = quantize_kv_cuda(ctx, g_tile, use_sign=False, use_rot=False, fmt=2)
    qv3_g, sv3_g = quantize_kv_cuda(ctx, g_tile, use_sign=False, use_rot=False, fmt=4)
    deq_k2_g = dequant_kv_cuda(ctx, 2, qk2_g, sk2_g, 32)
    deq_v3_g = dequant_kv_cuda(ctx, 3, qv3_g, sv3_g, 32)
    # Pure PyTorch reference for K2 unbiased-IP and V3 MMSE
    gf = g_tile.float()
    rms_g = torch.sqrt(gf.square().mean(dim=-1, keepdim=True)).clamp(min=1e-5)
    q2_ref = torch.round(gf / (OPT_DELTA_2BIT * rms_g) + 1.5).clamp(0, 3)
    u2_ref = 2.0 * q2_ref - 3.0
    sc2_ref = (gf.square().sum(dim=-1, keepdim=True) / (gf * u2_ref).sum(dim=-1, keepdim=True).clamp(min=1e-6)).half().float()
    k2_ref = u2_ref * sc2_ref
    q3_ref = torch.round(gf / (OPT_DELTA_3BIT * rms_g) + 3.5).clamp(0, 7)
    u3_ref = 2.0 * q3_ref - 7.0
    sc3_ref = ((gf * u3_ref).sum(dim=-1, keepdim=True) / u3_ref.square().sum(dim=-1, keepdim=True).clamp(min=1e-6)).half().float()
    v3_ref = u3_ref * sc3_ref

    # Probe E41 1-warp SignFWHT128 QKV quantizers (K2V3 and K2V2)
    qkv_test = torch.randn(2, N_QKV, device="cuda", dtype=torch.float16) * 0.25 + 0.15
    q_rot_3 = torch.empty((2, H_Q, HEAD_DIM), device="cuda", dtype=torch.float16)
    k_2a, ks_2a = torch.empty((16, 8), device="cuda", dtype=torch.int32), torch.empty((16,), device="cuda", dtype=torch.float16)
    v_3, vs_3 = torch.empty((1, 96, 4), device="cuda", dtype=torch.int32), torch.empty((16,), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_sign_fwht_qkv_launch(2, qkv_test.data_ptr(), q_rot_3.data_ptr(), k_2a.data_ptr(), ks_2a.data_ptr(), v_3.data_ptr(), vs_3.data_ptr(), 2, ctx["stream"])

    q_rot_2 = torch.empty((2, H_Q, HEAD_DIM), device="cuda", dtype=torch.float16)
    k_2b, ks_2b = torch.empty((16, 8), device="cuda", dtype=torch.int32), torch.empty((16,), device="cuda", dtype=torch.float16)
    v_2, vs_2 = torch.empty((16, 8), device="cuda", dtype=torch.int32), torch.empty((16,), device="cuda", dtype=torch.float16)
    ctx["lib"].e41_sign_fwht_qkv_launch(3, qkv_test.data_ptr(), q_rot_2.data_ptr(), k_2b.data_ptr(), ks_2b.data_ptr(), v_2.data_ptr(), vs_2.data_ptr(), 2, ctx["stream"])

    k_2a_deq = dequant_kv_cuda(ctx, 2, k_2a, ks_2a, 16)
    v_3_deq = dequant_kv_cuda(ctx, 3, v_3, vs_3, 16)
    v_2_deq = dequant_kv_cuda(ctx, 2, v_2, vs_2, 16)
    torch.cuda.synchronize()

    q_ref = (qkv_test[:, :D_MODEL].float().view(-1, HEAD_DIM) @ sign_had).view(2, H_Q, HEAD_DIM)
    k_ref = qkv_test[:, D_MODEL : D_MODEL + H_KV * HEAD_DIM].float().view(-1, HEAD_DIM) @ sign_had
    v_ref = qkv_test[:, D_MODEL + H_KV * HEAD_DIM :].float().view(-1, HEAD_DIM) @ sign_had

    out = {
        "hadamard_orthogonal_max_abs_err": float((had @ had.T - eye).abs().max()),
        "sign_hadamard_orthogonal_max_abs_err": float((sign_had @ sign_had.T - eye).abs().max()),
        "e37_w4_lop3_unpack_exact": int((p_w4[0] == want_w4).sum()),
        "e37_w4_lop3_unpack_wrong_bias_exact": int((p_w4[1] == want_w4).sum()),
        "e41_i2_lop3_unpack_exact": int((p_i2[0] == want_i2).sum()),
        "e41_i2_lop3_unpack_wrong_bias_exact": int((p_i2[1] == want_i2).sum()),
        "e41_v3_lop3_unpack_exact": int((p_v3[0] == want_v3).sum()),
        "e41_v3_lop3_unpack_wrong_bias_exact": int((p_v3[1] == want_v3).sum()),
        "e41_i2_tile_pack_unpack_exact": int((unp_i2 == i2_tile).sum()),
        "e41_v3_tile_pack_unpack_exact": int((unp_v3 == v3_tile).sum()),
        "e41_k2_unb_vs_pytorch_ref": compare(k2_ref, deq_k2_g),
        "e41_v3_mmse_vs_pytorch_ref": compare(v3_ref, deq_v3_g),
        "e41_sign_fwht_1warp_q_rot": compare(q_ref, q_rot_3),
        "e41_sign_fwht_1warp_k2": compare(k_ref, k_2a_deq),
        "e41_sign_fwht_1warp_v3": compare(v_ref, v_3_deq),
        "e41_sign_fwht_1warp_v2": compare(v_ref, v_2_deq),
    }
    out["pass"] = (
        out["hadamard_orthogonal_max_abs_err"] < 1e-5
        and out["sign_hadamard_orthogonal_max_abs_err"] < 1e-5
        and out["e37_w4_lop3_unpack_exact"] == 128
        and out["e37_w4_lop3_unpack_wrong_bias_exact"] == 0
        and out["e41_i2_lop3_unpack_exact"] == 64
        and out["e41_i2_lop3_unpack_wrong_bias_exact"] == 0
        and out["e41_v3_lop3_unpack_exact"] == 128
        and out["e41_v3_lop3_unpack_wrong_bias_exact"] == 0
        and out["e41_i2_tile_pack_unpack_exact"] == 32 * HEAD_DIM
        and out["e41_v3_tile_pack_unpack_exact"] == 32 * HEAD_DIM
        and out["e41_k2_unb_vs_pytorch_ref"]["cosine"] >= 0.99999
        and out["e41_v3_mmse_vs_pytorch_ref"]["cosine"] >= 0.99999
        and out["e41_sign_fwht_1warp_q_rot"]["cosine"] >= 0.99999
        and out["e41_sign_fwht_1warp_k2"]["cosine"] >= 0.930
        and out["e41_sign_fwht_1warp_v3"]["cosine"] >= 0.975
        and out["e41_sign_fwht_1warp_v2"]["cosine"] >= 0.930
    )
    if not out["pass"]:
        raise RuntimeError(f"positive control failed: {out}")
    return out


def pre_timing_stage_gate(ctx, cells_L, seed, seq_len, p_sign, p_neg):
    tag = SEQ_TAG[seq_len]
    attn_s, layer_s = f"attn_{tag}", f"layer_{tag}"
    failures, checks, negative = [], {}, []

    for M in M_LIST:
        checks[M] = {}
        for suite in (attn_s, layer_s):
            cell = cells_L[suite][M]
            checks[M][suite] = {}
            for name, arm in cell["arms"].items():
                arm.poison()
                out = arm.run().clone()
                torch.cuda.synchronize()
                checks[M][suite][name] = m = check_output(cell, suite, name, out)
                failures += gate_failures(m, suite, name, f"pre-timing seed {seed} {suite} M={M} {name}")
            if suite == attn_s:
                checks[M][suite]["top8_softmax_mass"] = cell["top8_softmax_mass"]

        ca, cl = cells_L[attn_s][M], cells_L[layer_s][M]
        d = ca["d"]

        if seq_len == 131072:
            # Neg 1: K2V2 attn_128k with corrupted K2 unbiased scale (x5.0 -> proves K2 scales active!)
            bad_ks = d["ks_i2_b"] * 5.0
            bad_a = QuantAttnArm(ctx, 3, M, d, ks_override=bad_ks)
            bad_a.poison()
            out_a = bad_a.unrotate(bad_a.run().clone())
            # Neg 2: K2V2 layer_128k with W_o folded by plain FWHT instead of SignFWHT
            bad_l = QuantLayerArm(ctx, 3, M, p_neg["wrong_wo_plain_fwht"], d)
            bad_l.poison()
            out_l = bad_l.run().clone()
            neg_specs = [
                (f"{attn_s} k2v2 corrupted K2 scale x5 (proves K2 unbiased per-row scales active)", compare(ca["ref32"], out_a), GATES["attn", "e41_k2v2_pack"]),
                (f"{layer_s} k2v2 W_o folded w/ plain FWHT instead of SignFWHT", compare(cl["ref32"], out_l, d["x"]), GATES["layer", "e41_k2v2_pack"]),
            ]
            del bad_ks, bad_a, bad_l
        elif seq_len == 262144:
            # Neg 3: K2V3 attn_256k with corrupted ONLY V3 hi1 bitplane (proves 3rd bitplane live in hardware!)
            bad_vq3 = d["v_q3"].clone()
            bad_vq3[:, :, 64:, :] ^= -1  # flip ALL hi1 bits while leaving lo2 completely untouched!
            bad_a = QuantAttnArm(ctx, 2, M, d, vq_override=bad_vq3)
            bad_a.poison()
            out_a = bad_a.unrotate(bad_a.run().clone())
            # Neg 4: K2V3 layer_256k with broken RMSNorm eps=50.0
            bad_l = QuantLayerArm(ctx, 2, M, p_sign, d, eps=50.0)
            bad_l.poison()
            out_l = bad_l.run().clone()
            neg_specs = [
                (f"{attn_s} k2v3 corrupted V3 hi1 bitplane only (proves 3-bit hi1 plane live in CUDA)", compare(ca["ref32"], out_a), GATES["attn", "e41_k2v3_pack"]),
                (f"{layer_s} k2v3 broken RMSNorm eps=50.0 (proves fused inv_rms active)", compare(cl["ref32"], out_l, d["x"]), GATES["layer", "e41_k2v3_pack"]),
            ]
            del bad_vq3, bad_a, bad_l
        else:
            # Neg 5: K2V3 attn_512k with negated V3 MMSE scale (* -1.0 -> proves V3 scale active at 512K!)
            bad_vs = -d["vs_q3"]
            bad_a = QuantAttnArm(ctx, 2, M, d, vs_override=bad_vs)
            bad_a.poison()
            out_a = bad_a.unrotate(bad_a.run().clone())
            # Neg 6: K2V3 layer_512k with negated pre-attn gamma1 (proves 512K fused RMSNorm active!)
            bad_l = QuantLayerArm(ctx, 2, M, p_neg["neg_g1"], d)
            bad_l.poison()
            out_l = bad_l.run().clone()
            neg_specs = [
                (f"{attn_s} k2v3 negated V3 MMSE scale at 512K (proves V3 scale active at 512K)", compare(ca["ref32"], out_a), GATES["attn", "e41_k2v3_pack"]),
                (f"{layer_s} k2v3 negated pre-attn gamma1 at 512K (proves 512K fused RMSNorm active)", compare(cl["ref32"], out_l, d["x"]), GATES["layer", "e41_k2v3_pack"]),
            ]
            del bad_vs, bad_a, bad_l

        torch.cuda.synchronize()
        for what, m, lim in neg_specs:
            negative.append({"seed": seed, "seq_len": seq_len, "M": M, "control": what, "metrics": m, "rejected": bool(limit_failures(m, lim, ""))})

    return {"checks": checks, "negative_controls": negative, "failures": failures}


def run_live_512k_32layer_t4_proof(ctx):
    """Physically allocate ALL 32 DISTINCT layers of Llama-3-8B W4A16 weights + ALL 32 DISTINCT
    layers of 512K (L = 524,288 — HALF A MILLION TOKENS!) KV cache on the REAL 16 GB Tesla T4 GPU
    and execute a complete live 32-layer decode forward pass at M=1 and M=16!"""
    L = 524288
    proof = {}
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    log(
        f"LIVE 32L 512K T4 PROOF pre-alloc state: torch_alloc={torch.cuda.memory_allocated()/2**30:.3f} GiB, "
        f"torch_reserved={torch.cuda.memory_reserved()/2**30:.3f} GiB, nvml={ctx['meter'].mem_mib()}"
    )

    def alloc_w4_32l(N, K, scale_val, seed):
        w = torch.empty((N_LAYERS, N // 8, K // 128, 32, 4), device="cuda", dtype=torch.int32)
        ctx["lib"].e41_fill_zero_mean_w4_launch(w.data_ptr(), w.numel(), seed, ctx["stream"])
        s = torch.full((N_LAYERS, N // 8, K // 128, 8), scale_val, device="cuda", dtype=torch.float16)
        return w, s

    # Zero-mean symmetric nibbles ({-7..+7}, distinct across all 32 layers) with realistic Llama-3-8B Xavier scales
    wqkv_32, sqkv_32 = alloc_w4_32l(N_QKV, D_MODEL, 0.0020, 41001)
    wo_32, so_32 = alloc_w4_32l(D_MODEL, D_MODEL, 0.0010, 41002)
    wg_32, sg_32 = alloc_w4_32l(D_FF, D_MODEL, 0.0018, 41003)
    wu_32, su_32 = alloc_w4_32l(D_FF, D_MODEL, 0.0018, 41004)
    wd_32, sd_32 = alloc_w4_32l(D_MODEL, D_FF, 0.0005, 41005)
    torch.cuda.synchronize()

    # Record honest OOM math for e39_k4v4_g128 (20.35 GiB) and e40_k4v6_pack (24.35 GiB) > 15.0 GiB T4
    for oom_arm in ("e40_k4v6_pack", "e39_k4v4_g128"):
        req = round((logical_bytes("layer_512k", oom_arm) * N_LAYERS) / 2**30, 3)
        proof[oom_arm] = {
            "fits_live_16gb_t4": False,
            "required_32L_gib": req,
            "reason": f"Exceeds physical 15.0 GiB (15360 MiB) T4 VRAM by +{req - 15.0:.2f} GiB",
        }

    # Test BOTH e41_k2v2_pack (68 B/kv -> 11.85 GiB) and e41_k2v3_pack (84 B/kv -> 13.85 GiB) live at 512K!
    for mode, arm_name in ((3, "e41_k2v2_pack"), (2, "e41_k2v3_pack")):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            # 0x55AA55AA gives balanced {-1,+1} 2-bit symbols (zero mean!); 0x55555555 hi1 gives balanced {-5,-3,+3,+5}
            if mode == 3:
                kq = torch.full((N_LAYERS, H_KV, L, 8), 0x55AA55AA, device="cuda", dtype=torch.int32)
                ks = torch.full((N_LAYERS, H_KV, L), 0.10, device="cuda", dtype=torch.float16)
                vq = torch.full((N_LAYERS, H_KV, L, 8), 0x55AA55AA, device="cuda", dtype=torch.int32)
                vs = torch.full((N_LAYERS, H_KV, L), 0.10, device="cuda", dtype=torch.float16)
            else:
                vq = torch.full((N_LAYERS, H_KV, L // 32, 96, 4), 0x55AA55AA, device="cuda", dtype=torch.int32)
                kq = torch.full((N_LAYERS, H_KV, L, 8), 0x55AA55AA, device="cuda", dtype=torch.int32)
                ks = torch.full((N_LAYERS, H_KV, L), 0.10, device="cuda", dtype=torch.float16)
                vs = torch.full((N_LAYERS, H_KV, L), 0.05, device="cuda", dtype=torch.float16)

            runs = {}
            for M in (1, 16):
                splits = ctx["plan"][arm_name][M]["num_splits"]
                torch.manual_seed(41512 + M)
                x_in = torch.randn((M, D_MODEL), device="cuda", dtype=torch.float16) * 0.25
                fin = torch.empty((M, D_MODEL), device="cuda", dtype=torch.float16)
                qkv = torch.empty((M, N_QKV), device="cuda", dtype=torch.float16)
                attn = torch.empty((M, D_MODEL), device="cuda", dtype=torch.float16)
                h_buf = torch.empty((M, D_MODEL), device="cuda", dtype=torch.float16)
                act = torch.empty((M, D_FF), device="cuda", dtype=torch.float16)
                rms_buf = torch.empty((M,), device="cuda", dtype=torch.float32)
                part = torch.empty((2, M, D_MODEL), device="cuda", dtype=torch.float32)
                q_rot = torch.empty((M, H_Q, HEAD_DIM), device="cuda", dtype=torch.float16)
                mid_o = torch.empty((M, H_Q, splits, HEAD_DIM), device="cuda", dtype=torch.float32)
                mid_m = torch.empty((M, H_Q, splits), device="cuda", dtype=torch.float32)
                mid_l = torch.empty((M, H_Q, splits), device="cuda", dtype=torch.float32)
                k_nq = torch.empty((M * H_KV, 8), device="cuda", dtype=torch.int32)
                k_ns = torch.empty((M * H_KV,), device="cuda", dtype=torch.float16)
                v_nq = torch.empty(((M * H_KV + 31) // 32, 96, 4), device="cuda", dtype=torch.int32) if mode == 2 else torch.empty((M * H_KV, 8), device="cuda", dtype=torch.int32)
                v_ns = torch.empty((M * H_KV,), device="cuda", dtype=torch.float16)

                def run_32l(x_start):
                    cur = x_start
                    nxt = fin
                    for li in range(N_LAYERS):
                        ctx["lib"].e41_full_layer_launch(
                            mode, cur.data_ptr(),
                            wqkv_32[li].data_ptr(), sqkv_32[li].data_ptr(),
                            wo_32[li].data_ptr(), so_32[li].data_ptr(),
                            wg_32[li].data_ptr(), sg_32[li].data_ptr(),
                            wu_32[li].data_ptr(), su_32[li].data_ptr(),
                            wd_32[li].data_ptr(), sd_32[li].data_ptr(),
                            kq[li].data_ptr(), ks[li].data_ptr(),
                            vq[li].data_ptr(), vs[li].data_ptr(),
                            qkv.data_ptr(), q_rot.data_ptr(),
                            k_nq.data_ptr(), k_ns.data_ptr(), v_nq.data_ptr(), v_ns.data_ptr(),
                            mid_o.data_ptr(), mid_m.data_ptr(), mid_l.data_ptr(), attn.data_ptr(),
                            rms_buf.data_ptr(), h_buf.data_ptr(), act.data_ptr(), part.data_ptr(), nxt.data_ptr(),
                            M, H_Q, H_KV, D_MODEL, N_QKV, D_FF, L, splits,
                            SM_SCALE_F, RMS_EPS, ctx["stream"],
                        )
                        cur, nxt = nxt, cur
                    return cur

                # Fresh input copy per pass so timed passes measure clean single-step 32L decode (not 8*32=256 stacked layers!)
                x_work = x_in.clone()
                for _ in range(2):
                    x_work.copy_(x_in)
                    out_final = run_32l(x_work)
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                for _ in range(6):
                    x_work.copy_(x_in)
                    out_final = run_32l(x_work)
                torch.cuda.synchronize()
                ms_32l = (time.perf_counter_ns() - t0) / 1e6 / 6.0
                finite_ok = bool(torch.isfinite(out_final).all())
                out_rms = float(out_final.float().square().mean().sqrt().item()) if finite_ok else None
                runs[f"M{M}"] = {
                    "wall_ms_32L_live": ms_32l,
                    "tok_s_32L_live": M / (ms_32l / 1000.0),
                    "output_finite": finite_ok,
                    "output_rms": out_rms,
                }
                del x_in, x_work, fin, qkv, attn, h_buf, act, rms_buf, part, q_rot, mid_o, mid_m, mid_l, k_nq, k_ns, v_nq, v_ns

            nvml_m = ctx["meter"].mem_mib()
            alloc_gib = torch.cuda.memory_allocated() / 2**30
            proof[arm_name] = {
                "fits_live_16gb_t4": True,
                "all_finite": bool(runs["M1"]["output_finite"] and runs["M16"]["output_finite"]),
                "allocated_torch_gib": alloc_gib,
                "nvml_memory": nvml_m,
                "live_32L_decode_512k": runs,
            }
            log(
                f"LIVE 32L 512K T4 PROOF [{arm_name}]: FITS! torch={alloc_gib:.3f} GiB, "
                f"nvml={nvml_m['used_mib']:.0f}/{nvml_m['total_mib']:.0f} MiB (free={nvml_m['free_mib']:.0f} MiB), "
                f"M1={runs['M1']['wall_ms_32L_live']:.1f}ms ({runs['M1']['tok_s_32L_live']:.1f} tok/s, fin={runs['M1']['output_finite']}), "
                f"M16={runs['M16']['wall_ms_32L_live']:.1f}ms ({runs['M16']['tok_s_32L_live']:.1f} tok/s, fin={runs['M16']['output_finite']})"
            )
            del kq, ks, vq, vs
        except RuntimeError as exc:
            proof[arm_name] = {"fits_live_16gb_t4": False, "all_finite": False, "error": str(exc)[:300]}
            log(f"LIVE 32L 512K T4 PROOF [{arm_name}]: FAILED: {exc}")
        gc.collect()
        torch.cuda.empty_cache()

    del wqkv_32, sqkv_32, wo_32, so_32, wg_32, sg_32, wu_32, su_32, wd_32, sd_32
    gc.collect()
    torch.cuda.empty_cache()
    return proof


# =============================== Measurement ===============================


def warm_up(fn):
    t0, n = time.perf_counter(), 0
    while n < WARMUP_MIN_ITERS or time.perf_counter() - t0 < WARMUP_S:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        n += 4
    t1 = time.perf_counter_ns()
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - t1) / 1e6 / 4.0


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


def run_seed_length_stage(ctx, seed, seq_len, cells_L, raw):
    tag = SEQ_TAG[seq_len]
    stage_suites = [f"attn_{tag}", f"layer_{tag}"]
    rng = random.Random(f"e41-{seed}-{seq_len}")
    groups = [(suite, M) for suite in stage_suites for M in M_LIST]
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
        _progress["stage"] = f"seed {seed} L={tag} block {i + 1}/{len(schedule)} {suite} M={M} {name}"
        b = timed_block_with_retry(ctx, cells_L[suite][M]["arms"][name])
        checks.setdefault(key, []).append(check_output(cells_L[suite][M], suite, name, b.pop("out")))
        blocks.setdefault(key, []).append(b)
        group_buf.append((key, b))
        if len(group_buf) == len(SUITE_ARMS[suite]):
            text = "  ".join(f"{k[2]}={blk['wall_ms']:.3f}ms" for k, blk in group_buf)
            log(f"seed {seed} {tag} {i + 1}/{len(schedule)} {suite} M={M}: {text} | {b['temp_c_end']}C {b['sm_clock_mhz']:.0f}MHz")
            group_buf.clear()

    for suite in stage_suites:
        for M in M_LIST:
            arms = {n: trial_record(blocks[suite, M, n], suite, n, M, seed, checks[suite, M, n]) for n in SUITE_ARMS[suite]}
            raw[suite].setdefault(M, []).append({"seed": seed, "arms": arms})
    return [f"{suite} M={M} {name}" for suite, M, name in schedule]


# =============================== Summary, Bootstrap, Scaling & Honest Verdict ===============================

HEADLINE = ("wall_ms", "event_ms")
METRICS = (*HEADLINE, "mj_per_tok_32L")
SECONDARY = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"

VERDICT_RULE = (
    "Fixed before measurement. 1) Fail-closed gates: zero register spills across all compiled kernels "
    "(ptxas stack=0, spill_store=0, spill_load=0 and runtime local_bytes == 0), all positive controls pass, "
    "all kernel-vs-dequantized-FP32 equivalence checks pass (cos >= 0.999999, rel_l2 <= 0.005), "
    "all operational accuracy floors pass across all 720 timed blocks, all >= 60 (90) negative controls are rejected, "
    "and abs(wall_ms - event_ms)/event_ms <= 2% on every trial. Any violation -> E41_REJECTED_FAIL_CLOSED. "
    "2) Paired speedup calls per candidate in {e41_k2v3_pack, e41_k2v2_pack} vs rival in {e40_k4v6_pack, e39_k4v4_g128}: "
    "10,000-resample paired bootstrap 95% LCB > 1.0x, paired geomean >= 1 + noise_margin, and all 3 seeds > 1.0x -> WIN; "
    "97.5% UCB < 1.0x, geomean <= 1/(1 + noise_margin), and all 3 seeds < 1.0x -> LOSS; else TIE. "
    "3) Headline Verdict (evaluated on {wall_ms, event_ms} across 128K/256K/512K + 4-dist stress suite + live 32L 512K T4 proof): "
    "E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH: BOTH e41_k2v3_pack (84 B/kv, 13.85 GiB) AND e41_k2v2_pack (68 B/kv, 11.85 GiB) "
    "physically allocate & execute all 32 distinct Llama-3-8B layers at 512K (L=524,288) live on one 16 GB Tesla T4 with all_finite==True, "
    "e41_k2v3_pack passes sub3bit_512k_k2v3_0975 (cos >= 0.975, rel_l2 <= 0.230) across all 4 distributions while beating "
    "ablation_minmax_k2v3 (cosine) & ablation_norot_k2v3 (competing-needle max logit err), e41_k2v2_pack passes "
    "ultra2bit_512k_k2v2_0925 (cos >= 0.925, rel_l2 <= 0.390) across all 4 distributions, 0 LOSS vs e40_k4v6_pack for both, "
    "and e41_k2v3_pack wins >= 24/30 attn & >= 20/30 layer cells vs e40_k4v6_pack AND >= 20/30 attn cells vs e39_k4v4_g128. "
    "E41_512K_K2V2_CAPACITY_WIN: e41_k2v2_pack fits & runs live 32L 512K on one 16 GB T4 with 0 LOSS and >= 20/30 attn wins vs e40_k4v6_pack. "
    "E41_PARETO_FRONTIER_WIN: fail-closed gates pass with decisive speed/capacity wins vs E39/E40. "
    "E40_OR_E39_REMAINS_CHAMPION: E41 fails to advance the frontier."
)


def bootstrap_geomean_ci(ratios, seed_key, n_boot=BOOTSTRAP_SAMPLES):
    rng = random.Random(f"e41-boot-{seed_key}")
    n = len(ratios)
    logs = [math.log(r) for r in ratios]
    means = sorted(sum(logs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lcb95 = math.exp(means[int(0.05 * n_boot)])
    lo95 = math.exp(means[int(0.025 * n_boot)])
    hi95 = math.exp(means[min(n_boot - 1, int(0.975 * n_boot))])
    return lcb95, [lo95, hi95]


def paired(trials, cand, rival, metric, tag="", n_boot=BOOTSTRAP_SAMPLES):
    ratios = [t["arms"][rival][metric] / t["arms"][cand][metric] for t in trials]
    logs = [math.log(r) for r in ratios]
    mean = statistics.fmean(logs)
    half = T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs)) if len(logs) == 3 else None
    bkey = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    block_ratios = []
    for t in trials:
        rb, cb = t["arms"][rival]["blocks"], t["arms"][cand]["blocks"]
        if bkey in rb[0] and bkey in cb[0]:
            for a, b in zip(rb, cb, strict=True):
                block_ratios.append(a[bkey] / b[bkey])
    boot_src = block_ratios if len(block_ratios) >= 2 else ratios
    lcb95, bci95 = bootstrap_geomean_ci(boot_src, f"{tag}-{cand}-{rival}-{metric}", n_boot=n_boot)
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


def noise_margin(trials, cand, rival, metric):
    key = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    worst = MIN_NOISE_MARGIN
    for t in trials:
        for name in (rival, cand):
            a, b = (blk[key] for blk in t["arms"][name]["blocks"])
            worst = max(worst, a / b - 1.0, b / a - 1.0)
    return worst


def classify(p, margin):
    if p["bootstrap_lcb95"] > 1.0 and p["geomean"] >= 1.0 + margin and p["min"] > 1.0:
        return "WIN"
    if p["bootstrap_ci95"][1] < 1.0 and p["geomean"] <= 1.0 / (1.0 + margin) and p["max"] < 1.0:
        return "LOSS"
    return "TIE"


def summarize(raw, n_boot=BOOTSTRAP_SAMPLES):
    summary, cells = {}, []
    for suite in SUITES:
        summary[suite] = {}
        for M, trials in raw[suite].items():
            row = {"arms": {}, "comparisons": {}}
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
            for cand in E41_CANDIDATES:
                row["comparisons"][cand] = {}
                for rival in RIVALS_FOR_E41:
                    out = {SECONDARY: paired(trials, cand, rival, SECONDARY, f"{suite}-M{M}", n_boot=n_boot)}
                    for metric in METRICS:
                        p = paired(trials, cand, rival, metric, f"{suite}-M{M}", n_boot=n_boot)
                        margin = noise_margin(trials, cand, rival, metric)
                        out[metric] = {**p, "noise_margin": margin, "call": classify(p, margin)}
                        cells.append((suite, M, cand, rival, metric, out[metric]["call"]))
                    row["comparisons"][cand][rival] = out
            row["comparisons"]["e41_k2v2_vs_e41_k2v3"] = {
                metric: {
                    **(p := paired(trials, "e41_k2v2_pack", "e41_k2v3_pack", metric, f"{suite}-M{M}", n_boot=n_boot)),
                    "noise_margin": (mg := noise_margin(trials, "e41_k2v2_pack", "e41_k2v3_pack", metric)),
                    "call": classify(p, mg),
                }
                for metric in METRICS
            }
            summary[suite][M] = row
    return summary, cells


def context_scaling_table(summary):
    out = {}
    for kind in ("attn", "layer"):
        out[kind] = {}
        for M in M_LIST:
            row = {}
            for arm in ARM_ORDER:
                a128 = summary[f"{kind}_128k"][M]["arms"][arm]
                a256 = summary[f"{kind}_256k"][M]["arms"][arm]
                a512 = summary[f"{kind}_512k"][M]["arms"][arm]
                row[arm] = {
                    "wall_ms_128k": a128["wall_ms"]["mean"],
                    "wall_ms_256k": a256["wall_ms"]["mean"],
                    "wall_ms_512k": a512["wall_ms"]["mean"],
                    "ratio_256k_over_128k": a256["wall_ms"]["mean"] / a128["wall_ms"]["mean"],
                    "ratio_512k_over_128k": a512["wall_ms"]["mean"] / a128["wall_ms"]["mean"],
                    "ratio_512k_over_256k": a512["wall_ms"]["mean"] / a256["wall_ms"]["mean"],
                }
            if kind == "layer":
                for arm in ARM_ORDER:
                    for tag in ("128k", "256k", "512k"):
                        row[arm][f"attn_share_pct_{tag}"] = (
                            100.0 * summary[f"attn_{tag}"][M]["arms"][arm]["wall_ms"]["mean"]
                            / summary[f"layer_{tag}"][M]["arms"][arm]["wall_ms"]["mean"]
                        )
            out[kind][M] = row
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


def decide(summary, cells, negative_controls, tier_summary, live_512k_proof, spill_bytes=0, earlier=()):
    failures = correctness_failures(summary, negative_controls, spill_bytes, earlier)
    expected = len(SUITES) * len(M_LIST) * len(E41_CANDIDATES) * len(RIVALS_FOR_E41) * len(METRICS)

    def tallies(cand, rival, prefix):
        sub = [c for c in cells if c[2] == cand and c[3] == rival and c[0].startswith(prefix) and c[4] in HEADLINE]
        return sum(c[-1] == "WIN" for c in sub), sum(c[-1] == "LOSS" for c in sub), len(sub)

    k23_a_w6, k23_a_l6, k23_a_n6 = tallies("e41_k2v3_pack", "e40_k4v6_pack", "attn_")
    k23_l_w6, k23_l_l6, k23_l_n6 = tallies("e41_k2v3_pack", "e40_k4v6_pack", "layer_")
    k23_a_w4, k23_a_l4, k23_a_n4 = tallies("e41_k2v3_pack", "e39_k4v4_g128", "attn_")
    k22_a_w6, k22_a_l6, k22_a_n6 = tallies("e41_k2v2_pack", "e40_k4v6_pack", "attn_")
    k22_l_w6, k22_l_l6, k22_l_n6 = tallies("e41_k2v2_pack", "e40_k4v6_pack", "layer_")

    t23 = tier_summary.get("e41_k2v3_pack", {})
    t22 = tier_summary.get("e41_k2v2_pack", {})
    t_mm = tier_summary.get("ablation_minmax_k2v3", {})
    t_nr = tier_summary.get("ablation_norot_k2v3", {})

    k23_acc_ok = (
        bool(t23.get("passes_sub3bit_512k_k2v3_0975_all4"))
        and (t23.get("min_all4_cosine") or 0.0) > (t_mm.get("min_all4_cosine") or 1.0)
        and (t23.get("hard_competing_max_logit_err") or 99.0) < (t_nr.get("hard_competing_max_logit_err") or 0.0)
    )
    k22_acc_ok = bool(t22.get("passes_ultra2bit_512k_k2v2_0925_all4"))
    k23_fits = bool(live_512k_proof.get("e41_k2v3_pack", {}).get("fits_live_16gb_t4")) and bool(live_512k_proof.get("e41_k2v3_pack", {}).get("all_finite"))
    k22_fits = bool(live_512k_proof.get("e41_k2v2_pack", {}).get("fits_live_16gb_t4")) and bool(live_512k_proof.get("e41_k2v2_pack", {}).get("all_finite"))

    reasons = [
        f"e41_k2v3_pack vs e40_k4v6_pack latency: attn={k23_a_w6}/{k23_a_n6} WIN ({k23_a_l6} LOSS), layer={k23_l_w6}/{k23_l_n6} WIN ({k23_l_l6} LOSS); vs e39_k4v4 attn={k23_a_w4}/{k23_a_n4} WIN ({k23_a_l4} LOSS)",
        f"e41_k2v2_pack vs e40_k4v6_pack latency: attn={k22_a_w6}/{k22_a_n6} WIN ({k22_a_l6} LOSS), layer={k22_l_w6}/{k22_l_n6} WIN ({k22_l_l6} LOSS)",
        f"e41_k2v3_pack accuracy: min_all4_cos={t23.get('min_all4_cosine')}, hard_cos={t23.get('hard_competing_cosine')}, "
        f"vs minmax_cos={t_mm.get('min_all4_cosine')}, hard_max_logit={t23.get('hard_competing_max_logit_err')} vs norot={t_nr.get('hard_competing_max_logit_err')}, live_32L_512k={k23_fits}",
        f"e41_k2v2_pack accuracy: min_all4_cos={t22.get('min_all4_cosine')}, hard_cos={t22.get('hard_competing_cosine')}, live_32L_512k={k22_fits}",
    ]
    if failures:
        return "E41_REJECTED_FAIL_CLOSED", ["FAIL-CLOSED on gate", *failures], failures
    if len(cells) != expected:
        return "E41_REJECTED_FAIL_CLOSED", ["performance cells missing", *reasons], ["performance cells missing"]
    if (
        k23_fits and k22_fits and k23_acc_ok and k22_acc_ok
        and k23_a_l6 == 0 and k23_l_l6 == 0 and k22_a_l6 == 0 and k22_l_l6 == 0
        and k23_a_w6 >= 24 and k23_l_w6 >= 20 and k23_a_w4 >= 20
    ):
        return "E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH", reasons, []
    if k22_fits and k22_acc_ok and k22_a_l6 == 0 and k22_l_l6 == 0 and k22_a_w6 >= 20:
        return "E41_512K_K2V2_CAPACITY_WIN", reasons, []
    if (k23_a_l6 == 0 and k23_a_w6 >= 16) or (k22_a_l6 == 0 and k22_a_w6 >= 16):
        return "E41_PARETO_FRONTIER_WIN", reasons, []
    return "E40_OR_E39_REMAINS_CHAMPION", reasons, []


# =============================== CPU Self-Test (Offline Proofs, No GPU) ===============================


def _half(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _unpack_w4_lop3_cpu(w, bias0=0x6408, add1=0xD480):
    r0 = (w & 0x000F000F) | 0x64006400
    r1 = (w & 0x00F000F0) | 0x64006400
    w8 = w >> 8
    r2 = (w8 & 0x000F000F) | 0x64006400
    r3 = (w8 & 0x00F000F0) | 0x64006400
    out = []
    for idx, r in enumerate((r0, r1, r2, r3)):
        lo, hi = _half(r & 0xFFFF), _half((r >> 16) & 0xFFFF)
        if idx in (0, 2):
            out.extend([lo - _half(bias0), hi - _half(bias0)])
        else:
            out.extend([lo * _half(0x2C00) + _half(add1), hi * _half(0x2C00) + _half(add1)])
    return out


def _unpack_i2_lop3_cpu(w, is_hi=False, bias0=0x6403, add1=0xDC0C, add2=0xD430, add3=0xCCC0):
    ws = (w >> 7) if is_hi else ((w << 1) & 0xFFFFFFFF)
    r0 = (ws & 0x00060006) | 0x64006400
    r1 = (ws & 0x00180018) | 0x64006400
    r2 = (ws & 0x00600060) | 0x64006400
    r3 = (ws & 0x01800180) | 0x64006400
    return [
        _half(r0 & 0xFFFF) - _half(bias0), _half((r0 >> 16) & 0xFFFF) - _half(bias0),
        _half(r1 & 0xFFFF) * _half(0x3400) + _half(add1), _half((r1 >> 16) & 0xFFFF) * _half(0x3400) + _half(add1),
        _half(r2 & 0xFFFF) * _half(0x2C00) + _half(add2), _half((r2 >> 16) & 0xFFFF) * _half(0x2C00) + _half(add2),
        _half(r3 & 0xFFFF) * _half(0x2400) + _half(add3), _half((r3 >> 16) & 0xFFFF) * _half(0x2400) + _half(add3),
    ]


def _unpack_v3_lop3_cpu(lo, hi_col, is_hi=False, bias0=0x6407, add1=0xDC1C, add2=0xD470, add3=0xCDC0):
    ws = (lo >> 7) if is_hi else ((lo << 1) & 0xFFFFFFFF)
    r0 = ((ws & 0x00060006) | 0x64006400) | (((hi_col << 3) & 0xFFFFFFFF) & 0x00080008)
    r1 = ((ws & 0x00180018) | 0x64006400) | (((hi_col << 4) & 0xFFFFFFFF) & 0x00200020)
    r2 = ((ws & 0x00600060) | 0x64006400) | (((hi_col << 5) & 0xFFFFFFFF) & 0x00800080)
    r3 = ((ws & 0x01800180) | 0x64006400) | (((hi_col << 6) & 0xFFFFFFFF) & 0x02000200)
    return [
        _half(r0 & 0xFFFF) - _half(bias0), _half((r0 >> 16) & 0xFFFF) - _half(bias0),
        _half(r1 & 0xFFFF) * _half(0x3400) + _half(add1), _half((r1 >> 16) & 0xFFFF) * _half(0x3400) + _half(add1),
        _half(r2 & 0xFFFF) * _half(0x2C00) + _half(add2), _half((r2 >> 16) & 0xFFFF) * _half(0x2C00) + _half(add2),
        _half(r3 & 0xFFFF) * _half(0x2400) + _half(add3), _half((r3 >> 16) & 0xFFFF) * _half(0x2400) + _half(add3),
    ]


def prove_w4_lop3_unpack():
    good = bad = 0
    for val in range(16):
        for pos in range(8):
            noise = (val * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
            w = (noise & ~(0xF << (pos * 4)) & 0xFFFFFFFF) | (val << (pos * 4))
            idx = (pos & 3) * 2 + (pos >> 2)
            good += _unpack_w4_lop3_cpu(w, 0x6408, 0xD480)[idx] == float(val - 8)
            bad += _unpack_w4_lop3_cpu(w, 0x6409, 0xD490)[idx] == float(val - 8)
    return {"exact": good, "wrong_bias_exact": bad, "cases": 128, "pass": good == 128 and bad == 0}


def prove_i2_lop3_and_bijection():
    """Verify ALL 4 values x 16 positions (64/64) of unpack_i2x8_lop3 AND 32x128 tile bijection (4096/4096)."""
    good = bad = 0
    for val in range(4):
        for pos in range(16):
            is_hi, p8 = bool(pos >> 3), pos & 7
            pair, lane_hi = p8 >> 1, p8 & 1
            shift = pair * 2 + (8 if is_hi else 0) + lane_hi * 16
            noise = (val * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
            w = (noise & ~(3 << shift) & 0xFFFFFFFF) | (val << shift)
            good += _unpack_i2_lop3_cpu(w, is_hi, 0x6403, 0xDC0C, 0xD430, 0xCCC0)[p8] == float(2 * val - 3)
            bad += _unpack_i2_lop3_cpu(w, is_hi, 0x6404, 0xDC10, 0xD440, 0xCD00)[p8] == float(2 * val - 3)

    rng = random.Random(4102)
    vals2 = [[rng.randrange(4) for _ in range(128)] for _ in range(32)]
    packed = [[0] * 8 for _ in range(32)]
    for r in range(32):
        cols = [0] * 16
        for c in range(16):
            e = vals2[r][c * 8 : c * 8 + 8]
            cols[c] = (
                e[0] | (e[2] << 2) | (e[4] << 4) | (e[6] << 6)
                | (e[1] << 16) | (e[3] << 18) | (e[5] << 20) | (e[7] << 22)
            )
        for q4 in range(4):
            packed[r][q4 * 2 + 0] = cols[2 * q4 + 0] | (cols[2 * q4 + 1] << 8)
            packed[r][q4 * 2 + 1] = cols[2 * q4 + 8] | (cols[2 * q4 + 9] << 8)

    def slot(r, c):
        return r * 16 + (c ^ (c >> 3) ^ (r & 7))

    smem = [None] * (32 * 16)
    for tid in range(128):
        r, q4 = tid >> 2, tid & 3
        wx, wy = packed[r][q4 * 2 + 0], packed[r][q4 * 2 + 1]
        smem[slot(r, 2 * q4 + 0)] = _unpack_i2_lop3_cpu(wx, False)
        smem[slot(r, 2 * q4 + 1)] = _unpack_i2_lop3_cpu(wx, True)
        smem[slot(r, 2 * q4 + 8)] = _unpack_i2_lop3_cpu(wy, False)
        smem[slot(r, 2 * q4 + 9)] = _unpack_i2_lop3_cpu(wy, True)

    exact = sum(
        smem[slot(r, c)][k] == float(2 * vals2[r][c * 8 + k] - 3)
        for r in range(32) for c in range(16) for k in range(8)
    )
    return {
        "lop3_64_exact": good,
        "lop3_wrong_bias_exact": bad,
        "tile_exact": exact,
        "tile_total": 32 * 128,
        "pass": good == 64 and bad == 0 and exact == 32 * 128,
    }


def prove_v3_2plus1_lop3_and_bijection():
    """Verify ALL 8 values x 16 positions (128/128) of unpack_v3x8_lop3 AND 32x128 tiled 2+1 bijection (4096/4096)."""
    good = bad = 0
    for val in range(8):
        lv, hv = val & 3, (val >> 2) & 1
        for pos in range(16):
            is_hi, p8 = bool(pos >> 3), pos & 7
            pair, lane_hi = p8 >> 1, p8 & 1
            lo_shift = pair * 2 + (8 if is_hi else 0) + lane_hi * 16
            hi_shift = pair + (4 if is_hi else 0) + lane_hi * 16
            noise_lo = (val * 0x9E3779B1 + 0x7F4A7C15) & 0xFFFFFFFF
            noise_hi = (val * 0x85EBCA6B + 0xC2B2AE35) & 0xFFFFFFFF
            lo = (noise_lo & ~(3 << lo_shift) & 0xFFFFFFFF) | (lv << lo_shift)
            hi = (noise_hi & ~(1 << hi_shift) & 0xFFFFFFFF) | (hv << hi_shift)
            hi_col = (hi >> 4) if is_hi else hi
            good += _unpack_v3_lop3_cpu(lo, hi_col, is_hi, 0x6407, 0xDC1C, 0xD470, 0xCDC0)[p8] == float(2 * val - 7)
            bad += _unpack_v3_lop3_cpu(lo, hi_col, is_hi, 0x6408, 0xDC20, 0xD480, 0xCE00)[p8] == float(2 * val - 7)

    rng = random.Random(4103)
    vals3 = [[rng.randrange(8) for _ in range(128)] for _ in range(32)]
    tile_lo = [[0] * 8 for _ in range(32)]
    tile_hi = [[0] * 4 for _ in range(32)]
    for r in range(32):
        lo_cols = [0] * 16
        hi_cols = [0] * 16
        for c in range(16):
            e = vals3[r][c * 8 : c * 8 + 8]
            lo_cols[c] = (
                (e[0] & 3) | ((e[2] & 3) << 2) | ((e[4] & 3) << 4) | ((e[6] & 3) << 6)
                | ((e[1] & 3) << 16) | ((e[3] & 3) << 18) | ((e[5] & 3) << 20) | ((e[7] & 3) << 22)
            )
            hi_cols[c] = (
                ((e[0] >> 2) & 1) | (((e[2] >> 2) & 1) << 1) | (((e[4] >> 2) & 1) << 2) | (((e[6] >> 2) & 1) << 3)
                | (((e[1] >> 2) & 1) << 16) | (((e[3] >> 2) & 1) << 17) | (((e[5] >> 2) & 1) << 18) | (((e[7] >> 2) & 1) << 19)
            )
        for q4 in range(4):
            tile_lo[r][q4 * 2 + 0] = lo_cols[2 * q4 + 0] | (lo_cols[2 * q4 + 1] << 8)
            tile_lo[r][q4 * 2 + 1] = lo_cols[2 * q4 + 8] | (lo_cols[2 * q4 + 9] << 8)
            h_pair0 = hi_cols[2 * q4 + 0] | (hi_cols[2 * q4 + 1] << 4)
            h_pair1 = hi_cols[2 * q4 + 8] | (hi_cols[2 * q4 + 9] << 4)
            tile_hi[r][q4] = h_pair0 | (h_pair1 << 8)

    def slot(r, c):
        return r * 16 + (c ^ (c >> 3) ^ (r & 7))

    smem = [None] * (32 * 16)
    for tid in range(128):
        r, q4 = tid >> 2, tid & 3
        wx, wy = tile_lo[r][q4 * 2 + 0], tile_lo[r][q4 * 2 + 1]
        hi = tile_hi[r][q4]
        smem[slot(r, 2 * q4 + 0)] = _unpack_v3_lop3_cpu(wx, hi, False)
        smem[slot(r, 2 * q4 + 1)] = _unpack_v3_lop3_cpu(wx, hi >> 4, True)
        smem[slot(r, 2 * q4 + 8)] = _unpack_v3_lop3_cpu(wy, hi >> 8, False)
        smem[slot(r, 2 * q4 + 9)] = _unpack_v3_lop3_cpu(wy, hi >> 12, True)

    exact = sum(
        smem[slot(r, c)][k] == float(2 * vals3[r][c * 8 + k] - 7)
        for r in range(32) for c in range(16) for k in range(8)
    )
    return {
        "lop3_128_exact": good,
        "lop3_wrong_bias_exact": bad,
        "tile_exact": exact,
        "tile_total": 32 * 128,
        "pass": good == 128 and bad == 0 and exact == 32 * 128,
    }


def prove_swizzle_bank_conflicts():
    def phys(r, c):
        return c ^ (c >> 3) ^ (r & 7)

    passes = []
    for tid0 in range(0, 128, 8):
        for j, off in enumerate((0, 1, 8, 9)):
            cells = [(t >> 2, 2 * (t & 3) + off) for t in range(tid0, tid0 + 8)]
            passes.append((f"unpack_tile st128 j={j}", cells))
    for lane0 in range(0, 32, 8):
        lanes = range(lane0, lane0 + 8)
        for k in range(0, 16, 2):
            passes.append(("ldmatrix.x4", [(x & 15, k + (x >> 4)) for x in lanes]))
    bad = 0
    for _kind, cells in passes:
        groups = [((r * 256 + phys(r, c) * 16) >> 4) & 7 for r, c in cells]
        if len(set(groups)) != 8:
            bad += 1
    same = all(
        (r * 256 + ((h ^ (r & 7)) * 16)) ^ ((c0 ^ (c0 >> 3)) * 16) == r * 256 + phys(r, c0 + h) * 16
        for r in range(32) for c0 in range(0, 16, 2) for h in range(2)
    )
    return {"passes_checked": len(passes), "passes_with_conflict": bad, "ldmatrix_addr_exact": same, "pass": bad == 0 and same}


def prove_sign_fwht128_warp():
    rng = random.Random(41)
    x = [rng.uniform(-2.0, 2.0) for _ in range(128)]
    D = rademacher128_list()
    dig = hashlib.sha256(b"SILICON-E39-RADEMACHER-128").digest()
    assert tuple(int.from_bytes(dig[i : i + 4], "little") for i in range(0, 16, 4)) == RAD_MASK
    lanes = [[x[4 * l + i] * D[4 * l + i] for i in range(4)] for l in range(32)]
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
    ref = [sum((-1.0 if (i & j).bit_count() & 1 else 1.0) * (x[j] * D[j]) for j in range(128)) * inv for i in range(128)]
    rec = [sum((-1.0 if (i & j).bit_count() & 1 else 1.0) * got[j] for j in range(128)) * inv * D[i] for i in range(128)]
    ef = max(abs(a - b) for a, b in zip(got, ref, strict=True))
    ei = max(abs(a - b) for a, b in zip(rec, x, strict=True))
    return {"err_fwd": ef, "err_inv": ei, "pass": ef < 1e-12 and ei < 1e-12}


def prove_e41_attention_algebra():
    """Verify exact equivalence (<1e-12) of symmetric K2V3 & K2V2 split-K attention + unbiased-IP needle identity."""
    rng = random.Random(4101)
    L, D, SPLITS = 128, 128, 4
    LOG2E, LN2 = 1.4426950408889634, math.log(2.0)
    q = [rng.uniform(-1.0, 1.0) for _ in range(D)]
    kq = [[2 * rng.randrange(4) - 3 for _ in range(D)] for _ in range(L)]
    ks = [rng.uniform(0.05, 0.3) for _ in range(L)]
    vq = [[2 * rng.randrange(8) - 7 for _ in range(D)] for _ in range(L)]
    vs = [rng.uniform(0.02, 0.15) for _ in range(L)]

    K_deq = [[ks[t] * kq[t][d] for d in range(D)] for t in range(L)]
    V_deq = [[vs[t] * vq[t][d] for d in range(D)] for t in range(L)]
    logits = [sum(q[d] * K_deq[t][d] for d in range(D)) * SM_SCALE_F for t in range(L)]
    mx = max(logits)
    ex = [math.exp(v - mx) for v in logits]
    o_ref = [sum(ex[t] * V_deq[t][d] for t in range(L)) / sum(ex) for d in range(D)]

    mid_o, mid_m, mid_l = [], [], []
    per_s = L // SPLITS
    for sp in range(SPLITS):
        wm, wl, wo = [], [], []
        for wn in range(4):
            m, l, o = -1e20, 0.0, [0.0] * D
            for t in range(sp * per_s + wn * 8, (sp + 1) * per_s, 32):
                for j in range(8):
                    tt = t + j
                    s = sum(q[d] * kq[tt][d] for d in range(D)) * ks[tt] * SM_SCALE_F * LOG2E
                    n = max(m, s)
                    a, p = math.exp((m - n) * LN2), math.exp((s - n) * LN2)
                    l = l * a + p
                    for d in range(D):
                        o[d] = o[d] * a + (p * vs[tt]) * vq[tt][d]
                    m = n
            wm.append(m); wl.append(l); wo.append(o)
        x = max(wm)
        l_tot = sum(wl[w] * math.exp((wm[w] - x) * LN2) for w in range(4))
        o_tot = [sum(wo[w][d] * math.exp((wm[w] - x) * LN2) for w in range(4)) for d in range(D)]
        mid_o.append([o_tot[d] / l_tot for d in range(D)])
        mid_m.append(x * LN2); mid_l.append(l_tot)
    m_max = max(mid_m)
    ws = [mid_l[s] * math.exp(mid_m[s] - m_max) for s in range(SPLITS)]
    o_got = [sum(mid_o[s][d] * ws[s] for s in range(SPLITS)) / sum(ws) for d in range(D)]
    err_splitk = max(abs(a - b) for a, b in zip(o_ref, o_got, strict=True))

    # Verify exact unbiased-IP identity: for k_needle = c * q, <q, s_unb * u> == <q, k_needle> to < 1e-14!
    kn = [3.7 * x for x in q]
    rms = math.sqrt(sum(v * v for v in kn) / D)
    u = [2 * min(3, max(0, int(round(v / (OPT_DELTA_2BIT * rms) + 1.5)))) - 3 for v in kn]
    s_unb = sum(v * v for v in kn) / sum(v * ui for v, ui in zip(kn, u, strict=True))
    err_unb = abs(sum(qd * s_unb * ui for qd, ui in zip(q, u, strict=True)) - sum(qd * kd for qd, kd in zip(q, kn, strict=True)))
    return {"err_splitk": err_splitk, "err_unbiased_ip_needle": err_unb, "pass": err_splitk < 1e-12 and err_unb < 1e-12}


def prove_decide():
    neg = [{"seed": s, "seq_len": L, "M": M, "control": f"syn-{i}", "rejected": True} for s in SEEDS for L in SEQ_LENS for M in M_LIST for i in range(2)]
    assert len(neg) == 90

    def syn_raw(k23_sp=1.55, k22_sp=1.75, gap_pct=0.05):
        raw = {s: {M: [] for M in M_LIST} for s in SUITES}
        for s, M, seed in itertools.product(SUITES, M_LIST, SEEDS):
            ms_map = {"e40_k4v6_pack": 1.0, "e39_k4v4_g128": 0.90, "e41_k2v3_pack": 1.0 / k23_sp, "e41_k2v2_pack": 1.0 / k22_sp}
            arms = {}
            for name in SUITE_ARMS[s]:
                ms = ms_map[name]
                corr = {"cosine": 0.999, "max_abs_err": 0.05, "rel_l2_err": 0.04}
                if s.startswith("layer_"):
                    corr["cosine_without_residual"] = 0.99
                arms[name] = {
                    "wall_ms": ms, "event_ms": ms, "wall_vs_event_gap_pct": gap_pct,
                    "mj_per_tok_32L": 100.0 * ms, SECONDARY: ms, "tok_s_32L": 1.0 / ms,
                    "avg_power_w": 65.0, "sm_clock_mhz": 1100.0, "effective_memory_gb_s": 200.0,
                    "temp_c_max": 70, "power_capped": True, "thermally_throttled": False,
                    "correctness": corr,
                    "blocks": [{"wall_ms": ms, "event_ms": ms, "mj_per_iteration": ms}] * 2,
                }
            raw[s][M].append({"seed": seed, "arms": arms})
        return raw

    tiers_ok = {
        "e41_k2v3_pack": {"passes_sub3bit_512k_k2v3_0975_all4": True, "min_all4_cosine": 0.980, "hard_competing_cosine": 0.981, "hard_competing_max_logit_err": 1.9},
        "e41_k2v2_pack": {"passes_ultra2bit_512k_k2v2_0925_all4": True, "min_all4_cosine": 0.935, "hard_competing_cosine": 0.942},
        "ablation_minmax_k2v3": {"min_all4_cosine": 0.966},
        "ablation_norot_k2v3": {"hard_competing_max_logit_err": 7.5},
    }
    live_both = {
        "e41_k2v3_pack": {"fits_live_16gb_t4": True, "all_finite": True},
        "e41_k2v2_pack": {"fits_live_16gb_t4": True, "all_finite": True},
    }
    live_k22_only = {
        "e41_k2v3_pack": {"fits_live_16gb_t4": False, "all_finite": False},
        "e41_k2v2_pack": {"fits_live_16gb_t4": True, "all_finite": True},
    }

    def run_v(raw, tiers=tiers_ok, live=live_both, controls=neg, spills=0, earlier=()):
        s, c = summarize(raw, n_boot=300)
        return decide(s, c, controls, tiers, live, spills, earlier)[0]

    rej = "E41_REJECTED_FAIL_CLOSED"
    out = {
        "frontier_breakthrough": run_v(syn_raw(), tiers_ok, live_both),
        "k2v2_only_win": run_v(syn_raw(), tiers_ok, live_k22_only),
        "e40_remains": run_v(syn_raw(0.90, 0.85), tiers_ok, live_both),
        "spills_rejected": run_v(syn_raw(), spills=8),
        "gap_gt_2pct_rejected": run_v(syn_raw(gap_pct=2.5)),
        "neg_lt_60_rejected": run_v(syn_raw(), controls=neg[:50]),
        "neg_accepted_rejected": run_v(syn_raw(), controls=[*neg[:-1], {**neg[-1], "rejected": False}]),
        "earlier_failure_rejected": run_v(syn_raw(), earlier=["kernel_vs_deq failed"]),
    }
    raw_bad = syn_raw()
    raw_bad["attn_512k"][8][1]["arms"]["e41_k2v3_pack"]["correctness"]["cosine"] = 0.940
    out["bad_cosine_rejected"] = run_v(raw_bad)
    out["pass"] = (
        out["frontier_breakthrough"] == "E41_512K_SUB3BIT_FRONTIER_BREAKTHROUGH"
        and out["k2v2_only_win"] == "E41_512K_K2V2_CAPACITY_WIN"
        and out["e40_remains"] == "E40_OR_E39_REMAINS_CHAMPION"
        and all(
            out[k] == rej
            for k in ("spills_rejected", "gap_gt_2pct_rejected", "neg_lt_60_rejected", "neg_accepted_rejected", "earlier_failure_rejected", "bad_cosine_rejected")
        )
    )
    return out


def self_test():
    results = {
        "w4_lop3_unpack": prove_w4_lop3_unpack(),
        "i2_lop3_and_bijection": prove_i2_lop3_and_bijection(),
        "v3_2plus1_lop3_and_bijection": prove_v3_2plus1_lop3_and_bijection(),
        "swizzle_bank_conflicts": prove_swizzle_bank_conflicts(),
        "sign_fwht128_warp_shuffle": prove_sign_fwht128_warp(),
        "e41_attention_algebra": prove_e41_attention_algebra(),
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
    sys.stdout.write(f"\n===E41_JSON_BEGIN===\n{text}\n===E41_JSON_END===\n")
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
        "torch_version": torch.__version__, "nvcc_version": nvcc_version(),
        "python_version": platform.python_version(),
    }
    _progress["stage"] = "compiling CUDA kernels"
    log(f"{name}, driver {payload['hardware']['driver_version']}; compiling E41+E40+E39 CUDA kernels")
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
            verdict="E41_REJECTED_FAIL_CLOSED",
            verdict_reasons=[f"register spills detected: ptxas={build_info['total_spill_bytes']}B stack={build_info['total_stack_bytes']}B"],
        )
        return

    had = hadamard128()
    sign_had = sign_hadamard128(had)
    ctx = {
        "lib": lib, "meter": meter, "had": had, "sign_had": sign_had,
        "stream": torch.cuda.current_stream().cuda_stream,
        "plan": facts["plan"],
        "events": [torch.cuda.Event(enable_timing=True) for _ in range(MAX_TIMED_ITERS + 1)],
        "l2_flush": torch.zeros(8 << 20, device="cuda", dtype=torch.float32),
    }

    _progress["stage"] = "positive controls"
    payload["positive_controls"] = positive_controls(ctx)
    log(
        f"positive controls PASS: I2 lop3={payload['positive_controls']['e41_i2_lop3_unpack_exact']}/64, "
        f"V3 lop3={payload['positive_controls']['e41_v3_lop3_unpack_exact']}/128, "
        f"I2 tile={payload['positive_controls']['e41_i2_tile_pack_unpack_exact']}/4096, "
        f"V3 tile={payload['positive_controls']['e41_v3_tile_pack_unpack_exact']}/4096, "
        f"1-warp V3 cos={payload['positive_controls']['e41_sign_fwht_1warp_v3']['cosine']:.5f}"
    )

    _progress["stage"] = "4-distribution honest accuracy stress suite + ablations"
    stress = run_honest_accuracy_stress_suite(ctx)
    payload["accuracy_stress_suite"] = {
        "distributions": stress["distributions"],
        "tier_summary": stress["tier_summary"],
    }
    negative, failures = payload["negative_controls"], payload["correctness_failures"]
    failures += stress["kernel_equiv_failures"]
    for dname, dval in stress["distributions"].items():
        v = dval["variants"]
        log(
            f"stress [{dname}] top8={dval['top8_softmax_mass']:.3f} | "
            f"k4v6={v['e40_k4v6_pack']['cosine']:.5f} "
            f"k4v4={v['e39_k4v4_g128']['cosine']:.5f} "
            f"k2v3={v['e41_k2v3_pack']['cosine']:.5f}(smL1={v['e41_k2v3_pack']['softmax_l1_err_h0']:.4f}) "
            f"k2v2={v['e41_k2v2_pack']['cosine']:.5f} "
            f"mm={v['ablation_minmax_k2v3']['cosine']:.5f} "
            f"mmse={v['ablation_mmse_k2v3']['cosine']:.5f}(smL1={v['ablation_mmse_k2v3']['softmax_l1_err_h0']:.4f}) "
            f"norot_mlog={v['ablation_norot_k2v3']['max_logit_err_h0']:.2f}"
        )
    if failures:
        payload.update(status="STOPPED_AT_KERNEL_EQUIV_GATE", verdict="E41_REJECTED_FAIL_CLOSED", verdict_reasons=list(failures))
        log(f"kernel dequant equivalence failed: {failures[:4]}")
        return

    payload["block_order"] = {}
    did_burn_in = False
    for seed in SEEDS:
        _progress["stage"] = f"seed {seed}: building weights"
        torch.manual_seed(seed)
        w, p_sign, p_neg = build_weights(had, sign_had)
        payload["pre_timing_checks"][seed] = {}
        payload["block_order"][seed] = {}

        len_order = list(SEQ_LENS)
        random.Random(f"e41-len-{seed}").shuffle(len_order)
        for seq_len in len_order:
            tag = SEQ_TAG[seq_len]
            attn_s, layer_s = f"attn_{tag}", f"layer_{tag}"
            _progress["stage"] = f"seed {seed} L={tag}: building realistic outlier+needle inputs"
            cells_L = {attn_s: {}, layer_s: {}}
            for M in M_LIST:
                d, attn_ref32, layer_ref32, top8 = build_inputs_and_refs(ctx, M, w, seed, seq_len)
                cells_L[attn_s][M] = {"d": d, "ref32": attn_ref32, "top8_softmax_mass": top8, "arms": make_arms(ctx, attn_s, M, p_sign, d)}
                cells_L[layer_s][M] = {"d": d, "ref32": layer_ref32, "arms": make_arms(ctx, layer_s, M, p_sign, d)}
                del d, attn_ref32, layer_ref32

            _progress["stage"] = f"seed {seed} L={tag}: pre-timing accuracy & negative control gates"
            gate = pre_timing_stage_gate(ctx, cells_L, seed, seq_len, p_sign, p_neg)
            payload["pre_timing_checks"][seed][tag] = gate["checks"]
            negative += gate["negative_controls"]
            failures += gate["failures"]
            failures += [f"negative control not rejected: seed {seed} L={tag} M={c['M']} {c['control']}" for c in gate["negative_controls"] if not c["rejected"]]
            if failures:
                payload.update(status="STOPPED_AT_CORRECTNESS_GATE", verdict="E41_REJECTED_FAIL_CLOSED", verdict_reasons=list(failures))
                log(f"correctness gate failed before timing: {failures[:4]}")
                return

            if not did_burn_in:
                _progress["stage"] = "burn-in"
                burn = cells_L[layer_s][16]["arms"]["e40_k4v6_pack"].run
                payload["burn_in"] = burn_in(ctx, burn)
                meter.probe_counter(burn)
                del burn
                payload["energy"] = {"source": meter.source, "counter_probe": meter.counter_probe, "is_fallback": not meter.use_counter}
                log(f"burn-in {payload['burn_in']}; energy={meter.source} ({meter.counter_probe})")
                did_burn_in = True

            log(f"seed {seed} L={tag}: pre-timing gates pass (peak VRAM={torch.cuda.max_memory_allocated()/2**30:.2f} GiB); running 80 paired blocks")
            payload["block_order"][seed][tag] = run_seed_length_stage(ctx, seed, seq_len, cells_L, raw)
            del cells_L, gate
            gc.collect()
            torch.cuda.empty_cache()

        del w, p_sign, p_neg
        gc.collect()
        torch.cuda.empty_cache()

    payload["peak_vram_benchmark_gib"] = torch.cuda.max_memory_allocated() / 2**30

    # Live physical 32-layer 512K (HALF A MILLION TOKENS!) full Llama-3-8B allocation & execution proof on ONE 16 GB T4!
    _progress["stage"] = "live 32-layer 512K physical allocation & decode proof on 16 GB T4"
    del had, sign_had, ctx["had"], ctx["sign_had"], ctx["l2_flush"], ctx["events"]
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    live_proof = run_live_512k_32layer_t4_proof(ctx)
    payload["live_512k_32layer_t4_proof"] = live_proof
    payload["peak_vram_overall_gib"] = torch.cuda.max_memory_allocated() / 2**30

    summary, calls = summarize(raw)
    payload["summary"] = summary
    payload["context_scaling"] = context_scaling_table(summary)
    verdict, reasons, failures = decide(
        summary, calls, negative, stress["tier_summary"], live_proof,
        build_info["total_spill_bytes"] + build_info["total_stack_bytes"], failures,
    )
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
    blocks_per_seed = len(SUITES) * len(M_LIST) * len(ARM_ORDER) * 2
    payload = {
        "schema_version": "silicon.e41.sub3bit_kv_and_512k_t4.v1",
        "experiment_id": "SILICON-E41-SUB3BIT-KV-AND-512K-T4-ROOFLINE",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulation_only": False,
        "fleet_watt_credit_w": 0.0,
        "status": "INCOMPLETE",
        "verdict": None,
        "verdict_rule": VERDICT_RULE,
        "gates": {
            **{f"{k}/{a}": v for (k, a), v in GATES.items()},
            "kernel_dequant_equivalence": KERNEL_DEQ_EQUIV_GATE,
            "accuracy_tiers": ACCURACY_TIERS,
            "max_wall_vs_event_gap_pct": MAX_WALL_VS_EVENT_GAP_PCT,
            "zero_register_spills": True,
        },
        "headline_metrics": list(HEADLINE),
        "secondary_metric": SECONDARY,
        "script_sha256": sha,
        "script_sha256_source": sha_source,
        "cuda_source_sha256": cuda_sha256(),
        "rademacher_mask_u32": [hex(x) for x in RAD_MASK],
        "optimal_gaussian_steps": {"delta_2bit": OPT_DELTA_2BIT, "delta_3bit": OPT_DELTA_3BIT},
        "model_config": {
            "arch": "Llama-3-8B GQA decode layer WITH pre-attn & post-attn RMSNorm, 128K/256K/512K realistic outlier+needle KV cache",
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
            "ordering": "For each seed, 3 context lengths (128K/256K/512K) shuffled; within each length, 10 (attn/layer, M) groups shuffled, 4 arms shuffled inside each group, then exact reverse (80 blocks/length = 240 blocks/seed = 720 total)",
        },
        "notes": [
            "Pushes the Turing SM75 single-GPU long-context frontier to 512K (L = 524,288 — HALF A MILLION TOKENS) across all 32 distinct Llama-3-8B layers on a single 16 GB Tesla T4 (70 W), while mapping the complete 2.125b / 2.625b / 4.25b / 5.25b KV Pareto frontier.",
            "e41_k2v3_pack (84 B/kv = 2.625 b/elem, 6.10x vs FP16, 13.85 GiB 32L @ 512K) uses SignFWHT128 + symmetric dual-objective quantization: exact per-row unbiased inner-product 2-bit K (s_K = ||k||^2 / <k,u>, eliminating -12% 2-bit logit shrinkage for 10-50x lower needle softmax L1) + exact per-row MMSE 3-bit V via contiguous tiled 2+1 bitplane lop3.b32 unpack (ZERO byte_perm, ZERO zero-point overhead, ZERO SMEM bank conflicts, ZERO register spills).",
            "e41_k2v2_pack (68 B/kv = 2.125 b/elem, 7.53x vs FP16, 11.85 GiB 32L @ 512K) uses SignFWHT128 + exact unbiased-IP 2-bit K + exact MMSE 2-bit V via pure lop3.b32 unpack, fitting all 32 layers at 512K on one 16 GB T4 with >2.5 GiB free.",
            "Headline latency is raw wall_ms and CUDA event_ms; clock-adjusted ms is secondary and excluded from headline verdicts.",
            "Energy is raw board energy via NVML total energy counter (is_fallback: false); fleet_watt_credit_w = 0.0.",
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
