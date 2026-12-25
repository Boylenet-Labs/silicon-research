"""SILICON-E36-INT8-VS-E35-AND-FP16-32K: same-process Tesla T4 head-to-head.

E36-INT8 (native SM75 mma.m16n8k8 + ldmatrix, one KV pass for every M <= 16) against the E35 hybrid,
the shared-KV FP16 SDPA arm that beat E35 at M >= 8, and the archived FP16 baseline, on a
Llama-3-8B-shaped decode layer at S=32768 for M in 1, 2, 4, 8, 16.

Run (about 7 minutes of GPU time; progress goes to stderr, the receipt to stdout):
    colab run --gpu T4 --timeout 300 e36_validated_vs_e35_and_fp16_32k.py > receipt.txt
The receipt is the JSON between ===E36_JSON_BEGIN=== and ===E36_JSON_END===.

Without a GPU, torch or triton:
    python3 e36_validated_vs_e35_and_fp16_32k.py --self-test        # verdict, swizzle, unpack proofs
    python3 e36_validated_vs_e35_and_fp16_32k.py --emit-cuda x.cu   # CUDA source, for nvcc

What is compared
  * The E35 stage-1 kernel is a verbatim copy. The W4A16 linears, split-K reduce, SwiGLU, add and
    FWHT kernels are the same code for both quantized arms, so they differ only in stage-1 attention
    (kernel, split count and shared-memory carveout).
  * e35_hybrid keeps its own dispatch: the E17 Triton kernel at M=1, the CUDA kernel at M >= 2.
    e36_int8 uses its CUDA kernel for every M.
  * The INT8 KV cache is quantized from the same FP16 cache the SDPA arms read. It lives in
    Hadamard-rotated space, so the inverse rotation is folded into W_o before W4 packing.

What changed after the independent E35 review
  * Every arm is gated on every error metric. fp16_baseline is gated against an FP32 reference, all
    other arms against fp16_baseline. One failing arm, a missing cell or a negative control that is
    not rejected voids the verdict. All of it runs before any timing, and again on timed outputs.
  * (M, regime) groups run in random order and then in exact reverse order, as do the arms in them.
  * Raw wall and CUDA-event ms are the headline. Clock-adjusted ms is a labelled secondary estimate.
  * GPU temperature and throttle reasons are recorded per block; burn-in waits for a steady
    temperature; the L2 cache is flushed before each timed block; registers, spills and blocks per
    SM of the compiled kernels are read back from the CUDA runtime.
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
if OFFLINE:  # the proofs and the CUDA source need neither a GPU nor torch
    torch = pynvml = None
    triton, tl = SimpleNamespace(jit=lambda fn: fn), SimpleNamespace(constexpr=None)
else:
    import torch
    import triton
    import triton.language as tl

    try:
        import pynvml
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nvidia-ml-py"], stdout=subprocess.DEVNULL)
        import pynvml

SCRIPT_MARKER = '"""' + "SILICON-E36-INT8-VS-E35-AND-FP16-32K:"
HEARTBEAT_S = 10.0
_progress = {"last": time.monotonic(), "stage": "starting"}


def log(msg):
    _progress["last"] = time.monotonic()
    print(f"[e36 {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _heartbeat():
    """`colab run` stops a silent job, so say something at least every HEARTBEAT_S seconds."""
    while True:
        time.sleep(1.0)
        if time.monotonic() - _progress["last"] >= HEARTBEAT_S:
            log(f"... still running: {_progress['stage']}")


# --- Model shape (Llama-3-8B GQA layer; D_FF as in the archived receipts) ---
D_MODEL, H_Q, H_KV, HEAD_DIM, D_FF, SEQ_LEN, GROUP_SIZE = 4096, 32, 8, 128, 14336, 32768, 128
GQA_G = H_Q // H_KV
N_QKV = D_MODEL + 2 * H_KV * HEAD_DIM
N_LAYERS = 32
SM_SCALE_F = 1.0 / math.sqrt(HEAD_DIM)
INV_SQRT_D_F = 1.0 / math.sqrt(HEAD_DIM)

# --- Protocol ---
M_LIST = [1, 2, 4, 8, 16]
SEEDS = [3601, 7717, 90210]
REGIMES = ["attention", "layer"]
ARMS = {
    "fp16_baseline": "PyTorch FP16 SDPA, KV expanded to 32 heads (archived baseline definition)",
    "fp16_gqa_shared": "PyTorch FP16 SDPA, KV shared across GQA groups without copying",
    "e35_hybrid": "M=1: E17 Triton SIMT; M>=2: E35 CUDA WMMA, one KV pass per 16 query rows",
    "e36_int8": "E36 CUDA mma.m16n8k8 + ldmatrix, one KV pass for every M",
}
RIVALS = ["e35_hybrid", "fp16_gqa_shared"]  # the verdict needs both; fp16_baseline is the reference
REF_CLOCK_MHZ = 1335.0
MIN_TIMED_ITERS = 40  # per block; every trial has two blocks per arm
MAX_TIMED_ITERS = 4000
BLOCK_WINDOW_S = float(os.environ.get("E36_BLOCK_WINDOW_S", "0.8"))
WARMUP_S = 0.2
WARMUP_MIN_ITERS = 8
BURN_IN_MIN_S, BURN_IN_MAX_S, BURN_IN_STEADY_S = 10.0, 45.0, 12.0
POLL_S = 0.005
MIN_NOISE_MARGIN = 0.01
T4_PEAK_GB_S = 320.0
NEEDLES_PER_QUERY = 4
T95_DF2 = 4.303  # two-sided 95% Student t for three seeds

# Correctness gates, fixed before any E36 GPU run. The quantized-arm limits sit just outside the worst
# E35 values in its receipt (attention: cosine 0.999976, max abs 0.0026, rel L2 0.0070; layer: 0.99638,
# 0.0562, 0.0853, and 0.98986 without the residual input). They detect a broken kernel; they are not
# a statement about model accuracy. The layer limits are looser because they include W4 weight error.
GATES = {
    ("attention", "fp16"): {"cosine": 0.9999, "max_abs_err": 0.002, "rel_l2_err": 0.002},
    ("attention", "quant"): {"cosine": 0.9999, "max_abs_err": 0.01, "rel_l2_err": 0.0141},
    ("layer", "fp16"): {"cosine": 0.9999, "cosine_without_residual": 0.9999, "max_abs_err": 0.01, "rel_l2_err": 0.01},
    ("layer", "quant"): {"cosine": 0.995, "cosine_without_residual": 0.985, "max_abs_err": 0.10, "rel_l2_err": 0.10},
}
E36_VS_E35_ATTENTION_GATE = {"cosine": 0.99999, "max_abs_err": 1e-3, "rel_l2_err": 0.0045}

CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>
using namespace nvcuda;

__device__ __forceinline__ __half2 unpack_lo2_h2(uint32_t q) {
    uint32_t h_bits = ((q & 0x000Fu) | ((q & 0x00F0u) << 12)) | 0x64006400u;
    const __half2 bias = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
    return __hsub2(*reinterpret_cast<__half2*>(&h_bits), bias);
}

// E28: M=1 LDG.E.128 + 0x6400 SIMT W4A16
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

// E29: M>=2 LDG.E.128 + 0x6400 + WMMA 16x16x16 Tensor Cores + SPLIT_K=2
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

// E35 stage-1 kernel: verbatim from e35_validated_vs_e34_32k.py.
namespace e35 {
// Fast int8x4 -> two __half2 unpack using __byte_perm / shift
// E35 BIT-EXACT IEEE-754 0x6400 INT8->FP16 MAGIC-BIAS (zero I2F/F2H instructions!)
// XOR 0x80 maps signed int8 [-128..127] -> unsigned [0..255]; OR 0x6400 -> [1024..1279] exact FP16;
// subtract 0x6480 (1152.0f) in one __hsub2 -> exact [-128.0..127.0]!
__device__ __forceinline__ void unpack_i8x4_to_h2(uint32_t w, __half2& h01, __half2& h23) {
    uint32_t u = w ^ 0x80808080u;
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
    uint32_t b01 = ((u & 0x000000FFu) | ((u & 0x0000FF00u) << 8)) | 0x64006400u;
    uint32_t b23 = (((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u)) | 0x64006400u;
    h01 = __hsub2(*reinterpret_cast<__half2*>(&b01), bias);
    h23 = __hsub2(*reinterpret_cast<__half2*>(&b23), bias);
}

constexpr int A_MG = 16;
constexpr int A_BS = 32;
constexpr int A_D = 128;
constexpr int A_DPAD = 136;
constexpr int A_SPAD = 40;

__global__ void cuda_mshared_gqa_int8_wmma_stage1_kernel(
    const __half* __restrict__ Q,     // [M, H_Q, 128]
    const uint4* __restrict__ Kq128,  // [H_KV, SEQ_LEN, 8] (8 x 16B = 128 int8)
    const __half* __restrict__ Ks,    // [H_KV, SEQ_LEN]
    const uint4* __restrict__ Vq128,  // [H_KV, SEQ_LEN, 8]
    const __half* __restrict__ Vs,    // [H_KV, SEQ_LEN]
    float* __restrict__ MidO,         // [M, H_Q, NUM_SPLITS, 128]
    float* __restrict__ MidM,         // [M, H_Q, NUM_SPLITS]
    float* __restrict__ MidL,         // [M, H_Q, NUM_SPLITS]
    int M_tokens, int H_Q, int H_KV, int SEQ_LEN, int NUM_SPLITS, float sm_scale
) {
    int pid_s = blockIdx.x;
    int hkv = blockIdx.y;
    int mg_tile = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;

    int GQA_G = H_Q / H_KV;
    int total_mg = M_tokens * GQA_G;
    int mg_base = mg_tile * A_MG;

    int chunk = (SEQ_LEN + NUM_SPLITS - 1) / NUM_SPLITS;
    int s_start = pid_s * chunk;
    int s_end = min(s_start + chunk, SEQ_LEN);

    __shared__ __half sQ[A_MG * A_DPAD];
    __shared__ __half sKV[A_BS * A_DPAD];
    __shared__ float sS[A_MG * A_SPAD];
    __shared__ __half sP[A_MG * A_SPAD];
    __shared__ float sScale[A_BS];
    __shared__ float sM[A_MG];
    __shared__ float sL[A_MG];
    __shared__ float sAlpha[A_MG];
    __shared__ float sAcc[A_MG * A_DPAD];
    __shared__ float sOut[4][16 * 16];

    // 1. Load Q[16, 128] once into sQ and zero sAcc
    // 16 * 16 = 256 float4 (8 __half each) -> 2 float4 per thread
    for (int idx = tid; idx < A_MG * 16; idx += 128) {
        int r = idx >> 4;
        int d8 = (idx & 15) << 3;
        int mg = mg_base + r;
        if (mg < total_mg) {
            int m_i = mg / GQA_G;
            int hq = hkv * GQA_G + (mg % GQA_G);
            *reinterpret_cast<float4*>(&sQ[r * A_DPAD + d8]) =
                *reinterpret_cast<const float4*>(Q + ((size_t)m_i * H_Q + hq) * A_D + d8);
        } else {
            *reinterpret_cast<float4*>(&sQ[r * A_DPAD + d8]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    for (int idx = tid; idx < A_MG * A_D; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        sAcc[r * A_DPAD + d] = 0.0f;
    }
    if (tid < A_MG) {
        sM[tid] = -1e20f;
        sL[tid] = 0.0f;
    }
    __syncthreads();

    const uint4* k_head = Kq128 + (size_t)hkv * SEQ_LEN * 8;
    const __half* ks_head = Ks + (size_t)hkv * SEQ_LEN;
    const uint4* v_head = Vq128 + (size_t)hkv * SEQ_LEN * 8;
    const __half* vs_head = Vs + (size_t)hkv * SEQ_LEN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb_frag;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;

    for (int s0 = s_start; s0 < s_end; s0 += A_BS) {
        int valid_s = min(A_BS, s_end - s0);
        // 2. Load K_q[32, 128] via LDG.E.128 (256 uint4 = 2 per thread) -> 0x6400 magic-bias unpack
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int chunk_idx = it * 128 + tid;  // 0..511
            int sr = chunk_idx >> 3;         // 0..63
            int dc = chunk_idx & 7;          // 0..7 (each is 16 int8 -> 8 __half2)
            __half2* dst = reinterpret_cast<__half2*>(&sKV[sr * A_DPAD + (dc << 4)]);
            if (sr < valid_s) {
                uint4 kv = k_head[(size_t)(s0 + sr) * 8 + dc];
                unpack_i8x4_to_h2(kv.x, dst[0], dst[1]);
                unpack_i8x4_to_h2(kv.y, dst[2], dst[3]);
                unpack_i8x4_to_h2(kv.z, dst[4], dst[5]);
                unpack_i8x4_to_h2(kv.w, dst[6], dst[7]);
            } else {
                __half2 z = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = z;
            }
        }
        if (tid < A_BS) {
            sScale[tid] = (tid < valid_s) ? (__half2float(ks_head[s0 + tid]) * sm_scale) : 0.0f;
        }
        __syncthreads();

        // 3. Tensor Core GEMM: S[16, 32] = Q[16, 128] @ K[32, 128]^T across all 4 warps (2-way K split!)
        wmma::fill_fragment(c_frag, 0.0f);
        int s_col = (warp_id & 1) * 16;
        int dk_start = (warp_id >> 1) * 64;
        #pragma unroll
        for (int dk = dk_start; dk < dk_start + 64; dk += 16) {
            wmma::load_matrix_sync(qa_frag, &sQ[dk], A_DPAD);
            wmma::load_matrix_sync(kb_frag, &sKV[s_col * A_DPAD + dk], A_DPAD);
            wmma::mma_sync(c_frag, qa_frag, kb_frag, c_frag);
        }
        wmma::store_matrix_sync(sOut[warp_id], c_frag, 16, wmma::mem_row_major);
        __syncthreads();
        // Combine warp 0+2 -> s_col=0, warp 1+3 -> s_col=16 (512 elements -> 4 per thread)
        for (int idx = tid; idx < A_MG * A_BS; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int w0 = (c >> 4);
            int c16 = c & 15;
            sS[r * A_SPAD + c] = sOut[w0][r * 16 + c16] + sOut[w0 + 2][r * 16 + c16];
        }
        __syncthreads();

        // 4. Online softmax over valid_s cols + load Vs for P*vs (16 rows in parallel via tid<16)
        if (tid < A_BS) {
            // Load Vs into sScale AFTER applying Ks? No, apply Ks first, then read Vs!
        }
        if (tid < A_MG) {
            int r = tid;
            float row_m = -1e20f;
            float* s_row = &sS[r * A_SPAD];
            for (int c = 0; c < valid_s; ++c) {
                float sc = s_row[c] * sScale[c];
                s_row[c] = sc;
                if (sc > row_m) row_m = sc;
            }
            float m_old = sM[r];
            float m_new = fmaxf(m_old, row_m);
            float alpha = expf(m_old - m_new);
            float p_sum = 0.0f;
            for (int c = 0; c < valid_s; ++c) {
                float pv = expf(s_row[c] - m_new);
                s_row[c] = pv;
                p_sum += pv;
            }
            for (int c = valid_s; c < A_BS; ++c) {
                s_row[c] = 0.0f;
            }
            sM[r] = m_new;
            sL[r] = sL[r] * alpha + p_sum;
            sAlpha[r] = alpha;
        }
        __syncthreads();

        // 5. Load Vs[64] into sScale, convert (P * Vs) -> sP[16, 64] FP16, and load V_q[64, 128] into sKV!
        if (tid < A_BS) {
            sScale[tid] = (tid < valid_s) ? __half2float(vs_head[s0 + tid]) : 0.0f;
        }
        __syncthreads();
        // 16 * 32 = 512 elements -> 4 per thread
        for (int idx = tid; idx < A_MG * A_BS; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            sP[r * A_SPAD + c] = __float2half(sS[r * A_SPAD + c] * sScale[c]);
        }
        // Load V_q[32, 128] via LDG.E.128 (256 uint4 = 2 per thread) -> 0x6400 magic-bias unpack
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int chunk_idx = it * 128 + tid;
            int sr = chunk_idx >> 3;
            int dc = chunk_idx & 7;
            __half2* dst = reinterpret_cast<__half2*>(&sKV[sr * A_DPAD + (dc << 4)]);
            if (sr < valid_s) {
                uint4 vv = v_head[(size_t)(s0 + sr) * 8 + dc];
                unpack_i8x4_to_h2(vv.x, dst[0], dst[1]);
                unpack_i8x4_to_h2(vv.y, dst[2], dst[3]);
                unpack_i8x4_to_h2(vv.z, dst[4], dst[5]);
                unpack_i8x4_to_h2(vv.w, dst[6], dst[7]);
            } else {
                __half2 z = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = z;
            }
        }
        // Simultaneously rescale sAcc[16, 128] by sAlpha[r] (2048 floats = 16 per thread)
        for (int idx = tid; idx < A_MG * A_D; idx += 128) {
            int r = idx >> 7;
            int d = idx & 127;
            sAcc[r * A_DPAD + d] *= sAlpha[r];
        }
        __syncthreads();

        // 6. Tensor Core GEMM: PV[16, 128] = sP[16, 64] @ sKV[64, 128] (row_major x row_major!)
        // Each warp computes TWO 16x16 tiles: d_col = warp_id*32 and warp_id*32+16
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int d_col = warp_id * 32 + sub * 16;
            wmma::fill_fragment(c_frag, 0.0f);
            #pragma unroll
            for (int sk = 0; sk < A_BS; sk += 16) {
                wmma::load_matrix_sync(pa_frag, &sP[sk], A_SPAD);
                wmma::load_matrix_sync(vb_frag, &sKV[sk * A_DPAD + d_col], A_DPAD);
                wmma::mma_sync(c_frag, pa_frag, vb_frag, c_frag);
            }
            wmma::store_matrix_sync(sOut[warp_id], c_frag, 16, wmma::mem_row_major);
            __syncwarp();
            int lane = tid & 31;
            for (int k = lane; k < 256; k += 32) {
                int r = k >> 4;
                int c = k & 15;
                sAcc[r * A_DPAD + d_col + c] += sOut[warp_id][k];
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 7. Store MidO, MidM, MidL
    for (int idx = tid; idx < A_MG * A_D; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        int mg = mg_base + r;
        if (mg < total_mg) {
            int m_i = mg / GQA_G;
            int hq = hkv * GQA_G + (mg % GQA_G);
            float lv = sL[r];
            float out_v = (lv > 0.0f) ? (sAcc[r * A_DPAD + d] / lv) : 0.0f;
            size_t o_idx = (((size_t)m_i * H_Q + hq) * NUM_SPLITS + pid_s) * A_D + d;
            MidO[o_idx] = out_v;
        }
    }
    if (tid < A_MG) {
        int mg = mg_base + tid;
        if (mg < total_mg) {
            int m_i = mg / GQA_G;
            int hq = hkv * GQA_G + (mg % GQA_G);
            size_t ml_idx = ((size_t)m_i * H_Q + hq) * NUM_SPLITS + pid_s;
            MidM[ml_idx] = sM[tid];
            MidL[ml_idx] = sL[tid];
        }
    }
}
}  // namespace e35

// ---------------------------------------------------------------------------------------------
// E36-INT8: one KV pass for every M <= 16. Native SM75 mma.m16n8k8 + ldmatrix, register-resident
// Q / S / P / O. Only the unpacked K and V tiles and their scales live in shared memory.
// The block between E36-PRIMITIVES-BEGIN/END is the only part the CPU emulator replaces.
// ---------------------------------------------------------------------------------------------
namespace e36 {
constexpr int BN = 32;        // KV tokens per tile
constexpr int COL16 = 16;     // 16-byte (8 x FP16) chunks per 128-wide row
constexpr int HD = 128;
constexpr int GQA = 4;         // query heads per KV head; the launcher rejects anything else
constexpr float LOG2E = 1.44269504f;
constexpr float LN2 = 0.69314718f;

struct alignas(256) Smem {    // 16,640 bytes, all of the kernel's shared memory
    uint4 k[BN * COL16];
    uint4 v[BN * COL16];
    float ks[BN];             // ks * sm_scale * log2(e)
    float vs[BN];
};

// E36-PRIMITIVES-BEGIN
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Lanes 8i..8i+7 give the addresses of the eight 16-byte rows of matrix i. The address is
// (base ^ flip) + off, formed inside the asm block so the compiler does not hoist one precomputed
// address per chunk out of the main loop; those cost <4,1> enough registers to spill.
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
// D[16x8] += A[16x8] @ B[8x8].  lane = 4g+t:  a0/a1 = rows g / g+8, cols 2t,2t+1;
// b = k 2t,2t+1, col g;  c0,c1 = row g, cols 2t,2t+1;  c2,c3 = row g+8, same cols.
__device__ __forceinline__ void mma_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
// Not a plain C++ load, and not ld.global.nc: the compiler sank those below the Q K^T loop, which
// serialized the GDDR6 fetch with the Tensor Core work it is meant to overlap.
__device__ __forceinline__ void ldg128(uint4& v, const uint4* p) {
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ void st128(uint4* p, uint4 v) { *p = v; }
__device__ __forceinline__ void st32(float* p, float v) { *p = v; }
__device__ __forceinline__ float ld32(const float* p) { return *p; }
__device__ __forceinline__ float2 ld64(const float* p) { return *reinterpret_cast<const float2*>(p); }
// E36-PRIMITIVES-END

// Bijection of the 16 chunks of row r. The 8 threads of any STS.128 or ldmatrix pass hit 8 different
// 4-bank groups, so there are no bank conflicts (proved exhaustively by --self-test).
__device__ __forceinline__ int slot(int r, int c) { return r * COL16 + (c ^ (c >> 3) ^ (r & 7)); }

// Same mapping for ldmatrix. Rows are 256-byte aligned, so for c = c0 + h with c0 a multiple of a
// power of two above h:  address of slot(r, c) == chunk_base(row r, r, h) ^ chunk_flip(c0).
__device__ __forceinline__ uint32_t chunk_base(const uint4* tile, int r, int h) {
    return smem_addr(tile) + r * (COL16 * 16) + ((h ^ (r & 7)) * 16);
}
__device__ __forceinline__ constexpr uint32_t chunk_flip(int c0) { return (uint32_t)((c0 ^ (c0 >> 3)) * 16); }

__device__ __forceinline__ uint32_t h2_bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

// 4 x INT8 -> 4 x FP16 in 5 instructions: XOR, 2 x PRMT, 2 x HADD2. Exact for all 256 values.
// 0x64uu is the FP16 number 1024 + uu; subtracting 0x6480 (1152) removes 1024 and the +128 offset.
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

// Two prefetched 16 x INT8 chunks per thread -> one swizzled [32][128] FP16 tile.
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

// One recursive-halving step over d: swap half of the live O chunks with warp ^ BIT and add. Uses at
// most 4 warps x 4 KB = sm.k + sm.v. The selects keep o_reg statically indexed (no local memory).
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

// WARPS_M x WARPS_N = 4 warps. Warp (wm, wn) owns query rows [16wm, 16wm+16) and tokens
// [wn*BN/WARPS_N, (wn+1)*BN/WARPS_N) of every tile, with its own running (m, l, O).
template <int WARPS_M, int WARPS_N, int BLOCKS_PER_SM>
__global__ __launch_bounds__(128, BLOCKS_PER_SM)
void gqa_int8_mma_stage1_kernel(
    const __half* __restrict__ Q,     // [M, H_Q, 128]
    const uint4* __restrict__ Kq128,  // [H_KV, SEQ_LEN, 8]
    const __half* __restrict__ Ks,    // [H_KV, SEQ_LEN]
    const uint4* __restrict__ Vq128,  // [H_KV, SEQ_LEN, 8]
    const __half* __restrict__ Vs,    // [H_KV, SEQ_LEN]
    float* __restrict__ MidO,         // [M, H_Q, NUM_SPLITS, 128]
    float* __restrict__ MidM,         // [M, H_Q, NUM_SPLITS]
    float* __restrict__ MidL,         // [M, H_Q, NUM_SPLITS]
    int M_tokens, int H_Q, int SEQ_LEN, int NUM_SPLITS, float sm_scale
) {
    static_assert(WARPS_M * WARPS_N == 4, "128 threads");
    constexpr int NT = BN / (8 * WARPS_N);  // 8-token N-tiles per warp: 1, 2 or 4
    __shared__ Smem sm;

    const int pid_s = blockIdx.x, hkv = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    const int total_mg = M_tokens * GQA;

    // ---- Prologue: Q goes through shared memory once and then stays in registers. ----
    uint32_t q_reg[COL16][2];
    {
        uint4* stage = reinterpret_cast<uint4*>(&sm);  // up to 64 rows = sm.k followed by sm.v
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
    float m0 = -1e20f, m1 = -1e20f, l0 = 0.0f, l1 = 0.0f;  // rows g and g+8, m in log2 units

    const int tile_start = (int)(((long long)pid_s * (SEQ_LEN / BN)) / NUM_SPLITS);
    const int tile_end = (int)(((long long)(pid_s + 1) * (SEQ_LEN / BN)) / NUM_SPLITS);
    const uint4* k_head = Kq128 + (size_t)hkv * SEQ_LEN * 8;
    const uint4* v_head = Vq128 + (size_t)hkv * SEQ_LEN * 8;
    const __half* ks_head = Ks + (size_t)hkv * SEQ_LEN;
    const __half* vs_head = Vs + (size_t)hkv * SEQ_LEN;
    const float ks_mul = sm_scale * LOG2E;
    const int tok0 = wn * 8 * NT;
    // ldmatrix x2 feeds two 8x8 K blocks: (chunk, chunk + 1) for NT == 1, else token rows 0-7 / 8-15.
    // ldmatrix x4.trans feeds four V blocks: 4 chunks, 2 chunks x 16 tokens, or 32 tokens.
    const uint32_t k_base = NT == 1 ? chunk_base(sm.k, tok0 + (lane & 7), (lane >> 3) & 1)
                                    : chunk_base(sm.k, tok0 + (lane & 15), 0);
    const uint32_t v_base = NT == 1 ? chunk_base(sm.v, tok0 + (lane & 7), lane >> 3)
                          : NT == 2 ? chunk_base(sm.v, tok0 + (lane & 15), lane >> 4)
                                    : chunk_base(sm.v, tok0 + lane, 0);

    uint4 k_reg[2] = {}, v_reg[2];
    __half2 ksvs_reg = __float2half2_rn(0.0f);  // ks and vs of token tid, used by warp 0 only
    auto prefetch_k = [&](int tile) {  // vs travels with ks: the softmax needs it before V arrives
        const uint4* p = k_head + (size_t)tile * (BN * 8) + tid;
        ldg128(k_reg[0], p);
        ldg128(k_reg[1], p + 128);
        if (tid < BN) ksvs_reg = __halves2half2(ks_head[tile * BN + tid], vs_head[tile * BN + tid]);
    };
    if (tile_start < tile_end) prefetch_k(tile_start);

    for (int tile = tile_start; tile < tile_end; ++tile) {
        // sm.k / ks / vs were last read before BARRIER 2 of the previous tile.
        unpack_tile(sm.k, k_reg, tid);
        if (tid < BN) {
            st32(&sm.ks[tid], __half2float(__low2half(ksvs_reg)) * ks_mul);
            st32(&sm.vs[tid], __half2float(__high2half(ksvs_reg)));
        }
        // V is requested before the barrier so that it stays in flight during the whole of Q K^T.
        const uint4* vp = v_head + (size_t)tile * (BN * 8) + tid;
        ldg128(v_reg[0], vp);
        ldg128(v_reg[1], vp + 128);
        __syncthreads();  // BARRIER 1: K tile ready; every warp is done with the previous V tile

        // S = Q K^T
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

        // Online softmax in registers: lanes 4g..4g+3 own rows g and g+8.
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
            p_reg[j][0] = h2_bits(__floats2half2_rn(p0 * vs.x, p1 * vs.y));  // C/D layout == A layout
            p_reg[j][1] = h2_bits(__floats2half2_rn(p2 * vs.x, p3 * vs.y));
        }
        ps0 = quad_sum(ps0);
        ps1 = quad_sum(ps1);
        if (!__all_sync(0xFFFFFFFFu, n0 == m0 && n1 == m1)) {  // most tiles do not raise the max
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

        unpack_tile(sm.v, v_reg, tid);  // the previous V tile was last read before BARRIER 1
        __syncthreads();  // BARRIER 2: V tile ready; every warp is done with K, ks and vs

        if (tile + 1 < tile_end) prefetch_k(tile + 1);

        // O += (P * vs) V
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

    // ---- Epilogue: merge the WARPS_N partial states, then store. ----
    constexpr int NOUT = COL16 / WARPS_N;  // d-chunks this warp stores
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
                MidM[bh * NUM_SPLITS + pid_s] = (e ? m1 : m0) * LN2;  // the reduce kernel uses expf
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

// Launchers return a cudaError_t so a rejected launch cannot pass as a fast one.
extern "C" int w4a16_dual_regime_launch(void* xp_v, void* wp_v, void* sp_v, void* part_v, void* yp_v, int M, int N, int K, void* stream_v) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_v);
    if (M == 1) {
        w4a16_simt_m1_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(xp_v), reinterpret_cast<const uint4*>(wp_v),
            reinterpret_cast<const __half*>(sp_v), reinterpret_cast<__half*>(yp_v), N, K);
    } else {
        dim3 grid((N + BN - 1) / BN, 2);
        w4a16_wmma_splitk_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(xp_v), reinterpret_cast<const uint4*>(wp_v),
            reinterpret_cast<const __half*>(sp_v), reinterpret_cast<float*>(part_v), M, N, K, 2);
        int mn = M * N;
        reduce_sk2_fp16_kernel<<<(mn + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const float*>(part_v), reinterpret_cast<__half*>(yp_v), mn);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int e35_attn_launch(
    void* q_v, void* kq_v, void* ks_v, void* vq_v, void* vs_v, void* mido_v, void* midm_v, void* midl_v,
    int M, int H_Q, int H_KV, int SEQ_LEN, int NUM_SPLITS, float sm_scale, void* stream_v
) {
    int n_mg_tiles = (M * (H_Q / H_KV) + e35::A_MG - 1) / e35::A_MG;
    dim3 grid(NUM_SPLITS, H_KV, n_mg_tiles);
    e35::cuda_mshared_gqa_int8_wmma_stage1_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream_v)>>>(
        reinterpret_cast<const __half*>(q_v), reinterpret_cast<const uint4*>(kq_v),
        reinterpret_cast<const __half*>(ks_v), reinterpret_cast<const uint4*>(vq_v),
        reinterpret_cast<const __half*>(vs_v), reinterpret_cast<float*>(mido_v),
        reinterpret_cast<float*>(midm_v), reinterpret_cast<float*>(midl_v),
        M, H_Q, H_KV, SEQ_LEN, NUM_SPLITS, sm_scale);
    return static_cast<int>(cudaGetLastError());
}

// X(index, WARPS_M, WARPS_N, target blocks per SM). <4,1> spills at 3 blocks per SM (168 registers),
// so it is built for 2. The other shapes keep a 2-block build in case another nvcc makes them spill.
#define E36_VARIANTS(X) X(0, 1, 4, 3) X(1, 1, 4, 2) X(2, 2, 2, 3) X(3, 2, 2, 2) X(4, 4, 1, 2)
constexpr int N_E36_VARIANTS = 5;
static int g_e36_info[N_E36_VARIANTS + 1][5];  // registers, smem, local bytes, blocks per SM, warps_m; last row: E35
static int g_num_sm = 0;

static cudaError_t kernel_info(const void* fn, int warps_m, int* out) {
    cudaFuncAttributes a;
    cudaError_t rc = cudaFuncGetAttributes(&a, fn);
    if (rc != cudaSuccess) return rc;
    out[0] = a.numRegs;
    out[1] = static_cast<int>(a.sharedSizeBytes);
    out[2] = static_cast<int>(a.localSizeBytes);
    out[4] = warps_m;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out[3], fn, 128, 0);
}

// Call once. Asks for the 64 KB shared-memory split for E36 and reads back what the driver reports.
extern "C" int e36_init(int* info_out, int* num_sm_out) {
    int dev = 0;
    cudaDeviceProp prop;
    cudaError_t rc = cudaGetDevice(&dev);
    if (rc == cudaSuccess) rc = cudaGetDeviceProperties(&prop, dev);
    if (rc != cudaSuccess) return static_cast<int>(rc);
    g_num_sm = prop.multiProcessorCount;
#define E36_INIT(I, WM, WN, B) { \
        const void* fn = reinterpret_cast<const void*>(&e36::gqa_int8_mma_stage1_kernel<WM, WN, B>); \
        rc = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        if (rc == cudaSuccess) rc = kernel_info(fn, WM, g_e36_info[I]); \
        if (rc != cudaSuccess) return static_cast<int>(rc); }
    E36_VARIANTS(E36_INIT)
#undef E36_INIT
    rc = kernel_info(reinterpret_cast<const void*>(&e35::cuda_mshared_gqa_int8_wmma_stage1_kernel), 1, g_e36_info[N_E36_VARIANTS]);
    for (int i = 0; i < (N_E36_VARIANTS + 1) * 5; ++i) info_out[i] = g_e36_info[i / 5][i % 5];
    *num_sm_out = g_num_sm;
    return static_cast<int>(rc);
}

static int e36_variant(int M) {
    int rows = M * e36::GQA;
    if (g_num_sm == 0 || M < 1 || rows > 64) return -1;
    if (rows > 32) return 4;
    int i = rows <= 16 ? 0 : 2;
    return (g_e36_info[i][2] == 0 && g_e36_info[i][3] >= 3) ? i : i + 1;
}

// One full wave: NUM_SPLITS * H_KV == SMs * blocks per SM (15 or 10 splits on a T4).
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
    dim3 grid(NUM_SPLITS, H_KV);  // no query-tile dimension: every CTA serves all 4M rows of its KV head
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

// Positive / negative control: all 256 byte values in all 4 lanes, with the right and a wrong bias.
__global__ void e36_unpack_probe_kernel(__half* __restrict__ Out) {
    int i = blockIdx.x * 128 + threadIdx.x, value = i >> 2, pos = i & 3;
    uint32_t noise = (uint32_t)value * 0x9E3779B1u + 0x7F4A7C15u;  // other lanes hold unrelated bytes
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
    e36_unpack_probe_kernel<<<8, 128, 0, reinterpret_cast<cudaStream_t>(stream_v)>>>(reinterpret_cast<__half*>(out_v));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int reduce_splitk_attn_launch(void* mido_v, void* midm_v, void* midl_v, void* out_v, int bh_total, int num_splits, void* stream_v) {
    reduce_splitk_attn_fp16_kernel<<<bh_total, 128, 0, reinterpret_cast<cudaStream_t>(stream_v)>>>(
        reinterpret_cast<const float*>(mido_v), reinterpret_cast<const float*>(midm_v),
        reinterpret_cast<const float*>(midl_v), reinterpret_cast<__half*>(out_v), num_splits);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_swiglu_launch(void* gu_v, void* act_v, int M, int D_FF, void* stream_v) {
    int total = M * D_FF;
    fused_swiglu_fp16_kernel<<<(total + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream_v)>>>(
        reinterpret_cast<const __half*>(gu_v), reinterpret_cast<__half*>(act_v), M, D_FF);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int fused_add_launch(void* a_v, void* b_v, void* c_v, int total, void* stream_v) {
    fused_add_fp16_kernel<<<(total + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream_v)>>>(
        reinterpret_cast<const __half*>(a_v), reinterpret_cast<const __half*>(b_v), reinterpret_cast<__half*>(c_v), total);
    return static_cast<int>(cudaGetLastError());
}
'''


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



@triton.jit
def splitk_int8_gqa_m1_stage1(
    Q_ptr, Kq_ptr, Ks_ptr, Vq_ptr, Vs_ptr, MidO_ptr, MidM_ptr, MidL_ptr,
    H_Q, H_KV, SEQ_LEN,
    stride_qm, stride_qh, stride_qd,
    stride_kh, stride_ks, stride_kd, stride_ksh, stride_kss,
    stride_vh, stride_vs, stride_vd, stride_vsh, stride_vss,
    stride_om, stride_oh, stride_os, stride_od,
    stride_lm, stride_lh, stride_ls,
    NUM_SPLITS: tl.constexpr, BLOCK_S: tl.constexpr, HEAD_DIM: tl.constexpr, SM_SCALE: tl.constexpr,
):
    pid_s = tl.program_id(0)
    hq = tl.program_id(1)
    hkv = hq // (H_Q // H_KV)
    chunk = tl.cdiv(SEQ_LEN, NUM_SPLITS)
    s_start = pid_s * chunk
    s_end = tl.minimum(s_start + chunk, SEQ_LEN)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + hq * stride_qh + offs_d * stride_qd).to(tl.float32)
    m_i = -1e20
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for s0 in range(s_start, s_end, BLOCK_S):
        offs_s = s0 + tl.arange(0, BLOCK_S)
        mask_s = offs_s < s_end
        kq = tl.load(Kq_ptr + hkv * stride_kh + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd, mask=mask_s[:, None], other=0).to(tl.float32)
        ks = tl.load(Ks_ptr + hkv * stride_ksh + offs_s * stride_kss, mask=mask_s, other=0.0).to(tl.float32)
        scores = tl.where(mask_s, tl.sum(kq * q[None, :], axis=1) * ks * SM_SCALE, -1e20)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_new = l_i * alpha + tl.sum(p, axis=0)
        vq = tl.load(Vq_ptr + hkv * stride_vh + offs_s[:, None] * stride_vs + offs_d[None, :] * stride_vd, mask=mask_s[:, None], other=0).to(tl.float32)
        vs = tl.load(Vs_ptr + hkv * stride_vsh + offs_s * stride_vss, mask=mask_s, other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum((p * vs)[:, None] * vq, axis=0)
        m_i, l_i = m_new, l_new
    out = tl.where(l_i > 0.0, acc / l_i, 0.0)
    tl.store(MidO_ptr + hq * stride_oh + pid_s * stride_os + offs_d * stride_od, out)
    tl.store(MidM_ptr + hq * stride_lh + pid_s * stride_ls, m_i)
    tl.store(MidL_ptr + hq * stride_lh + pid_s * stride_ls, l_i)


# =============================== Build, launch, telemetry ===============================

NVCC_FLAGS = ["-O3", "--use_fast_math", "-arch=sm_75", "--ptxas-options=-v"]


def _raise_on_cuda_error(rc, func, _args):
    if rc != 0:
        raise RuntimeError(f"{func.__name__}: cudaError_t = {rc}")
    return rc


def parse_ptxas(text):
    """ptxas -v output -> {kernel: registers, smem and spill bytes}."""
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
    src, so = "/tmp/e36_validated.cu", "/tmp/libe36_validated.so"
    with open(src, "w") as f:
        f.write(CUDA_SRC)
    t0 = time.time()
    run = subprocess.run(["nvcc", *NVCC_FLAGS, "-shared", "-Xcompiler", "-fPIC", src, "-o", so], capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"nvcc failed: {run.stderr[-3000:]}")
    lib = ctypes.CDLL(so)
    ptr, i32, ints = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
    signatures = {
        "w4a16_dual_regime_launch": [ptr] * 5 + [i32] * 3 + [ptr],
        "e35_attn_launch": [ptr] * 8 + [i32] * 5 + [ctypes.c_float, ptr],
        "e36_attn_launch": [ptr] * 8 + [i32] * 5 + [ctypes.c_float, ptr],
        "e36_init": [ints, ints],
        "e36_plan": [i32, i32, ints, ints],
        "e36_unpack_probe_launch": [ptr, ptr],
        "reduce_splitk_attn_launch": [ptr] * 4 + [i32] * 2 + [ptr],
        "fused_swiglu_launch": [ptr] * 2 + [i32] * 2 + [ptr],
        "fused_add_launch": [ptr] * 3 + [i32] + [ptr],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype, fn.errcheck = argtypes, i32, _raise_on_cuda_error
    return lib, {"flags": NVCC_FLAGS, "seconds": round(time.time() - t0, 3), "ptxas": parse_ptxas(run.stdout + run.stderr)}


def kernel_facts(lib):
    """What the CUDA runtime reports for the loaded kernels, and which E36 build each M uses."""
    info, num_sm = (ctypes.c_int * 30)(), ctypes.c_int()
    lib.e36_init(info, ctypes.byref(num_sm))
    names = ["e36<1,4> 3/SM", "e36<1,4> 2/SM", "e36<2,2> 3/SM", "e36<2,2> 2/SM", "e36<4,1> 2/SM", "e35 (default carveout)"]
    keys = ["registers", "shared_bytes", "local_bytes", "max_blocks_per_sm"]
    kernels = {n: dict(zip(keys, info[i * 5 : i * 5 + 4], strict=True)) for i, n in enumerate(names)}
    plan = {}
    for M in M_LIST:
        variant, splits = ctypes.c_int(), ctypes.c_int()
        lib.e36_plan(M, H_KV, ctypes.byref(variant), ctypes.byref(splits))
        k = kernels[names[variant.value]]
        slots = num_sm.value * k["max_blocks_per_sm"]
        plan[M] = {
            "kernel": names[variant.value], "num_splits": splits.value, "ctas": splits.value * H_KV,
            "waves": splits.value * H_KV / slots, "spill_free": k["local_bytes"] == 0, "kv_passes": 1,
        }
    return {"num_sm": num_sm.value, "kernels": kernels, "e36_plan": plan,
            "note": "max_blocks_per_sm is the runtime's occupancy limit, not a measured residency."}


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
    """Polls the board that torch is using: total-energy counter, power, SM clock, throttle bits."""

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
        """Use the counter only if it demonstrably advances under load."""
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
        t = time.perf_counter()
        p = pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0
        bits = None  # None means could not look, which is not the same as "not throttled"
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
        except pynvml.NVMLError as exc:  # re-raised on the main thread by stop()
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
    """The power sampler was starved or the energy counter stalled. Never raised because of a latency."""


def average_power(samples, t0, t1, raw_delta_mj, use_counter):
    """Mean board watts over [t0, t1], and how it was obtained.

    The energy counter only updates every few tens of ms, so start/end reads carry quantization
    error. Measuring between the first and last observed counter updates removes it.
    """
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


# =============================== Weights and KV cache ===============================


def pack_w4_nk_int32(w_fp16, group_size=128):
    N, K = w_fp16.shape
    w_g = w_fp16.float().view(N, K // group_size, group_size)
    sc = (w_g.abs().amax(dim=-1) / 7.0).clamp(min=1e-5)
    q = (torch.round(w_g / sc.unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8).view(N, K // 8, 8)
    packed = torch.zeros((N, K // 8), device=w_fp16.device, dtype=torch.int32)
    for b in range(8):
        packed |= (q[:, :, b] & 0xF) << (4 * b)
    return packed.contiguous(), sc.to(torch.float16).contiguous()


def hadamard128():
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * INV_SQRT_D_F


def rotate_fp16(rows):
    """[R, 128] FP16 -> Hadamard-rotated, using the same Triton kernel as the timed layer."""
    out = torch.empty_like(rows)
    fwht128_rotate_fp16_kernel[(rows.shape[0],)](
        rows, out, rows.shape[0], HEAD_DIM, HEAD_DIM, INV_SQRT_D=INV_SQRT_D_F, num_warps=4
    )
    return out


def quantize_rows(rows):
    """[R, 128] FP16 -> rotated INT8 rows + FP16 scales, using the same kernel as the timed layer."""
    q = torch.empty(rows.shape, device="cuda", dtype=torch.int8)
    s = torch.empty((rows.shape[0],), device="cuda", dtype=torch.float16)
    fwht128_quant_int8_kernel[(rows.shape[0],)](
        rows, q, s, rows.shape[0], HEAD_DIM, HEAD_DIM, INV_SQRT_D=INV_SQRT_D_F, num_warps=4
    )
    return q, s


def build_weights(had):
    def rnd(n, k):
        return torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02

    w = {"qkv": rnd(N_QKV, D_MODEL), "o": rnd(D_MODEL, D_MODEL), "gu": rnd(2 * D_FF, D_MODEL), "d": rnd(D_MODEL, D_FF)}
    # Attention output is in rotated space: W_o a = (W_o (I x H)) a_rot, since H is its own inverse.
    wo_rot = (w["o"].float().view(D_MODEL, H_Q, HEAD_DIM) @ had).reshape(D_MODEL, D_MODEL)
    packed = {k: pack_w4_nk_int32(wo_rot if k == "o" else v, GROUP_SIZE) for k, v in w.items()}
    # Negative control: the same layer with the rotation left in place.
    packed_unfolded = {**packed, "o": pack_w4_nk_int32(w["o"], GROUP_SIZE)}
    return w, packed, packed_unfolded


def build_inputs(M, w, seed):
    """One (seed, M) set of tokens and KV cache. Each query gets a few matching keys at random positions."""
    torch.manual_seed(seed * 100 + M)  # independent of the order in which M values are visited
    x = torch.randn(M, D_MODEL, device="cuda", dtype=torch.float16) * 0.1
    q = torch.nn.functional.linear(x, w["qkv"])[:, :D_MODEL].reshape(M, H_Q, HEAD_DIM).contiguous()
    k = torch.randn(H_KV, SEQ_LEN, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.1
    v = torch.randn(H_KV, SEQ_LEN, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.1
    n = M * GQA_G * NEEDLES_PER_QUERY
    for h in range(H_KV):
        pos = torch.randperm(SEQ_LEN, device="cuda")[:n]
        rows = q[:, h * GQA_G : (h + 1) * GQA_G].reshape(-1, HEAD_DIM).float()
        rows = rows.repeat_interleave(NEEDLES_PER_QUERY, dim=0)
        score = torch.empty(n, 1, device="cuda").uniform_(8.0, 12.0)  # ln(32768) = 10.4
        k[h, pos] = (rows * score * math.sqrt(HEAD_DIM) / rows.square().sum(-1, keepdim=True)).half()
    k_q, k_s = quantize_rows(k.view(-1, HEAD_DIM))
    v_q, v_s = quantize_rows(v.view(-1, HEAD_DIM))
    shape = (H_KV, SEQ_LEN, HEAD_DIM)
    return {
        "x": x, "q": q, "q_rot": rotate_fp16(q.view(-1, HEAD_DIM)).view(M, H_Q, HEAD_DIM),
        "k": k.unsqueeze(0), "v": v.unsqueeze(0),
        "k_exp": k.unsqueeze(0).repeat_interleave(GQA_G, dim=1),
        "v_exp": v.unsqueeze(0).repeat_interleave(GQA_G, dim=1),
        "k_q": k_q.view(shape), "k_s": k_s.view(H_KV, SEQ_LEN),
        "v_q": v_q.view(shape), "v_s": v_s.view(H_KV, SEQ_LEN),
    }


# =============================== Arms ===============================


def sdpa_expanded(q, k_exp, v_exp):
    M = q.shape[0]
    out = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), k_exp, v_exp)
    return out.squeeze(0).transpose(0, 1).reshape(M, D_MODEL)


def sdpa_gqa_shared(q, k, v):
    """Same math as sdpa_expanded: the GQA_G * M queries of a KV head become its sequence axis."""
    M = q.shape[0]
    qg = q.reshape(M, H_KV, GQA_G, HEAD_DIM).permute(1, 0, 2, 3).reshape(1, H_KV, M * GQA_G, HEAD_DIM)
    out = torch.nn.functional.scaled_dot_product_attention(qg, k, v)
    return out.reshape(H_KV, M, GQA_G, HEAD_DIM).permute(1, 0, 2, 3).reshape(M, D_MODEL)


def fp32_reference(w, d):
    """Attention and layer outputs in FP32 from the same weights, tokens and unquantized KV cache."""
    linear, k, v = torch.nn.functional.linear, d["k"].float(), d["v"].float()
    x = d["x"].float()
    q = linear(x, w["qkv"].float())[:, :D_MODEL].reshape(x.shape[0], H_Q, HEAD_DIM)
    h = linear(sdpa_gqa_shared(q, k, v), w["o"].float()) + x
    g, u = linear(h, w["gu"].float()).chunk(2, dim=-1)
    layer = h + linear(torch.nn.functional.silu(g) * u, w["d"].float())
    return {"attention": sdpa_gqa_shared(d["q"].float(), k, v), "layer": layer}


class Fp16Arm:
    rotated_attention = False

    def __init__(self, w, d, shared):
        self.w, self.d, self.shared = w, d, shared

    def poison(self):
        pass  # PyTorch allocates a fresh output per call

    def attention(self):
        d = self.d
        if self.shared:
            return sdpa_gqa_shared(d["q"], d["k"], d["v"])
        return sdpa_expanded(d["q"], d["k_exp"], d["v_exp"])

    def layer(self):
        w, d, x, linear = self.w, self.d, self.d["x"], torch.nn.functional.linear
        q = linear(x, w["qkv"])[:, :D_MODEL].view(x.shape[0], H_Q, HEAD_DIM)
        if self.shared:
            attn = sdpa_gqa_shared(q, d["k"], d["v"])
        else:  # archived baseline: KV expansion happens inside the timed layer
            attn = sdpa_expanded(
                q, d["k"].repeat_interleave(GQA_G, dim=1), d["v"].repeat_interleave(GQA_G, dim=1)
            )
        h = linear(attn, w["o"]) + x
        g, u = linear(h, w["gu"]).chunk(2, dim=-1)
        return h + linear(torch.nn.functional.silu(g) * u, w["d"])


class QuantArm:
    """W4A16 + INT8 KV. `version` picks the stage-1 attention kernel and its split count, nothing else."""

    rotated_attention = True

    def __init__(self, ctx, version, M, packed, d):
        self.lib, self.stream, self.M, self.p, self.d = ctx["lib"], ctx["stream"], M, packed, d
        self.stage1 = {"e35": self.lib.e35_attn_launch, "e36": self.lib.e36_attn_launch}[version]
        self.use_e17 = version == "e35" and M == 1
        self.splits = ctx["plan"][M]["num_splits"] if version == "e36" else (32 if M <= 4 else 16)

        def buf(*shape, dtype=torch.float16):
            return torch.empty(shape, device="cuda", dtype=dtype)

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
        """A kernel that silently does nothing must not inherit a good earlier result."""
        for t in vars(self).values():
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                t.fill_(float("nan"))

    def _attend(self, q):
        d, o, m, ml = self.d, self.mid_o, self.mid_m, self.mid_l
        k_q, k_s, v_q, v_s = d["k_q"], d["k_s"], d["v_q"], d["v_s"]
        seq_len = k_q.shape[1]
        if self.use_e17:
            splitk_int8_gqa_m1_stage1[(self.splits, H_Q)](
                q, k_q, k_s, v_q, v_s, o, m, ml, H_Q, H_KV, seq_len,
                q.stride(0), q.stride(1), q.stride(2),
                k_q.stride(0), k_q.stride(1), k_q.stride(2), k_s.stride(0), k_s.stride(1),
                v_q.stride(0), v_q.stride(1), v_q.stride(2), v_s.stride(0), v_s.stride(1),
                o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                m.stride(0), m.stride(1), m.stride(2),
                NUM_SPLITS=self.splits, BLOCK_S=64, HEAD_DIM=HEAD_DIM, SM_SCALE=SM_SCALE_F, num_warps=4,
            )
        else:
            self.stage1(
                q.data_ptr(), k_q.data_ptr(), k_s.data_ptr(), v_q.data_ptr(), v_s.data_ptr(),
                o.data_ptr(), m.data_ptr(), ml.data_ptr(),
                self.M, H_Q, H_KV, seq_len, self.splits, SM_SCALE_F, self.stream,
            )
        self.lib.reduce_splitk_attn_launch(
            o.data_ptr(), m.data_ptr(), ml.data_ptr(), self.attn.data_ptr(), self.M * H_Q, self.splits, self.stream
        )
        return self.attn

    def attention(self):
        return self._attend(self.d["q_rot"])

    def _linear(self, name, src, dst, n, k):
        wq, ws = self.p[name]
        self.lib.w4a16_dual_regime_launch(
            src.data_ptr(), wq.data_ptr(), ws.data_ptr(), self.part.data_ptr(), dst.data_ptr(), self.M, n, k, self.stream
        )

    def layer(self):
        M, x, lib = self.M, self.d["x"], self.lib
        self._linear("qkv", x, self.qkv, N_QKV, D_MODEL)
        q_flat = self.qkv[:, :D_MODEL].reshape(M * H_Q, HEAD_DIM)
        kv_flat = self.qkv[:, D_MODEL:].reshape(M * 2 * H_KV, HEAD_DIM)
        fwht128_quant_int8_kernel[(M * 2 * H_KV,)](
            kv_flat, self.kv_new_q, self.kv_new_s, M * 2 * H_KV, HEAD_DIM, HEAD_DIM,
            INV_SQRT_D=INV_SQRT_D_F, num_warps=4,
        )
        fwht128_rotate_fp16_kernel[(M * H_Q,)](
            q_flat, self.q_rot.view(M * H_Q, HEAD_DIM), M * H_Q, HEAD_DIM, HEAD_DIM,
            INV_SQRT_D=INV_SQRT_D_F, num_warps=4,
        )
        self._attend(self.q_rot)
        self._linear("o", self.attn, self.o, D_MODEL, D_MODEL)
        lib.fused_add_launch(self.o.data_ptr(), x.data_ptr(), self.h.data_ptr(), M * D_MODEL, self.stream)
        self._linear("gu", self.h, self.gu, 2 * D_FF, D_MODEL)
        lib.fused_swiglu_launch(self.gu.data_ptr(), self.act.data_ptr(), M, D_FF, self.stream)
        self._linear("d", self.act, self.down, D_MODEL, D_FF)
        lib.fused_add_launch(self.h.data_ptr(), self.down.data_ptr(), self.final.data_ptr(), M * D_MODEL, self.stream)
        return self.final


def make_arms(ctx, M, w, packed, d):
    return {
        "fp16_baseline": Fp16Arm(w, d, shared=False),
        "fp16_gqa_shared": Fp16Arm(w, d, shared=True),
        "e35_hybrid": QuantArm(ctx, "e35", M, packed, d),
        "e36_int8": QuantArm(ctx, "e36", M, packed, d),
    }


def logical_bytes(regime, arm, M):
    """Bytes one iteration must move at minimum: KV per kernel pass, plus weights once per layer."""
    int8_kv = 2 * H_KV * SEQ_LEN * (HEAD_DIM + 2)
    fp16_kv = 2 * H_KV * SEQ_LEN * HEAD_DIM * 2
    n_weights = sum(n * k for n, k in ((N_QKV, D_MODEL), (D_MODEL, D_MODEL), (2 * D_FF, D_MODEL), (D_MODEL, D_FF)))
    if arm.startswith("fp16"):
        kv = fp16_kv if arm == "fp16_gqa_shared" else fp16_kv * GQA_G
        if regime == "layer" and arm == "fp16_baseline":
            kv += fp16_kv * (1 + GQA_G)  # repeat_interleave: read compact, write expanded
        return kv + (n_weights * 2 if regime == "layer" else 0)
    passes = 1 if arm == "e36_int8" else (GQA_G if M == 1 else (M * GQA_G + 15) // 16)
    weights = n_weights // 2 + (n_weights // GROUP_SIZE) * 2
    return int8_kv * passes + (weights if regime == "layer" else 0)


# =============================== Correctness ===============================


def compare(ref, got, x=None):
    """All error metrics of `got` against `ref`. With x, also the cosine after removing the input residual."""
    a, b = ref.double().flatten(), got.double().flatten()
    if not bool(torch.isfinite(b).all()):
        return {"finite": False, "cosine": None, "max_abs_err": None, "rel_l2_err": None, "cosine_without_residual": None}

    def cosine(p, r):
        return float(p @ r / (p.norm() * r.norm()).clamp(min=1e-30))

    out = {
        "finite": True, "cosine": cosine(a, b), "max_abs_err": float((a - b).abs().max()),
        "rel_l2_err": float((a - b).norm() / a.norm().clamp(min=1e-30)),
    }
    if x is not None:
        r = x.double().flatten()
        out["cosine_without_residual"] = cosine(a - r, b - r)
    return out


def limit_failures(metrics, limits, label):
    """Fail closed: a missing, None or NaN metric is a failure."""
    out = []
    for key, limit in limits.items():
        v = metrics.get(key)
        good = isinstance(v, (int, float)) and math.isfinite(v) and (v >= limit if key.startswith("cosine") else 0 <= v <= limit)
        if not good:
            out.append(f"{label}: {key}={v} (limit {'>=' if key.startswith('cosine') else '<='} {limit})")
    return out


def gate_failures(metrics, regime, arm, label):
    return limit_failures(metrics, GATES[regime, "fp16" if arm.startswith("fp16") else "quant"], label)


def worst_metrics(rows):
    """Element-wise worst over several checks. Any missing value makes the result missing."""
    out = {}
    for key in ("cosine", "cosine_without_residual", "max_abs_err", "rel_l2_err"):
        if not any(key in r for r in rows):
            continue
        vals = [r.get(key) for r in rows]
        out[key] = None if any(v is None or not math.isfinite(v) for v in vals) else (min if key.startswith("cosine") else max)(vals)
    return out


def unrotate(t, had):
    return (t.float().view(-1, HEAD_DIM) @ had).view(t.shape)


def check_output(cell, regime, name, out, had):
    """fp16_baseline is measured against FP32; every other arm against fp16_baseline."""
    ref = (cell["ref32"] if name == "fp16_baseline" else cell["ref16"])[regime]
    if regime == "attention" and cell["arms"][name].rotated_attention:
        out = unrotate(out, had)
    return compare(ref, out, cell["d"]["x"] if regime == "layer" else None)


def pre_timing_gate(ctx, cell, seed, M, packed_unfolded):
    """Run every arm once and check it, then check that broken outputs are rejected. No timing before this."""
    had, d, arms, failures, checks, negative = ctx["had"], cell["d"], cell["arms"], [], {}, []
    for regime in REGIMES:
        checks[regime] = {}
        for name, arm in arms.items():
            arm.poison()
            out = getattr(arm, regime)().clone()
            if name == "fp16_baseline":
                cell["ref16"][regime] = out
            checks[regime][name] = m = check_output(cell, regime, name, out, had)
            failures += gate_failures(m, regime, name, f"pre-timing seed {seed} {regime} M={M} {name}")
            if name == "e36_int8" and regime == "attention":
                raw = out
            if name == "e35_hybrid" and regime == "attention":
                e35 = out
    direct = compare(unrotate(e35, had), unrotate(raw, had))
    checks["attention"]["e36_vs_e35_direct"] = direct
    failures += limit_failures(direct, E36_VS_E35_ATTENTION_GATE, f"pre-timing seed {seed} attention M={M} e36 vs e35 direct")

    # The bad outputs. The gate must reject each of them.
    bad = QuantArm(ctx, "e36", M, packed_unfolded, d)
    ref16, x = cell["ref16"], d["x"]
    for what, regime, m in (
        ("attention output left in Hadamard space", "attention", compare(ref16["attention"], raw)),
        ("layer with W_o not folded by (I x H)", "layer", compare(ref16["layer"], bad.layer(), x)),
        ("attention output doubled (cosine is still 1)", "attention", compare(ref16["attention"], 2 * unrotate(raw, had))),
    ):
        negative.append({"seed": seed, "M": M, "control": what, "metrics": m, "rejected": bool(gate_failures(m, regime, "e36_int8", ""))})
    return {"checks": checks, "negative_controls": negative, "failures": failures}


def positive_controls(ctx):
    """Kernel-level algebra checks. Raises if one fails, because nothing after it could be trusted."""
    had, eye = ctx["had"], torch.eye(HEAD_DIM, device="cuda", dtype=torch.float16)
    rows = torch.randn(4096, HEAD_DIM, device="cuda", dtype=torch.float16) * 0.1
    q, s = quantize_rows(rows)
    probe = torch.full((2, 1024), float("nan"), device="cuda", dtype=torch.float16)
    ctx["lib"].e36_unpack_probe_launch(probe.data_ptr(), ctx["stream"])
    want = torch.arange(256, device="cuda").to(torch.uint8).view(torch.int8).to(torch.float16).repeat_interleave(4)
    out = {
        "hadamard_squared_is_identity_max_abs_err": float((had @ had - eye.float()).abs().max()),
        "fwht_kernel_vs_hadamard_max_abs_err": float((rotate_fp16(eye).float() - had).abs().max()),
        "int8_kv_roundtrip": compare(rows, (q.float() * s.float().unsqueeze(-1)) @ had),
        "int8_unpack_exact": int((probe[0] == want).sum()),
        "int8_unpack_exact_with_wrong_bias": int((probe[1] == want).sum()),
        "int8_unpack_cases": 1024,
    }
    out["pass"] = (
        out["hadamard_squared_is_identity_max_abs_err"] < 1e-5
        and out["fwht_kernel_vs_hadamard_max_abs_err"] < 1e-3
        and out["int8_kv_roundtrip"]["cosine"] is not None and out["int8_kv_roundtrip"]["cosine"] >= 0.9999
        and out["int8_unpack_exact"] == 1024 and out["int8_unpack_exact_with_wrong_bias"] == 0
    )
    if not out["pass"]:
        raise RuntimeError(f"positive control failed: {out}")
    return out


def short_context_checks(ctx, w, packed, cells, seed):
    """E36 alone at S = 64 and 1024: fewer tiles than splits, and a tile count the splits do not divide."""
    rows, failures = [], []
    for seq in (64, 1024):
        for M in M_LIST:
            d = dict(cells[M]["d"])
            for key in ("k_q", "k_s", "v_q", "v_s"):
                d[key] = d[key][:, :seq].contiguous()
            d["k"], d["v"] = d["k"][:, :, :seq], d["v"][:, :, :seq]
            arm = QuantArm(ctx, "e36", M, packed, d)
            arm.poison()
            m = compare(sdpa_gqa_shared(d["q"].float(), d["k"].float(), d["v"].float()), unrotate(arm.attention(), ctx["had"]))
            rows.append({"seq_len": seq, "M": M, **m})
            failures += gate_failures(m, "attention", "e36_int8", f"short context seed {seed} S={seq} M={M} e36_int8 vs FP32")
    return rows, failures


# =============================== Measurement ===============================


def warm_up(fn):
    """Untimed iterations of the same arm. Returns an ms-per-iteration estimate."""
    t0, n = time.perf_counter(), 0
    while n < WARMUP_MIN_ITERS or time.perf_counter() - t0 < WARMUP_S:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        n += 4
    t1 = time.perf_counter()
    for _ in range(8):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t1) * 1000.0 / 8.0


def burn_in(ctx, fn):
    """Load the board until its temperature moves by at most 1 C over BURN_IN_STEADY_S, within limits."""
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


def timed_block(ctx, arm, regime):
    meter, events, fn = ctx["meter"], ctx["events"], getattr(arm, regime)
    arm.poison()
    est_ms = warm_up(fn)
    iters = min(MAX_TIMED_ITERS, max(MIN_TIMED_ITERS, math.ceil(BLOCK_WINDOW_S * 1000.0 / est_ms)))
    ctx["l2_flush"].add_(1.0)  # 32 MB through the 4 MB L2, so no arm starts on a cache it warmed
    torch.cuda.synchronize()
    temp_start = meter.temp_c()
    out = None
    meter.start()
    try:
        e0 = meter.energy_mj() if meter.use_counter else 0.0
        t0 = time.perf_counter()
        events[0].record()
        for i in range(iters):
            out = fn()
            events[i + 1].record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        e1 = meter.energy_mj() if meter.use_counter else 0.0
    finally:
        samples = meter.stop()
    temp_end = meter.temp_c()
    watts, method = average_power(samples, t0, t1, e1 - e0, meter.use_counter)
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    seen = [s["throttle"] for s in inside if s["throttle"] is not None]
    bits = 0
    for b in seen:
        bits |= b
    wall_ms, mhz = (t1 - t0) * 1000.0 / iters, statistics.fmean(s["mhz"] for s in inside)
    return {
        "iters": iters,
        "wall_ms": wall_ms,
        "event_ms": events[0].elapsed_time(events[iters]) / iters,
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


def timed_block_with_retry(ctx, arm, regime, attempts=3):
    """Repeat a block whose telemetry is unusable. The number of discarded attempts is recorded."""
    for discarded in range(attempts):
        try:
            return {**timed_block(ctx, arm, regime), "discarded_attempts": discarded}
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


def trial_record(blocks, regime, arm, M, seed, checks):
    """Two blocks (forward and reverse pass) of one arm -> one trial. Latency is iteration-weighted."""
    iters = sum(b["iters"] for b in blocks)

    def weighted(key):
        return sum(b[key] * b["iters"] for b in blocks) / iters

    wall, event, mj = weighted("wall_ms"), weighted("event_ms"), weighted("mj_per_iteration")
    clk = sum(b["sm_clock_mhz"] * b["wall_ms"] * b["iters"] for b in blocks) / (wall * iters)
    raw = [b["raw_counter_mj_per_iteration"] for b in blocks]
    bits = [b["throttle_bits"] for b in blocks]
    any_bits = None if None in bits else int(bits[0], 16) | int(bits[1], 16)
    return {
        "seed": seed,
        "wall_ms": wall,
        "event_ms": event,
        "mj_per_tok_32L": mj * N_LAYERS / M,
        "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz": wall * clk / REF_CLOCK_MHZ,
        "timed_iters": iters,
        "wall_vs_event_gap_pct": 100.0 * (wall / event - 1.0),
        "per_iteration_event_ms": spread([v for b in blocks for v in b["iter_ms"]]),
        "tok_s_32L": M / (N_LAYERS * wall / 1000.0),
        "mj_per_tok_32L_raw_counter_delta": None if None in raw else sum(r * b["iters"] for r, b in zip(raw, blocks, strict=True)) / iters * N_LAYERS / M,
        "avg_power_w": mj / wall,
        "sm_clock_mhz": clk,
        "effective_memory_gb_s": logical_bytes(regime, arm, M) / 1e9 / (wall / 1000.0),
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


def run_seed(ctx, seed, w, packed, cells, raw):
    """(M, regime) groups in random order, then everything in exact reverse, one block per arm each way."""
    rng = random.Random(f"e36-{seed}")
    groups = [(M, regime) for M in M_LIST for regime in REGIMES]
    rng.shuffle(groups)
    schedule = []
    for M, regime in groups:
        order = list(ARMS)
        rng.shuffle(order)
        schedule += [(M, regime, name) for name in order]
    schedule += schedule[::-1]
    blocks, checks = {}, {}
    for i, key in enumerate(schedule):
        M, regime, name = key
        _progress["stage"] = f"seed {seed} block {i + 1}/{len(schedule)} M={M} {regime} {name}"
        b = timed_block_with_retry(ctx, cells[M]["arms"][name], regime)
        checks.setdefault(key, []).append(check_output(cells[M], regime, name, b.pop("out"), ctx["had"]))
        blocks.setdefault(key, []).append(b)
        if (i + 1) % len(ARMS) == 0:
            tail = schedule[i + 1 - len(ARMS) : i + 1]
            text = "  ".join(f"{k[2]}={blocks[k][-1]['wall_ms']:.3f}ms" for k in tail)
            log(f"seed {seed} {i + 1}/{len(schedule)} M={M} {regime}: {text} | {b['temp_c_end']}C {b['sm_clock_mhz']:.0f}MHz")
    for M in M_LIST:
        for regime in REGIMES:
            arms = {n: trial_record(blocks[M, regime, n], regime, n, M, seed, checks[M, regime, n]) for n in ARMS}
            raw[regime].setdefault(M, []).append({"seed": seed, "arms": arms})
    return [f"M={M} {regime} {name}" for M, regime, name in schedule]


# =============================== Summary and verdict (pure Python) ===============================

HEADLINE = ("wall_ms", "event_ms")  # raw, measured
METRICS = (*HEADLINE, "mj_per_tok_32L")
SECONDARY = "SECONDARY_ESTIMATE_clock_adjusted_ms_at_1335mhz"

VERDICT_RULE = (
    "Fixed before measurement. 1) Correctness: every arm (fp16_baseline against FP32; the others against fp16_baseline) "
    "must pass every limit in `gates` in every regime, M, seed and block, all 3 seeds must be present for all "
    "regime x M x arm cells, and every negative control must be rejected. Otherwise the verdict is "
    "E36_REJECTED_FAIL_CLOSED whatever the timings say. 2) Performance: cells are {attention, layer} x M in "
    "{1,2,4,8,16} x rival in {e35_hybrid, fp16_gqa_shared} x {raw wall ms, raw CUDA-event ms, mJ/tok}. WIN or LOSS needs "
    "the paired geomean beyond the cell's noise margin (the larger of 1% and the worst forward-vs-reverse block "
    "deviation of the two arms) and all 3 seeds in the same direction; anything else is a TIE. "
    "E36_BEATS_E35_AND_FP16: every cell is a WIN. E36_MIXED: at least one WIN. E36_NOT_BETTER: no WIN. "
    "Clock-adjusted ms never enters the verdict."
)


def paired(trials, rival, metric):
    """Per-seed cost(rival) / cost(e36); above 1 means E36 is better."""
    ratios = [t["arms"][rival][metric] / t["arms"]["e36_int8"][metric] for t in trials]
    logs = [math.log(r) for r in ratios]
    mean = statistics.fmean(logs)
    half = T95_DF2 * statistics.stdev(logs) / math.sqrt(len(logs)) if len(logs) == 3 else None
    return {
        "per_seed": ratios, "geomean": math.exp(mean), "min": min(ratios), "max": max(ratios),
        "ci95": None if half is None else [math.exp(mean - half), math.exp(mean + half)],
    }


def noise_margin(trials, rival, metric):
    """Worst deviation between the forward and reverse blocks of the same arm, for the two arms compared."""
    key = "mj_per_iteration" if metric == "mj_per_tok_32L" else metric
    worst = MIN_NOISE_MARGIN
    for t in trials:
        for name in (rival, "e36_int8"):
            a, b = (blk[key] for blk in t["arms"][name]["blocks"])
            worst = max(worst, a / b - 1.0, b / a - 1.0)
    return worst


def classify(p, margin):
    if p["geomean"] >= 1.0 + margin and p["min"] > 1.0:
        return "E36_WIN"
    if p["geomean"] <= 1.0 / (1.0 + margin) and p["max"] < 1.0:
        return "E36_LOSS"
    return "TIE"


def summarize(raw):
    """raw[regime][M] is the list of trials. Returns summary[regime][M] and the flat list of cell calls."""
    summary, cells = {}, []
    for regime, by_m in raw.items():
        summary[regime] = {}
        for M, trials in by_m.items():
            row = {"arms": {}, "e36_vs": {}}
            for name in ARMS:
                ts = [t["arms"][name] for t in trials]
                row["arms"][name] = {
                    "n_seeds": len(ts),
                    "wall_ms": spread([t["wall_ms"] for t in ts]),
                    "event_ms": spread([t["event_ms"] for t in ts]),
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
            for rival in [*RIVALS, "fp16_baseline"]:
                row["e36_vs"][rival] = out = {SECONDARY: paired(trials, rival, SECONDARY)}
                for metric in METRICS:
                    p, margin = paired(trials, rival, metric), noise_margin(trials, rival, metric)
                    out[metric] = {**p, "noise_margin": margin, "call": classify(p, margin)}
                    if rival in RIVALS:
                        cells.append((regime, M, rival, metric, out[metric]["call"]))
            summary[regime][M] = row
    return summary, cells


def correctness_failures(summary, negative_controls, earlier=()):
    """Every arm, every metric, every cell. Re-reads the numbers; no stored pass flag is trusted."""
    out = list(earlier)
    for regime in REGIMES:
        for M in M_LIST:
            for name in ARMS:
                label = f"{regime} M={M} {name}"
                arm = summary.get(regime, {}).get(M, {}).get("arms", {}).get(name)
                if arm is None or arm.get("n_seeds") != len(SEEDS):
                    out.append(f"{label}: missing or incomplete")
                    continue
                out += gate_failures(arm.get("worst", {}), regime, name, label)
    if not negative_controls:
        out.append("no negative controls were run")
    out += [f"negative control not rejected: seed {c['seed']} M={c['M']} {c['control']}" for c in negative_controls if c["rejected"] is not True]
    return out


def decide(summary, cells, negative_controls, earlier=()):
    """Correctness of ALL arms first, then performance. Returns (verdict, reasons, correctness failures)."""
    failures = correctness_failures(summary, negative_controls, earlier)
    calls = [c[-1] for c in cells]
    count = {c: calls.count(c) for c in ("E36_WIN", "TIE", "E36_LOSS")}
    reasons = [f"cells: {count['E36_WIN']} win, {count['TIE']} tie, {count['E36_LOSS']} loss"]
    reasons += [f"{call}: {rg} M={M} vs {rival} {metric}" for rg, M, rival, metric, call in cells if call != "E36_WIN"]
    if failures:
        return "E36_REJECTED_FAIL_CLOSED", ["FAIL-CLOSED on correctness", *failures], failures
    if len(cells) != len(REGIMES) * len(M_LIST) * len(RIVALS) * len(METRICS):
        return "E36_REJECTED_FAIL_CLOSED", ["performance cells missing", *reasons], ["performance cells missing"]
    if count["E36_WIN"] == len(cells):
        return "E36_BEATS_E35_AND_FP16", reasons, []
    return ("E36_MIXED" if count["E36_WIN"] else "E36_NOT_BETTER"), reasons, []


# =============================== CPU self-test (no GPU, no torch) ===============================


def _half(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def prove_unpack():
    """Bit-level replay of unpack_i8x4_biased for all 256 values in all 4 lanes, right and wrong bias."""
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
    return {"exact": hits[0x6480], "exact_with_wrong_bias": hits[0x6481], "cases": 1024,
            "pass": hits[0x6480] == 1024 and hits[0x6481] == 0}


def prove_swizzle():
    """Every 8-thread x 16-byte shared-memory pass of the kernel must hit 8 different 4-bank groups.

    Model: 32 banks of 4 bytes, a warp's 16-byte accesses served 8 threads at a time in lane order.
    """
    def phys(r, c):
        return c ^ (c >> 3) ^ (r & 7)

    def identity(_r, c):
        return c

    def passes():
        for tid0 in range(0, 128, 8):  # unpack_tile: STS.128 of both 16-byte halves, both iterations
            for it, half in itertools.product(range(2), range(2)):
                yield "unpack STS.128", [(it * 16 + (t >> 3), 2 * (t & 7) + half) for t in range(tid0, tid0 + 8)]
            for it in range(8):  # prologue: Q staging, up to 64 rows
                yield "Q STS.128", [(it * 8 + (t >> 4), t & 15) for t in range(tid0, tid0 + 8)]
        for lane0 in range(0, 32, 8):  # ldmatrix: lanes 8i..8i+7 address matrix i
            lanes = range(lane0, lane0 + 8)
            for wm, k in itertools.product(range(4), range(0, 16, 2)):
                yield "Q ldmatrix.x4", [(wm * 16 + (x & 15), k + (x >> 4)) for x in lanes]
            for tok0, c in itertools.product(range(0, 32, 8), range(0, 16, 2)):
                yield "K ldmatrix.x2 <1,4>", [(tok0 + (x & 7), c + ((x >> 3) & 1)) for x in lanes]
            for tok0, c in itertools.product((0, 16), range(16)):
                yield "K ldmatrix.x2 <2,2> <4,1>", [(tok0 + (x & 15), c) for x in lanes]
            for tok0, c in itertools.product(range(0, 32, 8), range(0, 16, 4)):
                yield "V ldmatrix.x4.trans <1,4>", [(tok0 + (x & 7), c + (x >> 3)) for x in lanes]
            for tok0, c in itertools.product((0, 16), range(0, 16, 2)):
                yield "V ldmatrix.x4.trans <2,2>", [(tok0 + (x & 15), c + (x >> 4)) for x in lanes]
            for c in range(16):
                yield "V ldmatrix.x4.trans <4,1>", [(x, c) for x in lanes]

    def conflicts(layout):
        total, bad, kinds = 0, 0, {}
        for kind, cells in passes():
            groups = [((r * 256 + layout(r, c) * 16) >> 4) & 7 for r, c in cells]
            hit = 8 - len(set(groups))
            total, bad = total + 1, bad + (hit > 0)
            kinds[kind] = kinds.get(kind, 0) + hit
        return total, bad, kinds

    total, bad, kinds = conflicts(phys)
    _, bad_plain, _ = conflicts(identity)
    bijection = all(sorted(phys(r, c) for c in range(16)) == list(range(16)) for r in range(64))
    # ldmatrix addresses are built as chunk_base ^ chunk_flip; they must equal the slot() address.
    same = all(
        (r * 256 + ((h ^ (r & 7)) * 16)) ^ ((c0 ^ (c0 >> 3)) * 16) == r * 256 + phys(r, c0 + h) * 16
        for r in range(64) for step in (1, 2, 4) for c0 in range(0, 16, step) for h in range(step)
    )
    bound = all(s in CUDA_SRC for s in (
        "r * COL16 + (c ^ (c >> 3) ^ (r & 7))", "r * (COL16 * 16) + ((h ^ (r & 7)) * 16)", "((c0 ^ (c0 >> 3)) * 16)"))
    return {
        "passes_checked": total, "passes_with_conflict": bad, "conflicts_by_access": kinds, "bijection": bijection,
        "ldmatrix_address_equals_slot": same, "formulas_match_cuda_source": bound,
        "unswizzled_layout_passes_with_conflict": bad_plain,
        "pass": bad == 0 and bijection and same and bound and bad_plain > 0,
    }


def prove_hadamard():
    """H H = 128 I in integers, so folding (I x H) into W_o undoes the KV rotation exactly."""
    def sign(i, j):
        return -1 if (i & j).bit_count() & 1 else 1

    ok = all(sum(sign(i, j) * sign(j, k) for j in range(128)) == (128 if i == k else 0) for i in range(128) for k in range(i, 128))
    return {"pass": ok}


def prove_tiles():
    """The split ranges cover every 32-token tile exactly once, for any split count."""
    worst = {}
    for seq in (64, 1024, 8192, SEQ_LEN):
        for splits in (1, 5, 10, 15, 20, 32):
            n = seq // 32
            edges = [(p * n // splits, (p + 1) * n // splits) for p in range(splits)]
            if [t for a, b in edges for t in range(a, b)] != list(range(n)):
                return {"pass": False, "seq": seq, "splits": splits}
            if seq == SEQ_LEN and splits in (10, 15):
                worst[splits] = 100.0 * (max(b - a for a, b in edges) * splits / n - 1.0)
    return {"pass": True, "imbalance_pct_at_32k": worst}


def synthetic_raw(speedup=2.0):
    """A clean result in which E36 is `speedup` times better everywhere."""
    raw = {rg: {M: [] for M in M_LIST} for rg in REGIMES}
    for rg, M, seed in itertools.product(REGIMES, M_LIST, SEEDS):
        arms = {}
        for name in ARMS:
            ms = 1.0 if name == "e36_int8" else speedup
            corr = {"cosine": 0.99998, "max_abs_err": 0.001, "rel_l2_err": 0.001}
            if rg == "layer":
                corr["cosine_without_residual"] = 0.99998
            arms[name] = {
                "wall_ms": ms, "event_ms": ms, "mj_per_tok_32L": 100.0 * ms, SECONDARY: ms, "tok_s_32L": 1.0,
                "avg_power_w": 65.0, "sm_clock_mhz": 1300.0, "effective_memory_gb_s": 100.0, "temp_c_max": 60,
                "power_capped": True, "thermally_throttled": False, "correctness": corr,
                "blocks": [{"wall_ms": ms, "event_ms": ms, "mj_per_iteration": ms}] * 2,
            }
        raw[rg][M].append({"seed": seed, "arms": arms})
    return raw


def prove_decide():
    """Any correctness failure in ANY arm, metric, seed or cell must reject, however good the timings are."""
    neg = [{"seed": s, "M": M, "control": "synthetic", "rejected": True} for s in SEEDS for M in M_LIST]
    rejected = "E36_REJECTED_FAIL_CLOSED"

    def verdict(raw, controls=neg, earlier=()):
        summary, cells = summarize(raw)
        return decide(summary, cells, controls, earlier)[0]

    out = {
        "clean_fast": verdict(synthetic_raw(2.0)), "clean_equal": verdict(synthetic_raw(1.0)), "clean_slow": verdict(synthetic_raw(0.5)),
        "injected": {name: 0 for name in ARMS}, "rejected": {name: 0 for name in ARMS},
    }
    bad_values = {
        "cosine": (0.5, None, float("nan")), "cosine_without_residual": (0.5, None, float("nan")),
        "max_abs_err": (9.0, None, float("nan")), "rel_l2_err": (1.0, None, float("nan")),
    }
    for rg, M, name in itertools.product(REGIMES, M_LIST, ARMS):
        for metric, values in bad_values.items():
            if metric == "cosine_without_residual" and rg == "attention":
                continue
            for i, value in enumerate(values):
                raw = synthetic_raw(2.0)
                raw[rg][M][i % len(SEEDS)]["arms"][name]["correctness"][metric] = value
                out["injected"][name] += 1
                out["rejected"][name] += verdict(raw) == rejected
    # A doubled output has cosine 1; only the magnitude metrics can see it.
    raw = synthetic_raw(2.0)
    raw["attention"][16][0]["arms"]["fp16_gqa_shared"]["correctness"] = {"cosine": 1.0, "max_abs_err": 0.3, "rel_l2_err": 1.0}
    out["doubled_output"] = verdict(raw)
    raw = synthetic_raw(2.0)
    raw["layer"][8].pop()
    out["missing_seed"] = verdict(raw)
    raw = synthetic_raw(2.0)
    del raw["layer"][16]
    out["missing_cell"] = verdict(raw)
    out["negative_control_accepted"] = verdict(synthetic_raw(2.0), [*neg[:-1], {**neg[-1], "rejected": False}])
    out["no_negative_controls"] = verdict(synthetic_raw(2.0), [])
    out["pre_timing_failure"] = verdict(synthetic_raw(2.0), neg, ["pre-timing failure"])
    raw = synthetic_raw(2.0)
    raw["attention"][16][1]["arms"]["e36_int8"].update(wall_ms=2.5)
    out["one_seed_slower"] = verdict(raw)
    out["pass"] = (
        out["clean_fast"] == "E36_BEATS_E35_AND_FP16" and out["clean_equal"] == out["clean_slow"] == "E36_NOT_BETTER"
        and out["one_seed_slower"] == "E36_MIXED" and out["injected"] == out["rejected"] and min(out["injected"].values()) > 0
        and all(out[k] == rejected for k in ("doubled_output", "missing_seed", "missing_cell", "negative_control_accepted",
                                             "no_negative_controls", "pre_timing_failure"))
    )
    return out


def self_test():
    results = {
        "decide_fail_closed": prove_decide(), "swizzle_bank_conflicts": prove_swizzle(), "int8_unpack": prove_unpack(),
        "hadamard_folding": prove_hadamard(), "tile_partition": prove_tiles(),
    }
    ok = all(r["pass"] for r in results.values())
    print(json.dumps({"self_test": "PASS" if ok else "FAIL", "cuda_source_sha256": cuda_sha256(), **results}, indent=1))
    return 0 if ok else 1


# =============================== Receipt ===============================


def cuda_sha256():
    return hashlib.sha256(CUDA_SRC.encode()).hexdigest()


def script_sha256():
    """Hash of this file. Under `colab run` it executes as a notebook cell, so recover the cell text."""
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
    """JSON-safe copy: floats to 6 significant digits, non-finite to null, keys to strings."""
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
    sys.stdout.write(f"\n===E36_JSON_BEGIN===\n{text}\n===E36_JSON_END===\n")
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
        "python_version": platform.python_version(), "sdpa_backend": sdpa_backend(), "process_id": os.getpid(),
    }
    _progress["stage"] = "compiling CUDA kernels"
    log(f"{name}, driver {payload['hardware']['driver_version']}; compiling CUDA kernels")
    lib, payload["nvcc_build"] = build_so()
    torch.zeros(1, device="cuda")  # make sure the context exists before the runtime is queried
    payload["kernel_facts"] = facts = kernel_facts(lib)
    log("E36 plan: " + "  ".join(f"M={M} {p['kernel']} splits={p['num_splits']} waves={p['waves']:.2f}" for M, p in facts["e36_plan"].items()))
    had = hadamard128()
    ctx = {
        "lib": lib, "meter": meter, "had": had, "stream": torch.cuda.current_stream().cuda_stream, "plan": facts["e36_plan"],
        "events": [torch.cuda.Event(enable_timing=True) for _ in range(MAX_TIMED_ITERS + 1)],
        "l2_flush": torch.zeros(8 << 20, device="cuda", dtype=torch.float32),
    }
    payload["positive_controls"] = positive_controls(ctx)
    log(f"positive controls pass: INT8 unpack {payload['positive_controls']['int8_unpack_exact']}/1024, "
        f"wrong bias {payload['positive_controls']['int8_unpack_exact_with_wrong_bias']}/1024")
    negative, failures = payload["negative_controls"], payload["correctness_failures"]
    payload["block_order"] = {}
    for trial, seed in enumerate(SEEDS):
        _progress["stage"] = f"seed {seed}: building weights and inputs"
        torch.manual_seed(seed)
        w, packed, packed_unfolded = build_weights(had)
        cells = {}
        for M in M_LIST:
            d = build_inputs(M, w, seed)
            cells[M] = {"d": d, "ref32": fp32_reference(w, d), "ref16": {}, "arms": make_arms(ctx, M, w, packed, d)}
        _progress["stage"] = f"seed {seed}: pre-timing correctness gate"
        payload["pre_timing_checks"][seed] = {}
        for M in M_LIST:
            gate = pre_timing_gate(ctx, cells[M], seed, M, packed_unfolded)
            payload["pre_timing_checks"][seed][M] = gate["checks"]
            negative += gate["negative_controls"]
            failures += gate["failures"]
        if trial == 0:
            payload["short_context_checks"], bad = short_context_checks(ctx, w, packed, cells, seed)
            failures += bad
        failures += [f"negative control not rejected: seed {seed} M={c['M']} {c['control']}" for c in negative if c["seed"] == seed and not c["rejected"]]
        if failures:
            payload.update(status="STOPPED_AT_CORRECTNESS_GATE", verdict="E36_REJECTED_FAIL_CLOSED", verdict_reasons=list(failures))
            log(f"correctness gate failed before timing: {failures[:4]}")
            return
        e36_cos = min(payload["pre_timing_checks"][seed][M]["attention"]["e36_int8"]["cosine"] for M in M_LIST)
        log(f"seed {seed}: all {len(ARMS)} arms pass the pre-timing gate (worst e36 attention cosine {e36_cos:.6f})")
        if trial == 0:
            _progress["stage"] = "burn-in"
            burn = cells[4]["arms"]["e35_hybrid"].layer
            payload["burn_in"] = burn_in(ctx, burn)
            meter.probe_counter(burn)
            payload["energy"] = {"source": meter.source, "counter_probe": meter.counter_probe, "is_fallback": not meter.use_counter}
            log(f"burn-in {payload['burn_in']}; energy source: {meter.source} ({meter.counter_probe})")
        payload["block_order"][seed] = run_seed(ctx, seed, w, packed, cells, raw)
        del cells, d, w, packed, packed_unfolded
        torch.cuda.empty_cache()
    summary, calls = summarize(raw)
    payload["summary"] = summary
    verdict, reasons, failures = decide(summary, calls, negative, failures)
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
    raw = {"attention": {}, "layer": {}}
    payload = {
        "schema_version": "boylenet.silicon.e36.validated_vs_e35_and_fp16_32k.v1",
        "experiment_id": "SILICON-E36-INT8-VS-E35-AND-FP16-32K-M1-TO-M16",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulation_only": False,
        "fleet_watt_credit_w": 0.0,
        "status": "INCOMPLETE",
        "verdict": None,
        "verdict_rule": VERDICT_RULE,
        "gates": {**{f"{rg}/{kind}": v for (rg, kind), v in GATES.items()}, "attention/e36_vs_e35_direct": E36_VS_E35_ATTENTION_GATE},
        "headline_metrics": list(HEADLINE),
        "secondary_metric": SECONDARY,
        "script_sha256": sha,
        "script_sha256_source": sha_source,
        "cuda_source_sha256": cuda_sha256(),
        "model_config": {
            "arch": "Llama-3-8B-shaped decode layer, synthetic weights and KV cache", "d_model": D_MODEL, "h_q": H_Q,
            "h_kv": H_KV, "head_dim": HEAD_DIM, "d_ff": D_FF, "seq_len": SEQ_LEN, "M": M_LIST,
        },
        "protocol": {
            "seeds": SEEDS, "blocks_per_arm_per_seed": 2, "min_timed_iters_per_block": MIN_TIMED_ITERS,
            "block_window_s": BLOCK_WINDOW_S, "warmup_s_per_block": WARMUP_S, "reference_clock_mhz": REF_CLOCK_MHZ, "arms": ARMS,
            "ordering": "(M, regime) groups shuffled, arms shuffled inside each group, then the whole sequence reversed",
        },
        "notes": [
            "Headline latency is raw: wall ms and CUDA-event ms per iteration.",
            ("The clock-adjusted ms (wall ms x SM MHz / 1335) is a secondary estimate, not an equal-clock measurement. It assumes "
             "latency scales with SM clock and over-corrects memory-bound kernels."),
            "tok/s and mJ/tok for 32L are one measured layer x 32, not a 32-layer run.",
            "Energy is total board energy, idle draw included.",
            "effective_memory_gb_s is minimum logical bytes / wall time, not a bus counter.",
            ("E36 asks the driver for the 64 KB shared-memory split; E35 keeps the default setting it was published with. E36 changes "
             "the MMA shape, memory layout, softmax, split count and pass count together, so this run cannot attribute the gain to any one."),
            "Inputs repeat within a block. The L2 is flushed once before each block, and each iteration streams far more than the 4 MB L2.",
            "Three seeds in one session on one board: the 95% intervals (Student t, 2 d.o.f.) do not cover board or session variation.",
            "The layer omits RMSNorm and RoPE, and new K/V rows are quantized but not appended to the cache.",
            "The FP16 arms do not quantize weights, so the layer error of both quantized arms includes W4 weight error.",
        ],
        "pre_timing_checks": {}, "short_context_checks": [], "negative_controls": [], "correctness_failures": [],
    }
    exit_code = 0
    try:
        with torch.inference_mode():
            run_bench(payload, raw)
    except Exception as exc:  # noqa: BLE001 - still emit what was measured, with no verdict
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
