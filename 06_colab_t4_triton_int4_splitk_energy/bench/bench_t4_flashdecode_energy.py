#!/usr/bin/env python3
"""Cloud Tesla T4 (SM75) Experiment #4:
Fused Triton Split-K 8-head MHA (Hq = Hk = Hv = 8, 1:1 KV head ratio — distinct from
Bundle 01's 16:8 GQA) FlashDecoding (full K+V INT8 & Packed-INT4 vs FP16 SDPA)
+ Live GPU Board Energy (mJ per attention-layer call) Measurement via nvidia-smi.
Real hardware experiment on Google Colab Tesla T4 (40 SMs, 320 GB/s spec GDDR6, 70 W TDP).
Single-run, fixed-order sweep; note quantize_int4_packed uses per-token clamp(-8, 7).
"""

import hashlib
import json
import math
import subprocess
import threading
import time
from datetime import UTC, datetime
from functools import partial

import torch
import triton
import triton.language as tl


@triton.jit
def _splitk_kv_int8_kernel(
    Q_ptr,
    Kq_ptr,
    Ks_ptr,
    Vq_ptr,
    Vs_ptr,
    Out_acc_ptr,
    Out_m_ptr,
    Out_l_ptr,
    seq_len,
    sm_scale,
    stride_q_bh,
    stride_q_d,
    stride_k_bh,
    stride_k_s,
    stride_k_d,
    stride_ks_bh,
    stride_ks_s,
    stride_o_bh,
    stride_o_sp,
    stride_o_d,
    stride_ml_bh,
    stride_ml_sp,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    d_offs = tl.arange(0, HEAD_DIM)
    q = (
        tl.load(Q_ptr + bh * stride_q_bh + d_offs * stride_q_d).to(tl.float32)
        * sm_scale
    )

    chunk = tl.cdiv(seq_len, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, seq_len)

    m_i = -1e20
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for n0 in range(start_n, end_n, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N)
        mask = n_offs < end_n
        k_ptrs = (
            Kq_ptr
            + bh * stride_k_bh
            + n_offs[:, None] * stride_k_s
            + d_offs[None, :] * stride_k_d
        )
        ks_ptrs = Ks_ptr + bh * stride_ks_bh + n_offs * stride_ks_s
        kq = tl.load(k_ptrs, mask=mask[:, None], other=0).to(tl.float32)
        ks = tl.load(ks_ptrs, mask=mask, other=0.0).to(tl.float32)
        k = kq * ks[:, None]

        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(mask, scores, -1e20)

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(mask, p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=0)

        v_ptrs = (
            Vq_ptr
            + bh * stride_k_bh
            + n_offs[:, None] * stride_k_s
            + d_offs[None, :] * stride_k_d
        )
        vs_ptrs = Vs_ptr + bh * stride_ks_bh + n_offs * stride_ks_s
        vq = tl.load(v_ptrs, mask=mask[:, None], other=0).to(tl.float32)
        vs = tl.load(vs_ptrs, mask=mask, other=0.0).to(tl.float32)
        v = vq * vs[:, None]

        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
        l_i = l_new

    tl.store(
        Out_acc_ptr + bh * stride_o_bh + sp * stride_o_sp + d_offs * stride_o_d, acc
    )
    tl.store(Out_m_ptr + bh * stride_ml_bh + sp * stride_ml_sp, m_i)
    tl.store(Out_l_ptr + bh * stride_ml_bh + sp * stride_ml_sp, l_i)


@triton.jit
def _splitk_kv_int4_kernel(
    Q_ptr,
    Kpack_ptr,
    Ks_ptr,
    Vpack_ptr,
    Vs_ptr,
    Out_acc_ptr,
    Out_m_ptr,
    Out_l_ptr,
    seq_len,
    sm_scale,
    stride_q_bh,
    stride_q_d,
    stride_kp_bh,
    stride_kp_s,
    stride_kp_d2,
    stride_ks_bh,
    stride_ks_s,
    stride_o_bh,
    stride_o_sp,
    stride_o_d,
    stride_ml_bh,
    stride_ml_sp,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    d2_offs = tl.arange(0, HALF_DIM)
    q_lo = (
        tl.load(Q_ptr + bh * stride_q_bh + (2 * d2_offs) * stride_q_d).to(tl.float32)
        * sm_scale
    )
    q_hi = (
        tl.load(Q_ptr + bh * stride_q_bh + (2 * d2_offs + 1) * stride_q_d).to(
            tl.float32
        )
        * sm_scale
    )

    chunk = tl.cdiv(seq_len, NUM_SPLITS)
    start_n = sp * chunk
    end_n = tl.minimum(start_n + chunk, seq_len)

    m_i = -1e20
    l_i = 0.0
    acc_lo = tl.zeros([HALF_DIM], dtype=tl.float32)
    acc_hi = tl.zeros([HALF_DIM], dtype=tl.float32)

    for n0 in range(start_n, end_n, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N)
        mask = n_offs < end_n
        kp_ptrs = (
            Kpack_ptr
            + bh * stride_kp_bh
            + n_offs[:, None] * stride_kp_s
            + d2_offs[None, :] * stride_kp_d2
        )
        ks_ptrs = Ks_ptr + bh * stride_ks_bh + n_offs * stride_ks_s
        kp = tl.load(kp_ptrs, mask=mask[:, None], other=0).to(tl.int32)
        ks = tl.load(ks_ptrs, mask=mask, other=0.0).to(tl.float32)

        k_lo = ((kp & 0x0F) - 8).to(tl.float32) * ks[:, None]
        k_hi = (((kp >> 4) & 0x0F) - 8).to(tl.float32) * ks[:, None]

        scores = tl.sum(k_lo * q_lo[None, :] + k_hi * q_hi[None, :], axis=1)
        scores = tl.where(mask, scores, -1e20)

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        p = tl.where(mask, p, 0.0)
        l_new = l_i * alpha + tl.sum(p, axis=0)

        vp_ptrs = (
            Vpack_ptr
            + bh * stride_kp_bh
            + n_offs[:, None] * stride_kp_s
            + d2_offs[None, :] * stride_kp_d2
        )
        vs_ptrs = Vs_ptr + bh * stride_ks_bh + n_offs * stride_ks_s
        vp = tl.load(vp_ptrs, mask=mask[:, None], other=0).to(tl.int32)
        vs = tl.load(vs_ptrs, mask=mask, other=0.0).to(tl.float32)

        v_lo = ((vp & 0x0F) - 8).to(tl.float32) * vs[:, None]
        v_hi = (((vp >> 4) & 0x0F) - 8).to(tl.float32) * vs[:, None]

        acc_lo = acc_lo * alpha + tl.sum(p[:, None] * v_lo, axis=0)
        acc_hi = acc_hi * alpha + tl.sum(p[:, None] * v_hi, axis=0)
        m_i = m_new
        l_i = l_new

    tl.store(
        Out_acc_ptr + bh * stride_o_bh + sp * stride_o_sp + (2 * d2_offs) * stride_o_d,
        acc_lo,
    )
    tl.store(
        Out_acc_ptr
        + bh * stride_o_bh
        + sp * stride_o_sp
        + (2 * d2_offs + 1) * stride_o_d,
        acc_hi,
    )
    tl.store(Out_m_ptr + bh * stride_ml_bh + sp * stride_ml_sp, m_i)
    tl.store(Out_l_ptr + bh * stride_ml_bh + sp * stride_ml_sp, l_i)


@triton.jit
def _splitk_reduce_kernel(
    In_acc_ptr,
    In_m_ptr,
    In_l_ptr,
    Out_ptr,
    stride_i_bh,
    stride_i_sp,
    stride_i_d,
    stride_ml_bh,
    stride_ml_sp,
    stride_o_bh,
    stride_o_d,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    sp_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)

    ms = tl.load(In_m_ptr + bh * stride_ml_bh + sp_offs * stride_ml_sp)
    ls = tl.load(In_l_ptr + bh * stride_ml_bh + sp_offs * stride_ml_sp)
    m_global = tl.max(ms, axis=0)
    w = tl.exp(ms - m_global)
    l_global = tl.sum(ls * w, axis=0)

    accs = tl.load(
        In_acc_ptr
        + bh * stride_i_bh
        + sp_offs[:, None] * stride_i_sp
        + d_offs[None, :] * stride_i_d
    )
    out = tl.sum(accs * w[:, None], axis=0) / tl.maximum(l_global, 1e-12)
    tl.store(Out_ptr + bh * stride_o_bh + d_offs * stride_o_d, out.to(tl.float16))


def quantize_int8(x: torch.Tensor):
    scale = (x.abs().amax(dim=-1) / 127.0).clamp(min=1e-6).to(torch.float16)
    q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q, scale


def quantize_int4_packed(x: torch.Tensor):
    scale = (x.abs().amax(dim=-1) / 7.0).clamp(min=1e-6).to(torch.float16)
    q = torch.clamp(torch.round(x / scale.unsqueeze(-1)), -8, 7).to(torch.int32) + 8
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8).contiguous()
    return packed, scale


def time_fn(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def sample_power_during(fn, duration_s=1.8):
    readings = []
    stop_flag = False

    def poller():
        while not stop_flag:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw,temperature.gpu,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            parts = [float(p.strip()) for p in out.split(",")]
            readings.append(parts)
            time.sleep(0.15)

    t = threading.Thread(target=poller, daemon=True)
    t.start()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while time.perf_counter() - t0 < duration_s:
        fn()
        iters += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    stop_flag = True
    t.join(timeout=2.0)
    avg_w = sum(r[0] for r in readings) / max(len(readings), 1)
    avg_temp = sum(r[1] for r in readings) / max(len(readings), 1)
    avg_clk = sum(r[2] for r in readings) / max(len(readings), 1)
    ms_per_iter = (elapsed * 1000.0) / max(iters, 1)
    mj_per_iter = avg_w * ms_per_iter  # W * ms = mJ!
    return {
        "iters": iters,
        "elapsed_s": round(elapsed, 4),
        "ms_per_call": round(ms_per_iter, 4),
        "avg_board_power_w": round(avg_w, 2),
        "power_samples": len(readings),
        "mj_per_call": round(mj_per_iter, 4),
        "avg_temp_c": round(avg_temp, 1),
        "avg_sm_mhz": round(avg_clk, 1),
    }


def main():
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count
    sm_scale = 1.0 / math.sqrt(128)

    # Low-batch 8-head MHA shape (B=1, Hq=Hk=Hv=8, D=128; 1:1 KV head ratio,
    # distinct from Bundle 01's 16:8 GQA) -> Split-K=1 launches only 8 CTAs on 40 SMs
    # (at most 8/40 SMs can run concurrently by launch geometry alone).
    bh = 8
    d = 128
    results_splitk = []

    for seq in [4096, 16384, 32768, 65536]:
        torch.manual_seed(42)
        q = torch.randn((bh, d), device="cuda", dtype=torch.float16)
        k = torch.randn((bh, seq, d), device="cuda", dtype=torch.float16) * 0.5
        v = torch.randn((bh, seq, d), device="cuda", dtype=torch.float16) * 0.5
        kq, ks = quantize_int8(k)
        vq, vs = quantize_int8(v)
        kp, kps = quantize_int4_packed(k)
        vp, vps = quantize_int4_packed(v)

        # Reference FP16 PyTorch SDPA
        q_4d = q.view(1, bh, 1, d)
        k_4d = k.view(1, bh, seq, d)
        v_4d = v.view(1, bh, seq, d)
        ref = torch.nn.functional.scaled_dot_product_attention(q_4d, k_4d, v_4d).view(
            bh, d
        )
        fp16_ms = time_fn(
            partial(torch.nn.functional.scaled_dot_product_attention, q_4d, k_4d, v_4d)
        )

        row = {
            "bh": bh,
            "head_dim": d,
            "seq_len": seq,
            "fp16_sdpa_ms": round(fp16_ms, 4),
            "fp16_kv_bytes_mb": round((2 * bh * seq * d * 2) / (1024 * 1024), 2),
            "int8_kv_bytes_mb": round((2 * bh * seq * (d + 2)) / (1024 * 1024), 2),
            "int4_kv_bytes_mb": round((2 * bh * seq * (d // 2 + 2)) / (1024 * 1024), 2),
            "splits": {},
        }

        for num_splits in [1, 4, 8, 16]:
            acc = torch.empty((bh, num_splits, d), device="cuda", dtype=torch.float32)
            m_buf = torch.empty((bh, num_splits), device="cuda", dtype=torch.float32)
            l_buf = torch.empty((bh, num_splits), device="cuda", dtype=torch.float32)
            out8 = torch.empty((bh, d), device="cuda", dtype=torch.float16)
            out4 = torch.empty((bh, d), device="cuda", dtype=torch.float16)

            def run_int8(
                _q=q,
                _kq=kq,
                _ks=ks,
                _vq=vq,
                _vs=vs,
                _acc=acc,
                _m_buf=m_buf,
                _l_buf=l_buf,
                _out8=out8,
                _seq=seq,
                _num_splits=num_splits,
            ):
                _splitk_kv_int8_kernel[(bh, _num_splits)](
                    _q,
                    _kq,
                    _ks,
                    _vq,
                    _vs,
                    _acc,
                    _m_buf,
                    _l_buf,
                    _seq,
                    sm_scale,
                    _q.stride(0),
                    _q.stride(1),
                    _kq.stride(0),
                    _kq.stride(1),
                    _kq.stride(2),
                    _ks.stride(0),
                    _ks.stride(1),
                    _acc.stride(0),
                    _acc.stride(1),
                    _acc.stride(2),
                    _m_buf.stride(0),
                    _m_buf.stride(1),
                    HEAD_DIM=d,
                    BLOCK_N=64,
                    NUM_SPLITS=_num_splits,
                    num_warps=4,
                )
                _splitk_reduce_kernel[(bh,)](
                    _acc,
                    _m_buf,
                    _l_buf,
                    _out8,
                    _acc.stride(0),
                    _acc.stride(1),
                    _acc.stride(2),
                    _m_buf.stride(0),
                    _m_buf.stride(1),
                    _out8.stride(0),
                    _out8.stride(1),
                    HEAD_DIM=d,
                    NUM_SPLITS=_num_splits,
                    num_warps=2,
                )

            def run_int4(
                _q=q,
                _kp=kp,
                _kps=kps,
                _vp=vp,
                _vps=vps,
                _acc=acc,
                _m_buf=m_buf,
                _l_buf=l_buf,
                _out4=out4,
                _seq=seq,
                _num_splits=num_splits,
            ):
                _splitk_kv_int4_kernel[(bh, _num_splits)](
                    _q,
                    _kp,
                    _kps,
                    _vp,
                    _vps,
                    _acc,
                    _m_buf,
                    _l_buf,
                    _seq,
                    sm_scale,
                    _q.stride(0),
                    _q.stride(1),
                    _kp.stride(0),
                    _kp.stride(1),
                    _kp.stride(2),
                    _kps.stride(0),
                    _kps.stride(1),
                    _acc.stride(0),
                    _acc.stride(1),
                    _acc.stride(2),
                    _m_buf.stride(0),
                    _m_buf.stride(1),
                    HEAD_DIM=d,
                    HALF_DIM=d // 2,
                    BLOCK_N=64,
                    NUM_SPLITS=_num_splits,
                    num_warps=4,
                )
                _splitk_reduce_kernel[(bh,)](
                    _acc,
                    _m_buf,
                    _l_buf,
                    _out4,
                    _acc.stride(0),
                    _acc.stride(1),
                    _acc.stride(2),
                    _m_buf.stride(0),
                    _m_buf.stride(1),
                    _out4.stride(0),
                    _out4.stride(1),
                    HEAD_DIM=d,
                    NUM_SPLITS=_num_splits,
                    num_warps=2,
                )

            int8_ms = time_fn(run_int8)
            int4_ms = time_fn(run_int4)
            rmse8 = float(
                torch.sqrt(torch.mean((out8.float() - ref.float()) ** 2)).item()
            )
            rmse4 = float(
                torch.sqrt(torch.mean((out4.float() - ref.float()) ** 2)).item()
            )
            fp16_bytes = 2 * bh * seq * d * 2
            row["splits"][str(num_splits)] = {
                "active_ctas": bh * num_splits,
                "int8_ms": round(int8_ms, 4),
                "int8_speedup_vs_fp16": round(fp16_ms / int8_ms, 3),
                "int8_eff_fp16_gbps": round(fp16_bytes / (int8_ms * 1e6), 1),
                "int8_rmse": round(rmse8, 5),
                "int4_ms": round(int4_ms, 4),
                "int4_speedup_vs_fp16": round(fp16_ms / int4_ms, 3),
                "int4_eff_fp16_gbps": round(fp16_bytes / (int4_ms * 1e6), 1),
                "int4_rmse": round(rmse4, 5),
            }
        results_splitk.append(row)

    # Energy per single-layer decode call at seq=65536 (bh=8, Split-K=8 vs FP16 SDPA)
    seq = 65536
    q = torch.randn((bh, d), device="cuda", dtype=torch.float16)
    k = torch.randn((bh, seq, d), device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn((bh, seq, d), device="cuda", dtype=torch.float16) * 0.5
    kq, ks = quantize_int8(k)
    vq, vs = quantize_int8(v)
    kp, kps = quantize_int4_packed(k)
    vp, vps = quantize_int4_packed(v)
    q_4d = q.view(1, bh, 1, d)
    k_4d = k.view(1, bh, seq, d)
    v_4d = v.view(1, bh, seq, d)
    sp_opt = 8
    acc = torch.empty((bh, sp_opt, d), device="cuda", dtype=torch.float32)
    m_buf = torch.empty((bh, sp_opt), device="cuda", dtype=torch.float32)
    l_buf = torch.empty((bh, sp_opt), device="cuda", dtype=torch.float32)
    out8 = torch.empty((bh, d), device="cuda", dtype=torch.float16)
    out4 = torch.empty((bh, d), device="cuda", dtype=torch.float16)

    def run_int8_opt():
        _splitk_kv_int8_kernel[(bh, sp_opt)](
            q,
            kq,
            ks,
            vq,
            vs,
            acc,
            m_buf,
            l_buf,
            seq,
            sm_scale,
            q.stride(0),
            q.stride(1),
            kq.stride(0),
            kq.stride(1),
            kq.stride(2),
            ks.stride(0),
            ks.stride(1),
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            m_buf.stride(0),
            m_buf.stride(1),
            HEAD_DIM=d,
            BLOCK_N=64,
            NUM_SPLITS=sp_opt,
            num_warps=4,
        )
        _splitk_reduce_kernel[(bh,)](
            acc,
            m_buf,
            l_buf,
            out8,
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            m_buf.stride(0),
            m_buf.stride(1),
            out8.stride(0),
            out8.stride(1),
            HEAD_DIM=d,
            NUM_SPLITS=sp_opt,
            num_warps=2,
        )

    def run_int4_opt():
        _splitk_kv_int4_kernel[(bh, sp_opt)](
            q,
            kp,
            kps,
            vp,
            vps,
            acc,
            m_buf,
            l_buf,
            seq,
            sm_scale,
            q.stride(0),
            q.stride(1),
            kp.stride(0),
            kp.stride(1),
            kp.stride(2),
            kps.stride(0),
            kps.stride(1),
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            m_buf.stride(0),
            m_buf.stride(1),
            HEAD_DIM=d,
            HALF_DIM=d // 2,
            BLOCK_N=64,
            NUM_SPLITS=sp_opt,
            num_warps=4,
        )
        _splitk_reduce_kernel[(bh,)](
            acc,
            m_buf,
            l_buf,
            out4,
            acc.stride(0),
            acc.stride(1),
            acc.stride(2),
            m_buf.stride(0),
            m_buf.stride(1),
            out4.stride(0),
            out4.stride(1),
            HEAD_DIM=d,
            NUM_SPLITS=sp_opt,
            num_warps=2,
        )

    energy_65k = {
        "fp16_sdpa": sample_power_during(
            lambda: torch.nn.functional.scaled_dot_product_attention(q_4d, k_4d, v_4d)
        ),
        "triton_splitk8_int8": sample_power_during(run_int8_opt),
        "triton_splitk8_int4": sample_power_during(run_int4_opt),
    }

    payload = {
        "schema": "boylenet.silicon.colab_t4_flashdecode_energy.v1",
        "provenance": "MEASURED_CLOUD_GPU_COLAB_A_T4",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "gpu_name": gpu_name,
            "sm_count": sm_count,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
        },
        # Legacy JSON key names preserved unchanged to match verbatim receipt schema;
        # measured workload is 8-head MHA (Hq=Hk=Hv=8, 1:1 KV ratio), not GQA.
        "gqa_splitk_sweep": results_splitk,
        "energy_65k_gqa8_per_layer": energy_65k,
    }
    raw = json.dumps(payload, sort_keys=True)
    payload["receipt_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
