#!/usr/bin/env python3
"""Operation SILICON Cloud Benchmark #3 — Real SM75 (Tesla T4) Fused Triton Packed-INT4 (group=32)
vs Fused Triton INT8 vs FP16 Single-K Decode Dot-Product Kernel (Q @ K^T, bh=32) across 4K..65536.

Tests whether in-register nibble unpacking in a fused Triton INT4 kernel crosses over INT8 and
breaks past 400 GB/s FP16-equivalent bandwidth on Tesla T4 GDDR6 while cutting K-cache VRAM by 71.88%.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import UTC, datetime

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_i8_kv_dot(
    q_ptr, k_i8_ptr, s_ptr, out_ptr, S, D: tl.constexpr, BLOCK_S: tl.constexpr
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, D)
    mask_s = offs_s < S
    q = tl.load(q_ptr + pid_bh * D + offs_d).to(tl.float32)
    k = tl.load(
        k_i8_ptr + pid_bh * S * D + offs_s[:, None] * D + offs_d[None, :],
        mask=mask_s[:, None],
        other=0,
    ).to(tl.float32)
    sc = tl.load(s_ptr + pid_bh * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)
    acc = tl.sum(k * q[None, :], axis=1) * sc
    tl.store(out_ptr + pid_bh * S + offs_s, acc.to(tl.float16), mask=mask_s)


@triton.jit
def _fused_i4_kv_dot(
    q_ptr,
    k_pk_ptr,
    s_ptr,
    out_ptr,
    S,
    HALF_D: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Fused register-unpacked symmetric INT4 (group_size=32, 2 nibbles/byte) KV dot product."""
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_hd = tl.arange(0, HALF_D)  # 0..63 for D=128
    mask_s = offs_s < S

    # Load even/odd query elements [HALF_D]
    q_even = tl.load(q_ptr + pid_bh * (2 * HALF_D) + 2 * offs_hd).to(tl.float32)
    q_odd = tl.load(q_ptr + pid_bh * (2 * HALF_D) + 2 * offs_hd + 1).to(tl.float32)

    # Load packed uint8 K [BLOCK_S, HALF_D]
    pk = tl.load(
        k_pk_ptr + pid_bh * S * HALF_D + offs_s[:, None] * HALF_D + offs_hd[None, :],
        mask=mask_s[:, None],
        other=0,
    )
    hi = ((pk >> 4).to(tl.int32) - 8).to(tl.float32)
    lo = ((pk & 0x0F).to(tl.int32) - 8).to(tl.float32)

    # Group index for each packed pair (group_size=32 => 16 packed bytes per group)
    grp_idx = offs_hd // 16
    sc = tl.load(
        s_ptr
        + pid_bh * S * NUM_GROUPS
        + offs_s[:, None] * NUM_GROUPS
        + grp_idx[None, :],
        mask=mask_s[:, None],
        other=0.0,
    ).to(tl.float32)

    acc = tl.sum((hi * q_even[None, :] + lo * q_odd[None, :]) * sc, axis=1)
    tl.store(out_ptr + pid_bh * S + offs_s, acc.to(tl.float16), mask=mask_s)


def run_sweep(device: torch.device) -> list[dict]:
    bh = 32  # 4 layers * 8 kv_heads so 65536 fits comfortably in 15 GB T4 VRAM for FP16 comparison too
    head_dim = 128
    half_d = head_dim // 2
    num_groups = head_dim // 32
    rows = []

    for seq_len in (4096, 8192, 16384, 32768, 65536):
        torch.manual_seed(100 + seq_len)
        k_fp16 = torch.randn(
            (bh, seq_len, head_dim), device=device, dtype=torch.float16
        )
        q = torch.randn((bh, 1, head_dim), device=device, dtype=torch.float16)
        q_flat = q.squeeze(1).contiguous()

        # INT8 prep
        s8 = k_fp16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        k_i8 = torch.round(k_fp16 / s8).clamp(-127, 127).to(torch.int8).contiguous()
        s8_flat = s8.squeeze(-1).contiguous()

        # Packed INT4 prep (group_size=32)
        grp = k_fp16.view(bh, seq_len, num_groups, 32)
        s4 = grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
        q4 = (
            (torch.round(grp / s4).clamp(-7, 7) + 8)
            .to(torch.uint8)
            .view(bh, seq_len, head_dim)
        )
        k_pk = ((q4[..., 0::2] << 4) | (q4[..., 1::2] & 0x0F)).contiguous()
        s4_flat = s4.squeeze(-1).contiguous()

        iters = 30 if seq_len <= 16384 else 15
        # FP16 PyTorch bmm
        for _ in range(5):
            ref = torch.bmm(q, k_fp16.transpose(1, 2)).squeeze(1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            ref = torch.bmm(q, k_fp16.transpose(1, 2)).squeeze(1)
        torch.cuda.synchronize(device)
        ms_fp16 = ((time.perf_counter() - t0) / iters) * 1000.0

        # Triton Fused INT8
        out8 = torch.empty((bh, seq_len), device=device, dtype=torch.float16)
        grid = (bh, (seq_len + 31) // 32)
        for _ in range(5):
            _fused_i8_kv_dot[grid](
                q_flat, k_i8, s8_flat, out8, seq_len, D=head_dim, BLOCK_S=32
            )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _fused_i8_kv_dot[grid](
                q_flat, k_i8, s8_flat, out8, seq_len, D=head_dim, BLOCK_S=32
            )
        torch.cuda.synchronize(device)
        ms_i8 = ((time.perf_counter() - t0) / iters) * 1000.0
        rmse_i8 = float(
            torch.sqrt(torch.mean((ref.float() - out8.float()) ** 2)).item()
        )

        # Triton Fused Packed INT4
        out4 = torch.empty((bh, seq_len), device=device, dtype=torch.float16)
        for _ in range(5):
            _fused_i4_kv_dot[grid](
                q_flat,
                k_pk,
                s4_flat,
                out4,
                seq_len,
                HALF_D=half_d,
                NUM_GROUPS=num_groups,
                BLOCK_S=32,
            )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            _fused_i4_kv_dot[grid](
                q_flat,
                k_pk,
                s4_flat,
                out4,
                seq_len,
                HALF_D=half_d,
                NUM_GROUPS=num_groups,
                BLOCK_S=32,
            )
        torch.cuda.synchronize(device)
        ms_i4 = ((time.perf_counter() - t0) / iters) * 1000.0
        rmse_i4 = float(
            torch.sqrt(torch.mean((ref.float() - out4.float()) ** 2)).item()
        )

        fp16_bytes = bh * seq_len * head_dim * 2
        i4_phys_bytes = bh * (seq_len * half_d + seq_len * num_groups * 2 + seq_len * 2)
        rows.append(
            {
                "bh": bh,
                "seq_len": seq_len,
                "fp16_ms": round(ms_fp16, 4),
                "triton_i8_ms": round(ms_i8, 4),
                "triton_i4_ms": round(ms_i4, 4),
                "i4_vs_fp16_speedup": round(ms_fp16 / ms_i4, 3),
                "i4_vs_i8_speedup": round(ms_i8 / ms_i4, 3),
                "i4_physical_gbps": round((i4_phys_bytes / (ms_i4 / 1000.0)) / 1e9, 2),
                "i4_fp16_equiv_gbps": round((fp16_bytes / (ms_i4 / 1000.0)) / 1e9, 2),
                "i8_rmse": round(rmse_i8, 5),
                "i4_rmse": round(rmse_i4, 5),
                "vram_fp16_mb": round(fp16_bytes / 1e6, 2),
                "vram_i4_mb": round(
                    (bh * (seq_len * half_d + seq_len * num_groups * 2)) / 1e6, 2
                ),
            }
        )
        del k_fp16, k_i8, k_pk, out8, out4, ref
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    payload = {
        "schema": "boylenet.silicon.colab_triton_int4_kv_benchmark.v1",
        "provenance": "MEASURED_CLOUD_COLAB_HARDWARE",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": getattr(triton, "__version__", "unknown"),
            "cuda": torch.version.cuda,
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "vram_mib": round(props.total_memory / (1024 * 1024), 1),
        },
        "int4_vs_int8_vs_fp16_sweep": run_sweep(device),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
