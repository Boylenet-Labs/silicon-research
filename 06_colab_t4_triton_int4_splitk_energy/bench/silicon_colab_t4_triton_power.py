#!/usr/bin/env python3
"""Operation SILICON Cloud Benchmark #2 — Real SM75 (Tesla T4) Fused Triton INT8 K-Cache Kernel
vs Unfused PyTorch Dequantization + Live nvidia-smi Board Power (TFLOPS/W) & MoE Routing.

Tests the exact hypothesis from Bundle 05 (which proved unfused PyTorch INT8 dequant paid a 3.09x
decode latency penalty on T4 SM75) by compiling and executing a fused Triton INT8 single-K decode
dot-product kernel (Q @ K^T, bh=64) on hardware Tesla T4 GDDR6, plus sampling GPU board power draw.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime

import torch


def sample_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def bench_kv_fused_vs_unfused(device: torch.device) -> dict:
    """Compare FP16, Unfused INT8, and Fused Triton INT8 single-K (Q @ K^T) decode."""
    results: dict = {"triton_available": False, "seq_results": []}
    triton = None
    tl = None
    try:
        import triton as _triton
        import triton.language as _tl

        triton = _triton
        tl = _tl
        results["triton_available"] = True
        results["triton_version"] = getattr(_triton, "__version__", "unknown")
    except (ImportError, RuntimeError) as exc:
        results["triton_import_error"] = f"{type(exc).__name__}: {exc}"

    if triton is not None and tl is not None:

        @triton.jit
        def _fused_i8_kv_dot_kernel(
            q_ptr,
            k_i8_ptr,
            s_ptr,
            out_ptr,
            S,
            D: tl.constexpr,
            BLOCK_S: tl.constexpr,
        ):
            pid_bh = tl.program_id(0)
            pid_s = tl.program_id(1)
            offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
            offs_d = tl.arange(0, D)
            mask_s = offs_s < S
            # Load query [D]
            q = tl.load(q_ptr + pid_bh * D + offs_d).to(tl.float32)
            # Load quantized K [BLOCK_S, D] and per-token scale [BLOCK_S]
            k_ptrs = k_i8_ptr + pid_bh * S * D + offs_s[:, None] * D + offs_d[None, :]
            k_i8 = tl.load(k_ptrs, mask=mask_s[:, None], other=0).to(tl.float32)
            sc = tl.load(s_ptr + pid_bh * S + offs_s, mask=mask_s, other=0.0).to(
                tl.float32
            )
            # Fused dequant + dot product in registers (zero intermediate FP16 VRAM write!)
            acc = tl.sum(k_i8 * q[None, :], axis=1) * sc
            tl.store(out_ptr + pid_bh * S + offs_s, acc.to(tl.float16), mask=mask_s)

    bh = 64  # 8 layers * 8 kv_heads
    head_dim = 128
    for seq_len in (2048, 4096, 8192, 16384):
        torch.manual_seed(42 + seq_len)
        k_fp16 = torch.randn(
            (bh, seq_len, head_dim), device=device, dtype=torch.float16
        )
        q = torch.randn((bh, 1, head_dim), device=device, dtype=torch.float16)
        scales = k_fp16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        k_i8 = torch.round(k_fp16 / scales).clamp(-127, 127).to(torch.int8).contiguous()
        scales_flat = scales.squeeze(-1).contiguous()
        q_flat = q.squeeze(1).contiguous()

        iters = 40
        # 1. FP16 baseline
        for _ in range(8):
            ref = torch.bmm(q, k_fp16.transpose(1, 2)).squeeze(1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            ref = torch.bmm(q, k_fp16.transpose(1, 2)).squeeze(1)
        torch.cuda.synchronize(device)
        ms_fp16 = ((time.perf_counter() - t0) / iters) * 1000.0

        # 2. Unfused PyTorch INT8 dequant
        for _ in range(8):
            out_unfused = torch.bmm(
                q, (k_i8.to(torch.float16) * scales).transpose(1, 2)
            ).squeeze(1)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            out_unfused = torch.bmm(
                q, (k_i8.to(torch.float16) * scales).transpose(1, 2)
            ).squeeze(1)
        torch.cuda.synchronize(device)
        ms_unfused = ((time.perf_counter() - t0) / iters) * 1000.0
        rmse_unfused = float(
            torch.sqrt(torch.mean((ref.float() - out_unfused.float()) ** 2)).item()
        )

        row = {
            "bh": bh,
            "seq_len": seq_len,
            "head_dim": head_dim,
            "fp16_ms": round(ms_fp16, 4),
            "unfused_i8_ms": round(ms_unfused, 4),
            "unfused_vs_fp16_ratio": round(ms_unfused / ms_fp16, 3),
            "unfused_rmse": round(rmse_unfused, 5),
        }

        # 3. Fused Triton INT8 kernel
        if triton is not None:
            out_tri = torch.empty((bh, seq_len), device=device, dtype=torch.float16)
            block_s = 32
            grid = (bh, (seq_len + block_s - 1) // block_s)
            try:
                for _ in range(8):
                    _fused_i8_kv_dot_kernel[grid](
                        q_flat,
                        k_i8,
                        scales_flat,
                        out_tri,
                        seq_len,
                        D=head_dim,
                        BLOCK_S=block_s,
                    )
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _fused_i8_kv_dot_kernel[grid](
                        q_flat,
                        k_i8,
                        scales_flat,
                        out_tri,
                        seq_len,
                        D=head_dim,
                        BLOCK_S=block_s,
                    )
                torch.cuda.synchronize(device)
                ms_tri = ((time.perf_counter() - t0) / iters) * 1000.0
                rmse_tri = float(
                    torch.sqrt(torch.mean((ref.float() - out_tri.float()) ** 2)).item()
                )
                # Effective bandwidth read: k_i8 (1B) + scales (2B/D) + out (2B)
                bytes_tri = bh * (
                    seq_len * head_dim * 1 + seq_len * 2 + seq_len * 2 + head_dim * 2
                )
                row.update(
                    {
                        "triton_fused_i8_ms": round(ms_tri, 4),
                        "triton_vs_fp16_speedup": round(ms_fp16 / ms_tri, 3),
                        "triton_vs_unfused_speedup": round(ms_unfused / ms_tri, 3),
                        "triton_effective_gbps": round(
                            (bytes_tri / (ms_tri / 1000.0)) / 1e9, 2
                        ),
                        "triton_rmse": round(rmse_tri, 5),
                    }
                )
            except (RuntimeError, ValueError) as exc:
                row["triton_runtime_error"] = f"{type(exc).__name__}: {exc}"

        results["seq_results"].append(row)
    return results


def bench_power_and_moe_routing(device: torch.device) -> dict:
    """Measure real GPU power draw (W) during GEMM & MoE Zipf vs Uniform expert batching."""
    idle_w = sample_power_w()
    torch.manual_seed(77)
    a = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    b = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    for _ in range(20):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 160
    powers = []
    for i in range(iters):
        _ = torch.matmul(a, b)
        if i in (40, 80, 120):
            torch.cuda.synchronize(device)
            pw = sample_power_w()
            if pw is not None:
                powers.append(pw)
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    tflops = (iters * 2.0 * (4096**3) / dt) / 1e12
    mean_w = sum(powers) / len(powers) if powers else None

    # MoE Top-1 Expert Batching (64 experts, hidden=2048, ffn=1024, 128 tokens; eager loop)
    num_experts = 64
    weights = torch.randn((num_experts, 2048, 1024), device=device, dtype=torch.float16)
    x_tokens = torch.randn((128, 2048), device=device, dtype=torch.float16)
    # Zipf skewed (top-4 hot experts take 75% of tokens) vs Uniform (all 64 experts ~2 tokens each)
    moe_rows = []
    for mode in ("zipf_skewed_hot4", "uniform_all64"):
        if mode == "zipf_skewed_hot4":
            expert_ids = [i % 4 if i < 96 else (4 + (i % 60)) for i in range(128)]
        else:
            expert_ids = [i % 64 for i in range(128)]
        buckets: dict[int, list[int]] = {}
        for tok_idx, eid in enumerate(expert_ids):
            buckets.setdefault(eid, []).append(tok_idx)
        bucket_tensors = [
            (eid, torch.tensor(idxs, device=device)) for eid, idxs in buckets.items()
        ]
        for _ in range(5):
            for eid, idx_t in bucket_tensors:
                _ = torch.matmul(x_tokens.index_select(0, idx_t), weights[eid])
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            for eid, idx_t in bucket_tensors:
                _ = torch.matmul(x_tokens.index_select(0, idx_t), weights[eid])
        torch.cuda.synchronize(device)
        ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
        moe_rows.append(
            {
                "routing_mode": mode,
                "active_experts": len(buckets),
                "mean_ms": round(ms, 4),
                "tokens_per_sec": round(128.0 / (ms / 1000.0), 1),
            }
        )

    return {
        "idle_power_w": idle_w,
        "gemm_active_power_samples_w": powers,
        "gemm_mean_power_w": round(mean_w, 2) if mean_w is not None else None,
        "gemm_sustained_tflops": round(tflops, 3),
        "gemm_tflops_per_watt": round(tflops / mean_w, 4)
        if (mean_w and mean_w > 0)
        else None,
        "moe_routing_comparison": moe_rows,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU not available"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    payload = {
        "schema": "boylenet.silicon.colab_triton_power_benchmark.v1",
        "provenance": "MEASURED_CLOUD_COLAB_HARDWARE",
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "vram_mib": round(props.total_memory / (1024 * 1024), 1),
        },
        "kv_fused_triton_vs_unfused": bench_kv_fused_vs_unfused(device),
        "power_and_moe_routing": bench_power_and_moe_routing(device),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
