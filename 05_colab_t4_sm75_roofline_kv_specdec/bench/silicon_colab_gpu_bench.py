#!/usr/bin/env python3
"""Operation SILICON Cloud Benchmark — Turing SM75 (Tesla T4) on Cloud GPU (Google Colab).

Measures real hardware FP32/FP16 GEMM roofline, PyTorch SDPA/Attention scaling,
single-tensor K-cache decode dot-product latency (FP16 vs INT8 per-token vs INT4 group-32
packed, sub_layers=8 timed and K-only byte footprints scaled to 32 layers),
and speculative decoding draft-length gamma effective speedup curve.
Outputs strict deterministic JSON to stdout with SHA-256 self-digest.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime

import torch


def run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, text=True, timeout=15
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f"ERR:{type(exc).__name__}:{exc}"


def bench_matmul(
    device: torch.device,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    warmup: int = 8,
    iters: int = 30,
) -> dict:
    torch.manual_seed(42)
    a = torch.randn((m, k), device=device, dtype=dtype)
    b = torch.randn((k, n), device=device, dtype=dtype)
    for _ in range(warmup):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        c = torch.matmul(a, b)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / iters
    flops = 2.0 * m * n * k
    tflops = (flops / dt) / 1e12
    bytes_moved = (m * k + k * n + m * n) * a.element_size()
    ai = flops / bytes_moved
    return {
        "shape": [m, n, k],
        "dtype": str(dtype).replace("torch.", ""),
        "median_or_mean_ms": round(
            dt * 1000.0, 4
        ),  # mean latency (key kept for schema compat)
        "tflops": round(tflops, 3),
        "arithmetic_intensity_flops_per_byte": round(ai, 2),
        "checksum_sample": round(float(c[0, 0].float().item()), 5),
    }


def bench_mem_bw(device: torch.device, size_mb: int = 256, iters: int = 40) -> dict:
    elems = (size_mb * 1024 * 1024) // 2  # fp16
    src = torch.randn(elems, device=device, dtype=torch.float16)
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / iters
    gbps = (2.0 * elems * 2 / dt) / 1e9  # read + write
    return {
        "size_mb": size_mb,
        "mean_ms": round(dt * 1000.0, 4),
        "effective_gbps": round(gbps, 2),
    }


def bench_sdpa(
    device: torch.device,
    seq_len: int,
    batch: int = 4,
    heads: int = 16,
    head_dim: int = 64,
    iters: int = 20,
) -> dict:
    torch.manual_seed(7)
    q = torch.randn(
        (batch, heads, seq_len, head_dim), device=device, dtype=torch.float16
    )
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for _ in range(5):
        _ = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize(device)
    dt = (time.perf_counter() - t0) / iters
    # Causal SDPA FLOPs ~ 2 * B * H * S^2 * D
    tflops = (2.0 * batch * heads * seq_len * seq_len * head_dim / dt) / 1e12
    return {
        "batch": batch,
        "heads": heads,
        "seq_len": seq_len,
        "head_dim": head_dim,
        "mean_ms": round(dt * 1000.0, 4),
        "effective_tflops": round(tflops, 3),
        "sample": round(float(out[0, 0, 0, 0].float().item()), 5),
    }


def bench_kv_cache_quant(
    device: torch.device,
    layers: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    seq_len: int = 8192,
    iters: int = 25,
) -> dict:
    """Measure single-tensor K-cache decode dot-product latency + logit RMSE: FP16 vs INT8 vs packed INT4.

    Times ``sub_layers = 8`` layers of ``Q @ K^T`` (single K tensor, not K+V) and scales the
    reported single-tensor (K-only) byte footprints to ``layers = 32``; multiply reported MB
    fields by 2 for full combined K+V cache capacity.
    """
    torch.manual_seed(123)
    # Single-step decode query reading single K tensor across sub_layers=8 (bytes scaled to 32 layers K-only)
    sub_layers = 8
    kv_fp16 = torch.randn(
        (sub_layers, kv_heads, seq_len, head_dim), device=device, dtype=torch.float16
    )
    q = torch.randn(
        (sub_layers, kv_heads, 1, head_dim), device=device, dtype=torch.float16
    )

    # FP16 reference decode dot-product
    for _ in range(5):
        ref = torch.matmul(q, kv_fp16.transpose(-1, -2))
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        ref = torch.matmul(q, kv_fp16.transpose(-1, -2))
    torch.cuda.synchronize(device)
    dt_fp16 = (time.perf_counter() - t0) / iters

    # INT8 per-token quantization
    scales8 = kv_fp16.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    kv_i8 = torch.round(kv_fp16 / scales8).clamp(-127, 127).to(torch.int8)
    for _ in range(5):
        deq8 = kv_i8.to(torch.float16) * scales8
        out8 = torch.matmul(q, deq8.transpose(-1, -2))
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        deq8 = kv_i8.to(torch.float16) * scales8
        out8 = torch.matmul(q, deq8.transpose(-1, -2))
    torch.cuda.synchronize(device)
    dt_i8 = (time.perf_counter() - t0) / iters
    rmse_i8 = float(torch.sqrt(torch.mean((ref.float() - out8.float()) ** 2)).item())

    # INT4 packed (2 nibbles per uint8) group_size=32
    grp = kv_fp16.view(sub_layers, kv_heads, seq_len, head_dim // 32, 32)
    scales4 = grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q4 = (torch.round(grp / scales4).clamp(-7, 7) + 8).to(torch.uint8)
    packed = (q4[..., 0::2] << 4) | (q4[..., 1::2] & 0x0F)
    for _ in range(5):
        hi = ((packed >> 4).to(torch.int8) - 8).to(torch.float16)
        lo = ((packed & 0x0F).to(torch.int8) - 8).to(torch.float16)
        unpacked = torch.stack((hi, lo), dim=-1).view_as(grp) * scales4
        out4 = torch.matmul(q, unpacked.view_as(kv_fp16).transpose(-1, -2))
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        hi = ((packed >> 4).to(torch.int8) - 8).to(torch.float16)
        lo = ((packed & 0x0F).to(torch.int8) - 8).to(torch.float16)
        unpacked = torch.stack((hi, lo), dim=-1).view_as(grp) * scales4
        out4 = torch.matmul(q, unpacked.view_as(kv_fp16).transpose(-1, -2))
    torch.cuda.synchronize(device)
    dt_i4 = (time.perf_counter() - t0) / iters
    rmse_i4 = float(torch.sqrt(torch.mean((ref.float() - out4.float()) ** 2)).item())

    # Single K-tensor byte footprint scaled to `layers` (multiply by 2 for full K+V cache)
    fp16_bytes = kv_fp16.numel() * 2 * (layers / sub_layers)
    i8_bytes = (kv_i8.numel() + scales8.numel() * 2) * (layers / sub_layers)
    i4_bytes = (packed.numel() + scales4.numel() * 2) * (layers / sub_layers)
    return {
        "layers_scaled_to": layers,
        "seq_len": seq_len,
        "fp16_mb": round(fp16_bytes / 1e6, 2),
        "int8_mb": round(i8_bytes / 1e6, 2),
        "int4_mb": round(i4_bytes / 1e6, 2),
        "fp16_ms": round(dt_fp16 * 1000.0, 4),
        "int8_deq_ms": round(dt_i8 * 1000.0, 4),
        "int4_deq_ms": round(dt_i4 * 1000.0, 4),
        "int8_logit_rmse": round(rmse_i8, 5),
        "int4_logit_rmse": round(rmse_i4, 5),
        "vram_savings_int8_pct": round((1.0 - i8_bytes / fp16_bytes) * 100.0, 2),
        "vram_savings_int4_pct": round((1.0 - i4_bytes / fp16_bytes) * 100.0, 2),
    }


def bench_speculative_gamma_sweep(device: torch.device) -> list[dict]:
    """Measure real batch-vs-step latency on GPU for draft (small) & verify (large) MLP blocks."""
    torch.manual_seed(99)
    w_target = torch.randn((4096, 4096), device=device, dtype=torch.float16)
    w_draft = torch.randn((1024, 1024), device=device, dtype=torch.float16)
    results = []
    # Measure 1-token target baseline
    x1 = torch.randn((1, 4096), device=device, dtype=torch.float16)
    xd = torch.randn((1, 1024), device=device, dtype=torch.float16)
    for _ in range(10):
        _ = torch.matmul(x1, w_target)
        _ = torch.matmul(xd, w_draft)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(100):
        _ = torch.matmul(x1, w_target)
    torch.cuda.synchronize(device)
    t_target_1 = (time.perf_counter() - t0) / 100.0

    t0 = time.perf_counter()
    for _ in range(100):
        _ = torch.matmul(xd, w_draft)
    torch.cuda.synchronize(device)
    t_draft_1 = (time.perf_counter() - t0) / 100.0

    for gamma in [1, 2, 3, 4, 5, 6, 8, 12]:
        xg = torch.randn((gamma + 1, 4096), device=device, dtype=torch.float16)
        for _ in range(10):
            _ = torch.matmul(xg, w_target)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = torch.matmul(xg, w_target)
        torch.cuda.synchronize(device)
        t_verify = (time.perf_counter() - t0) / 100.0
        # Expected accepted tokens under alpha in (0.70, 0.80, 0.88): (1 - alpha^(gamma+1)) / (1 - alpha)
        row = {
            "gamma": gamma,
            "t_target_1_ms": round(t_target_1 * 1000.0, 4),
            "t_draft_1_ms": round(t_draft_1 * 1000.0, 4),
            "t_verify_gamma_plus_1_ms": round(t_verify * 1000.0, 4),
            "verify_overhead_ratio": round(t_verify / t_target_1, 3),
        }
        for alpha in (0.70, 0.80, 0.88):
            exp_toks = (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)
            step_time = gamma * t_draft_1 + t_verify
            speedup = (exp_toks * t_target_1) / step_time
            row[f"speedup_alpha_{int(alpha * 100)}"] = round(speedup, 3)
        results.append(row)
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU not available in Colab session"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    payload = {
        "schema": "boylenet.silicon.colab_gpu_benchmark.v1",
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
            "nvidia_smi": run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,power.limit,clocks.max.graphics,clocks.max.mem",
                    "--format=csv,noheader",
                ]
            ),
        },
        "memory_bandwidth": [
            bench_mem_bw(device, 64),
            bench_mem_bw(device, 256),
            bench_mem_bw(device, 512),
        ],
        "gemm_roofline": [
            bench_matmul(device, 1024, 1024, 1024, torch.float32),
            bench_matmul(device, 4096, 4096, 4096, torch.float32),
            bench_matmul(device, 1024, 1024, 1024, torch.float16),
            bench_matmul(device, 4096, 4096, 4096, torch.float16),
            bench_matmul(device, 8192, 8192, 8192, torch.float16, warmup=4, iters=10),
            # Decode-like skinny GEMM (memory-bound)
            bench_matmul(device, 1, 4096, 4096, torch.float16, warmup=10, iters=80),
            bench_matmul(device, 8, 4096, 4096, torch.float16, warmup=10, iters=80),
            bench_matmul(device, 32, 4096, 4096, torch.float16, warmup=10, iters=80),
        ],
        "sdpa_attention": [
            bench_sdpa(device, 512),
            bench_sdpa(device, 1024),
            bench_sdpa(device, 2048),
            bench_sdpa(device, 4096, iters=10),
        ],
        "kv_cache_quantization": [
            bench_kv_cache_quant(device, seq_len=4096),
            bench_kv_cache_quant(device, seq_len=8192),
        ],
        "speculative_gamma_sweep": bench_speculative_gamma_sweep(device),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
