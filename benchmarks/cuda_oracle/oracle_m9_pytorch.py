#!/usr/bin/env python3
"""
RTX 2070 CUDA / cuDNN 9 / PyTorch M9 Ground-Truth Oracle
Generates reproducible M9 (wgDNN) CUDA-Event-bracketed baselines matching the
methodology of oracle_m7_m10.cu (median over bursts of bracketed GPU ops):
  - cudnn_conv2d_resnet        : Conv2D 3x3 + Bias + ReLU (8x64->128 @ 56x56, pad=1)
  - cudnn_dwconv2d             : DepthwiseConv2D 3x3 (16x128 @ 56x56, pad=1)
  - cudnn_softmax_4096x1024    : Softmax (4096 x 1024)
  - cudnn_maxpool2d            : MaxPool2D 2x2 stride 2 (16x64 @ 56x56)
  - cuda_layernorm_4096x1024   : LayerNorm (4096 x 1024)
  - cuda_flashattn_4x8x1024x64 : Causal FP32 SDPA (4x8x1024x64, CUTLASS EFFICIENT_ATTENTION;
                                 cuDNN/Flash SDPA require SM80+ and are unavailable on SM75)
  - cuda_sdpa_math_4x8x1024x64 : Causal FP32 SDPA (4x8x1024x64, PyTorch MATH reference)

Usage:
  python3 benchmarks/cuda_oracle/oracle_m9_pytorch.py
  python3 benchmarks/cuda_oracle/oracle_m9_pytorch.py --merge benchmarks/cuda_oracle/rtx2070_oracle_m7_m10.json
"""

import argparse
import json
import statistics
import sys
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def bench_cuda_median(fn, warmups=10, bursts=7, iters_per_burst=40):
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(bursts):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters_per_burst):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters_per_burst)
    return statistics.median(samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default=None, help="Optional standalone output JSON path")
    ap.add_argument("--merge", type=str, default=None, help="Merge M9 entries in-place into an oracle JSON file")
    ap.add_argument("--bursts", type=int, default=7, help="Number of timed bursts (median taken)")
    ap.add_argument("--iters", type=int, default=40, help="Bracketed iterations per burst")
    ap.add_argument("--warmups", type=int, default=10, help="Warmup iterations")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA device not available.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    meta = {
        "gpu": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32": False,
        "dtype": "float32",
        "bursts": args.bursts,
        "iters_per_burst": args.iters,
    }
    print(f"=== PyTorch / cuDNN M9 Oracle ({meta['gpu']} {meta['compute_capability']}) ===")
    print(f"PyTorch {meta['torch']} | CUDA {meta['cuda']} | cuDNN {meta['cudnn']} | fp32 | cudnn.benchmark={meta['cudnn_benchmark']} | TF32=off\n")

    results = []
    with torch.no_grad():
        # 1. Conv2D 3x3 + Bias + ReLU (ResNet): 8x64->128 @ 56x56
        x = torch.randn(8, 64, 56, 56, device=device, dtype=torch.float32)
        w = torch.randn(128, 64, 3, 3, device=device, dtype=torch.float32)
        b = torch.randn(128, device=device, dtype=torch.float32)
        ms = bench_cuda_median(lambda: F.relu(F.conv2d(x, w, b, stride=1, padding=1)), args.warmups, args.bursts, args.iters)
        flops = 2.0 * 8 * 128 * 56 * 56 * 64 * 9
        tflops = (flops / (ms * 1e-3)) / 1e12
        print(f"[cuDNN]   Conv2D 3x3 ResNet:          {ms:7.4f} ms -> {tflops:6.3f} TFLOPS")
        results.append({
            "key": "cudnn_conv2d_resnet",
            "label": "cuDNN 9 Conv2D 3x3 (ResNet)",
            "size": "8x64->128 @ 56x56",
            "ms": round(ms, 4),
            "metric": round(tflops, 3),
            "unit": "TFLOPS",
        })

        # 2. DepthwiseConv2D 3x3: 16x128 @ 56x56
        xd = torch.randn(16, 128, 56, 56, device=device, dtype=torch.float32)
        wd = torch.randn(128, 1, 3, 3, device=device, dtype=torch.float32)
        ms = bench_cuda_median(lambda: F.conv2d(xd, wd, stride=1, padding=1, groups=128), args.warmups, args.bursts, args.iters)
        gbps = (2.0 * xd.numel() * 4.0 / (ms * 1e-3)) / 1e9
        print(f"[cuDNN]   DepthwiseConv2D 3x3:        {ms:7.4f} ms -> {gbps:6.2f} GB/s")
        results.append({
            "key": "cudnn_dwconv2d",
            "label": "cuDNN 9 DepthwiseConv2D 3x3",
            "size": "16x128 @ 56x56",
            "ms": round(ms, 4),
            "metric": round(gbps, 2),
            "unit": "GB/s",
        })

        # 3. Softmax: 4096 x 1024
        xs = torch.randn(4096, 1024, device=device, dtype=torch.float32)
        ms = bench_cuda_median(lambda: F.softmax(xs, dim=-1), args.warmups, args.bursts, args.iters)
        gbps = (2.0 * xs.numel() * 4.0 / (ms * 1e-3)) / 1e9
        print(f"[cuDNN]   Softmax 4096x1024:          {ms:7.4f} ms -> {gbps:6.2f} GB/s")
        results.append({
            "key": "cudnn_softmax_4096x1024",
            "label": "cuDNN 9 Softmax",
            "size": "4096 x 1024",
            "ms": round(ms, 4),
            "metric": round(gbps, 2),
            "unit": "GB/s",
        })

        # 4. MaxPool2D 2x2: 16x64 @ 56x56
        xp = torch.randn(16, 64, 56, 56, device=device, dtype=torch.float32)
        ms = bench_cuda_median(lambda: F.max_pool2d(xp, kernel_size=2, stride=2), args.warmups, args.bursts, args.iters)
        gbps = ((xp.numel() + (xp.numel() // 4)) * 4.0 / (ms * 1e-3)) / 1e9
        print(f"[cuDNN]   MaxPool2D 2x2:              {ms:7.4f} ms -> {gbps:6.2f} GB/s")
        results.append({
            "key": "cudnn_maxpool2d",
            "label": "cuDNN 9 MaxPool2D 2x2",
            "size": "16x64 @ 56x56",
            "ms": round(ms, 4),
            "metric": round(gbps, 2),
            "unit": "GB/s",
        })

        # 5. LayerNorm: 4096 x 1024
        gamma = torch.ones(1024, device=device, dtype=torch.float32)
        beta = torch.zeros(1024, device=device, dtype=torch.float32)
        ms = bench_cuda_median(lambda: F.layer_norm(xs, (1024,), gamma, beta, 1e-5), args.warmups, args.bursts, args.iters)
        gbps = (2.0 * xs.numel() * 4.0 / (ms * 1e-3)) / 1e9
        print(f"[PyTorch] LayerNorm 4096x1024:        {ms:7.4f} ms -> {gbps:6.2f} GB/s")
        results.append({
            "key": "cuda_layernorm_4096x1024",
            "label": "cuDNN 9 / PyTorch LayerNorm",
            "size": "4096 x 1024",
            "ms": round(ms, 4),
            "metric": round(gbps, 2),
            "unit": "GB/s",
        })

        # 6. Causal FP32 SDPA: 4x8x1024x64 (CUTLASS EFFICIENT_ATTENTION & MATH)
        B, H, S, D = 4, 8, 1024, 64
        q = torch.randn(B, H, S, D, device=device, dtype=torch.float32)
        k = torch.randn(B, H, S, D, device=device, dtype=torch.float32)
        v = torch.randn(B, H, S, D, device=device, dtype=torch.float32)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            ms_eff = bench_cuda_median(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), args.warmups, args.bursts, args.iters)
        tflops_eff = (2.0 * B * H * S * S * D / (ms_eff * 1e-3)) / 1e12
        print(f"[PyTorch] SDPA Causal (MEM_EFF):      {ms_eff:7.4f} ms -> {tflops_eff:6.3f} TFLOPS")
        results.append({
            "key": "cuda_flashattn_4x8x1024x64",
            "label": f"PyTorch {torch.__version__.split('+')[0]} SDPA (CUTLASS EFFICIENT_ATTENTION on {meta['compute_capability']}; cuDNN/Flash require SM80+)",
            "size": "4x8x1024x64",
            "ms": round(ms_eff, 4),
            "metric": round(tflops_eff, 3),
            "unit": "TFLOPS",
        })

        with sdpa_kernel(SDPBackend.MATH):
            ms_math = bench_cuda_median(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), args.warmups, args.bursts, max(10, args.iters // 2))
        tflops_math = (2.0 * B * H * S * S * D / (ms_math * 1e-3)) / 1e12
        print(f"[PyTorch] SDPA Causal (MATH):         {ms_math:7.4f} ms -> {tflops_math:6.3f} TFLOPS")
        results.append({
            "key": "cuda_sdpa_math_4x8x1024x64",
            "label": f"PyTorch {torch.__version__.split('+')[0]} SDPA (MATH materialized FP32)",
            "size": "4x8x1024x64",
            "ms": round(ms_math, 4),
            "metric": round(tflops_math, 3),
            "unit": "TFLOPS",
        })

    payload = {"meta": meta, "benchmarks": results}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nWrote {args.json}")

    if args.merge:
        with open(args.merge, "r", encoding="utf-8") as f:
            existing = json.load(f)
        by_key = {e["key"]: e for e in results}
        seen = set()
        merged = []
        for entry in existing.get("benchmarks", []):
            k = entry.get("key")
            if k in by_key:
                merged.append(by_key[k])
                seen.add(k)
            else:
                merged.append(entry)
        for entry in results:
            if entry["key"] not in seen:
                merged.append(entry)
        existing["benchmarks"] = merged
        existing["m9_pytorch_meta"] = meta
        with open(args.merge, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)
            f.write("\n")
        print(f"\nMerged M9 results into {args.merge}")


if __name__ == "__main__":
    main()
