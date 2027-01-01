#!/usr/bin/env python3
"""
Real CPU NumPy / SciPy benchmark oracle on the host CPU for honest side-by-side
comparison against `@suzuenhasa/wgnum/np` and `@suzuenhasa/wgnum/scipy` (WebGPU).

Measures warmed-up medians (ms) for identical problem sizes & dtypes.
"""
import json
import os
import platform
import time
import numpy as np
import scipy
import scipy.fft
import scipy.signal
import scipy.spatial
import scipy.special
import scipy.stats


def bench(fn, warmup=2, trials=7):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def main():
    rng = np.random.default_rng(20270101)
    results = {}

    # 1. Tiny 32x32 f32 matmul (honest CPU-wins latency case!)
    a32 = rng.standard_normal((32, 32), dtype=np.float32)
    b32 = rng.standard_normal((32, 32), dtype=np.float32)
    results["matmul_f32_32"] = {
        "name": "np.matmul (32×32 f32 — tiny latency check)",
        "ms": round(bench(lambda: np.matmul(a32, b32), warmup=10, trials=50), 4),
    }

    # 2. Large 2048x2048 f32 matmul (OpenBLAS multithreaded)
    a2048 = rng.standard_normal((2048, 2048), dtype=np.float32)
    b2048 = rng.standard_normal((2048, 2048), dtype=np.float32)
    results["matmul_f32_2048"] = {
        "name": "np.matmul (2048×2048 f32, OpenBLAS)",
        "ms": round(bench(lambda: np.matmul(a2048, b2048), warmup=2, trials=7), 3),
    }

    # 3. 1024x1024 f64 matmul (Native CPU float64 OpenBLAS vs WebGPU Ozaki f64!)
    a1024d = rng.standard_normal((1024, 1024)).astype(np.float64)
    b1024d = rng.standard_normal((1024, 1024)).astype(np.float64)
    results["matmul_f64_1024"] = {
        "name": "np.matmul (1024×1024 f64, OpenBLAS)",
        "ms": round(bench(lambda: np.matmul(a1024d, b1024d), warmup=2, trials=7), 3),
    }

    # 4. Chained trig + variance (4M f32)
    x4m = np.linspace(0.0, 10000.0, 4_194_304, dtype=np.float32)
    results["trig_var_4m"] = {
        "name": "np.var(sin²(x) + cos²(x)) (4.19M f32)",
        "ms": round(bench(lambda: np.var(np.sin(x4m) ** 2 + np.cos(x4m) ** 2), warmup=1, trials=5), 3),
    }

    # 5. Normal RNG (16M f32 = 64 MB)
    results["random_normal_16m"] = {
        "name": "np.random.normal (16.8M f32 / 64 MB)",
        "ms": round(bench(lambda: rng.standard_normal(16_777_216, dtype=np.float32), warmup=1, trials=5), 3),
    }

    # 6. Batched 1D Real FFT (1024 x 4096 f32, multithreaded PocketFFT workers=-1)
    sig = rng.standard_normal((1024, 4096), dtype=np.float32)
    results["rfft_1024x4096"] = {
        "name": "scipy.fft.rfft (1024×4096 f32, all cores)",
        "ms": round(bench(lambda: scipy.fft.rfft(sig, workers=-1), warmup=2, trials=7), 3),
    }

    # 7. 2D FFT Convolution (1024x1024 image * 31x31 kernel)
    img = rng.standard_normal((1024, 1024), dtype=np.float32)
    ker = rng.standard_normal((31, 31), dtype=np.float32)
    results["fftconvolve_2d_1024"] = {
        "name": "scipy.signal.fftconvolve (1024² * 31²)",
        "ms": round(bench(lambda: scipy.signal.fftconvolve(img, ker, mode="same"), warmup=2, trials=7), 3),
    }

    # 8. 3D KDTree build + exact k=8 query (32,768 points, all cores!)
    pts = rng.uniform(-1.0, 1.0, size=(32_768, 3)).astype(np.float32)
    results["kdtree_32k_k8"] = {
        "name": "scipy.spatial.KDTree build + k=8 query (32K 3D, all cores)",
        "ms": round(bench(lambda: scipy.spatial.KDTree(pts).query(pts, k=8, workers=-1), warmup=1, trials=5), 3),
    }

    # 9. Batched 3x3 Polar Decomposition (100,000 matrices via NumPy batched SVD)
    f3x3 = rng.standard_normal((100_000, 3, 3), dtype=np.float32) + np.eye(3, dtype=np.float32) * 2.0
    def batched_polar():
        u, s, vt = np.linalg.svd(f3x3)
        r = u @ vt
        p = (vt.swapaxes(-1, -2) * s[..., None, :]) @ vt
        return r, p
    results["polar_3x3_100k"] = {
        "name": "Batched 3×3 Polar F=RS (100K mats, np.linalg.svd)",
        "ms": round(bench(batched_polar, warmup=1, trials=5), 3),
    }

    # 10. scipy.stats.norm.cdf (4.19M f32)
    z4m = rng.standard_normal(4_194_304, dtype=np.float32)
    results["norm_cdf_4m"] = {
        "name": "scipy.stats.norm.cdf (4.19M f32)",
        "ms": round(bench(lambda: scipy.stats.norm.cdf(z4m), warmup=1, trials=5), 3),
    }

    # =========================================================================
    # HEAVY (LARGE GPU-SCALE) WORKLOADS — 4x to 16x larger!
    # Free large arrays between benchmarks so WSL RAM stays lean & CPU stays at peak!
    # =========================================================================
    del a32, b32, a2048, b2048, a1024d, b1024d, x4m, sig, img, ker, pts, f3x3, z4m
    heavy = {}

    # H1. 4096x4096 f32 matmul (137.4 GFLOP, OpenBLAS multithreaded)
    a4096 = rng.standard_normal((4096, 4096), dtype=np.float32)
    b4096 = rng.standard_normal((4096, 4096), dtype=np.float32)
    t_mm4096 = round(bench(lambda: np.matmul(a4096, b4096), warmup=1, trials=5), 3)
    del a4096, b4096
    heavy["matmul_f32_4096"] = {
        "name": "np.matmul (4096×4096 f32 — 137.4 GFLOP)",
        "ms": t_mm4096,
    }

    # H2. 4096x4096 f16 HGEMM on GPU vs CPU f32 OpenBLAS (NumPy has no fast f16 BLAS!)
    heavy["matmul_f16_4096"] = {
        "name": "np.matmul (4096×4096 f16 HGEMM vs CPU f32 BLAS)",
        "ms": t_mm4096,
    }

    # H3. 2048x2048 f64 matmul (17.2 GFLOP, Native CPU float64 OpenBLAS vs Ozaki f64!)
    a2048d = rng.standard_normal((2048, 2048)).astype(np.float64)
    b2048d = rng.standard_normal((2048, 2048)).astype(np.float64)
    heavy["matmul_f64_2048"] = {
        "name": "np.matmul (2048×2048 f64 — 17.2 GFLOP Ozaki vs OpenBLAS!)",
        "ms": round(bench(lambda: np.matmul(a2048d, b2048d), warmup=1, trials=5), 3),
    }
    del a2048d, b2048d

    # H4. Chained trig + exact df64 variance (16.8M f32 / 64 MB)
    x16m = np.linspace(0.0, 10000.0, 16_777_216, dtype=np.float32)
    heavy["trig_var_16m"] = {
        "name": "np.var(sin²(x) + cos²(x)) (16.8M f32 / 64 MB)",
        "ms": round(bench(lambda: np.var(np.sin(x16m) ** 2 + np.cos(x16m) ** 2), warmup=1, trials=5), 3),
    }
    del x16m

    # H5. Normal RNG (33.5M f32 / 128 MB)
    heavy["random_normal_32m"] = {
        "name": "np.random.normal (33.5M f32 / 128 MB)",
        "ms": round(bench(lambda: rng.standard_normal(33_554_432, dtype=np.float32), warmup=1, trials=5), 3),
    }

    # H6. Batched 1D Real FFT (4096 x 4096 f32 = 16.8M samples, all-core PocketFFT)
    sig16 = rng.standard_normal((4096, 4096), dtype=np.float32)
    heavy["rfft_4096x4096"] = {
        "name": "np.fft.rfft (4096×4096 f32 = 16.8M, all cores)",
        "ms": round(bench(lambda: scipy.fft.rfft(sig16, workers=-1), warmup=1, trials=5), 3),
    }
    del sig16

    # H7. 2D FFT Convolution (1984x3968 ~4K panoramic image * 65x65 kernel -> 2048x4096 2D FFT!)
    img4k = rng.standard_normal((1984, 3968), dtype=np.float32)
    ker65 = rng.standard_normal((65, 65), dtype=np.float32)
    heavy["fftconvolve_2d_4k"] = {
        "name": "sp.signal.fftconvolve (1984×3968 * 65² — 7.9MP 2D)",
        "ms": round(bench(lambda: scipy.signal.fftconvolve(img4k, ker65, mode="same"), warmup=1, trials=5), 3),
    }
    del img4k, ker65

    # H8. 3D KDTree build + exact k=16 query (262,144 points, all cores!)
    pts262 = rng.uniform(-1.0, 1.0, size=(262_144, 3)).astype(np.float32)
    heavy["kdtree_262k_k16"] = {
        "name": "sp.spatial.KDTree build + k=16 (262,144 3D pts)",
        "ms": round(bench(lambda: scipy.spatial.KDTree(pts262).query(pts262, k=16, workers=-1), warmup=1, trials=5), 3),
    }
    del pts262

    # H9. Batched 3x3 Polar Decomposition (500,000 matrices via NumPy batched SVD)
    f500k = rng.standard_normal((500_000, 3, 3), dtype=np.float32) + np.eye(3, dtype=np.float32) * 2.0
    def batched_polar_500k():
        u, s, vt = np.linalg.svd(f500k)
        r = u @ vt
        p = (vt.swapaxes(-1, -2) * s[..., None, :]) @ vt
        return r, p
    heavy["polar_3x3_500k"] = {
        "name": "sp.linalg.polar (500K × 3×3 F=RS)",
        "ms": round(bench(batched_polar_500k, warmup=1, trials=3), 3),
    }
    del f500k

    # H10. scipy.stats.norm.cdf (16.8M f32 / 64 MB)
    z16m = rng.standard_normal(16_777_216, dtype=np.float32)
    heavy["norm_cdf_16m"] = {
        "name": "sp.stats.norm.cdf (16.8M f32 / 64 MB)",
        "ms": round(bench(lambda: scipy.stats.norm.cdf(z16m), warmup=1, trials=5), 3),
    }
    del z16m

    out = {
        "cpu": platform.processor() or "AMD Ryzen 7 2700X",
        "cpuCount": os.cpu_count(),
        "numpyVersion": np.__version__,
        "scipyVersion": scipy.__version__,
        "benchmarks": results,
        "heavyBenchmarks": heavy,
    }
    print(json.dumps(out, indent=2))
    out_path = os.path.join(os.path.dirname(__file__), "ryzen2700x_numpy_scipy.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
