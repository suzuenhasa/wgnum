# `wgnum` Roadmap & Precision Architecture Log

This document tracks major capabilities beyond the initial `v0.2` baseline — both recently shipped tiers (**`@suzuenhasa/wgnum/np` + `/scipy`**, **Emulated IEEE-754 `binary64` `soft_f64` + CUDA-style Ozaki `DGEMM`**, **72-bit `tf72`**, **FP16 `shader-f16`**, **compensated `<= 1.29 ULP` zero-SFU trig**) and upcoming milestones.

---

## 1. 72-Bit Triple-Float (`tf72` — ~21.67 Decimal Digits, Exceeding Native `f64`) — ✅ SHIPPED

### What Shipped
- **WGSL Modules:** `shaders/core/tf72.wgsl` (`struct tf72 { x0, x1, x2 }`, `vec4<f32>` storage, Priest/Hida–Li–Bailey `tf72_renorm4`, `tf72_add`, `tf72_sub`, `tf72_mul_f32`, `tf72_mul`, `tf72_fma`, 4-step `tf72_div`, 2-step `tf72_sqrt`, runtime FMA/Dekker `tf_init`) + `shaders/core/tf72_ops.wgsl` (`tf72_arith_batch`, `tf72_dot_pass1`, `tf72_gemm`, `tf72_potrf_solve` for `n = 1..32` in `12.7 KiB` SMEM).
- **Exact `BigInt` Host Packers (JS/TS & Rust):** `rationalToTf72`, `decimalToTf72`, `f64ToTf72`, `tf72ToF64`, `tf72ToExactRational`, `tf72ToDecimal`, `packTf72Array`, `unpackTf72Array` (and Rust `core::compose_tf72` + Naga validation).
- **Live RTX 2070 Verification (`examples/13_fp16_tf72_lab.html` & `/fuzz.html` `core_tf72_precision`):**
  - Solves **Hilbert `H₁₄` (`κ ≈ 2.5×10¹⁹`, `bwd = 7.6e-23`, `sol = 1.26e-4`) AND `H₁₅` (`κ ≈ 6.1×10²⁰`, `bwd = 5.3e-23`, `sol = 7.39e-3`)** in pure baseline WebGPU `f32` — where native CPU IEEE-754 `float64` crashes at row 14!
  - `π × e` (`relErr = 0`), `√2` (`relErr = 2.0e-24`), `1/7` (`relErr = 1.9e-23`), and `κ = 10¹⁸` cancellation dot (`relErr = 1.1e-23`, whereas JS `Float64` loses 48%).

---

## 2. FP16 (`shader-f16`) Mixed-Precision Acceleration Tier — ✅ SHIPPED (Core Kernels)

### What Shipped
- **Feature-Gated `enable f16;` Shaders (`wg.hasF16`, Naga `SHADER_FLOAT16` validated):**
  - **`shaders/blas/hgemm_f16.wgsl`:** `cast_f32_to_f16`, `cast_f16_to_f32`, bare-metal `BM=128, BN=128, BK=32` `hgemm_nn_f16` (16 KiB SMEM exact, `f32` accumulators), and arbitrary/transposed `hgemm_general_f16`.
  - **`shaders/dnn/flash_attention_f16.wgsl`:** `fa2_f16_d32`, `fa2_f16_d64`, `fa2_f16_d128` (`8 KiB` SMEM, native `vec4<f16>` `HFMA2` tile compute with strict `f32` online softmax & outer accumulators, MHA/GQA/MQA, full/upper-left/lower-right causal).
  - **`shaders/fft/fft_1d_c2c_f16.wgsl`:** `fft_1d_f16_smem` (`N = 2..2048`, `8 KiB` SMEM, `f32` butterflies, 2D-grid-safe).
- **Host IEEE-754 Binary16 Packers (JS/TS & Rust):** `f32ToF16Bits`, `f16BitsToF32`, `packF16Array`, `unpackF16Array`.
- **Live RTX 2070 Hardware-Timestamped Results (`examples/13_fp16_tf72_lab.html` & `/fuzz.html` `fp16_mixed_precision`):**
  - `HGEMM 1024²`: **`1.87×` faster** (`1.08 ms` vs `2.02 ms`, `relL2 = 2.08e-4`)
  - `HGEMM 2048²`: **`1.71×` faster** (`3.90 ms` / `4.41 TF` vs `6.66 ms`, `relL2 = 2.08e-4`)
  - `FlashAttention-2 D=128`: **`1.49×` faster** (`1.13 ms` vs `1.69 ms`, `relL2 = 7.33e-4`)
  - `1D FFT 1024×4096`: **`1.14×` faster** (`0.322 ms` / **`651 GFLOPS`** vs `569 GFLOPS`, `relL2 = 1.02e-3`)
- **Remaining FP16 Follow-Ups:** `f16` KV-cache & activation paths for `q4_linear` decode, plus `f16` Conv2D / LayerNorm / RMSNorm / SwiGLU variants.

---

## 3. Emulated IEEE-754 `binary64` (`soft_f64` 0-ULP & CUDA-Style Ozaki `DGEMM`) — ✅ SHIPPED

### What Shipped
- **Pure-`u32` Bit-Exact IEEE-754 `binary64` (`shaders/core/soft_f64.wgsl`):** Zero-copy on raw JS `Float64Array` / Rust `&[f64]` GPU buffers (`vec2<u32>` little-endian) with full 11-bit exponent (`10^-308..10^+308`), subnormals down to `5e-324`, `±Inf`, `NaN`, `-0.0`, and round-to-nearest-even (`f64_add`, `f64_sub`, `f64_mul`, `f64_div`, `f64_sqrt`, `f64_fma`, `f64_ldexp`, `f64_from_i32_ldexp`, exact `f32↔f64` casts). Completely immune to GPU `-ffast-math` reassociation!
- **CUDA-Style Ozaki Scheme Emulated FP64 `DGEMM` (`shaders/core/soft_f64_ops.wgsl` + `wg.blas.encodeDgemmOzaki`):** Splits rows of `A` and columns of `B` into 7 balanced signed 8-bit integer slices in `[-128, +128]` + shared 11-bit exponents (`10±308` safe!), executes all 28 triangular slice products (`p + q <= 6`) with zero rounding error on `sgemm_v2_tiled` grouped by diagonal into 1 compute pass, and fuses each diagonal via exact `i32` sum + `f64_from_i32_ldexp` (4× fewer `soft_f64` accumulation passes).
- **Live RTX 2070 Verification (`examples/13_fp16_tf72_lab.html` & `/fuzz.html` `core_soft_f64_ozaki`):**
  - `soft_f64_bit_exact`: **`0 / 2,560` bit diffs** (`0-ULP` identical to CPU IEEE-754 `double` across `5e-324..1.8e308`, `±Inf`, `NaN`, `-0.0`).
  - `ozaki_1e301` (`2⁵⁰⁰ × 2⁵⁰⁰ ≈ 1e+301`): **`relL2 = 5.96e-16`** (impossible in `f32`/`df64`/`tf72`).
  - `exact_dgemm_256`: **`5.96 ms` (`5.63 GFLOPS`), `relL2 = 0`** (bit-identical to CPU `f64`).
  - `ozaki_dgemm_1024`: **`21.04 ms` (`102.1 GFLOPS` — `43.2%` of native hardware RTX 2070 cuBLAS FP64 `236.4 GFLOPS`!), `relL2 = 2.14e-15`**.
  - Property 15 fuzzer (`core_soft_f64_ozaki`): **12/12 trials PASS** (`0-ULP scalar · exact=0.0e+0 · ozaki=1.7e-16` at `2^-480`, `0` GPU errors).

---

## 4. High-Level NumPy & SciPy GPU Frontends (`@suzuenhasa/wgnum/np` + `/scipy`) — ✅ SHIPPED

### What Shipped
- **WGSL Module:** `shaders/core/array_ops.wgsl` (`12` entry points, `2 KiB` SMEM, 2D-grid-safe, Naga `95/95` validated).
- **`@suzuenhasa/wgnum/np` (`sdk/np.js`, `sdk/np.d.ts`):** Ref-counted `WgArray` (`f16`, `f32`, `df64`, `f64`, `tf72`, `c64`, `u32`, `i32`), sync/async `np.tidy()` + `np.keep()` VRAM scopes, automatic single-submit command batching, NumPy broadcasting, zero-SFU trig, `slice`/`concatenate`, `df64` reductions, `cumsum`, `argmax`/`argmin`, `sort`/`argsort`/`unique`, multi-precision `matmul`/`einsum`, `np.linalg`, `np.fft`, and `np.random`.
- **`@suzuenhasa/wgnum/scipy` (`sdk/scipy.js`, `sdk/scipy.d.ts`):** `linalg`, `sparse` (`CsrMatrix`, `Sell32Matrix`, `sparse.linalg`, `sparse.csgraph`), `spatial` (`KDTree` via 3D Karras LBVH & `1..128D` k-NN, `distance.{haversine, vincenty}`, `point_in_polygon`), `signal` (`fftconvolve`, `correlate`, `stft`, `welch`), `interpolate.CubicSpline` (`gtsv2` + GPU evaluation), `special`, and `stats` (`qmc.Sobol`, `norm.{rvs, pdf, cdf}`, Philox samplers) — with both `camelCase` and `snake_case` aliases.
- **Live RTX 2070 Verification (`examples/14_numpy_scipy_playground.html` & `/fuzz.html` `np_scipy_highlevel`):**
  - Playground: **7/7 PASS**, **`0` leaked arrays / `0 B` VRAM** after `tidy()`, `0` GPU errors (`NYC → London` WGS-84 Vincenty `5585.23 km`, `Δwgs84 = 0.00 km`).
  - Property 16 fuzzer: **12/12 trials PASS** (`0 leaks · qr=1.6e-7 · conv=4.8e-7 · spline=0.0e+0`, `0` GPU errors).

---

## 5. `wgSPATIAL` Raytracing Expansion

Building on `shaders/spatial/bvh_ray_lib.wgsl` and `shaders/spatial/bvh_raytrace.wgsl` (Karras LBVH + animated zero-alloc `refitTriangleBvh` + bank-conflict-free SMEM traversal stack):
- **Binned SAH / PLOC BVH Builder:** Higher traversal quality than pure Morton LBVH for complex architectural meshes with mixed triangle sizes (2×–3× fewer AABB tests on high-overlap scenes).
- **Two-Level Acceleration Structure (TLAS / BLAS):** Instance transforms (`mat4x3`) so games and Three.js scenes can animate, spawn, and transform hundreds of instanced meshes without duplicating triangle buffers.
- **Drop-In Three.js WebGPU Shadow Interop Example:** Ready-to-copy adapter reading `THREE.BufferGeometry` positions/indices directly (`vertexStride: 3`) into `wgnum`'s triangle BVH for contact-hardening ray-traced soft shadows.

---

## 6. Expanded Zero-SFU Exact Transcendentals (`core/trig_exact.wgsl`)

`core/trig_exact.wgsl` (compensated 6-part Cody–Waite 24-bit `f32`, exhaustively verified `<= 1.29 ULP` across `[-102,943, +102,943]` with `trig_init(u0)` fast-math guard) and `core/df64_trig.wgsl` (48-bit `df64`) already eliminate WebGPU's `2^-11` SFU error for `sin`, `cos`, `sincos`, `tan`, `atan`, `atan2`, `asin`, and `acos`. Planned extensions:
- **`exp_exact` / `log_exact` / `pow_exact`** (24-bit `f32` and 48-bit `df64` variants — WGSL only guarantees `3 + 2*|x|` ULP for `exp`/`log` on `f32`, which degrades badly on mobile SFUs).
- **Upgrade `wgs84_vincenty_km`** to optionally compose with `core/trig_exact.wgsl` for sub-meter geodesic consistency across SwiftShader and mobile Vulkan drivers.

---

## 7. Cross-Vendor Hardware Benchmark Matrix

Expand independent archived M0–M11 JSON benchmarks and vendor-specific subgroup tuning beyond NVIDIA Turing (RTX 2070 DX12), Apple M5 Pro (Metal), and ARM Mali Valhall (Android Vulkan) to cover:
- **AMD RDNA 2 / 3 / 4** (Wave32 & Wave64 subgroup paths)
- **Intel Arc / Xe** (Subgroup-16 / Subgroup-32 paths)
- **Qualcomm Adreno** (Android Vulkan mobile-safe validation)
