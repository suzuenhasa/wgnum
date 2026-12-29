# `wgnum` Roadmap & Precision Architecture Log

This document tracks major capabilities beyond the initial `v0.2` baseline — both recently shipped tiers (**72-bit `tf72`**, **FP16 `shader-f16`**, **compensated `<= 1.29 ULP` zero-SFU trig**) and upcoming milestones.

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

## 3. `wgSPATIAL` Raytracing Expansion

Building on `shaders/spatial/bvh_ray_lib.wgsl` and `shaders/spatial/bvh_raytrace.wgsl` (Karras LBVH + animated zero-alloc `refitTriangleBvh` + bank-conflict-free SMEM traversal stack):
- **Binned SAH / PLOC BVH Builder:** Higher traversal quality than pure Morton LBVH for complex architectural meshes with mixed triangle sizes (2×–3× fewer AABB tests on high-overlap scenes).
- **Two-Level Acceleration Structure (TLAS / BLAS):** Instance transforms (`mat4x3`) so games and Three.js scenes can animate, spawn, and transform hundreds of instanced meshes without duplicating triangle buffers.
- **Drop-In Three.js WebGPU Shadow Interop Example:** Ready-to-copy adapter reading `THREE.BufferGeometry` positions/indices directly (`vertexStride: 3`) into `wgnum`'s triangle BVH for contact-hardening ray-traced soft shadows.

---

## 4. Expanded Zero-SFU Exact Transcendentals (`core/trig_exact.wgsl`)

`core/trig_exact.wgsl` (compensated 6-part Cody–Waite 24-bit `f32`, exhaustively verified `<= 1.29 ULP` across `[-102,943, +102,943]` with `trig_init(u0)` fast-math guard) and `core/df64_trig.wgsl` (48-bit `df64`) already eliminate WebGPU's `2^-11` SFU error for `sin`, `cos`, `sincos`, `tan`, `atan`, `atan2`, `asin`, and `acos`. Planned extensions:
- **`exp_exact` / `log_exact` / `pow_exact`** (24-bit `f32` and 48-bit `df64` variants — WGSL only guarantees `3 + 2*|x|` ULP for `exp`/`log` on `f32`, which degrades badly on mobile SFUs).
- **Upgrade `wgs84_vincenty_km`** to optionally compose with `core/trig_exact.wgsl` for sub-meter geodesic consistency across SwiftShader and mobile Vulkan drivers.

---

## 5. Cross-Vendor Hardware Benchmark Matrix

Expand independent archived M0–M11 JSON benchmarks and vendor-specific subgroup tuning beyond NVIDIA Turing (RTX 2070 DX12), Apple M5 Pro (Metal), and ARM Mali Valhall (Android Vulkan) to cover:
- **AMD RDNA 2 / 3 / 4** (Wave32 & Wave64 subgroup paths)
- **Intel Arc / Xe** (Subgroup-16 / Subgroup-32 paths)
- **Qualcomm Adreno** (Android Vulkan mobile-safe validation)
