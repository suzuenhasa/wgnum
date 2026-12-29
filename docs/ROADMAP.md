# `wgnum` Future Roadmap & Precision Architecture Plans

This document tracks major planned capabilities beyond the current `v0.2` baseline (10 CUDA-equivalent pillars, 48-bit `df64`, zero-SFU 24-bit/48-bit exact trig, and pure-WGSL triangle BVH raytracing).

---

## 1. 72-Bit Triple-Float (`tf72` — ~21.6 Decimal Digits, Exceeding Native `f64`)

### Motivation
WebGPU provides only `f32` (24-bit mantissa, ~7.2 decimal digits). `wgnum`'s `core/df64.wgsl` doubles that to **48 bits (~14.4 decimal digits)** — enough for most scientific and orbital workloads, though still 5 bits shy of IEEE-754 `f64` (53 bits, ~15.95 digits).

Several real-world numerical workloads blow right past even native CPU/CUDA `f64` (`κ_max ≈ 10¹⁶`):
- **Fermi-lattice / determinant QMC / Lattice QCD:** Green's-function stabilization, matrix sign functions, and high-order Krylov orthogonalization where condition numbers routinely exceed `10¹⁶–10²⁰`.
- **Extreme ill-conditioned dense linear algebra:** Cholesky/LU/QR factorization of Hilbert `H₁₄–H₁₆` (`κ ≈ 2.5 × 10¹⁹ – 10²²`), where `f32` breaks at `n = 8`, `df64` at `n = 11`, and **even native IEEE `float64` fails around `n = 13`**.
- **Long-baseline celestial mechanics & Chebyshev ephemerides:** multi-century symplectic integration and high-degree polynomial evaluation where subtle cancellation accumulates over millions of steps.

### Planned Design (`shaders/core/tf72.wgsl`)
- **Representation:** Three strictly non-overlapping IEEE-754 `f32` limbs `(x0, x1, x2)` satisfying `|x1| <= 0.5 · ulp(x0)` and `|x2| <= 0.5 · ulp(x1)` → **72 bits of mantissa (~21.67 decimal digits)**, beating native `f64` by **~6 full decimal digits** in 100% pure WebGPU `f32`!
  - Register layout: `struct tf72 { x0: f32, x1: f32, x2: f32 }`
  - Storage buffer layout: `vec4<f32>(x0, x1, x2, 0.0)` (16-byte WebGPU aligned, coalesced loads).
- **Driver Portability (Zero New Traps):** Reuses `wgnum`'s exact `df_keep` integer-domain anti-reassociation barrier (`df_init`) AND empirical FMA/Dekker runtime auto-canary (`detectDf64Capabilities()`), automatically choosing hardware `fma()` `two_prod` on fused GPUs (RTX / RDNA / Apple Metal) and exact Veltkamp–Dekker splitting on unfused backends (SwiftShader).
- **Core Operations:**
  - Priest / Hida–Li–Bailey 3-limb renormalization (`tf72_renorm3`, `tf72_renorm4`).
  - `tf72_add`, `tf72_sub`, `tf72_mul`, `tf72_fma`, `tf72_div` (3-step long division), `tf72_sqrt` (2 Newton steps: 24 → 48 → 72 bits).
  - Companion `tf72` DOT / GEMV / GEMM / Cholesky kernels for ill-conditioned solvers.
- **Exact Host Packers (`BigInt`):** Because JavaScript `Number` (`Float64`) is limited to 53 bits, `sdk/index.js` and `rust/src/lib.rs` will ship zero-dependency `decimalToTf72(str)` / `tf72ToDecimal(x0, x1, x2)` converters using arbitrary-precision integer arithmetic so callers can round-trip full 22-digit constants without losing bits on the host.
- **Verification Gate:** Live GPU property test + **Hilbert `H₁₄` (`κ ≈ 2.5 × 10¹⁹`) Cholesky showcase** proving `wgnum` WebGPU `tf72` solves systems that crash native IEEE `float64`.

---

## 2. FP16 (`shader-f16`) Mixed-Precision Acceleration Tier

### Motivation
Most modern GPUs (NVIDIA Turing/Ampere/Ada/Blackwell, AMD RDNA, Apple Silicon M-series, Intel Arc, ARM Mali Valhall & Qualcomm Adreno) expose WebGPU's optional `shader-f16` feature with **2× memory bandwidth efficiency** and **2× ALU throughput** for half-precision (`f16`) arithmetic.

### Planned Design (Feature-Gated Runtime Dispatch)
Mirroring the optional `subgroups` dispatch architecture (`q4_linear_subgroups.wgsl`, `flash_attention_subgroups.wgsl`), every `f16` kernel will live in an isolated `optionalFeature: "shader-f16"` WGSL module with automatic `f32` fallback when `device.features.has("shader-f16")` is false:
- **`wgBLAS` Mixed-Precision HGEMM / Q4×FP16 LLM Decode:**
  - `f16` inputs & weights with **`f32` accumulation** (avoiding FP16 overflow/underflow in long `K` reductions) — targeting **~1.7×–2× speedup** on RTX 2070, Apple Silicon, and mobile GPUs.
  - `f16` KV-cache & activation storage for `q4_linear` decode (halving activation & KV bandwidth).
- **`wgDNN` FP16 FlashAttention-2 & Conv2D:**
  - Store `Q, K, V` tiles in `f16` inside `16 KiB` workgroup shared memory (doubling tile capacity `Br × Bc` per workgroup!) while keeping the online softmax running `(m, l)` statistics and output accumulator strictly in `f32`.
  - `f16` Im2Col / DepthwiseConv2D / LayerNorm / RMSNorm / SwiGLU variants with `f32` reductions.
- **`wgFFT` FP16 Spectral Transforms:**
  - Half-precision complex `vec2<f16>` / `vec4<f16>` FFTs for bandwidth-bound real-time audio/video/ocean/cloud pipelines where 10-bit dynamic range suffices.
- **Rust / Naga Parity:** Mirror `enable f16;` shader modules cleanly in `rust/src/lib.rs` with full Naga `Capabilities::SHADER_FLOAT16` validation.

---

## 3. `wgSPATIAL` Raytracing Expansion

Building on `shaders/spatial/bvh_ray_lib.wgsl` and `shaders/spatial/bvh_raytrace.wgsl` (Karras LBVH + animated zero-alloc `refitTriangleBvh` + bank-conflict-free SMEM traversal stack):
- **Binned SAH / PLOC BVH Builder:** Higher traversal quality than pure Morton LBVH for complex architectural meshes with mixed triangle sizes (2×–3× fewer AABB tests on high-overlap scenes).
- **Two-Level Acceleration Structure (TLAS / BLAS):** Instance transforms (`mat4x3`) so games and Three.js scenes can animate, spawn, and transform hundreds of instanced meshes without duplicating triangle buffers.
- **Drop-In Three.js WebGPU Shadow Interop Example:** Ready-to-copy adapter reading `THREE.BufferGeometry` positions/indices directly (`vertexStride: 3`) into `wgnum`'s triangle BVH for contact-hardening ray-traced soft shadows.

---

## 4. Expanded Zero-SFU Exact Transcendentals (`core/trig_exact.wgsl`)

`core/trig_exact.wgsl` (24-bit `f32`) and `core/df64_trig.wgsl` (48-bit `df64`) already eliminate WebGPU's `2^-11` SFU error for `sin`, `cos`, `sincos`, `tan`, `atan`, `atan2`, `asin`, and `acos`. Planned extensions:
- **`exp_exact` / `log_exact` / `pow_exact`** (24-bit `f32` and 48-bit `df64` variants — WGSL only guarantees `3 + 2*|x|` ULP for `exp`/`log` on `f32`, which degrades badly on mobile SFUs).
- **Upgrade `wgs84_vincenty_km`** to optionally compose with `core/trig_exact.wgsl` for sub-meter geodesic consistency across SwiftShader and mobile Vulkan drivers.

---

## 5. Cross-Vendor Hardware Benchmark Matrix

Expand independent archived M0–M11 JSON benchmarks and vendor-specific subgroup tuning beyond NVIDIA Turing (RTX 2070 DX12), Apple M5 Pro (Metal), and ARM Mali Valhall (Android Vulkan) to cover:
- **AMD RDNA 2 / 3 / 4** (Wave32 & Wave64 subgroup paths)
- **Intel Arc / Xe** (Subgroup-16 / Subgroup-32 paths)
- **Qualcomm Adreno** (Android Vulkan mobile-safe validation)
