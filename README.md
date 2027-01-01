# `wgnum`

> [!WARNING]
> **Still very early (`v0.2.x` — active development):** APIs and shader internals may change, and WebGPU shader compiler behavior varies across GPU vendors and drivers. If you hit a bug, numerical discrepancy, or driver quirk on your hardware, please [report it in Issues](https://github.com/suzuenhasa/wgnum/issues) (attaching the JSON export from `/verify.html`, `/fuzz.html`, or `/bench.html` helps hugely!) or open a PR!

A zero-dependency WebGPU numerical computing library written in pure WGSL (`95` shaders), with both a low-level CUDA-style SDK (`sdk/`), a high-level **NumPy + SciPy GPU API (`@suzuenhasa/wgnum/np` & `/scipy`)**, and a native Rust `wgpu` crate (`rust/`) sharing the same shader source.

**Try it live in your browser (GitHub Pages):** [Hub](https://suzuenhasa.github.io/wgnum/) · [M0–M12 Benchmark](https://suzuenhasa.github.io/wgnum/bench.html) ([Mobile-Safe](https://suzuenhasa.github.io/wgnum/bench.html?mode=mobile)) · [14 Demos & Labs](https://suzuenhasa.github.io/wgnum/examples/) ([NumPy/SciPy Playground](https://suzuenhasa.github.io/wgnum/examples/14_numpy_scipy_playground.html)) · [16-Property Fuzzer](https://suzuenhasa.github.io/wgnum/fuzz.html) · [15-Test Verifier](https://suzuenhasa.github.io/wgnum/verify.html)

Built by `@suzuenhasa`.

## What it does

`wgnum` provides reusable GPU compute kernels for numerical linear algebra, dense and sparse solvers, FFTs, random number generation, tensor operations, neural network primitives, graph algorithms, spatial indexing & pure-WGSL triangle BVH raytracing, zero-SFU exact trigonometry (`<= 1.29 ULP`), a full precision ladder (**FP16 `shader-f16`**, `f32`, 48-bit `df64`, **0-ULP emulated IEEE-754 `binary64` (`soft_f64`) + CUDA-style Ozaki `DGEMM`** on raw zero-copy `Float64Array`s across `10±308`, and **72-bit `tf72` triple-float** exceeding native `f64`). It is designed for browser applications and native `wgpu` programs that need local GPU computation across vendors without requiring CUDA or a remote compute server.

The library implements partial equivalents of NVIDIA's CUDA math ecosystem. Kernels are verified against FP64 CPU references or CUDA baselines on **NVIDIA RTX 2070 (Dawn/DX12)**, **Apple M5 Pro (Metal)**, **ARM Valhall (Vulkan, Android)**, and **Chromium SwiftShader**, and statically validated with Rust `naga`. Performance numbers are hardware- and driver-dependent; independent AMD and Intel GPU verification reports are very welcome!

## Modules

| Module | CUDA counterpart | Included routines & shaders (`95` `.wgsl` total) |
|---|---|---|
| `core` / `wgThrust` | Thrust / CUB | Full extended-precision stack: 48-bit `df64` + automatic FMA/Dekker canary, **bit-exact 0-ULP IEEE-754 `binary64` (`soft_f64.wgsl` + `soft_f64_ops.wgsl`) & CUDA-style Ozaki `DGEMM`** (`102 GFLOPS` on RTX 2070, zero-copy `Float64Array`, full `10±308` / subnormal / `Inf` / `NaN`), **`tf72` 72-bit triple-float** (`~21.67` digits, solving Hilbert `H₁₄`/`H₁₅` where CPU `f64` crashes), **zero-SFU 24-bit `f32` (`trig_exact.wgsl`, `<= 1.29 ULP` across `[-102k, 102k]`) & 48-bit `df64` (`df64_trig.wgsl`) trigonometry**, **`array_ops.wgsl`** (broadcasted ufuncs, N-D slice/concat, `cumsum`, `argmax`/`argmin`, `erf`/`gammaln`, GPU cubic splines), arbitrary-`n` exclusive & inclusive prefix scan, `u32`/`f32`/`i32` key-value radix sort, `df64` parallel reductions, stream compaction (`copy_if`), `unique`, `reduce_by_key`, `gather`/`scatter`, stream copy (`14` shaders) |
| `wgBLAS` | cuBLAS | Full Level-1 (`AXPY`, auto-Dekker `df64` `DOT`/`NRM2`/`ASUM`, `SCAL`, `SWAP`, `ROT`, `IAMAX`, `IAMIN`), Level-2 (`GEMV` `N`/`T`, `GER`, `SYMV`, `TRMV`, `TRSV`), Level-3 (`SGEMM NN`/`NT` with unaligned fallback, **optional `shader-f16` `HGEMM` & `f32↔f16` casts**, **zero-copy `Float64Array` `encodeDgemm` (`soft_f64` Exact + CUDA-style 7-slice Ozaki `DGEMM`)**, `df64` GEMM, `SSYRK`, `SYMM`, `TRMM`, general 8-mode `STRSM`, complex `CGEMM`), and Group-32 W4A32 quantized linear/embed + fused Gate+Up+SwiGLU & RMSNorm+Gate+Up+SwiGLU with portable & Warp-32 subgroup fast paths (`12` shaders) |
| `wgSOLVER` | cuSOLVER | Batched `16×16` `potrf` / `syevj` / scale-invariant null-space-complete `gesvdj` (+ 16 KiB auto-fallback), single-WG `32×32` `syevj` / `gesvdj`, symmetric indefinite Bunch–Kaufman `LDLᵀ` (`1×1` + `2×2` pivots), batched `3×3` polar decomposition, turnkey blocked `potrf`/`getrf`/`geqrf`, turnkey `solveCholesky` & `solveLu` with `df64` iterative refinement, thin rectangular SVD (`M ≥ N`, `N ≤ 32`), turnkey randomized top-$K$ symmetric eigensolver & low-rank SVD (`15` shaders) |
| `wgSPARSE` | cuSPARSE | `CSR` (scalar/vec8), `SELL-32`, and `BSR 3×3` SpMV; `CSR × Dense` `SpMM`, `SDDMM`, 2-phase `CSR × CSR` `SpGEMM`, `COO → CSR`, batched tridiagonal `gtsv2` (with optional per-system zero-pivot `info` status), level-set `SpSV`, multi-RHS `SpSM`, scale-safe `IC(0)`, non-symmetric level-set `ILU(0)`, graph coloring (`csrcolor`), turnkey Jacobi-`PCG`, `IC(0)-PCG`, and non-symmetric `BiCGSTAB` (all with fresh-SpMV true residual verification) (`12` shaders) |
| `wgFFT` | cuFFT | Power-of-two 1D C2C (`64..2048`), four-step large-N 1D C2C (`4096..4M`), **arbitrary-length Bluestein Chirp-Z 1D C2C** (any `N ≥ 2`: primes, `96`, `100`, `1000`, etc.), fused 1D/2D `R2C`/`C2R`, 2D & 3D C2C, reusable FFT plans (`createPlan`), `df64` 1D C2C FFT, and **optional `shader-f16` 1D C2C FFT (`651 GFLOPS` on RTX 2070)** — all using 24-bit Cody–Waite trig (`6` shaders) |
| `wgRAND` | cuRAND | Bit-exact `Philox4x32-10` (raw `u32`, uniform, `df64` uniform, Box–Muller normal, log-normal, Poisson, exponential, gamma, Bernoulli, binomial, categorical), `Sobol32` QMC (64D Joe–Kuo 6 bit-exact with cuRAND/SciPy, optional Owen scrambling and inverse-normal transform) (`3` shaders) |
| `wgTENSOR` | cuTENSOR | General N-D permute, tiled 2D transpose, broadcast elementwise ops, `df64` mode reduction (contig & strided), strided batched SGEMM (`NN`/`NT`/`TN`/`TT`), validated TTGT `einsum` planner AND 1-call `encodeEinsum` executor (with zero-copy `transA`/`transB` fast path) (`5` shaders) |
| `wgDNN` | cuDNN | Turnkey `encodeConv2d` (`im2col`, `col2im`, bias+act), depthwise `3×3` conv, online safe Softmax / LogSoftmax (+ backward), two-pass centered LayerNorm & RMSNorm (fwd + backward), BatchNorm2D (infer + backward), `MaxPool2D` (+ argmax) / `AvgPool2D` (fwd + race-free gather backward), activations fwd/bwd + dual-output `SwiGLU` fwd/bwd, stateless Philox inverted `Dropout`, NeoX RoPE + QK-RMSNorm + KV-cache scatter + race-free repetition penalty + GPU argmax, and **O(N)-VRAM FlashAttention-2–style forward (FP32 & optional `shader-f16` `HFMA2`), Warp-32 subgroup FlashDecoding, AND backward (`dQ`, `dK`, `dV`, zero atomics)** in WGSL ($D \in \{32, 64, 128\}$, MHA/GQA/MQA, full / upper-left / lower-right causal) (`10` shaders) |
| `wgGRAPH` | cuGraph | Turnkey `runBfs`, `runSssp`, `runConnectedComponents`, GPU `encodeCsrTranspose`, zero-sync GPU dangling-sink `runPageRank` (CSR & `SELL-32`), triangle count & Jaccard similarity, Label Propagation (`LPA`), parallel `k`-Core peeling, and Katz centrality (`2` shaders, `15` entry points) |
| `wgSPATIAL` | cuSpatial / LBVH / OptiX-lite | Turnkey 1-call `buildLbvh` (Morton 3D + Radix Sort + Karras LBVH + race-free double-buffered refit), **pure-WGSL Triangle BVH Raytracing** (`buildTriangleBvh`, zero-alloc animated `refitTriangleBvh`, bank-conflict-free SMEM-stack `encodeTraceClosest` & early-out `encodeTraceOccluded`, reusable `bvh_ray_lib.wgsl`), exact `k=1..8` & `k=1..32` LBVH k-NN, turnkey CSR fixed-radius neighbor lists (`queryRadiusLists`), arbitrary-dimension exact k-NN (`D = 1..128`, `k = 1..32`), 2D single & multi-polygon-with-holes PIP, spherical great-circle distance & true ellipsoidal **WGS-84 Vincenty** geodesic distance (`5` shaders) |
| `demos` | — | Interactive showcase shaders: batched SVD video denoiser, 2D FFT ocean & optical PSF lab, `gtsv2` hair simulation, sparse 2D fluid, `df64` orbital fit, corotational soft-body FEM (`11` shaders) |

Host helpers included in both `sdk/` and `rust/`: `f64ToDf64` / `packDf64Array` / `unpackDf64Array`, **exact `BigInt` 72-bit `tf72` packers** (`rationalToTf72`, `decimalToTf72`, `f64ToTf72`, `tf72ToF64`, `tf72ToExactRational`, `tf72ToDecimal`, `packTf72Array`, `unpackTf72Array`), **IEEE-754 binary16 FP16 packers** (`f32ToF16Bits`, `f16BitsToF32`, `packF16Array`, `unpackF16Array`), `buildDf64FftTwiddles`, `csrToSell32`, `analyzeLevelSets`, `buildSobol32DirectionTable`, `parseEinsumPlan`, `bvhBufferSizes`, and `computeMeshBounds`.

## Design notes

- **No cross-workgroup spin-waits:** WebGPU does not guarantee forward progress across workgroups. Scan, radix sort, triangular solves (`SpSV`, `IC(0)`), graph coloring, and LBVH AABB refit use multi-pass, topological level-set, or double-buffered wavefront schedules so they do not deadlock across vendors.
- **Full extended-precision ladder (`df64`, `soft_f64` + Ozaki `DGEMM`, `tf72`) & zero-SFU exact trig:** WebGPU lacks native `f64` compute and only guarantees `2^-11` (~100″) precision for built-in trig SFUs (undefined outside `[-π, π]`). `wgnum` ships three complementary high-precision tiers:
  - **`df64` (`core/df64.wgsl`)**: 48-bit double-float (`~14.4` digits, `10±38` range, `387–424 GFLOPS` GEMM — faster than RTX 2070 native `DGEMM`), protected by integer-domain XOR anti-reassociation barriers and an automatic FMA/Dekker canary (`detectDf64Capabilities()`).
  - **Emulated IEEE-754 `binary64` (`core/soft_f64.wgsl` + `core/soft_f64_ops.wgsl`)**: pure `u32` **0-ULP bit-exact** IEEE-754 `double` (`add`/`sub`/`mul`/`div`/`sqrt`/`ldexp`/`f32↔f64`, zero bit diffs across `5e-324..1.8e308`, `±Inf`, `NaN`, `-0.0`) operating **zero-copy on raw JS `Float64Array` / Rust `&[f64]` buffers** — plus **CUDA-style 7-slice Ozaki `DGEMM`** (`encodeDgemmOzaki`) with diagonal-fused exact `i32` accumulation delivering **`102.1 GFLOPS`** (`43.2%` of RTX 2070 native cuBLAS FP64, `relL2 = 2.14e-15`, verified at `2⁵⁰⁰ × 2⁵⁰⁰ ≈ 1e+301`!).
  - **`tf72` (`core/tf72.wgsl`)**: 72-bit triple-float (`~21.67` decimal digits — **solving Hilbert `H₁₄` (`κ ≈ 2.5×10¹⁹`) and `H₁₅` (`κ ≈ 6.1×10²⁰`) where native CPU `float64` crashes at row 14!**).
  - **`core/trig_exact.wgsl` & `core/df64_trig.wgsl`**: compensated 6-part Cody–Waite + `trig_init(u0)` fast-math barrier (`<= 1.29 ULP` exhaustively verified across every `f32` in `[-102,943, +102,943]`) and 48-bit `df64` trig (`< 0.0001″`).
- **Optional `shader-f16` mixed-precision tier:** `blas/hgemm_f16.wgsl`, `dnn/flash_attention_f16.wgsl`, and `fft/fft_1d_c2c_f16.wgsl` live in isolated `enable f16;` modules gated on `wg.hasF16` (`device.features.has("shader-f16")`), keeping online softmax and GEMM/FFT outer accumulators in `f32` while delivering `1.14×–1.87×` speedups on RTX 2070 (`HGEMM 2048`: `5.30 TFLOPS`, `FA2 D=128`: `1.50×`, `1D FFT`: `651 GFLOPS`).
- **High-level NumPy & SciPy GPU API (`@suzuenhasa/wgnum/np` & `@suzuenhasa/wgnum/scipy`):** Array-first `WgArray` (`NDArray`) with ref-counted views, automatic `np.tidy()` / `np.keep()` VRAM scopes (0 leaks!), single-submit lazy command batching, NumPy broadcasting, multi-precision `matmul` (`f16`/`f32`/`df64`/`f64` Ozaki/`tf72`/`c64`), `np.linalg`, `np.fft`, `np.random`, and `scipy.{linalg, sparse, sparse.linalg, sparse.csgraph, spatial, signal, interpolate, special, stats}` with both `camelCase` and Python `snake_case` aliases.
- **Property-based testing & automatic shrinking:** `@suzuenhasa/wgnum/propcheck` (`sdk/propcheck.js`) provides seeded randomized generators with automatic delta-shrinking for both Bun host tests (`sdk/propcheck.test.js`) and live **16-property** WebGPU kernel fuzzing (`web/fuzz.html`, covering all 10 pillars + triangle BVH raytracing + ULP-checked zero-SFU trig + 72-bit `tf72` + FP16 mixed precision + 0-ULP `soft_f64`/Ozaki `DGEMM` + `wgnum/np` & `/scipy`).
- **Single WGSL source of truth:** All `95` `.wgsl` files in `shaders/` are packaged into both `@suzuenhasa/wgnum` (`sdk/`) and the standalone `wgnum` Rust crate (`rust/`), with automated tests asserting byte-for-byte parity (`naga` validates all 95 shaders, including `SHADER_FLOAT16` modules; `core::strip_enable_subgroups` bridges upstream `gfx-rs/wgpu#5555` for the 2 optional `enable subgroups;` modules).
- **100% baseline `16 KiB` WebGPU portability:** Every SDK encoder runs within WebGPU's guaranteed `16,384`-byte workgroup storage and `8`-storage-buffer-per-stage limits. Where wider `64`-column panel shaders exist for desktop throughput (`gesvdj_batched_16`, `potrf_diag_64`, `strsm_rlt_diag`, `strsm_lln_unit_64`), the SDK automatically routes default-limit devices to dedicated `≤ 10 KiB` equivalents (`gesvdj_batched_16_16k`, `potrf_diag_32`, `strsm_rlt_diag_32`, `strsm_lln_unit_32`).

## Quickstart

### Run the local examples and test pages (Bun + WebGPU browser)
```bash
bun run web/server.ts
```
- `http://localhost:8787/` — **Clean `wgnum` Hub** with live GPU feature detection and direct links to Benchmarks, Demos, Fuzzer & Verifier
- `http://localhost:8787/bench.html` — **complete M0–M12 hardware benchmark suite** (Desktop & Mobile-Safe presets, including `tf72`, Emulated FP64 Ozaki `DGEMM`, FP16 `shader-f16`, zero-SFU trig & BVH raytracing) with 1-click JSON export
- `http://localhost:8787/examples/` — **14 standalone HTML demos & labs** (4 CPU-to-GPU tutorials, 8 interactive 3D/physics/raytracing demos, the FP16/FP64/tf72 lab at `13_fp16_tf72_lab.html`, and the live NumPy + SciPy GPU playground at `14_numpy_scipy_playground.html`)
- `http://localhost:8787/fuzz.html` — **live 16-property WebGPU fuzzer & automatic shrinker** (all 10 compute pillars + triangle BVH raytracing + ULP-checked zero-SFU trig + 72-bit `tf72` + FP16 `shader-f16` + 0-ULP `soft_f64`/Ozaki `DGEMM` + `wgnum/np` & `/scipy`)
- `http://localhost:8787/verify.html` — **1-click cross-vendor verification page**: 15 independent FP64-checked tests across all 10 pillars + strict `16 KiB` baseline portability

### Run automated tests
```bash
# JS/TS SDK tests (manifest, host helpers, df64 FMA-canary, wgnum/np & /scipy, TS/JS parity)
cd sdk && bun test

# Rust crate tests (parses and validates all 95 WGSL modules with naga)
cd rust && cargo test
```

### High-level NumPy & SciPy usage (`@suzuenhasa/wgnum/np` + `/scipy`)
```js
import { createNp } from "./sdk/np.js";
import { createScipy } from "./sdk/scipy.js";

const np = await createNp();
const sp = await createScipy(np);

const out = await np.tidy(async () => {
  const A = np.array([[4, 1], [1, 3]]);
  const b = np.array([1, 2]);
  const x = await np.linalg.solve(A, b);
  const conv = sp.signal.fftconvolve(np.array([1, 2, 3, 4]), np.array([1, 0, -1]));
  const spline = await sp.interpolate.CubicSpline([0, 1, 2, 3, 4], [0, 1, 4, 9, 16]);
  const yq = await spline.evaluate([0.5, 2.5, 3.5]).toArray();
  spline.dispose();
  return { x: await x.toArray(), conv: await conv.toArray(), yq };
}); // 0 leaked GPUBuffers!
```

### Browser / TypeScript usage (`sdk/`)
```js
import { requestOptimalDevice, createWgNum } from "./sdk/index.js";

const { device } = await requestOptimalDevice();
const wg = createWgNum(device, { shaderBaseUrl: "/shaders" });

const enc = device.createCommandEncoder();
await wg.blas.encodeDf64Gemm(enc, { M: 1024, N: 1024, K: 1024, A, B, C });
await wg.solver.encodeGesvdjBatched16(enc, { batch: 10000, A: matA, U, S, V });
await wg.sparse.encodeGtsvBatched64(enc, { m: 64, batch: 100000, dl, d, du, rhs, x });
await wg.fft.encodeFft1dR2C(enc, { n: 4096, batch: 1024, input: realBuf, output: specBuf });
device.queue.submit([enc.finish()]);
```

### Native Rust `wgpu` usage (`rust/`)
```rust
use wgnum::{analyze_level_sets, csr_to_sell32, fft, solver};

let svd_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgsolver_gesvdj_16"),
    source: wgpu::ShaderSource::Wgsl(solver::GESVDJ_BATCHED_16.into()),
});
let fft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
    label: Some("wgfft_r2c"),
    source: wgpu::ShaderSource::Wgsl(fft::FFT_1D_R2C_C2R.into()),
});
let sell = csr_to_sell32(rows, &row_ptr, &col_idx, &vals);
let sched = analyze_level_sets(rows, &l_row_ptr, &l_col_idx);
```

## Cross-Vendor Hardware Verification

All archived verification & complete M0–M11 benchmark JSONs live in [`benchmarks/`](benchmarks/):

| GPU / Backend | Subgroups | `/verify.html` | `/bench.html` (M0–M11) | GPU Errors | Archived Reports |
|---|---|---|---|---:|---|
| **NVIDIA RTX 2070** (Dawn / DX12, Windows) | 32-wide (`warp32_subgroups`) | **15 / 15 PASS** | **76 / 76 PASS** (`33.7 s`) | `0` | [`verify`](benchmarks/webgpu_rtx2070_verify.json) · [`complete`](benchmarks/webgpu_rtx2070_complete.json) |
| **Apple M5 Pro** (Metal, macOS VM) | 32-wide (`warp32_subgroups`) | **15 / 15 PASS** | **76 / 76 PASS** (`21.1 s`) | `0` | [`verify`](benchmarks/webgpu_apple_m5_pro_vm_verify.json) · [`complete`](benchmarks/webgpu_apple_m5_pro_vm_complete.json) |
| **ARM Valhall** (Vulkan, Android) | 16-wide (`generic_subgroups`) | **15 / 15 PASS** | **74 / 74 PASS** (`78.2 s`, `mobile-safe`) | `0` | [`verify`](benchmarks/webgpu_arm_valhall_android_verify.json) · [`complete`](benchmarks/webgpu_arm_valhall_android_complete.json) |
| **Chromium SwiftShader** (CPU Vulkan) | 4-wide (Dekker fallback) | **15 / 15 PASS** | Functional verification | `0` | Independent CI / review runs |

*Independent reports on **AMD Radeon** and **Intel Arc / iGPU** hardware are welcome via Issues or PRs!*

## Benchmarks (RTX 2070)

Measured on one NVIDIA RTX 2070 (Turing, SM75) using WebGPU `timestamp-query` medians in Chromium Dawn (with multi-rep bracketing on sub-millisecond kernels) against CUDA Events on the same GPU (`cuBLAS`, `cuSOLVER`, `cuSPARSE`, `cuFFT`, `cuRAND`, and PyTorch 2.10 / `cuDNN 9.10` via [`oracle_m9_pytorch.py`](benchmarks/cuda_oracle/oracle_m9_pytorch.py)). Raw recordings and CUDA oracle sources live in [`benchmarks/`](benchmarks/) and [`THE_WEBGPU_JOURNEY.md`](THE_WEBGPU_JOURNEY.md).

### Summary (one representative op per module)

| Module | Operation | Problem size | WebGPU median | CUDA baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgThrust` | Radix Sort KV / Prefix Scan | `4.19M` KV / `16M` `u32` | `169 Mpairs/s` / `188 GB/s` | — | Bit-exact |
| `wgBLAS` | Tiled `SGEMM` / `df64` GEMM | `2048²` / `1024²` | `4.41 TF` / `5.07 ms` (`424 GF`) | `5.86 TF` / `236 GF` (`DGEMM`) | `df64 rel L2 = 2.59e-14` |
| `wgSOLVER` | Batched SVD (`gesvdj`) | `10,000 × 16×16` | `4.00 ms` | `21.46 ms` (`cuSOLVER`) | `recon = 3.7e-6` |
| `wgSPARSE` | `SELL-32` SpMV / Batched `gtsv2` | `1M` rows / `100K × 64` | `0.202 ms` / `0.43 ms` | `0.215 ms` / `1.13 ms` | `0.0` diff / `err = 8.5e-8` |
| `wgFFT` | 2D C2C / `df64` 1D FFT | `1024²` / `1024 × 1024` | `0.282 ms` / `0.584 ms` | `0.191 ms` / `0.719 ms` (`cuFFT`) | `1.1e-6` / `9.56e-15` |
| `wgRAND` | `Philox4x32` Normal | `64M` `f32` | `1.114 ms` (`241 GB/s`) | `2.947 ms` (`91 GB/s`, `cuRAND`) | Bit-exact `Philox` core |
| `wgTENSOR` | 4D Permute / Batched `QKᵀ` (`einsum`*) | `64⁴` / `96×256²×64` | `0.344 ms` / `0.318 ms` (`2.54 TF`) | `1.759 ms` (handwritten CUDA*) / `0.447 ms` | `0/16.8M` / `1.40e-7` (`6.29M`*) |
| `wgDNN` | Softmax / FlashAttention-2–style fwd | `4096×1024` / `4×8×{1K,8K}×64` | `0.089 ms` / `2.49` & `91.5 ms` | `0.095 ms` (PyTorch CUDA) / `1.28 ms` (`MEM_EFF`*) | `4.4e-10` / `≤2.3e-8` (sampled*), `256 MiB` @ 8K |
| `wgGRAPH` | PageRank ($M^T$, 30 iters) | `262K` V / `1.8M` E | `1.922 ms` | `4.673 ms` (`cuSPARSE`) | `rel L2 = 2.42e-7` vs FP64 |
| `wgSPATIAL` | LBVH build + exact `k=8` k-NN | `65,536` 3D pts | `1.48 ms` + `3.53 ms` | `1.72 ms` + `7.05 ms` | `100%` recall (`1,024` checks) |

*Benchmark qualifications:*
- On Turing (SM75), PyTorch 2.10 / cuDNN 9 fused SDPA requires SM80+, so the reproducible `1K` CUDA baseline ([`oracle_m9_pytorch.py`](benchmarks/cuda_oracle/oracle_m9_pytorch.py), `fp32`, `TF32=off`) runs PyTorch's CUTLASS `EFFICIENT_ATTENTION` (`1.284 ms`; PyTorch `MATH` takes `5.386 ms`). Attention accuracy values (`2.30e-8` at 1K, `4.35e-9` at 4K, `2.14e-9` at 8K) are **sampled** checks against FP64 (6 query rows in head 0 for 1K; 4 query rows in head 0 for 4K/8K). `wgnum`'s attention implementation provides FlashAttention-2–style FP32 and optional `shader-f16` FP16 forward (`HFMA2` tile compute with `f32` online softmax & accumulators), Warp-32 subgroup FlashDecoding, and race-free backward (`dQ`, `dK`, `dV`) kernels (`D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal, LSE).
- The archived M8 run ([`benchmarks/webgpu_rtx2070_complete.json`](benchmarks/webgpu_rtx2070_complete.json), `milestones.m8Run`) checks every output outside the timing brackets (`16,777,216` permute outputs, `16,384` reduction rows, `65,536` 4D contraction outputs, and `6,291,456` batched `QKᵀ` outputs) and times direct `encodeBatchedSgemm` and `encodeEinsum` separately (`0 bitDiffs` on both contractions). Reduction GB/s counts each input byte once. The CUDA reduction baseline (`0.508 ms`) uses a handwritten FP32 sum kernel on zero-filled inputs.
- The 4D permutation CUDA baseline (`1.759 ms`) is a **handwritten naive CUDA kernel** (`oracle_m7_m10.cu::permute_nchw_nhwc_kernel`), not `cuTENSOR`. For `bhqd,bhkd->bhqk`, [`benchmarks/webgpu_rtx2070_complete.json`](benchmarks/webgpu_rtx2070_complete.json) records both direct `encodeBatchedSgemm(..., transB: true)` and isolated `encodeEinsum("bhqd,bhkd->bhqk")` into its own output buffer (`rel L2 = 1.40e-7`, `0 bitDiffs`) via automatic zero-copy `canTransB` detection.
- `SELL-32` SpMV benchmarks prepacked `SELL-32` (excluding packing time) against CSR `cuSPARSE`; `gtsv2` uses a structure-of-arrays no-pivot Thomas solver (requires diagonally dominant systems) vs. contiguous `gtsv2StridedBatch`.
- Randomized top-$K$ symmetric eigensolver (`syevdx` / SmartPCA, subspace iteration + Rayleigh–Ritz) and randomized rank-16 SVD (`gesvdr`) compare rank-16 approximation times against full dense `Ssyevd`/`Sgesvd` baselines rather than matched randomized CUDA solvers.
- `R2C / C2R` timings bracket the forward `R2C` pass (matching the CUDA `R2C` oracle); `df64` compares emulated double-float (`~48`-bit mantissa) against native `FP64` `DGEMM`/`Z2Z`; full dense factorizations (`potrf`/`getrf`/`geqrf` at `2048²`) and host-synchronized dynamic BFS are slower in WebGPU than CUDA.
- For the 262K 3D Poisson Jacobi-PCG solve, the final true residual recomputed via fresh SpMV (`‖b − Ax‖ / ‖b‖`) plateaus around `~1.3e-5` (FP32 rounding floor; solution error `2.93e-7`), whereas the unrefreshed recursive residual reported `1.46e-9`; `wg.sparse.solvePcgJacobi` and `web/m3.js`/`m5.js` now verify and report the true recomputed residual.

<details>
<summary>Full RTX 2070 benchmark table (all 43 recorded kernels, M0–M10)</summary>

#### Milestones 0–6 (Linear algebra, solvers, sparse, FFT, parallel primitives)
| Module | Kernel | Problem size | WebGPU median | CUDA baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgBLAS` | Tiled `SGEMM` | `1024²` / `2048²` | `4.37` / `4.41 TFLOPS` | `5.12` / `5.86 TFLOPS` | Matches FP64 ref |
| `wgBLAS` | `df64` GEMM | `1024 × 1024` | `5.07 ms` (`423.7 GF`) | `236.4 GF` (`DGEMM`) | `rel L2 = 2.59e-14` |
| `wgBLAS` | `df64` `DOT` / `AXPY` | `16M` `f32` | `431.2` / `409.6 GB/s` | `363 GB/s` (`STREAM`) | `df64` exact vs FP64 |
| `wgSOLVER` | Batched SVD (`gesvdj`) | `10,000 × 16×16` | `4.00 ms` (p95 `4.46`) | `21.46 ms` (`cuSOLVER`) | `recon = 3.7e-6`, `orthoU = 7.3e-7` |
| `wgSOLVER` | Batched Cholesky (`potrf`) | `100,000 × 16×16` | `1.38 ms` (p95 `1.64`) | `3.90 ms` (`cuSOLVER`) | `err = 1.4e-7`, `0` fails |
| `wgSOLVER` | Batched SymEigen (`syevj`) | `10,000 × 16×16` | `3.93 ms` | `2.53 ms` (`cuSOLVER`) | `res = 3.4e-6`, sorted |
| `wgSOLVER` | Batched `3×3` Polar (`F=RS`) | `1,000,000 × 3×3` | `0.26 ms` (`3.82G/s`) | `0.30 ms` (`3.39G/s`) | `ortho = 4.2e-7`, `0` NaN |
| `wgSOLVER` | Top-16 SymEigen (`syevdx` / PCA) | `1024²` / `2048²` | `12.31` / `24.43 ms` | `26.60` / `99.97 ms` (full `Ssyevd`) | `lam = 1.8e-6`, `res = 1.9e-6` |
| `wgSOLVER` | Randomized SVD (`gesvdr`) | `1024²`, rank `16` | `18.98 ms` | `1,179.6 ms` (full `Sgesvd`) | `sig = 5.1e-7`, `res = 4.6e-7` |
| `wgSOLVER` | Dense blocked `potrf` / `getrf` / `geqrf` | `2048 × 2048` | `20.8` / `113.6` / `171.0 ms` | Faster in `cuSOLVER` | `5.8e-8` / `4.3e-6` / `1.1e-7` |
| `wgSPARSE` | `SELL-32` SpMV | `1M` rows (`6.94M` nnz) | `0.202 ms` (`334.2 GB/s`) | `0.215 ms` (`313.4 GB/s`) | `0.0` diff vs CSR |
| `wgSPARSE` | Batched tridiagonal (`gtsv2`) | `100,000 × 64` (SoA) | `0.43 ms` | `1.13 ms` (`cuSPARSE`) | `err = 8.5e-8` |
| `wgSPARSE` | `CSR × Dense` `SpMM` | `262K × 32` | `0.98 ms` (`117.9 GF`) | `0.83 ms` (`140.3 GF`) | `err = 5.1e-8` |
| `wgSPARSE` | `BSR 3×3` SpMV / `SDDMM` / `csrcolor` | `262K–298K` | `241 GB/s` / `44.8 GF` / `0.38 ms` | — | `5.0e-8` / `8.8e-8` / `0` conflicts, `0` uncolored (`12` colors) |
| `wgSPARSE` | Level-set `IC(0)` / `SpSV` | `262K` rows (`190` waves) | `1.71 ms` / `1.19 ms` (`9.6 GB/s`) | `0.365 ms` (`SpSV`) | Factor pattern `1.00e-6` / `SpSV = 7.2e-8` |
| `wgSPARSE` | 3D Poisson `Jacobi-PCG` (`df64` dots) | `262,144` unknowns (`120` it) | `17.86 ms` (`0.149 ms/it`) | — | True SpMV `‖b−Ax‖/‖b‖ ≈ 1.3e-5` (recursive `1.46e-9`) |
| `wgFFT` | 1D C2C FFT (four-step) | `4096 × 1,024` | `1.005 ms` (`250.4 GF`) | `833 GF` (`cuFFT`) | `err = 5.1e-7` |
| `wgFFT` | 2D C2C FFT | `1024 × 1024` | `0.282 ms` (`372.1 GF`) | `0.191 ms` (`549.0 GF`) | Parseval `1.1e-6`, DC `6.5e-7` |
| `wgFFT` | Fused 1D `R2C` / `C2R` | `4096 × 1,024` reals | `0.218 ms` (`576.0 GF`) | `0.097 ms` (`1,303 GF`) | `R2C = 3.8e-7`, rt `6.3e-7` |
| `wgFFT` | `df64` 1D C2C FFT | `1024 × 1,024` | `0.584 ms` (`89.7 GF`) | `0.719 ms` (`73.0 GF`, `Z2Z`) | FMA & Dekker `9.56e-15` |
| `wgThrust` | Radix Sort KV / Exclusive Scan | `4.19M` KV / `16M` `u32` | `168.9 Mpairs/s` / `188.3 GB/s` | — | Bit-exact |

#### Milestones 7–10 (`wgRAND`, `wgTENSOR`, `wgDNN`, `wgGRAPH`, `wgSPATIAL`)
| Module | Kernel | Problem size | WebGPU median | CUDA / cuDNN 9 baseline | Accuracy check |
|---|---|---|---:|---:|---|
| `wgRAND` | `Philox4x32-10` core oracle | `16` `u32` words | `0 bit diffs` | `curand_philox4x32_x.h` | Bit-exact vs cuRAND |
| `wgRAND` | `Philox4x32` Uniform `(0, 1]` | `64M` `f32` (`256 MB`) | `1.049 ms` (`256.0 GB/s`, 2×) | `2.536 ms` (`105.8 GB/s`) | `μ=0.4999`, `σ²=0.0833` (`2M` val) |
| `wgRAND` | `Philox4x32` Box-Muller Normal | `64M` `f32` (`256 MB`) | `1.114 ms` (`240.9 GB/s`, 2×) | `2.947 ms` (`91.1 GB/s`) | `μ=-0.0008`, `σ=1.0001` (`2M` val) |
| `wgRAND` | `Philox4x32` Poisson($\lambda=8$) | `16M` `u32` (`64 MB`) | `0.508 ms` (`132.1 GB/s`, 4×) | `2.505 ms` (`26.8 GB/s`) | `μ=7.997`, `σ²=7.990` (`1M` val) |
| `wgRAND` | `Sobol32` QMC (64D + Owen ON) | `256K × 64D` (`16M`) | `0.694 ms` (`96.8 GB/s`, 6×) | `0.672 ms` (unscrambled) | 8D QMC err `3.86e-5` |
| `wgTENSOR` | 4D Permute `NCHW → NHWC` | `64⁴` (`16.8M` `f32`) | `0.344 ms` (`390.3 GB/s`, 10×) | `1.759 ms` (`76.3 GB/s`, handwritten CUDA) | `0 / 16,777,216` mismatches |
| `wgTENSOR` | 4D Mode Reduce (`df64` Sum / Mean) | `64⁴ → 64²` (`16.8M`) | `0.441` / `0.465 ms` (`152.0` / `144.4 GB/s`, 8×) | `0.508 ms` (`132.2 GB/s`, handwritten FP32 Sum only) | All `4096` rows `≤ 5.69e-11` (`0` bad) |
| `wgTENSOR` | 4D Mode Reduce (`df64` SumSq / L2) | `64⁴ → 64²` (`16.8M`) | `0.714` / `0.710 ms` (`94.0` / `94.6 GB/s`, 8×) | — | Max over `4096` rows `7.75e-15` / `5.53e-15` |
| `wgTENSOR` | 4D `ijkl,klmn->ijmn` (`SGEMM` / `encodeEinsum`) | `16×16×32×32` | `0.115` / `0.114 ms` (`1.17` / `1.17 TF`, 20×) | `0.306 ms` (`0.44 TF`, cuBLAS) | `rel L2 = 0` (`65,536` outputs, `0` diffs) |
| `wgTENSOR` | Batched `QKᵀ` (`SGEMM` / `encodeEinsum`) | `96×256×256×64` | `0.309` / `0.318 ms` (`2.60` / `2.54 TF`, 10×) | `0.447 ms` (`1.80 TF`, cuBLAS) | `rel L2 = 1.40e-7` (`6.29M` outputs, `0` diffs) |
| `wgDNN` | Conv2D `3×3` + Bias + ReLU | `8×64→128 @ 56×56` | `1.442 ms` (`2.57 TF`) | `0.704 ms` (`5.26 TF`, `cuDNN 9`*) | `rel L2 = 5.97e-7` |
| `wgDNN` | DepthwiseConv2D `3×3` | `16×128 @ 56×56` | `0.606 ms` (`84.8 GB/s`, 8×) | `0.330 ms` (`155.7 GB/s`, `cuDNN 9`*) | `maxErr = 2.08e-7` |
| `wgDNN` | Online Safe Softmax (`vec4`) | `4096 × 1024` | `0.089 ms` (`376.5 GB/s`, 25×) | `0.095 ms` (`353.2 GB/s`, PyTorch CUDA*) | `maxErr = 4.42e-10` |
| `wgDNN` | LayerNorm / RMSNorm | `4096 × 1024` | `0.184 ms` (`182.9 GB/s`, 20×) | `0.092 ms` (`364.4 GB/s`, PyTorch*) | `maxErr = 9.36e-8` |
| `wgDNN` | MaxPool2D `2×2` (+ argmax) | `16×64 @ 56×56` | `0.069 ms` (`233.3 GB/s`, 40×) | `0.061 ms` (`265.6 GB/s`, PyTorch CUDA*) | `maxErr = 0` |
| `wgDNN` | Causal FlashAttention-2 (`1K`) | `4×8×1024×64` | `2.490 ms` (`1.72 TF`, 2×) | `1.284 ms` (`MEM_EFF`*) / `5.386 ms` (`MATH`) | Sample `rel L2 = 2.30e-8` (6 rows h0), `32 MiB` |
| `wgDNN` | Causal FlashAttention-2 (`4K` / `8K`) | `4×8×{4096,8192}×64` | `47.35` / `91.46 ms` (`3.01 TF`) | Materialized scores `2` / `8 GiB` | Sample `rel L2 = 4.35e-9` / `2.14e-9` (4 rows h0), `256 MiB` |
| `wgGRAPH` | Frontier BFS (fixed-depth / dynamic) | `262K` V / `1.8M` E | `0.623 ms` / `50.2 ms` | `0.488 ms` / `2.69 ms` | `0` mismatches / `262,144` V |
| `wgGRAPH` | PageRank $M^T$ `SELL-32` + teleport (30 it) | `262K` V / `1.8M` E | `1.922 ms` (`28.3 GE/s`, 3×) | `4.673 ms` (`11.6 GE/s`) | `rel L2 = 2.42e-7` vs FP64, `Σ=1.0000` |
| `wgGRAPH` | Shiloach–Vishkin CC + Triangles + Jaccard | `4K` V / `4` comps | `0.152 ms` (25×) | `0.283 ms` | `4/4` comps, `4096/4096` tris |
| `wgSPATIAL` | Morton + Karras LBVH (double-buf refit) | `65,536` 3D pts | `1.475 ms` (`44.4 Mpts/s`, 6×) | `1.719 ms` (`38.1 Mpts/s`) | Race-free ping-pong waves |
| `wgSPATIAL` | Exact LBVH `k=8` k-NN | `65K × 65K` 3D | `3.531 ms` (`18.6 Mq/s`, 4×) | `7.051 ms` (`9.3 Mq/s`) | `100%` recall (`1,024` checks) |
| `wgSPATIAL` | Point-in-Polygon (64V) + Haversine | `1,048,576` pts | `0.465 ms` (`2,254 Mpts/s`, 10×) | `0.557 ms` (`1,884 Mpts/s`) | `0` diffs; Haversine `2.8 m` err |

</details>

## Documentation

- [`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md) — Browser JS/TS and Rust `wgpu` setup, NumPy/SciPy/CUDA mapping, and common WebGPU pitfalls.
- [`docs/THINKING_IN_GPU.md`](docs/THINKING_IN_GPU.md) — Patterns for restructuring CPU scientific loops (AoS→SoA batching, selective `df64`, `SELL-32`, level-sets, low-rank subspace solvers, VRAM residency).
- [`docs/THREEJS_INTEGRATION.md`](docs/THREEJS_INTEGRATION.md) — Sharing a `GPUDevice` and storage buffers/textures with `Three.js` `WebGPURenderer`.
- [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md) — SDK encoders, Rust helpers, and shader catalog.
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Shipped milestones (**72-bit `tf72`**, **Emulated IEEE-754 `soft_f64` + Ozaki `DGEMM`**, **FP16 `shader-f16`**) & next-up plans (SAH/TLAS raytracing, zero-SFU `exp`/`log`, and AMD/Intel/Adreno cross-vendor matrix).
- [`examples/index.html`](examples/index.html) — 14 standalone runnable browser examples & labs.
- [`THE_WEBGPU_JOURNEY.md`](THE_WEBGPU_JOURNEY.md) — Full M0–M10 benchmark notes and architecture log.

## Repository layout

```text
├── README.md
├── THE_WEBGPU_JOURNEY.md   # Full M0–M10 benchmark tables and notes
├── docs/                   # Guides, API reference, roadmap, and module parity specs
├── shaders/                # 95 pure-WGSL shaders (core, blas, solver, sparse, fft, rand, tensor, dnn, graph, spatial, demos)
├── sdk/                    # Zero-dependency JS/TS SDK, wgnum/np, wgnum/scipy, propcheck fuzzer, and Bun tests
├── rust/                   # Native Rust wgpu crate sharing ../shaders + naga validation tests
├── examples/               # 14 standalone runnable HTML/JS examples, precision lab & NumPy/SciPy playground
├── web/                    # Local Bun server, /bench.html, /verify.html, /fuzz.html, and demos
└── benchmarks/             # CUDA oracles & archived RTX 2070, Apple M5 Pro, and ARM Valhall JSON reports
```
