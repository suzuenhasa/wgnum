# `wgnum` API & Shader Reference

Complete lookup reference for the **Browser/Bun JS/TS SDK (`sdk/`, including `@suzuenhasa/wgnum/np` & `/scipy`)**, **Native Rust `wgpu` crate (`rust/`)**, and all **95 pure-WGSL shaders (`shaders/`)** spanning all 10 CUDA-equivalent pillars, **0-ULP Emulated IEEE-754 `binary64` (`soft_f64`) + CUDA-style Ozaki `DGEMM`**, 72-bit triple-float (`tf72`), optional FP16 (`shader-f16`) acceleration, zero-SFU exact trigonometry, and pure-WGSL triangle BVH raytracing.

---

## 1. Host Helpers (Zero-Dependency JS/TS & Rust)

| JS/TS (`@suzuenhasa/wgnum`) | Rust (`wgnum`) | Purpose |
|---|---|---|
| `f64ToDf64(x)` | `f64_to_df64(x: f64) -> [f32; 2]` | Splits IEEE-754 `f64` into exact `(hi, lo)` pair (~48-bit mantissa) |
| `packDf64Array(f64Arr)` | `pack_df64_array(src: &[f64]) -> Vec<f32>` | Packs `f64` array → interleaved `f32` `[hi0, lo0, ...]` |
| `unpackDf64Array(df64Arr)` | `unpack_df64_array(src: &[f32]) -> Vec<f64>` | Unpacks interleaved `df64` `f32` → `f64` array |
| `f32ToF16Bits(x)` / `f16BitsToF32(h)` / `packF16Array` / `unpackF16Array` | `f32_to_f16_bits`, `f16_bits_to_f32`, `pack_f16_array`, `unpack_f16_array` | Round-to-nearest-even IEEE-754 binary16 (`f16`) host conversion & `Uint16Array` packing |
| `rationalToTf72(n, d)` / `decimalToTf72(str)` / `f64ToTf72(x)` / `tf72ToF64` / `tf72ToExactRational` / `tf72ToDecimal` / `packTf72Array` / `unpackTf72Array` | `f64_to_tf72`, `tf72_to_f64`, `pack_tf72_array`, `unpack_tf72_array` | Exact `BigInt` 72-bit triple-float (`~21.67` decimal digits, `vec4<f32>` layout) host packers & arbitrary-precision decimal formatter |
| `buildDf64FftTwiddles(n)` | `build_df64_fft_twiddles(n) -> Vec<f32>` | Precomputes exact FP64-split `N/2` twiddles `[cos_hi, cos_lo, sin_hi, sin_lo]` for `fft_1d_df64` |
| `buildSobol32DirectionTable(dims)` | `build_sobol32_direction_table(dims) -> Vec<u32>` | Generates exact Joe–Kuo 6 32-bit Sobol direction numbers (bit-exact with cuRAND & SciPy) up to `64D` (`wgRAND`) |
| `parseEinsumPlan(expr, sA, sB)` | `parse_einsum_plan(expr, &sA, &sB) -> Result<EinsumPlan, String>` | Compiles binary Einstein summation strings (e.g. `"bhqd,bhkd->bhqk"`) into validated TTGT plans with `canTransA`/`canTransB` detection (`wgTENSOR`); rejects undeclared output modes, diagonals, and unilateral reductions |
| `csrToSell32(rows, rp, ci, v)` | `csr_to_sell32(rows, &rp, &ci, &v)` | Converts CSR → warp-coalesced `SELL-32` (`C = 32`) |
| `analyzeLevelSets(rows, rp, ci)` | `analyze_level_sets(rows, &rp, &ci)` | Computes topological DAG waves for deadlock-free GPU `SpSV` and `IC(0)` |
| `bvhBufferSizes(nTris)` | `bvh_buffer_sizes(n_tris) -> BvhBufferSizes` | Computes exact WebGPU storage byte sizes (`nodeCount`, `nodeBytes`, `triBytes`, `refitFlagBytes`) for a triangle BVH |
| `computeMeshBounds(verts, idx?, stride?)` | `compute_mesh_bounds(verts, idx, stride)` | Computes tight `{ bboxMin, bboxMax, numTris }` directly on Three.js packed `stride=3` or `vec4` `stride=4` meshes |
| — | `core::compose_df64`, `core::compose_soft_f64`, `core::compose_tf72`, `core::compose_trig_exact`, `core::compose_df64_trig`, `spatial::compose_bvh_rt` | Prepends shared library snippets (`df64`, `soft_f64`, `tf72`, `trig_exact`, `df64_trig`, `bvh_ray_lib`) onto custom or built-in shader bodies |
| — | `core::strip_enable_subgroups(src) -> String` | Strips `enable subgroups;` for native `wgpu` / `naga` (upstream `gfx-rs/wgpu#5555`) |
| `listAllShaders()` / `SHADER_MANIFEST` | `core`, `blas`, `solver`, `sparse`, `fft`, `rand`, `tensor`, `dnn`, `graph`, `spatial`, `demos` | Canonical registry of all 95 `.wgsl` shader files & entry points |

---

## 2. Browser / Bun Runtime (`sdk/index.js`)

### Device Setup & Runtime Creation
- **`requestOptimalDevice({ powerPreference = "high-performance" })`**
  Requests a `GPUAdapter` & `GPUDevice` with maximum adapter limits and enables optional features (`timestamp-query`, `shader-f16`, `subgroups`, `float32-filterable`) when available.
- **`createWgNum(device, { shaderBaseUrl, loadShaderText, useFma, adapter, adapterInfo, subgroupSize })`**
  Creates a pipeline-cached `wgnum` runtime.
  - `wg.hasF16`, `wg.hasSubgroups`, `wg.hasWarp32Subgroups`: feature capability flags detected from the active `GPUDevice` / `GPUAdapter`.
  - `wg.getSource(relPath)` / `wg.getModule(group, name)` / `wg.getPipeline(group, name, entryPoint)`
  - **`wg.detectDf64Capabilities()`**: Runs `core/df64_canary.wgsl` once per device (cached) and returns `{ hasFusedFma, hasGuardedTwoSum, dekkerFallbackSafe, source }`. Automatically selects Dekker splitting on unfused-FMA backends (e.g. SwiftShader) whenever `useFma` is omitted.

### Property-Based Testing & Automatic Shrinking (`@suzuenhasa/wgnum/propcheck`)
Zero-dependency property-checking module ([`sdk/propcheck.js`](../sdk/propcheck.js), typed in [`sdk/propcheck.d.ts`](../sdk/propcheck.d.ts)) powering both `sdk/propcheck.test.js` (Bun) and the live browser GPU fuzzer at `/fuzz.html`:
- **`createRng(seed)`**: Deterministic `mulberry32` 32-bit seeded PRNG (`u32`, `f64`, `int`, `bool`, `pick`).
- **`gen`**: Composable generators with automatic shrinking — `constant`, `bool`, `int`, `oneOf`, `f32`, `extremeF32`, `array`, `f32Array`, `permutation`, `record`, `tuple`, `chain`.
- **`checkProperty({ name, gen, prop, trials, seed, maxShrinks, onProgress })`** / **`assertProperty(opts)`**: Sync or async property runner that automatically delta-shrinks any failing input down to a minimal seed-reproducible counterexample.
- **High-Level Array-First Frontends (`@suzuenhasa/wgnum/np` & `/scipy`):** [`sdk/np.js`](../sdk/np.js) (`WgArray`, sync/async `tidy()`/`keep()`, single-submit command batching, broadcasting, creation, ufuncs, `slice`/`concatenate`, `cumsum`/`argmax`, multi-precision `matmul`, `np.linalg`, `np.fft`, `np.random`) and [`sdk/scipy.js`](../sdk/scipy.js) (`linalg`, `sparse`/`CsrMatrix`/`Sell32Matrix`/`sparse.linalg`/`csgraph`, `spatial.KDTree`+`distance`, `signal`, `interpolate.CubicSpline`, `special`, `stats`+`qmc.Sobol`), with both `camelCase` and Python `snake_case` aliases.
- **Browser Test & Benchmark Harnesses (`web/`):** `/` (clean hub), `/bench.html` (unified M0–M12 Desktop & Mobile-Safe benchmark suite), `/examples/` (14 interactive demos & labs including `13_fp16_tf72_lab.html` & `14_numpy_scipy_playground.html`), `/fuzz.html` (16-property live GPU fuzzer & shrinker), `/verify.html` (15-test cross-vendor verification).

### High-Level Compute Encoders & Turnkey Orchestrators (160+ methods across 10 namespaces)
Every encoder writes its uniform buffer(s), encodes compute passes onto your `GPUCommandEncoder`, and returns a handle with `.destroy()` to release created uniform/scratch buffers after queue submission. High-level `solve*` / `run*` / `spgemmCsr` / `queryRadiusLists` methods orchestrate multi-pass GPU workflows end-to-end.

| Namespace | Methods | Key Parameters & Notes |
|---|---|---|
| **`wg.core`** | `encodeStreamCopy`, `encodeScanLocal`, `encodeScanAddOffsets`, `encodeExclusiveScan`, `encodeInclusiveScan`, `encodeReducePass1`, `encodeRadixHist`, `encodeRadixScatter`, `encodeRadixSortKV`, `encodeRadixSortF32KV`, `encodeRadixSortI32KV`, `encodeCompactF32`, `encodeCompactIndices`, `encodeUniqueU32`, `encodeReduceByKey`, `encodeGatherF32`, `encodeScatterF32`, `encodeSincosExact`, `encodeAtan2Exact`, `encodeAsinAcosExact`, `encodeDf64Sincos`, `encodeDf64Atan2`, `encodeDf64AsinAcos`, `encodeF64Arith`, `encodeCastF32ToF64`, `encodeCastF64ToF32`, `encodeF64DotPass1`, `encodeTf72Arith`, `encodeTf72DotPass1`, `encodeTf72Gemm`, `encodeTf72PotrfSolve` | Full `wgThrust` parity + **zero-SFU 24-bit `f32` (`<= 1.29 ULP`) & 48-bit `df64` exact trigonometry** + **0-ULP emulated IEEE-754 `soft_f64`** (zero-copy `Float64Array`, `10±308`) + **72-bit `tf72`** (`H₁₄`/`H₁₅` > `f64`) |
| **`wg.blas`** | `encodeSgemm`, `encodeSgemmNT`, `encodeHgemm`, `encodeCastF32ToF16`, `encodeCastF16ToF32`, `encodeDgemm`, `encodeDgemmExact`, `encodeDgemmOzaki`, `encodeDf64Gemm`, `encodeGemv` (`N`/`T`), `encodeGer`, `encodeSymv`, `encodeTrmv`, `encodeTrsv`, `encodeTrsm` (all 8 modes!), `encodeSymm`, `encodeTrmm`, `encodeCgemm`, `encodeAxpy`, `encodeScal`, `encodeSwap`, `encodeRot`, `encodeDotDf64Pass1`, `encodeNrm2Pass1`, `encodeAsumPass1`, `encodeIamaxPass1`, `encodeIaminPass1`, `encodeSyrkLower`, `encodeTrsmRltDiag`, `encodeQ4Linear`, `encodeQ4Embed`, `encodeQ4GateUpSwiGLU`, `encodeQ4RmsNormGateUpSwiGLU` | Complete Level-1, Level-2, Level-3, optional `shader-f16` `HGEMM` & `f32↔f16` casts, **zero-copy `Float64Array` `DGEMM` (0-ULP `soft_f64` Exact + CUDA-style 7-slice Ozaki `102 GFLOPS` on RTX 2070)**, Complex FP32 (`CGEMM`), and Group-32 W4A32 quantized linear/embed/SwiGLU with auto Warp-32 / generic subgroup dispatch; 100% baseline `16 KiB` safe and auto-Dekker `df64` fallback |
| **`wg.solver`** | `encodePolar3x3Batched`, `encodePotrfBatched16`, `encodeSyevjBatched16`, `encodeGesvdjBatched16`, `encodeSyevj32`, `encodeGesvdj32`, `encodeLdlt32`, `encodeLdltSolve32`, `encodeRefineResidualDf64`, `encodeBlockedPotrf`, `encodeBlockedGetrf`, `encodeBlockedGeqrf`, `solveCholesky`, `solveLu`, `encodeSvdRectThin`, `solveSyevTopK`, `solveSvdLowRank`, plus all low-level panel & subspace encoders | Full dense, batched, symmetric indefinite (`LDLᵀ` Bunch–Kaufman `1×1`/`2×2`), thin rectangular SVD, and turnkey factor-and-solve APIs with optional `df64` iterative refinement; automatic `16 KiB` device fallback |
| **`wg.sparse`** | `encodeSpmvCsr`, `encodeSpmvSell`, `encodeSpmvBsr3x3`, `encodeSpmmCsr`, `encodeSddmmCsr`, `spgemmCsr`, `encodeCooToCsrPtr`, `encodeGtsvBatched64` (optional `info`), `encodeCsrColorStep`, `encodeSpsvLevelStep`, `encodeSpsmLevelStep`, `encodeIc0LevelStep`, `encodeIlu0LevelStep`, `encodeTransposeLToU`, `solvePcgJacobi`, `solvePcgIc0`, `solveBiCGSTAB` | Complete sparse BLAS (`SpMV`/`SpMM`/`SDDMM`/`SpGEMM`/`SpSV`/`SpSM`), `IC(0)` & non-symmetric `ILU(0)`, zero-pivot-checked `gtsv2`, and turnkey SPD (`Jacobi-PCG`, `IC(0)-PCG`) + non-symmetric (`BiCGSTAB`) iterative solvers with fresh-SpMV true residual verification |
| **`wg.fft`** | `encodeFft1dC2C`, `encodeFft1dC2CF16`, `encodeFft1d64Multi`, `encodeFft1dFourStep`, `encodeFft1dArbitrary` (Bluestein!), `encodeFft1dR2C`, `encodeFft1dC2R`, `encodeTranspose2d`, `encodeFft2dC2C`, `encodeFft2dR2C`, `encodeFft2dC2R`, `encodeFft3dC2C`, `encodeFft1dDf64`, `createPlan` | Power-of-two (`64..4M`), optional `shader-f16` 1D C2C (`2..2048`), arbitrary-length Bluestein Chirp-Z (any `n ≥ 2`), 1D/2D `R2C`/`C2R`, 2D & 3D C2C, reusable cuFFT-style plans, and 14-digit `df64` 1D FFT — all with 24-bit Cody–Waite trig |
| **`wg.rand`** | `encodePhiloxU32`, `encodePhiloxUniform`, `encodePhiloxUniformDf64`, `encodePhiloxNormal`, `encodePhiloxLogNormal`, `encodePhiloxPoisson`, `encodePhiloxExp`, `encodePhiloxGamma`, `encodePhiloxBernoulli`, `encodePhiloxBinomial`, `encodePhiloxCategorical`, `encodeSobol32` | Bit-exact `Philox4x32-10` continuous + discrete samplers + 64D Joe–Kuo Owen-scrambled `Sobol32` QMC |
| **`wg.tensor`** | `encodePermute`, `encodePermute2D`, `encodeElementwise`, `encodeReduceContig`, `encodeReduceStrided`, `encodeBatchedSgemm`, `encodeEinsum` | General N-D tensor ops (all 5 kernels support `>65,535` workgroups via 2D grids; native `beta` accumulation in `encodePermute`) + 1-call turnkey TTGT `encodeEinsum` supporting arbitrary binary Einstein summations (storage-only `C` even with permuted output & nonzero `beta`) |
| **`wg.dnn`** | `encodeConv2d`, `encodeIm2Col`, `encodeCol2Im`, `encodeConvBiasAct`, `encodeDepthwiseConv2d3x3`, `encodeSoftmax`, `encodeSoftmaxBackward`, `encodeLayerNorm`, `encodeLayerNormBackward`, `encodeRmsNorm`, `encodeRmsNormBackward`, `encodeBatchNorm2d`, `encodeBatchNorm2dBackward`, `encodePool2d`, `encodePool2dBackward`, `encodeActivation`, `encodeSwiGLU`, `encodeSwiGLUBackward`, `encodeDropout`, `encodeFlashAttention`, `encodeFlashAttentionF16`, `encodeFlashAttentionBackward`, `encodeRopeKv`, `encodeQkNormRopeKv`, `encodeHeadMerge`, `encodeApplyRepPenalty`, `encodeLogitArgmax` | Complete forward, LLM decode, AND training backward suite: turnkey `encodeConv2d`, LayerNorm/RMSNorm/BatchNorm2D/Pool2D/SwiGLU backward, stateless Philox `Dropout`, NeoX RoPE + KV-cache scatter + race-free distinct repetition penalty + GPU argmax, and O(N)-VRAM race-free FlashAttention-2 forward (FP32 & optional `shader-f16` `HFMA2`), Warp-32 subgroup FlashDecoding, & backward (`dQ, dK, dV`, `D ∈ {32, 64, 128}`, GQA/MQA, causal `0/1/2`) |
| **`wg.graph`** | `runBfs`, `runSssp`, `runPageRank`, `runConnectedComponents`, `encodeCsrTranspose`, `encodeLpaStep`, `encodeKcoreStep`, `encodeKatzStep`, plus all low-level step encoders | Turnkey graph orchestrators (including zero-sync GPU dangling-sink PageRank), GPU CSR transpose, community detection (`LPA`), parallel `k`-Core, Katz centrality, exact triangles & Jaccard |
| **`wg.spatial`** | `buildLbvh`, `allocTriangleBvh`, `buildTriangleBvh`, `refitTriangleBvh`, `encodeTraceClosest`, `encodeTraceOccluded`, `queryRadiusLists`, `encodeLbvhKnn8`, `encodeLbvhKnn32`, `encodeKnnNd`, `encodePointInPolygon`, `encodePointInMultiPolygon`, `encodeHaversineKm`, `encodeWgs84VincentyKm`, plus low-level LBVH & triangle BVH encoders | 1-call Karras LBVH builder, **pure-WGSL Triangle BVH Raytracing** (Three.js stride-3/4 vertices, zero-alloc animated refit, SMEM-stack closest-hit & early-out shadow rays), exact `k=1..32` 3D k-NN, CSR fixed-radius neighbor lists, exact `D=1..128` high-D k-NN, multi-polygon-with-holes PIP, spherical Haversine & true ellipsoidal WGS-84 Vincenty geodesic distance |

---

## 3. Complete 95-Shader Catalog (`shaders/`)

Every shader below is validated on both Dawn/Tint and Rust `naga`, with zero cross-workgroup spin-waits.

### Core & `wgThrust` Parallel Primitives (`shaders/core/` — 14 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `core/df64.wgsl` | *(library)* | Prepended to `df64` shaders; runtime-uniform `df_init(0.0, 1.0)` anti-reassociation guards + Dekker & FMA `twoProd` |
| `core/soft_f64.wgsl` | *(library)* | Pure-`u32` 0-ULP bit-exact IEEE-754 `binary64` (`vec2<u32>`, zero-copy `Float64Array`): `f64_add`/`sub`/`mul`/`div`/`sqrt`/`fma`/`ldexp`/`from_i32_ldexp`, comparisons, exact RNE `f32↔f64` casts; full `10±308`, subnormals, `±Inf`, `NaN`, `-0.0` |
| `core/soft_f64_ops.wgsl` | `f64_arith_batch`, `f64_from_f32_batch`, `f64_to_f32_batch`, `f64_dot_pass1`, `f64_gemm_exact`, `ozaki_row_max_exp`, `ozaki_col_max_exp`, `ozaki_slice_a`, `ozaki_slice_b`, `ozaki_accum_plane`, `ozaki_finalize_c` | Zero-copy `Float64Array` bit-exact ops, `16×16` tiled exact `DGEMM` (`5 KiB` SMEM), and CUDA-style 7×8-bit balanced-slice Ozaki `DGEMM` with diagonal-fused exact `i32` accumulation (`102 GFLOPS` on RTX 2070, `10±308` safe) |
| `core/trig_exact.wgsl` | *(library)* | Standalone 24-bit zero-SFU `f32` trig (`trig_init`, `sincos_exact`, `sin_exact`, `cos_exact`, `tan_exact`, `atan_exact`, `atan2_exact`, `asin_exact`, `acos_exact`) with compensated 6-part Cody–Waite reduction + `_trig_keep` fast-math barrier (exhaustively `<= 1.29 ULP` across `[-102,943, +102,943]`) |
| `core/df64_trig.wgsl` | *(library)* | 48-bit zero-SFU `df64` trig composing with `core/df64.wgsl` (`df_sincos`, `df_sin`, `df_cos`, `df_tan`, `df_atan`, `df_atan2` across 60 decades `1e-30..1e30`, `df_asin`, `df_acos` to `<= 3.85e-13` / `< 0.0001″`) |
| `core/trig_exact_batch.wgsl` | `trig_f32_sincos`, `trig_f32_atan2`, `trig_f32_asin_acos`, `trig_df64_sincos`, `trig_df64_atan2`, `trig_df64_asin_acos` | 2D-grid-safe batch compute wrappers over `trig_exact.wgsl` (with `trig_init(tp.u0)`) and `df64_trig.wgsl` (`<= 3` storage buffers/stage) |
| `core/tf72.wgsl` | *(library)* | 72-bit triple-float (`~21.67` decimal digits > native `f64`) composing with `core/df64.wgsl`; Priest/Hida–Li–Bailey `tf72_renorm4`, `add`/`sub`/`mul`/`fma`/`div`/`sqrt`, FMA/Dekker runtime routing |
| `core/tf72_ops.wgsl` | `tf72_arith_batch`, `tf72_dot_pass1`, `tf72_gemm`, `tf72_potrf_solve` | 72-bit batch arithmetic, `κ = 10¹⁸`-exact dot product, tiled `16×16` GEMM, and single-WG `n = 1..32` Cholesky solve (`12.7 KiB` SMEM, solves Hilbert `H₁₄` & `H₁₅`) |
| `core/df64_canary.wgsl` | `main` | Empirically probes `fma()` single-rounding + Hilbert $H_6$/$H_8$/$H_{10}$ Cholesky |
| `core/stream_copy.wgsl` | `main` | Coalesced `vec4<f32>` copy kernel |
| `core/exclusive_scan_u32.wgsl` | `scan_local`, `add_offsets` | Deadlock-free multi-pass Reduce-Then-Scan over `vec4<u32>` |
| `core/radix_sort_u32.wgsl` | `radix_hist`, `radix_scatter` | Deadlock-free 4-bit LSD `(u32, u32)` KV sort |
| `core/thrust_ops.wgsl` | `reduce_f32_pass1`, `scan_inclusive_fix`, `radix_f32_encode`, `radix_f32_decode`, `radix_i32_flip`, `compact_scatter_f32`, `compact_scatter_u32`, `gather_f32`, `scatter_f32`, `unique_mark_u32`, `reduce_by_key_seg` | Complete `wgThrust` reductions (`df64`), float/int radix sort codecs, stream compaction, unique, reduce-by-key, gather/scatter |
| `core/array_ops.wgsl` | `fill_f32`, `fill_u32`, `eye_f32`, `diag_tri_f32`, `unary_f32`, `binary_broadcast_f32`, `slice_copy_nd_f32`, `cast_to_u32`, `cast_to_f32`, `argmax_argmin_rows`, `cumsum_rows_f32`, `cubic_spline_eval` | High-level NumPy/SciPy array primitives (`2 KiB` SMEM, 2D-grid-safe): creation, 36 unary/complex ufuncs (`erf`/`erfc`/`gammaln`), rank 1..8 broadcast binary/comparisons/`where`/`cmul`, N-D slice/concat, signed `argmax`/`argmin`, `cumsum`/`cumprod`, and batched GPU cubic spline evaluation |

### `wgBLAS` (`shaders/blas/` — 12 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `blas/level1_vec.wgsl` | `axpy_main`, `dot_df64_pass1` | Coalesced `vec4` AXPY & auto-Dekker `df64`-accumulated partial DOT |
| `blas/level2_gemv_ger.wgsl` | `gemv_n`, `gemv_t`, `ger`, `scal`, `nrm2_asum_pass1`, `iamax_pass1` | Arbitrary-shape Level-1/2 BLAS (`≤ 4 KB` SMEM, auto-Dekker `df64` NRM2/ASUM, deterministic IAMAX) |
| `blas/blas_extended.wgsl` | `swap_f32`, `rot_f32`, `iamin_pass1`, `symv_lower`, `trmv_general`, `trsv_general`, `trsm_general`, `symm_lower`, `trmm_general`, `cgemm_general` | Full L1/L2/L3 completion: `SWAP`, `ROT`, `IAMIN`, `SYMV`, `TRMV`, `TRSV`, all-8-mode `STRSM`, `SYMM`, `TRMM`, and tiled Complex FP32 `CGEMM` (`≤ 4 KB` SMEM) |
| `blas/sgemm_v0_naive.wgsl` | `main` | Educational unoptimized baseline |
| `blas/sgemm_v2_tiled.wgsl` | `main` | `128×128×16` register-tiled + L2-swizzled `SGEMM NN` |
| `blas/sgemm_nt_tiled.wgsl` | `main` | Transposed-B `SGEMM NT` (`A * B^T`) |
| `blas/df64_gemm.wgsl` | `main` | `64×64` tiled `DF64-GEMM` (FMA & Dekker modes) |
| `blas/ssyrk_lower.wgsl` | `main` | Symmetric rank-$k$ lower-triangle update |
| `blas/strsm_rlt_diag.wgsl` | `main` | Blocked right lower-triangular diagonal panel solve (`nb <= 64`) |
| `blas/q4_linear.wgsl` | `q4_gemv`, `q4_gate_up_swiglu`, `q4_gemm`, `q4_embed` | Portable Group-32 W4A32 quantized GEMV/GEMM, fused Gate+Up+SwiGLU, and scalar-`u32` token embedding gather |
| `blas/q4_linear_subgroups.wgsl` | `q4_gemv_sg`, `q4_gate_up_swiglu_sg`, `q4_gemv_w32_sg`, `q4_gemv_w32_r8_sg`, `q4_gate_up_swiglu_w32_sg`, `q4_rmsnorm_gate_up_swiglu_w32_sg` | Optional `enable subgroups;` W4A32 kernels with WGSL-spec-portable subgroup reductions & Warp-32 SMEM super-tiles |
| `blas/hgemm_f16.wgsl` | `cast_f32_to_f16`, `cast_f16_to_f32`, `hgemm_nn_f16`, `hgemm_general_f16` | Optional `enable f16;` mixed-precision HGEMM (`128×128×32`, `16 KiB` SMEM, `f32` accumulation) & `f32↔f16` VRAM casts |

### `wgSOLVER` (`shaders/solver/` — 15 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `solver/polar3x3_batched.wgsl` | `main` | Batched `3×3` Higham Newton Polar `F = R S` |
| `solver/potrf_batched_16.wgsl` | `main` | Out-of-place batched `16×16` Cholesky |
| `solver/syevj_batched_16.wgsl` | `main` | Brent–Luk parallel cyclic Jacobi batched `16×16` SymEigen |
| `solver/gesvdj_batched_16.wgsl` | `main` | One-sided Jacobi batched `16×16` SVD |
| `solver/potrf_diag_64.wgsl` | `main` | `64×64` diagonal Cholesky panel |
| `solver/getrf_panel_64.wgsl` | `main` | Coalesced `64`-col partial-pivoting LU panel |
| `solver/laswp_rows.wgsl` | `main` | Parallel row permutation apply (`P A`) |
| `solver/strsm_lln_unit_64.wgsl` | `main` | Unit lower-triangular panel solve |
| `solver/geqrf_panel_32.wgsl` | `main` | Compact-WY (`I - V T V^T`) `32`-col Householder QR panel |
| `solver/qr_apply_tw.wgsl` | `main` | Compact-WY trailing update helper |
| `solver/subspace_ops_32.wgsl` | `ts_gemm_nn_32`, `ts_gemm_tn_32`, `ts_gram_32`, `ts_lift_32`, `ts_transpose_32` | Tall-skinny `M×32` BLAS-3 subspace ops (`syevdx` & `gesvdr`) |
| `solver/ts_orth_qr_32.wgsl` | `main` | Twice-iterated DGKS reorthogonalized thin QR |
| `solver/syevj_32.wgsl` | `main` | Single-WG `32×32` Brent–Luk Jacobi SymEigen |
| `solver/gesvdj_32.wgsl` | `main` | Single-WG `32×32` One-Sided Jacobi SVD |
| `solver/solver_extended.wgsl` | `sytrf_ldlt_32`, `ldlt_solve_32`, `refine_residual_df64`, `gesvdj_batched_16_16k`, `potrf_diag_32`, `strsm_rlt_diag_32`, `strsm_lln_unit_32` | Bunch–Kaufman symmetric indefinite `LDLᵀ`, `df64` iterative refinement residual, and `≤ 10 KiB` baseline-16KiB solver panel fallbacks |

### `wgSPARSE` (`shaders/sparse/` — 12 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `sparse/spmv_csr.wgsl` | `spmv_csr_scalar`, `spmv_csr_vec8` | Scalar (short-row) & 8-lane vector CSR `SpMV` |
| `sparse/spmv_sell.wgsl` | `main` | Warp-coalesced `SELL-32 SpMV` |
| `sparse/spmm_csr.wgsl` | `main` | `CSR × Dense` `SpMM` |
| `sparse/gtsv_batched_64.wgsl` | `main`, `gtsv_batched_64_checked` | SoA SMEM batched tridiagonal solver (`m <= 64`) + optional per-system zero-pivot status `info` |
| `sparse/pcg_ops.wgsl` | 10 fused PCG ops | Internal fused kernels for `df64`-dot Jacobi / `IC(0)` PCG |
| `sparse/bicgstab_ops.wgsl` | 10 fused BiCGSTAB ops | Internal fused kernels for `df64`-dot `BiCGSTAB` |
| `sparse/spsv_levelset.wgsl` | `spsv_lower`, `spsv_upper` | Deadlock-free topological DAG wave triangular solve |
| `sparse/ic0_levelset.wgsl` | `ic0_level_step`, `transpose_l_to_u` | Deadlock-free zero-fill Incomplete Cholesky `IC(0)` |
| `sparse/csrcolor_jp.wgsl` | `main` | Parallel Jones–Plassmann independent-set graph coloring |
| `sparse/spmv_bsr3x3.wgsl` | `main` | `3×3` Block-Sparse Row `SpMV` |
| `sparse/sddmm_csr.wgsl` | `main` | CSR-masked Sampled Dense-Dense MatMul (`K % 4 == 0`) |
| `sparse/sparse_extended.wgsl` | `ilu0_level_step`, `spsm_lower`, `spsm_upper`, `spgemm_count`, `spgemm_fill`, `coo_to_csr_ptr` | Non-symmetric level-set `ILU(0)`, multi-RHS `SpSM`, 2-phase `CSR × CSR` `SpGEMM`, and sorted `COO → CSR` |

### `wgFFT` (`shaders/fft/` — 6 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `fft/fft_1d_c2c.wgsl` | `fft_1d_smem`, `fft_1d_1024_r4`, `fft_1d_64_multi` | `<= 16 KB` SMEM 1D C2C (`64..2048`), Radix-4 `1024`, 16-FFT/WG `64`-pt kernel |
| `fft/fft_1d_r2c_c2r.wgsl` | `fft_r2c_1d`, `fft_c2r_1d` | Fused single-pass `R2C`/`C2R` (`128..4096`) |
| `fft/fft_2d_c2c.wgsl` | `transpose_c2c`, `transpose_twiddle_c2c` | Bank-conflict-free `32×33` complex transpose + Four-Step twiddle-transpose |
| `fft/fft_1d_df64.wgsl` | `main` | `df64` 1D C2C FFT (`64..1024`, FMA & Dekker) |
| `fft/fft_bluestein.wgsl` | `bluestein_prep_a`, `bluestein_prep_b`, `bluestein_cmul`, `bluestein_post` | Arbitrary-length Bluestein Chirp-Z FFT for any `N ≥ 2` (24-bit Cody–Waite trig) |
| `fft/fft_1d_c2c_f16.wgsl` | `fft_1d_f16_smem` | Optional `enable f16;` 1D C2C FFT (`N = 2..2048`, `8 KiB` SMEM, `f32` butterflies, 2D-grid-safe) |

### `wgRAND` (`shaders/rand/` — 3 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `rand/philox4x32.wgsl` | `philox_u32`, `philox_uniform`, `philox_uniform_df64`, `philox_normal`, `philox_lognormal`, `philox_poisson`, `philox_gamma_exp` | Bit-exact `curand_Philox4x32_10` core & statistical samplers |
| `rand/sobol32_qmc.wgsl` | `main` | 64D Joe–Kuo `Sobol32` QMC with optional Laine–Karras Owen scrambling & Acklam inverse-normal |
| `rand/rand_extended.wgsl` | `philox_bernoulli`, `philox_binomial`, `philox_categorical` | Bit-exact Philox discrete Bernoulli, Binomial, and `O(log K)` Categorical samplers |

### `wgTENSOR` (`shaders/tensor/` — 5 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `tensor/tensor_permute.wgsl` | `main` | Arbitrary N-D (`<= 8D`) stride permutation (balanced 2D grid + native `beta` accumulation) |
| `tensor/tensor_permute_2d.wgsl` | `main` | Bank-conflict-free `32×33` SMEM batched 2D transpose (supports oversized grids `>65,535` WGs) |
| `tensor/tensor_elementwise.wgsl` | `main` | Up to 8D broadcast binary/trinary ops + fused activations (balanced 2D grid for `>65,535` WGs) |
| `tensor/tensor_reduce.wgsl` | `reduce_contig`, `reduce_strided_nd` | Arbitrary-axis reduction with `df64` Knuth TwoSum (2D grid for `>65,535` outputs; consistent `dst` & `dst_df64` for `beta != 0`) |
| `tensor/batched_sgemm.wgsl` | `main` | `64×64×16` SMEM strided batched SGEMM (`transA`/`transB`, oversized grid `>65,535` batches, arbitrary shapes) |

Both tensor reductions accept `op` values 0 (sum), 1 (mean), 2 (max), 3 (min), 4 (L2 norm) and 5 (sum of squares). The kernels write an FP32 result to `dst` and a high/low FP32 pair to `dstDf64`. When `beta` is nonzero, keep the buffers consistent because a nonzero pair takes precedence. Sum and mean read the input once, keeping large terms in a separate scaled accumulator. L2 and sum of squares read each row twice within one dispatch to scale before squaring. The shader combines the two weighted terms before restoring their common exponent. A double-float pair still has limited precision and FP32 output range. Near the smallest normal FP32 magnitude, the low word can underflow.

### `wgDNN` (`shaders/dnn/` — 10 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `dnn/conv2d_im2col.wgsl` | `im2col_nchw`, `col2im_nchw`, `conv_bias_act_nchw`, `depthwise_conv2d_3x3` | Full NCHW Conv2D fwd/bwd + SMEM halo Depthwise `3×3` |
| `dnn/norm_softmax.wgsl` | `softmax_rows`, `softmax_backward`, `layernorm_rows`, `batchnorm2d_infer`, `batchnorm2d_infer_split` | Online safe Softmax/Bwd, 2-pass centered LayerNorm (with/without bias) & RMSNorm (with native `x_row_off`), BatchNorm2D inference (packed & split) |
| `dnn/softmax_v4.wgsl` | `main` | Vectorized `vec4` online safe Softmax fast path (`cols % 4 == 0 && cols <= 1024`) |
| `dnn/pool2d.wgsl` | `main` | MaxPool2D (+ argmax) & AvgPool2D |
| `dnn/activation.wgsl` | `main` | ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh (fwd/bwd) & SwiGLU (fwd) |
| `dnn/flash_attention.wgsl` | `main`, `fa2_d32`, `fa2_d64`, `fa2_d128`, `fa2_d32_lse`, `fa2_d64_lse`, `fa2_d128_lse`, `fa2_d32_decode`, `fa2_d64_decode`, `fa2_d128_decode` | FlashAttention-2–style FP32 forward & single-query FlashDecoding (`D ∈ {32, 64, 128}`, MHA/GQA/MQA, full / upper-left / lower-right causal, optional LSE, 8 KB SMEM) |
| `dnn/flash_attention_subgroups.wgsl` | `fa2_d128_decode_w32_sg` | Optional `enable subgroups;` zero-barrier Warp-32 coalesced `D=128` FlashDecoding |
| `dnn/flash_attention_f16.wgsl` | `fa2_f16_d32`, `fa2_f16_d64`, `fa2_f16_d128` | Optional `enable f16;` FlashAttention-2 forward (`8 KiB` SMEM, `vec4<f16>` `HFMA2` tile compute + `f32` online softmax & accumulators, MHA/GQA/MQA, causal `0/1/2`) |
| `dnn/dnn_training.wgsl` | `layernorm_backward_dx`, `layernorm_backward_dgb`, `swiglu_backward`, `pool2d_backward`, `batchnorm2d_backward_dgb`, `batchnorm2d_backward_dx`, `dropout_fwd_bwd`, `fa2_bwd_dq`, `fa2_bwd_dkv` | Complete backward & training suite + race-free O(N)-VRAM FlashAttention-2 backward (`D ∈ {32, 64, 128}`, GQA, causal `0/1/2`, `9.3 KB` SMEM) |
| `dnn/rope_kv.wgsl` | `rope_kv_scatter`, `head_merge`, `apply_rep_penalty`, `apply_rep_penalty_distinct`, `logit_argmax_reduce`, `qk_norm_rope_kv` | NeoX split-half 1D RoPE, fused QK-RMSNorm+RoPE+KV scatter, head merge, atomic-bitset distinct repetition penalty, and 256-bucket GPU argmax |

### `wgGRAPH` & `wgSPATIAL` (`shaders/graph/`, `shaders/spatial/` — 7 files)
| Shader | Entry Points | Notes |
|---|---|---|
| `graph/graph_traverse.wgsl` | `bfs_level_step`, `sssp_relax_step`, `pagerank_pull_step`, `pagerank_sell32_step`, `cc_hook`, `cc_compress`, `triangle_jaccard_csr` | Weak-CAS retry BFS, IEEE-754 `atomicMin` SSSP, CSR & `SELL-32` PageRank, Shiloach–Vishkin CC, exact sorted-CSR triangles & Jaccard |
| `graph/graph_extended.wgsl` | `pagerank_dangling_sum`, `pagerank_dangling_finalize`, `pagerank_pull_dangling`, `lpa_step`, `kcore_peel_step`, `katz_step`, `csr_transpose_count`, `csr_transpose_fill` | Zero-sync GPU dangling-sink PageRank, Label Propagation (`LPA`), parallel `k`-Core, Katz centrality, and GPU CSR transpose |
| `spatial/lbvh_knn.wgsl` | `morton_encode_3d`, `reorder_init_leaves`, `lbvh_build_karras`, `lbvh_refit_wave`, `lbvh_knn8_query`, `lbvh_radius_count` | Karras (2012) LBVH + race-free double-buffered refit + exact `k=1..8` k-NN & radius count |
| `spatial/geo_ops.wgsl` | `point_in_polygon`, `haversine_km` | 2D ray-casting PIP & spherical Vincenty `atan2` great-circle distance |
| `spatial/spatial_extended.wgsl` | `lbvh_radius_fill`, `lbvh_knn32_query`, `knn_nd_exact`, `point_in_multipolygon`, `wgs84_vincenty_km` | Fixed-radius CSR neighbor lists, exact `k=1..32` LBVH k-NN, exact `D=1..128` high-D k-NN, multi-polygon-with-holes PIP, and ellipsoidal WGS-84 Vincenty + antipodal longitude bisection geodesic distance |
| `spatial/bvh_ray_lib.wgsl` | *(library)* | Reusable inline raytracing library (`BvhNode`, typed-`u32` `PackedTri`, `Ray`, `RayHit`, NaN-free `rt_safe_inv_dir`, FMA `rt_aabb_hit_fast`, Möller–Trumbore `rt_tri_hit`, `rt_tri_normal`, barycentric interp) |
| `spatial/bvh_raytrace.wgsl` | `tri_morton_encode`, `tri_reorder_init_leaves`, `tri_refit_leaves`, `bvh_trace_closest`, `bvh_trace_occluded` | Triangle BVH builder + animated leaf refit + bank-conflict-free 8 KiB SMEM-stack closest-hit & any-hit early-out shadow traversal (`<= 5` storage buffers/stage, 2D grid safe) |

### Interactive Demo Showcases (`shaders/demos/` — 11 files)
- `demos/svd_video_denoiser.wgsl` + `demos/svd_video_render.wgsl` — Live 60 FPS `10k × 16×16` SVD video denoiser
- `demos/fft_spectral_lab.wgsl` + `demos/fft_spectral_render.wgsl` — Live 60 FPS 2D `wgFFT` ocean & optical aperture lab
- `demos/hair_gtsv2.wgsl` + `demos/hair_render.wgsl` — Live 8,192-strand implicit 3D hair & fur
- `demos/fluid_sparse.wgsl` + `demos/fluid_render.wgsl` — Live incompressible 2D fluid solver
- `demos/softbody_corotational.wgsl` + `demos/softbody_render.wgsl` — Live corotational soft-body FEM
- `demos/orbital_fit_showcase.wgsl` — Live stiff orbital fit (`f32` vs. exact `df64`)
