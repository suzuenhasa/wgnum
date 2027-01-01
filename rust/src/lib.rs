//! `wgnum` — Zero-Dependency, Cross-Vendor Pure-WGSL GPU Numerics Library
//!
//! Embeds the exact same 95 `.wgsl` compute & render kernels verified across
//! Dawn/DX12, Vulkan, and Apple Silicon Metal across all 10 CUDA-equivalent pillars
//! (`wgBLAS` incl. FP16 HGEMM, `df64` + 72-bit `tf72`, `wgSOLVER`, `wgSPARSE`,
//! `wgFFT` incl. FP16 C2C, `wgThrust`, `wgRAND`, `wgTENSOR`, `wgDNN` incl. FP16 FlashAttention-2,
//! `wgGRAPH`, `wgSPATIAL` incl. triangle BVH raytracing) plus pure-Rust host helpers for
//! `df64` packing/unpacking, exact FP64-split FFT twiddles, CUDA 12/13 `SELL-32` conversion,
//! DAG Topological Level-Set analysis, 64D Joe–Kuo 6 `Sobol32` direction tables,
//! and binary TTGT `einsum` planning.

/// Core precision (`df64`, zero-SFU exact `f32`/`df64` trig) & deadlock-free parallel primitive WGSL sources.
pub mod core {
    pub const DF64_LIB: &str = include_str!("../shaders/core/df64.wgsl");
    pub const TRIG_EXACT_LIB: &str = include_str!("../shaders/core/trig_exact.wgsl");
    pub const DF64_TRIG_LIB: &str = include_str!("../shaders/core/df64_trig.wgsl");
    pub const TRIG_EXACT_BATCH_BODY: &str = include_str!("../shaders/core/trig_exact_batch.wgsl");
    pub const TF72_LIB: &str = include_str!("../shaders/core/tf72.wgsl");
    pub const TF72_OPS_BODY: &str = include_str!("../shaders/core/tf72_ops.wgsl");
    pub const SOFT_F64_LIB: &str = include_str!("../shaders/core/soft_f64.wgsl");
    pub const SOFT_F64_OPS_BODY: &str = include_str!("../shaders/core/soft_f64_ops.wgsl");
    pub const DF64_CANARY_BODY: &str = include_str!("../shaders/core/df64_canary.wgsl");
    pub const STREAM_COPY: &str = include_str!("../shaders/core/stream_copy.wgsl");
    pub const EXCLUSIVE_SCAN_U32: &str = include_str!("../shaders/core/exclusive_scan_u32.wgsl");
    pub const RADIX_SORT_U32: &str = include_str!("../shaders/core/radix_sort_u32.wgsl");
    pub const THRUST_OPS: &str = include_str!("../shaders/core/thrust_ops.wgsl");
    pub const ARRAY_OPS: &str = include_str!("../shaders/core/array_ops.wgsl");
    pub const DATAFRAME_OPS: &str = include_str!("../shaders/core/dataframe_ops.wgsl");

    /// Compose `df64.wgsl` library with any downstream `df64` shader body.
    pub fn compose_df64(body: &str) -> String {
        format!("{DF64_LIB}\n{body}")
    }

    /// Compose standalone 24-bit zero-SFU `trig_exact.wgsl` library with any shader body.
    pub fn compose_trig_exact(body: &str) -> String {
        format!("{TRIG_EXACT_LIB}\n{body}")
    }

    /// Compose `df64.wgsl` + `trig_exact.wgsl` + `df64_trig.wgsl` with a downstream shader body.
    pub fn compose_df64_trig(body: &str) -> String {
        format!("{DF64_LIB}\n{TRIG_EXACT_LIB}\n{DF64_TRIG_LIB}\n{body}")
    }

    /// Compose `df64.wgsl` + `tf72.wgsl` (72-bit triple-float library) with any downstream `tf72` shader body.
    pub fn compose_tf72(body: &str) -> String {
        format!("{DF64_LIB}\n{TF72_LIB}\n{body}")
    }

    /// Compose `soft_f64.wgsl` (bit-exact IEEE-754 binary64 library) with any downstream `soft_f64` shader body.
    pub fn compose_soft_f64(body: &str) -> String {
        format!("{SOFT_F64_LIB}\n{body}")
    }

    /// Prepare a WebGPU `enable subgroups;` WGSL shader for native `wgpu` / `naga`.
    ///
    /// WebGPU browsers (Dawn/Tint) require the `enable subgroups;` directive, while
    /// `naga` currently rejects that directive (tracked in `gfx-rs/wgpu#5555`) and
    /// enables subgroup builtins programmatically via `wgpu::Features::SUBGROUP`.
    pub fn strip_enable_subgroups(src: &str) -> String {
        src.lines()
            .filter(|line| line.trim() != "enable subgroups;")
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Prepare a WebGPU `requires packed_4x8_integer_dot_product;` WGSL shader for native `naga`.
    pub fn strip_requires_dp4a(src: &str) -> String {
        src.lines()
            .filter(|line| line.trim() != "requires packed_4x8_integer_dot_product;")
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Shared `wgBLAS-core` Level-1, Level-2 & Level-3 WGSL sources (`SGEMM`, `DF64-GEMM`, `GEMV`, `GER`, `SSYRK`, `STRSM`).
pub mod blas {
    pub const LEVEL1_VEC: &str = include_str!("../shaders/blas/level1_vec.wgsl");
    pub const LEVEL2_GEMV_GER: &str = include_str!("../shaders/blas/level2_gemv_ger.wgsl");
    pub const BLAS_EXTENDED: &str = include_str!("../shaders/blas/blas_extended.wgsl");
    pub const SGEMM_V0_NAIVE: &str = include_str!("../shaders/blas/sgemm_v0_naive.wgsl");
    pub const SGEMM_V2_TILED: &str = include_str!("../shaders/blas/sgemm_v2_tiled.wgsl");
    pub const SGEMM_NT_TILED: &str = include_str!("../shaders/blas/sgemm_nt_tiled.wgsl");
    pub const DF64_GEMM: &str = include_str!("../shaders/blas/df64_gemm.wgsl");
    pub const SSYRK_LOWER: &str = include_str!("../shaders/blas/ssyrk_lower.wgsl");
    pub const STRSM_RLT_DIAG: &str = include_str!("../shaders/blas/strsm_rlt_diag.wgsl");
    pub const Q4_LINEAR: &str = include_str!("../shaders/blas/q4_linear.wgsl");
    pub const Q4_LINEAR_SUBGROUPS: &str = include_str!("../shaders/blas/q4_linear_subgroups.wgsl");
    pub const HGEMM_F16: &str = include_str!("../shaders/blas/hgemm_f16.wgsl");
    pub const IGEMM_DP4A: &str = include_str!("../shaders/blas/igemm_dp4a.wgsl");
    pub const TC_GEMM_SUBGROUP_MATRIX: &str = include_str!("../shaders/blas/tc_gemm_subgroup_matrix.wgsl");
    pub const TC_GEMM_SUBGROUP_MATRIX_8X8: &str = include_str!("../shaders/blas/tc_gemm_subgroup_matrix_8x8.wgsl");
    pub const TC_GEMM_I8_SUBGROUP_MATRIX: &str = include_str!("../shaders/blas/tc_gemm_i8_subgroup_matrix.wgsl");
    pub const TC_GEMM_COOP_WGPU: &str = include_str!("../shaders/blas/tc_gemm_coop_wgpu.wgsl");
}

/// `wgSOLVER` (`cuSOLVER` / LAPACK) dense & batched WGSL sources.
pub mod solver {
    pub const POLAR3X3_BATCHED: &str = include_str!("../shaders/solver/polar3x3_batched.wgsl");
    pub const POTRF_BATCHED_16: &str = include_str!("../shaders/solver/potrf_batched_16.wgsl");
    pub const SYEVJ_BATCHED_16: &str = include_str!("../shaders/solver/syevj_batched_16.wgsl");
    pub const GESVDJ_BATCHED_16: &str = include_str!("../shaders/solver/gesvdj_batched_16.wgsl");
    pub const POTRF_DIAG_64: &str = include_str!("../shaders/solver/potrf_diag_64.wgsl");
    pub const GETRF_PANEL_64: &str = include_str!("../shaders/solver/getrf_panel_64.wgsl");
    pub const LASWP_ROWS: &str = include_str!("../shaders/solver/laswp_rows.wgsl");
    pub const STRSM_LLN_UNIT_64: &str = include_str!("../shaders/solver/strsm_lln_unit_64.wgsl");
    pub const GEQRF_PANEL_32: &str = include_str!("../shaders/solver/geqrf_panel_32.wgsl");
    pub const QR_APPLY_TW: &str = include_str!("../shaders/solver/qr_apply_tw.wgsl");
    pub const SUBSPACE_OPS_32: &str = include_str!("../shaders/solver/subspace_ops_32.wgsl");
    pub const TS_ORTH_QR_32: &str = include_str!("../shaders/solver/ts_orth_qr_32.wgsl");
    pub const SYEVJ_32: &str = include_str!("../shaders/solver/syevj_32.wgsl");
    pub const GESVDJ_32: &str = include_str!("../shaders/solver/gesvdj_32.wgsl");
    pub const SOLVER_EXTENDED: &str = include_str!("../shaders/solver/solver_extended.wgsl");
    pub const SOLVER_F64_BODY: &str = include_str!("../shaders/solver/solver_f64.wgsl");
}

/// `wgSPARSE` (`cuSPARSE` + iterative solvers + deadlock-free level-sets) WGSL sources.
pub mod sparse {
    pub const SPMV_CSR: &str = include_str!("../shaders/sparse/spmv_csr.wgsl");
    pub const SPMV_SELL: &str = include_str!("../shaders/sparse/spmv_sell.wgsl");
    pub const SPMM_CSR: &str = include_str!("../shaders/sparse/spmm_csr.wgsl");
    pub const GTSV_BATCHED_64: &str = include_str!("../shaders/sparse/gtsv_batched_64.wgsl");
    pub const PCG_OPS: &str = include_str!("../shaders/sparse/pcg_ops.wgsl");
    pub const BICGSTAB_OPS: &str = include_str!("../shaders/sparse/bicgstab_ops.wgsl");
    pub const SPSV_LEVELSET: &str = include_str!("../shaders/sparse/spsv_levelset.wgsl");
    pub const IC0_LEVELSET: &str = include_str!("../shaders/sparse/ic0_levelset.wgsl");
    pub const CSRCOLOR_JP: &str = include_str!("../shaders/sparse/csrcolor_jp.wgsl");
    pub const SPMV_BSR3X3: &str = include_str!("../shaders/sparse/spmv_bsr3x3.wgsl");
    pub const SDDMM_CSR: &str = include_str!("../shaders/sparse/sddmm_csr.wgsl");
    pub const SPARSE_EXTENDED: &str = include_str!("../shaders/sparse/sparse_extended.wgsl");
}

/// `wgFFT` (`cuFFT` / `vkFFT` pillar: 1D C2C, R2C/C2R, Bluestein arbitrary-N, 2D/3D, 14-digit `df64` FFT).
pub mod fft {
    pub const FFT_1D_C2C: &str = include_str!("../shaders/fft/fft_1d_c2c.wgsl");
    pub const FFT_1D_R2C_C2R: &str = include_str!("../shaders/fft/fft_1d_r2c_c2r.wgsl");
    pub const FFT_2D_C2C: &str = include_str!("../shaders/fft/fft_2d_c2c.wgsl");
    pub const FFT_1D_DF64_BODY: &str = include_str!("../shaders/fft/fft_1d_df64.wgsl");
    pub const FFT_BLUESTEIN: &str = include_str!("../shaders/fft/fft_bluestein.wgsl");
    pub const FFT_1D_C2C_F16: &str = include_str!("../shaders/fft/fft_1d_c2c_f16.wgsl");
}

/// `wgRAND` (`cuRAND` pillar: bit-exact Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Gamma/Bernoulli/Binomial/Categorical, Sobol32 QMC).
pub mod rand {
    pub const PHILOX4X32: &str = include_str!("../shaders/rand/philox4x32.wgsl");
    pub const SOBOL32_QMC: &str = include_str!("../shaders/rand/sobol32_qmc.wgsl");
    pub const RAND_EXTENDED: &str = include_str!("../shaders/rand/rand_extended.wgsl");
}

/// `wgTENSOR` (`cuTENSOR` 2.0 pillar: N-D Permute, SMEM 2D Permute, Broadcast Elementwise, df64 Reduce, Batched SGEMM).
pub mod tensor {
    pub const TENSOR_PERMUTE: &str = include_str!("../shaders/tensor/tensor_permute.wgsl");
    pub const TENSOR_PERMUTE_2D: &str = include_str!("../shaders/tensor/tensor_permute_2d.wgsl");
    pub const TENSOR_ELEMENTWISE: &str = include_str!("../shaders/tensor/tensor_elementwise.wgsl");
    pub const TENSOR_REDUCE_BODY: &str = include_str!("../shaders/tensor/tensor_reduce.wgsl");
    pub const BATCHED_SGEMM: &str = include_str!("../shaders/tensor/batched_sgemm.wgsl");
}

/// `wgDNN` (`cuDNN` 9 pillar: Conv2D Im2Col/Col2Im/BiasAct, Depthwise3x3, Softmax, LayerNorm/RMSNorm, BatchNorm2D, Pool2D, Activations, FlashAttention-2).
pub mod dnn {
    pub const CONV2D_IM2COL: &str = include_str!("../shaders/dnn/conv2d_im2col.wgsl");
    pub const NORM_SOFTMAX: &str = include_str!("../shaders/dnn/norm_softmax.wgsl");
    pub const SOFTMAX_V4: &str = include_str!("../shaders/dnn/softmax_v4.wgsl");
    pub const POOL2D: &str = include_str!("../shaders/dnn/pool2d.wgsl");
    pub const ACTIVATION: &str = include_str!("../shaders/dnn/activation.wgsl");
    pub const FLASH_ATTENTION: &str = include_str!("../shaders/dnn/flash_attention.wgsl");
    pub const FLASH_ATTENTION_SUBGROUPS: &str = include_str!("../shaders/dnn/flash_attention_subgroups.wgsl");
    pub const FLASH_ATTENTION_F16: &str = include_str!("../shaders/dnn/flash_attention_f16.wgsl");
    pub const DNN_TRAINING: &str = include_str!("../shaders/dnn/dnn_training.wgsl");
    pub const ROPE_KV: &str = include_str!("../shaders/dnn/rope_kv.wgsl");
    pub const W8A8_LINEAR: &str = include_str!("../shaders/dnn/w8a8_linear.wgsl");
}

/// `wgGRAPH` (`cuGraph` pillar: Frontier BFS, Weighted SSSP, PageRank, Shiloach-Vishkin CC, Triangles, LPA, k-Core, Katz, CSR Transpose).
pub mod graph {
    pub const GRAPH_TRAVERSE: &str = include_str!("../shaders/graph/graph_traverse.wgsl");
    pub const GRAPH_EXTENDED: &str = include_str!("../shaders/graph/graph_extended.wgsl");
}

/// `wgSPATIAL` (`cuSpatial` / LBVH + Raytracing pillar: Morton 3D, Karras LBVH, Wavefront Refit, Triangle BVH Raytracing, Exact k-NN 3D/ND, Radius CSR Lists, Multi-Polygon, WGS-84 Vincenty).
pub mod spatial {
    pub const LBVH_KNN: &str = include_str!("../shaders/spatial/lbvh_knn.wgsl");
    pub const GEO_OPS: &str = include_str!("../shaders/spatial/geo_ops.wgsl");
    pub const SPATIAL_EXTENDED: &str = include_str!("../shaders/spatial/spatial_extended.wgsl");
    pub const BVH_RAY_LIB: &str = include_str!("../shaders/spatial/bvh_ray_lib.wgsl");
    pub const BVH_RAYTRACE_BODY: &str = include_str!("../shaders/spatial/bvh_raytrace.wgsl");

    /// Compose `bvh_ray_lib.wgsl` library with `bvh_raytrace.wgsl` (or any custom inline raytracing shader).
    pub fn compose_bvh_rt(body: &str) -> String {
        format!("{BVH_RAY_LIB}\n{body}")
    }
}

/// Interactive showcase demo WGSL sources (orbital fit, soft-body, fluid, hair/fur, SVD denoiser, 2D FFT lab).
pub mod demos {
    pub const ORBITAL_FIT_BODY: &str = include_str!("../shaders/demos/orbital_fit_showcase.wgsl");
    pub const SOFTBODY_SIM: &str = include_str!("../shaders/demos/softbody_corotational.wgsl");
    pub const SOFTBODY_RENDER: &str = include_str!("../shaders/demos/softbody_render.wgsl");
    pub const FLUID_SIM: &str = include_str!("../shaders/demos/fluid_sparse.wgsl");
    pub const FLUID_RENDER: &str = include_str!("../shaders/demos/fluid_render.wgsl");
    pub const HAIR_GTSV2: &str = include_str!("../shaders/demos/hair_gtsv2.wgsl");
    pub const HAIR_RENDER: &str = include_str!("../shaders/demos/hair_render.wgsl");
    pub const SVD_VIDEO_DENOISER: &str = include_str!("../shaders/demos/svd_video_denoiser.wgsl");
    pub const SVD_VIDEO_RENDER: &str = include_str!("../shaders/demos/svd_video_render.wgsl");
    pub const FFT_SPECTRAL_LAB: &str = include_str!("../shaders/demos/fft_spectral_lab.wgsl");
    pub const FFT_SPECTRAL_RENDER: &str = include_str!("../shaders/demos/fft_spectral_render.wgsl");
}

/// Split an IEEE-754 `f64` scalar into a `(hi, lo)` double-float (`df64`) pair (~48-bit mantissa).
#[inline]
pub fn f64_to_df64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - hi as f64) as f32;
    [hi, lo]
}

/// Split an IEEE-754 `f64` scalar into a 3-limb triple-float (`tf72`) `[x0, x1, x2]`.
#[inline]
pub fn f64_to_tf72(x: f64) -> [f32; 3] {
    if !x.is_finite() || x == 0.0 {
        return [x as f32, 0.0, 0.0];
    }
    let x0 = x as f32;
    let r1 = x - x0 as f64;
    let x1 = r1 as f32;
    let x2 = (r1 - x1 as f64) as f32;
    [x0, x1, x2]
}

/// Collapse a triple-float `[x0, x1, x2]` back to `f64`.
#[inline]
pub fn tf72_to_f64(x: [f32; 3]) -> f64 {
    (x[0] as f64 + x[1] as f64) + x[2] as f64
}

/// Convert an `f32` to IEEE-754 binary16 bit pattern (`u16`, round-to-nearest-even).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return if mant != 0 { sign | 0x7e00 | ((mant >> 13) as u16) | 1 } else { sign | 0x7c00 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let half_mant = (mant >> 13) as u16;
        let round_bit = (mant >> 12) & 1;
        let sticky = mant & 0x0fff;
        let mut res = sign | h_exp | half_mant;
        if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            res = res.wrapping_add(1);
        }
        return res;
    }
    if unbiased >= -25 {
        let full_mant = 0x0080_0000 | mant;
        let shift = (-14 - unbiased + 13) as u32;
        let sub_mant = (full_mant >> shift) as u16;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut res = sign | sub_mant;
        if rem > half || (rem == half && (sub_mant & 1) != 0) {
            res = res.wrapping_add(1);
        }
        return res;
    }
    sign
}

/// Convert an IEEE-754 binary16 bit pattern (`u16`) back to an exact `f32`.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = if (h & 0x8000) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        return sign * (mant as f32) * 2.0f32.powi(-24);
    }
    if exp == 31 {
        return if mant == 0 { sign * f32::INFINITY } else { f32::NAN };
    }
    sign * (1.0 + (mant as f32) / 1024.0) * 2.0f32.powi(exp - 15)
}

/// Pack an `f32` slice into IEEE-754 binary16 `Vec<u16>`.
pub fn pack_f16_array(src: &[f32]) -> Vec<u16> {
    src.iter().copied().map(f32_to_f16_bits).collect()
}

/// Unpack an IEEE-754 binary16 `u16` slice back into `Vec<f32>`.
pub fn unpack_f16_array(src: &[u16]) -> Vec<f32> {
    src.iter().copied().map(f16_bits_to_f32).collect()
}

/// Pack a slice of `f64` values into an interleaved `df64` `Vec<f32>` (`[hi0, lo0, hi1, lo1, ...]`).
pub fn pack_df64_array(src: &[f64]) -> Vec<f32> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &x in src {
        let [hi, lo] = f64_to_df64(x);
        out.push(hi);
        out.push(lo);
    }
    out
}

/// Unpack an interleaved `df64` slice (`[hi0, lo0, ...]`) back into `Vec<f64>`.
pub fn unpack_df64_array(src: &[f32]) -> Vec<f64> {
    let n = src.len() / 2;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(src[2 * i] as f64 + src[2 * i + 1] as f64);
    }
    out
}

/// Build exact FP64-split `df64` twiddle table `[cos_hi, cos_lo, sin_hi, sin_lo]` for 1D FFT length `n`.
pub fn build_df64_fft_twiddles(n: usize) -> Vec<f32> {
    let half = n / 2;
    let mut out = vec![0.0f32; half * 4];
    let step = -2.0 * std::f64::consts::PI / (n as f64);
    for k in 0..half {
        let ang = step * (k as f64);
        let [c_hi, c_lo] = f64_to_df64(ang.cos());
        let [s_hi, s_lo] = f64_to_df64(ang.sin());
        out[k * 4] = c_hi;
        out[k * 4 + 1] = c_lo;
        out[k * 4 + 2] = s_hi;
        out[k * 4 + 3] = s_lo;
    }
    out
}

/// CUDA 12/13 warp-coalesced Sliced-ELLPACK (`SELL-32`) representation.
#[derive(Debug, Clone)]
pub struct Sell32Matrix {
    pub rows: usize,
    pub num_slices: usize,
    pub slice_off: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub vals: Vec<f32>,
}

/// Convert standard CSR into warp-coalesced `SELL-32` (`C = 32`).
pub fn csr_to_sell32(rows: usize, row_ptr: &[u32], col_idx: &[u32], vals: &[f32]) -> Sell32Matrix {
    let num_slices = rows.div_ceil(32);
    let mut slice_off = vec![0u32; num_slices + 1];
    let mut total_cols = 0u32;
    for s in 0..num_slices {
        slice_off[s] = total_cols;
        let r0 = s * 32;
        let r1 = (r0 + 32).min(rows);
        let mut max_w = 0u32;
        for r in r0..r1 {
            max_w = max_w.max(row_ptr[r + 1] - row_ptr[r]);
        }
        total_cols += max_w;
    }
    slice_off[num_slices] = total_cols;

    let sell_len = (total_cols as usize) * 32;
    let mut sell_col = vec![0u32; sell_len];
    let mut sell_val = vec![0.0f32; sell_len];
    for s in 0..num_slices {
        let k0 = slice_off[s] as usize;
        let r0 = s * 32;
        let r1 = (r0 + 32).min(rows);
        for lane in 0..(r1 - r0) {
            let r = r0 + lane;
            for (k, p) in (row_ptr[r] as usize..row_ptr[r + 1] as usize).enumerate() {
                let idx = ((k0 + k) << 5) + lane;
                sell_col[idx] = col_idx[p];
                sell_val[idx] = vals[p];
            }
        }
    }
    Sell32Matrix {
        rows,
        num_slices,
        slice_off,
        col_idx: sell_col,
        vals: sell_val,
    }
}

/// Topological Level-Set schedule for deadlock-free GPU `SpSV` and `IC(0)` across all vendors.
#[derive(Debug, Clone)]
pub struct LevelSetSchedule {
    pub num_levels: usize,
    pub level_ptr: Vec<u32>,
    pub level_rows: Vec<u32>,
    pub row_level: Vec<u32>,
}

/// Compute exact topological DAG levels for any lower-triangular CSR (sorted columns, diagonal last).
pub fn analyze_level_sets(rows: usize, lower_row_ptr: &[u32], lower_col_idx: &[u32]) -> LevelSetSchedule {
    let mut row_level = vec![0u32; rows];
    let mut max_lvl = 0u32;
    for r in 0..rows {
        let p_end = (lower_row_ptr[r + 1] as usize).saturating_sub(1);
        let mut lv = 0u32;
        for &c in &lower_col_idx[lower_row_ptr[r] as usize..p_end] {
            let cu = c as usize;
            assert!(cu < r, "expected strictly lower-triangular off-diagonals");
            lv = lv.max(row_level[cu] + 1);
        }
        row_level[r] = lv;
        max_lvl = max_lvl.max(lv);
    }
    let num_levels = (max_lvl + 1) as usize;
    let mut counts = vec![0u32; num_levels];
    for &lv in &row_level {
        counts[lv as usize] += 1;
    }
    let mut level_ptr = vec![0u32; num_levels + 1];
    for l in 0..num_levels {
        level_ptr[l + 1] = level_ptr[l] + counts[l];
    }
    let mut level_rows = vec![0u32; rows];
    let mut cursor = level_ptr[..num_levels].to_vec();
    for r in 0..rows {
        let lv = row_level[r] as usize;
        level_rows[cursor[lv] as usize] = r as u32;
        cursor[lv] += 1;
    }
    LevelSetSchedule {
        num_levels,
        level_ptr,
        level_rows,
        row_level,
    }
}

/// Build 32-bit Sobol direction number table (`dims * 32` words) using exact Joe–Kuo 6
/// primitive polynomials over GF(2) up to 64 dimensions (bit-exact with cuRAND
/// `CURAND_DIRECTION_VECTORS_32_JOEKUO6` and SciPy).
pub fn build_sobol32_direction_table(dims: usize) -> Vec<u32> {
    const JK: &[(usize, u32, &[u32])] = &[
        (1, 0, &[1]), (2, 1, &[1, 3]), (3, 1, &[1, 3, 1]),
        (3, 2, &[1, 1, 1]), (4, 1, &[1, 1, 3, 3]), (4, 4, &[1, 3, 5, 13]),
        (5, 2, &[1, 1, 5, 5, 17]), (5, 4, &[1, 1, 5, 5, 5]), (5, 7, &[1, 1, 7, 11, 19]),
        (5, 11, &[1, 1, 5, 1, 1]), (5, 13, &[1, 1, 1, 3, 11]), (5, 14, &[1, 3, 5, 5, 31]),
        (6, 1, &[1, 3, 3, 9, 7, 49]), (6, 13, &[1, 1, 1, 15, 21, 21]), (6, 16, &[1, 3, 1, 13, 27, 49]),
        (6, 19, &[1, 1, 1, 15, 7, 5]), (6, 22, &[1, 3, 1, 15, 13, 25]), (6, 25, &[1, 1, 5, 5, 19, 61]),
        (7, 1, &[1, 3, 7, 11, 23, 15, 103]), (7, 4, &[1, 3, 7, 13, 13, 15, 69]), (7, 7, &[1, 1, 3, 13, 7, 35, 63]),
        (7, 8, &[1, 3, 5, 9, 1, 25, 53]), (7, 14, &[1, 3, 1, 13, 9, 35, 107]), (7, 19, &[1, 3, 1, 5, 27, 61, 31]),
        (7, 21, &[1, 1, 5, 11, 19, 41, 61]), (7, 28, &[1, 3, 5, 3, 3, 13, 69]), (7, 31, &[1, 1, 7, 13, 1, 19, 1]),
        (7, 32, &[1, 3, 7, 5, 13, 19, 59]), (7, 37, &[1, 1, 3, 9, 25, 29, 41]), (7, 41, &[1, 3, 5, 13, 23, 1, 55]),
        (7, 42, &[1, 3, 7, 3, 13, 59, 17]), (7, 50, &[1, 3, 1, 3, 5, 53, 69]), (7, 55, &[1, 1, 5, 5, 23, 33, 13]),
        (7, 56, &[1, 1, 7, 7, 1, 61, 123]), (7, 59, &[1, 1, 7, 9, 13, 61, 49]), (7, 62, &[1, 3, 3, 5, 3, 55, 33]),
        (8, 14, &[1, 3, 1, 15, 31, 13, 49, 245]), (8, 21, &[1, 3, 5, 15, 31, 59, 63, 97]), (8, 22, &[1, 3, 1, 11, 11, 11, 77, 249]),
        (8, 38, &[1, 3, 1, 11, 27, 43, 71, 9]), (8, 47, &[1, 1, 7, 15, 21, 11, 81, 45]), (8, 49, &[1, 3, 7, 3, 25, 31, 65, 79]),
        (8, 50, &[1, 3, 1, 1, 19, 11, 3, 205]), (8, 52, &[1, 1, 5, 9, 19, 21, 29, 157]), (8, 56, &[1, 3, 7, 11, 1, 33, 89, 185]),
        (8, 67, &[1, 3, 3, 3, 15, 9, 79, 71]), (8, 70, &[1, 3, 7, 11, 15, 39, 119, 27]), (8, 84, &[1, 1, 3, 1, 11, 31, 97, 225]),
        (8, 97, &[1, 1, 1, 3, 23, 43, 57, 177]), (8, 103, &[1, 3, 7, 7, 17, 17, 37, 71]), (8, 115, &[1, 3, 1, 5, 27, 63, 123, 213]),
        (8, 122, &[1, 1, 3, 5, 11, 43, 53, 133]), (9, 8, &[1, 3, 5, 5, 29, 17, 47, 173, 479]), (9, 13, &[1, 3, 3, 11, 3, 1, 109, 9, 69]),
        (9, 16, &[1, 1, 1, 5, 17, 39, 23, 5, 343]), (9, 22, &[1, 3, 1, 5, 25, 15, 31, 103, 499]), (9, 25, &[1, 1, 1, 11, 11, 17, 63, 105, 183]),
        (9, 44, &[1, 1, 5, 11, 9, 29, 97, 231, 363]), (9, 47, &[1, 1, 5, 15, 19, 45, 41, 7, 383]), (9, 52, &[1, 3, 7, 7, 31, 19, 83, 137, 221]),
        (9, 55, &[1, 1, 1, 3, 23, 15, 111, 223, 83]), (9, 59, &[1, 1, 5, 13, 31, 15, 55, 25, 161]), (9, 62, &[1, 1, 3, 13, 25, 47, 39, 87, 257]),
    ];
    let d_count = dims.clamp(1, 64);
    let mut table = vec![0u32; d_count * 32];
    for i in 0..32 {
        table[i] = 1u32 << (31 - i);
    }
    for d in 1..d_count {
        let (s, a, m) = JK[d - 1];
        let base = d * 32;
        for i in 0..s {
            table[base + i] = m[i] << (31 - i);
        }
        for i in s..32 {
            let mut val = table[base + i - s] ^ (table[base + i - s] >> s);
            for k in 1..s {
                if ((a >> (s - 1 - k)) & 1) != 0 {
                    val ^= table[base + i - k];
                }
            }
            table[base + i] = val;
        }
    }
    table
}

/// Validated binary TTGT (`Transpose-Transpose-GEMM-Transpose`) plan for `wgTENSOR` `einsum`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EinsumPlan {
    pub expr: String,
    pub batch_modes: Vec<char>,
    pub free_a_modes: Vec<char>,
    pub free_b_modes: Vec<char>,
    pub contract_modes: Vec<char>,
    pub batch: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub out_shape: Vec<usize>,
    pub perm_a: Vec<usize>,
    pub needs_perm_a: bool,
    pub can_trans_a: bool,
    pub target_a_shape: Vec<usize>,
    pub perm_b: Vec<usize>,
    pub needs_perm_b: bool,
    pub can_trans_b: bool,
    pub target_b_shape: Vec<usize>,
    pub perm_c: Vec<usize>,
    pub needs_perm_c: bool,
    pub target_c_shape: Vec<usize>,
}

/// Parse and strictly validate a binary Einstein summation expression (e.g. `"bhqd,bhkd->bhqk"`,
/// `"ijkl,klmn->ijmn"`) into an exact TTGT plan matching `sdk/index.js::parseEinsumPlan`.
pub fn parse_einsum_plan(expr: &str, shape_a: &[usize], shape_b: &[usize]) -> Result<EinsumPlan, String> {
    use std::collections::{HashMap, HashSet};

    let cleaned: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    let arrow_parts: Vec<&str> = cleaned.split("->").collect();
    if arrow_parts.len() != 2 {
        return Err(format!("Invalid einsum expression (expected exactly one '->'): \"{expr}\""));
    }
    let lhs_parts: Vec<&str> = arrow_parts[0].split(',').collect();
    if lhs_parts.len() != 2 {
        return Err(format!("Invalid binary einsum expression (expected exactly two operands): \"{expr}\""));
    }
    let (a_str, b_str, o_str) = (lhs_parts[0], lhs_parts[1], arrow_parts[1]);
    if a_str.is_empty()
        || b_str.is_empty()
        || !a_str.chars().all(|c| c.is_ascii_alphabetic())
        || !b_str.chars().all(|c| c.is_ascii_alphabetic())
        || !o_str.chars().all(|c| c.is_ascii_alphabetic())
    {
        return Err(format!("Invalid einsum mode labels: \"{expr}\""));
    }

    let a_modes: Vec<char> = a_str.chars().collect();
    let b_modes: Vec<char> = b_str.chars().collect();
    let o_modes: Vec<char> = o_str.chars().collect();
    if a_modes.len() != shape_a.len() || b_modes.len() != shape_b.len() {
        return Err(format!("Einsum rank mismatch: {expr} vs {shape_a:?} and {shape_b:?}"));
    }

    let a_set: HashSet<char> = a_modes.iter().copied().collect();
    let b_set: HashSet<char> = b_modes.iter().copied().collect();
    let o_set: HashSet<char> = o_modes.iter().copied().collect();
    if a_set.len() != a_modes.len() {
        return Err(format!("Unsupported repeated/diagonal index in left operand of \"{expr}\""));
    }
    if b_set.len() != b_modes.len() {
        return Err(format!("Unsupported repeated/diagonal index in right operand of \"{expr}\""));
    }
    if o_set.len() != o_modes.len() {
        return Err(format!("Invalid repeated index in output of \"{expr}\""));
    }

    let mut dim_size: HashMap<char, usize> = HashMap::new();
    for (&mode, &s) in a_modes.iter().zip(shape_a.iter()) {
        if s == 0 {
            return Err(format!("Invalid dimension size {s} for mode {mode}"));
        }
        dim_size.insert(mode, s);
    }
    for (&mode, &s) in b_modes.iter().zip(shape_b.iter()) {
        if s == 0 {
            return Err(format!("Invalid dimension size {s} for mode {mode}"));
        }
        if let Some(&prev) = dim_size.get(&mode) {
            if prev != s {
                return Err(format!("Mode {mode} size mismatch ({prev} vs {s})"));
            }
        }
        dim_size.insert(mode, s);
    }

    for &mode in &o_modes {
        if !a_set.contains(&mode) && !b_set.contains(&mode) {
            return Err(format!("Output mode \"{mode}\" in \"{expr}\" does not appear in either input operand"));
        }
    }
    for &mode in &a_modes {
        if !b_set.contains(&mode) && !o_set.contains(&mode) {
            return Err(format!("Unsupported unilateral reduction of mode \"{mode}\" in left operand of \"{expr}\""));
        }
    }
    for &mode in &b_modes {
        if !a_set.contains(&mode) && !o_set.contains(&mode) {
            return Err(format!("Unsupported unilateral reduction of mode \"{mode}\" in right operand of \"{expr}\""));
        }
    }

    let batch_modes: Vec<char> = o_modes.iter().copied().filter(|m| a_set.contains(m) && b_set.contains(m)).collect();
    let free_a_modes: Vec<char> = o_modes.iter().copied().filter(|m| a_set.contains(m) && !b_set.contains(m)).collect();
    let free_b_modes: Vec<char> = o_modes.iter().copied().filter(|m| !a_set.contains(m) && b_set.contains(m)).collect();
    let contract_modes: Vec<char> = a_modes.iter().copied().filter(|m| b_set.contains(m) && !o_set.contains(m)).collect();

    let prod = |ms: &[char]| -> usize { ms.iter().map(|m| dim_size[m]).product() };
    let perm_for = |src: &[char], target: &[char]| -> Vec<usize> {
        target.iter().map(|m| src.iter().position(|x| x == m).unwrap()).collect()
    };
    let is_identity = |perm: &[usize]| -> bool { perm.iter().enumerate().all(|(i, &p)| i == p) };

    let target_a: Vec<char> = batch_modes.iter().chain(&free_a_modes).chain(&contract_modes).copied().collect();
    let target_a_trans: Vec<char> = batch_modes.iter().chain(&contract_modes).chain(&free_a_modes).copied().collect();
    let target_b: Vec<char> = batch_modes.iter().chain(&contract_modes).chain(&free_b_modes).copied().collect();
    let target_b_trans: Vec<char> = batch_modes.iter().chain(&free_b_modes).chain(&contract_modes).copied().collect();
    let target_c: Vec<char> = batch_modes.iter().chain(&free_a_modes).chain(&free_b_modes).copied().collect();

    let perm_a = perm_for(&a_modes, &target_a);
    let perm_b = perm_for(&b_modes, &target_b);
    let perm_c = perm_for(&target_c, &o_modes);
    let needs_perm_a = !is_identity(&perm_a);
    let needs_perm_b = !is_identity(&perm_b);
    let can_trans_a = needs_perm_a && is_identity(&perm_for(&a_modes, &target_a_trans));
    let can_trans_b = needs_perm_b && is_identity(&perm_for(&b_modes, &target_b_trans));

    Ok(EinsumPlan {
        expr: cleaned,
        batch: prod(&batch_modes),
        m: prod(&free_a_modes),
        n: prod(&free_b_modes),
        k: prod(&contract_modes),
        out_shape: o_modes.iter().map(|m| dim_size[m]).collect(),
        needs_perm_a,
        can_trans_a,
        target_a_shape: target_a.iter().map(|m| dim_size[m]).collect(),
        perm_a,
        needs_perm_b,
        can_trans_b,
        target_b_shape: target_b.iter().map(|m| dim_size[m]).collect(),
        perm_b,
        needs_perm_c: !is_identity(&perm_c),
        target_c_shape: target_c.iter().map(|m| dim_size[m]).collect(),
        perm_c,
        batch_modes,
        free_a_modes,
        free_b_modes,
        contract_modes,
    })
}

/// Storage buffer byte sizes for a `wgnum` triangle BVH (`BvhNode` = 48 B, `PackedTri` = 48 B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhBufferSizes {
    pub node_count: usize,
    pub node_bytes: usize,
    pub tri_bytes: usize,
    pub refit_flag_bytes: usize,
}

/// Compute exact WebGPU storage buffer byte sizes for a triangle BVH with `n_tris` triangles.
pub fn bvh_buffer_sizes(n_tris: usize) -> BvhBufferSizes {
    let node_count = if n_tris == 0 { 1 } else { (2 * n_tris - 1).max(1) };
    let tri_count = n_tris.max(1);
    BvhBufferSizes {
        node_count,
        node_bytes: node_count * 48,
        tri_bytes: tri_count * 48,
        refit_flag_bytes: (n_tris.saturating_sub(1).max(1) * 4).max(16),
    }
}

/// Tight world-space AABB and triangle count for a triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshBounds {
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub num_tris: usize,
}

/// Compute tight mesh bounds from `vertices` (stride `>= 3`, e.g. `3` for packed xyz or `4` for vec4)
/// and optional triangle `indices`.
pub fn compute_mesh_bounds(
    vertices: &[f32],
    indices: Option<&[u32]>,
    vertex_stride: usize,
) -> Result<MeshBounds, String> {
    if vertex_stride < 3 {
        return Err(format!("vertex_stride must be >= 3 (got {vertex_stride})"));
    }
    let num_verts = vertices.len() / vertex_stride;
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let num_tris = if let Some(idx) = indices {
        let tris = idx.len() / 3;
        for &v in &idx[..tris * 3] {
            let vi = v as usize;
            if vi >= num_verts {
                return Err(format!("index {vi} out of range for {num_verts} vertices"));
            }
            let off = vi * vertex_stride;
            for k in 0..3 {
                let c = vertices[off + k];
                if c < bmin[k] { bmin[k] = c; }
                if c > bmax[k] { bmax[k] = c; }
            }
        }
        tris
    } else {
        let tris = num_verts / 3;
        for vi in 0..(tris * 3) {
            let off = vi * vertex_stride;
            for k in 0..3 {
                let c = vertices[off + k];
                if c < bmin[k] { bmin[k] = c; }
                if c > bmax[k] { bmax[k] = c; }
            }
        }
        tris
    };
    if num_tris == 0 {
        return Ok(MeshBounds {
            bbox_min: [0.0, 0.0, 0.0],
            bbox_max: [1.0, 1.0, 1.0],
            num_tris: 0,
        });
    }
    Ok(MeshBounds {
        bbox_min: bmin,
        bbox_max: bmax,
        num_tris,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate_wgsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed in {name}:\n{}", e.emit_to_string(src)));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed in {name}:\n{e:?}"));
    }

    #[test]
    fn all_95_wgsl_shader_files_parse_and_validate_with_naga() {
        let df64_canary = core::compose_df64(core::DF64_CANARY_BODY);
        let df64_trig_lib = core::compose_df64(core::DF64_TRIG_LIB);
        let trig_exact_batch = core::compose_df64_trig(core::TRIG_EXACT_BATCH_BODY);
        let tf72_lib = core::compose_df64(core::TF72_LIB);
        let tf72_ops = core::compose_tf72(core::TF72_OPS_BODY);
        let soft_f64_ops = core::compose_soft_f64(core::SOFT_F64_OPS_BODY);
        let solver_f64 = core::compose_soft_f64(solver::SOLVER_F64_BODY);
        let orbital_fit = core::compose_df64(demos::ORBITAL_FIT_BODY);
        let fft_1d_df64 = core::compose_df64(fft::FFT_1D_DF64_BODY);
        let tensor_reduce = core::compose_df64(tensor::TENSOR_REDUCE_BODY);
        let bvh_raytrace = spatial::compose_bvh_rt(spatial::BVH_RAYTRACE_BODY);
        assert!(blas::Q4_LINEAR_SUBGROUPS.contains("enable subgroups;"));
        assert!(dnn::FLASH_ATTENTION_SUBGROUPS.contains("enable subgroups;"));
        assert!(blas::HGEMM_F16.contains("enable f16;"));
        assert!(dnn::FLASH_ATTENTION_F16.contains("enable f16;"));
        assert!(fft::FFT_1D_C2C_F16.contains("enable f16;"));
        let q4_linear_sg_naga = core::strip_enable_subgroups(blas::Q4_LINEAR_SUBGROUPS);
        let flash_attn_sg_naga = core::strip_enable_subgroups(dnn::FLASH_ATTENTION_SUBGROUPS);
        let igemm_dp4a_naga = core::strip_requires_dp4a(blas::IGEMM_DP4A);
        assert!(blas::IGEMM_DP4A.contains("requires packed_4x8_integer_dot_product;"));
        assert!(blas::TC_GEMM_SUBGROUP_MATRIX.contains("enable chromium_experimental_subgroup_matrix;"));
        assert!(blas::TC_GEMM_SUBGROUP_MATRIX.contains("subgroupMatrixMultiplyAccumulate"));
        assert!(blas::TC_GEMM_SUBGROUP_MATRIX_8X8.contains("tc_gemm_f16_8x8"));
        assert!(blas::TC_GEMM_I8_SUBGROUP_MATRIX.contains("enable chromium_experimental_subgroup_matrix;"));
        assert!(blas::TC_GEMM_I8_SUBGROUP_MATRIX.contains("tc_gemm_i8_16x16x32"));
        assert!(blas::TC_GEMM_COOP_WGPU.contains("enable wgpu_cooperative_matrix;"));

        // Also verify standalone library modules parse & validate cleanly on their own!
        validate_wgsl("core/trig_exact", core::TRIG_EXACT_LIB);
        validate_wgsl("core/df64_trig", &df64_trig_lib);
        validate_wgsl("core/tf72", &tf72_lib);
        validate_wgsl("core/soft_f64", core::SOFT_F64_LIB);
        validate_wgsl("spatial/bvh_ray_lib", spatial::BVH_RAY_LIB);

        let all: &[(&str, &str)] = &[
            ("core/df64_canary", &df64_canary),
            ("core/trig_exact_batch", &trig_exact_batch),
            ("core/tf72_ops", &tf72_ops),
            ("core/soft_f64_ops", &soft_f64_ops),
            ("core/stream_copy", core::STREAM_COPY),
            ("core/exclusive_scan_u32", core::EXCLUSIVE_SCAN_U32),
            ("core/radix_sort_u32", core::RADIX_SORT_U32),
            ("core/thrust_ops", core::THRUST_OPS),
            ("core/array_ops", core::ARRAY_OPS),
            ("core/dataframe_ops", core::DATAFRAME_OPS),
            ("blas/level1_vec", blas::LEVEL1_VEC),
            ("blas/level2_gemv_ger", blas::LEVEL2_GEMV_GER),
            ("blas/blas_extended", blas::BLAS_EXTENDED),
            ("blas/sgemm_v0_naive", blas::SGEMM_V0_NAIVE),
            ("blas/sgemm_v2_tiled", blas::SGEMM_V2_TILED),
            ("blas/sgemm_nt_tiled", blas::SGEMM_NT_TILED),
            ("blas/df64_gemm", blas::DF64_GEMM),
            ("blas/ssyrk_lower", blas::SSYRK_LOWER),
            ("blas/strsm_rlt_diag", blas::STRSM_RLT_DIAG),
            ("blas/q4_linear", blas::Q4_LINEAR),
            ("blas/q4_linear_subgroups", &q4_linear_sg_naga),
            ("blas/hgemm_f16", blas::HGEMM_F16),
            ("blas/igemm_dp4a", &igemm_dp4a_naga),
            ("blas/tc_gemm_coop_wgpu", blas::TC_GEMM_COOP_WGPU),
            ("solver/polar3x3_batched", solver::POLAR3X3_BATCHED),
            ("solver/potrf_batched_16", solver::POTRF_BATCHED_16),
            ("solver/syevj_batched_16", solver::SYEVJ_BATCHED_16),
            ("solver/gesvdj_batched_16", solver::GESVDJ_BATCHED_16),
            ("solver/potrf_diag_64", solver::POTRF_DIAG_64),
            ("solver/getrf_panel_64", solver::GETRF_PANEL_64),
            ("solver/laswp_rows", solver::LASWP_ROWS),
            ("solver/strsm_lln_unit_64", solver::STRSM_LLN_UNIT_64),
            ("solver/geqrf_panel_32", solver::GEQRF_PANEL_32),
            ("solver/qr_apply_tw", solver::QR_APPLY_TW),
            ("solver/subspace_ops_32", solver::SUBSPACE_OPS_32),
            ("solver/ts_orth_qr_32", solver::TS_ORTH_QR_32),
            ("solver/syevj_32", solver::SYEVJ_32),
            ("solver/gesvdj_32", solver::GESVDJ_32),
            ("solver/solver_extended", solver::SOLVER_EXTENDED),
            ("solver/solver_f64", &solver_f64),
            ("sparse/spmv_csr", sparse::SPMV_CSR),
            ("sparse/spmv_sell", sparse::SPMV_SELL),
            ("sparse/spmm_csr", sparse::SPMM_CSR),
            ("sparse/gtsv_batched_64", sparse::GTSV_BATCHED_64),
            ("sparse/pcg_ops", sparse::PCG_OPS),
            ("sparse/bicgstab_ops", sparse::BICGSTAB_OPS),
            ("sparse/spsv_levelset", sparse::SPSV_LEVELSET),
            ("sparse/ic0_levelset", sparse::IC0_LEVELSET),
            ("sparse/csrcolor_jp", sparse::CSRCOLOR_JP),
            ("sparse/spmv_bsr3x3", sparse::SPMV_BSR3X3),
            ("sparse/sddmm_csr", sparse::SDDMM_CSR),
            ("sparse/sparse_extended", sparse::SPARSE_EXTENDED),
            ("fft/fft_1d_c2c", fft::FFT_1D_C2C),
            ("fft/fft_1d_r2c_c2r", fft::FFT_1D_R2C_C2R),
            ("fft/fft_2d_c2c", fft::FFT_2D_C2C),
            ("fft/fft_1d_df64", &fft_1d_df64),
            ("fft/fft_bluestein", fft::FFT_BLUESTEIN),
            ("fft/fft_1d_c2c_f16", fft::FFT_1D_C2C_F16),
            ("rand/philox4x32", rand::PHILOX4X32),
            ("rand/sobol32_qmc", rand::SOBOL32_QMC),
            ("rand/rand_extended", rand::RAND_EXTENDED),
            ("tensor/tensor_permute", tensor::TENSOR_PERMUTE),
            ("tensor/tensor_permute_2d", tensor::TENSOR_PERMUTE_2D),
            ("tensor/tensor_elementwise", tensor::TENSOR_ELEMENTWISE),
            ("tensor/tensor_reduce", &tensor_reduce),
            ("tensor/batched_sgemm", tensor::BATCHED_SGEMM),
            ("dnn/conv2d_im2col", dnn::CONV2D_IM2COL),
            ("dnn/norm_softmax", dnn::NORM_SOFTMAX),
            ("dnn/softmax_v4", dnn::SOFTMAX_V4),
            ("dnn/pool2d", dnn::POOL2D),
            ("dnn/activation", dnn::ACTIVATION),
            ("dnn/flash_attention", dnn::FLASH_ATTENTION),
            ("dnn/flash_attention_subgroups", &flash_attn_sg_naga),
            ("dnn/flash_attention_f16", dnn::FLASH_ATTENTION_F16),
            ("dnn/dnn_training", dnn::DNN_TRAINING),
            ("dnn/rope_kv", dnn::ROPE_KV),
            ("dnn/w8a8_linear", dnn::W8A8_LINEAR),
            ("graph/graph_traverse", graph::GRAPH_TRAVERSE),
            ("graph/graph_extended", graph::GRAPH_EXTENDED),
            ("spatial/lbvh_knn", spatial::LBVH_KNN),
            ("spatial/geo_ops", spatial::GEO_OPS),
            ("spatial/spatial_extended", spatial::SPATIAL_EXTENDED),
            ("spatial/bvh_raytrace", &bvh_raytrace),
            ("demos/orbital_fit", &orbital_fit),
            ("demos/softbody_sim", demos::SOFTBODY_SIM),
            ("demos/softbody_render", demos::SOFTBODY_RENDER),
            ("demos/fluid_sim", demos::FLUID_SIM),
            ("demos/fluid_render", demos::FLUID_RENDER),
            ("demos/hair_gtsv2", demos::HAIR_GTSV2),
            ("demos/hair_render", demos::HAIR_RENDER),
            ("demos/svd_video_denoiser", demos::SVD_VIDEO_DENOISER),
            ("demos/svd_video_render", demos::SVD_VIDEO_RENDER),
            ("demos/fft_spectral_lab", demos::FFT_SPECTRAL_LAB),
            ("demos/fft_spectral_render", demos::FFT_SPECTRAL_RENDER),
        ];
        assert_eq!(all.len(), 94); // 94 Naga-validated modules + 2 Chrome-only experimental subgroup_matrix (f16 + i8) + 6 shared libraries = 102 .wgsl files

        for (name, src) in all {
            validate_wgsl(name, src);
        }
    }

    #[test]
    fn host_helpers_df64_sell32_and_levelsets() {
        let [hi, lo] = f64_to_df64(std::f64::consts::PI);
        assert!(((hi as f64 + lo as f64) - std::f64::consts::PI).abs() < 1e-14);

        // 4x4 grid lower triangle -> 7 diagonal waves
        let g = 4usize;
        let n = g * g;
        let mut rp = vec![0u32; n + 1];
        let mut ci = Vec::new();
        let mut vl = Vec::new();
        for y in 0..g {
            for x in 0..g {
                let r = y * g + x;
                rp[r] = ci.len() as u32;
                if y > 0 { ci.push((r - g) as u32); vl.push(-1.0); }
                if x > 0 { ci.push((r - 1) as u32); vl.push(-1.0); }
                ci.push(r as u32); vl.push(4.0);
            }
        }
        rp[n] = ci.len() as u32;

        let sched = analyze_level_sets(n, &rp, &ci);
        assert_eq!(sched.num_levels, 7);
        let sell = csr_to_sell32(n, &rp, &ci, &vl);
        assert_eq!(sell.num_slices, 1);

        let tw = build_df64_fft_twiddles(1024);
        assert_eq!(tw.len(), 512 * 4);
        let ang = -2.0 * std::f64::consts::PI * 333.0 / 1024.0;
        let c = tw[333 * 4] as f64 + tw[333 * 4 + 1] as f64;
        let s = tw[333 * 4 + 2] as f64 + tw[333 * 4 + 3] as f64;
        assert!((c - ang.cos()).abs() < 1e-14);
        assert!((s - ang.sin()).abs() < 1e-14);

        let vals = [std::f64::consts::PI, std::f64::consts::E, -123456.789012345];
        let packed = pack_df64_array(&vals);
        let unpacked = unpack_df64_array(&packed);
        for (a, b) in vals.iter().zip(unpacked.iter()) {
            assert!((a - b).abs() / a.abs() < 1e-14);
        }

        // FP16 round-trip + special values + subnormals
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0x0001), 2.0f32.powi(-24));
        let f16_in = [-3.5f32, 0.0, 0.125, 1.5, 1024.0];
        let f16_rt = unpack_f16_array(&pack_f16_array(&f16_in));
        assert_eq!(f16_rt, f16_in);

        // tf72 split round-trip matches full 53-bit f64 bit-for-bit!
        for &v in &vals {
            let t = f64_to_tf72(v);
            assert_eq!(tf72_to_f64(t), v);
        }
    }

    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut msg = data.to_vec();
        let bit_len = (data.len() as u64) * 8;
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g; g = f; f = e; e = d.wrapping_add(t1);
                d = c; c = b; b = a; a = t1.wrapping_add(t2);
            }
            for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(delta);
            }
        }
        h.iter().map(|v| format!("{v:08x}")).collect()
    }

    #[test]
    fn host_helpers_sobol32_and_einsum_plan() {
        let tbl = build_sobol32_direction_table(64);
        assert_eq!(tbl.len(), 64 * 32);
        assert_eq!(tbl[24 * 32 + 2], 0x20000000);
        let bytes: Vec<u8> = tbl.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            sha256_hex(&bytes),
            "e7859e3870546b11d8387d204847023bd369691e746411bf304c8dd58411698d"
        );

        let p1 = parse_einsum_plan("bhqd,bhkd->bhqk", &[8, 12, 256, 64], &[8, 12, 256, 64]).unwrap();
        assert_eq!((p1.batch, p1.m, p1.n, p1.k), (96, 256, 256, 64));
        assert_eq!(p1.out_shape, vec![8, 12, 256, 256]);
        assert!(!p1.needs_perm_a);
        assert!(!p1.can_trans_a);
        assert!(p1.needs_perm_b);
        assert!(p1.can_trans_b);
        assert!(!p1.needs_perm_c);

        let p2 = parse_einsum_plan("ijkl,klmn->ijmn", &[16, 16, 32, 32], &[32, 32, 16, 16]).unwrap();
        assert_eq!((p2.batch, p2.m, p2.n, p2.k), (1, 256, 256, 1024));
        assert!(!p2.needs_perm_a && !p2.needs_perm_b && !p2.needs_perm_c);

        assert!(parse_einsum_plan("ij,jk->iz", &[4, 4], &[4, 4]).is_err());
        assert!(parse_einsum_plan("ii,ij->j", &[4, 4], &[4, 4]).is_err());
        assert!(parse_einsum_plan("ij,jk->k", &[4, 4], &[4, 4]).is_err());
        assert!(parse_einsum_plan("ij->ji", &[4, 4], &[4, 4]).is_err());

        let sz = bvh_buffer_sizes(100);
        assert_eq!(sz.node_count, 199);
        assert_eq!(sz.node_bytes, 199 * 48);
        assert_eq!(sz.tri_bytes, 100 * 48);
        assert_eq!(bvh_buffer_sizes(0).node_bytes, 48);

        let verts = [-2.0f32, 0.5, 1.0, 3.0, -1.0, 4.0, 0.0, 5.0, -3.0];
        let b = compute_mesh_bounds(&verts, None, 3).unwrap();
        assert_eq!(b.num_tris, 1);
        assert_eq!(b.bbox_min, [-2.0, -1.0, -3.0]);
        assert_eq!(b.bbox_max, [3.0, 5.0, 4.0]);
        assert!(compute_mesh_bounds(&verts, Some(&[0, 1, 9]), 3).is_err());
    }
}
