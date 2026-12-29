enable f16;
// ============================================================================
// wgBLAS — Mixed-Precision FP16 (shader-f16) HGEMM & f32<->f16 Cast Kernels
// ============================================================================
// Optional feature-gated module (`device.features.has("shader-f16")`).
//   1. `cast_f32_to_f16` / `cast_f16_to_f32` — 2D-grid-safe VRAM type conversion
//   2. `hgemm_nn_f16` — BM=128, BN=128, BK=32 tiled HGEMM with FP32 accumulation
//      (2x K-tile depth in the exact same 16 KiB SMEM, half the barriers & half
//      the global VRAM bandwidth of FP32 `sgemm_v2_tiled`!)
//   3. `hgemm_general_f16` — arbitrary M, N, K + transA/transB + alpha/beta
//      with FP32 accumulation (handles non-multiple-of-4 irregular shapes).
// ============================================================================

struct HgemmParams {
  M: u32,
  N: u32,
  K: u32,
  ldA: u32,
  ldB: u32,
  ldC: u32,
  offA: u32,
  offB: u32,
  offC: u32,
  alpha: f32,
  beta: f32,
  flags: u32, // general path: bit0=transA, bit1=transB
}

@group(0) @binding(0) var<uniform> params: HgemmParams;
@group(0) @binding(1) var<storage, read> A_v4: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> B_v4: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read_write> C_v4: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> A_s: array<f16>;
@group(0) @binding(5) var<storage, read> B_s: array<f16>;
@group(0) @binding(6) var<storage, read_write> C_s: array<f16>;
@group(0) @binding(7) var<storage, read> in_f32: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_f32: array<f32>;

// Exact 16,384 B (16 KiB) workgroup storage for BM=128, BN=128, BK=32!
var<workgroup> As_h: array<f16, 4096>;       // 32 * 128 f16 = 8,192 B
var<workgroup> Bs_h: array<vec4<f16>, 1024>; // 32 * 32 vec4<f16> = 8,192 B

@compute @workgroup_size(256)
fn cast_f32_to_f16(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= params.M) { return; }
  C_s[i] = f16(in_f32[i]);
}

@compute @workgroup_size(256)
fn cast_f16_to_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= params.M) { return; }
  out_f32[i] = f32(A_s[i]);
}

// High-Performance Mixed-Precision HGEMM (NN): f16 A/B/C with f32 accumulators.
// Requires N, K, ldA, ldB, ldC, offA, offB, offC multiples of 4.
@compute @workgroup_size(16, 16)
fn hgemm_nn_f16(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(num_workgroups) num_wg: vec3<u32>,
) {
  // Exact bijection L2 swizzle: 8-row vertical bands reuse B tiles in L2
  let group_h = 8u;
  let band = wg_id.y / group_h;
  let band_y0 = band * group_h;
  let band_h = min(group_h, num_wg.y - band_y0);
  let lin = (wg_id.y - band_y0) * num_wg.x + wg_id.x;
  let tile_x = lin / band_h;
  let tile_y = band_y0 + (lin % band_h);

  let row0 = tile_y * 128u;
  let col0 = tile_x * 128u;
  let col0_4 = col0 >> 2u;

  let tx = lid.x;
  let ty = lid.y;
  let tid = ty * 16u + tx;

  let M = params.M;
  let N4 = params.N >> 2u;
  let K = params.K;
  let K4 = K >> 2u;
  let ldA4 = params.ldA >> 2u;
  let ldB4 = params.ldB >> 2u;
  let ldC4 = params.ldC >> 2u;
  let offA4 = params.offA >> 2u;
  let offB4 = params.offB >> 2u;
  let offC4 = params.offC >> 2u;

  // 8x8 thread micro-tile in full f32 precision (prevents FP16 K-accumulation overflow!)
  var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
  var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
  var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
  var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);
  var c40 = vec4<f32>(0.0); var c41 = vec4<f32>(0.0);
  var c50 = vec4<f32>(0.0); var c51 = vec4<f32>(0.0);
  var c60 = vec4<f32>(0.0); var c61 = vec4<f32>(0.0);
  var c70 = vec4<f32>(0.0); var c71 = vec4<f32>(0.0);

  let a_row_base = tid >> 3u; // 0..31
  let a_k4 = tid & 7u;        // 0..7
  let a_k = a_k4 << 2u;       // 0, 4, ..., 28

  let b_k_base = tid >> 5u;   // 0..7
  let b_col4 = tid & 31u;     // 0..31
  let g_b_col4 = col0_4 + b_col4;

  let r_lo = ty * 4u;
  let r_hi = r_lo + 64u;
  let z4h = vec4<f16>(0.0h);

  for (var k0 = 0u; k0 < K; k0 = k0 + 32u) {
    let k0_4 = k0 >> 2u;
    let g_ak4 = k0_4 + a_k4;

    // Cooperative load of A (128x32 f16 -> transposed As_h[k * 128 + r])
    for (var p = 0u; p < 4u; p = p + 1u) {
      let r = a_row_base + p * 32u;
      let gr = row0 + r;
      var av = z4h;
      if (gr < M && g_ak4 < K4) {
        av = A_v4[offA4 + gr * ldA4 + g_ak4];
      }
      As_h[(a_k + 0u) * 128u + r] = av.x;
      As_h[(a_k + 1u) * 128u + r] = av.y;
      As_h[(a_k + 2u) * 128u + r] = av.z;
      As_h[(a_k + 3u) * 128u + r] = av.w;
    }

    // Cooperative load of B (32x128 f16 -> Bs_h[k * 32 + col4])
    for (var p = 0u; p < 4u; p = p + 1u) {
      let k = b_k_base + p * 8u;
      let gk = k0 + k;
      var bv = z4h;
      if (gk < K && g_b_col4 < N4) {
        bv = B_v4[offB4 + gk * ldB4 + g_b_col4];
      }
      Bs_h[k * 32u + b_col4] = bv;
    }

    workgroupBarrier();

    for (var k = 0u; k < 32u; k = k + 1u) {
      let a_off = k * 128u;
      let b_off = k * 32u;
      let b0 = vec4<f32>(Bs_h[b_off + tx]);
      let b1 = vec4<f32>(Bs_h[b_off + tx + 16u]);

      let av_lo = vec4<f32>(vec4<f16>(
        As_h[a_off + r_lo + 0u], As_h[a_off + r_lo + 1u],
        As_h[a_off + r_lo + 2u], As_h[a_off + r_lo + 3u],
      ));
      let av_hi = vec4<f32>(vec4<f16>(
        As_h[a_off + r_hi + 0u], As_h[a_off + r_hi + 1u],
        As_h[a_off + r_hi + 2u], As_h[a_off + r_hi + 3u],
      ));

      c00 = fma(vec4<f32>(av_lo.x), b0, c00); c01 = fma(vec4<f32>(av_lo.x), b1, c01);
      c10 = fma(vec4<f32>(av_lo.y), b0, c10); c11 = fma(vec4<f32>(av_lo.y), b1, c11);
      c20 = fma(vec4<f32>(av_lo.z), b0, c20); c21 = fma(vec4<f32>(av_lo.z), b1, c21);
      c30 = fma(vec4<f32>(av_lo.w), b0, c30); c31 = fma(vec4<f32>(av_lo.w), b1, c31);
      c40 = fma(vec4<f32>(av_hi.x), b0, c40); c41 = fma(vec4<f32>(av_hi.x), b1, c41);
      c50 = fma(vec4<f32>(av_hi.y), b0, c50); c51 = fma(vec4<f32>(av_hi.y), b1, c51);
      c60 = fma(vec4<f32>(av_hi.z), b0, c60); c61 = fma(vec4<f32>(av_hi.z), b1, c61);
      c70 = fma(vec4<f32>(av_hi.w), b0, c70); c71 = fma(vec4<f32>(av_hi.w), b1, c71);
    }

    workgroupBarrier();
  }

  let alpha = params.alpha;
  let beta = params.beta;
  let c_col0 = col0_4 + tx;
  let c_col1 = c_col0 + 16u;

  var rows = array<u32, 8>(
    row0 + r_lo + 0u, row0 + r_lo + 1u, row0 + r_lo + 2u, row0 + r_lo + 3u,
    row0 + r_hi + 0u, row0 + r_hi + 1u, row0 + r_hi + 2u, row0 + r_hi + 3u,
  );
  var v0 = array<vec4<f32>, 8>(c00, c10, c20, c30, c40, c50, c60, c70);
  var v1 = array<vec4<f32>, 8>(c01, c11, c21, c31, c41, c51, c61, c71);

  for (var i = 0u; i < 8u; i = i + 1u) {
    let gr = rows[i];
    if (gr < M) {
      let base = offC4 + gr * ldC4;
      if (c_col0 < N4) {
        var out0 = alpha * v0[i];
        if (beta != 0.0) { out0 = out0 + beta * vec4<f32>(C_v4[base + c_col0]); }
        C_v4[base + c_col0] = vec4<f16>(out0);
      }
      if (c_col1 < N4) {
        var out1 = alpha * v1[i];
        if (beta != 0.0) { out1 = out1 + beta * vec4<f32>(C_v4[base + c_col1]); }
        C_v4[base + c_col1] = vec4<f16>(out1);
      }
    }
  }
}

// General arbitrary-dimension Mixed-Precision HGEMM (supports any M, N, K, transA, transB)
@compute @workgroup_size(16, 16)
fn hgemm_general_f16(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
) {
  let M = params.M;
  let N = params.N;
  let K = params.K;
  let row = wg_id.y * 16u + lid.y;
  let col = wg_id.x * 16u + lid.x;
  let tid = lid.y * 16u + lid.x;
  let transA = (params.flags & 1u) != 0u;
  let transB = (params.flags & 2u) != 0u;

  var acc: f32 = 0.0;
  let tiles = (K + 15u) >> 4u;
  for (var t = 0u; t < tiles; t = t + 1u) {
    let ka = t * 16u + lid.x;
    var av: f16 = 0.0h;
    if (row < M && ka < K) {
      let idx = select(params.offA + row * params.ldA + ka, params.offA + ka * params.ldA + row, transA);
      av = A_s[idx];
    }
    As_h[tid] = av;

    let kb = t * 16u + lid.y;
    var bv: f16 = 0.0h;
    if (kb < K && col < N) {
      let idx = select(params.offB + kb * params.ldB + col, params.offB + col * params.ldB + kb, transB);
      bv = B_s[idx];
    }
    As_h[256u + tid] = bv;
    workgroupBarrier();

    if (row < M && col < N) {
      for (var k = 0u; k < 16u; k = k + 1u) {
        acc = fma(f32(As_h[lid.y * 16u + k]), f32(As_h[256u + k * 16u + lid.x]), acc);
      }
    }
    workgroupBarrier();
  }

  if (row < M && col < N) {
    let idx = params.offC + row * params.ldC + col;
    var res = params.alpha * acc;
    if (params.beta != 0.0) {
      res = res + params.beta * f32(C_s[idx]);
    }
    C_s[idx] = f16(res);
  }
}
