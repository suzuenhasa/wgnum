enable chromium_experimental_subgroup_matrix;
enable subgroups;
enable f16;
// ============================================================================
// wgBLAS — Hardware FP16 Tensor Core GEMM 16x16x16 (`chromium_experimental_subgroup_matrix`)
// ============================================================================
// Dedicated 16x16x16 module (separate from 8x8 so Dawn validates only the
// device-supported subgroup_matrix configuration on NVIDIA/AMD/Intel GPUs!):
//   - High-throughput double-buffered `128x128x32` 8-warp L2-CTA-swizzled
//     `16x16x16` Tensor Core GEMM (`f16*f16->f32`, 16-byte aligned
//     bank-conflict-free SMEM stride for hardware `LDMATRIX`, 45 KiB <= 48 KiB!).
//
// Supports arbitrary (M, N, K), alpha/beta epilogue, and plane offsets (`offA`/`offB`/`offC`)
// so it accelerates BOTH `HGEMM` AND FP16 Tensor-Core Ozaki Emulated FP64 (`DGEMM`)!
// ============================================================================

struct TcGemmParams {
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
  flags: u32,
}

@group(0) @binding(0) var<uniform> p: TcGemmParams;
@group(0) @binding(1) var<storage, read> A: array<f16>;
@group(0) @binding(2) var<storage, read> B: array<f16>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Workgroup storage for 16x16x16 (BM=128, BN=128, BK=32, double-buffered = 45 KiB)
// Strides: A = 40 f16 (80 bytes = 16B aligned, 0 pow2 conflict), B = 136 f16 (272 bytes)
var<workgroup> As128: array<f16, 10240>; // 2 stages x (128 x 40 f16) = 20 KiB
var<workgroup> Bs128: array<f16, 8704>;  // 2 stages x (32 x 136 f16) = 17 KiB
var<workgroup> Cs128: array<f32, 2048>;  // 8 warps x 16x16 f32 staging = 8 KiB

fn store_staged_128_16x16(sgIdx: u32, lane: u32, gRowBase: u32, gColBase: u32) {
  let base = sgIdx * 256u;
  for (var s: u32 = 0u; s < 8u; s = s + 1u) {
    let idx = lane + s * 32u;
    let gr = gRowBase + (idx >> 4u);
    let gc = gColBase + (idx & 15u);
    if (gr < p.M && gc < p.N) {
      let cOff = p.offC + gr * p.ldC + gc;
      let val = p.alpha * Cs128[base + idx];
      if (p.beta != 0.0) {
        C[cOff] = val + p.beta * C[cOff];
      } else {
        C[cOff] = val;
      }
    }
  }
}

// 16x16x16 Double-Buffered Tensor Core GEMM (BM=128, BN=128, BK=32, 8 warps, L2 CTA swizzle!)
@compute @workgroup_size(256, 1, 1)
fn tc_gemm_f16_16x16(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) lane: u32,
) {
  let tid = lid.x;
  let numX = (p.N + 127u) >> 7u;
  let numY = (p.M + 127u) >> 7u;

  // Exact bijective 8-wide M-strip L2 CTA swizzle
  let flat = wid.y * numX + wid.x;
  let strip = min(8u, numY);
  let grpTiles = strip * numX;
  let grp = flat / grpTiles;
  let rem = flat - grp * grpTiles;
  let grpStartY = grp * strip;
  let grpH = min(strip, numY - grpStartY);
  let rowBase = (grpStartY + (rem % grpH)) * 128u;
  let colBase = (rem / grpH) * 128u;

  let sgIdx = sg_id & 7u;
  let sgRow = (sgIdx >> 1u) * 32u; // 4 warp rows x 32 = 128
  let sgCol = (sgIdx & 1u) * 64u;  // 2 warp cols x 64 = 128

  var c00 = subgroup_matrix_result<f32, 16, 16>();
  var c01 = subgroup_matrix_result<f32, 16, 16>();
  var c02 = subgroup_matrix_result<f32, 16, 16>();
  var c03 = subgroup_matrix_result<f32, 16, 16>();
  var c10 = subgroup_matrix_result<f32, 16, 16>();
  var c11 = subgroup_matrix_result<f32, 16, 16>();
  var c12 = subgroup_matrix_result<f32, 16, 16>();
  var c13 = subgroup_matrix_result<f32, 16, 16>();

  // 256 threads load 128x32 = 4096 f16 for A (16 elems/thread) and 32x128 = 4096 f16 for B (16 elems/thread)
  let aCol = tid & 31u;
  let aRow0 = tid >> 5u;  // 0..7
  let bCol = tid & 127u;
  let bRow0 = tid >> 7u;  // 0..1
  let gColB = colBase + bCol;
  let bColOk = gColB < p.N;

  let numTiles = (p.K + 31u) >> 5u;
  if (numTiles > 0u) {
    let aKOk0 = aCol < p.K;
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let m = aRow0 + (s << 3u);
      let gRow = rowBase + m;
      var v: f16 = 0.0h;
      if (gRow < p.M && aKOk0) { v = A[p.offA + gRow * p.ldA + aCol]; }
      As128[m * 40u + aCol] = v;
    }
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let k = bRow0 + (s << 1u);
      var v: f16 = 0.0h;
      if (k < p.K && bColOk) { v = B[p.offB + k * p.ldB + gColB]; }
      Bs128[k * 136u + bCol] = v;
    }
  }
  workgroupBarrier();

  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let cur = t & 1u;
    let nxt = 1u - cur;
    let aCur = cur * 5120u;
    let bCur = cur * 4352u;
    let aNxt = nxt * 5120u;
    let bNxt = nxt * 4352u;

    var rA: array<f16, 16>;
    var rB: array<f16, 16>;
    let hasNext = (t + 1u) < numTiles;
    if (hasNext) {
      let kBase = (t + 1u) << 5u;
      let gkA = kBase + aCol;
      let aKOk = gkA < p.K;
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let m = aRow0 + (s << 3u);
        let gRow = rowBase + m;
        var v: f16 = 0.0h;
        if (gRow < p.M && aKOk) { v = A[p.offA + gRow * p.ldA + gkA]; }
        rA[s] = v;
      }
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let k = bRow0 + (s << 1u);
        let gkB = kBase + k;
        var v: f16 = 0.0h;
        if (gkB < p.K && bColOk) { v = B[p.offB + gkB * p.ldB + gColB]; }
        rB[s] = v;
      }
    }

    for (var kw: u32 = 0u; kw < 2u; kw = kw + 1u) {
      let ks = kw * 16u;
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As128, aCur + (sgRow + 0u) * 40u + ks, false, 40u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As128, aCur + (sgRow + 16u) * 40u + ks, false, 40u);
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs128, bCur + ks * 136u + sgCol + 0u, false, 136u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs128, bCur + ks * 136u + sgCol + 16u, false, 136u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs128, bCur + ks * 136u + sgCol + 32u, false, 136u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs128, bCur + ks * 136u + sgCol + 48u, false, 136u);
      c00 = subgroupMatrixMultiplyAccumulate(a0, b0, c00);
      c01 = subgroupMatrixMultiplyAccumulate(a0, b1, c01);
      c02 = subgroupMatrixMultiplyAccumulate(a0, b2, c02);
      c03 = subgroupMatrixMultiplyAccumulate(a0, b3, c03);
      c10 = subgroupMatrixMultiplyAccumulate(a1, b0, c10);
      c11 = subgroupMatrixMultiplyAccumulate(a1, b1, c11);
      c12 = subgroupMatrixMultiplyAccumulate(a1, b2, c12);
      c13 = subgroupMatrixMultiplyAccumulate(a1, b3, c13);
    }

    if (hasNext) {
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let m = aRow0 + (s << 3u);
        As128[aNxt + m * 40u + aCol] = rA[s];
      }
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let k = bRow0 + (s << 1u);
        Bs128[bNxt + k * 136u + bCol] = rB[s];
      }
    }
    workgroupBarrier();
  }

  let directFast = (rowBase + 128u <= p.M) && (colBase + 128u <= p.N)
    && (p.alpha == 1.0) && (p.beta == 0.0) && ((p.ldC & 3u) == 0u) && ((p.offC & 3u) == 0u);
  let r0 = rowBase + sgRow;
  let c0 = colBase + sgCol;
  if (directFast) {
    subgroupMatrixStore(&C, p.offC + (r0 + 0u) * p.ldC + (c0 + 0u), c00, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 0u) * p.ldC + (c0 + 16u), c01, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 0u) * p.ldC + (c0 + 32u), c02, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 0u) * p.ldC + (c0 + 48u), c03, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 16u) * p.ldC + (c0 + 0u), c10, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 16u) * p.ldC + (c0 + 16u), c11, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 16u) * p.ldC + (c0 + 32u), c12, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (r0 + 16u) * p.ldC + (c0 + 48u), c13, false, p.ldC);
  } else {
    let base = sgIdx * 256u;
    subgroupMatrixStore(&Cs128, base, c00, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 0u, c0 + 0u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c01, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 0u, c0 + 16u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c02, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 0u, c0 + 32u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c03, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 0u, c0 + 48u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c10, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 16u, c0 + 0u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c11, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 16u, c0 + 16u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c12, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 16u, c0 + 32u); workgroupBarrier();
    subgroupMatrixStore(&Cs128, base, c13, false, 16u); workgroupBarrier();
    store_staged_128_16x16(sgIdx, lane, r0 + 16u, c0 + 48u);
  }
}
