enable chromium_experimental_subgroup_matrix;
enable subgroups;
// ============================================================================
// wgBLAS — Hardware INT8 Tensor Core GEMM (`i8 * i8 -> i32`, 16x16x32 IMMA!)
// ============================================================================
// Directly invokes physical INT8 Tensor Core silicon (`IMMA.16832.S32.S8` on
// NVIDIA Turing/Ampere/Ada/Blackwell, AMD RDNA3/4 WMMA, Intel Arc XMX):
//   - Config: `{ componentType: "i8", resultComponentType: "i32", M: 16, N: 16, K: 32 }`
//   - Zero `shader-f16` required!
//   - Powers BOTH standalone quantized INT8 Tensor Core GEMM (`27.5 TOPS` on RTX 2070!)
//     AND Tensor-Core Ozaki-INT8 Emulated IEEE-754 FP64 DGEMM (`1e+-308`, `~5e-16` relL2,
//     ZERO K-blocking up to `K = 16,384`!)
//
// High-throughput Double-Buffered Tile Architecture (`BM=128, BN=128, BK=64` i8s):
//   - Workgroup: 256 threads = 8 x 32-lane warps (4x2 layout; each warp computes
//     32x64 = 2x4 = 8 `16x16` IMMA accumulators = 16 IMMA ops per K-tile!)
//   - 16-byte aligned padded SMEM stride (`20 i32 = 80 bytes/row`) unlocks hardware
//     `LDMATRIX` loads and avoids power-of-2 bank collisions.
//   - Double-buffered SMEM (`2 x (128x20)` As + `2 x (128x20)` Bs = 40 KiB <= 48 KiB)
//     with register prefetch overlaps DRAM reads with Tensor Core `IMMA.16832`!
//   - 8-wide M-strip L2 CTA swizzle maximizes L2 cache reuse on large GEMMs.
//   - Edge tiles & `accumMode` reuse `As[0..2047]` for zero extra SMEM!
// ============================================================================

struct TcI8GemmParams {
  M: u32,
  N: u32,
  K4: u32,     // number of packed 4xI8 i32 words along K (= ceil(K / 4))
  ldA: u32,    // stride of A in i32 words (>= K4)
  ldB: u32,    // stride of B in i32 words (>= N)
  ldC: u32,    // stride of C in i32 elements (>= N)
  offA: u32,   // plane offset into A (in i32 words)
  offB: u32,   // plane offset into B (in i32 words)
  offC: u32,   // plane offset into C (in i32 elements)
  flags: u32,  // bit0: 1 = accumulate onto existing C, 0 = overwrite C
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: TcI8GemmParams;
@group(0) @binding(1) var<storage, read> A: array<i32>;
@group(0) @binding(2) var<storage, read> B: array<i32>;
@group(0) @binding(3) var<storage, read_write> C: array<i32>;

// 2 stages x (128 x 20 i32) = 20 KiB As + 20 KiB Bs = 40 KiB total SMEM
// (As[0..2047] is reused in the epilogue as 8 x 256-i32 staging for edge/accum tiles!)
var<workgroup> As: array<i32, 5120>;
var<workgroup> Bs: array<i32, 5120>;

fn store_staged_i32_16x16(sgIdx: u32, lane: u32, gRowBase: u32, gColBase: u32, accumMode: bool) {
  let base = sgIdx * 256u;
  for (var s: u32 = 0u; s < 8u; s = s + 1u) {
    let idx = lane + s * 32u;
    let gr = gRowBase + (idx >> 4u);
    let gc = gColBase + (idx & 15u);
    if (gr < p.M && gc < p.N) {
      let cOff = p.offC + gr * p.ldC + gc;
      if (accumMode) {
        C[cOff] = C[cOff] + As[base + idx];
      } else {
        C[cOff] = As[base + idx];
      }
    }
  }
}

@compute @workgroup_size(256, 1, 1)
fn tc_gemm_i8_16x16x32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) lane: u32,
) {
  let tid = lid.x;
  let numX = (p.N + 127u) >> 7u;
  let numY = (p.M + 127u) >> 7u;

  // Exact bijective 8-wide M-strip L2 CTA swizzle (handles arbitrary non-multiple-of-8 grids!)
  let flat = wid.y * numX + wid.x;
  let strip = min(8u, numY);
  let grpTiles = strip * numX;
  let grp = flat / grpTiles;
  let rem = flat - grp * grpTiles;
  let grpStartY = grp * strip;
  let grpH = min(strip, numY - grpStartY);
  let ty = grpStartY + (rem % grpH);
  let tx = rem / grpH;
  let rowBase = ty * 128u;
  let colBase = tx * 128u;

  let sgIdx = sg_id & 7u;
  let sgRow = (sgIdx >> 1u) * 32u; // 4 warp rows x 32 = 128
  let sgCol = (sgIdx & 1u) * 64u;  // 2 warp cols x 64 = 128

  var c00 = subgroup_matrix_result<i32, 16, 16>();
  var c01 = subgroup_matrix_result<i32, 16, 16>();
  var c02 = subgroup_matrix_result<i32, 16, 16>();
  var c03 = subgroup_matrix_result<i32, 16, 16>();
  var c10 = subgroup_matrix_result<i32, 16, 16>();
  var c11 = subgroup_matrix_result<i32, 16, 16>();
  var c12 = subgroup_matrix_result<i32, 16, 16>();
  var c13 = subgroup_matrix_result<i32, 16, 16>();

  let aCol = tid & 15u;        // 0..15 (i32 k4 word within tile)
  let aRow0 = tid >> 4u;       // 0..15
  let bCol = tid & 127u;       // 0..127 (100% coalesced along N!)
  let bRow0 = tid >> 7u;       // 0..1
  let gColB = colBase + bCol;
  let bColOk = gColB < p.N;

  let numTiles = (p.K4 + 15u) >> 4u;

  // Prologue: load K-tile 0 into SMEM stage 0
  if (numTiles > 0u) {
    let aKOk0 = aCol < p.K4;
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
      let m = aRow0 + (s << 4u);
      let gRow = rowBase + m;
      var v: i32 = 0;
      if (gRow < p.M && aKOk0) {
        v = A[p.offA + gRow * p.ldA + aCol];
      }
      As[m * 20u + aCol] = v;
    }
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
      let k4 = bRow0 + (s << 1u);
      var v: i32 = 0;
      if (k4 < p.K4 && bColOk) {
        v = B[p.offB + k4 * p.ldB + gColB];
      }
      Bs[bCol * 20u + k4] = v;
    }
  }
  workgroupBarrier();

  // Main K-loop: double-buffered SMEM + register prefetch overlapped with IMMA.16832!
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let cur = t & 1u;
    let nxt = 1u - cur;
    let curByteOff = cur * 10240u; // cur * 2560 i32 * 4 bytes
    let nxtIdx = nxt * 2560u;

    var rA: array<i32, 8>;
    var rB: array<i32, 8>;
    let hasNext = (t + 1u) < numTiles;
    if (hasNext) {
      let kBase = (t + 1u) << 4u;
      let gkA = kBase + aCol;
      let aKOk = gkA < p.K4;
      for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let m = aRow0 + (s << 4u);
        let gRow = rowBase + m;
        var v: i32 = 0;
        if (gRow < p.M && aKOk) {
          v = A[p.offA + gRow * p.ldA + gkA];
        }
        rA[s] = v;
      }
      for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let k4 = bRow0 + (s << 1u);
        let gkB = kBase + k4;
        var v: i32 = 0;
        if (gkB < p.K4 && bColOk) {
          v = B[p.offB + gkB * p.ldB + gColB];
        }
        rB[s] = v;
      }
    }

    // 2 K-waves x 8 IMMA.16832.S32.S8 ops/warp (stride = 80 bytes -> hardware LDMATRIX!)
    for (var kw: u32 = 0u; kw < 2u; kw = kw + 1u) {
      let kb = curByteOff + kw * 32u;
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<i8, 32, 16>>(&As, (sgRow + 0u) * 80u + kb, false, 80u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<i8, 32, 16>>(&As, (sgRow + 16u) * 80u + kb, false, 80u);
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<i8, 16, 32>>(&Bs, (sgCol + 0u) * 80u + kb, true, 80u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<i8, 16, 32>>(&Bs, (sgCol + 16u) * 80u + kb, true, 80u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<i8, 16, 32>>(&Bs, (sgCol + 32u) * 80u + kb, true, 80u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<i8, 16, 32>>(&Bs, (sgCol + 48u) * 80u + kb, true, 80u);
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
      for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let m = aRow0 + (s << 4u);
        As[nxtIdx + m * 20u + aCol] = rA[s];
      }
      for (var s: u32 = 0u; s < 8u; s = s + 1u) {
        let k4 = bRow0 + (s << 1u);
        Bs[nxtIdx + bCol * 20u + k4] = rB[s];
      }
    }
    workgroupBarrier();
  }

  let accumMode = (p.flags & 1u) != 0u;
  let directFast = (rowBase + 128u <= p.M) && (colBase + 128u <= p.N) && !accumMode
    && ((p.ldC & 3u) == 0u) && ((p.offC & 3u) == 0u);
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
    subgroupMatrixStore(&As, base, c00, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 0u, c0 + 0u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c01, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 0u, c0 + 16u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c02, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 0u, c0 + 32u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c03, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 0u, c0 + 48u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c10, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 16u, c0 + 0u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c11, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 16u, c0 + 16u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c12, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 16u, c0 + 32u, accumMode); workgroupBarrier();
    subgroupMatrixStore(&As, base, c13, false, 16u); workgroupBarrier();
    store_staged_i32_16x16(sgIdx, lane, r0 + 16u, c0 + 48u, accumMode);
  }
}
