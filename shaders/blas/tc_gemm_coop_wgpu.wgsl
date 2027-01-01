enable wgpu_cooperative_matrix;
enable f16;
// ============================================================================
// wgBLAS — Native Rust `wgpu` Tensor Core GEMM (`wgpu_cooperative_matrix`)
// ============================================================================
// Native Vulkan (`VK_KHR_cooperative_matrix`) / Metal (`simdgroup_matrix`)
// Tensor Core GEMM validated natively by Naga 31 (`cargo test`)!
//
// High-throughput Double-Buffered Tile Architecture (`BM=128, BN=128, BK=32`):
//   - 256 threads = 8 x 32-lane warps (4x2 layout, 2x4 = 8 `16x16` accumulators/warp!)
//   - 16-byte-aligned padded SMEM strides (40 f16 = 80B for A, 136 f16 = 272B for B)
//     unlock hardware `LDMATRIX` with zero power-of-2 bank conflicts (37 KiB <= 48 KiB).
//   - Double-buffered SMEM + register prefetch overlaps DRAM loads with Tensor Cores.
//   - Bijective 8-wide M-strip L2 CTA swizzle maximizes L2 cache hit rate.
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
@group(0) @binding(1) var<storage, read> matA: array<f16>;
@group(0) @binding(2) var<storage, read> matB: array<f16>;
@group(0) @binding(3) var<storage, read_write> matC: array<f32>;

var<workgroup> As: array<f16, 10240>; // 2 stages x (128 x 40 f16) = 20 KiB
var<workgroup> Bs: array<f16, 8704>;  // 2 stages x (32 x 136 f16) = 17 KiB

@compute @workgroup_size(256, 1, 1)
fn tc_gemm_f16_16x16_wgpu(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
) {
  let tid = lid.x;
  let numX = (p.N + 127u) >> 7u;
  let numY = (p.M + 127u) >> 7u;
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
  let sgRow = (sgIdx >> 1u) * 32u;
  let sgCol = (sgIdx & 1u) * 64u;

  var c00: coop_mat16x16<f32, C>;
  var c01: coop_mat16x16<f32, C>;
  var c02: coop_mat16x16<f32, C>;
  var c03: coop_mat16x16<f32, C>;
  var c10: coop_mat16x16<f32, C>;
  var c11: coop_mat16x16<f32, C>;
  var c12: coop_mat16x16<f32, C>;
  var c13: coop_mat16x16<f32, C>;

  let aCol = tid & 31u;
  let aRow0 = tid >> 5u;
  let bCol = tid & 127u;
  let bRow0 = tid >> 7u;
  let gColB = colBase + bCol;
  let bColOk = gColB < p.N;

  let numTiles = (p.K + 31u) >> 5u;
  if (numTiles > 0u) {
    let aKOk0 = aCol < p.K;
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let m = aRow0 + (s << 3u);
      let gRow = rowBase + m;
      var v: f16 = 0.0h;
      if (gRow < p.M && aKOk0) { v = matA[p.offA + gRow * p.ldA + aCol]; }
      As[m * 40u + aCol] = v;
    }
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let k = bRow0 + (s << 1u);
      var v: f16 = 0.0h;
      if (k < p.K && bColOk) { v = matB[p.offB + k * p.ldB + gColB]; }
      Bs[k * 136u + bCol] = v;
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
        if (gRow < p.M && aKOk) { v = matA[p.offA + gRow * p.ldA + gkA]; }
        rA[s] = v;
      }
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let k = bRow0 + (s << 1u);
        let gkB = kBase + k;
        var v: f16 = 0.0h;
        if (gkB < p.K && bColOk) { v = matB[p.offB + gkB * p.ldB + gColB]; }
        rB[s] = v;
      }
    }

    for (var kw: u32 = 0u; kw < 2u; kw = kw + 1u) {
      let ks = kw * 16u;
      let a0 = coopLoadT<coop_mat16x16<f16, A>>(&As[aCur + (sgRow + 0u) * 40u + ks], 40u);
      let a1 = coopLoadT<coop_mat16x16<f16, A>>(&As[aCur + (sgRow + 16u) * 40u + ks], 40u);
      let b0 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[bCur + ks * 136u + sgCol + 0u], 136u);
      let b1 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[bCur + ks * 136u + sgCol + 16u], 136u);
      let b2 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[bCur + ks * 136u + sgCol + 32u], 136u);
      let b3 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[bCur + ks * 136u + sgCol + 48u], 136u);
      c00 = coopMultiplyAdd(a0, b0, c00);
      c01 = coopMultiplyAdd(a0, b1, c01);
      c02 = coopMultiplyAdd(a0, b2, c02);
      c03 = coopMultiplyAdd(a0, b3, c03);
      c10 = coopMultiplyAdd(a1, b0, c10);
      c11 = coopMultiplyAdd(a1, b1, c11);
      c12 = coopMultiplyAdd(a1, b2, c12);
      c13 = coopMultiplyAdd(a1, b3, c13);
    }

    if (hasNext) {
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let m = aRow0 + (s << 3u);
        As[aNxt + m * 40u + aCol] = rA[s];
      }
      for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let k = bRow0 + (s << 1u);
        Bs[bNxt + k * 136u + bCol] = rB[s];
      }
    }
    workgroupBarrier();
  }

  let r0 = rowBase + sgRow;
  let c0 = colBase + sgCol;
  if ((rowBase + 128u <= p.M) && (colBase + 128u <= p.N)) {
    coopStoreT(c00, &matC[p.offC + (r0 + 0u) * p.ldC + (c0 + 0u)], p.ldC);
    coopStoreT(c01, &matC[p.offC + (r0 + 0u) * p.ldC + (c0 + 16u)], p.ldC);
    coopStoreT(c02, &matC[p.offC + (r0 + 0u) * p.ldC + (c0 + 32u)], p.ldC);
    coopStoreT(c03, &matC[p.offC + (r0 + 0u) * p.ldC + (c0 + 48u)], p.ldC);
    coopStoreT(c10, &matC[p.offC + (r0 + 16u) * p.ldC + (c0 + 0u)], p.ldC);
    coopStoreT(c11, &matC[p.offC + (r0 + 16u) * p.ldC + (c0 + 16u)], p.ldC);
    coopStoreT(c12, &matC[p.offC + (r0 + 16u) * p.ldC + (c0 + 32u)], p.ldC);
    coopStoreT(c13, &matC[p.offC + (r0 + 16u) * p.ldC + (c0 + 48u)], p.ldC);
  }
}
