enable wgpu_cooperative_matrix;
enable f16;
// ============================================================================
// wgBLAS — Native Rust `wgpu` Tensor Core GEMM (`wgpu_cooperative_matrix`)
// ============================================================================
// Native Vulkan (`VK_KHR_cooperative_matrix`) / Metal (`simdgroup_matrix`)
// Tensor Core GEMM validated natively by Naga 31 (`cargo test`)!
// Mirrors `tc_gemm_subgroup_matrix.wgsl` (Chrome WebGPU) for native Rust users.
//
// Tile config: BM = 64, BN = 64, BK = 32 (4 x 32-lane subgroups = 128 threads/WG)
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

var<workgroup> As: array<f16, 2048>; // 64 x 32 (4 KiB)
var<workgroup> Bs: array<f16, 2048>; // 32 x 64 (4 KiB)

@compute @workgroup_size(128, 1, 1)
fn tc_gemm_f16_16x16_wgpu(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
) {
  let tid = lid.x;
  let rowBase = wid.y * 64u;
  let colBase = wid.x * 64u;
  let sgIdx = sg_id & 3u;
  let sgRow = (sgIdx >> 1u) * 32u;
  let sgCol = (sgIdx & 1u) * 32u;

  var c00: coop_mat16x16<f32, C>;
  var c01: coop_mat16x16<f32, C>;
  var c10: coop_mat16x16<f32, C>;
  var c11: coop_mat16x16<f32, C>;

  let aCol0 = tid & 31u;
  let aRow0 = tid >> 5u;
  let bCol0 = tid & 63u;
  let bRow0 = tid >> 6u;
  let gColB = colBase + bCol0;
  let bColOk = gColB < p.N;

  let numTiles = (p.K + 31u) >> 5u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kBase = t << 5u;
    let gkA = kBase + aCol0;
    let aKOk = gkA < p.K;
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let m = aRow0 + (s << 2u);
      let gRow = rowBase + m;
      var v: f16 = 0.0h;
      if (gRow < p.M && aKOk) { v = matA[p.offA + gRow * p.ldA + gkA]; }
      As[(m << 5u) | aCol0] = v;
    }
    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
      let k = bRow0 + (s << 1u);
      let gkB = kBase + k;
      var v: f16 = 0.0h;
      if (gkB < p.K && bColOk) { v = matB[p.offB + gkB * p.ldB + gColB]; }
      Bs[(k << 6u) | bCol0] = v;
    }
    workgroupBarrier();

    let a0_0 = coopLoadT<coop_mat16x16<f16, A>>(&As[(sgRow + 0u) * 32u], 32u);
    let a1_0 = coopLoadT<coop_mat16x16<f16, A>>(&As[(sgRow + 16u) * 32u], 32u);
    let b0_0 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[sgCol + 0u], 64u);
    let b1_0 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[sgCol + 16u], 64u);
    c00 = coopMultiplyAdd(a0_0, b0_0, c00);
    c01 = coopMultiplyAdd(a0_0, b1_0, c01);
    c10 = coopMultiplyAdd(a1_0, b0_0, c10);
    c11 = coopMultiplyAdd(a1_0, b1_0, c11);

    let a0_1 = coopLoadT<coop_mat16x16<f16, A>>(&As[(sgRow + 0u) * 32u + 16u], 32u);
    let a1_1 = coopLoadT<coop_mat16x16<f16, A>>(&As[(sgRow + 16u) * 32u + 16u], 32u);
    let b0_1 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[16u * 64u + sgCol + 0u], 64u);
    let b1_1 = coopLoadT<coop_mat16x16<f16, B>>(&Bs[16u * 64u + sgCol + 16u], 64u);
    c00 = coopMultiplyAdd(a0_1, b0_1, c00);
    c01 = coopMultiplyAdd(a0_1, b1_1, c01);
    c10 = coopMultiplyAdd(a1_1, b0_1, c10);
    c11 = coopMultiplyAdd(a1_1, b1_1, c11);

    workgroupBarrier();
  }

  if ((rowBase + 64u <= p.M) && (colBase + 64u <= p.N)) {
    coopStoreT(c00, &matC[p.offC + (rowBase + sgRow + 0u) * p.ldC + (colBase + sgCol + 0u)], p.ldC);
    coopStoreT(c01, &matC[p.offC + (rowBase + sgRow + 0u) * p.ldC + (colBase + sgCol + 16u)], p.ldC);
    coopStoreT(c10, &matC[p.offC + (rowBase + sgRow + 16u) * p.ldC + (colBase + sgCol + 0u)], p.ldC);
    coopStoreT(c11, &matC[p.offC + (rowBase + sgRow + 16u) * p.ldC + (colBase + sgCol + 16u)], p.ldC);
  }
}
