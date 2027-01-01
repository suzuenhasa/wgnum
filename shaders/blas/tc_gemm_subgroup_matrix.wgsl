enable chromium_experimental_subgroup_matrix;
enable subgroups;
enable f16;
// ============================================================================
// wgBLAS — Hardware Tensor Core GEMM (WebGPU `chromium_experimental_subgroup_matrix`)
// ============================================================================
// Directly invokes physical Tensor Cores / SIMD-group matrix silicon:
//   - `tc_gemm_f16_16x16`: 16x16x16 f16*f16->f32 (NVIDIA RTX Tensor Cores / AMD WMMA / Intel XMX)
//   - `tc_gemm_f16_8x8`:   8x8x8 f16*f16->f32   (Apple Silicon Metal `simdgroup_matrix`)
//
// Auto-detected by `wgnum` when `device.features.has("chromium-experimental-subgroup-matrix")`
// and a matching entry exists in `adapter.info.subgroupMatrixConfigs`.
// Supports arbitrary M, N, K (via SMEM staging), plane offsets (`offA`/`offB`/`offC`)
// so it accelerates BOTH `HGEMM` AND Tensor-Core Ozaki Emulated FP64 (`DGEMM`)!
//
// Tile config: BM = 64, BN = 64, BK = 32 (4 x 32-lane subgroups = 128 threads/WG)
// Shared memory: As[64*32 f16] (4 KiB) + Bs[32*64 f16] (4 KiB) + Cs[4*256 f32] (4 KiB)
//                = 12 KiB total (<= 16 KiB baseline!)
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
  flags: u32, // bit0: 1 = write f32 directly (Ozaki / mixed-prec), 0 = write f32
}

@group(0) @binding(0) var<uniform> p: TcGemmParams;
@group(0) @binding(1) var<storage, read> A: array<f16>;
@group(0) @binding(2) var<storage, read> B: array<f16>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> As: array<f16, 2048>; // 64 rows x 32 cols (row-major)
var<workgroup> Bs: array<f16, 2048>; // 32 rows x 64 cols (row-major)
var<workgroup> Cs: array<f32, 1024>; // 4 subgroups x 16x16 staging for arbitrary/alpha-beta stores

fn load_tile_ab(tid: u32, rowBase: u32, colBase: u32, kBase: u32) {
  // 128 threads load 2048 f16s for As (16 elems/thread) and 2048 f16s for Bs (16 elems/thread)
  let aCol0 = (tid & 31u);
  let aRow0 = (tid >> 5u); // 0..3
  let gkA = kBase + aCol0;
  let aKOk = gkA < p.K;
  for (var s: u32 = 0u; s < 16u; s = s + 1u) {
    let m = aRow0 + (s << 2u);
    let gRow = rowBase + m;
    var v: f16 = 0.0h;
    if (gRow < p.M && aKOk) {
      v = A[p.offA + gRow * p.ldA + gkA];
    }
    As[(m << 5u) | aCol0] = v;
  }

  let bCol0 = (tid & 63u);
  let bRow0 = (tid >> 6u); // 0..1
  let gColB = colBase + bCol0;
  let bColOk = gColB < p.N;
  for (var s: u32 = 0u; s < 16u; s = s + 1u) {
    let k = bRow0 + (s << 1u);
    let gkB = kBase + k;
    var v: f16 = 0.0h;
    if (gkB < p.K && bColOk) {
      v = B[p.offB + gkB * p.ldB + gColB];
    }
    Bs[(k << 6u) | bCol0] = v;
  }
}

fn store_staged_16x16(sg_id: u32, lane: u32, gRowBase: u32, gColBase: u32) {
  let base = sg_id * 256u;
  // 32 lanes copy 256 f32s (8 elements/lane) with exact bounds & alpha/beta!
  for (var s: u32 = 0u; s < 8u; s = s + 1u) {
    let idx = lane + s * 32u;
    let r = idx >> 4u;
    let c = idx & 15u;
    let gr = gRowBase + r;
    let gc = gColBase + c;
    if (gr < p.M && gc < p.N) {
      let cOff = p.offC + gr * p.ldC + gc;
      let val = p.alpha * Cs[base + idx];
      if (p.beta != 0.0) {
        C[cOff] = val + p.beta * C[cOff];
      } else {
        C[cOff] = val;
      }
    }
  }
}

// 16x16x16 Tensor Core GEMM (NVIDIA RTX Turing/Ampere/Ada/Blackwell, AMD RDNA3/4, Intel XMX)
@compute @workgroup_size(128, 1, 1)
fn tc_gemm_f16_16x16(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) lane: u32,
) {
  let tid = lid.x;
  let rowBase = wid.y * 64u;
  let colBase = wid.x * 64u;

  let sgIdx = sg_id & 3u;
  let sgRow = (sgIdx >> 1u) * 32u;
  let sgCol = (sgIdx & 1u) * 32u;

  var c00 = subgroup_matrix_result<f32, 16, 16>();
  var c01 = subgroup_matrix_result<f32, 16, 16>();
  var c10 = subgroup_matrix_result<f32, 16, 16>();
  var c11 = subgroup_matrix_result<f32, 16, 16>();

  let numTiles = (p.K + 31u) >> 5u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    load_tile_ab(tid, rowBase, colBase, t << 5u);
    workgroupBarrier();

    // K-slice 0: ks = 0..15 (100% workgroup-uniform control flow!)
    let a0_0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As, (sgRow + 0u) * 32u, false, 32u);
    let a1_0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As, (sgRow + 16u) * 32u, false, 32u);
    let b0_0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs, sgCol + 0u, false, 64u);
    let b1_0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs, sgCol + 16u, false, 64u);
    c00 = subgroupMatrixMultiplyAccumulate(a0_0, b0_0, c00);
    c01 = subgroupMatrixMultiplyAccumulate(a0_0, b1_0, c01);
    c10 = subgroupMatrixMultiplyAccumulate(a1_0, b0_0, c10);
    c11 = subgroupMatrixMultiplyAccumulate(a1_0, b1_0, c11);

    // K-slice 1: ks = 16..31
    let a0_1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As, (sgRow + 0u) * 32u + 16u, false, 32u);
    let a1_1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 16, 16>>(&As, (sgRow + 16u) * 32u + 16u, false, 32u);
    let b0_1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs, 16u * 64u + sgCol + 0u, false, 64u);
    let b1_1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 16, 16>>(&Bs, 16u * 64u + sgCol + 16u, false, 64u);
    c00 = subgroupMatrixMultiplyAccumulate(a0_1, b0_1, c00);
    c01 = subgroupMatrixMultiplyAccumulate(a0_1, b1_1, c01);
    c10 = subgroupMatrixMultiplyAccumulate(a1_1, b0_1, c10);
    c11 = subgroupMatrixMultiplyAccumulate(a1_1, b1_1, c11);

    workgroupBarrier();
  }

  let directFast = (rowBase + 64u <= p.M) && (colBase + 64u <= p.N) && (p.alpha == 1.0) && (p.beta == 0.0);
  if (directFast) {
    subgroupMatrixStore(&C, p.offC + (rowBase + sgRow + 0u) * p.ldC + (colBase + sgCol + 0u), c00, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (rowBase + sgRow + 0u) * p.ldC + (colBase + sgCol + 16u), c01, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (rowBase + sgRow + 16u) * p.ldC + (colBase + sgCol + 0u), c10, false, p.ldC);
    subgroupMatrixStore(&C, p.offC + (rowBase + sgRow + 16u) * p.ldC + (colBase + sgCol + 16u), c11, false, p.ldC);
  } else {
    let base = sgIdx * 256u;
    subgroupMatrixStore(&Cs, base, c00, false, 16u);
    store_staged_16x16(sgIdx, lane, rowBase + sgRow + 0u, colBase + sgCol + 0u);
    subgroupMatrixStore(&Cs, base, c01, false, 16u);
    store_staged_16x16(sgIdx, lane, rowBase + sgRow + 0u, colBase + sgCol + 16u);
    subgroupMatrixStore(&Cs, base, c10, false, 16u);
    store_staged_16x16(sgIdx, lane, rowBase + sgRow + 16u, colBase + sgCol + 0u);
    subgroupMatrixStore(&Cs, base, c11, false, 16u);
    store_staged_16x16(sgIdx, lane, rowBase + sgRow + 16u, colBase + sgCol + 16u);
  }
}

// 8x8x8 Tensor Core GEMM (Apple Silicon Metal `simdgroup_matrix`!)
@compute @workgroup_size(128, 1, 1)
fn tc_gemm_f16_8x8(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(subgroup_id) sg_id: u32,
  @builtin(subgroup_invocation_id) lane: u32,
) {
  let tid = lid.x;
  let rowBase = wid.y * 64u;
  let colBase = wid.x * 64u;

  let sgIdx = sg_id & 3u;
  let sgRow = (sgIdx >> 1u) * 32u;
  let sgCol = (sgIdx & 1u) * 32u;

  // Each subgroup computes 4x4 grid of 8x8 tiles (= 32x32 quadrant)
  var c: array<array<subgroup_matrix_result<f32, 8, 8>, 4>, 4>;

  let numTiles = (p.K + 31u) >> 5u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    load_tile_ab(tid, rowBase, colBase, t << 5u);
    workgroupBarrier();

    for (var ks: u32 = 0u; ks < 32u; ks = ks + 8u) {
      let a0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>>(&As, (sgRow + 0u) * 32u + ks, false, 32u);
      let a1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>>(&As, (sgRow + 8u) * 32u + ks, false, 32u);
      let a2 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>>(&As, (sgRow + 16u) * 32u + ks, false, 32u);
      let a3 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>>(&As, (sgRow + 24u) * 32u + ks, false, 32u);
      let b0 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>>(&Bs, ks * 64u + sgCol + 0u, false, 64u);
      let b1 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>>(&Bs, ks * 64u + sgCol + 8u, false, 64u);
      let b2 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>>(&Bs, ks * 64u + sgCol + 16u, false, 64u);
      let b3 = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>>(&Bs, ks * 64u + sgCol + 24u, false, 64u);

      c[0][0] = subgroupMatrixMultiplyAccumulate(a0, b0, c[0][0]);
      c[0][1] = subgroupMatrixMultiplyAccumulate(a0, b1, c[0][1]);
      c[0][2] = subgroupMatrixMultiplyAccumulate(a0, b2, c[0][2]);
      c[0][3] = subgroupMatrixMultiplyAccumulate(a0, b3, c[0][3]);

      c[1][0] = subgroupMatrixMultiplyAccumulate(a1, b0, c[1][0]);
      c[1][1] = subgroupMatrixMultiplyAccumulate(a1, b1, c[1][1]);
      c[1][2] = subgroupMatrixMultiplyAccumulate(a1, b2, c[1][2]);
      c[1][3] = subgroupMatrixMultiplyAccumulate(a1, b3, c[1][3]);

      c[2][0] = subgroupMatrixMultiplyAccumulate(a2, b0, c[2][0]);
      c[2][1] = subgroupMatrixMultiplyAccumulate(a2, b1, c[2][1]);
      c[2][2] = subgroupMatrixMultiplyAccumulate(a2, b2, c[2][2]);
      c[2][3] = subgroupMatrixMultiplyAccumulate(a2, b3, c[2][3]);

      c[3][0] = subgroupMatrixMultiplyAccumulate(a3, b0, c[3][0]);
      c[3][1] = subgroupMatrixMultiplyAccumulate(a3, b1, c[3][1]);
      c[3][2] = subgroupMatrixMultiplyAccumulate(a3, b2, c[3][2]);
      c[3][3] = subgroupMatrixMultiplyAccumulate(a3, b3, c[3][3]);
    }
    workgroupBarrier();
  }

  let directFast = (rowBase + 64u <= p.M) && (colBase + 64u <= p.N) && (p.alpha == 1.0) && (p.beta == 0.0);
  if (directFast) {
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        subgroupMatrixStore(&C, p.offC + (rowBase + sgRow + i * 8u) * p.ldC + (colBase + sgCol + j * 8u), c[i][j], false, p.ldC);
      }
    }
  } else {
    let base = sgIdx * 256u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
      for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        subgroupMatrixStore(&Cs, base, c[i][j], false, 8u);
        for (var s: u32 = 0u; s < 2u; s = s + 1u) {
          let idx = lane + s * 32u;
          let gr = rowBase + sgRow + i * 8u + (idx >> 3u);
          let gc = colBase + sgCol + j * 8u + (idx & 7u);
          if (gr < p.M && gc < p.N) {
            let cOff = p.offC + gr * p.ldC + gc;
            let val = p.alpha * Cs[base + idx];
            if (p.beta != 0.0) { C[cOff] = val + p.beta * C[cOff]; } else { C[cOff] = val; }
          }
        }
      }
    }
  }
}
