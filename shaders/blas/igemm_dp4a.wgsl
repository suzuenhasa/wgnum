requires packed_4x8_integer_dot_product;
// ============================================================================
// wgBLAS — Hardware INT8 DP4A GEMM (`dot4I8Packed` -> exact `i32`!)
// ============================================================================
// Zero browser flags required (core WGSL language extension shipped in Chrome 123+,
// compiles directly to hardware `IDP4A` on NVIDIA Turing/Ampere/Ada/Blackwell,
// AMD RDNA2/3/4, Intel Arc, and Qualcomm Adreno!).
//
// Powers BOTH:
//   1. Standalone quantized INT8 GEMM (`igemm_dp4a_nn`: C_i32 = A_i8 * B_i8)
//   2. CUDA-Style Ozaki-INT8 Emulated IEEE-754 FP64 DGEMM (4x smaller slices,
//      zero K-blocking up to K = 16,384, 4x fewer dispatches & soft_f64 adds!)
//
// Tile config: BM = 128, BN = 128, BK = 64 INT8s (BK4 = 16 packed u32s)
//   - Workgroup: 16x16 = 256 threads, 8x8 i32 register micro-tile per thread
//   - Shared memory: As[16 * 128 u32] (XOR-swizzled, 0 bank conflicts) + Bs[16 * 128 u32]
//                    = 16,384 bytes EXACT (<= 16 KiB WebGPU baseline!)
//   - Inner loop: 64 hardware `dot4I8Packed` ops = 256 INT8 MADs per k4 step!
//
// Packed K4 layouts:
//   A: u32[M, ldA]  where element (row, k4) packs 4 signed i8s along K
//   B: u32[K4, ldB] where element (k4, col) packs 4 signed i8s along K
//   C: i32[M, ldC]  exact 32-bit signed integer output
// ============================================================================

struct IgemmParams {
  M: u32,
  N: u32,
  K4: u32,     // number of packed 4xI8 u32s along K (= ceil(K / 4))
  ldA: u32,    // stride of A in u32s (>= K4)
  ldB: u32,    // stride of B in u32s (>= N)
  ldC: u32,    // stride of C in i32s (>= N)
  offA: u32,   // plane offset into A (in u32s)
  offB: u32,   // plane offset into B (in u32s)
  offC: u32,   // plane offset into C (in i32s)
  flags: u32,  // bit0: 1 = accumulate onto existing C, 0 = overwrite C
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: IgemmParams;
@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read_write> C: array<i32>;

// 8 KiB + 8 KiB = 16,384 B exact (<= 16 KiB baseline limit!)
var<workgroup> As: array<u32, 2048>; // [k4 * 128 + (m ^ k4)] XOR-swizzled
var<workgroup> Bs: array<u32, 2048>; // [k4 * 128 + n]

@compute @workgroup_size(16, 16, 1)
fn igemm_dp4a_nn(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 16u + lx;
  let rowBase = wid.y * 128u;
  let colBase = wid.x * 128u;

  var acc: array<array<i32, 8>, 8>;

  // Load coordinates for As (128 rows x 16 k4 cols): 16 consecutive k4 cols per half-warp
  let aRow0 = tid >> 4u;        // 0..15
  let aCol = tid & 15u;         // 0..15 (k4 within tile)
  // Load coordinates for Bs (16 k4 rows x 128 cols): 128 consecutive cols (100% coalesced!)
  let bCol = tid & 127u;        // 0..127
  let bRow0 = tid >> 7u;        // 0..1
  let gColB = colBase + bCol;
  let bColOk = gColB < p.N;

  let numTiles = (p.K4 + 15u) >> 4u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kBase = t << 4u;
    let gkA = kBase + aCol;
    let aKOk = gkA < p.K4;

    // Cooperative load As[16 x 128] with XOR swizzle (zero bank conflicts!)
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
      let m = aRow0 + (s << 4u);
      let gRow = rowBase + m;
      var v: u32 = 0u;
      if (gRow < p.M && aKOk) {
        v = A[p.offA + gRow * p.ldA + gkA];
      }
      As[(aCol << 7u) | (m ^ aCol)] = v;
    }

    // Cooperative load Bs[16 x 128] (100% coalesced along N!)
    for (var s: u32 = 0u; s < 8u; s = s + 1u) {
      let k4 = bRow0 + (s << 1u);
      let gkB = kBase + k4;
      var v: u32 = 0u;
      if (gkB < p.K4 && bColOk) {
        v = B[p.offB + gkB * p.ldB + gColB];
      }
      Bs[(k4 << 7u) | bCol] = v;
    }

    workgroupBarrier();

    // 8x8 outer product via hardware DP4A (`dot4I8Packed`: 4 INT8 MADs/instruction!)
    for (var k4: u32 = 0u; k4 < 16u; k4 = k4 + 1u) {
      let kOff = k4 << 7u;
      var aReg: array<u32, 8>;
      var bReg: array<u32, 8>;
      for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let m = ly + (i << 4u);
        aReg[i] = As[kOff | (m ^ k4)];
        bReg[i] = Bs[kOff | (lx + (i << 4u))];
      }
      for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let av = aReg[i];
        acc[i][0] = acc[i][0] + dot4I8Packed(av, bReg[0]);
        acc[i][1] = acc[i][1] + dot4I8Packed(av, bReg[1]);
        acc[i][2] = acc[i][2] + dot4I8Packed(av, bReg[2]);
        acc[i][3] = acc[i][3] + dot4I8Packed(av, bReg[3]);
        acc[i][4] = acc[i][4] + dot4I8Packed(av, bReg[4]);
        acc[i][5] = acc[i][5] + dot4I8Packed(av, bReg[5]);
        acc[i][6] = acc[i][6] + dot4I8Packed(av, bReg[6]);
        acc[i][7] = acc[i][7] + dot4I8Packed(av, bReg[7]);
      }
    }

    workgroupBarrier();
  }

  let accumMode = (p.flags & 1u) != 0u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let gRow = rowBase + ly + (i << 4u);
    if (gRow < p.M) {
      let cRowOff = p.offC + gRow * p.ldC;
      for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let gCol = colBase + lx + (j << 4u);
        if (gCol < p.N) {
          let idx = cRowOff + gCol;
          if (accumMode) {
            C[idx] = C[idx] + acc[i][j];
          } else {
            C[idx] = acc[i][j];
          }
        }
      }
    }
  }
}
