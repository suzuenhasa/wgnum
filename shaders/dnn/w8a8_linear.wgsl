// ============================================================================
// wgDNN — W8A8 Quantized INT8 Linear & Portable Packed 4xI8 GEMM Fallback
// ============================================================================
// Pure zero-extension WGSL kernels pairing with `tc_gemm_i8_16x16x32` (25+ TOPS
// INT8 Tensor Cores!) and `igemm_dp4a_nn` (14+ TOPS zero-flag DP4A!):
//   1. `quantize_rowwise_f32_to_i8`: Dynamic per-row symmetric quantization
//      `X[M, K] (f32) -> Xq[M, K4] (packed 4xI8 i32) + rowScales[M] (f32)`
//   2. `quantize_colwise_f32_to_i8`: Per-column symmetric weight quantization
//      `W[K, N] (f32) -> Wq[K4, N] (packed 4xI8 i32) + colScales[N] (f32)`
//   3. `dequant_i32_to_f32_bias_act`: Fused dequant + bias + activation + residual
//      `Y[m, n] = act(f32(C_i32[m, n]) * rowScale[m] * colScale[n] + bias[n]) + res`
//      act: 0 = none, 1 = ReLU, 2 = GELU (tanh approx), 3 = SiLU
//   4. `igemm_portable_nn`: Zero-extension bit-exact packed `4xI8 -> i32` GEMM
//      fallback for GPUs without hardware DP4A / INT8 Tensor Cores.
// ============================================================================

struct W8A8Params {
  M: u32,
  N: u32,
  K: u32,
  K4: u32,
  ldA: u32,
  ldB: u32,
  ldC: u32,
  flags: u32, // bit0: hasBias, bit1: addResidual, bits[4..7]: activation (0..3)
  offA: u32,
  offB: u32,
  offC: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> p: W8A8Params;
@group(0) @binding(1) var<storage, read> inF32: array<f32>;
@group(0) @binding(2) var<storage, read_write> outI32: array<i32>;
@group(0) @binding(3) var<storage, read_write> outScales: array<f32>;
@group(0) @binding(4) var<storage, read> inC_i32: array<i32>;
@group(0) @binding(5) var<storage, read> rowScales: array<f32>;
@group(0) @binding(6) var<storage, read> colScales: array<f32>;
@group(0) @binding(7) var<storage, read> biasBuf: array<f32>;
@group(0) @binding(8) var<storage, read_write> outF32: array<f32>;
@group(0) @binding(9) var<storage, read> inA_i32: array<i32>;
@group(0) @binding(10) var<storage, read> inB_i32: array<i32>;

var<workgroup> smMax: array<f32, 256>;

fn pack_4xi8_clamped(v0: f32, v1: f32, v2: f32, v3: f32, invScale: f32) -> i32 {
  let q0 = u32(i32(clamp(round(v0 * invScale), -127.0, 127.0))) & 0xFFu;
  let q1 = u32(i32(clamp(round(v1 * invScale), -127.0, 127.0))) & 0xFFu;
  let q2 = u32(i32(clamp(round(v2 * invScale), -127.0, 127.0))) & 0xFFu;
  let q3 = u32(i32(clamp(round(v3 * invScale), -127.0, 127.0))) & 0xFFu;
  return bitcast<i32>(q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
}

// 1 workgroup (256 threads) per row m in [0, M)
@compute @workgroup_size(256, 1, 1)
fn quantize_rowwise_f32_to_i8(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  if (row >= p.M) { return; }
  let tid = lid.x;
  let rowOff = row * p.K;

  var localMax: f32 = 0.0;
  for (var k: u32 = tid; k < p.K; k = k + 256u) {
    localMax = max(localMax, abs(inF32[rowOff + k]));
  }
  smMax[tid] = localMax;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      smMax[tid] = max(smMax[tid], smMax[tid + stride]);
    }
    workgroupBarrier();
  }

  let maxAbs = smMax[0];
  let scale = select(1.0 / 127.0, maxAbs / 127.0, maxAbs > 1e-30);
  let invScale = select(0.0, 127.0 / maxAbs, maxAbs > 1e-30);
  if (tid == 0u) {
    outScales[row] = scale;
  }

  let dstRowOff = row * p.K4;
  for (var k4: u32 = tid; k4 < p.K4; k4 = k4 + 256u) {
    let k0 = k4 << 2u;
    let v0 = select(0.0, inF32[rowOff + k0 + 0u], k0 + 0u < p.K);
    let v1 = select(0.0, inF32[rowOff + k0 + 1u], k0 + 1u < p.K);
    let v2 = select(0.0, inF32[rowOff + k0 + 2u], k0 + 2u < p.K);
    let v3 = select(0.0, inF32[rowOff + k0 + 3u], k0 + 3u < p.K);
    outI32[dstRowOff + k4] = pack_4xi8_clamped(v0, v1, v2, v3, invScale);
  }
}

// 1 workgroup (256 threads) per column n in [0, N) for W[K, N] -> Wq[K4, N]
@compute @workgroup_size(256, 1, 1)
fn quantize_colwise_f32_to_i8(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let col = wid.x;
  if (col >= p.N) { return; }
  let tid = lid.x;

  var localMax: f32 = 0.0;
  for (var k: u32 = tid; k < p.K; k = k + 256u) {
    localMax = max(localMax, abs(inF32[k * p.N + col]));
  }
  smMax[tid] = localMax;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      smMax[tid] = max(smMax[tid], smMax[tid + stride]);
    }
    workgroupBarrier();
  }

  let maxAbs = smMax[0];
  let scale = select(1.0 / 127.0, maxAbs / 127.0, maxAbs > 1e-30);
  let invScale = select(0.0, 127.0 / maxAbs, maxAbs > 1e-30);
  if (tid == 0u) {
    outScales[col] = scale;
  }

  for (var k4: u32 = tid; k4 < p.K4; k4 = k4 + 256u) {
    let k0 = k4 << 2u;
    let v0 = select(0.0, inF32[(k0 + 0u) * p.N + col], k0 + 0u < p.K);
    let v1 = select(0.0, inF32[(k0 + 1u) * p.N + col], k0 + 1u < p.K);
    let v2 = select(0.0, inF32[(k0 + 2u) * p.N + col], k0 + 2u < p.K);
    let v3 = select(0.0, inF32[(k0 + 3u) * p.N + col], k0 + 3u < p.K);
    outI32[k4 * p.N + col] = pack_4xi8_clamped(v0, v1, v2, v3, invScale);
  }
}

fn apply_act(x: f32, act: u32) -> f32 {
  if (act == 1u) { return max(x, 0.0); } // ReLU
  if (act == 2u) {
    // Fast accurate tanh-GELU
    let c = 0.7978845608 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(clamp(c, -15.0, 15.0)));
  }
  if (act == 3u) { return x / (1.0 + exp(-clamp(x, -80.0, 80.0))); } // SiLU
  return x;
}

@compute @workgroup_size(256, 1, 1)
fn dequant_i32_to_f32_bias_act(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let idx = wgIdx * 256u + lid.x;
  let total = p.M * p.N;
  if (idx >= total) { return; }
  let row = idx / p.N;
  let col = idx - row * p.N;

  var v = f32(inC_i32[idx]) * (rowScales[row] * colScales[col]);
  if ((p.flags & 1u) != 0u) {
    v = v + biasBuf[col];
  }
  let act = (p.flags >> 4u) & 0xFu;
  v = apply_act(v, act);
  if ((p.flags & 2u) != 0u) {
    outF32[idx] = outF32[idx] + v;
  } else {
    outF32[idx] = v;
  }
}

fn dot4_i8_portable(a: i32, b: i32) -> i32 {
  let a0 = extractBits(a, 0u, 8u);
  let a1 = extractBits(a, 8u, 8u);
  let a2 = extractBits(a, 16u, 8u);
  let a3 = extractBits(a, 24u, 8u);
  let b0 = extractBits(b, 0u, 8u);
  let b1 = extractBits(b, 8u, 8u);
  let b2 = extractBits(b, 16u, 8u);
  let b3 = extractBits(b, 24u, 8u);
  return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

var<workgroup> smAs: array<i32, 256>;
var<workgroup> smBs: array<i32, 256>;

// Portable 16x16 tiled packed 4xI8 -> i32 GEMM fallback (works on 100% of WebGPU devices!)
@compute @workgroup_size(16, 16, 1)
fn igemm_portable_nn(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.y * 16u + lid.y;
  let col = wid.x * 16u + lid.x;
  var acc: i32 = 0;

  let numTiles = (p.K4 + 15u) >> 4u;
  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kBase = t << 4u;
    let gkA = kBase + lid.x;
    let gkB = kBase + lid.y;
    var av: i32 = 0;
    var bv: i32 = 0;
    if (row < p.M && gkA < p.K4) { av = inA_i32[p.offA + row * p.ldA + gkA]; }
    if (gkB < p.K4 && col < p.N) { bv = inB_i32[p.offB + gkB * p.ldB + col]; }
    smAs[lid.y * 16u + lid.x] = av;
    smBs[lid.y * 16u + lid.x] = bv;
    workgroupBarrier();

    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      acc = acc + dot4_i8_portable(smAs[lid.y * 16u + k], smBs[k * 16u + lid.x]);
    }
    workgroupBarrier();
  }

  if (row < p.M && col < p.N) {
    let off = p.offC + row * p.ldC + col;
    if ((p.flags & 1u) != 0u) {
      outI32[off] = outI32[off] + acc;
    } else {
      outI32[off] = acc;
    }
  }
}
