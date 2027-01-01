// ============================================================================
// wgnum Core — High-Level Array Operations (`array_ops.wgsl`)
// Powers `@suzuenhasa/wgnum/np` and `@suzuenhasa/wgnum/scipy`!
//
// Strictly <= 2 KiB SMEM, <= 6 storage buffers, 0 cross-workgroup spin-waits,
// 2D-grid-safe (> 65,535 workgroups), 100% Tint-uniformity compliant!
//
// Entry points:
//   1. fill_f32            : op=0 constant fill | op=1 arange/linspace (val0 + i * val1)
//   2. fill_u32            : op=0 constant fill | op=1 arange u32 (p2 + i * p3)
//   3a. eye_f32            : eye(rows, cols, k) (no input buffer needed!)
//   3b. diag_tri_f32       : op=1 diag_from_vec | 2 diag_extract | 3 tril | 4 triu
//   4. unary_f32           : 36 unary & complex-extract ufuncs (neg..erf/erfc/gammaln/c64)
//   5. binary_broadcast_f32: rank 1..8 broadcasted binary ops, comparisons, where, cmul
//   6. slice_copy_nd_f32   : general N-D strided slice / concatenate / stack copy
//   7a. cast_to_u32        : op=0 f32->u32 | 1 f32->i32(bits) | 2 f32!=0->1u/0u
//   7b. cast_to_f32        : op=0 u32->f32 | 1 i32(bits)->f32
//   8. argmax_argmin_rows  : signed argmax (op=0) & argmin (op=1) across [M_out, K_red]
//   9. cumsum_rows_f32     : arbitrary-length cumsum (op=0) & cumprod (op=1) per row
//  10. cubic_spline_eval   : batched natural cubic spline evaluation (from gtsv2 M coeffs)
// ============================================================================

struct ArrayOpsParams {
  total: u32,       // total output elements (or M_out for row kernels)
  op: u32,          // operation selector
  p2: u32,          // rows / K_red / K_len / start_u32 / rank
  p3: u32,          // cols / step_u32 / diag_k (bitcast i32) / in_offset
  p4: u32,          // out_offset / batch / n_knots
  p5: u32,          // extra param (n_queries, etc.)
  val0: f32,        // scalar param 0 (fill val, start, clip lo, pow exp, alpha)
  val1: f32,        // scalar param 1 (step, clip hi, beta)
  shape0: vec4<u32>,
  shape1: vec4<u32>,
  strA0: vec4<u32>,
  strA1: vec4<u32>,
  strB0: vec4<u32>,
  strB1: vec4<u32>,
  strC0: vec4<u32>,
  strC1: vec4<u32>,
}

@group(0) @binding(0) var<uniform> ap: ArrayOpsParams;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;
@group(0) @binding(3) var<storage, read> in_c: array<f32>;
@group(0) @binding(4) var<storage, read> in_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_u32: array<u32>;

// 2 KiB total SMEM (<< 16 KiB WebGPU baseline)
var<workgroup> sm_val: array<f32, 256>;
var<workgroup> sm_idx: array<u32, 256>;

fn _get8(v0: vec4<u32>, v1: vec4<u32>, i: u32) -> u32 {
  switch (i) {
    case 0u: { return v0.x; }
    case 1u: { return v0.y; }
    case 2u: { return v0.z; }
    case 3u: { return v0.w; }
    case 4u: { return v1.x; }
    case 5u: { return v1.y; }
    case 6u: { return v1.z; }
    default: { return v1.w; }
  }
}

// Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7 across all f32)
fn _erf_f32(x: f32) -> f32 {
  let s = select(-1.0, 1.0, x >= 0.0);
  let ax = abs(x);
  if (ax > 5.5) { return s; }
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return s * (1.0 - poly * exp(-ax * ax));
}

// Lanczos g=5 approximation for lgamma(x), x > 0 (accurate to < 5e-7)
fn _gammaln_f32(x_in: f32) -> f32 {
  let x = x_in - 1.0;
  var acc = 1.000000000190015;
  acc = acc + 76.18009172947146 / (x + 1.0);
  acc = acc - 86.50532032941677 / (x + 2.0);
  acc = acc + 24.01409824083091 / (x + 3.0);
  acc = acc - 1.231739572450155 / (x + 4.0);
  acc = acc + 0.001208650973866179 / (x + 5.0);
  acc = acc - 0.000005395239384953 / (x + 6.0);
  let t = x + 5.5;
  return 0.9189385332046727 + (x + 0.5) * log(t) - t + log(acc);
}

// 1. Constant fill (op=0) or arange/linspace (op=1: val0 + i * val1)
@compute @workgroup_size(256)
fn fill_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  if (ap.op == 0u) {
    out_f32[i] = ap.val0;
  } else {
    out_f32[i] = fma(f32(i), ap.val1, ap.val0);
  }
}

// 2. Constant u32 fill (op=0) or arange u32 (op=1: p2 + i * p3)
@compute @workgroup_size(256)
fn fill_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  if (ap.op == 0u) {
    out_u32[i] = ap.p2;
  } else {
    out_u32[i] = ap.p2 + i * ap.p3;
  }
}

// 3a. Identity matrix eye(rows, cols, k) — zero input buffer required
@compute @workgroup_size(256)
fn eye_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  let cols = ap.p3;
  let k = bitcast<i32>(ap.p4);
  let r = i / cols;
  let c = i - r * cols;
  out_f32[i] = select(0.0, 1.0, i32(c) - i32(r) == k);
}

// 3b. Matrix diagonal & triangle helpers: op=1 diag_from_vec | 2 diag_extract | 3 tril | 4 triu
//     p2 = rows, p3 = cols, p4 = bitcast<u32>(k_diag)
@compute @workgroup_size(256)
fn diag_tri_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  let rows = ap.p2;
  let cols = ap.p3;
  let k = bitcast<i32>(ap.p4);

  if (ap.op == 2u) {
    let r = select(u32(-k) + i, i, k >= 0);
    let c = select(i, u32(k) + i, k >= 0);
    if (r < rows && c < cols) {
      out_f32[i] = in_a[r * cols + c];
    }
    return;
  }

  let r = i / cols;
  let c = i - r * cols;
  let diff = i32(c) - i32(r);
  if (ap.op == 1u) {
    if (diff == k) {
      let vi = select(c, r, k >= 0);
      out_f32[i] = in_a[vi];
    } else {
      out_f32[i] = 0.0;
    }
  } else if (ap.op == 3u) {
    out_f32[i] = select(0.0, in_a[i], diff <= k);
  } else {
    out_f32[i] = select(0.0, in_a[i], diff >= k);
  }
}

// 4. Unary ufuncs & complex (c64) helpers
@compute @workgroup_size(256)
fn unary_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  let op = ap.op;

  if (op == 31u) {
    // real_to_c64: pack real f32[i] -> interleaved [re, 0.0]
    out_f32[2u * i] = in_a[i];
    out_f32[2u * i + 1u] = 0.0;
    return;
  }
  if (op == 32u) { out_f32[i] = in_a[2u * i]; return; }
  if (op == 33u) { out_f32[i] = in_a[2u * i + 1u]; return; }
  if (op == 34u) {
    let re = in_a[2u * i];
    let im = in_a[2u * i + 1u];
    out_f32[i] = sqrt(fma(re, re, im * im));
    return;
  }
  if (op == 35u) {
    out_f32[2u * i] = in_a[2u * i];
    out_f32[2u * i + 1u] = -in_a[2u * i + 1u];
    return;
  }

  let x = in_a[i];
  var y = x;
  switch (op) {
    case 0u:  { y = -x; }
    case 1u:  { y = abs(x); }
    case 2u:  { y = sqrt(x); }
    case 3u:  { y = inverseSqrt(x); }
    case 4u:  { y = x * x; }
    case 5u:  { y = 1.0 / x; }
    case 6u:  { y = exp(x); }
    case 7u:  { y = exp2(x); }
    case 8u:  {
      // Accurate expm1(x) near 0 via 4-term Taylor when |x| < 1e-3
      y = select(exp(x) - 1.0, x * (1.0 + x * (0.5 + x * (0.16666667 + x * 0.041666668))), abs(x) < 1e-3);
    }
    case 9u:  { y = log(x); }
    case 10u: { y = log2(x); }
    case 11u: { y = log(x) * 0.4342944819032518; }
    case 12u: {
      // Accurate log1p(x) near 0
      y = select(log(1.0 + x), x * (1.0 - x * (0.5 - x * (0.33333334 - x * 0.25))), abs(x) < 1e-3);
    }
    case 13u: { y = floor(x); }
    case 14u: { y = ceil(x); }
    case 15u: { y = round(x); }
    case 16u: { y = trunc(x); }
    case 17u: { y = sign(x); }
    case 18u: { y = clamp(x, ap.val0, ap.val1); }
    case 19u: { y = sinh(x); }
    case 20u: { y = cosh(x); }
    case 21u: { y = tanh(x); }
    case 22u: { y = asinh(x); }
    case 23u: { y = acosh(x); }
    case 24u: { y = atanh(x); }
    case 25u: { y = _erf_f32(x); }
    case 26u: { y = 1.0 - _erf_f32(x); }
    case 27u: { y = 1.0 / (1.0 + exp(-x)); }
    case 28u: { y = _gammaln_f32(x); }
    case 29u: { y = pow(x, ap.val0); }
    case 30u: { y = fma(x, ap.val0, ap.val1); }
    default:  { y = x; }
  }
  out_f32[i] = y;
}

// 5. Rank 1..8 Broadcasted Binary, Comparison, Ternary `where`, & Complex Multiply
//    p2 = rank, op = 0..16
@compute @workgroup_size(256)
fn binary_broadcast_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= ap.total) { return; }
  let op = ap.op;

  if (op == 15u || op == 16u) {
    // Complex elementwise multiply (15: a * b, 16: a * conj(b)) with optional batch broadcast on B (p3 = b_len_complex)
    let b_idx = select(idx, idx % ap.p3, ap.p3 > 0u);
    let ar = in_a[2u * idx];     let ai = in_a[2u * idx + 1u];
    let br = in_b[2u * b_idx];   let bi_raw = in_b[2u * b_idx + 1u];
    let bi = select(bi_raw, -bi_raw, op == 16u);
    out_f32[2u * idx]      = fma(ar, br, -ai * bi);
    out_f32[2u * idx + 1u] = fma(ar, bi,  ai * br);
    return;
  }

  let rank = ap.p2;
  var rem = idx;
  var offA: u32 = 0u;
  var offB: u32 = 0u;
  var offC: u32 = 0u;
  var d = i32(rank) - 1;
  loop {
    if (d < 0) { break; }
    let ud = u32(d);
    let dim = _get8(ap.shape0, ap.shape1, ud);
    let q = rem / dim;
    let coord = rem - q * dim;
    rem = q;
    offA = offA + coord * _get8(ap.strA0, ap.strA1, ud);
    offB = offB + coord * _get8(ap.strB0, ap.strB1, ud);
    offC = offC + coord * _get8(ap.strC0, ap.strC1, ud);
    d = d - 1;
  }

  let a = in_a[offA];
  let b = in_b[offB];
  var y: f32 = 0.0;
  switch (op) {
    case 0u:  { y = a + b; }
    case 1u:  { y = a - b; }
    case 2u:  { y = a * b; }
    case 3u:  { y = a / b; }
    case 4u:  { y = pow(a, b); }
    case 5u:  { y = a - trunc(a / b) * b; }
    case 6u:  { y = max(a, b); }
    case 7u:  { y = min(a, b); }
    case 8u:  { y = select(0.0, 1.0, a == b); }
    case 9u:  { y = select(0.0, 1.0, a != b); }
    case 10u: { y = select(0.0, 1.0, a < b); }
    case 11u: { y = select(0.0, 1.0, a <= b); }
    case 12u: { y = select(0.0, 1.0, a > b); }
    case 13u: { y = select(0.0, 1.0, a >= b); }
    case 14u: { y = select(in_c[offC], b, a != 0.0); }
    default:  { y = a + b; }
  }
  out_f32[idx] = y;
}

// 6. General N-D strided slice / concatenate / stack copy (rank 1..8)
//    p2 = rank, p3 = in_base_offset, p4 = out_base_offset
//    shape = copy box shape, strA = input strides, strB = output strides
@compute @workgroup_size(256)
fn slice_copy_nd_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= ap.total) { return; }
  let rank = ap.p2;
  var rem = idx;
  var src_off: u32 = ap.p3;
  var dst_off: u32 = ap.p4;
  var d = i32(rank) - 1;
  loop {
    if (d < 0) { break; }
    let ud = u32(d);
    let dim = _get8(ap.shape0, ap.shape1, ud);
    let q = rem / dim;
    let coord = rem - q * dim;
    rem = q;
    src_off = src_off + coord * _get8(ap.strA0, ap.strA1, ud);
    dst_off = dst_off + coord * _get8(ap.strB0, ap.strB1, ud);
    d = d - 1;
  }
  out_f32[dst_off] = in_a[src_off];
}

// 7a. Cast f32 -> u32 / i32(bits) / bool flag (op=0 f32->u32 | 1 f32->i32 | 2 f32!=0 -> 1u/0u)
@compute @workgroup_size(256)
fn cast_to_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  if (ap.op == 0u) {
    out_u32[i] = u32(in_a[i]);
  } else if (ap.op == 1u) {
    out_u32[i] = bitcast<u32>(i32(in_a[i]));
  } else {
    out_u32[i] = select(0u, 1u, in_a[i] != 0.0);
  }
}

// 7b. Cast u32 / i32(bits) -> f32 (op=0 u32->f32 | 1 i32->f32)
@compute @workgroup_size(256)
fn cast_to_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= ap.total) { return; }
  if (ap.op == 0u) {
    out_f32[i] = f32(in_u32[i]);
  } else {
    out_f32[i] = f32(bitcast<i32>(in_u32[i]));
  }
}

// 8. Signed argmax (op=0) / argmin (op=1) across rows [M_out, K_red] -> out_u32[M_out]
//    Deterministic lowest-index tie-breaking. 1 workgroup per output row.
@compute @workgroup_size(256)
fn argmax_argmin_rows(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.y * nwg.x + wid.x;
  let m_out = ap.total;
  let k_red = ap.p2;
  let is_min = ap.op != 0u;
  if (row >= m_out) { return; }

  let tid = lid.x;
  let base = row * k_red;
  var best_v: f32 = select(-3.4028234e38, 3.4028234e38, is_min);
  var best_i: u32 = 0u;
  var has_val = false;

  var k = tid;
  while (k < k_red) {
    let v = in_a[base + k];
    if (!has_val) {
      best_v = v;
      best_i = k;
      has_val = true;
    } else {
      let better = select(v > best_v, v < best_v, is_min);
      if (better || (v == best_v && k < best_i)) {
        best_v = v;
        best_i = k;
      }
    }
    k = k + 256u;
  }

  sm_val[tid] = best_v;
  sm_idx[tid] = select(0xFFFFFFFFu, best_i, has_val);
  workgroupBarrier();

  var step: u32 = 128u;
  while (step > 0u) {
    if (tid < step) {
      let i0 = sm_idx[tid];
      let i1 = sm_idx[tid + step];
      if (i1 != 0xFFFFFFFFu) {
        let v0 = sm_val[tid];
        let v1 = sm_val[tid + step];
        let better = select(v1 > v0, v1 < v0, is_min);
        if (i0 == 0xFFFFFFFFu || better || (v1 == v0 && i1 < i0)) {
          sm_val[tid] = v1;
          sm_idx[tid] = i1;
        }
      }
    }
    workgroupBarrier();
    step = step >> 1u;
  }

  if (tid == 0u) {
    out_u32[row] = select(sm_idx[0], 0u, sm_idx[0] == 0xFFFFFFFFu);
  }
}

// 9. Arbitrary-length inclusive cumsum (op=0) & cumprod (op=1) per row [M_out, K_len]
//    1 workgroup per row; chunks of 256 via Hillis-Steele / Blelloch scan + uniform carry.
@compute @workgroup_size(256)
fn cumsum_rows_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.y * nwg.x + wid.x;
  let m_out = ap.total;
  let k_len = ap.p2;
  let is_prod = ap.op != 0u;
  if (row >= m_out) { return; }

  let tid = lid.x;
  let base = row * k_len;
  let id_val = select(0.0, 1.0, is_prod);
  var carry = id_val;
  let chunks = (k_len + 255u) >> 8u;

  for (var ch: u32 = 0u; ch < chunks; ch = ch + 1u) {
    let col = ch * 256u + tid;
    sm_val[tid] = select(id_val, in_a[base + col], col < k_len);
    workgroupBarrier();

    // Up-sweep / Hillis-Steele inclusive scan inside 256-thread workgroup
    var off: u32 = 1u;
    while (off < 256u) {
      var prev = id_val;
      if (tid >= off) {
        prev = sm_val[tid - off];
      }
      workgroupBarrier();
      if (tid >= off) {
        sm_val[tid] = select(sm_val[tid] + prev, sm_val[tid] * prev, is_prod);
      }
      workgroupBarrier();
      off = off << 1u;
    }

    let val = select(sm_val[tid] + carry, sm_val[tid] * carry, is_prod);
    if (col < k_len) {
      out_f32[base + col] = val;
    }
    carry = select(sm_val[255] + carry, sm_val[255] * carry, is_prod);
    workgroupBarrier();
  }
}

// 10. Batched Natural Cubic Spline Evaluator (from gtsv2 second derivatives M!)
//     in_a = knots x[n_knots] (strictly increasing)
//     in_b = spline values y[batch * n_knots]
//     in_c = second derivatives M[batch * n_knots]
//     in_u32 = bitcast query points xq[n_queries] (f32 bits!)
//     out_f32 = evaluated yq[batch * n_queries]
//     p2 = n_knots, p3 = n_queries, p4 = batch
@compute @workgroup_size(256)
fn cubic_spline_eval(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  let n_knots = ap.p2;
  let n_q = ap.p3;
  let batch = ap.p4;
  if (idx >= batch * n_q || n_knots < 2u) { return; }

  let b = idx / n_q;
  let qi = idx - b * n_q;
  let xq = bitcast<f32>(in_u32[qi]);

  // Binary search for interval [lo, lo + 1] (clamps cleanly to first/last segment for extrapolation)
  var lo: u32 = 0u;
  var hi: u32 = n_knots - 2u;
  while (lo < hi) {
    let mid = (lo + hi + 1u) >> 1u;
    if (in_a[mid] <= xq) {
      lo = mid;
    } else {
      hi = mid - 1u;
    }
  }

  let x0 = in_a[lo];
  let x1 = in_a[lo + 1u];
  let h = x1 - x0;
  let dx0 = x1 - xq;
  let dx1 = xq - x0;
  let row_off = b * n_knots;
  let y0 = in_b[row_off + lo];
  let y1 = in_b[row_off + lo + 1u];
  let m0 = in_c[row_off + lo];
  let m1 = in_c[row_off + lo + 1u];

  let inv_6h = 1.0 / (6.0 * h);
  let term0 = m0 * dx0 * dx0 * dx0 * inv_6h;
  let term1 = m1 * dx1 * dx1 * dx1 * inv_6h;
  let term2 = (y0 / h - m0 * h * 0.16666667) * dx0;
  let term3 = (y1 / h - m1 * h * 0.16666667) * dx1;
  out_f32[idx] = term0 + term1 + term2 + term3;
}
