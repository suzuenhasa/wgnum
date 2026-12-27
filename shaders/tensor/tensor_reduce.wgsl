// ============================================================================
// wgTENSOR — Arbitrary-Axis N-D Reduction with df64 Knuth TwoSum!
// NVIDIA cuTENSOR 2.0 `cutensorReduce` Parity
//
// Prepend: `core/df64.wgsl`
// Reduces an arbitrary tensor reshaped/strided into [M_out, K_red]:
//   - op == 0: Sum (df64 Knuth TwoSum!)
//   - op == 1: Mean (df64 Sum / K_red!)
//   - op == 2: Max
//   - op == 3: Min
//   - op == 4: L2 Norm (sqrt(df64 sum of squares!))
//   - op == 5: SumSq
//
// Entry points:
//   - reduce_contig:    Fast coalesced 2D reduction [M_out, K_red] -> [M_out]
//   - reduce_strided_nd: General N-D strided reduction across any subset of axes!
// ============================================================================

struct ReduceParams {
  m_out: u32,
  k_red: u32,
  op: u32,
  alpha_f32: f32,
  beta_f32: f32,
  out_rank: u32,
  red_rank: u32,
  df_zero: f32,
  out_shape: vec4<u32>,
  out_in_stride: vec4<u32>,
  red_shape: vec4<u32>,
  red_in_stride: vec4<u32>,
}

@group(0) @binding(0) var<uniform> rp: ReduceParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_df64: array<vec2<f32>>;

var<workgroup> sm_df: array<vec2<f32>, 256>;
var<workgroup> sm_f: array<f32, 256>;

// Use exact powers of two to bring very large or small operands into the
// range where the FP32 intermediate products in Dekker splitting are safe.
fn exponent_of(x: f32) -> i32 {
  return clamp(i32((bitcast<u32>(abs(x)) >> 23u) & 255u) - 127, -126, 126);
}

fn power_of_two(e: i32) -> f32 {
  // Callers keep e in [-126, 127] so the scale itself is always normal.
  return bitcast<f32>(u32(e + 127) << 23u);
}

fn scaled_product(a: vec2<f32>, s: f32, shift: i32) -> vec2<f32> {
  if (s == 0.0 || (a.x == 0.0 && a.y == 0.0)) { return vec2<f32>(0.0); }
  if (shift == 0 && s == 1.0) { return a; }
  let ea = exponent_of(a.x);
  let es = exponent_of(s);
  let v = df_mul(a * power_of_two(-ea), df_from_f32(s * power_of_two(-es)));
  let e = ea + es + shift;
  // Split the rescaling for subnormal or out-of-range powers.
  let hi = clamp(e, -126, 127);
  let lo = clamp(e - hi, -126, 127);
  return (v * power_of_two(hi)) * power_of_two(lo);
}

fn nd_offset(index: u32, rank: u32, shape: vec4<u32>, strides: vec4<u32>) -> u32 {
  var rem = index;
  var offset = 0u;
  for (var d = i32(rank) - 1; d >= 0; d--) {
    let dim = shape[u32(d)];
    let q = rem / dim;
    offset += (rem - q * dim) * strides[u32(d)];
    rem = q;
  }
  return offset;
}

fn source_value(base: u32, k: u32, strided: bool) -> f32 {
  if (!strided) { return src[base + k]; }
  return src[base + nd_offset(k, rp.red_rank, rp.red_shape, rp.red_in_stride)];
}

fn reduce_row(row: u32, tid: u32, strided: bool) {
  df_init(rp.df_zero, 1.0 + rp.df_zero);
  if (row >= rp.m_out) { return; }
  var base = row * rp.k_red;
  if (strided) {
    base = nd_offset(row, rp.out_rank, rp.out_shape, rp.out_in_stride);
  }
  let is_minmax = rp.op == 2u || rp.op == 3u;
  let is_sq = rp.op == 4u || rp.op == 5u;
  var shift = 0;
  var factor = 1.0;
  // Means can overflow before division, and norms before the square root.
  // Only these modes and sum of squares need a magnitude pass. Reuse sm_f.
  if (rp.op == 1u || is_sq) {
    var peak = 0.0;
    for (var k = tid; k < rp.k_red; k += 256u) {
      peak = max(peak, abs(source_value(base, k, strided)));
    }
    sm_f[tid] = peak;
    workgroupBarrier();
    for (var stride = 128u; stride != 0u; stride >>= 1u) {
      if (tid < stride) { sm_f[tid] = max(sm_f[tid], sm_f[tid + stride]); }
      workgroupBarrier();
    }
    shift = exponent_of(sm_f[0]);
    // For the mean, reserve room for up to 32 bits of growth while
    // preserving small addends in rows with cancellation. Normalize once
    // more after summation so the quotient is safe for Dekker splitting.
    if (rp.op == 1u) { shift = min(shift, 0) + max(shift - 92, 0); }
    factor = power_of_two(-shift);
    workgroupBarrier();
  }

  var acc_df = vec2<f32>(0.0);
  var acc_f = select(-3.4028234663852886e38, 3.4028234663852886e38, rp.op == 3u);
  for (var k = tid; k < rp.k_red; k += 256u) {
    let v = source_value(base, k, strided);
    if (is_minmax) {
      acc_f = select(max(acc_f, v), min(acc_f, v), rp.op == 3u);
    } else {
      var term = df_from_f32(v * factor);
      if (is_sq) { term = df_mul(term, term); }
      acc_df = df_add(acc_df, term);
    }
  }
  sm_df[tid] = acc_df;
  sm_f[tid] = acc_f;
  workgroupBarrier();
  for (var stride = 128u; stride != 0u; stride >>= 1u) {
    if (tid < stride) {
      if (is_minmax) {
        sm_f[tid] = select(max(sm_f[tid], sm_f[tid + stride]), min(sm_f[tid], sm_f[tid + stride]), rp.op == 3u);
      } else {
        sm_df[tid] = df_add(sm_df[tid], sm_df[tid + stride]);
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    var res = sm_df[0];
    if (is_minmax) {
      res = df_from_f32(sm_f[0]);
    } else if (rp.op == 1u) {
      // Represent K exactly even beyond the 24-bit integer range of one f32.
      let count = max(rp.k_red, 1u);
      let denom = df_two_sum(f32(count & 0xffff0000u), f32(count & 65535u));
      let e = exponent_of(res.x);
      res = df_div(res * power_of_two(-e), denom);
      shift += e;
    } else if (rp.op == 4u) {
      res = df_sqrt(res);
    } else if (rp.op == 5u) {
      shift *= 2;
    }
    var out_df = scaled_product(res, rp.alpha_f32, shift);
    if (rp.beta_f32 != 0.0) {
      let prior = dst_df64[row];
      let old = select(df_from_f32(dst[row]), prior, any(prior != vec2<f32>(0.0)));
      out_df = df_add(out_df, scaled_product(old, rp.beta_f32, 0));
    }
    dst[row] = out_df.x + out_df.y;
    dst_df64[row] = out_df;
  }
}

@compute @workgroup_size(256)
fn reduce_contig(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) grid: vec3<u32>
) {
  reduce_row(wgid.y * grid.x + wgid.x, lid.x, false);
}

@compute @workgroup_size(256)
fn reduce_strided_nd(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) grid: vec3<u32>
) {
  reduce_row(wgid.y * grid.x + wgid.x, lid.x, true);
}
