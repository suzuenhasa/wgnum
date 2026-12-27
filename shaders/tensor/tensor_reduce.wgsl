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
var<workgroup> sm_large: array<vec2<f32>, 256>;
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

// Delay restoration of the exponent until after alpha * reduction + beta * old.
// Either product can overflow even when the final answer is small or zero.
struct ScaledDf {
  value: vec2<f32>,
  exponent: i32,
}

fn rescale(value: vec2<f32>, shift: i32) -> vec2<f32> {
  if (shift == 0 || all(value == vec2<f32>(0.0))) { return value; }
  let first = clamp(shift, -126, 127);
  let second = clamp(shift - first, -126, 127);
  return (value * power_of_two(first)) * power_of_two(second);
}

// Leave headroom for Dekker's 4097 multiplier and the normalized scalar.
// Avoid shifting a large high word all the way to unity: its low word
// may be a small, separately representable term needed after cancellation.
fn product_shift(x: f32) -> i32 {
  let e = exponent_of(x);
  return e - clamp(e, -32, 108);
}

fn scaled_product(a: ScaledDf, s: f32) -> ScaledDf {
  if (s == 0.0 || all(a.value == vec2<f32>(0.0))) { return ScaledDf(vec2<f32>(0.0), 0); }
  if (s == 1.0) { return a; }
  let ea = product_shift(a.value.x);
  let es = exponent_of(s);
  let mantissa = s * power_of_two(-es);
  if (abs(mantissa) == 1.0) { return ScaledDf(a.value * mantissa, es + a.exponent); }
  let v = df_mul(a.value * power_of_two(-ea), df_from_f32(mantissa));
  return ScaledDf(v, ea + es + a.exponent);
}

fn scaled_add(a: ScaledDf, b: ScaledDf) -> ScaledDf {
  if (all(a.value == vec2<f32>(0.0))) { return b; }
  if (all(b.value == vec2<f32>(0.0))) { return a; }
  let peak = max(exponent_of(a.value.x) + a.exponent, exponent_of(b.value.x) + b.exponent);
  // Only remove enough high bits to make both terms and their sum safe.
  let e = max(peak - 124, 0);
  let v = df_add(rescale(a.value, a.exponent - e), rescale(b.value, b.exponent - e));
  return ScaledDf(v, e);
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
  // Squared terms use a shared scale before multiplication.
  if (is_sq) {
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
    factor = power_of_two(-shift);
    workgroupBarrier();
  }

  var large = vec2<f32>(0.0);
  var acc_df = vec2<f32>(0.0);
  var acc_f = select(-3.4028234663852886e38, 3.4028234663852886e38, rp.op == 3u);
  for (var k = tid; k < rp.k_red; k += 256u) {
    let v = source_value(base, k, strided);
    if (is_minmax) {
      acc_f = select(max(acc_f, v), min(acc_f, v), rp.op == 3u);
    } else if (is_sq) {
      let term = df_from_f32(v * factor);
      acc_df = df_add(acc_df, df_mul(term, term));
    } else if (abs(v) >= 0x1p94f) {
      // For sum and mean, keep large terms separate. Both accumulators
      // have 32 bits of headroom even at maximum K. Tiny terms never
      // inherit a large row's scale when the large terms cancel.
      large = df_add(large, df_from_f32(v * 0x1p-34f));
    } else {
      acc_df = df_add(acc_df, df_from_f32(v));
    }
  }
  if (rp.op <= 1u) { sm_large[tid] = large; }
  sm_df[tid] = acc_df;
  sm_f[tid] = acc_f;
  workgroupBarrier();
  for (var stride = 128u; stride != 0u; stride >>= 1u) {
    if (tid < stride) {
      if (is_minmax) {
        sm_f[tid] = select(max(sm_f[tid], sm_f[tid + stride]), min(sm_f[tid], sm_f[tid + stride]), rp.op == 3u);
      } else {
        sm_df[tid] = df_add(sm_df[tid], sm_df[tid + stride]);
        if (rp.op <= 1u) {
          let rhs = sm_large[tid + stride];
          if (any(rhs != vec2<f32>(0.0))) { sm_large[tid] = df_add(sm_large[tid], rhs); }
        }
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    var res = sm_df[0];
    if (rp.op <= 1u && any(sm_large[0] != vec2<f32>(0.0))) {
      let merged = scaled_add(ScaledDf(res, 0), ScaledDf(sm_large[0], 34));
      res = merged.value;
      shift = merged.exponent;
    }
    if (is_minmax) {
      res = df_from_f32(sm_f[0]);
    } else if (rp.op == 1u) {
      // Represent K exactly even beyond the 24-bit integer range of one f32.
      let count = max(rp.k_red, 1u);
      let denom = df_two_sum(f32(count & 0xffff0000u), f32(count & 65535u));
      let e = product_shift(res.x);
      res = df_div(res * power_of_two(-e), denom);
      shift += e;
    } else if (rp.op == 4u) {
      res = df_sqrt(res);
    } else if (rp.op == 5u) {
      shift *= 2;
    }
    var total = scaled_product(ScaledDf(res, shift), rp.alpha_f32);
    if (rp.beta_f32 != 0.0) {
      let prior = dst_df64[row];
      let old = select(df_from_f32(dst[row]), prior, any(prior != vec2<f32>(0.0)));
      total = scaled_add(total, scaled_product(ScaledDf(old, 0), rp.beta_f32));
    }
    let out_df = rescale(total.value, total.exponent);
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
