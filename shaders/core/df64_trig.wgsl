// ============================================================================
// wgnum Core — 48-Bit Double-Float (df64 = vec2<f32>) Exact Trigonometry
// ============================================================================
// Prepends `core/df64.wgsl`. Callers MUST call `df_init(u0, u1)` once in their
// compute entry point before calling any `df_*` trig routine.
//
// Delivers ~44-48 bits (~13-14.4 decimal digits / sub-milliarcsecond < 0.0001")
// with ZERO SFU trig calls and 100% cross-vendor portability (Dekker-safe on
// SwiftShader, ARM Valhall, Apple Metal, AMD RDNA, Intel & NVIDIA)!
//   - `df_sincos(x) -> vec4<f32>` (sin.hi, sin.lo, cos.hi, cos.lo)
//   - `df_sin(x)`, `df_cos(x)`, `df_tan(x)`
//   - `df_atan(x)`, `df_atan2(y, x)` (scale-invariant across 60 decades: 1e-30..1e30!)
//   - `df_asin(x)`, `df_acos(x)` (cancellation-free all the way to |x| = 1 - 1e-13!)
// ============================================================================

// Exact 72-bit 3-limb decompositions of pi & pi/2 (residual < 2.2e-23):
const DF_PI: vec2<f32> = vec2<f32>(3.141592741e+00, -8.742277657e-08);
const DF_PIO2: vec2<f32> = vec2<f32>(1.570796371e+00, -4.371138829e-08);
const DF_PIO2_0: f32 =  1.570796371e+00;
const DF_PIO2_1: f32 = -4.371138829e-08;
const DF_PIO2_2: f32 = -1.715124510e-15;
const DF_TWO_OVER_PI: f32 = 6.366197467e-01;

// Exact df64 Taylor coefficients for sin(t) & cos(t) on |t| <= pi/8 (~0.3927):
// (pi/8)^15 / 15! = 5.9e-19 << 2^-48 -> full 48-bit accuracy!
const DF_SIN_C1: vec2<f32> = vec2<f32>(-1.666666716e-01,  4.967053879e-09);
const DF_SIN_C2: vec2<f32> = vec2<f32>( 8.333333768e-03, -4.346172033e-10);
const DF_SIN_C3: vec2<f32> = vec2<f32>(-1.984127011e-04,  2.725596875e-12);
const DF_SIN_C4: vec2<f32> = vec2<f32>( 2.755731884e-06,  3.793571224e-14);
const DF_SIN_C5: vec2<f32> = vec2<f32>(-2.505210794e-08, -4.417623045e-16);
const DF_SIN_C6: vec2<f32> = vec2<f32>( 1.605904437e-10, -5.352526512e-18);

const DF_COS_C1: vec2<f32> = vec2<f32>(-5.000000000e-01,  0.000000000e+00);
const DF_COS_C2: vec2<f32> = vec2<f32>( 4.166666791e-02, -1.241763470e-09);
const DF_COS_C3: vec2<f32> = vec2<f32>(-1.388888923e-03,  3.363109444e-11);
const DF_COS_C4: vec2<f32> = vec2<f32>( 2.480158764e-05, -3.406996094e-13);
const DF_COS_C5: vec2<f32> = vec2<f32>(-2.755731998e-07,  7.575112209e-15);
const DF_COS_C6: vec2<f32> = vec2<f32>( 2.087675588e-09,  1.108283981e-16);

// Exact df64 alternating series coefficients for atan(u) on |u| <= tan(pi/16) (~0.1989):
// (0.1989)^21 / 21 = 8.6e-17 << 2^-48 -> full 48-bit accuracy!
const DF_ATAN_C1: vec2<f32> = vec2<f32>(-3.333333433e-01,  9.934107759e-09);
const DF_ATAN_C2: vec2<f32> = vec2<f32>( 2.000000030e-01, -2.980232283e-09);
const DF_ATAN_C3: vec2<f32> = vec2<f32>(-1.428571492e-01,  6.386212004e-09);
const DF_ATAN_C4: vec2<f32> = vec2<f32>( 1.111111119e-01, -8.278422947e-10);
const DF_ATAN_C5: vec2<f32> = vec2<f32>(-9.090909362e-02,  2.709302116e-09);
const DF_ATAN_C6: vec2<f32> = vec2<f32>( 7.692307979e-02, -2.865607973e-09);
const DF_ATAN_C7: vec2<f32> = vec2<f32>(-6.666667014e-02,  3.476937627e-09);
const DF_ATAN_C8: vec2<f32> = vec2<f32>( 5.882352963e-02, -2.191347243e-10);
const DF_ATAN_C9: vec2<f32> = vec2<f32>(-5.263157934e-02,  3.921358238e-10);

// 48-bit simultaneous (sin(x), cos(x)) packed as vec4(sin.hi, sin.lo, cos.hi, cos.lo).
fn df_sincos(x: vec2<f32>) -> vec4<f32> {
  if (x.x == 0.0 && x.y == 0.0) {
    return vec4<f32>(0.0, 0.0, 1.0, 0.0);
  }
  let qf = round(x.x * DF_TWO_OVER_PI);
  let qi = i32(qf);
  // 72-bit range reduction r = x - q * (PIO2_0 + PIO2_1 + PIO2_2)
  var r = df_sub(x, df_two_prod(qf, DF_PIO2_0));
  r = df_sub(r, df_two_prod(qf, DF_PIO2_1));
  r = df_sub(r, df_two_prod(qf, DF_PIO2_2));

  // Halve once -> |t| <= pi/8 (~0.3927)
  let t = vec2<f32>(r.x * 0.5, r.y * 0.5);
  let t2 = df_mul(t, t);

  var ps = DF_SIN_C6;
  ps = df_add(DF_SIN_C5, df_mul(t2, ps));
  ps = df_add(DF_SIN_C4, df_mul(t2, ps));
  ps = df_add(DF_SIN_C3, df_mul(t2, ps));
  ps = df_add(DF_SIN_C2, df_mul(t2, ps));
  ps = df_add(DF_SIN_C1, df_mul(t2, ps));
  let st = df_add(t, df_mul(df_mul(t, t2), ps));

  var pc = DF_COS_C6;
  pc = df_add(DF_COS_C5, df_mul(t2, pc));
  pc = df_add(DF_COS_C4, df_mul(t2, pc));
  pc = df_add(DF_COS_C3, df_mul(t2, pc));
  pc = df_add(DF_COS_C2, df_mul(t2, pc));
  pc = df_add(DF_COS_C1, df_mul(t2, pc));
  let ct = df_add(vec2<f32>(1.0, 0.0), df_mul(t2, pc));

  // Double-angle reconstruction: sin(2t) = 2*st*ct, cos(2t) = ct^2 - st^2
  let stct = df_mul(st, ct);
  let s = vec2<f32>(stct.x * 2.0, stct.y * 2.0);
  let c = df_sub(df_mul(ct, ct), df_mul(st, st));

  let quad = u32(qi) & 3u;
  if (quad == 0u) { return vec4<f32>(s, c); }
  if (quad == 1u) { return vec4<f32>(c, df_neg(s)); }
  if (quad == 2u) { return vec4<f32>(df_neg(s), df_neg(c)); }
  return vec4<f32>(df_neg(c), s);
}

fn df_sin(x: vec2<f32>) -> vec2<f32> {
  return df_sincos(x).xy;
}

fn df_cos(x: vec2<f32>) -> vec2<f32> {
  return df_sincos(x).zw;
}

fn df_tan(x: vec2<f32>) -> vec2<f32> {
  let sc = df_sincos(x);
  if (abs(sc.z) <= 1e-30) {
    return vec2<f32>(select(1e30, -1e30, sc.x < 0.0), 0.0);
  }
  return df_div(sc.xy, sc.zw);
}

fn _df_atan_unit(t: vec2<f32>) -> vec2<f32> {
  // Double half-angle reduction: t in [0, 1] -> u in [0, tan(pi/16) ~= 0.1989]
  let one = vec2<f32>(1.0, 0.0);
  var u = df_div(t, df_add(one, df_sqrt(df_add(one, df_mul(t, t)))));
  u = df_div(u, df_add(one, df_sqrt(df_add(one, df_mul(u, u)))));
  let u2 = df_mul(u, u);

  var p = DF_ATAN_C9;
  p = df_add(DF_ATAN_C8, df_mul(u2, p));
  p = df_add(DF_ATAN_C7, df_mul(u2, p));
  p = df_add(DF_ATAN_C6, df_mul(u2, p));
  p = df_add(DF_ATAN_C5, df_mul(u2, p));
  p = df_add(DF_ATAN_C4, df_mul(u2, p));
  p = df_add(DF_ATAN_C3, df_mul(u2, p));
  p = df_add(DF_ATAN_C2, df_mul(u2, p));
  p = df_add(DF_ATAN_C1, df_mul(u2, p));
  let res = df_add(u, df_mul(df_mul(u, u2), p));
  return vec2<f32>(res.x * 4.0, res.y * 4.0);
}

// 48-bit atan2(y, x) in [-pi, pi] (power-of-2 scaled for full 60-decade Dekker safety!).
fn df_atan2(y: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
  var ay = df_abs(y);
  var ax = df_abs(x);
  if (ax.x == 0.0 && ay.x == 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  if (ax.x == 0.0) {
    return select(DF_PIO2, df_neg(DF_PIO2), y.x < 0.0);
  }
  if (ay.x == 0.0) {
    return select(vec2<f32>(0.0, 0.0), DF_PI, x.x < 0.0);
  }

  // Exact power-of-2 scaling keeps Dekker Veltkamp splits safe across 1e-30..1e30!
  let max_m = max(ax.x, ay.x);
  if (max_m > 1e15) {
    let sc = 5.421010862e-20; // 2^-64
    ax = vec2<f32>(ax.x * sc, ax.y * sc);
    ay = vec2<f32>(ay.x * sc, ay.y * sc);
  } else if (max_m < 1e-15) {
    let sc = 1.844674407e+19; // 2^+64
    ax = vec2<f32>(ax.x * sc, ax.y * sc);
    ay = vec2<f32>(ay.x * sc, ay.y * sc);
  }

  let swap = df_lt(ax, ay);
  var t: vec2<f32>;
  if (swap) {
    t = df_div(ax, ay);
  } else {
    t = df_div(ay, ax);
  }
  var a = _df_atan_unit(t);
  if (swap) { a = df_sub(DF_PIO2, a); }
  if (x.x < 0.0) { a = df_sub(DF_PI, a); }
  if (y.x < 0.0) { a = df_neg(a); }
  return a;
}

fn df_atan(x: vec2<f32>) -> vec2<f32> {
  return df_atan2(x, vec2<f32>(1.0, 0.0));
}

fn _df_clamp_unit(x: vec2<f32>) -> vec2<f32> {
  let ax = df_abs(x);
  if (ax.x > 1.0 || (ax.x == 1.0 && ax.y > 0.0)) {
    return vec2<f32>(select(1.0, -1.0, x.x < 0.0), 0.0);
  }
  return x;
}

// 48-bit asin(x) in [-pi/2, pi/2] (cancellation-free near |x| -> 1).
fn df_asin(x_in: vec2<f32>) -> vec2<f32> {
  let x = _df_clamp_unit(x_in);
  let ax = df_abs(x);
  let one = vec2<f32>(1.0, 0.0);
  let s = df_sqrt(df_mul(df_sub(one, ax), df_add(one, ax)));
  return df_atan2(x, s);
}

// 48-bit acos(x) in [0, pi] (cancellation-free near |x| -> 1).
fn df_acos(x_in: vec2<f32>) -> vec2<f32> {
  let x = _df_clamp_unit(x_in);
  let ax = df_abs(x);
  let one = vec2<f32>(1.0, 0.0);
  let s = df_sqrt(df_mul(df_sub(one, ax), df_add(one, ax)));
  return df_atan2(s, x);
}
