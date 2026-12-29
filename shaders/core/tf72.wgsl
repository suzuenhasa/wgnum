// ============================================================================
// wgnum Core — 72-Bit Triple-Float (tf72) High-Precision Arithmetic Library
// ============================================================================
// Prepends `core/df64.wgsl`. Callers MUST call `tf_init(u0, u1, use_fma)` once
// at the start of their compute entry point (initializes both `df_keep`
// anti-reassociation barriers and empirical FMA/Dekker `two_prod` routing).
//
// Representation:
//   struct tf72 { x0: f32, x1: f32, x2: f32 }
//   Strictly non-overlapping IEEE-754 f32 limbs:
//     |x1| <= 0.5 * ulp(x0), |x2| <= 0.5 * ulp(x1)
//   -> 72 bits of mantissa (~21.67 decimal digits), exceeding native CPU/CUDA
//      IEEE-754 `f64` (53 bits, ~15.95 digits) by ~6 full decimal digits in
//      100% pure baseline WebGPU `f32`!
//
// Storage layout: `vec4<f32>(x0, x1, x2, 0.0)` (16-byte WebGPU aligned).
// ============================================================================

struct tf72 {
  x0: f32,
  x1: f32,
  x2: f32,
}

var<private> _tf_use_fma: u32 = 0u;

fn tf_init(runtime_zero: f32, runtime_one: f32, use_fma: u32) {
  df_init(runtime_zero, runtime_one);
  _tf_use_fma = use_fma;
}

fn tf72_zero() -> tf72 {
  return tf72(0.0, 0.0, 0.0);
}

fn tf72_from_f32(x: f32) -> tf72 {
  return tf72(x, 0.0, 0.0);
}

fn tf72_from_df64(v: vec2<f32>) -> tf72 {
  return tf72(v.x, v.y, 0.0);
}

fn tf72_from_vec4(v: vec4<f32>) -> tf72 {
  return tf72(v.x, v.y, v.z);
}

fn tf72_to_vec4(a: tf72) -> vec4<f32> {
  return vec4<f32>(a.x0, a.x1, a.x2, 0.0);
}

fn tf72_neg(a: tf72) -> tf72 {
  return tf72(-a.x0, -a.x1, -a.x2);
}

fn tf72_abs(a: tf72) -> tf72 {
  if (a.x0 < 0.0) {
    return tf72(-a.x0, -a.x1, -a.x2);
  }
  return a;
}

fn tf72_scale_pow2(a: tf72, p2: f32) -> tf72 {
  return tf72(a.x0 * p2, a.x1 * p2, a.x2 * p2);
}

fn tf72_lt(a: tf72, b: tf72) -> bool {
  if (a.x0 != b.x0) { return a.x0 < b.x0; }
  if (a.x1 != b.x1) { return a.x1 < b.x1; }
  return a.x2 < b.x2;
}

// Runtime-routed TwoProd: uses single-rounding hardware FMA when canary passes,
// or exact Veltkamp-Dekker splitting on unfused backends (e.g. SwiftShader).
fn tf_two_prod(a: f32, b: f32) -> vec2<f32> {
  if (_tf_use_fma != 0u) {
    return df_two_prod_fma(a, b);
  }
  return df_two_prod_dekker(a, b);
}

// Exact Priest / Hida-Li-Bailey 4-limb -> 3-limb non-overlapping renormalization.
// Handles catastrophic cancellation cleanly without losing low-order bits.
fn tf72_renorm4(c0: f32, c1: f32, c2: f32, c3: f32) -> tf72 {
  // Bottom-up TwoSum sweep (handles arbitrary relative magnitudes safely)
  let s2 = df_two_sum(c2, c3);
  let s1 = df_two_sum(c1, s2.x);
  let s0 = df_two_sum(c0, s1.x);

  // Top-down non-overlapping compression into (r0, r1, r2)
  var r0 = s0.x;
  var r1: f32 = 0.0;
  var r2: f32 = 0.0;
  var k: u32 = 0u;

  var p = df_two_sum(r0, s0.y);
  if (p.y != 0.0) {
    r0 = p.x;
    r1 = p.y;
    k = 1u;
  } else {
    r0 = p.x;
  }

  if (k == 0u) {
    p = df_two_sum(r0, s1.y);
    if (p.y != 0.0) {
      r0 = p.x;
      r1 = p.y;
      k = 1u;
    } else {
      r0 = p.x;
    }
  } else {
    p = df_two_sum(r1, s1.y);
    if (p.y != 0.0) {
      r1 = p.x;
      r2 = p.y;
      k = 2u;
    } else {
      r1 = p.x;
    }
  }

  if (k == 0u) {
    p = df_two_sum(r0, s2.y);
    if (p.y != 0.0) {
      r0 = p.x;
      r1 = p.y;
    } else {
      r0 = p.x;
    }
  } else if (k == 1u) {
    p = df_two_sum(r1, s2.y);
    if (p.y != 0.0) {
      r1 = p.x;
      r2 = p.y;
    } else {
      r1 = p.x;
    }
  } else {
    r2 = df_keep(r2 + s2.y);
  }

  // Final quick tidy to guarantee |r1| <= 0.5*ulp(r0), |r2| <= 0.5*ulp(r1)
  let q1 = df_two_sum(r1, r2);
  let q0 = df_two_sum(r0, q1.x);
  let q2 = df_two_sum(q0.y, q1.y);
  return tf72(q0.x, q2.x, q2.y);
}

// IEEE-accurate 72-bit addition (preserves full 72 bits across catastrophic cancellation).
fn tf72_add(a: tf72, b: tf72) -> tf72 {
  let s0 = df_two_sum(a.x0, b.x0);
  let s1 = df_two_sum(a.x1, b.x1);
  let s2 = df_two_sum(a.x2, b.x2);

  let t1 = df_two_sum(s0.y, s1.x);
  let u1 = df_two_sum(t1.y, s1.y);
  let u2 = df_two_sum(u1.x, s2.x);
  let e2 = df_keep(u1.y + u2.y);
  let t3 = df_keep(e2 + s2.y);
  return tf72_renorm4(s0.x, t1.x, u2.x, t3);
}

fn tf72_sub(a: tf72, b: tf72) -> tf72 {
  return tf72_add(a, tf72_neg(b));
}

// Fast 72-bit x f32 multiplication (used inside long division).
fn tf72_mul_f32(a: tf72, b: f32) -> tf72 {
  let p0 = tf_two_prod(a.x0, b);
  let p1 = tf_two_prod(a.x1, b);
  let p2 = df_keep(a.x2 * b);
  let s1 = df_two_sum(p0.y, p1.x);
  let s2 = df_two_sum(s1.y, p1.y);
  let s3 = df_two_sum(s2.x, p2);
  let t3 = df_keep(s2.y + s3.y);
  return tf72_renorm4(p0.x, s1.x, s3.x, t3);
}

// Full 72-bit multiplication keeping all cross-products down to 2^-72.
fn tf72_mul(a: tf72, b: tf72) -> tf72 {
  let p0 = tf_two_prod(a.x0, b.x0);
  let p1 = tf_two_prod(a.x0, b.x1);
  let p2 = tf_two_prod(a.x1, b.x0);
  let q0 = df_keep(a.x0 * b.x2);
  let q1 = df_keep(a.x1 * b.x1);
  let q2 = df_keep(a.x2 * b.x0);

  let s1a = df_two_sum(p0.y, p1.x);
  let s1b = df_two_sum(s1a.x, p2.x);

  let s2a = df_two_sum(p1.y, p2.y);
  let s2b = df_two_sum(s1a.y, s1b.y);
  let s2c = df_two_sum(q0, q1);
  let s2d = df_two_sum(s2a.x, s2b.x);
  let s2e = df_two_sum(s2c.x, q2);
  let s2f = df_two_sum(s2d.x, s2e.x);

  let t3 = df_keep(df_keep(s2a.y + s2b.y) + df_keep(s2c.y + s2d.y) + df_keep(s2e.y + s2f.y));
  return tf72_renorm4(p0.x, s1b.x, s2f.x, t3);
}

fn tf72_fma(a: tf72, b: tf72, c: tf72) -> tf72 {
  return tf72_add(tf72_mul(a, b), c);
}

// 4-step 72-bit long division (full ~72-bit mantissa accuracy, branch-guarded zero).
fn tf72_div(a: tf72, b: tf72) -> tf72 {
  if (b.x0 == 0.0) {
    return tf72(0.0, 0.0, 0.0);
  }
  let q0 = df_keep(a.x0 / b.x0);
  let r1 = tf72_sub(a, tf72_mul_f32(b, q0));
  let q1 = df_keep(r1.x0 / b.x0);
  let r2 = tf72_sub(r1, tf72_mul_f32(b, q1));
  let q2 = df_keep(r2.x0 / b.x0);
  let r3 = tf72_sub(r2, tf72_mul_f32(b, q2));
  let q3 = df_keep(r3.x0 / b.x0);
  return tf72_renorm4(q0, q1, q2, q3);
}

// 72-bit square root via 2 Newton steps (24 -> 48 -> 72 bits).
fn tf72_sqrt(a: tf72) -> tf72 {
  if (a.x0 <= 0.0) {
    return tf72(0.0, 0.0, 0.0);
  }
  var x = tf72(sqrt(a.x0), 0.0, 0.0);
  var r = tf72_div(a, x);
  x = tf72_scale_pow2(tf72_add(x, r), 0.5);
  r = tf72_div(a, x);
  return tf72_scale_pow2(tf72_add(x, r), 0.5);
}
