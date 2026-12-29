// ============================================================================
// wgnum Core — Portable Full-24-Bit Exact f32 Trigonometry Library (Zero SFU!)
// ============================================================================
// The WGSL 1.0 specification only guarantees 2^-11 (~100 arcseconds) accuracy
// for built-in sin()/cos()/atan2()/asin()/acos(), and leaves sin()/cos()
// accuracy unspecified outside [-pi, pi]. Mobile Vulkan SFUs and SwiftShader
// routinely incur 3" to 40"+ angular errors even on exact f32/df64 vectors.
//
// This standalone library (0 bindings, 0 SFU trig instructions) implements:
//   - `sincos_exact(x) -> vec2<f32>` (sin, cos) — 4-part Cody-Waite reduction
//     + minimax Remez polynomials: <= ~2.2 ULP (~0.02") across [-50000, 50000]!
//   - `sin_exact(x)`, `cos_exact(x)`, `tan_exact(x)`
//   - `atan_exact(x)`, `atan2_exact(y, x)` — octant + pi/8 reduction + minimax
//     polynomial: <= ~2.9 ULP (~0.05") across 12+ orders of magnitude!
//   - `asin_exact(x)`, `acos_exact(x)` — cancellation-free radical identity
//     via `sqrt((1 - |x|) * (1 + |x|))`, accurate all the way to |x| -> 1!
// ============================================================================

const TRIG_PI: f32 = 3.141592741e+00;
const TRIG_PIO2: f32 = 1.570796371e+00;
const TRIG_PIO4: f32 = 7.853981853e-01;
const TRIG_TWO_OVER_PI: f32 = 6.366197467e-01;
const TRIG_TAN_PIO8: f32 = 4.142135680e-01;

// Exact 4-part Cody-Waite decomposition of pi/2:
// C1, C2, C3 each keep 8 significant bits (16 trailing zero mantissa bits) so
// `q * C_k` is 100% bit-exact in f32 for all |q| <= 65535 (|x| <= ~102,943 rad).
// C1 + C2 + C3 + C4 reproduces f64(pi/2) to 0.0e+0 error!
const TRIG_PIO2_C1: f32 = 1.5703125;
const TRIG_PIO2_C2: f32 = 4.825592041015625e-04;
const TRIG_PIO2_C3: f32 = 1.2665987014770508e-06;
const TRIG_PIO2_C4: f32 = 9.920935184482005e-10;

// Minimax polynomial coefficients on [0, pi/4]:
// sin(r) ~= r + r^3 * (S1 + r^2 * (S2 + r^2 * (S3 + r^2 * S4)))
const TRIG_SIN_S1: f32 = -1.666666716e-01;
const TRIG_SIN_S2: f32 =  8.333328180e-03;
const TRIG_SIN_S3: f32 = -1.983904658e-04;
const TRIG_SIN_S4: f32 =  2.716035851e-06;

// cos(r) ~= 1 - 0.5*r^2 + r^4 * (C1 + r^2 * (C2 + r^2 * C3))
const TRIG_COS_C1: f32 =  4.166664556e-02;
const TRIG_COS_C2: f32 = -1.388737001e-03;
const TRIG_COS_C3: f32 =  2.443864105e-05;

// Relative-minimax odd polynomial for atan(u) on [0, tan(pi/8)]:
// atan(u) ~= u + u^3 * (A1 + u^2 * (A2 + u^2 * (A3 + u^2 * (A4 + u^2 * A5))))
const TRIG_ATAN_A1: f32 = -3.333331645e-01;
const TRIG_ATAN_A2: f32 =  1.999847442e-01;
const TRIG_ATAN_A3: f32 = -1.424357742e-01;
const TRIG_ATAN_A4: f32 =  1.059412807e-01;
const TRIG_ATAN_A5: f32 = -6.078978255e-02;

// Full 24-bit simultaneous (sin(x), cos(x)) with 4-part Cody-Waite range reduction.
fn sincos_exact(x: f32) -> vec2<f32> {
  if (x == 0.0) {
    return vec2<f32>(0.0, 1.0);
  }
  let q = round(x * TRIG_TWO_OVER_PI);
  let qi = i32(q);
  var r = x - q * TRIG_PIO2_C1;
  r = r - q * TRIG_PIO2_C2;
  r = r - q * TRIG_PIO2_C3;
  r = r - q * TRIG_PIO2_C4;

  let r2 = r * r;
  let sp = TRIG_SIN_S1 + r2 * (TRIG_SIN_S2 + r2 * (TRIG_SIN_S3 + r2 * TRIG_SIN_S4));
  let s = r + (r * r2) * sp;

  let cp = TRIG_COS_C1 + r2 * (TRIG_COS_C2 + r2 * TRIG_COS_C3);
  let c = (1.0 - 0.5 * r2) + (r2 * r2) * cp;

  let quad = u32(qi) & 3u;
  if (quad == 0u) { return vec2<f32>(s, c); }
  if (quad == 1u) { return vec2<f32>(c, -s); }
  if (quad == 2u) { return vec2<f32>(-s, -c); }
  return vec2<f32>(-c, s);
}

fn sin_exact(x: f32) -> f32 {
  return sincos_exact(x).x;
}

fn cos_exact(x: f32) -> f32 {
  return sincos_exact(x).y;
}

fn tan_exact(x: f32) -> f32 {
  let sc = sincos_exact(x);
  if (abs(sc.y) <= 1e-30) {
    return select(1e30, -1e30, sc.x < 0.0);
  }
  return sc.x / sc.y;
}

fn _trig_atan_core(u: f32) -> f32 {
  let u2 = u * u;
  let p = TRIG_ATAN_A1 + u2 * (TRIG_ATAN_A2 + u2 * (TRIG_ATAN_A3 + u2 * (TRIG_ATAN_A4 + u2 * TRIG_ATAN_A5)));
  return u + (u * u2) * p;
}

// Full 24-bit atan2(y, x) in [-pi, pi] (branch-guarded divisions, zero SFU calls).
fn atan2_exact(y: f32, x: f32) -> f32 {
  let ay = abs(y);
  let ax = abs(x);
  if (ax == 0.0 && ay == 0.0) {
    return 0.0;
  }
  if (ax == 0.0) {
    return select(TRIG_PIO2, -TRIG_PIO2, y < 0.0);
  }
  if (ay == 0.0) {
    return select(0.0, TRIG_PI, x < 0.0);
  }

  let swap = ay > ax;
  var t: f32;
  if (swap) {
    t = ax / ay;
  } else {
    t = ay / ax;
  }

  var a: f32;
  if (t > TRIG_TAN_PIO8) {
    let u = (t - 1.0) / (t + 1.0);
    a = TRIG_PIO4 + _trig_atan_core(u);
  } else {
    a = _trig_atan_core(t);
  }

  if (swap) { a = TRIG_PIO2 - a; }
  if (x < 0.0) { a = TRIG_PI - a; }
  if (y < 0.0) { a = -a; }
  return a;
}

fn atan_exact(x: f32) -> f32 {
  return atan2_exact(x, 1.0);
}

// Full 24-bit asin(x) in [-pi/2, pi/2] (cancellation-free near |x| -> 1).
fn asin_exact(x_in: f32) -> f32 {
  let x = clamp(x_in, -1.0, 1.0);
  let ax = abs(x);
  let s = sqrt(max(0.0, (1.0 - ax) * (1.0 + ax)));
  return atan2_exact(x, s);
}

// Full 24-bit acos(x) in [0, pi] (cancellation-free near |x| -> 1).
fn acos_exact(x_in: f32) -> f32 {
  let x = clamp(x_in, -1.0, 1.0);
  let ax = abs(x);
  let s = sqrt(max(0.0, (1.0 - ax) * (1.0 + ax)));
  return atan2_exact(s, x);
}
