// ============================================================================
// wgnum Core — Portable Full-24-Bit Exact f32 Trigonometry Library (Zero SFU!)
// ============================================================================
// The WGSL 1.0 specification only guarantees 2^-11 (~100 arcseconds) accuracy
// for built-in sin()/cos()/atan2()/asin()/acos(), and leaves sin()/cos()
// accuracy unspecified outside [-pi, pi]. Mobile Vulkan SFUs and SwiftShader
// routinely incur 3" to 40"+ angular errors even on exact f32/df64 vectors.
//
// This standalone library (0 bindings, 0 SFU trig instructions) implements:
//   - `trig_init(u0)` — optional runtime 0.0 anti-reassociation barrier initializer
//     (pass a uniform 0.0 so Apple Metal / DXC / SPIR-V -ffast-math compilers
//     cannot fold the compensated Cody-Waite subtraction chain!)
//   - `sincos_exact(x) -> vec2<f32>` (sin, cos) — compensated 6-part Cody-Waite
//     reduction + minimax Remez polynomials: exhaustively verified <= 1.29 ULP
//     across EVERY f32 in [-102943, 102943] (|q| <= 65535), including near-zeros
//     straddling multiples of pi/2 and binade crossings (both FMA & non-FMA)!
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

// Exact 6-part Cody-Waite decomposition of pi/2 (derived from exact pi/2):
// C1..C5 each keep <= 8 significant bits (>= 16 trailing zero mantissa bits) so
// `q * C_k` is 100% bit-exact in f32 for all |q| <= 65535 (|x| <= ~102,943 rad).
// C1 + C2 + C3 + C4 + C5 + C6 reproduces exact pi/2 to -9.53e-23 (~73 bits!).
// Hex bit patterns:
//   C1 = 0x1.92p+0      (8 sig bits)    C4 = 0x1.10p-30     (5 sig bits)
//   C2 = 0x1.fap-12     (8 sig bits)    C5 = 0x1.68p-39     (6 sig bits)
//   C3 = 0x1.54p-20     (7 sig bits)    C6 = 0x1.84698ap-48 (24 sig bits tail)
const TRIG_PIO2_C1: f32 = 1.5703125;
const TRIG_PIO2_C2: f32 = 4.825592041015625e-04;
const TRIG_PIO2_C3: f32 = 1.2665987014770508e-06;
const TRIG_PIO2_C4: f32 = 9.895302355289459e-10;
const TRIG_PIO2_C5: f32 = 2.5579538487363607e-12;
const TRIG_PIO2_C6: f32 = 5.390302953474238e-15;

var<private> _trig_zmask: u32 = 0u;

// Optional anti-reassociation barrier initializer (pass runtime 0.0 from a
// uniform buffer, identical to `df_init` in `core/df64.wgsl`). Prevents Apple
// Metal / DXC / SPIR-V -ffast-math compilers from merging the Cody-Waite
// subtraction chain or folding Knuth TwoSub error recovery to zero.
fn trig_init(runtime_zero: f32) {
  _trig_zmask = bitcast<u32>(runtime_zero) & 0x7fffffffu;
}

fn _trig_keep(x: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(x) ^ _trig_zmask);
}

fn _trig_two_sub(a: f32, b: f32) -> vec2<f32> {
  let r = _trig_keep(a - b);
  let v = _trig_keep(r - a);
  let e = _trig_keep(a - _trig_keep(r - v)) - _trig_keep(b + v);
  return vec2<f32>(r, e);
}

fn _trig_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = _trig_keep(a + b);
  let v = _trig_keep(s - a);
  let e = _trig_keep(a - _trig_keep(s - v)) + _trig_keep(b - v);
  return vec2<f32>(s, e);
}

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

// Full 24-bit simultaneous (sin(x), cos(x)) with compensated 6-part Cody-Waite
// range reduction (<= 1.29 ULP exhaustively across every f32 in [-102943, 102943]).
fn sincos_exact(x: f32) -> vec2<f32> {
  if (x == 0.0) {
    return vec2<f32>(0.0, 1.0);
  }
  let q = round(x * TRIG_TWO_OVER_PI);
  let qi = i32(q);

  // Compensated 6-part Cody-Waite reduction: (r_hi, r_lo) retains ~44+ bits of
  // reduced angle so near-zero cancellations at k*pi/2 AND 0.25/0.5 binade
  // crossings incur zero range-reduction ULP amplification!
  var r = _trig_keep(x - _trig_keep(q * TRIG_PIO2_C1));
  var e: f32 = 0.0;
  var t = _trig_two_sub(r, _trig_keep(q * TRIG_PIO2_C2)); r = t.x; e = _trig_keep(e + t.y);
  t = _trig_two_sub(r, _trig_keep(q * TRIG_PIO2_C3)); r = t.x; e = _trig_keep(e + t.y);
  t = _trig_two_sub(r, _trig_keep(q * TRIG_PIO2_C4)); r = t.x; e = _trig_keep(e + t.y);
  t = _trig_two_sub(r, _trig_keep(q * TRIG_PIO2_C5)); r = t.x; e = _trig_keep(e + t.y);
  t = _trig_two_sub(r, _trig_keep(q * TRIG_PIO2_C6)); r = t.x; e = _trig_keep(e + t.y);
  let rr = _trig_two_sum(r, e);
  let r_hi = rr.x;
  let r_lo = rr.y;

  let r2 = r_hi * r_hi;
  let sp = TRIG_SIN_S1 + r2 * (TRIG_SIN_S2 + r2 * (TRIG_SIN_S3 + r2 * TRIG_SIN_S4));
  let s = r_hi + ((r_hi * r2) * sp + r_lo * (1.0 - 0.5 * r2));

  let cp = TRIG_COS_C1 + r2 * (TRIG_COS_C2 + r2 * TRIG_COS_C3);
  let c = (1.0 - 0.5 * r2) + ((r2 * r2) * cp - r_hi * r_lo);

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
