// ============================================================================
// wgnum Core — Bit-Exact IEEE-754 binary64 (soft_f64) Pure-WGSL Library
// ============================================================================
// Emulates 100% bit-exact IEEE-754 binary64 (`double`, round-to-nearest-even)
// purely in `u32` integer arithmetic with ZERO `f32` fast-math hazards!
//
// Representation: `vec2<u32>(lo, hi)` (native little-endian IEEE-754 binary64).
// Zero-copy compatible with JS `Float64Array` and Rust `&[f64]` GPU buffers!
//   - Mantissa: exact 53 bits (~15.95 decimal digits)
//   - Exponent: exact 11 bits (10^-308 .. 10^+308 + subnormals down to 5e-324)
//   - Specials: full +-0.0, +-Inf, canonical qNaN, exact half-way ties to even
//   - 0-ULP bit-for-bit identical to CPU/CUDA IEEE-754 `double` for add, sub,
//     mul, div, sqrt, ldexp, comparisons, and f32/i32/u32 conversions!
// ============================================================================

const F64_ZERO: vec2<u32>     = vec2<u32>(0u, 0u);
const F64_NEG_ZERO: vec2<u32> = vec2<u32>(0u, 0x80000000u);
const F64_ONE: vec2<u32>      = vec2<u32>(0u, 0x3FF00000u);
const F64_NEG_ONE: vec2<u32>  = vec2<u32>(0u, 0xBFF00000u);
const F64_INF: vec2<u32>      = vec2<u32>(0u, 0x7FF00000u);
const F64_NEG_INF: vec2<u32>  = vec2<u32>(0u, 0xFFF00000u);
const F64_QNAN: vec2<u32>     = vec2<u32>(0u, 0x7FF80000u);

// ---------------- 64-Bit & 128-Bit Unsigned Integer Helpers ----------------

fn _u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  let c = select(0u, 1u, lo < a.x);
  return vec2<u32>(lo, a.y + b.y + c);
}

fn _u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let borrow = select(0u, 1u, a.x < b.x);
  return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}

fn _u64_neg(a: vec2<u32>) -> vec2<u32> {
  return _u64_add(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));
}

fn _u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

fn _u64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
  return !_u64_lt(a, b);
}

fn _u64_clz(a: vec2<u32>) -> u32 {
  if (a.y == 0u) {
    return 32u + countLeadingZeros(a.x);
  }
  return countLeadingZeros(a.y);
}

fn _u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
  if (s == 0u) { return a; }
  if (s >= 64u) { return vec2<u32>(0u, 0u); }
  if (s >= 32u) { return vec2<u32>(0u, a.x << (s - 32u)); }
  return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

fn _u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
  if (s == 0u) { return a; }
  if (s >= 64u) { return vec2<u32>(0u, 0u); }
  if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
  return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

// Right-shift with IEEE sticky bit jammed into bit 0 (WGSL shift-safe for all s).
fn _u64_shr_jam(a: vec2<u32>, s: u32) -> vec2<u32> {
  if (s == 0u) { return a; }
  if (s >= 64u) {
    return vec2<u32>(select(0u, 1u, (a.x | a.y) != 0u), 0u);
  }
  if (s >= 32u) {
    let sh = s - 32u;
    let shifted = a.y >> sh;
    var lost = a.x;
    if (sh > 0u) { lost = lost | (a.y << (32u - sh)); }
    return vec2<u32>(shifted | select(0u, 1u, lost != 0u), 0u);
  }
  let lo = (a.x >> s) | (a.y << (32u - s));
  let hi = a.y >> s;
  let lost = a.x << (32u - s);
  return vec2<u32>(lo | select(0u, 1u, lost != 0u), hi);
}

fn _u32_mul64(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xFFFFu; let a1 = a >> 16u;
  let b0 = b & 0xFFFFu; let b1 = b >> 16u;
  let p00 = a0 * b0;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let p11 = a1 * b1;
  let mid1 = p01 + (p00 >> 16u);
  let mid2 = mid1 + p10;
  let carry = select(0u, 0x10000u, mid2 < mid1);
  return vec2<u32>((p00 & 0xFFFFu) | (mid2 << 16u), p11 + (mid2 >> 16u) + carry);
}

fn _u64_mul128(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  let p0 = _u32_mul64(a.x, b.x);
  let p1 = _u32_mul64(a.x, b.y);
  let p2 = _u32_mul64(a.y, b.x);
  let p3 = _u32_mul64(a.y, b.y);
  let m1 = _u64_add(p1, vec2<u32>(p0.y, 0u));
  let c1 = select(0u, 1u, _u64_lt(m1, p1));
  let m2 = _u64_add(m1, p2);
  let c2 = select(0u, 1u, _u64_lt(m2, m1));
  let hi = _u64_add(p3, vec2<u32>(m2.y, c1 + c2));
  return vec4<u32>(p0.x, m2.x, hi.x, hi.y);
}

// ---------------- IEEE-754 Classification & Unpack / Pack ----------------

fn f64_is_nan(a: vec2<u32>) -> bool {
  return ((a.y & 0x7FF00000u) == 0x7FF00000u) && (((a.y & 0x000FFFFFu) | a.x) != 0u);
}

fn f64_is_inf(a: vec2<u32>) -> bool {
  return ((a.y & 0x7FFFFFFFu) == 0x7FF00000u) && (a.x == 0u);
}

fn f64_is_zero(a: vec2<u32>) -> bool {
  return ((a.y & 0x7FFFFFFFu) | a.x) == 0u;
}

fn f64_is_finite(a: vec2<u32>) -> bool {
  return (a.y & 0x7FF00000u) != 0x7FF00000u;
}

fn f64_neg(a: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x, a.y ^ 0x80000000u);
}

fn f64_abs(a: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x, a.y & 0x7FFFFFFFu);
}

struct _F64Norm {
  exp: i32,
  sig: vec2<u32>, // bit 52 == 1 (value in [2^52, 2^53))
}

fn _f64_unpack_norm52(a: vec2<u32>) -> _F64Norm {
  let e = (a.y >> 20u) & 0x7FFu;
  let f = vec2<u32>(a.x, a.y & 0x000FFFFFu);
  if (e == 0u) {
    let lz = _u64_clz(f) - 11u;
    return _F64Norm(1 - i32(lz), _u64_shl(f, lz));
  }
  return _F64Norm(i32(e), vec2<u32>(f.x, f.y | 0x00100000u));
}

// Returns unbiased exponent floor(log2(|a|)) for finite nonzero a, or -2000 for 0/non-finite.
fn f64_unbiased_exp(a: vec2<u32>) -> i32 {
  if (f64_is_zero(a) || !f64_is_finite(a)) {
    return -2000;
  }
  let n = _f64_unpack_norm52(a);
  return n.exp - 1023;
}

// Unified IEEE-754 Round-to-Nearest-Even packer.
// Expects `sig` normalized with MSB at bit 62 (0x40000000 in sig.y) and 10
// round+sticky bits in bits 9..0. Handles subnormals, carry-out, and overflow!
fn _f64_round_pack(sign: u32, exp_in: i32, sig_in: vec2<u32>) -> vec2<u32> {
  var exp = exp_in;
  var sig = sig_in;
  if (exp <= 0) {
    sig = _u64_shr_jam(sig, u32(1 - exp));
    exp = 0;
  }
  let rb = sig.x & 0x3FFu;
  let inc = (rb > 0x200u) || (rb == 0x200u && ((sig.x >> 10u) & 1u) != 0u);
  let m = _u64_add(_u64_shr(sig, 10u), vec2<u32>(select(0u, 1u, inc), 0u));
  if (exp == 0) {
    return vec2<u32>(m.x, sign | m.y);
  }
  let eff_exp = exp + select(0, 1, m.y >= 0x00200000u);
  if (eff_exp >= 2047) {
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  let hi = sign | ((u32(exp - 1) << 20u) + m.y);
  return vec2<u32>(m.x, hi);
}

// ---------------- Bit-Exact IEEE-754 binary64 Arithmetic ----------------

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (f64_is_nan(a) || f64_is_nan(b)) { return F64_QNAN; }
  var sa = a.y & 0x80000000u;
  var sb = b.y & 0x80000000u;
  if (f64_is_inf(a)) {
    if (f64_is_inf(b) && sa != sb) { return F64_QNAN; }
    return a;
  }
  if (f64_is_inf(b)) { return b; }
  if (f64_is_zero(a)) {
    if (f64_is_zero(b)) { return vec2<u32>(0u, sa & sb); }
    return b;
  }
  if (f64_is_zero(b)) { return a; }

  let na = _f64_unpack_norm52(a);
  let nb = _f64_unpack_norm52(b);
  var ea = na.exp;
  var eb = nb.exp;
  var ma = _u64_shl(na.sig, 10u);
  var mb = _u64_shl(nb.sig, 10u);

  if (ea < eb || (ea == eb && _u64_lt(ma, mb))) {
    let te = ea; ea = eb; eb = te;
    let tm = ma; ma = mb; mb = tm;
    let ts = sa; sa = sb; sb = ts;
  }
  mb = _u64_shr_jam(mb, u32(ea - eb));

  if (sa == sb) {
    var sum = _u64_add(ma, mb);
    if ((sum.y & 0x80000000u) != 0u) {
      sum = _u64_shr_jam(sum, 1u);
      ea = ea + 1;
    }
    return _f64_round_pack(sa, ea, sum);
  }
  var d = _u64_sub(ma, mb);
  if ((d.x | d.y) == 0u) {
    return F64_ZERO;
  }
  let lz = _u64_clz(d) - 1u;
  d = _u64_shl(d, lz);
  ea = ea - i32(lz);
  return _f64_round_pack(sa, ea, d);
}

fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return f64_add(a, f64_neg(b));
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (f64_is_nan(a) || f64_is_nan(b)) { return F64_QNAN; }
  let sz = (a.y ^ b.y) & 0x80000000u;
  if (f64_is_inf(a) || f64_is_inf(b)) {
    if (f64_is_zero(a) || f64_is_zero(b)) { return F64_QNAN; }
    return vec2<u32>(0u, sz | 0x7FF00000u);
  }
  if (f64_is_zero(a) || f64_is_zero(b)) {
    return vec2<u32>(0u, sz);
  }

  let na = _f64_unpack_norm52(a);
  let nb = _f64_unpack_norm52(b);
  let ma = _u64_shl(na.sig, 10u); // bit 62 == 1
  let mb = _u64_shl(nb.sig, 11u); // bit 63 == 1 -> product in [2^125, 2^127)
  let p = _u64_mul128(ma, mb);
  var ez = na.exp + nb.exp - 1023;
  var hi = vec2<u32>(p.z | select(0u, 1u, (p.x | p.y) != 0u), p.w);
  if ((hi.y & 0x40000000u) != 0u) {
    ez = ez + 1;
  } else {
    let b63_lo = p.y >> 31u;
    let rest_lo = select(0u, 1u, (p.x | (p.y & 0x7FFFFFFFu)) != 0u);
    let h2 = _u64_shl(vec2<u32>(p.z, p.w), 1u);
    hi = vec2<u32>(h2.x | b63_lo | rest_lo, h2.y);
  }
  return _f64_round_pack(sz, ez, hi);
}

fn f64_fma(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
  return f64_add(f64_mul(a, b), c);
}

fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  if (f64_is_nan(a) || f64_is_nan(b)) { return F64_QNAN; }
  let sz = (a.y ^ b.y) & 0x80000000u;
  if (f64_is_inf(a)) {
    if (f64_is_inf(b)) { return F64_QNAN; }
    return vec2<u32>(0u, sz | 0x7FF00000u);
  }
  if (f64_is_inf(b)) { return vec2<u32>(0u, sz); }
  if (f64_is_zero(b)) {
    if (f64_is_zero(a)) { return F64_QNAN; }
    return vec2<u32>(0u, sz | 0x7FF00000u);
  }
  if (f64_is_zero(a)) { return vec2<u32>(0u, sz); }

  let na = _f64_unpack_norm52(a);
  let nb = _f64_unpack_norm52(b);
  var ma = na.sig;
  let mb = nb.sig;
  var ez = na.exp - nb.exp + 1023;
  if (_u64_lt(ma, mb)) {
    ma = _u64_shl(ma, 1u);
    ez = ez - 1;
  }

  var rem = ma;
  var q = vec2<u32>(0u, 0u);
  for (var i: u32 = 0u; i < 55u; i = i + 1u) {
    q = _u64_shl(q, 1u);
    if (_u64_ge(rem, mb)) {
      rem = _u64_sub(rem, mb);
      q.x = q.x | 1u;
    }
    rem = _u64_shl(rem, 1u);
  }
  var sig = _u64_shl(q, 8u);
  sig.x = sig.x | select(0u, 1u, (rem.x | rem.y) != 0u);
  return _f64_round_pack(sz, ez, sig);
}

fn f64_sqrt(a: vec2<u32>) -> vec2<u32> {
  if (f64_is_nan(a)) { return F64_QNAN; }
  if (f64_is_zero(a)) { return a; }
  if ((a.y & 0x80000000u) != 0u) { return F64_QNAN; }
  if (f64_is_inf(a)) { return a; }

  let na = _f64_unpack_norm52(a);
  var ma = na.sig;
  var e_unb = na.exp - 1023;
  if ((e_unb & 1) != 0) {
    ma = _u64_shl(ma, 1u);
    e_unb = e_unb - 1;
  }
  let ez = (e_unb >> 1u) + 1023;

  var rem = vec2<u32>(0u, 0u);
  var q = vec2<u32>(0u, 0u);
  var rad = _u64_shl(ma, 10u);
  for (var i: u32 = 0u; i < 54u; i = i + 1u) {
    let top2 = rad.y >> 30u;
    rad = _u64_shl(rad, 2u);
    rem = _u64_shl(rem, 2u);
    rem.x = rem.x | top2;
    var trial = _u64_shl(q, 2u);
    trial.x = trial.x | 1u;
    q = _u64_shl(q, 1u);
    if (_u64_ge(rem, trial)) {
      rem = _u64_sub(rem, trial);
      q.x = q.x | 1u;
    }
  }
  var sig = _u64_shl(q, 9u);
  sig.x = sig.x | select(0u, 1u, (rem.x | rem.y) != 0u);
  return _f64_round_pack(0u, ez, sig);
}

// Exact IEEE-754 ldexp(a, delta_exp) = a * 2^delta_exp (handles subnormals & overflow!).
fn f64_ldexp(a: vec2<u32>, delta_exp: i32) -> vec2<u32> {
  if (f64_is_nan(a) || f64_is_inf(a) || f64_is_zero(a) || delta_exp == 0) {
    return a;
  }
  let sign = a.y & 0x80000000u;
  let na = _f64_unpack_norm52(a);
  let new_exp = na.exp + delta_exp;
  if (new_exp >= 2047) {
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  if (new_exp <= -60) {
    return vec2<u32>(0u, sign);
  }
  return _f64_round_pack(sign, new_exp, _u64_shl(na.sig, 10u));
}

// ---------------- Exact IEEE-754 Comparisons & Conversions ----------------

fn f64_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
  if (f64_is_nan(a) || f64_is_nan(b)) { return false; }
  if (f64_is_zero(a) && f64_is_zero(b)) { return true; }
  return a.x == b.x && a.y == b.y;
}

fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  if (f64_is_nan(a) || f64_is_nan(b)) { return false; }
  if (f64_is_zero(a) && f64_is_zero(b)) { return false; }
  let sa = a.y >> 31u;
  let sb = b.y >> 31u;
  if (sa != sb) { return sa > sb; }
  if (sa == 0u) { return _u64_lt(a, b); }
  return _u64_lt(b, a);
}

fn f64_le(a: vec2<u32>, b: vec2<u32>) -> bool {
  return f64_lt(a, b) || f64_eq(a, b);
}

fn f64_gt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return f64_lt(b, a);
}

fn f64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
  return f64_le(b, a);
}

// Exact widening conversion: IEEE-754 f32 -> bit-exact binary64 (vec2<u32>).
fn f64_from_f32(x: f32) -> vec2<u32> {
  let bits = bitcast<u32>(x);
  let sign = bits & 0x80000000u;
  let e = (bits >> 23u) & 0xFFu;
  let m = bits & 0x007FFFFFu;
  if (e == 0xFFu) {
    if (m != 0u) { return F64_QNAN; }
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  if (e == 0u) {
    if (m == 0u) { return vec2<u32>(0u, sign); }
    // Subnormal f32 -> exact normal f64!
    let lz = countLeadingZeros(m) - 8u; // m has leading 1 at bit (23 - lz)
    let norm_m = (m << lz) & 0x007FFFFFu;
    let exp64 = (1023u - 126u) - lz;
    return vec2<u32>(norm_m << 29u, sign | (exp64 << 20u) | (norm_m >> 3u));
  }
  let exp64 = e + (1023u - 127u);
  return vec2<u32>(m << 29u, sign | (exp64 << 20u) | (m >> 3u));
}

// Exact narrowing conversion: IEEE-754 binary64 -> f32 (round-to-nearest-even).
fn f64_to_f32(a: vec2<u32>) -> f32 {
  let sign = a.y & 0x80000000u;
  if (f64_is_nan(a)) { return bitcast<f32>(sign | 0x7FC00000u); }
  if (f64_is_inf(a)) { return bitcast<f32>(sign | 0x7F800000u); }
  if (f64_is_zero(a)) { return bitcast<f32>(sign); }

  let na = _f64_unpack_norm52(a);
  let e32 = na.exp - 1023 + 127;
  // Pack 24-bit significand + 8 round/sticky bits into a 32-bit value (MSB at bit 30)
  // na.sig has MSB at bit 52 -> shift right by 22 puts MSB at bit 30, with sticky in bit 0!
  let s64 = _u64_shr_jam(na.sig, 22u);
  var sig32 = s64.x;
  var exp = e32;
  if (exp <= 0) {
    let sh = u32(1 - exp);
    if (sh >= 32u) {
      sig32 = select(0u, 1u, sig32 != 0u);
    } else {
      let lost = sig32 << (32u - sh);
      sig32 = (sig32 >> sh) | select(0u, 1u, lost != 0u);
    }
    exp = 0;
  }
  let rb = sig32 & 0x7Fu;
  let inc = select(0u, 1u, (rb > 0x40u) || (rb == 0x40u && ((sig32 >> 7u) & 1u) != 0u));
  let m32 = (sig32 >> 7u) + inc;
  if (exp == 0) {
    return bitcast<f32>(sign | m32);
  }
  let eff_e = exp + select(0, 1, m32 >= 0x01000000u);
  if (eff_e >= 255) {
    return bitcast<f32>(sign | 0x7F800000u);
  }
  return bitcast<f32>(sign | ((u32(exp - 1) << 23u) + m32));
}

fn f64_from_i32(v: i32) -> vec2<u32> {
  if (v == 0) { return F64_ZERO; }
  let neg = v < 0;
  let mag = select(u32(v), u32(0) - u32(v), neg);
  let lz = countLeadingZeros(mag);
  let exp = 1023u + (31u - lz);
  // Shift mag so MSB is at bit 52 (shift left by 21 + lz)
  let s = _u64_shl(vec2<u32>(mag, 0u), 21u + lz);
  let hi = select(0u, 0x80000000u, neg) | (exp << 20u) | (s.y & 0x000FFFFFu);
  return vec2<u32>(s.x, hi);
}

// Fused exact IEEE-754 binary64 value of `i32(v) * 2^delta_exp` (handles subnormals & overflow!).
fn f64_from_i32_ldexp(v: i32, delta_exp: i32) -> vec2<u32> {
  if (v == 0) { return F64_ZERO; }
  let neg = v < 0;
  let sign = select(0u, 0x80000000u, neg);
  let mag = select(u32(v), u32(0) - u32(v), neg);
  let lz = countLeadingZeros(mag);
  let new_exp = 1023 + i32(31u - lz) + delta_exp;
  if (new_exp >= 2047) {
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  if (new_exp <= -60) {
    return vec2<u32>(0u, sign);
  }
  if (new_exp > 0) {
    // Fast path: 32-bit exact integer fits in 53-bit normal f64 with zero rounding!
    let s = _u64_shl(vec2<u32>(mag, 0u), 21u + lz);
    return vec2<u32>(s.x, sign | (u32(new_exp) << 20u) | (s.y & 0x000FFFFFu));
  }
  // Subnormal path: place MSB at bit 62 -> exact IEEE-754 RNE rounding
  let s62 = _u64_shl(vec2<u32>(mag, 0u), 31u + lz);
  return _f64_round_pack(sign, new_exp, s62);
}

fn f64_from_u32(v: u32) -> vec2<u32> {
  if (v == 0u) { return F64_ZERO; }
  let lz = countLeadingZeros(v);
  let exp = 1023u + (31u - lz);
  let s = _u64_shl(vec2<u32>(v, 0u), 21u + lz);
  return vec2<u32>(s.x, (exp << 20u) | (s.y & 0x000FFFFFu));
}
