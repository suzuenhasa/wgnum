// ============================================================================
// wgnum Core / wgBLAS — Emulated IEEE-754 binary64 Compute & CUDA-Style Ozaki DGEMM
// Prepends: `core/soft_f64.wgsl`.
//
// Operates ZERO-COPY on raw `Float64Array` / `&[f64]` GPU buffers (`vec2<u32>`):
//   1. `f64_arith_batch`  — bit-exact add/sub/mul/div/sqrt & f32<->f64 cast
//   2. `f64_dot_pass1`    — bit-exact parallel f64 dot product (10^+-308 safe!)
//   3. `f64_gemm_exact`   — tiled 16x16 bit-exact IEEE-754 DGEMM (<= 4 KiB SMEM)
//   4. CUDA-Style Ozaki Scheme Emulated FP64 DGEMM (7 x 8-bit signed slices +
//      shared row/col 11-bit exponents -> exact SGEMM / HGEMM -> exact f64 sum!):
//        `ozaki_row_max_exp`, `ozaki_col_max_exp`,
//        `ozaki_slice_a`, `ozaki_slice_b`, `ozaki_accum_plane`, `ozaki_finalize_c`
// ============================================================================

struct SoftF64Params {
  p0: u32,        // n (arith/dot) or M (gemm/ozaki)
  p1: u32,        // op (arith) or N (gemm/ozaki)
  p2: u32,        // K (gemm/ozaki)
  p3: u32,        // ozaki: plane_shift_u32 (bitcast i32) or k_off
  p4: u32,        // ozaki: flags (bit0 = init_zero, bit1 = has_beta) or k_blk
  p5: u32,        // ozaki: num_slices (7)
  alpha: vec2<u32>, // IEEE-754 binary64 alpha (lo, hi)
  beta: vec2<u32>,  // IEEE-754 binary64 beta  (lo, hi)
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> fp: SoftF64Params;
@group(0) @binding(1) var<storage, read> in_a: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> in_b: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> out_c: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> in_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> exp_buf: array<i32>;
@group(0) @binding(7) var<storage, read> exp_a: array<i32>;
@group(0) @binding(8) var<storage, read> exp_b: array<i32>;
@group(0) @binding(9) var<storage, read_write> out_u32: array<u32>;
@group(0) @binding(10) var<storage, read> in_i32: array<i32>;

// Shared memory: 2 KiB + 2 KiB + 1 KiB = 5 KiB total (<< 16 KiB baseline!)
var<workgroup> sm_a: array<vec2<u32>, 256>;
var<workgroup> sm_b: array<vec2<u32>, 256>;
var<workgroup> sm_exp: array<i32, 256>;

// 1a. Batch bit-exact IEEE-754 binary64 arithmetic (op: 0=add, 1=sub, 2=mul, 3=div, 4=sqrt(a))
@compute @workgroup_size(256)
fn f64_arith_batch(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= fp.p0) { return; }
  let op = fp.p1;
  let a = in_a[i];
  var res = F64_ZERO;
  if (op == 4u) {
    res = f64_sqrt(a);
  } else {
    let b = in_b[i];
    if (op == 0u) {
      res = f64_add(a, b);
    } else if (op == 1u) {
      res = f64_sub(a, b);
    } else if (op == 2u) {
      res = f64_mul(a, b);
    } else {
      res = f64_div(a, b);
    }
  }
  out_c[i] = res;
}

// 1b. Exact widening cast: f32[n] -> raw IEEE-754 binary64 vec2<u32>[n]
@compute @workgroup_size(256)
fn f64_from_f32_batch(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= fp.p0) { return; }
  out_c[i] = f64_from_f32(in_f32[i]);
}

// 1c. Exact RNE narrowing cast: raw IEEE-754 binary64 vec2<u32>[n] -> f32[n]
@compute @workgroup_size(256)
fn f64_to_f32_batch(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= fp.p0) { return; }
  out_f32[i] = f64_to_f32(in_a[i]);
}

// 2. Parallel bit-exact IEEE-754 f64 dot product pass 1 -> 1 partial per workgroup
@compute @workgroup_size(256)
fn f64_dot_pass1(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let n = fp.p0;
  let stride = nwg.x * 256u;
  var idx = wid.x * 256u + tid;
  var acc = F64_ZERO;
  while (idx < n) {
    acc = f64_add(acc, f64_mul(in_a[idx], in_b[idx]));
    idx = idx + stride;
  }
  sm_a[tid] = acc;
  workgroupBarrier();

  var step: u32 = 128u;
  while (step > 0u) {
    if (tid < step) {
      sm_a[tid] = f64_add(sm_a[tid], sm_a[tid + step]);
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (tid == 0u) {
    out_c[wid.x] = sm_a[0];
  }
}

// 3. Tiled 16x16 Bit-Exact IEEE-754 DGEMM: C = alpha * A * B + beta * C
@compute @workgroup_size(16, 16)
fn f64_gemm_exact(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = fp.p0;
  let N = fp.p1;
  let K = fp.p2;
  let row = wid.y * 16u + lid.y;
  let col = wid.x * 16u + lid.x;
  let tid = lid.y * 16u + lid.x;

  var acc = F64_ZERO;
  let tiles = (K + 15u) >> 4u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    let ka = t * 16u + lid.x;
    sm_a[tid] = select(F64_ZERO, in_a[row * K + ka], row < M && ka < K);
    let kb = t * 16u + lid.y;
    sm_b[tid] = select(F64_ZERO, in_b[kb * N + col], kb < K && col < N);
    workgroupBarrier();

    if (row < M && col < N) {
      for (var k: u32 = 0u; k < 16u; k = k + 1u) {
        acc = f64_add(acc, f64_mul(sm_a[lid.y * 16u + k], sm_b[k * 16u + lid.x]));
      }
    }
    workgroupBarrier();
  }

  if (row < M && col < N) {
    var out = f64_mul(fp.alpha, acc);
    if (!f64_is_zero(fp.beta)) {
      out = f64_add(out, f64_mul(fp.beta, out_c[row * N + col]));
    }
    out_c[row * N + col] = out;
  }
}

// ============================================================================
// 4. CUDA-Style Ozaki Scheme Emulated FP64 DGEMM (7 x 8-bit Balanced Slices)
// ============================================================================
// Splits each row of A and each col of B (over a K-block of size <= 512) into
// S = 7 exact signed 8-bit integer slices in [-128, +128] stored as `f32`,
// plus shared 11-bit exponents `max_exp_a[i]` and `max_exp_b[j]`.
// Every slice product `A_p * B_q` has |acc| <= 512 * 16384 = 2^23 < 2^24, so
// standard `f32` `sgemm_v2_tiled` computes EVERY slice matrix multiply with
// ZERO rounding error! Recombining the 28 triangular planes (p + q <= 6) in
// `soft_f64` delivers ~5.5e-16 accuracy across the entire 10^+-308 f64 range!

// Helper: slice finite f64 `val` relative to `max_exp = max_e + 2` into 7
// balanced signed 8-bit integers strictly in [-128, +127] (exact i8!).
// Proof: `out[1..6]` satisfy `b in [0,256]` -> `[-128,+127]`; `max_exp = best+2`
// bounds `|m56| < 2^55`, so `top_signed in [-64,+63]` -> `out[0] in [-64,+64]`.
fn _ozaki_slice_7_i32(val: vec2<u32>, max_exp: i32) -> array<i32, 7> {
  var out: array<i32, 7>;
  if (f64_is_zero(val) || !f64_is_finite(val) || max_exp <= -1900) {
    return out;
  }
  let neg = (val.y & 0x80000000u) != 0u;
  let n = _f64_unpack_norm52(val);
  let e = n.exp - 1023;
  let diff = max_exp - e; // >= 2
  var m56 = vec2<u32>(0u, 0u);
  if (diff <= 4) {
    m56 = _u64_shl(n.sig, u32(4 - diff));
  } else {
    let sh = u32(diff - 4);
    if (sh < 64u) {
      let half = _u64_shl(vec2<u32>(1u, 0u), sh - 1u);
      m56 = _u64_shr(_u64_add(n.sig, half), sh);
    }
  }
  let v = select(m56, _u64_neg(m56), neg);

  var carry: u32 = 0u;
  for (var k: u32 = 0u; k < 6u; k = k + 1u) {
    let bit_off = k * 8u;
    var raw_byte: u32 = 0u;
    if (bit_off < 32u) {
      raw_byte = (v.x >> bit_off) & 0xFFu;
    } else {
      raw_byte = (v.y >> (bit_off - 32u)) & 0xFFu;
    }
    let b = raw_byte + carry;
    if (b >= 128u) {
      out[6u - k] = i32(b) - 256;
      carry = 1u;
    } else {
      out[6u - k] = i32(b);
      carry = 0u;
    }
  }
  let top_raw = (v.y >> 16u) & 0xFFu;
  let top_signed = select(i32(top_raw), i32(top_raw) - 256, top_raw >= 128u);
  out[0] = top_signed + i32(carry);
  return out;
}

fn _ozaki_slice_7(val: vec2<u32>, max_exp: i32) -> array<f32, 7> {
  let si = _ozaki_slice_7_i32(val, max_exp);
  var out: array<f32, 7>;
  for (var s: u32 = 0u; s < 7u; s = s + 1u) {
    out[s] = f32(si[s]);
  }
  return out;
}

fn _pack4_i8(v0: i32, v1: i32, v2: i32, v3: i32) -> u32 {
  return (u32(v0) & 0xFFu)
       | ((u32(v1) & 0xFFu) << 8u)
       | ((u32(v2) & 0xFFu) << 16u)
       | ((u32(v3) & 0xFFu) << 24u);
}

// 4a. Compute per-row shared max exponent for A[M, K] over [k_off, k_off + k_blk)
// Dispatch: workgroups = (M, 1, 1)
@compute @workgroup_size(256)
fn ozaki_row_max_exp(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wid.x;
  let M = fp.p0;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  if (row >= M) { return; }
  let tid = lid.x;
  var mx: i32 = -2000;
  var k = tid;
  while (k < k_blk) {
    let gk = k_off + k;
    if (gk < K) {
      let e = f64_unbiased_exp(in_a[row * K + gk]);
      if (e > mx) { mx = e; }
    }
    k = k + 256u;
  }
  sm_exp[tid] = mx;
  workgroupBarrier();
  var step: u32 = 128u;
  while (step > 0u) {
    if (tid < step) {
      sm_exp[tid] = max(sm_exp[tid], sm_exp[tid + step]);
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (tid == 0u) {
    let best = sm_exp[0];
    exp_buf[row] = select(-2000, best + 3, best > -1900);
  }
}

// 4b. Compute per-col shared max exponent for B[K, N] over [k_off, k_off + k_blk)
// Dispatch: workgroups = (N, 1, 1)
@compute @workgroup_size(256)
fn ozaki_col_max_exp(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let col = wid.x;
  let N = fp.p1;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  if (col >= N) { return; }
  let tid = lid.x;
  var mx: i32 = -2000;
  var k = tid;
  while (k < k_blk) {
    let gk = k_off + k;
    if (gk < K) {
      let e = f64_unbiased_exp(in_b[gk * N + col]);
      if (e > mx) { mx = e; }
    }
    k = k + 256u;
  }
  sm_exp[tid] = mx;
  workgroupBarrier();
  var step: u32 = 128u;
  while (step > 0u) {
    if (tid < step) {
      sm_exp[tid] = max(sm_exp[tid], sm_exp[tid + step]);
    }
    workgroupBarrier();
    step = step >> 1u;
  }
  if (tid == 0u) {
    let best = sm_exp[0];
    exp_buf[col] = select(-2000, best + 3, best > -1900);
  }
}

// 4c. Slice A[M, k_off..k_off+k_blk] into 7 contiguous f32 planes out_f32[s * M * k_pad + row * k_pad + k]
// Here p5 = k_pad (multiple of 4 >= k_blk for fast vec4 sgemm_v2_tiled!).
@compute @workgroup_size(256)
fn ozaki_slice_a(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = fp.p0;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  let k_pad = fp.p5;
  let total = M * k_pad;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let row = idx / k_pad;
  let lk = idx - row * k_pad;
  let gk = k_off + lk;
  var sl: array<f32, 7>;
  if (lk < k_blk && gk < K) {
    sl = _ozaki_slice_7(in_a[row * K + gk], exp_a[row]);
  }
  for (var s: u32 = 0u; s < 7u; s = s + 1u) {
    out_f32[s * total + idx] = sl[s];
  }
}

// 4d. Slice B[k_off..k_off+k_blk, N] into 7 contiguous f32 planes out_f32[s * k_pad * n_pad + k * n_pad + col]
// Here p0 = n_pad (multiple of 4 >= N), p1 = N, p2 = K, p3 = k_off, p4 = k_blk, p5 = k_pad.
@compute @workgroup_size(256)
fn ozaki_slice_b(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let n_pad = fp.p0;
  let N = fp.p1;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  let k_pad = fp.p5;
  let total = k_pad * n_pad;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let lk = idx / n_pad;
  let col = idx - lk * n_pad;
  let gk = k_off + lk;
  var sl: array<f32, 7>;
  if (lk < k_blk && gk < K && col < N) {
    sl = _ozaki_slice_7(in_b[gk * N + col], exp_b[col]);
  }
  for (var s: u32 = 0u; s < 7u; s = s + 1u) {
    out_f32[s * total + idx] = sl[s];
  }
}

// 4e. Accumulate `num_planes` (1..7) exact integer f32 slice product planes
// `in_f32[slot * M * n_pad + row * n_pad + col]` sharing the SAME Ozaki diagonal
// (same exponent shift!) into `out_c[row * N + col]` (vec2<u32> IEEE-754 f64).
// Every slice product is an exact integer in [-2^23, +2^23], so summing up to 7
// planes in `i32` (max +-58.7M << 2^31) is 100% BIT-EXACT and cuts soft_f64
// additions & global f64 read-modify-writes by 4x (28 -> 7 passes per K-block)!
// p0 = M, p1 = N, p2 = n_pad, p3 = bitcast<u32>(plane_shift),
// p4 = init_zero (1u on very first plane), p5 = num_planes (1..7; 0 treated as 1).
@compute @workgroup_size(256)
fn ozaki_accum_plane(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = fp.p0;
  let N = fp.p1;
  let n_pad = fp.p2;
  let plane_shift = bitcast<i32>(fp.p3);
  let init_zero = fp.p4;
  let num_planes = max(1u, fp.p5);
  let total = M * N;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let row = idx / N;
  let col = idx - row * N;
  let ea = exp_a[row];
  let eb = exp_b[col];
  var term = F64_ZERO;
  if (ea > -1900 && eb > -1900) {
    let plane_stride = M * n_pad;
    let base_off = row * n_pad + col;
    var sum_i: i32 = 0;
    for (var s: u32 = 0u; s < num_planes; s = s + 1u) {
      sum_i = sum_i + i32(in_f32[s * plane_stride + base_off]);
    }
    if (sum_i != 0) {
      term = f64_from_i32_ldexp(sum_i, ea + eb + plane_shift);
    }
  }
  if (init_zero != 0u) {
    out_c[idx] = term;
  } else {
    out_c[idx] = f64_add(out_c[idx], term);
  }
}

// 4f. Finalize C = alpha * acc + beta * C_orig in bit-exact IEEE-754 f64.
// in_a = acc[M*N], out_c = C[M*N].
@compute @workgroup_size(256)
fn ozaki_finalize_c(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let total = fp.p0 * fp.p1;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  var res = f64_mul(fp.alpha, in_a[idx]);
  if (!f64_is_zero(fp.beta)) {
    res = f64_add(res, f64_mul(fp.beta, out_c[idx]));
  }
  out_c[idx] = res;
}

// 4g. Ozaki-INT8 (DP4A): Pack A[M, k_off..k_off+k_blk] into 7 packed 4xI8 u32 planes:
//     out_u32[s * (M * k4) + row * k4 + g] packs K-elements (4*g + 0..3).
//     p0 = M, p2 = K, p3 = k_off, p4 = k_blk, p5 = k4 (ceil(k_blk / 4)).
@compute @workgroup_size(256)
fn ozaki_slice_a_i8(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = fp.p0;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  let k4 = fp.p5;
  let total = M * k4;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let row = idx / k4;
  let g = idx - row * k4;
  let ea = exp_a[row];
  let lk0 = g * 4u;
  var s0: array<i32, 7>;
  var s1: array<i32, 7>;
  var s2: array<i32, 7>;
  var s3: array<i32, 7>;
  if (lk0 < k_blk && k_off + lk0 < K) { s0 = _ozaki_slice_7_i32(in_a[row * K + k_off + lk0], ea); }
  if (lk0 + 1u < k_blk && k_off + lk0 + 1u < K) { s1 = _ozaki_slice_7_i32(in_a[row * K + k_off + lk0 + 1u], ea); }
  if (lk0 + 2u < k_blk && k_off + lk0 + 2u < K) { s2 = _ozaki_slice_7_i32(in_a[row * K + k_off + lk0 + 2u], ea); }
  if (lk0 + 3u < k_blk && k_off + lk0 + 3u < K) { s3 = _ozaki_slice_7_i32(in_a[row * K + k_off + lk0 + 3u], ea); }
  for (var s: u32 = 0u; s < 7u; s = s + 1u) {
    out_u32[s * total + idx] = _pack4_i8(s0[s], s1[s], s2[s], s3[s]);
  }
}

// 4h. Ozaki-INT8 (DP4A): Pack B[k_off..k_off+k_blk, N] into 7 packed 4xI8 u32 planes:
//     out_u32[s * (k4 * n_pad) + g * n_pad + col] packs K-elements (4*g + 0..3) for column `col`.
//     p0 = n_pad, p1 = N, p2 = K, p3 = k_off, p4 = k_blk, p5 = k4.
@compute @workgroup_size(256)
fn ozaki_slice_b_i8(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let n_pad = fp.p0;
  let N = fp.p1;
  let K = fp.p2;
  let k_off = fp.p3;
  let k_blk = fp.p4;
  let k4 = fp.p5;
  let total = k4 * n_pad;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let g = idx / n_pad;
  let col = idx - g * n_pad;
  let lk0 = g * 4u;
  var s0: array<i32, 7>;
  var s1: array<i32, 7>;
  var s2: array<i32, 7>;
  var s3: array<i32, 7>;
  if (col < N) {
    let eb = exp_b[col];
    if (lk0 < k_blk && k_off + lk0 < K) { s0 = _ozaki_slice_7_i32(in_b[(k_off + lk0) * N + col], eb); }
    if (lk0 + 1u < k_blk && k_off + lk0 + 1u < K) { s1 = _ozaki_slice_7_i32(in_b[(k_off + lk0 + 1u) * N + col], eb); }
    if (lk0 + 2u < k_blk && k_off + lk0 + 2u < K) { s2 = _ozaki_slice_7_i32(in_b[(k_off + lk0 + 2u) * N + col], eb); }
    if (lk0 + 3u < k_blk && k_off + lk0 + 3u < K) { s3 = _ozaki_slice_7_i32(in_b[(k_off + lk0 + 3u) * N + col], eb); }
  }
  for (var s: u32 = 0u; s < 7u; s = s + 1u) {
    out_u32[s * total + idx] = _pack4_i8(s0[s], s1[s], s2[s], s3[s]);
  }
}

// 4i. Ozaki-INT8 (DP4A): Accumulate `num_planes` exact `i32` planes from `igemm_dp4a_nn`
//     sharing the same Ozaki diagonal directly into `out_c[idx]` (IEEE-754 f64).
//     Safe without i32 overflow for K_blk <= 16,384 (1 single K-block for up to 16K x 16K!).
@compute @workgroup_size(256)
fn ozaki_accum_i32_plane(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let M = fp.p0;
  let N = fp.p1;
  let n_pad = fp.p2;
  let plane_shift = bitcast<i32>(fp.p3);
  let init_zero = fp.p4;
  let num_planes = max(1u, fp.p5);
  let total = M * N;
  let idx = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (idx >= total) { return; }
  let row = idx / N;
  let col = idx - row * N;
  let ea = exp_a[row];
  let eb = exp_b[col];
  var term = F64_ZERO;
  if (ea > -1900 && eb > -1900) {
    let plane_stride = M * n_pad;
    let base_off = row * n_pad + col;
    var sum_i: i32 = 0;
    for (var s: u32 = 0u; s < num_planes; s = s + 1u) {
      sum_i = sum_i + in_i32[s * plane_stride + base_off];
    }
    if (sum_i != 0) {
      term = f64_from_i32_ldexp(sum_i, ea + eb + plane_shift);
    }
  }
  if (init_zero != 0u) {
    out_c[idx] = term;
  } else {
    out_c[idx] = f64_add(out_c[idx], term);
  }
}
