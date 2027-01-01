// ============================================================================
// @suzuenhasa/wgnum — Zero-Dependency WebGPU Numerics Toolkit SDK
// Provides clean, pipeline-cached GPU APIs for:
//   - Core     (df64 auto-canary helpers, Stream Copy, Deadlock-Free Scan & Radix Sort KV)
//   - wgBLAS   (SGEMM NN/NT, DF64-GEMM, SSYRK, STRSM, AXPY, exact df64 DOT)
//   - wgSOLVER (Polar 3x3, Batched potrf/syevj/gesvdj, Single-WG 32x32 syevj/gesvdj,
//               Blocked potrf/getrf/laswp/strsm/geqrf/qr_apply_tw, Tall-Skinny Subspace Ops)
//   - wgSPARSE (CSR/SELL-32/BSR 3x3 SpMV, SpMM, SDDMM, gtsv2,
//               Deadlock-Free Level-Set SpSV & IC(0), csrcolor)
//   - wgFFT    (1D Radix-2/4 & multi-64 C2C, Fused R2C/C2R, 2D C2C & Transpose, 14-digit df64)
//   - wgRAND   (Bit-Exact cuRAND Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Exp/Gamma, Sobol32 QMC)
//   - wgTENSOR (N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce Contig/Strided, Batched SGEMM & einsum)
//   - wgDNN    (Conv2D Im2Col/Col2Im/BiasAct, Depthwise 3x3, Softmax/Bwd, LayerNorm/RMSNorm, BatchNorm2D,
//               Pool2D, Activations/SwiGLU, O(N) VRAM FlashAttention-2 D=32/64/128 + GQA + Lower-Right Causal + LSE)
//   - wgGRAPH  (Frontier BFS, Weighted SSSP, PageRank CSR/SELL-32, Shiloach-Vishkin CC, Triangle Count & Jaccard)
//   - wgSPATIAL(Morton 3D, Karras LBVH, Race-Free Double-Buffered Refit, Exact k-NN, Radius Search, PIP, Haversine)
// ============================================================================

import { SHADER_MANIFEST, listAllShaders } from "./manifest.js";

export { SHADER_MANIFEST, listAllShaders };

// ---------------- Pure Host Precision & Sparse Format Helpers ----------------

/** Split an IEEE-754 float64 scalar into an exact double-float (hi, lo) pair (~48-bit mantissa). */
export function f64ToDf64(x) {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

/** Pack a Float64Array into an interleaved df64 Float32Array ([hi0, lo0, hi1, lo1, ...]). */
export function packDf64Array(srcF64) {
  const out = new Float32Array(srcF64.length * 2);
  for (let i = 0; i < srcF64.length; i++) {
    const hi = Math.fround(srcF64[i]);
    out[2 * i] = hi;
    out[2 * i + 1] = Math.fround(srcF64[i] - hi);
  }
  return out;
}

/** Unpack an interleaved df64 Float32Array back into a Float64Array. */
export function unpackDf64Array(srcDf64) {
  const n = srcDf64.length >>> 1;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = srcDf64[2 * i] + srcDf64[2 * i + 1];
  }
  return out;
}

// ---------------- IEEE-754 Binary16 (FP16) Host Conversion Helpers ----------------

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

/** Convert a JS number to IEEE-754 binary16 bit pattern (u16, round-to-nearest-even). */
export function f32ToF16Bits(val) {
  _f32Scratch[0] = val;
  const bits = _u32Scratch[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = (bits >>> 23) & 0xff;
  let mant = bits & 0x007fffff;

  if (exp === 0xff) {
    // Inf or NaN
    if (mant !== 0) return sign | 0x7e00 | (mant >>> 13) | 1;
    return sign | 0x7c00;
  }
  const unbiased = exp - 127;
  if (unbiased > 15) {
    // Overflow -> +-Infinity
    return sign | 0x7c00;
  }
  if (unbiased >= -14) {
    // Normal binary16 with round-to-nearest-even
    const hExp = unbiased + 15;
    const halfMant = mant >>> 13;
    const roundBit = (mant >>> 12) & 1;
    const sticky = mant & 0xfff;
    let res = sign | (hExp << 10) | halfMant;
    if (roundBit && (sticky !== 0 || (halfMant & 1) !== 0)) res += 1;
    return res & 0xffff;
  }
  if (unbiased >= -25) {
    // Subnormal binary16
    const fullMant = 0x00800000 | mant;
    const shift = -14 - unbiased + 13; // 14..24
    const subMant = fullMant >>> shift;
    const remMask = (1 << shift) - 1;
    const rem = fullMant & remMask;
    const half = 1 << (shift - 1);
    let res = sign | subMant;
    if (rem > half || (rem === half && (subMant & 1) !== 0)) res += 1;
    return res & 0xffff;
  }
  return sign; // Underflow to signed zero
}

/** Convert an IEEE-754 binary16 bit pattern (u16) back into an exact JS number. */
export function f16BitsToF32(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;
  if (exp === 0) {
    return sign * mant * (2 ** -24);
  }
  if (exp === 31) {
    return mant === 0 ? sign * Infinity : NaN;
  }
  return sign * (1 + mant / 1024) * (2 ** (exp - 15));
}

/** Pack a Float32Array / ArrayLike<number> into a Uint16Array of IEEE-754 binary16 values. */
export function packF16Array(src) {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) out[i] = f32ToF16Bits(src[i]);
  return out;
}

/** Unpack a Uint16Array of IEEE-754 binary16 values back into a Float32Array. */
export function unpackF16Array(srcU16) {
  const out = new Float32Array(srcU16.length);
  for (let i = 0; i < srcU16.length; i++) out[i] = f16BitsToF32(srcU16[i]);
  return out;
}

// ---------------- 72-Bit Triple-Float (tf72) Exact BigInt Host Packers ----------------

function _bigBitLen(n) {
  return n === 0n ? 0 : n.toString(2).length;
}

function _f32ToExactDyadic(x) {
  if (x === 0) return { num: 0n, exp2: 0 };
  _f32Scratch[0] = x;
  const bits = _u32Scratch[0];
  const sign = (bits >>> 31) ? -1n : 1n;
  const exp = (bits >>> 23) & 0xff;
  const mant = bits & 0x007fffff;
  if (exp === 0) {
    return { num: sign * BigInt(mant), exp2: -149 };
  }
  return { num: sign * BigInt(0x00800000 | mant), exp2: exp - 150 };
}

function _roundRationalStepF32(p, q) {
  if (p === 0n) return { f: 0, remP: 0n, remQ: 1n };
  const sign = p < 0n ? -1 : 1;
  const a = p < 0n ? -p : p;
  let e = _bigBitLen(a) - _bigBitLen(q);
  // Adjust e so 2^e <= a / q < 2^(e + 1)
  while (true) {
    const cmpLo = e >= 0 ? (a < (q << BigInt(e))) : ((a << BigInt(-e)) < q);
    if (cmpLo) { e -= 1; continue; }
    const cmpHi = (e + 1) >= 0 ? (a >= (q << BigInt(e + 1))) : ((a << BigInt(-(e + 1))) >= q);
    if (cmpHi) { e += 1; continue; }
    break;
  }
  if (e < -149) return { f: 0, remP: p, remQ: q };
  if (e > 127) return { f: sign * Infinity, remP: 0n, remQ: 1n };

  // Target precision: 24 bits for normals, fewer for subnormals
  const precBits = e >= -126 ? 23 : Math.max(0, 149 + e);
  const shift = precBits - e; // value = (a / q) * 2^shift = m + rem / scaledQ
  let scaledA, scaledQ;
  if (shift >= 0) {
    scaledA = a << BigInt(shift);
    scaledQ = q;
  } else {
    scaledA = a;
    scaledQ = q << BigInt(-shift);
  }
  let m = scaledA / scaledQ;
  const rem = scaledA % scaledQ;
  const twice = rem << 1n;
  if (twice > scaledQ || (twice === scaledQ && (m & 1n) === 1n)) {
    m += 1n;
  }
  const f = Math.fround(sign * Number(m) * (2 ** (-shift)));
  // Compute exact remainder (p / q) - sign * m * 2^(-shift)
  const sBig = BigInt(sign);
  let remP, remQ;
  if (shift >= 0) {
    remP = (p << BigInt(shift)) - sBig * m * q;
    remQ = q << BigInt(shift);
  } else {
    remP = p - sBig * (m << BigInt(-shift)) * q;
    remQ = q;
  }
  // Trim shared powers of 2 to keep BigInt compact
  if (remP === 0n) return { f, remP: 0n, remQ: 1n };
  while ((remP & 1n) === 0n && (remQ & 1n) === 0n) {
    remP >>= 1n;
    remQ >>= 1n;
  }
  return { f, remP, remQ };
}

/**
 * Convert an exact BigInt rational `num / den` into a 72-bit triple-float `[x0, x1, x2]`
 * (~21.67 decimal digits, round-to-nearest-even at every limb, bypassing JS's 53-bit limit!).
 */
export function rationalToTf72(num, den = 1n) {
  let p = BigInt(num), q = BigInt(den);
  if (q === 0n) throw new RangeError("rationalToTf72: denominator cannot be 0");
  if (q < 0n) { p = -p; q = -q; }
  if (p === 0n) return [0, 0, 0];
  const s0 = _roundRationalStepF32(p, q);
  if (!Number.isFinite(s0.f)) return [s0.f, 0, 0];
  const s1 = _roundRationalStepF32(s0.remP, s0.remQ);
  const s2 = _roundRationalStepF32(s1.remP, s1.remQ);
  return [s0.f, s1.f, s2.f];
}

/**
 * Parse an arbitrary-precision decimal / scientific string (e.g. `"3.1415926535897932384626"`,
 * `"-1.234567890123456789012e-18"`) into an exact 72-bit triple-float `[x0, x1, x2]`.
 */
export function decimalToTf72(str) {
  const s = String(str).trim();
  const m = /^([+-]?)(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(s);
  if (!m) throw new SyntaxError(`decimalToTf72: invalid decimal literal "${str}"`);
  const neg = m[1] === "-";
  const intPart = m[2];
  const fracPart = m[3] ?? "";
  const exp10 = (m[4] ? parseInt(m[4], 10) : 0) - fracPart.length;
  let digits = BigInt(intPart + fracPart);
  if (digits === 0n) return [0, 0, 0];
  if (neg) digits = -digits;
  if (exp10 >= 0) {
    return rationalToTf72(digits * (10n ** BigInt(exp10)), 1n);
  }
  return rationalToTf72(digits, 10n ** BigInt(-exp10));
}

/** Split a JS Float64 number (53 bits) into an exact triple-float `[x0, x1, x2]`. */
export function f64ToTf72(x) {
  if (!Number.isFinite(x) || x === 0) return [Math.fround(x), 0, 0];
  const x0 = Math.fround(x);
  const r1 = x - x0;
  const x1 = Math.fround(r1);
  const x2 = Math.fround(r1 - x1);
  return [x0, x1, x2];
}

/** Collapse a triple-float `[x0, x1, x2]` to JS Float64 (53-bit preview). */
export function tf72ToF64(x0, x1, x2) {
  return (x0 + x1) + x2;
}

/** Convert a triple-float `(x0, x1, x2)` to an exact dyadic rational `{ num: BigInt, exp2: number }` (`num * 2^exp2`). */
export function tf72ToExactRational(x0, x1, x2) {
  const d0 = _f32ToExactDyadic(x0);
  const d1 = _f32ToExactDyadic(x1);
  const d2 = _f32ToExactDyadic(x2);
  const terms = [d0, d1, d2].filter((d) => d.num !== 0n);
  if (terms.length === 0) return { num: 0n, exp2: 0 };
  let minE = terms[0].exp2;
  for (const t of terms) if (t.exp2 < minE) minE = t.exp2;
  let num = 0n;
  for (const t of terms) num += t.num << BigInt(t.exp2 - minE);
  if (num === 0n) return { num: 0n, exp2: 0 };
  while ((num & 1n) === 0n) { num >>= 1n; minE += 1; }
  return { num, exp2: minE };
}

/** Format a 72-bit triple-float `(x0, x1, x2)` to an exact decimal string with `sigDigits` significant digits (default 22). */
export function tf72ToDecimal(x0, x1, x2, sigDigits = 22) {
  if (!Number.isFinite(x0)) return String(x0);
  const { num, exp2 } = tf72ToExactRational(x0, x1, x2);
  if (num === 0n) return "0";
  const neg = num < 0n;
  const a = neg ? -num : num;
  // Approximate base-10 exponent
  const approxLog10 = Math.floor((_bigBitLen(a) - 1 + exp2) * Math.LOG10E * Math.LN2);
  let e10 = approxLog10;
  const k = Math.max(1, sigDigits);
  const scalePow = (k - 1) - e10;
  // Compute scaled integer round(a * 2^exp2 * 10^scalePow)
  let p = a, q = 1n;
  if (exp2 >= 0) p <<= BigInt(exp2); else q <<= BigInt(-exp2);
  if (scalePow >= 0) p *= 10n ** BigInt(scalePow); else q *= 10n ** BigInt(-scalePow);
  let rounded = (p * 2n + q) / (2n * q);
  const tenK = 10n ** BigInt(k);
  const tenKm1 = 10n ** BigInt(k - 1);
  while (rounded >= tenK) {
    rounded = (rounded + 5n) / 10n;
    e10 += 1;
  }
  while (rounded > 0n && rounded < tenKm1) {
    p *= 10n;
    e10 -= 1;
    rounded = (p * 2n + q) / (2n * q);
  }
  const dig = rounded.toString().padStart(k, "0");
  const mant = k > 1 ? `${dig[0]}.${dig.slice(1)}` : dig;
  const signStr = neg ? "-" : "";
  if (e10 === 0) return `${signStr}${mant}`;
  return `${signStr}${mant}e${e10 >= 0 ? "+" : ""}${e10}`;
}

/** Pack an array of `[x0, x1, x2]` triples into a 16-byte-aligned `Float32Array` (`[x0, x1, x2, 0, ...]`). */
export function packTf72Array(triples) {
  const out = new Float32Array(triples.length * 4);
  for (let i = 0; i < triples.length; i++) {
    const t = triples[i];
    out[i * 4 + 0] = Math.fround(t[0]);
    out[i * 4 + 1] = Math.fround(t[1]);
    out[i * 4 + 2] = Math.fround(t[2]);
    out[i * 4 + 3] = 0;
  }
  return out;
}

/** Unpack a 16-byte-aligned `Float32Array` (`vec4<f32>`) into `Array<[x0, x1, x2]>`. */
export function unpackTf72Array(srcF32) {
  const n = srcF32.length >>> 2;
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = [srcF32[i * 4], srcF32[i * 4 + 1], srcF32[i * 4 + 2]];
  }
  return out;
}

/** Build exact FP64-split df64 twiddle table [cos_hi, cos_lo, sin_hi, sin_lo] for 1D FFT length N. */
export function buildDf64FftTwiddles(n) {
  const half = n >>> 1;
  const out = new Float32Array(half * 4);
  const step = (-2.0 * Math.PI) / n;
  for (let k = 0; k < half; k++) {
    const ang = step * k;
    const c = Math.cos(ang);
    const s = Math.sin(ang);
    const cHi = Math.fround(c), cLo = Math.fround(c - cHi);
    const sHi = Math.fround(s), sLo = Math.fround(s - sHi);
    out[k * 4 + 0] = cHi; out[k * 4 + 1] = cLo;
    out[k * 4 + 2] = sHi; out[k * 4 + 3] = sLo;
  }
  return out;
}

/** Convert standard CSR into CUDA 12/13 warp-coalesced SELL-32 (Sliced ELLPACK, C = 32). */
export function csrToSell32(rows, rowPtr, colIdx, vals) {
  const numSlices = Math.ceil(rows / 32);
  const sliceOff = new Uint32Array(numSlices + 1);
  let totalCols = 0;
  for (let s = 0; s < numSlices; s++) {
    sliceOff[s] = totalCols;
    let maxW = 0;
    const r0 = s * 32;
    const r1 = Math.min(rows, r0 + 32);
    for (let r = r0; r < r1; r++) {
      const w = rowPtr[r + 1] - rowPtr[r];
      if (w > maxW) maxW = w;
    }
    totalCols += maxW;
  }
  sliceOff[numSlices] = totalCols;

  const sellLen = totalCols * 32;
  const sellCol = new Uint32Array(sellLen);
  const sellVal = new Float32Array(sellLen);

  for (let s = 0; s < numSlices; s++) {
    const k0 = sliceOff[s];
    const r0 = s * 32;
    const r1 = Math.min(rows, r0 + 32);
    for (let lane = 0; lane < r1 - r0; lane++) {
      const r = r0 + lane;
      for (let p = rowPtr[r], k = 0; p < rowPtr[r + 1]; p++, k++) {
        const idx = ((k0 + k) << 5) + lane;
        sellCol[idx] = colIdx[p];
        sellVal[idx] = vals[p];
      }
    }
  }
  return { rows, numSlices, sliceOff, sellCol, sellVal, sellLen };
}

/**
 * General DAG Topological Level-Set Analysis for ANY lower-triangular CSR matrix
 * (sorted ascending columns per row, diagonal last).
 * Produces deadlock-free parallel waves guaranteed safe across NVIDIA, AMD, Intel & Apple Metal!
 */
export function analyzeLevelSets(rows, lowerRowPtr, lowerColIdx) {
  const rowLevel = new Uint32Array(rows);
  let maxLvl = 0;
  for (let r = 0; r < rows; r++) {
    let lv = 0;
    const pEnd = lowerRowPtr[r + 1] - 1; // exclude diagonal entry
    for (let p = lowerRowPtr[r]; p < pEnd; p++) {
      const c = lowerColIdx[p];
      if (c >= r) throw new Error(`analyzeLevelSets expects strictly lower-triangular off-diagonals (row ${r} col ${c})`);
      const cLv = rowLevel[c] + 1;
      if (cLv > lv) lv = cLv;
    }
    rowLevel[r] = lv;
    if (lv > maxLvl) maxLvl = lv;
  }

  const numLevels = maxLvl + 1;
  const levelCounts = new Uint32Array(numLevels);
  for (let r = 0; r < rows; r++) levelCounts[rowLevel[r]]++;

  const levelPtr = new Uint32Array(numLevels + 1);
  for (let l = 0; l < numLevels; l++) levelPtr[l + 1] = levelPtr[l] + levelCounts[l];

  const levelRows = new Uint32Array(rows);
  const cursor = new Uint32Array(levelPtr.subarray(0, numLevels));
  for (let r = 0; r < rows; r++) {
    levelRows[cursor[rowLevel[r]]++] = r;
  }
  return { rows, numLevels, levelPtr, levelCounts, levelRows, rowLevel };
}

/**
 * Build 32-bit Sobol direction number table [dims * 32] using exact Joe & Kuo (2010)
 * primitive polynomials over GF(2) up to 64 dimensions (cuRAND `CURAND_RNG_QUASI_SOBOL32` parity).
 */
export function buildSobol32DirectionTable(dims = 64) {
  // Joe-Kuo 6, dimensions 2..64. Check all 2,048 words against
  // curandGetDirectionVectors32(CURAND_DIRECTION_VECTORS_32_JOEKUO6).
  const JK = [
    [1,0,[1]], [2,1,[1,3]], [3,1,[1,3,1]],
    [3,2,[1,1,1]], [4,1,[1,1,3,3]], [4,4,[1,3,5,13]],
    [5,2,[1,1,5,5,17]], [5,4,[1,1,5,5,5]], [5,7,[1,1,7,11,19]],
    [5,11,[1,1,5,1,1]], [5,13,[1,1,1,3,11]], [5,14,[1,3,5,5,31]],
    [6,1,[1,3,3,9,7,49]], [6,13,[1,1,1,15,21,21]], [6,16,[1,3,1,13,27,49]],
    [6,19,[1,1,1,15,7,5]], [6,22,[1,3,1,15,13,25]], [6,25,[1,1,5,5,19,61]],
    [7,1,[1,3,7,11,23,15,103]], [7,4,[1,3,7,13,13,15,69]], [7,7,[1,1,3,13,7,35,63]],
    [7,8,[1,3,5,9,1,25,53]], [7,14,[1,3,1,13,9,35,107]], [7,19,[1,3,1,5,27,61,31]],
    [7,21,[1,1,5,11,19,41,61]], [7,28,[1,3,5,3,3,13,69]], [7,31,[1,1,7,13,1,19,1]],
    [7,32,[1,3,7,5,13,19,59]], [7,37,[1,1,3,9,25,29,41]], [7,41,[1,3,5,13,23,1,55]],
    [7,42,[1,3,7,3,13,59,17]], [7,50,[1,3,1,3,5,53,69]], [7,55,[1,1,5,5,23,33,13]],
    [7,56,[1,1,7,7,1,61,123]], [7,59,[1,1,7,9,13,61,49]], [7,62,[1,3,3,5,3,55,33]],
    [8,14,[1,3,1,15,31,13,49,245]], [8,21,[1,3,5,15,31,59,63,97]], [8,22,[1,3,1,11,11,11,77,249]],
    [8,38,[1,3,1,11,27,43,71,9]], [8,47,[1,1,7,15,21,11,81,45]], [8,49,[1,3,7,3,25,31,65,79]],
    [8,50,[1,3,1,1,19,11,3,205]], [8,52,[1,1,5,9,19,21,29,157]], [8,56,[1,3,7,11,1,33,89,185]],
    [8,67,[1,3,3,3,15,9,79,71]], [8,70,[1,3,7,11,15,39,119,27]], [8,84,[1,1,3,1,11,31,97,225]],
    [8,97,[1,1,1,3,23,43,57,177]], [8,103,[1,3,7,7,17,17,37,71]], [8,115,[1,3,1,5,27,63,123,213]],
    [8,122,[1,1,3,5,11,43,53,133]], [9,8,[1,3,5,5,29,17,47,173,479]], [9,13,[1,3,3,11,3,1,109,9,69]],
    [9,16,[1,1,1,5,17,39,23,5,343]], [9,22,[1,3,1,5,25,15,31,103,499]], [9,25,[1,1,1,11,11,17,63,105,183]],
    [9,44,[1,1,5,11,9,29,97,231,363]], [9,47,[1,1,5,15,19,45,41,7,383]], [9,52,[1,3,7,7,31,19,83,137,221]],
    [9,55,[1,1,1,3,23,15,111,223,83]], [9,59,[1,1,5,13,31,15,55,25,161]], [9,62,[1,1,3,13,25,47,39,87,257]],
  ];
  const D = Math.max(1, Math.min(dims, 64));
  const table = new Uint32Array(D * 32);
  for (let i = 0; i < 32; i++) table[i] = (1 << (31 - i)) >>> 0;
  for (let d = 1; d < D; d++) {
    const [s, a, m] = JK[d - 1];
    const base = d * 32;
    const v = new Uint32Array(32);
    for (let i = 0; i < s; i++) v[i] = (m[i] << (31 - i)) >>> 0;
    for (let i = s; i < 32; i++) {
      let val = (v[i - s] ^ (v[i - s] >>> s)) >>> 0;
      for (let k = 1; k < s; k++) {
        if ((a >>> (s - 1 - k)) & 1) val = (val ^ v[i - k]) >>> 0;
      }
      v[i] = val;
    }
    table.set(v, base);
  }
  return table;
}

/**
 * Parse a binary Einstein summation expression (e.g. "bhqd,bhkd->bhqk", "ijkl,klmn->ijmn")
 * into an exact TTGT (`Transpose-Transpose-GEMM-Transpose`) plan for `wg.tensor` + `wg.blas`!
 * Strictly validates syntax, rejects undeclared output indices, repeated/diagonal indices,
 * and unilateral single-operand reductions that cannot be executed as binary TTGT GEMM.
 */
export function parseEinsumPlan(expr, shapeA, shapeB) {
  if (typeof expr !== "string") throw new Error("parseEinsumPlan: expr must be a string");
  const cleaned = expr.replace(/\s+/g, "");
  const arrowParts = cleaned.split("->");
  if (arrowParts.length !== 2) {
    throw new Error(`Invalid einsum expression (expected exactly one '->'): "${expr}"`);
  }
  const [lhs, outModesStr] = arrowParts;
  const lhsParts = lhs.split(",");
  if (lhsParts.length !== 2) {
    throw new Error(`Invalid binary einsum expression (expected exactly two operands): "${expr}"`);
  }
  const [aStr, bStr] = lhsParts;
  if (!aStr || !bStr || !/^[a-zA-Z]+$/.test(aStr) || !/^[a-zA-Z]+$/.test(bStr) || (outModesStr.length > 0 && !/^[a-zA-Z]+$/.test(outModesStr))) {
    throw new Error(`Invalid einsum mode labels: "${expr}"`);
  }
  const aModes = [...aStr], bModes = [...bStr], oModes = [...outModesStr];
  if (!Array.isArray(shapeA) || !Array.isArray(shapeB) || aModes.length !== shapeA.length || bModes.length !== shapeB.length) {
    throw new Error(`Einsum rank mismatch: ${expr} vs [${shapeA}] and [${shapeB}]`);
  }
  if (new Set(aModes).size !== aModes.length) {
    throw new Error(`Unsupported repeated/diagonal index in left operand of "${expr}"`);
  }
  if (new Set(bModes).size !== bModes.length) {
    throw new Error(`Unsupported repeated/diagonal index in right operand of "${expr}"`);
  }
  if (new Set(oModes).size !== oModes.length) {
    throw new Error(`Invalid repeated index in output of "${expr}"`);
  }

  const dimSize = new Map();
  aModes.forEach((m, i) => {
    const s = shapeA[i];
    if (!Number.isInteger(s) || s <= 0) throw new Error(`Invalid dimension size ${s} for mode ${m}`);
    dimSize.set(m, s);
  });
  bModes.forEach((m, i) => {
    const s = shapeB[i];
    if (!Number.isInteger(s) || s <= 0) throw new Error(`Invalid dimension size ${s} for mode ${m}`);
    if (dimSize.has(m) && dimSize.get(m) !== s) throw new Error(`Mode ${m} size mismatch (${dimSize.get(m)} vs ${s})`);
    dimSize.set(m, s);
  });

  const aSet = new Set(aModes), bSet = new Set(bModes), oSet = new Set(oModes);
  for (const m of oModes) {
    if (!aSet.has(m) && !bSet.has(m)) {
      throw new Error(`Output mode "${m}" in "${expr}" does not appear in either input operand`);
    }
  }
  for (const m of aModes) {
    if (!bSet.has(m) && !oSet.has(m)) {
      throw new Error(`Unsupported unilateral reduction of mode "${m}" in left operand of "${expr}" (reduce first with encodeReduceContig/Strided)`);
    }
  }
  for (const m of bModes) {
    if (!aSet.has(m) && !oSet.has(m)) {
      throw new Error(`Unsupported unilateral reduction of mode "${m}" in right operand of "${expr}" (reduce first with encodeReduceContig/Strided)`);
    }
  }

  const batchModes = oModes.filter((m) => aSet.has(m) && bSet.has(m));
  const freeAModes = oModes.filter((m) => aSet.has(m) && !bSet.has(m));
  const freeBModes = oModes.filter((m) => !aSet.has(m) && bSet.has(m));
  const contractModes = [...aSet].filter((m) => bSet.has(m) && !oSet.has(m));

  const prod = (ms) => ms.reduce((acc, m) => acc * dimSize.get(m), 1);
  const permFor = (srcModes, targetOrder) => targetOrder.map((m) => srcModes.indexOf(m));
  const isIdentity = (perm) => perm.every((p, i) => p === i);

  const targetA = [...batchModes, ...freeAModes, ...contractModes];
  const targetATrans = [...batchModes, ...contractModes, ...freeAModes];
  const targetB = [...batchModes, ...contractModes, ...freeBModes];
  const targetBTrans = [...batchModes, ...freeBModes, ...contractModes];
  const targetC = [...batchModes, ...freeAModes, ...freeBModes];

  const permA = permFor(aModes, targetA);
  const permB = permFor(bModes, targetB);
  const permC = permFor(targetC, oModes);
  const needsPermA = !isIdentity(permA);
  const needsPermB = !isIdentity(permB);
  const canTransA = needsPermA && isIdentity(permFor(aModes, targetATrans));
  const canTransB = needsPermB && isIdentity(permFor(bModes, targetBTrans));

  return {
    expr: cleaned,
    batchModes, freeAModes, freeBModes, contractModes,
    batch: prod(batchModes), M: prod(freeAModes), N: prod(freeBModes), K: prod(contractModes),
    outShape: oModes.map((m) => dimSize.get(m)),
    permA, needsPermA, canTransA, targetAShape: targetA.map((m) => dimSize.get(m)),
    permB, needsPermB, canTransB, targetBShape: targetB.map((m) => dimSize.get(m)),
    permC, permCOut: permC, needsPermC: !isIdentity(permC), targetCShape: targetC.map((m) => dimSize.get(m)),
  };
}

// ---------------- Internal Validation Helpers ----------------

function isPow2(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/** Compute exact WebGPU storage buffer byte sizes for a triangle BVH with `nTris` triangles. */
export function bvhBufferSizes(nTris) {
  if (!Number.isInteger(nTris) || nTris < 0) {
    throw new RangeError(`bvhBufferSizes: nTris must be a non-negative integer (got ${nTris})`);
  }
  const nodeCount = nTris === 0 ? 1 : Math.max(1, 2 * nTris - 1);
  const triCount = Math.max(1, nTris);
  return {
    nodeCount,
    nodeBytes: nodeCount * 48,
    triBytes: triCount * 48,
    refitFlagBytes: Math.max(16, Math.max(1, nTris - 1) * 4),
  };
}

/**
 * Compute tight world-space bounding box `{ bboxMin, bboxMax, numTris }` for a triangle mesh.
 * Accepts tightly packed `Float32Array` vertices (`vertexStride = 3`, directly compatible with
 * Three.js `BufferGeometry.attributes.position.array`) or padded `vec4` vertices (`vertexStride = 4`),
 * with optional `Uint32Array | Uint16Array` index buffer.
 */
export function computeMeshBounds(vertices, indices = null, vertexStride = 3) {
  if (!Number.isInteger(vertexStride) || vertexStride < 3) {
    throw new RangeError(`computeMeshBounds: vertexStride must be an integer >= 3 (got ${vertexStride})`);
  }
  const numVerts = Math.floor((vertices?.length ?? 0) / vertexStride);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let numTris = 0;
  if (indices) {
    numTris = Math.floor(indices.length / 3);
    for (let i = 0; i < numTris * 3; i++) {
      const v = indices[i];
      if (!Number.isInteger(v) || v < 0 || v >= numVerts) {
        throw new RangeError(`computeMeshBounds: index ${v} out of range for ${numVerts} vertices`);
      }
      const off = v * vertexStride;
      const x = vertices[off], y = vertices[off + 1], z = vertices[off + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  } else {
    numTris = Math.floor(numVerts / 3);
    for (let v = 0; v < numTris * 3; v++) {
      const off = v * vertexStride;
      const x = vertices[off], y = vertices[off + 1], z = vertices[off + 2];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
  }
  if (numTris === 0) {
    return { bboxMin: [0, 0, 0], bboxMax: [1, 1, 1], numTris: 0 };
  }
  return { bboxMin: [minX, minY, minZ], bboxMax: [maxX, maxY, maxZ], numTris };
}

function assertMinBufSize(fnName, bufName, buf, minBytes) {
  if (!buf) throw new TypeError(`${fnName}: missing required buffer "${bufName}"`);
  if (typeof buf.size === "number" && buf.size < minBytes) {
    throw new RangeError(`${fnName}: buffer "${bufName}" is too small (${buf.size} B < required ${minBytes} B)`);
  }
}

function makeCompositeHandle(buffers) {
  const first = buffers[0];
  if (!first) return { destroy() {} };
  if (buffers.length === 1) return first;
  const extras = buffers.slice(1);
  const origDestroy = typeof first.destroy === "function" ? first.destroy.bind(first) : () => {};
  first.destroy = () => {
    origDestroy();
    for (const b of extras) b?.destroy?.();
  };
  return first;
}

/**
 * TLSF 4-bit bucket sizing: exact powers of 2 up to 1 KiB, then <= 12.5% padding.
 * Prevents slightly-above-power-of-2 shapes (e.g. `rfft [H, W/2+1]`) from doubling VRAM!
 */
export function tlsfPoolBucket(bytes) {
  const minB = Math.max(256, (bytes + 3) & ~3);
  if (minB <= 1024) {
    let b = 256;
    while (b < minB) b *= 2;
    return b;
  }
  if (minB > 0x70000000) return minB;
  const lz = Math.clz32(minB - 1);
  const shift = Math.max(0, 28 - lz);
  const mask = (1 << shift) - 1;
  return ((minB + mask) & ~mask) >>> 0;
}

/**
 * True-LRU TLSF WebGPU storage buffer pool.
 * Reuses scratch `GPUBuffer`s across dispatches & pillars with zero VRAM leaks
 * and O(1) LRU eviction when workload shapes change.
 */
export function createBufferPool(device, { maxPoolBytes: initMax = 0 } = {}) {
  let maxPoolBytes = Math.max(0, initMax);
  const buckets = new Map();     // `${usage}:${bucket}` -> Array<entry>
  const lru = new Set();         // insertion-ordered LRU of pooled entries
  const meta = new WeakMap();    // GPUBuffer -> { bucket, usage, poolable, destroyed }
  let pooledBytes = 0;
  let pooledBuffers = 0;
  let hits = 0;
  let misses = 0;

  function evictTo(targetMax) {
    while (pooledBytes > targetMax && lru.size > 0) {
      const oldest = lru.values().next().value;
      lru.delete(oldest);
      const list = buckets.get(oldest.key);
      if (list) {
        const idx = list.indexOf(oldest);
        if (idx >= 0) list.splice(idx, 1);
        if (list.length === 0) buckets.delete(oldest.key);
      }
      const m = meta.get(oldest.buffer);
      if (m) m.destroyed = true;
      oldest.buffer.destroy();
      pooledBytes -= oldest.bucket;
      pooledBuffers--;
    }
  }

  function acquire(bytes, usage = (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST), label = undefined) {
    const minSize = Math.max(16, (bytes + 3) & ~3);
    const bucket = maxPoolBytes > 0 ? tlsfPoolBucket(minSize) : minSize;
    if (maxPoolBytes > 0) {
      const key = `${usage}:${bucket}`;
      const list = buckets.get(key);
      if (list && list.length > 0) {
        const entry = list.pop();
        if (list.length === 0) buckets.delete(key);
        lru.delete(entry);
        pooledBytes -= bucket;
        pooledBuffers--;
        hits++;
        const m = meta.get(entry.buffer);
        if (m) m.inPool = false;
        return entry.buffer;
      }
    }
    misses++;
    const buffer = device.createBuffer({ size: bucket, usage, ...(label ? { label } : {}) });
    meta.set(buffer, { bucket, usage, poolable: maxPoolBytes > 0, inPool: false, destroyed: false });
    return buffer;
  }

  function release(buffer, forceDestroy = false) {
    if (!buffer) return;
    const m = meta.get(buffer);
    if (!m) { buffer.destroy?.(); return; }
    if (m.destroyed || m.inPool) return;
    if (!forceDestroy && m.poolable && maxPoolBytes > 0 && m.bucket <= maxPoolBytes) {
      evictTo(maxPoolBytes - m.bucket);
      if (pooledBytes + m.bucket <= maxPoolBytes) {
        const key = `${m.usage}:${m.bucket}`;
        const entry = { buffer, bucket: m.bucket, key };
        let list = buckets.get(key);
        if (!list) { list = []; buckets.set(key, list); }
        list.push(entry);
        lru.add(entry);
        pooledBytes += m.bucket;
        pooledBuffers++;
        m.inPool = true;
        return;
      }
    }
    m.destroyed = true;
    buffer.destroy();
  }

  function wrapHandle(buffer) {
    return { buffer, destroy() { release(buffer); } };
  }

  function clear() {
    evictTo(0);
  }

  function setMaxBytes(nextMax) {
    maxPoolBytes = Math.max(0, nextMax);
    evictTo(maxPoolBytes);
  }

  function stats() {
    return { pooledBuffers, pooledBytes, maxPoolBytes, hits, misses };
  }

  function bufferBytes(buffer) {
    return meta.get(buffer)?.bucket ?? buffer?.size ?? 0;
  }

  return { acquire, release, wrapHandle, clear, setMaxBytes, stats, bufferBytes };
}

// ---------------- WebGPU Device Runtime, Dual-GPU Probing & Pipeline Cache ----------------

const deviceAdapterInfoMap = new WeakMap();

/**
 * Score a `GPUAdapter` for compute capability.
 * Strongly prefers real hardware over software fallbacks (`llvmpipe`/`SwiftShader`),
 * rewards Tensor Cores (`subgroup-matrix` i8/f16), `shader-f16`, `subgroups`, discrete
 * GPUs, and larger VRAM/workgroup storage limits.
 */
export function scoreGpuAdapter(adapter) {
  if (!adapter) return -Infinity;
  const info = adapter.info ?? {};
  const isFallback = Boolean(adapter.isFallbackAdapter || info.isFallbackAdapter);
  const vendor = String(info.vendor ?? "").toLowerCase();
  const arch = String(info.architecture ?? "").toLowerCase();
  const desc = String(info.description ?? info.device ?? "").toLowerCase();
  const combined = `${vendor} ${arch} ${desc}`;
  const isSoft = isFallback || /swiftshader|llvmpipe|lavapipe|microsoft basic render|software/.test(combined);
  let score = isSoft ? -100000 : 10000;
  const feats = adapter.features;
  const hasF16 = Boolean(feats?.has?.("shader-f16"));
  const hasSubgroups = Boolean(feats?.has?.("subgroups"));
  const hasSm = Boolean(feats?.has?.("chromium-experimental-subgroup-matrix"));
  const rawSm = info.subgroupMatrixConfigs ?? adapter.subgroupMatrixConfigs ?? null;
  const smConfigs = rawSm && typeof rawSm[Symbol.iterator] === "function" ? [...rawSm] : [];
  const hasTcI8 = hasSm && smConfigs.some((c) => c.componentType === "i8" && c.resultComponentType === "i32" && c.M === 16 && c.N === 16 && c.K === 32);
  const hasTcF16 = hasSm && hasF16 && smConfigs.some((c) => c.componentType === "f16" && c.resultComponentType === "f32" && (c.M === 16 || c.M === 8));
  if (hasTcI8) score += 4000;
  if (hasTcF16) score += 3000;
  if (hasF16) score += 800;
  if (hasSubgroups) score += 400;
  const isIntegratedHint = /intel|uhd|iris|integrated|radeon\(tm\) graphics|vega \d|raphael|phoenix/.test(combined);
  if (/nvidia|amd|ati/.test(vendor) && !isIntegratedHint) score += 600;
  if (/apple/.test(vendor)) score += 500;
  const maxBuf = Number(adapter.limits?.maxBufferSize ?? 0);
  const maxSmem = Number(adapter.limits?.maxComputeWorkgroupStorageSize ?? 0);
  score += Math.min(500, Math.floor(maxBuf / (64 * 1024 * 1024)));
  score += Math.min(200, Math.floor(maxSmem / 1024));
  return score;
}

function describeAdapterDiagnostic(entry, totalExposed) {
  const ua = typeof navigator !== "undefined" ? String(navigator.userAgent ?? "") : "";
  const isLinux = /linux/i.test(ua) && !/android/i.test(ua);
  const isFirefox = /firefox/i.test(ua);
  if (entry.isSoftware) {
    if (isLinux) {
      return isFirefox
        ? "Software WebGPU adapter detected on Linux Firefox — check about:support Graphics and launch with DRI_PRIME=1 or NVIDIA PRIME offload."
        : `Software WebGPU adapter (${entry.label}) detected on Linux — in chrome://flags (or vivaldi://flags) enable #enable-vulkan; on Wayland also set #ozone-platform-hint to X11 (--ozone-platform=x11, since Chromium blocks native Wayland + Vulkan). On NVIDIA Optimus, launch with __NV_PRIME_RENDER_OFFLOAD=1.`;
    }
    return `Software fallback adapter (${entry.label}) active — ensure hardware GPU acceleration is enabled in browser settings.`;
  }
  if (totalExposed === 1 && entry.isLikelyIntegrated && isLinux) {
    return `Only integrated GPU (${entry.label}) exposed to browser. On Linux Optimus (Intel/AMD + NVIDIA), enable #enable-vulkan (plus #ozone-platform-hint=X11 on Wayland) and launch via "Launch using Dedicated Graphics Card" or __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia.`;
  }
  if (totalExposed > 1) {
    return `${totalExposed} GPUs exposed live — you can switch between them dynamically with zero browser restart!`;
  }
  return null;
}

/**
 * Probe all WebGPU adapters exposed by the browser (`"high-performance"` + `"low-power"`),
 * deduplicate them, score their compute capabilities, and return them sorted best-first!
 * Enables live dual-GPU switching (e.g., iGPU vs NVIDIA dGPU) without restarting the browser
 * whenever the browser's Vulkan/DXGI/Metal GPU process sees both adapters.
 */
export async function probeAvailableAdapters() {
  if (!globalThis.navigator?.gpu) return [];
  const prefs = ["high-performance", "low-power"];
  const seen = new Map();
  for (const pref of prefs) {
    let adapter = null;
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: pref });
    } catch {
      adapter = null;
    }
    if (!adapter) continue;
    const info = adapter.info ?? (typeof adapter.requestAdapterInfo === "function" ? await adapter.requestAdapterInfo().catch(() => ({})) : {});
    const isFallback = Boolean(adapter.isFallbackAdapter || info.isFallbackAdapter);
    const key = [
      info.vendor ?? "", info.architecture ?? "", info.device ?? "", info.description ?? "",
      adapter.limits?.maxBufferSize ?? 0, adapter.limits?.maxComputeWorkgroupStorageSize ?? 0,
      isFallback ? "fb" : "hw",
    ].join("|");
    if (seen.has(key)) {
      seen.get(key).powerPreferences.push(pref);
      continue;
    }
    const vendor = String(info.vendor ?? "").toLowerCase();
    const arch = String(info.architecture ?? "").toLowerCase();
    const desc = String(info.description ?? info.device ?? "").toLowerCase();
    const combined = `${vendor} ${arch} ${desc}`;
    const isSoftware = isFallback || /swiftshader|llvmpipe|lavapipe|microsoft basic render|software/.test(combined);
    const isLikelyIntegrated = !isSoftware && (/intel|uhd|iris|integrated|radeon\(tm\) graphics|vega \d|raphael|phoenix/.test(combined));
    const rawSm = info.subgroupMatrixConfigs ?? adapter.subgroupMatrixConfigs ?? null;
    const smConfigs = rawSm && typeof rawSm[Symbol.iterator] === "function" ? [...rawSm] : [];
    const hasF16 = Boolean(adapter.features?.has?.("shader-f16"));
    const hasSubgroups = Boolean(adapter.features?.has?.("subgroups"));
    const hasSubgroupMatrix = Boolean(adapter.features?.has?.("chromium-experimental-subgroup-matrix"));
    const hasSubgroupMatrixI8 = hasSubgroupMatrix && smConfigs.some((c) => c.componentType === "i8" && c.resultComponentType === "i32" && c.M === 16 && c.N === 16 && c.K === 32);
    const labelParts = [info.vendor, info.architecture, info.description || info.device].filter(Boolean);
    const label = labelParts.length > 0 ? labelParts.join(" / ") : `WebGPU Adapter (${pref})`;
    seen.set(key, {
      adapter,
      powerPreference: pref,
      powerPreferences: [pref],
      label,
      info,
      isSoftware,
      isLikelyIntegrated,
      hasF16,
      hasSubgroups,
      hasSubgroupMatrix,
      hasSubgroupMatrixI8,
      subgroupMatrixConfigs: smConfigs,
      score: scoreGpuAdapter(adapter),
      diagnosticHint: null,
    });
  }
  const list = [...seen.values()].sort((a, b) => b.score - a.score);
  for (const entry of list) entry.diagnosticHint = describeAdapterDiagnostic(entry, list.length);
  return list;
}

/**
 * Request a WebGPU device with highest adapter limits & optional math features unlocked.
 * On dual-GPU systems, when `options.adapter` and `options.powerPreference` are omitted (or
 * `autoSelectBest: true`), probes BOTH `"high-performance"` and `"low-power"` and selects
 * the highest-scoring real hardware adapter automatically!
 */
export async function requestOptimalDevice(options = {}) {
  if (!globalThis.navigator?.gpu) {
    throw new Error("WebGPU (navigator.gpu) is not available in this runtime.");
  }
  let adapter = options.adapter ?? null;
  let availableAdapters = null;
  let diagnosticHint = null;

  if (!adapter && !options.powerPreference && options.autoSelectBest !== false) {
    availableAdapters = await probeAvailableAdapters();
    if (availableAdapters.length > 0) {
      adapter = availableAdapters[0].adapter;
      diagnosticHint = availableAdapters[0].diagnosticHint;
    }
  }
  if (!adapter) {
    adapter = await navigator.gpu.requestAdapter({
      powerPreference: options.powerPreference ?? "high-performance",
    });
  }
  if (!adapter) adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    const ua = typeof navigator !== "undefined" ? String(navigator.userAgent ?? "") : "";
    const isLinux = /linux/i.test(ua) && !/android/i.test(ua);
    throw new Error(
      isLinux
        ? "Failed to acquire WebGPU adapter on Linux. In chrome://flags (or vivaldi://flags), enable #enable-vulkan and #enable-unsafe-webgpu; on Wayland also set #ozone-platform-hint to X11 (--ozone-platform=x11)."
        : "Failed to acquire WebGPU adapter."
    );
  }

  const optional = ["timestamp-query", "shader-f16", "subgroups", "float32-filterable", "chromium-experimental-subgroup-matrix"];
  const requiredFeatures = optional.filter((f) => adapter.features.has(f));
  const lim = adapter.limits;
  const limitKeys = [
    "maxBufferSize",
    "maxStorageBufferBindingSize",
    "maxStorageBuffersPerShaderStage",
    "maxBindingsPerBindGroup",
    "maxComputeWorkgroupStorageSize",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupsPerDimension",
    "maxStorageBuffersInVertexStage",
    "maxStorageBuffersInFragmentStage",
  ];
  const requiredLimits = {};
  for (const k of limitKeys) {
    if (typeof lim[k] === "number") requiredLimits[k] = lim[k];
  }
  let device;
  try {
    device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  } catch {
    device = await adapter.requestDevice({ requiredFeatures });
  }
  if (adapter?.info) deviceAdapterInfoMap.set(device, adapter.info);
  return { adapter, device, features: requiredFeatures, availableAdapters: availableAdapters ?? [], diagnosticHint };
}

/**
 * Create a `@suzuenhasa/wgnum` GPU runtime bound to a `GPUDevice`.
 * Caches compiled WGSL shader modules & compute pipelines automatically, and
 * auto-probes `df64` hardware-FMA support on first `df64` use (falling back to
 * exact Veltkamp Dekker splitting on unfused-FMA backends like SwiftShader).
 */
export function createWgNum(device, options = {}) {
  const adapterInfo = options.adapterInfo ?? options.adapter?.info ?? device.adapterInfo ?? deviceAdapterInfoMap.get(device) ?? null;
  const hasSubgroups = Boolean(device.features?.has?.("subgroups"));
  const hasF16 = Boolean(device.features?.has?.("shader-f16"));
  const hasDp4a = Boolean(
    options.hasDp4a ??
    (typeof navigator !== "undefined" && navigator.gpu?.wgslLanguageFeatures?.has?.("packed_4x8_integer_dot_product"))
  );
  const fixedSubgroupSize = typeof options.subgroupSize === "number"
    ? options.subgroupSize
    : (adapterInfo && adapterInfo.subgroupMinSize > 0 && adapterInfo.subgroupMinSize === adapterInfo.subgroupMaxSize
        ? adapterInfo.subgroupMinSize
        : null);
  const hasWarp32Subgroups = hasSubgroups && fixedSubgroupSize === 32;
  const subgroupMatrix32Safe = hasSubgroups && (fixedSubgroupSize === null || fixedSubgroupSize === 32);
  const hasSubgroupMatrix = Boolean(device.features?.has?.("chromium-experimental-subgroup-matrix"));
  const rawSmConfigs = adapterInfo?.subgroupMatrixConfigs ?? options.adapter?.subgroupMatrixConfigs ?? null;
  const subgroupMatrixConfigs = rawSmConfigs && typeof rawSmConfigs[Symbol.iterator] === "function"
    ? [...rawSmConfigs]
    : [];
  let subgroupMatrixF16Tile = typeof options.subgroupMatrixF16Tile === "number" ? options.subgroupMatrixF16Tile : 0;
  let hasSubgroupMatrixI8 = Boolean(options.hasSubgroupMatrixI8 ?? false);
  const maxWgStorage = device.limits?.maxComputeWorkgroupStorageSize ?? 49152;
  if (hasSubgroupMatrix && subgroupMatrix32Safe) {
    for (const cfg of subgroupMatrixConfigs) {
      if (hasF16 && subgroupMatrixF16Tile === 0 && cfg.componentType === "f16" && cfg.resultComponentType === "f32") {
        if (maxWgStorage >= 46080 && cfg.M === 16 && cfg.N === 16 && cfg.K === 16) subgroupMatrixF16Tile = 16;
        else if (maxWgStorage >= 24576 && cfg.M === 8 && cfg.N === 8 && cfg.K === 8 && subgroupMatrixF16Tile === 0) subgroupMatrixF16Tile = 8;
      }
      if (maxWgStorage >= 40960 && cfg.componentType === "i8" && cfg.resultComponentType === "i32" && cfg.M === 16 && cfg.N === 16 && cfg.K === 32) {
        hasSubgroupMatrixI8 = true;
      }
    }
  }
  const isAppleVendor = String(adapterInfo?.vendor ?? "").toLowerCase().includes("apple");
  // Priority: INT8 Tensor Cores (119 TOPS on RTX 2070, 0 K-blocking!) -> FP16 Tensor Cores -> INT8 DP4A -> portable f32
  const ozakiBackend = hasSubgroupMatrixI8
    ? "tensor-core-i8"
    : ((hasSubgroupMatrix && hasF16 && subgroupMatrixF16Tile > 0)
        ? "tensor-core"
        : ((hasDp4a && !isAppleVendor) ? "dp4a-int8" : "f32"));
  function assertF16(fnName) {
    if (!hasF16) {
      throw new Error(`${fnName}: requires WebGPU optional feature "shader-f16" (not enabled on this GPUDevice)`);
    }
  }
  const explicitBase = options.shaderBaseUrl ? options.shaderBaseUrl.replace(/\/$/, "") : null;
  const pkgShaderBase = new URL("./shaders", import.meta.url).href.replace(/\/$/, "");
  const loadShaderText = options.loadShaderText ?? (async (relPath) => {
    if (explicitBase) {
      const r = await fetch(`${explicitBase}/${relPath}`, { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status} loading WGSL shader ${relPath}`);
      return r.text();
    }
    let r = await fetch(`${pkgShaderBase}/${relPath}`, { cache: "no-store" });
    if (!r.ok) r = await fetch(`/wgnum/shaders/${relPath}`, { cache: "no-store" });
    if (!r.ok) throw new Error(`HTTP ${r.status} loading WGSL shader ${relPath}`);
    return r.text();
  });

  const textCache = new Map();
  const moduleCache = new Map();
  const pipeCache = new Map();
  let df64CapsPromise = null;
  let dummyU32Buf = null;
  const pool = options.pool ?? createBufferPool(device, {
    maxPoolBytes: options.maxPoolBytes ?? (options.scratchPool ? 256 * 1024 * 1024 : 0),
  });

  function allocScratch(cleanup, bytes, usage = (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)) {
    const buf = pool.acquire(bytes, usage);
    cleanup.push(pool.wrapHandle(buf));
    return buf;
  }

  function getDummyU32() {
    if (!dummyU32Buf) {
      dummyU32Buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    return dummyU32Buf;
  }

  async function getSource(relPath) {
    if (!textCache.has(relPath)) textCache.set(relPath, await loadShaderText(relPath));
    return textCache.get(relPath);
  }

  async function getModule(group, name) {
    const key = `${group}/${name}`;
    if (moduleCache.has(key)) return moduleCache.get(key);
    const spec = SHADER_MANIFEST[group]?.[name];
    if (!spec) throw new Error(`Unknown wgnum shader: ${key}`);
    let code = "";
    if (spec.prepend) {
      for (const p of spec.prepend) code += (await getSource(p)) + "\n";
    }
    code += await getSource(spec.path);
    const mod = device.createShaderModule({ label: `wgnum:${key}`, code });
    moduleCache.set(key, mod);
    return mod;
  }

  async function getPipeline(group, name, entryPoint = "main") {
    const key = `${group}/${name}:${entryPoint}`;
    if (pipeCache.has(key)) return pipeCache.get(key);
    const module = await getModule(group, name);
    const pipe = device.createComputePipeline({
      label: `wgnum:${key}`,
      layout: "auto",
      compute: { module, entryPoint },
    });
    pipeCache.set(key, pipe);
    return pipe;
  }

  function makeUniform(data) {
    const bytes = Math.max(16, data.byteLength);
    const buf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  /**
   * Empirically probe the active GPU driver using `core/df64_canary.wgsl` to detect
   * whether WGSL `fma()` is true single-rounding hardware FMA or lowered to unfused
   * mul+add (e.g. SwiftShader / older software backends). Cached once per device!
   */
  async function detectDf64Capabilities() {
    if (typeof options.useFma === "boolean") {
      return {
        hasFusedFma: options.useFma,
        hasGuardedTwoSum: true,
        dekkerFallbackSafe: true,
        source: "option-override",
      };
    }
    if (df64CapsPromise) return df64CapsPromise;
    df64CapsPromise = (async () => {
      const aProd = 1.0 + 2 ** -12;
      const expectedProdLo = 2 ** -24;
      const expectedSumLo = Math.fround(1e-7 - (Math.fround(1.0 + 1e-7) - 1.0));
      let uBuf = null, outBuf = null, rdBuf = null;
      try {
        const pipe = await getPipeline("core", "df64_canary");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setFloat32(0, 0.0, true);
        dv.setFloat32(4, 1.0, true);
        dv.setFloat32(8, 1.0, true);
        dv.setFloat32(12, 1e-7, true);
        dv.setFloat32(16, aProd, true);
        dv.setFloat32(20, aProd, true);
        dv.setUint32(24, 6, true);
        dv.setUint32(28, 0, true);
        uBuf = makeUniform(new Uint8Array(ab));
        outBuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        rdBuf = device.createBuffer({ size: 208, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: { buffer: outBuf } },
          ],
        });
        const enc = device.createCommandEncoder({ label: "wgnum:df64_canary" });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1);
        pass.end();
        enc.copyBufferToBuffer(outBuf, 0, rdBuf, 0, 208);
        device.queue.submit([enc.finish()]);
        await rdBuf.mapAsync(GPUMapMode.READ);
        const f32 = new Float32Array(rdBuf.getMappedRange().slice(0));
        rdBuf.unmap();
        const guardSumLo = f32[3];
        const dekkerProdLo = f32[5];
        const fmaProdLo = f32[7];
        return {
          hasFusedFma: Math.abs(fmaProdLo - expectedProdLo) < 1e-12,
          hasGuardedTwoSum: Math.abs(guardSumLo - expectedSumLo) < 1e-12,
          dekkerFallbackSafe: Math.abs(dekkerProdLo - expectedProdLo) < 1e-12,
          fmaProdLo,
          dekkerProdLo,
          source: "gpu-canary",
        };
      } catch (_err) {
        return {
          hasFusedFma: false,
          hasGuardedTwoSum: true,
          dekkerFallbackSafe: true,
          source: "safe-fallback",
        };
      } finally {
        uBuf?.destroy?.();
        outBuf?.destroy?.();
        rdBuf?.destroy?.();
      }
    })();
    return df64CapsPromise;
  }

  async function resolveUseFma(useFma) {
    if (typeof useFma === "boolean") return useFma;
    const caps = await detectDf64Capabilities();
    return caps.hasFusedFma;
  }

  // For shaders that linearize workgroup_id.xy, balance rows so the last
  // row adds at most (rows - 1) idle workgroups to the whole dispatch.
  function dispatchLinear(pass, groups) {
    const limit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    const rows = Math.max(1, Math.ceil(groups / limit));
    pass.dispatchWorkgroups(Math.ceil(groups / rows), rows, 1);
  }

  async function encodeFftCopy(encoder, src, dst, bytes, handles) {
    if ((src.usage & GPUBufferUsage.COPY_SRC) && (dst.usage & GPUBufferUsage.COPY_DST)) {
      encoder.copyBufferToBuffer(src, 0, dst, 0, bytes);
    } else {
      // Both FFTs always produce a whole number of vec4<f32> values.
      handles.push(await coreApi.encodeStreamCopy(encoder, { countVec4: bytes / 16, src, dst }));
    }
  }

  // Forward reference helpers shared between namespaces
  async function encodeBatchedSgemmInternal(encoder, { batch, M, N, K, A, B, C, strideA = M * K, strideB = K * N, strideC = M * N, transA = false, transB = false, alpha = 1.0, beta = 0.0 }) {
    const pipe = await getPipeline("tensor", "batched_sgemm", "main");
    const nTiles = Math.ceil(N / 64), mTiles = Math.ceil(M / 64);
    const limit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    const flatten = nTiles > limit || mTiles > limit || batch > limit;
    const ab = new ArrayBuffer(48), dv = new DataView(ab);
    dv.setUint32(0, batch, true); dv.setUint32(4, M, true); dv.setUint32(8, N, true); dv.setUint32(12, K, true);
    dv.setUint32(16, strideA, true); dv.setUint32(20, strideB, true); dv.setUint32(24, strideC, true);
    dv.setUint32(28, (transA ? 1 : 0) | (transB ? 2 : 0) | (flatten ? 4 : 0), true);
    dv.setFloat32(32, alpha, true); dv.setFloat32(36, beta, true);
    const u = makeUniform(new Uint8Array(ab));
    const bg = device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: { buffer: A } },
        { binding: 2, resource: { buffer: B } },
        { binding: 3, resource: { buffer: C } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe); pass.setBindGroup(0, bg);
    if (flatten) dispatchLinear(pass, nTiles * mTiles * batch);
    else pass.dispatchWorkgroups(nTiles, mTiles, batch);
    pass.end();
    return u;
  }

  const coreApi = {
    async encodeStreamCopy(encoder, { countVec4, src, dst }) {
      const pipe = await getPipeline("core", "stream_copy", "main");
      const u = makeUniform(new Uint32Array([countVec4, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.min(32768, Math.ceil(countVec4 / 256)));
      pass.end();
      return u;
    },

    async encodeScanLocal(encoder, { nVec4, input, output, blockSums }) {
      const pipe = await getPipeline("core", "exclusive_scan", "scan_local");
      const u = makeUniform(new Uint32Array([nVec4, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: blockSums } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(nVec4 / 256));
      pass.end();
      return u;
    },

    async encodeScanAddOffsets(encoder, { nVec4, output, blockOffsets }) {
      const pipe = await getPipeline("core", "exclusive_scan", "add_offsets");
      const u = makeUniform(new Uint32Array([nVec4, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: blockOffsets } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(nVec4 / 256));
      pass.end();
      return u;
    },

    /** Full deadlock-free multi-pass exclusive scan over `n` u32 elements (supports ANY positive integer n!). */
    async encodeExclusiveScan(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n <= 0) {
        throw new RangeError(`encodeExclusiveScan: n must be a positive integer (got ${n})`);
      }
      if ((n & 3) !== 0) {
        const nPad = Math.ceil(n / 4) * 4;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];
        const inPad = allocScratch(cleanup, nPad * 4, S);
        const outPad = allocScratch(cleanup, nPad * 4, S);
        encoder.copyBufferToBuffer(input, 0, inPad, 0, n * 4);
        const h = await this.encodeExclusiveScan(encoder, { n: nPad, input: inPad, output: outPad });
        encoder.copyBufferToBuffer(outPad, 0, output, 0, n * 4);
        cleanup.unshift(h);
        return makeCompositeHandle(cleanup);
      }
      const nVec4 = n >>> 2;
      const numWgs = Math.ceil(nVec4 / 256);
      const cleanup = [];
      const makeBlk = (elems) => {
        const padded = Math.max(4, Math.ceil(elems / 4) * 4);
        return allocScratch(cleanup, padded * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      };
      if (numWgs === 1) {
        const dummy = makeBlk(4);
        cleanup.unshift(await this.encodeScanLocal(encoder, { nVec4, input, output, blockSums: dummy }));
        return makeCompositeHandle(cleanup);
      }
      const blk1 = makeBlk(numWgs);
      const blk1Off = makeBlk(numWgs);
      cleanup.unshift(await this.encodeScanLocal(encoder, { nVec4, input, output, blockSums: blk1 }));
      const blk1Pad = Math.ceil(numWgs / 4) * 4;
      cleanup.push(await this.encodeExclusiveScan(encoder, { n: blk1Pad, input: blk1, output: blk1Off }));
      cleanup.push(await this.encodeScanAddOffsets(encoder, { nVec4, output, blockOffsets: blk1Off }));
      return makeCompositeHandle(cleanup);
    },

    /** Full deadlock-free inclusive scan over `n` u32 elements (any positive integer n). */
    async encodeInclusiveScan(encoder, { n, input, output }) {
      const h1 = await this.encodeExclusiveScan(encoder, { n, input, output });
      const pipe = await getPipeline("core", "thrust_ops", "scan_inclusive_fix");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(n / 256));
      pass.end();
      return makeCompositeHandle([h1, u]);
    },

    /** Parallel reduction pass 1 (op: "sum" | "min" | "max" | "prod" | "sumSq"; sum/sumSq use df64!). */
    async encodeReducePass1(encoder, { n, input, partials, op = "sum", numWorkgroups, useFma }) {
      const opMap = { sum: 0, min: 1, max: 2, prod: 3, sumSq: 4 };
      const opCode = typeof op === "number" ? op : opMap[op];
      if (opCode === undefined || opCode < 0 || opCode > 4) {
        throw new RangeError(`encodeReducePass1: unsupported op "${op}"`);
      }
      const effectiveFma = await resolveUseFma(useFma);
      const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
      const pipe = await getPipeline("core", "thrust_ops", "reduce_f32_pass1");
      const ab = new ArrayBuffer(16), dv = new DataView(ab);
      dv.setUint32(0, n, true); dv.setUint32(4, opCode, true);
      dv.setFloat32(8, 0.0, true); dv.setUint32(12, effectiveFma ? 1 : 0, true);
      const u = makeUniform(new Uint8Array(ab));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 6, resource: { buffer: partials } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(wgs);
      pass.end();
      u.numWorkgroups = wgs;
      return u;
    },

    async encodeRadixHist(encoder, { n, shift, numWgs = Math.ceil(n / 256), keysIn, hist }) {
      const pipe = await getPipeline("core", "radix_sort_kv", "radix_hist");
      const u = makeUniform(new Uint32Array([n, shift, numWgs, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: hist } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(numWgs);
      pass.end();
      return u;
    },

    async encodeRadixScatter(encoder, { n, shift, numWgs = Math.ceil(n / 256), keysIn, valsIn, keysOut, valsOut, hist }) {
      const pipe = await getPipeline("core", "radix_sort_kv", "radix_scatter");
      const u = makeUniform(new Uint32Array([n, shift, numWgs, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 2, resource: { buffer: valsIn } },
          { binding: 3, resource: { buffer: keysOut } },
          { binding: 4, resource: { buffer: valsOut } },
          { binding: 5, resource: { buffer: hist } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(numWgs);
      pass.end();
      return u;
    },

    /** Complete deadlock-free 4-bit LSD GPU Radix Sort for `(u32, u32)` key-value pairs. Result lands in `(keysIn, valsIn)`. */
    async encodeRadixSortKV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp, bits = 32 }) {
      if (!Number.isInteger(n) || n <= 0) throw new RangeError(`encodeRadixSortKV: n must be positive (got ${n})`);
      if (!Number.isInteger(bits) || bits < 1 || bits > 32) throw new RangeError(`encodeRadixSortKV: bits must be in 1..32 (got ${bits})`);
      let numPasses = Math.ceil(bits / 4);
      if ((numPasses & 1) === 1) numPasses = Math.min(8, numPasses + 1); // even passes -> output lands back in (keysIn, valsIn)!
      const numWgs = Math.ceil(n / 256);
      const histLen = 16 * numWgs;
      const cleanup = [];
      const histBuf = allocScratch(cleanup, histLen * 4);
      const histOff = allocScratch(cleanup, histLen * 4);

      for (let p = 0; p < numPasses; p++) {
        const even = (p & 1) === 0;
        const kSrc = even ? keysIn : keysTmp;
        const vSrc = even ? valsIn : valsTmp;
        const kDst = even ? keysTmp : keysIn;
        const vDst = even ? valsTmp : valsIn;
        cleanup.push(await this.encodeRadixHist(encoder, { n, shift: p * 4, numWgs, keysIn: kSrc, hist: histBuf }));
        cleanup.push(await this.encodeExclusiveScan(encoder, { n: histLen, input: histBuf, output: histOff }));
        cleanup.push(await this.encodeRadixScatter(encoder, { n, shift: p * 4, numWgs, keysIn: kSrc, valsIn: vSrc, keysOut: kDst, valsOut: vDst, hist: histOff }));
      }
      return makeCompositeHandle(cleanup);
    },

    /** Complete IEEE-754 order-preserving FP32 Key-Value GPU Radix Sort (handles negative & positive floats!). */
    async encodeRadixSortF32KV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp }) {
      const cleanup = [];
      const uKeys = allocScratch(cleanup, Math.max(16, n * 4));
      const uKeysTmp = keysTmp ?? allocScratch(cleanup, Math.max(16, n * 4));
      const uValsTmp = valsTmp ?? allocScratch(cleanup, Math.max(16, n * 4));
      const pEnc = await getPipeline("core", "thrust_ops", "radix_f32_encode");
      const pDec = await getPipeline("core", "thrust_ops", "radix_f32_decode");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      const bgEnc = device.createBindGroup({
        layout: pEnc.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: uKeys } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pEnc); pass.setBindGroup(0, bgEnc); pass.dispatchWorkgroups(wgs); pass.end();

      const hSort = await this.encodeRadixSortKV(encoder, { n, keysIn: uKeys, valsIn, keysTmp: uKeysTmp, valsTmp: uValsTmp, bits: 32 });

      const bgDec = device.createBindGroup({
        layout: pDec.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: uKeys } },
          { binding: 4, resource: { buffer: keysIn } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pDec); pass.setBindGroup(0, bgDec); pass.dispatchWorkgroups(wgs); pass.end();

      cleanup.unshift(u, hSort);
      return makeCompositeHandle(cleanup);
    },

    /** Complete signed INT32 Key-Value GPU Radix Sort (XOR sign-bit flip before & after 32-bit sort). */
    async encodeRadixSortI32KV(encoder, { n, keysIn, valsIn, keysTmp, valsTmp }) {
      const cleanup = [];
      const uKeys = allocScratch(cleanup, Math.max(16, n * 4));
      const uKeysTmp = keysTmp ?? allocScratch(cleanup, Math.max(16, n * 4));
      const uValsTmp = valsTmp ?? allocScratch(cleanup, Math.max(16, n * 4));
      const pFlip = await getPipeline("core", "thrust_ops", "radix_i32_flip");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pFlip.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: keysIn } },
          { binding: 5, resource: { buffer: uKeys } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pFlip); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hSort = await this.encodeRadixSortKV(encoder, { n, keysIn: uKeys, valsIn, keysTmp: uKeysTmp, valsTmp: uValsTmp, bits: 32 });

      bg = device.createBindGroup({
        layout: pFlip.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: uKeys } },
          { binding: 5, resource: { buffer: keysIn } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pFlip); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      cleanup.unshift(u, hSort);
      return makeCompositeHandle(cleanup);
    },

    /** Stream compaction (`copy_if` / `select`) for f32 arrays using binary 0/1 flags. */
    async encodeCompactF32(encoder, { n, input, flags, output, scannedOut }) {
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });
      const pipe = await getPipeline("core", "thrust_ops", "compact_scatter_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 2, resource: { buffer: flags } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 4, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      const cleanup = [u, hScan];
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Stream compaction of indices `i` where `flags[i] != 0`. */
    async encodeCompactIndices(encoder, { n, flags, output, scannedOut }) {
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });
      const pipe = await getPipeline("core", "thrust_ops", "compact_scatter_u32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: flags } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      const cleanup = [u, hScan];
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Deduplicate a sorted u32 key array (`thrust::unique`). Optional `scannedOut` receives head offsets. */
    async encodeUniqueU32(encoder, { n, sortedKeys, uniqueOut, flagsOut, scannedOut }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const flags = flagsOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pMark = await getPipeline("core", "thrust_ops", "unique_mark_u32");
      const pScat = await getPipeline("core", "thrust_ops", "compact_scatter_u32");
      const u0 = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const u1 = makeUniform(new Uint32Array([n, 1, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pMark.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u0 } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 5, resource: { buffer: flags } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pMark); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });

      bg = device.createBindGroup({
        layout: pScat.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u1 } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 5, resource: { buffer: uniqueOut } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pScat); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u0, u1, hScan];
      if (!flagsOut) cleanup.push(flags);
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Segmented `reduce_by_key` over sorted u32 keys and f32 values (exact df64 per-segment sum!). */
    async encodeReduceByKey(encoder, { n, sortedKeys, values, uniqueKeysOut, sumsOut, flagsOut, scannedOut }) {
      const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const flags = flagsOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const scanBuf = scannedOut ?? device.createBuffer({ size: Math.max(16, n * 4), usage: S });
      const pMark = await getPipeline("core", "thrust_ops", "unique_mark_u32");
      const pSeg = await getPipeline("core", "thrust_ops", "reduce_by_key_seg");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const wgs = Math.ceil(n / 256);

      let bg = device.createBindGroup({
        layout: pMark.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 5, resource: { buffer: flags } },
        ],
      });
      let pass = encoder.beginComputePass();
      pass.setPipeline(pMark); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const hScan = await this.encodeExclusiveScan(encoder, { n, input: flags, output: scanBuf });

      bg = device.createBindGroup({
        layout: pSeg.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: values } },
          { binding: 2, resource: { buffer: sortedKeys } },
          { binding: 3, resource: { buffer: scanBuf } },
          { binding: 4, resource: { buffer: sumsOut } },
          { binding: 5, resource: { buffer: uniqueKeysOut } },
        ],
      });
      pass = encoder.beginComputePass();
      pass.setPipeline(pSeg); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();

      const cleanup = [u, hScan];
      if (!flagsOut) cleanup.push(flags);
      if (!scannedOut) cleanup.push(scanBuf);
      return makeCompositeHandle(cleanup);
    },

    /** Gather `dst[i] = src[indices[i]]` for f32 arrays. */
    async encodeGatherF32(encoder, { n, src, indices, dst }) {
      const pipe = await getPipeline("core", "thrust_ops", "gather_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: indices } },
          { binding: 4, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Scatter `dst[indices[i]] = src[i]` for f32 arrays. */
    async encodeScatterF32(encoder, { n, src, indices, dst }) {
      const pipe = await getPipeline("core", "thrust_ops", "scatter_f32");
      const u = makeUniform(new Uint32Array([n, 0, 0, 0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 2, resource: { buffer: indices } },
          { binding: 4, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
      return u;
    },

    // ---------------- Portable Zero-SFU Exact Trigonometry (24-bit f32 & 48-bit df64) ----------------

    _packTrig(n) {
      const ab = new ArrayBuffer(16), dv = new DataView(ab);
      dv.setUint32(0, n, true);
      dv.setUint32(4, 0, true);
      dv.setFloat32(8, 0.0, true);
      dv.setFloat32(12, 1.0, true);
      return makeUniform(new Uint8Array(ab));
    },

    /** Full 24-bit zero-SFU `(sin(x), cos(x))` with 4-part Cody-Waite range reduction (`output: vec2<f32>[n]`). */
    async encodeSincosExact(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeSincosExact: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeSincosExact", "input", input, n * 4);
      assertMinBufSize("encodeSincosExact", "output", output, n * 8);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_f32_sincos");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 4, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Full 24-bit zero-SFU `atan2(y, x)` (`output: f32[n]`, <= ~2.9 ULP across all quadrants). */
    async encodeAtan2Exact(encoder, { n, y, x, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeAtan2Exact: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeAtan2Exact", "y", y, n * 4);
      assertMinBufSize("encodeAtan2Exact", "x", x, n * 4);
      assertMinBufSize("encodeAtan2Exact", "output", output, n * 4);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_f32_atan2");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: y } },
          { binding: 2, resource: { buffer: x } },
          { binding: 3, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Full 24-bit zero-SFU `(asin(x), acos(x))` (`output: vec2<f32>[n]`, cancellation-free near |x| -> 1). */
    async encodeAsinAcosExact(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeAsinAcosExact: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeAsinAcosExact", "input", input, n * 4);
      assertMinBufSize("encodeAsinAcosExact", "output", output, n * 8);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_f32_asin_acos");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 4, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** 48-bit `df64` zero-SFU `(sin(x), cos(x))` (`input: df64[n]`, `output: vec4<f32>[n]` = `[sinHi,sinLo,cosHi,cosLo]`). */
    async encodeDf64Sincos(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeDf64Sincos: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeDf64Sincos", "input", input, n * 8);
      assertMinBufSize("encodeDf64Sincos", "output", output, n * 16);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_df64_sincos");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 5, resource: { buffer: input } },
          { binding: 7, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** 48-bit `df64` zero-SFU `atan2(y, x)` (`y, x, output: df64[n]`, sub-milliarcsecond across 60 decades). */
    async encodeDf64Atan2(encoder, { n, y, x, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeDf64Atan2: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeDf64Atan2", "y", y, n * 8);
      assertMinBufSize("encodeDf64Atan2", "x", x, n * 8);
      assertMinBufSize("encodeDf64Atan2", "output", output, n * 8);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_df64_atan2");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 5, resource: { buffer: y } },
          { binding: 6, resource: { buffer: x } },
          { binding: 4, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** 48-bit `df64` zero-SFU `(asin(x), acos(x))` (`input: df64[n]`, `output: vec4<f32>[n]` = `[asinHi,asinLo,acosHi,acosLo]`). */
    async encodeDf64AsinAcos(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeDf64AsinAcos: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeDf64AsinAcos", "input", input, n * 8);
      assertMinBufSize("encodeDf64AsinAcos", "output", output, n * 16);
      const pipe = await getPipeline("core", "trig_exact_batch", "trig_df64_asin_acos");
      const u = this._packTrig(n);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 5, resource: { buffer: input } },
          { binding: 7, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    // ---------------- 72-Bit Triple-Float (tf72 — ~21.67 Decimal Digits) ----------------

    _packTf72(p0, p1, p2, useFma) {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, p0, true);
      dv.setUint32(4, p1, true);
      dv.setUint32(8, p2, true);
      dv.setUint32(12, useFma ? 1 : 0, true);
      dv.setFloat32(16, 0.0, true);
      dv.setFloat32(20, 1.0, true);
      return makeUniform(new Uint8Array(ab));
    },

    /** Batch 72-bit `tf72` arithmetic (`op`: `"add"|"sub"|"mul"|"div"|"sqrt"` or `0..4`, `vec4<f32>` buffers). */
    async encodeTf72Arith(encoder, { n, op, a, b, out, useFma }) {
      const opMap = { add: 0, sub: 1, mul: 2, div: 3, sqrt: 4 };
      const opCode = typeof op === "number" ? op : opMap[op];
      if (opCode === undefined || opCode < 0 || opCode > 4) {
        throw new RangeError(`encodeTf72Arith: unsupported op "${op}"`);
      }
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeTf72Arith: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeTf72Arith", "a", a, n * 16);
      assertMinBufSize("encodeTf72Arith", "out", out, n * 16);
      if (opCode !== 4) assertMinBufSize("encodeTf72Arith", "b", b, n * 16);
      const effectiveFma = await resolveUseFma(useFma);
      const pipe = await getPipeline("core", "tf72_ops", "tf72_arith_batch");
      const u = this._packTf72(n, opCode, 0, effectiveFma);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b ?? a } },
          { binding: 3, resource: { buffer: out } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Exact 72-bit `tf72` dot product pass 1 -> writes `numWorkgroups` `vec4<f32>` partial sums. */
    async encodeTf72DotPass1(encoder, { n, a, b, partials, numWorkgroups, useFma }) {
      if (!Number.isInteger(n) || n <= 0) throw new RangeError(`encodeTf72DotPass1: invalid n (${n})`);
      const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
      assertMinBufSize("encodeTf72DotPass1", "a", a, n * 16);
      assertMinBufSize("encodeTf72DotPass1", "b", b, n * 16);
      assertMinBufSize("encodeTf72DotPass1", "partials", partials, wgs * 16);
      const effectiveFma = await resolveUseFma(useFma);
      const pipe = await getPipeline("core", "tf72_ops", "tf72_dot_pass1");
      const u = this._packTf72(n, 0, 0, effectiveFma);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b } },
          { binding: 3, resource: { buffer: partials } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();
      u.numWorkgroups = wgs;
      return u;
    },

    /** Tiled 72-bit `tf72` GEMM: `C[M,N] = A[M,K] * B[K,N]` (`vec4<f32>` layout). */
    async encodeTf72Gemm(encoder, { M, N, K, A, B, C, useFma }) {
      if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
        throw new RangeError(`encodeTf72Gemm: invalid dimensions (${M}x${N}x${K})`);
      }
      assertMinBufSize("encodeTf72Gemm", "A", A, M * K * 16);
      assertMinBufSize("encodeTf72Gemm", "B", B, K * N * 16);
      assertMinBufSize("encodeTf72Gemm", "C", C, M * N * 16);
      const effectiveFma = await resolveUseFma(useFma);
      const pipe = await getPipeline("core", "tf72_ops", "tf72_gemm");
      const u = this._packTf72(M, N, K, effectiveFma);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: A } },
          { binding: 2, resource: { buffer: B } },
          { binding: 3, resource: { buffer: C } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
      pass.end();
      return u;
    },

    /**
     * Single-WG 72-bit `tf72` Cholesky factorization & solve (`L * L^T = A`, `A * x = b`, `n = 1..32`).
     * Solves Hilbert `H14` (`k ~ 2.5e19`) where native CPU/CUDA IEEE-754 `float64` crashes!
     */
    async encodeTf72PotrfSolve(encoder, { n, A, b, L, x, status, useFma }) {
      if (!Number.isInteger(n) || n < 1 || n > 32) {
        throw new RangeError(`encodeTf72PotrfSolve: n must be an integer in 1..32 (got ${n})`);
      }
      assertMinBufSize("encodeTf72PotrfSolve", "A", A, n * n * 16);
      assertMinBufSize("encodeTf72PotrfSolve", "b", b, n * 16);
      assertMinBufSize("encodeTf72PotrfSolve", "L", L, n * n * 16);
      assertMinBufSize("encodeTf72PotrfSolve", "x", x, n * 16);
      assertMinBufSize("encodeTf72PotrfSolve", "status", status, 4);
      const effectiveFma = await resolveUseFma(useFma);
      const pipe = await getPipeline("core", "tf72_ops", "tf72_potrf_solve");
      const u = this._packTf72(n, 0, 0, effectiveFma);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: A } },
          { binding: 2, resource: { buffer: b } },
          { binding: 3, resource: { buffer: L } },
          { binding: 4, resource: { buffer: x } },
          { binding: 5, resource: { buffer: status } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      return u;
    },

    // ---------------- Bit-Exact Emulated IEEE-754 binary64 (soft_f64 — Zero-Copy Float64Array!) ----------------

    _packSoftF64(p0, p1, p2, p3 = 0, p4 = 0, p5 = 0, alpha = 1.0, beta = 0.0) {
      const ab = new ArrayBuffer(48), dv = new DataView(ab);
      dv.setUint32(0, p0 >>> 0, true);
      dv.setUint32(4, p1 >>> 0, true);
      dv.setUint32(8, p2 >>> 0, true);
      dv.setUint32(12, p3 >>> 0, true);
      dv.setUint32(16, p4 >>> 0, true);
      dv.setUint32(20, p5 >>> 0, true);
      dv.setFloat64(24, alpha, true);
      dv.setFloat64(32, beta, true);
      return makeUniform(new Uint8Array(ab));
    },

    /** Batch bit-exact IEEE-754 binary64 arithmetic (`op`: `"add"|"sub"|"mul"|"div"|"sqrt"` or `0..4`) on raw `Float64Array` buffers. */
    async encodeF64Arith(encoder, { n, op, a, b, out }) {
      const opMap = { add: 0, sub: 1, mul: 2, div: 3, sqrt: 4 };
      const opCode = typeof op === "number" ? op : opMap[op];
      if (opCode === undefined || opCode < 0 || opCode > 4) {
        throw new RangeError(`encodeF64Arith: unsupported op "${op}"`);
      }
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeF64Arith: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeF64Arith", "a", a, n * 8);
      assertMinBufSize("encodeF64Arith", "out", out, n * 8);
      if (opCode !== 4) assertMinBufSize("encodeF64Arith", "b", b, n * 8);
      const pipe = await getPipeline("core", "soft_f64_ops", "f64_arith_batch");
      const u = this._packSoftF64(n, opCode, 0);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b ?? a } },
          { binding: 3, resource: { buffer: out } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Exact widening GPU cast `f32[n] -> raw IEEE-754 Float64Array[n]` (`vec2<u32>`). */
    async encodeCastF32ToF64(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeCastF32ToF64: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeCastF32ToF64", "input", input, n * 4);
      assertMinBufSize("encodeCastF32ToF64", "output", output, n * 8);
      const pipe = await getPipeline("core", "soft_f64_ops", "f64_from_f32_batch");
      const u = this._packSoftF64(n, 0, 0);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 3, resource: { buffer: output } },
          { binding: 4, resource: { buffer: input } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Exact RNE narrowing GPU cast `raw IEEE-754 Float64Array[n] -> f32[n]`. */
    async encodeCastF64ToF32(encoder, { n, input, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeCastF64ToF32: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeCastF64ToF32", "input", input, n * 8);
      assertMinBufSize("encodeCastF64ToF32", "output", output, n * 4);
      const pipe = await getPipeline("core", "soft_f64_ops", "f64_to_f32_batch");
      const u = this._packSoftF64(n, 0, 0);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    /** Bit-exact IEEE-754 binary64 dot product pass 1 on raw `Float64Array`s (`10^+-308` safe). */
    async encodeF64DotPass1(encoder, { n, a, b, partials, numWorkgroups }) {
      if (!Number.isInteger(n) || n <= 0) throw new RangeError(`encodeF64DotPass1: invalid n (${n})`);
      const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
      assertMinBufSize("encodeF64DotPass1", "a", a, n * 8);
      assertMinBufSize("encodeF64DotPass1", "b", b, n * 8);
      assertMinBufSize("encodeF64DotPass1", "partials", partials, wgs * 8);
      const pipe = await getPipeline("core", "soft_f64_ops", "f64_dot_pass1");
      const u = this._packSoftF64(n, 0, 0);
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b } },
          { binding: 3, resource: { buffer: partials } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();
      u.numWorkgroups = wgs;
      return u;
    },

    // ---------------- High-Level Array Ops (`core/array_ops.wgsl`) ----------------

    _packArrayOps({ total = 0, op = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, val0 = 0, val1 = 0, shape = [], strA = [], strB = [], strC = [] }) {
      const ab = new ArrayBuffer(160), dv = new DataView(ab);
      dv.setUint32(0, total >>> 0, true);
      dv.setUint32(4, op >>> 0, true);
      dv.setUint32(8, p2 >>> 0, true);
      dv.setUint32(12, p3 >>> 0, true);
      dv.setUint32(16, p4 >>> 0, true);
      dv.setUint32(20, p5 >>> 0, true);
      dv.setFloat32(24, val0, true);
      dv.setFloat32(28, val1, true);
      for (let i = 0; i < 8; i++) {
        dv.setUint32(32 + i * 4, (shape[i] ?? 1) >>> 0, true);
        dv.setUint32(64 + i * 4, (strA[i] ?? 0) >>> 0, true);
        dv.setUint32(96 + i * 4, (strB[i] ?? 0) >>> 0, true);
        dv.setUint32(128 + i * 4, (strC[i] ?? 0) >>> 0, true);
      }
      return makeUniform(new Uint8Array(ab));
    },

    async encodeFillF32(encoder, { n, value = 0, step = 0, arange = false, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeFillF32: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeFillF32", "output", output, n * 4);
      const pipe = await getPipeline("core", "array_ops", "fill_f32");
      const u = this._packArrayOps({ total: n, op: arange ? 1 : 0, val0: value, val1: step });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: output } }],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeFillU32(encoder, { n, value = 0, step = 1, arange = false, output }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeFillU32: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      assertMinBufSize("encodeFillU32", "output", output, n * 4);
      const pipe = await getPipeline("core", "array_ops", "fill_u32");
      const u = this._packArrayOps({ total: n, op: arange ? 1 : 0, p2: value >>> 0, p3: step >>> 0 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: u } }, { binding: 6, resource: { buffer: output } }],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeEyeF32(encoder, { rows, cols = rows, k = 0, output }) {
      const total = rows * cols;
      if (total <= 0) return { destroy() {} };
      assertMinBufSize("encodeEyeF32", "output", output, total * 4);
      const pipe = await getPipeline("core", "array_ops", "eye_f32");
      const u = this._packArrayOps({ total, op: 0, p2: rows, p3: cols, p4: k | 0 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: output } }],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(total / 256)); pass.end();
      return u;
    },

    async encodeDiagTriF32(encoder, { op, rows, cols = rows, k = 0, total, input, output }) {
      const n = total ?? (rows * cols);
      if (n <= 0) return { destroy() {} };
      assertMinBufSize("encodeDiagTriF32", "output", output, n * 4);
      const pipe = await getPipeline("core", "array_ops", "diag_tri_f32");
      const u = this._packArrayOps({ total: n, op, p2: rows, p3: cols, p4: k | 0 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeUnaryF32(encoder, { n, op, input, output, val0 = 0, val1 = 0 }) {
      if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeUnaryF32: invalid n (${n})`);
      if (n === 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "unary_f32");
      const u = this._packArrayOps({ total: n, op, val0, val1 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeBinaryBroadcastF32(encoder, { shape, strA, strB, strC, op, a, b, c, output, total, bLenComplex = 0 }) {
      const rank = shape ? shape.length : 1;
      const tot = total ?? shape.reduce((acc, d) => acc * d, 1);
      if (tot <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "binary_broadcast_f32");
      const u = this._packArrayOps({ total: tot, op, p2: rank, p3: bLenComplex, shape: shape ?? [tot], strA: strA ?? [1], strB: strB ?? [1], strC: strC ?? [0] });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 2, resource: { buffer: b } },
          { binding: 3, resource: { buffer: c ?? a } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(tot / 256)); pass.end();
      return u;
    },

    async encodeSliceCopyNdF32(encoder, { shape, strIn, strOut, inOffset = 0, outOffset = 0, input, output }) {
      const rank = shape.length;
      const total = shape.reduce((acc, d) => acc * d, 1);
      if (total <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "slice_copy_nd_f32");
      const u = this._packArrayOps({ total, op: 0, p2: rank, p3: inOffset, p4: outOffset, shape, strA: strIn, strB: strOut });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(total / 256)); pass.end();
      return u;
    },

    async encodeCastToU32(encoder, { n, op = 0, input, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "cast_to_u32");
      const u = this._packArrayOps({ total: n, op });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeCastToF32(encoder, { n, op = 0, input, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "cast_to_f32");
      const u = this._packArrayOps({ total: n, op });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 4, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeArgmaxRows(encoder, { mOut, kRed, isMin = false, input, output }) {
      if (mOut <= 0 || kRed <= 0) return { destroy() {} };
      assertMinBufSize("encodeArgmaxRows", "input", input, mOut * kRed * 4);
      assertMinBufSize("encodeArgmaxRows", "output", output, mOut * 4);
      const pipe = await getPipeline("core", "array_ops", "argmax_argmin_rows");
      const u = this._packArrayOps({ total: mOut, op: isMin ? 1 : 0, p2: kRed });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, mOut); pass.end();
      return u;
    },

    async encodeCumsumRowsF32(encoder, { mOut, kLen, isProd = false, input, output }) {
      if (mOut <= 0 || kLen <= 0) return { destroy() {} };
      assertMinBufSize("encodeCumsumRowsF32", "input", input, mOut * kLen * 4);
      assertMinBufSize("encodeCumsumRowsF32", "output", output, mOut * kLen * 4);
      const pipe = await getPipeline("core", "array_ops", "cumsum_rows_f32");
      const u = this._packArrayOps({ total: mOut, op: isProd ? 1 : 0, p2: kLen });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, mOut); pass.end();
      return u;
    },

    async encodeCubicSplineEval(encoder, { nKnots, nQueries, batch = 1, xKnots, yKnots, mCoeffs, xQueries, yOut }) {
      const total = batch * nQueries;
      if (total <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "array_ops", "cubic_spline_eval");
      const u = this._packArrayOps({ total, op: 0, p2: nKnots, p3: nQueries, p4: batch });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: xKnots } },
          { binding: 2, resource: { buffer: yKnots } },
          { binding: 3, resource: { buffer: mCoeffs } },
          { binding: 4, resource: { buffer: xQueries } },
          { binding: 5, resource: { buffer: yOut } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(total / 256)); pass.end();
      return u;
    },

    // ---------------- GPU DataFrame Primitives (`core/dataframe_ops.wgsl`) ----------------

    _packDf({ n = 0, p1 = 0, p2 = 0, p3 = 0, valF32 = 0, valF32_2 = 0, valU32 = 0, flags = 0 }) {
      const ab = new ArrayBuffer(32), dv = new DataView(ab);
      dv.setUint32(0, n >>> 0, true); dv.setUint32(4, p1 >>> 0, true);
      dv.setUint32(8, p2 >>> 0, true); dv.setUint32(12, p3 >>> 0, true);
      dv.setFloat32(16, valF32, true); dv.setFloat32(20, valF32_2, true);
      dv.setUint32(24, valU32 >>> 0, true); dv.setUint32(28, flags >>> 0, true);
      return makeUniform(new Uint8Array(ab));
    },

    async encodeGatherU32(encoder, { n, src, indices, dst, nullFill = 0xFFFFFFFF }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "gather_u32");
      const u = this._packDf({ n, valU32: nullFill });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: src } },
          { binding: 3, resource: { buffer: indices } },
          { binding: 6, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeGatherF32Nullable(encoder, { n, src, indices, dst }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "gather_f32_nullable");
      const u = this._packDf({ n });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: src } },
          { binding: 3, resource: { buffer: indices } },
          { binding: 5, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeGatherF64(encoder, { n, src, indices, dst }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "gather_f64");
      const u = this._packDf({ n });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 3, resource: { buffer: indices } },
          { binding: 4, resource: { buffer: src } },
          { binding: 8, resource: { buffer: dst } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeCompactF64(encoder, { n, input, flags, scanned, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "compact_scatter_f64");
      const u = this._packDf({ n });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: flags } },
          { binding: 3, resource: { buffer: scanned } },
          { binding: 4, resource: { buffer: input } },
          { binding: 8, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeCompareMaskF32(encoder, { n, op, a, rhsBuf = null, val = 0, outMask }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "compare_mask_f32");
      const u = this._packDf({ n, p1: op, valF32: val, flags: rhsBuf ? 1 : 0 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: a } },
          { binding: 6, resource: { buffer: outMask } },
          { binding: 9, resource: { buffer: rhsBuf ?? a } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeCompareMaskU32(encoder, { n, op, a, rhsBuf = null, val = 0, signed = false, outMask }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "compare_mask_u32");
      const u = this._packDf({ n, p1: op, valU32: val >>> 0, flags: (rhsBuf ? 1 : 0) | (signed ? 2 : 0) });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: a } },
          { binding: 3, resource: { buffer: rhsBuf ?? a } },
          { binding: 6, resource: { buffer: outMask } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeMaskLogicU32(encoder, { n, op, a, b = null, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "mask_logic_u32");
      const u = this._packDf({ n, p1: op });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: a } },
          { binding: 3, resource: { buffer: b ?? a } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeFillNaF32(encoder, { n, input, value, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "fillna_f32");
      const u = this._packDf({ n, valF32: value });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeGroupByAggF32(encoder, { nGroups, totalRows, op, segStarts, sortedRowIdx, values, output }) {
      if (nGroups <= 0) return { destroy() {} };
      const opMap = { sum: 0, mean: 1, min: 2, max: 3, count: 4, var: 5, std: 6 };
      const opCode = typeof op === "number" ? op : (opMap[op] ?? 0);
      const pipe = await getPipeline("core", "dataframe_ops", "groupby_agg_seg_f32");
      const u = this._packDf({ n: nGroups, p1: totalRows, p2: opCode });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: values } },
          { binding: 2, resource: { buffer: segStarts } },
          { binding: 3, resource: { buffer: sortedRowIdx } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(nGroups / 256)); pass.end();
      return u;
    },

    /** High-throughput 1-WG-per-group parallel Chan-Welford GroupBy (writes all 7 stats `[sum,mean,min,max,count,var,std]` per group in 1 pass!). */
    async encodeGroupByAggAllF32(encoder, { nGroups, totalRows, segStarts, sortedRowIdx, values, outStats7 }) {
      if (nGroups <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "groupby_agg_wg_f32");
      const u = this._packDf({ n: nGroups, p1: totalRows });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: values } },
          { binding: 2, resource: { buffer: segStarts } },
          { binding: 3, resource: { buffer: sortedRowIdx } },
          { binding: 5, resource: { buffer: outStats7 } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, nGroups); pass.end();
      return u;
    },

    /** Extract 1 metric column (`op` in `0..6`) from fused `[nGroups, 7]` GroupBy stats table. */
    async encodeExtractGroupByStatF32(encoder, { nGroups, op, stats7, output }) {
      if (nGroups <= 0) return { destroy() {} };
      const opMap = { sum: 0, mean: 1, min: 2, max: 3, count: 4, var: 5, std: 6 };
      const opCode = typeof op === "number" ? op : (opMap[op] ?? 0);
      const pipe = await getPipeline("core", "dataframe_ops", "extract_groupby_stat_f32");
      const u = this._packDf({ n: nGroups, p1: opCode });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: stats7 } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(nGroups / 256)); pass.end();
      return u;
    },

    async encodeRollingWindowF32(encoder, { n, window, op, minPeriods = window, input, output }) {
      if (n <= 0) return { destroy() {} };
      const opMap = { sum: 0, mean: 1, min: 2, max: 3, std: 4 };
      const opCode = typeof op === "number" ? op : (opMap[op] ?? 1);
      const pipe = await getPipeline("core", "dataframe_ops", "rolling_window_f32");
      const u = this._packDf({ n, p1: window, p2: opCode, p3: minPeriods });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: input } },
          { binding: 5, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },

    async encodeJoinBoundsU32(encoder, { nLeft, nRight, how = "inner", leftKeys, sortedRightKeys, outTaggedFirst, outCounts }) {
      if (nLeft <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "binary_search_join_bounds");
      const u = this._packDf({ n: nLeft, p1: nRight, p2: how === "left" ? 1 : 0 });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: leftKeys } },
          { binding: 3, resource: { buffer: sortedRightKeys } },
          { binding: 6, resource: { buffer: outTaggedFirst } },
          { binding: 7, resource: { buffer: outCounts } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(nLeft / 256)); pass.end();
      return u;
    },

    async encodeExpandJoinPairs(encoder, { nLeft, taggedFirst, scanOffsets, counts, sortedRightRowIdx, outLeftIdx, outRightIdx }) {
      if (nLeft <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "expand_join_pairs");
      const u = this._packDf({ n: nLeft });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: counts } },
          { binding: 2, resource: { buffer: taggedFirst } },
          { binding: 3, resource: { buffer: scanOffsets } },
          { binding: 6, resource: { buffer: outLeftIdx } },
          { binding: 7, resource: { buffer: outRightIdx } },
          { binding: 9, resource: { buffer: sortedRightRowIdx } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(nLeft / 256)); pass.end();
      return u;
    },

    async encodePackMatrixColF32(encoder, { nRows, col, nCols, colBuf, matrixBuf }) {
      if (nRows <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "pack_matrix_col_f32");
      const u = this._packDf({ n: nRows, p1: col, p2: nCols });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: colBuf } },
          { binding: 5, resource: { buffer: matrixBuf } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(nRows / 256)); pass.end();
      return u;
    },

    async encodeReverseU32(encoder, { n, input, output }) {
      if (n <= 0) return { destroy() {} };
      const pipe = await getPipeline("core", "dataframe_ops", "reverse_u32");
      const u = this._packDf({ n });
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: u } },
          { binding: 2, resource: { buffer: input } },
          { binding: 6, resource: { buffer: output } },
        ],
      });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
      return u;
    },
  };

  function assertWorkgroupStorage(fnName, requiredBytes) {
    const lim = device.limits?.maxComputeWorkgroupStorageSize;
    if (typeof lim === "number" && lim < requiredBytes) {
      throw new RangeError(
        `${fnName}: requires ${requiredBytes} bytes of workgroup storage, but this GPUDevice only allows ${lim} bytes. ` +
        `Create the device with requestOptimalDevice() (or request maxComputeWorkgroupStorageSize >= ${requiredBytes}).`
      );
    }
  }

  const maxSmem = device.limits?.maxComputeWorkgroupStorageSize ?? 32768;

  const wg = {
    device,
    pool,
    clearPool: () => pool.clear(),
    poolStats: () => pool.stats(),
    dispose: () => {
      if (dummyU32Buf) { dummyU32Buf.destroy(); dummyU32Buf = null; }
      pool.clear();
    },
    hasF16,
    hasSubgroups,
    hasWarp32Subgroups,
    hasDp4a,
    hasSubgroupMatrix,
    hasSubgroupMatrixI8,
    subgroupMatrixF16Tile,
    subgroupMatrixConfigs,
    ozakiBackend,
    getSource,
    getModule,
    getPipeline,
    detectDf64Capabilities,

    /** Encode Core / wgThrust deadlock-free parallel primitives (Stream Copy, Exclusive Scan, Radix Sort KV). */
    core: coreApi,

    /** Encode wgBLAS Level-1 & Level-3 routines onto a `GPUCommandEncoder`. */
    blas: {
      /** GPU VRAM cast `f32[n] -> f16[n]` (requires WebGPU optional feature `shader-f16`). */
      async encodeCastF32ToF16(encoder, { n, input, output }) {
        assertF16("encodeCastF32ToF16");
        if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeCastF32ToF16: invalid n (${n})`);
        if (n === 0) return { destroy() {} };
        assertMinBufSize("encodeCastF32ToF16", "input", input, n * 4);
        assertMinBufSize("encodeCastF32ToF16", "output", output, n * 2);
        const pipe = await getPipeline("blas", "hgemm_f16", "cast_f32_to_f16");
        const u = makeUniform(new Uint32Array([n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 6, resource: { buffer: output } },
            { binding: 7, resource: { buffer: input } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
        return u;
      },

      /** GPU VRAM cast `f16[n] -> f32[n]` (requires WebGPU optional feature `shader-f16`). */
      async encodeCastF16ToF32(encoder, { n, input, output }) {
        assertF16("encodeCastF16ToF32");
        if (!Number.isInteger(n) || n < 0) throw new RangeError(`encodeCastF16ToF32: invalid n (${n})`);
        if (n === 0) return { destroy() {} };
        assertMinBufSize("encodeCastF16ToF32", "input", input, n * 2);
        assertMinBufSize("encodeCastF16ToF32", "output", output, n * 4);
        const pipe = await getPipeline("blas", "hgemm_f16", "cast_f16_to_f32");
        const u = makeUniform(new Uint32Array([n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 4, resource: { buffer: input } },
            { binding: 8, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(n / 256)); pass.end();
        return u;
      },

      /**
       * Hardware INT8 DP4A GEMM (`C_i32 = A_i8 * B_i8` via core WGSL `dot4I8Packed` -> exact `i32`!).
       * `A`: packed `u32[M, ldA]` (4 signed `i8`s along K per `u32`), `B`: packed `u32[K4, ldB]`
       * (4 signed `i8`s along K per `u32` for each col), `C`: exact `i32[M, ldC]`.
       */
      async encodeIgemmDp4a(encoder, {
        M, N, K4, A, B, C,
        ldA = K4, ldB = N, ldC = N,
        offA = 0, offB = 0, offC = 0,
        accum = false,
      }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K4) || M <= 0 || N <= 0 || K4 <= 0) {
          throw new RangeError(`encodeIgemmDp4a: invalid dimensions (${M}x${N}, K4=${K4})`);
        }
        const pipe = await getPipeline("blas", "igemm_dp4a", "igemm_dp4a_nn");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K4, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setUint32(36, accum ? 1 : 0, true); dv.setUint32(40, 0, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
        pass.end();
        return u;
      },

      /**
       * Hardware INT8 Tensor Core GEMM (`C_i32 = A_i8 * B_i8` via `tc_gemm_i8_16x16x32` IMMA!)
       * Uses `chromium-experimental-subgroup-matrix` `{ i8 x i8 -> i32, 16x16x32 }`.
       */
      async encodeTcGemmI8(encoder, {
        M, N, K4, A, B, C,
        ldA = K4, ldB = N, ldC = N,
        offA = 0, offB = 0, offC = 0,
        accum = false,
      }) {
        if (!hasSubgroupMatrixI8) {
          throw new Error("encodeTcGemmI8: requires 'chromium-experimental-subgroup-matrix' with i8->i32 16x16x32 config");
        }
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K4) || M <= 0 || N <= 0 || K4 <= 0) {
          throw new RangeError(`encodeTcGemmI8: invalid dimensions (${M}x${N}, K4=${K4})`);
        }
        const pipe = await getPipeline("blas", "tc_gemm_i8_subgroup_matrix", "tc_gemm_i8_16x16x32");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K4, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setUint32(36, accum ? 1 : 0, true); dv.setUint32(40, 0, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
        pass.end();
        return u;
      },

      /**
       * Unified Packed-4xI8 INT8 GEMM (`C_i32 = A_4xi8 * B_4xi8`):
       * Auto-dispatches across:
       *   1. `"tensor-core-i8"` (`tc_gemm_i8_16x16x32`, 24.8+ TOPS physical IMMA Tensor Cores)
       *   2. `"dp4a-int8"`      (`igemm_dp4a_nn`, 14.4+ TOPS zero-flag hardware IDP4A)
       *   3. `"portable"`       (`igemm_portable_nn`, zero-extension fallback for every GPU)
       */
      async encodeIgemm(encoder, args) {
        const wantBackend = args.backend ?? (hasSubgroupMatrixI8 ? "tensor-core-i8" : ((hasDp4a && !isAppleVendor) ? "dp4a-int8" : "portable"));
        // Dawn validates subgroupMatrixStore(&C[...]) with minBindingSize=1024 bytes (16x16 i32 tile);
        // transparently route tiny shapes or small C buffers to DP4A / portable!
        const tcSizeOk = args.M >= 16 && args.N >= 16 && ((args.C?.size ?? 1024) >= 1024);
        const backend = (wantBackend === "tensor-core-i8" && (!hasSubgroupMatrixI8 || !tcSizeOk))
          ? ((hasDp4a && !isAppleVendor) ? "dp4a-int8" : "portable")
          : wantBackend;
        if (backend === "tensor-core-i8" && hasSubgroupMatrixI8) {
          return this.encodeTcGemmI8(encoder, args);
        }
        if (backend === "dp4a-int8" && hasDp4a) {
          return this.encodeIgemmDp4a(encoder, args);
        }
        const {
          M, N, K4, A, B, C,
          ldA = K4, ldB = N, ldC = N,
          offA = 0, offB = 0, offC = 0,
          accum = false,
        } = args;
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K4) || M <= 0 || N <= 0 || K4 <= 0) {
          throw new RangeError(`encodeIgemm: invalid dimensions (${M}x${N}, K4=${K4})`);
        }
        const pipe = await getPipeline("dnn", "w8a8_linear", "igemm_portable_nn");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K4 * 4, true); dv.setUint32(12, K4, true);
        dv.setUint32(16, ldA, true); dv.setUint32(20, ldB, true); dv.setUint32(24, ldC, true);
        dv.setUint32(28, accum ? 1 : 0, true);
        dv.setUint32(32, offA, true); dv.setUint32(36, offB, true); dv.setUint32(40, offC, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: C } },
            { binding: 9, resource: { buffer: A } },
            { binding: 10, resource: { buffer: B } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /**
       * Hardware Tensor Core GEMM (`C_f32 = alpha * A_f16 * B_f16 + beta * C_f32`) via
       * WebGPU `chromium_experimental_subgroup_matrix` (`tc_gemm_f16_16x16` / `tc_gemm_f16_8x8`).
       */
      async encodeTcGemmF16(encoder, {
        M, N, K, A, B, C,
        alpha = 1.0, beta = 0.0,
        ldA = K, ldB = N, ldC = N,
        offA = 0, offB = 0, offC = 0,
        tileSize = subgroupMatrixF16Tile || 16,
      }) {
        if (!hasSubgroupMatrix || !hasF16) {
          throw new Error("encodeTcGemmF16: requires WebGPU features 'chromium-experimental-subgroup-matrix' and 'shader-f16'");
        }
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
          throw new RangeError(`encodeTcGemmF16: invalid dimensions (${M}x${N}x${K})`);
        }
        const modName = tileSize === 8 ? "tc_gemm_subgroup_matrix_8x8" : "tc_gemm_subgroup_matrix";
        const ep = tileSize === 8 ? "tc_gemm_f16_8x8" : "tc_gemm_f16_16x16";
        const pipe = await getPipeline("blas", modName, ep);
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        const tileDim = tileSize === 8 ? 64 : 128;
        pass.dispatchWorkgroups(Math.ceil(N / tileDim), Math.ceil(M / tileDim));
        pass.end();
        return u;
      },

      /**
       * Mixed-precision FP16 HGEMM (`C = alpha * op(A) * op(B) + beta * C`, `f16` buffers with `f32` accumulation!).
       * Requires WebGPU `shader-f16`. Automatically routes to physical Tensor Cores (`encodeTcGemmF16`)
       * when `chromium-experimental-subgroup-matrix` is active, bare-metal `BM=128, BN=128, BK=32`
       * `hgemm_nn_f16` (16 KiB SMEM) for 4-aligned NN shapes, and `hgemm_general_f16` otherwise.
       */
      async encodeHgemm(encoder, {
        M, N, K, A, B, C, alpha = 1.0, beta = 0.0,
        transA = false, transB = false,
        ldA = transA ? M : K, ldB = transB ? K : N, ldC = N,
        offA = 0, offB = 0, offC = 0,
        disableTensorCore = false,
      }) {
        assertF16("encodeHgemm");
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
          throw new RangeError(`encodeHgemm: invalid dimensions (${M}x${N}x${K})`);
        }
        if (
          !disableTensorCore && !transA && !transB && beta === 0.0 &&
          offC === 0 && ldC === N &&
          hasSubgroupMatrix && subgroupMatrixF16Tile > 0 && (M * N * K >= 262144)
        ) {
          const cleanup = [];
          const tmpC = allocScratch(cleanup, Math.max(1024, M * N * 4));
          const h1 = await this.encodeTcGemmF16(encoder, { M, N, K, A, B, C: tmpC, alpha, beta: 0.0, ldA, ldB, ldC: N, offA, offB, offC: 0 });
          const h2 = await this.encodeCastF32ToF16(encoder, { n: M * N, input: tmpC, output: C });
          cleanup.unshift(h1, h2);
          return makeCompositeHandle(cleanup);
        }
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true);
        dv.setUint32(44, (transA ? 1 : 0) | (transB ? 2 : 0), true);
        const u = makeUniform(new Uint8Array(ab));

        const fastNn = !transA && !transB && (((N | K | ldA | ldB | ldC | offA | offB | offC) & 3) === 0);
        if (fastNn) {
          const pipe = await getPipeline("blas", "hgemm_f16", "hgemm_nn_f16");
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: { buffer: A } },
              { binding: 2, resource: { buffer: B } },
              { binding: 3, resource: { buffer: C } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
          pass.end();
          return u;
        }
        const pipe = await getPipeline("blas", "hgemm_f16", "hgemm_general_f16");
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 4, resource: { buffer: A } },
            { binding: 5, resource: { buffer: B } },
            { binding: 6, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /**
       * Bit-exact IEEE-754 binary64 DGEMM (`C = alpha * A * B + beta * C`) directly on raw
       * `Float64Array` GPU buffers (`vec2<u32>`). Zero host packing, full `10^+-308` range!
       */
      async encodeDgemmExact(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0 }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
          throw new RangeError(`encodeDgemmExact: invalid dimensions (${M}x${N}x${K})`);
        }
        assertMinBufSize("encodeDgemmExact", "A", A, M * K * 8);
        assertMinBufSize("encodeDgemmExact", "B", B, K * N * 8);
        assertMinBufSize("encodeDgemmExact", "C", C, M * N * 8);
        const pipe = await getPipeline("core", "soft_f64_ops", "f64_gemm_exact");
        const u = coreApi._packSoftF64(M, N, K, 0, 0, 0, alpha, beta);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /**
       * CUDA-style Ozaki Scheme Emulated FP64 DGEMM (`C = alpha * A * B + beta * C`) on raw
       * zero-copy `Float64Array` GPU buffers! Automatically selects the fastest hardware silicon:
       *   1. `"tensor-core"`: Hardware Tensor Cores (`tc_gemm_f16_16x16` / `8x8` via `chromium-experimental-subgroup-matrix`)
       *   2. `"dp4a-int8"`:   Hardware INT8 DP4A (`igemm_dp4a_nn` via core WGSL `dot4I8Packed` — 4x smaller slices, 0 K-blocking up to K=16,384!)
       *   3. `"f32"`:         Portable `sgemm_v2_tiled` fallback (kBlock = 512)
       */
      async encodeDgemmOzaki(encoder, {
        M, N, K, A, B, C, alpha = 1.0, beta = 0.0, maxDiag = 6, kBlock = null, scratch = null, backend = ozakiBackend,
      }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
          throw new RangeError(`encodeDgemmOzaki: invalid dimensions (${M}x${N}x${K})`);
        }
        assertMinBufSize("encodeDgemmOzaki", "A", A, M * K * 8);
        assertMinBufSize("encodeDgemmOzaki", "B", B, K * N * 8);
        assertMinBufSize("encodeDgemmOzaki", "C", C, M * N * 8);
        const S = 7;
        const useTcI8 = backend === "tensor-core-i8" && hasSubgroupMatrixI8;
        const useTcF16 = !useTcI8 && backend === "tensor-core" && hasSubgroupMatrix && hasF16 && subgroupMatrixF16Tile > 0;
        const useInt8Pipe = useTcI8 || (!useTcF16 && backend === "dp4a-int8");
        const nPad = Math.ceil(N / 4) * 4;
        const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const maxStorageBind = device.limits?.maxStorageBufferBindingSize ?? 134217728;
        const planeSizeC = M * nPad;
        const planeBytes = Math.max(16, planeSizeC * 4);
        const maxSlots = Math.min(S, Math.max(1, Math.floor(maxStorageBind / planeBytes)));
        const cleanup = [];
        const needFinal = (alpha !== 1.0) || (beta !== 0.0);
        const dAcc = needFinal ? allocScratch(cleanup, Math.max(16, M * N * 8), SU) : C;

        const pRowExp = await getPipeline("core", "soft_f64_ops", "ozaki_row_max_exp");
        const pColExp = await getPipeline("core", "soft_f64_ops", "ozaki_col_max_exp");
        const dExpA = scratch?.dExpA ?? allocScratch(cleanup, Math.max(16, M * 4), SU);
        const dExpB = scratch?.dExpB ?? allocScratch(cleanup, Math.max(16, N * 4), SU);
        const dP    = scratch?.dP    ?? allocScratch(cleanup, Math.max(1024, maxSlots * planeBytes), SU);

        if (useInt8Pipe) {
          // ---- TIER 1 (INT8 Tensor Cores 16x16x32 IMMA) OR TIER 2 (INT8 DP4A): 0 K-blocking up to K = 16,384! ----
          const kBlkMax = Math.min(K, Math.max(4, Math.min(16384, kBlock ?? 16384)));
          const k4Max = Math.ceil(kBlkMax / 4);
          const dAs = scratch?.dAs ?? allocScratch(cleanup, Math.max(16, S * M * k4Max * 4), SU);
          const dBs = scratch?.dBs ?? allocScratch(cleanup, Math.max(16, S * k4Max * nPad * 4), SU);

          const pSlA   = await getPipeline("core", "soft_f64_ops", "ozaki_slice_a_i8");
          const pSlB   = await getPipeline("core", "soft_f64_ops", "ozaki_slice_b_i8");
          const pIgemm = useTcI8
            ? await getPipeline("blas", "tc_gemm_i8_subgroup_matrix", "tc_gemm_i8_16x16x32")
            : await getPipeline("blas", "igemm_dp4a", "igemm_dp4a_nn");
          const pAccum = await getPipeline("core", "soft_f64_ops", "ozaki_accum_i32_plane");
          const tileDim = 128;
          const wgX = Math.ceil(nPad / tileDim);
          const wgY = Math.ceil(M / tileDim);

          let isFirstPlane = true;
          for (let kOff = 0; kOff < K; kOff += kBlkMax) {
            const kBlk = Math.min(kBlkMax, K - kOff);
            const k4 = Math.ceil(kBlk / 4);
            const uRow = coreApi._packSoftF64(M, N, K, kOff, kBlk, k4);
            const uCol = coreApi._packSoftF64(M, N, K, kOff, kBlk, k4);
            const uSlA = coreApi._packSoftF64(M, N, K, kOff, kBlk, k4);
            const uSlB = coreApi._packSoftF64(nPad, N, K, kOff, kBlk, k4);
            cleanup.push(uRow, uCol, uSlA, uSlB);

            {
              const bg = device.createBindGroup({
                layout: pRowExp.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uRow } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 6, resource: { buffer: dExpA } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pRowExp); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(M); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pColExp.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uCol } },
                  { binding: 2, resource: { buffer: B } },
                  { binding: 6, resource: { buffer: dExpB } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pColExp); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(N); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pSlA.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSlA } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 7, resource: { buffer: dExpA } },
                  { binding: 9, resource: { buffer: dAs } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pSlA); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil((M * k4) / 256)); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pSlB.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSlB } },
                  { binding: 2, resource: { buffer: B } },
                  { binding: 8, resource: { buffer: dExpB } },
                  { binding: 9, resource: { buffer: dBs } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pSlB); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil((k4 * nPad) / 256)); pass.end();
            }

            const planeSizeA = M * k4;
            const planeSizeB = k4 * nPad;
            const dLim = Math.min(2 * (S - 1), maxDiag);
            for (let d = 0; d <= dLim; d++) {
              const pStart = Math.max(0, d - (S - 1));
              const pEnd = Math.min(S - 1, d);
              const pairs = [];
              for (let p = pStart; p <= pEnd; p++) pairs.push([p, d - p]);
              const shift = -(8 * (d + 2));

              for (let off = 0; off < pairs.length; off += maxSlots) {
                const chunk = pairs.slice(off, off + maxSlots);
                const passIg = encoder.beginComputePass();
                passIg.setPipeline(pIgemm);
                for (let slot = 0; slot < chunk.length; slot++) {
                  const [p, q] = chunk[slot];
                  const ab = new ArrayBuffer(48), dv = new DataView(ab);
                  dv.setUint32(0, M, true); dv.setUint32(4, nPad, true); dv.setUint32(8, k4, true);
                  dv.setUint32(12, k4, true); dv.setUint32(16, nPad, true); dv.setUint32(20, nPad, true);
                  dv.setUint32(24, p * planeSizeA, true);
                  dv.setUint32(28, q * planeSizeB, true);
                  dv.setUint32(32, slot * planeSizeC, true);
                  dv.setUint32(36, 0, true); dv.setUint32(40, 0, true); dv.setUint32(44, 0, true);
                  const uIg = makeUniform(new Uint8Array(ab));
                  cleanup.push(uIg);
                  const bgIg = device.createBindGroup({
                    layout: pIgemm.getBindGroupLayout(0),
                    entries: [
                      { binding: 0, resource: { buffer: uIg } },
                      { binding: 1, resource: { buffer: dAs } },
                      { binding: 2, resource: { buffer: dBs } },
                      { binding: 3, resource: { buffer: dP } },
                    ],
                  });
                  passIg.setBindGroup(0, bgIg);
                  passIg.dispatchWorkgroups(wgX, wgY);
                }
                passIg.end();

                const uAcc = coreApi._packSoftF64(M, N, nPad, shift >>> 0, isFirstPlane ? 1 : 0, chunk.length);
                cleanup.push(uAcc);
                const bgAcc = device.createBindGroup({
                  layout: pAccum.getBindGroupLayout(0),
                  entries: [
                    { binding: 0, resource: { buffer: uAcc } },
                    { binding: 3, resource: { buffer: dAcc } },
                    { binding: 7, resource: { buffer: dExpA } },
                    { binding: 8, resource: { buffer: dExpB } },
                    { binding: 10, resource: { buffer: dP } },
                  ],
                });
                const passAcc = encoder.beginComputePass();
                passAcc.setPipeline(pAccum); passAcc.setBindGroup(0, bgAcc); dispatchLinear(passAcc, Math.ceil((M * N) / 256)); passAcc.end();
                isFirstPlane = false;
              }
            }
          }
        } else {
          // ---- TIER 1 (Tensor Cores f16->f32) or TIER 3 (Portable f32 SGEMM) ----
          const kBlkMax = Math.min(K, Math.max(4, Math.min(512, kBlock ?? 512)));
          const kPadMax = Math.ceil(kBlkMax / 4) * 4;
          const dAs   = scratch?.dAs   ?? allocScratch(cleanup, Math.max(16, S * M * kPadMax * 4), SU);
          const dBs   = scratch?.dBs   ?? allocScratch(cleanup, Math.max(16, S * kPadMax * nPad * 4), SU);
          const dAsH  = useTcF16 ? allocScratch(cleanup, Math.max(16, S * M * kPadMax * 2), SU) : null;
          const dBsH  = useTcF16 ? allocScratch(cleanup, Math.max(16, S * kPadMax * nPad * 2), SU) : null;

          const pSlA   = await getPipeline("core", "soft_f64_ops", "ozaki_slice_a");
          const pSlB   = await getPipeline("core", "soft_f64_ops", "ozaki_slice_b");
          const pGemm  = useTcF16
            ? await getPipeline(
                "blas",
                subgroupMatrixF16Tile === 8 ? "tc_gemm_subgroup_matrix_8x8" : "tc_gemm_subgroup_matrix",
                subgroupMatrixF16Tile === 8 ? "tc_gemm_f16_8x8" : "tc_gemm_f16_16x16"
              )
            : await getPipeline("blas", "sgemm_nn");
          const pAccum = await getPipeline("core", "soft_f64_ops", "ozaki_accum_plane");
          const tileDim = useTcF16 ? (subgroupMatrixF16Tile === 8 ? 64 : 128) : 128;
          const wgX = Math.ceil(nPad / tileDim);
          const wgY = Math.ceil(M / tileDim);

          let isFirstPlane = true;
          for (let kOff = 0; kOff < K; kOff += kBlkMax) {
            const kBlk = Math.min(kBlkMax, K - kOff);
            const kPad = Math.ceil(kBlk / 4) * 4;

            const uRow = coreApi._packSoftF64(M, N, K, kOff, kBlk, kPad);
            const uCol = coreApi._packSoftF64(M, N, K, kOff, kBlk, kPad);
            const uSlA = coreApi._packSoftF64(M, N, K, kOff, kBlk, kPad);
            const uSlB = coreApi._packSoftF64(nPad, N, K, kOff, kBlk, kPad);
            cleanup.push(uRow, uCol, uSlA, uSlB);

            {
              const bg = device.createBindGroup({
                layout: pRowExp.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uRow } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 6, resource: { buffer: dExpA } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pRowExp); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(M); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pColExp.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uCol } },
                  { binding: 2, resource: { buffer: B } },
                  { binding: 6, resource: { buffer: dExpB } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pColExp); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(N); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pSlA.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSlA } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 5, resource: { buffer: dAs } },
                  { binding: 7, resource: { buffer: dExpA } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pSlA); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil((M * kPad) / 256)); pass.end();
            }
            {
              const bg = device.createBindGroup({
                layout: pSlB.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSlB } },
                  { binding: 2, resource: { buffer: B } },
                  { binding: 5, resource: { buffer: dBs } },
                  { binding: 8, resource: { buffer: dExpB } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pSlB); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil((kPad * nPad) / 256)); pass.end();
            }

            if (useTcF16) {
              // Exact f32 -> f16 conversion (every integer in [-128,+127] is 100% bit-exact in f16!)
              cleanup.push(await this.encodeCastF32ToF16(encoder, { n: S * M * kPad, input: dAs, output: dAsH }));
              cleanup.push(await this.encodeCastF32ToF16(encoder, { n: S * kPad * nPad, input: dBs, output: dBsH }));
            }

            const planeSizeA = M * kPad;
            const planeSizeB = kPad * nPad;
            const dLim = Math.min(2 * (S - 1), maxDiag);
            for (let d = 0; d <= dLim; d++) {
              const pStart = Math.max(0, d - (S - 1));
              const pEnd = Math.min(S - 1, d);
              const pairs = [];
              for (let p = pStart; p <= pEnd; p++) pairs.push([p, d - p]);
              const shift = -(8 * (d + 2));

              for (let off = 0; off < pairs.length; off += maxSlots) {
                const chunk = pairs.slice(off, off + maxSlots);
                const passSg = encoder.beginComputePass();
                passSg.setPipeline(pGemm);
                for (let slot = 0; slot < chunk.length; slot++) {
                  const [p, q] = chunk[slot];
                  const ab = new ArrayBuffer(48), dv = new DataView(ab);
                  dv.setUint32(0, M, true); dv.setUint32(4, nPad, true); dv.setUint32(8, kPad, true);
                  dv.setUint32(12, kPad, true); dv.setUint32(16, nPad, true); dv.setUint32(20, nPad, true);
                  dv.setUint32(24, p * planeSizeA, true);
                  dv.setUint32(28, q * planeSizeB, true);
                  dv.setUint32(32, slot * planeSizeC, true);
                  dv.setFloat32(36, 1.0, true); dv.setFloat32(40, 0.0, true); dv.setUint32(44, 0, true);
                  const uSg = makeUniform(new Uint8Array(ab));
                  cleanup.push(uSg);
                  const bgSg = device.createBindGroup({
                    layout: pGemm.getBindGroupLayout(0),
                    entries: [
                      { binding: 0, resource: { buffer: uSg } },
                      { binding: 1, resource: { buffer: useTcF16 ? dAsH : dAs } },
                      { binding: 2, resource: { buffer: useTcF16 ? dBsH : dBs } },
                      { binding: 3, resource: { buffer: dP } },
                    ],
                  });
                  passSg.setBindGroup(0, bgSg);
                  passSg.dispatchWorkgroups(wgX, wgY);
                }
                passSg.end();

                const uAcc = coreApi._packSoftF64(M, N, nPad, shift >>> 0, isFirstPlane ? 1 : 0, chunk.length);
                cleanup.push(uAcc);
                const bgAcc = device.createBindGroup({
                  layout: pAccum.getBindGroupLayout(0),
                  entries: [
                    { binding: 0, resource: { buffer: uAcc } },
                    { binding: 3, resource: { buffer: dAcc } },
                    { binding: 4, resource: { buffer: dP } },
                    { binding: 7, resource: { buffer: dExpA } },
                    { binding: 8, resource: { buffer: dExpB } },
                  ],
                });
                const passAcc = encoder.beginComputePass();
                passAcc.setPipeline(pAccum); passAcc.setBindGroup(0, bgAcc); dispatchLinear(passAcc, Math.ceil((M * N) / 256)); passAcc.end();
                isFirstPlane = false;
              }
            }
          }
        }

        if (needFinal) {
          const pFin = await getPipeline("core", "soft_f64_ops", "ozaki_finalize_c");
          const uFin = coreApi._packSoftF64(M, N, K, 0, 0, 0, alpha, beta);
          cleanup.push(uFin);
          const bgFin = device.createBindGroup({
            layout: pFin.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uFin } },
              { binding: 1, resource: { buffer: dAcc } },
              { binding: 3, resource: { buffer: C } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pFin); pass.setBindGroup(0, bgFin); dispatchLinear(pass, Math.ceil((M * N) / 256)); pass.end();
        }
        return makeCompositeHandle(cleanup);
      },

      /**
       * Emulated IEEE-754 binary64 DGEMM (`C = alpha * A * B + beta * C`) on raw `Float64Array` buffers.
       * Automatically selects bit-exact `encodeDgemmExact` for small shapes (`M*N*K <= 65536`) or
       * CUDA-style Ozaki `encodeDgemmOzaki` for large matrices (override with `mode: "exact" | "ozaki"`).
       */
      async encodeDgemm(encoder, args) {
        const mode = args.mode ?? ((args.M * args.N * args.K <= 65536) ? "exact" : "ozaki");
        if (mode === "exact") return this.encodeDgemmExact(encoder, args);
        return this.encodeDgemmOzaki(encoder, args);
      },

      async encodeSgemm(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0, ldA = K, ldB = N, ldC = N, offA = 0, offB = 0, offC = 0 }) {
        const aligned4 = ((N | K | ldA | ldB | ldC | offA | offB | offC) & 3) === 0;
        if (!aligned4) {
          const packed = (ldA === K && ldB === N && ldC === N && offA === 0 && offB === 0 && offC === 0);
          if (packed) {
            return encodeBatchedSgemmInternal(encoder, { batch: 1, M, N, K, A, B, C, transA: false, transB: false, alpha, beta });
          }
          throw new RangeError(
            `encodeSgemm: strided/offset submatrix SGEMM requires N, K, ldA, ldB, ldC, offA, offB, offC to be multiples of 4 ` +
            `(got N=${N}, K=${K}, ldA=${ldA}, ldB=${ldB}, ldC=${ldC}, offA=${offA}, offB=${offB}, offC=${offC})`
          );
        }
        const pipe = await getPipeline("blas", "sgemm_nn");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
        pass.end();
        return u;
      },

      async encodeSgemmNT(encoder, { M, N, K, A, B, C, alpha = 1.0, beta = 0.0, ldA = K, ldB = K, ldC = N, offA = 0, offB = 0, offC = 0 }) {
        const aligned4 = ((N | K | ldA | ldB | ldC | offA | offB | offC) & 3) === 0;
        if (!aligned4) {
          const packed = (ldA === K && ldB === K && ldC === N && offA === 0 && offB === 0 && offC === 0);
          if (packed) {
            return encodeBatchedSgemmInternal(encoder, { batch: 1, M, N, K, A, B, C, transA: false, transB: true, alpha, beta });
          }
          throw new RangeError(
            `encodeSgemmNT: strided/offset submatrix SGEMM NT requires N, K, ldA, ldB, ldC, offA, offB, offC to be multiples of 4`
          );
        }
        const pipe = await getPipeline("blas", "sgemm_nt");
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, offA, true); dv.setUint32(28, offB, true); dv.setUint32(32, offC, true);
        dv.setFloat32(36, alpha, true); dv.setFloat32(40, beta, true); dv.setUint32(44, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 128), Math.ceil(M / 128));
        pass.end();
        return u;
      },

      async encodeDf64Gemm(encoder, { M, N, K, A, B, C, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const pipe = await getPipeline("blas", "df64_gemm");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true); dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64));
        pass.end();
        return u;
      },

      async encodeAxpy(encoder, { n, alpha = 1.0, X, Y }) {
        if (!Number.isInteger(n) || n <= 0 || (n & 3) !== 0) {
          throw new RangeError(`encodeAxpy: n must be a positive multiple of 4 (got ${n})`);
        }
        const nVec4 = n >>> 2;
        const pipe = await getPipeline("blas", "level1_vec", "axpy_main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, 0.0, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(nVec4 / 256)));
        pass.end();
        return u;
      },

      async encodeDotDf64Pass1(encoder, { n, X, Y, partials, numWorkgroups, useFma }) {
        if (!Number.isInteger(n) || n <= 0 || (n & 3) !== 0) {
          throw new RangeError(`encodeDotDf64Pass1: n must be a positive multiple of 4 (got ${n})`);
        }
        const effectiveFma = await resolveUseFma(useFma);
        const nVec4 = n >>> 2;
        const wgs = numWorkgroups ?? Math.min(256, Math.ceil(nVec4 / 256));
        const pipe = await getPipeline("blas", "level1_vec", "dot_df64_pass1");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true); dv.setFloat32(4, 1.0, true); dv.setFloat32(8, 0.0, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
            { binding: 3, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeGemv(encoder, { M, N, A, x, y, trans = false, alpha = 1.0, beta = 0.0, ldA = N }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", trans ? "gemv_t" : "gemv_n");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, ldA, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true); dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(trans ? Math.ceil(N / 256) : Math.ceil(M / 8));
        pass.end();
        return u;
      },

      async encodeGer(encoder, { M, N, A, x, y, alpha = 1.0, ldA = N }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", "ger");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, ldA, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, 0.0, true); dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      async encodeScal(encoder, { n, alpha, x }) {
        const pipe = await getPipeline("blas", "level2_gemv_ger", "scal");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setFloat32(16, alpha, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeNrm2Pass1(encoder, { n, x, partials, numWorkgroups, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(12, 0, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 4, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeAsumPass1(encoder, { n, x, partials, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(12, 1, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 4, resource: { buffer: partials } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeIamaxPass1(encoder, { n, x, maxVals, maxIdx, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "level2_gemv_ger", "iamax_pass1");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: x } },
            { binding: 3, resource: { buffer: maxVals } },
            { binding: 5, resource: { buffer: maxIdx } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(wgs);
        pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeSyrkLower(encoder, { N, K, A, C, alpha = 1.0, beta = 0.0, ldA = K, ldC = N, offA = 0, offC = 0 }) {
        if (((K | ldA | offA) & 3) !== 0) {
          throw new RangeError(`encodeSyrkLower: K, ldA, offA must be multiples of 4 (got K=${K}, ldA=${ldA}, offA=${offA})`);
        }
        const pipe = await getPipeline("blas", "ssyrk_lower");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, N, true); dv.setUint32(4, K, true);
        dv.setUint32(8, ldA, true); dv.setUint32(12, ldC, true);
        dv.setUint32(16, offA, true); dv.setUint32(20, offC, true);
        dv.setFloat32(24, alpha, true); dv.setFloat32(28, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: C } },
          ],
        });
        const tiles = Math.ceil(N / 128);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups((tiles * (tiles + 1)) / 2);
        pass.end();
        return u;
      },

      async encodeTrsmRltDiag(encoder, { M, nb, L, B, XPanel, ldL, ldB, offL = 0, offB = 0, alpha = 1.0 }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) {
          throw new RangeError(`encodeTrsmRltDiag: nb must be in 1..64 (got ${nb})`);
        }
        if (maxSmem < 24704) {
          if (nb > 32) {
            throw new RangeError(`encodeTrsmRltDiag: nb=${nb} > 32 requires 24,704 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "strsm_rlt_diag_32");
          const ab = new ArrayBuffer(32), dv = new DataView(ab);
          dv.setUint32(0, M, true); dv.setUint32(4, nb, true);
          dv.setUint32(8, ldL, true); dv.setUint32(12, ldB, true);
          dv.setUint32(16, offL, true); dv.setUint32(20, offB, true);
          dv.setFloat32(24, alpha, true); dv.setUint32(28, 0, true);
          const u = makeUniform(new Uint8Array(ab));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: L } },
              { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: XPanel } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(M / 32));
          pass.end();
          return u;
        }
        const pipe = await getPipeline("blas", "strsm_rlt_diag");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, nb, true);
        dv.setUint32(8, ldL, true); dv.setUint32(12, ldB, true);
        dv.setUint32(16, offL, true); dv.setUint32(20, offB, true);
        dv.setFloat32(24, alpha, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: L } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: XPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(M / 32));
        pass.end();
        return u;
      },

      _packBlasExt({ M = 0, N = 0, K = 0, ldA = 0, ldB = 0, ldC = 0, flags = 0, alphaRe = 1.0, alphaIm = 0.0, betaRe = 0.0, betaIm = 0.0 }) {
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldB, true); dv.setUint32(20, ldC, true);
        dv.setUint32(24, flags >>> 0, true); dv.setUint32(28, 0, true);
        dv.setFloat32(32, alphaRe, true); dv.setFloat32(36, alphaIm, true);
        dv.setFloat32(40, betaRe, true); dv.setFloat32(44, betaIm, true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeSwap(encoder, { n, X, Y }) {
        const pipe = await getPipeline("blas", "blas_extended", "swap_f32");
        const u = this._packBlasExt({ M: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeRot(encoder, { n, X, Y, c, s }) {
        const pipe = await getPipeline("blas", "blas_extended", "rot_f32");
        const u = this._packBlasExt({ M: n, alphaRe: c, alphaIm: s });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(n / 256)));
        pass.end();
        return u;
      },

      async encodeIaminPass1(encoder, { n, x, minVals, minIdx, numWorkgroups }) {
        const wgs = numWorkgroups ?? Math.min(256, Math.max(1, Math.ceil(n / 256)));
        const pipe = await getPipeline("blas", "blas_extended", "iamin_pass1");
        const u = this._packBlasExt({ M: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: x } },
            { binding: 3, resource: { buffer: minVals } },
            { binding: 4, resource: { buffer: minIdx } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(wgs); pass.end();
        u.numWorkgroups = wgs;
        return u;
      },

      async encodeSymv(encoder, { N, A, x, y, upper = false, alpha = 1.0, beta = 0.0, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "symv_lower");
        const u = this._packBlasExt({ N, ldA, flags: upper ? 2 : 0, alphaRe: alpha, betaRe: beta });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } }, { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 8)); pass.end();
        return u;
      },

      async encodeTrmv(encoder, { N, A, x, y, upper = false, trans = false, unitDiag = false, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "trmv_general");
        const flags = (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const u = this._packBlasExt({ N, ldA, flags });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: x } }, { binding: 3, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 8)); pass.end();
        return u;
      },

      async encodeTrsv(encoder, { N, A, b, x, upper = false, trans = false, unitDiag = false, ldA = N }) {
        const pipe = await getPipeline("blas", "blas_extended", "trsv_general");
        const flags = (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const u = this._packBlasExt({ N, ldA, flags });
        const cleanup = [u];
        let bBuf = b;
        if (b === x) {
          bBuf = device.createBuffer({ size: Math.max(16, N * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(b, 0, bBuf, 0, N * 4);
          cleanup.push(bBuf);
        }
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: bBuf } }, { binding: 3, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return makeCompositeHandle(cleanup);
      },

      /** General STRSM supporting ALL 8 side(left/right) x uplo(lower/upper) x trans(false/true) x diag(non-unit/unit) modes! */
      async encodeTrsm(encoder, { M, N, A, B, C = B, side = "left", upper = false, trans = false, unitDiag = false, alpha = 1.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "trsm_general");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha });
        const cleanup = [u];
        let bBuf = B;
        if (B === C) {
          const bytes = ((M - 1) * ldB + N) * 4;
          bBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          encoder.copyBufferToBuffer(B, 0, bBuf, 0, bytes);
          cleanup.push(bBuf);
        }
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: bBuf } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((right ? M : N) / 256));
        pass.end();
        return makeCompositeHandle(cleanup);
      },

      async encodeSymm(encoder, { M, N, A, B, C, side = "left", upper = false, alpha = 1.0, beta = 0.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "symm_lower");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha, betaRe: beta });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      async encodeTrmm(encoder, { M, N, A, B, C, side = "left", upper = false, trans = false, unitDiag = false, alpha = 1.0, ldA, ldB = N, ldC = N }) {
        const right = side === "right" || side === "R";
        const effLdA = ldA ?? (right ? N : M);
        const flags = (right ? 1 : 0) | (upper ? 2 : 0) | (trans ? 4 : 0) | (unitDiag ? 8 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "trmm_general");
        const u = this._packBlasExt({ M, N, ldA: effLdA, ldB, ldC, flags, alphaRe: alpha });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /** Complex FP32 GEMM (`CGEMM`): C = alpha * op(A) * op(B) + beta * C (interleaved [re, im] f32). */
      async encodeCgemm(encoder, { M, N, K, A, B, C, transA = false, transB = false, conjA = false, conjB = false, alphaRe = 1.0, alphaIm = 0.0, betaRe = 0.0, betaIm = 0.0, ldA, ldB, ldC = N }) {
        const effLdA = ldA ?? (transA ? M : K);
        const effLdB = ldB ?? (transB ? K : N);
        const flags = (transA ? 4 : 0) | (transB ? 16 : 0) | (conjA ? 32 : 0) | (conjB ? 64 : 0);
        const pipe = await getPipeline("blas", "blas_extended", "cgemm_general");
        const u = this._packBlasExt({ M, N, K, ldA: effLdA, ldB: effLdB, ldC, flags, alphaRe, alphaIm, betaRe, betaIm });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } }, { binding: 3, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16));
        pass.end();
        return u;
      },

      /**
       * Asymmetric Group-32 W4A32 Quantized Linear (`Y = X * W^T`, optional residual add).
       * Automatically selects Warp-32 SMEM super-tile subgroup GEMV (`q4_gemv_w32_r8_sg` for `N <= 2048`,
       * `q4_gemv_w32_sg` for `N > 2048`) when fixed 32-wide subgroups are available, generic `q4_gemv_sg`
       * on other subgroup widths, `q4_gemv` without subgroups (`M <= 4`), and 16x32 SMEM-tiled `q4_gemm` for `M > 4`.
       */
      async encodeQ4Linear(encoder, { M, N, K, X, qweight, scales, Y, addResidual = false, outStride = 0, outColOff = 0, xRowOff = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4Linear: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        const useGemv = M <= 4;
        let pipe, gx, gy;
        if (useGemv && hasWarp32Subgroups) {
          const useR8 = N <= 2048;
          pipe = await getPipeline("blas", "q4_linear_subgroups", useR8 ? "q4_gemv_w32_r8_sg" : "q4_gemv_w32_sg");
          gx = Math.ceil(N / (useR8 ? 8 : 16));
          gy = M;
        } else if (useGemv && hasSubgroups) {
          pipe = await getPipeline("blas", "q4_linear_subgroups", "q4_gemv_sg");
          gx = Math.ceil(N / 4);
          gy = M;
        } else if (useGemv) {
          pipe = await getPipeline("blas", "q4_linear", "q4_gemv");
          gx = Math.ceil(N / 4);
          gy = M;
        } else {
          pipe = await getPipeline("blas", "q4_linear", "q4_gemm");
          gx = Math.ceil(N / 32);
          gy = Math.ceil(M / 16);
        }
        const u = makeUniform(new Uint32Array([M, N, K, addResidual ? 1 : 0, outStride, outColOff, xRowOff, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: qweight } },
            { binding: 3, resource: { buffer: scales } },
            { binding: 4, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(gx, gy, 1);
        pass.end();
        return u;
      },

      /** Direct Group-32 W4A32 Token Embedding Gather (`tokenIds: u32[M]` -> `Y: f32[M, K]`, supports vocab sharding via `rowOffset`). */
      async encodeQ4Embed(encoder, { M, N, K, tokenIds, qweight, scales, Y, rowOffset = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4Embed: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        const pipe = await getPipeline("blas", "q4_linear", "q4_embed");
        const u = makeUniform(new Uint32Array([M, N, K, 0, 0, rowOffset, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: tokenIds } },
            { binding: 2, resource: { buffer: qweight } },
            { binding: 3, resource: { buffer: scales } },
            { binding: 4, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(K / 256), M, 1);
        pass.end();
        return u;
      },

      /** Fused W4A32 Gate + Up + SwiGLU (`Y = silu(X*W_gate^T) * (X*W_up^T)`, automatically selects Warp-32 / generic subgroups / portable fallback). */
      async encodeQ4GateUpSwiGLU(encoder, { M, N, K, X, gateQweight, gateScales, upQweight, upScales, Y, outStride = 0, outColOff = 0, xRowOff = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4GateUpSwiGLU: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        let pipe, gx;
        if (hasWarp32Subgroups) {
          pipe = await getPipeline("blas", "q4_linear_subgroups", "q4_gate_up_swiglu_w32_sg");
          gx = Math.ceil(N / 8);
        } else if (hasSubgroups) {
          pipe = await getPipeline("blas", "q4_linear_subgroups", "q4_gate_up_swiglu_sg");
          gx = Math.ceil(N / 2);
        } else {
          pipe = await getPipeline("blas", "q4_linear", "q4_gate_up_swiglu");
          gx = Math.ceil(N / 2);
        }
        const u = makeUniform(new Uint32Array([M, N, K, 0, outStride, outColOff, xRowOff, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: X } },
            { binding: 2, resource: { buffer: gateQweight } },
            { binding: 3, resource: { buffer: gateScales } },
            { binding: 4, resource: { buffer: Y } },
            { binding: 5, resource: { buffer: upQweight } },
            { binding: 6, resource: { buffer: upScales } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(gx, M, 1);
        pass.end();
        return u;
      },

      /**
       * Fused RMSNorm + W4A32 Gate + Up + SwiGLU (`Y = silu(RMSNorm(X)*W_gate^T) * (RMSNorm(X)*W_up^T)`).
       * Uses single-pass `q4_rmsnorm_gate_up_swiglu_w32_sg` on fixed Warp-32 subgroup devices when `K <= 2048`,
       * and falls back seamlessly to `encodeRmsNorm` + `encodeQ4GateUpSwiGLU` otherwise.
       */
      async encodeQ4RmsNormGateUpSwiGLU(encoder, { M, N, K, X, normGamma, gateQweight, gateScales, upQweight, upScales, Y, rmsEps = 1e-6, outStride = 0, outColOff = 0, xRowOff = 0 }) {
        if (!Number.isInteger(M) || M <= 0 || !Number.isInteger(N) || N <= 0 || !Number.isInteger(K) || K <= 0 || (K & 31) !== 0) {
          throw new RangeError(`encodeQ4RmsNormGateUpSwiGLU: invalid shape (M=${M}, N=${N}, K=${K}; K must be a positive multiple of 32)`);
        }
        if (hasWarp32Subgroups && K <= 2048) {
          const pipe = await getPipeline("blas", "q4_linear_subgroups", "q4_rmsnorm_gate_up_swiglu_w32_sg");
          const ab = new ArrayBuffer(32), dv = new DataView(ab);
          dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true);
          dv.setUint32(12, 0, true); dv.setUint32(16, outStride, true); dv.setUint32(20, outColOff, true);
          dv.setUint32(24, xRowOff, true); dv.setFloat32(28, rmsEps, true);
          const u = makeUniform(new Uint8Array(ab));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: { buffer: X } },
              { binding: 2, resource: { buffer: gateQweight } },
              { binding: 3, resource: { buffer: gateScales } },
              { binding: 4, resource: { buffer: Y } },
              { binding: 5, resource: { buffer: upQweight } },
              { binding: 6, resource: { buffer: upScales } },
              { binding: 7, resource: { buffer: normGamma } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(N / 8), M, 1);
          pass.end();
          return u;
        }
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const bytes = M * K * 4;
        const cleanup = [];
        const normed = device.createBuffer({ size: bytes, usage: S });
        cleanup.push(normed);
        cleanup.push(await wg.dnn.encodeRmsNorm(encoder, { rows: M, cols: K, input: X, xRowOff, gamma: normGamma, output: normed, eps: rmsEps }));
        cleanup.push(await this.encodeQ4GateUpSwiGLU(encoder, { M, N, K, X: normed, gateQweight, gateScales, upQweight, upScales, Y, outStride, outColOff, xRowOff: 0 }));
        return makeCompositeHandle(cleanup);
      },
    },

    /** Encode wgSOLVER dense, batched, blocked panel, and subspace routines onto a `GPUCommandEncoder`. */
    solver: {
      async encodePolar3x3Batched(encoder, { count, F, R, S, iters = 7 }) {
        const pipe = await getPipeline("solver", "polar3x3_batched");
        const u = makeUniform(new Uint32Array([count, iters, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: F } },
            { binding: 2, resource: { buffer: R } }, { binding: 3, resource: { buffer: S } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(count / 256)));
        pass.end();
        return u;
      },

      async encodePotrfBatched16(encoder, { batch, A, L, info }) {
        const pipe = await getPipeline("solver", "potrf_batched_16");
        const u = makeUniform(new Uint32Array([batch, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: L } }, { binding: 3, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 8));
        pass.end();
        return u;
      },

      async encodeSyevjBatched16(encoder, { batch, A, V, W, sweeps = 6 }) {
        const pipe = await getPipeline("solver", "syevj_batched_16");
        const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: V } }, { binding: 3, resource: { buffer: W } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 4));
        pass.end();
        return u;
      },

      async encodeGesvdjBatched16(encoder, { batch, A, U, S, V, sweeps = 7 }) {
        if (maxSmem < 18496) {
          // 16 KiB baseline portable path: 4 matrices/WG (9.1 KB SMEM, identical numerics!)
          const pipe = await getPipeline("solver", "solver_extended", "gesvdj_batched_16_16k");
          const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
              { binding: 4, resource: { buffer: U } }, { binding: 5, resource: { buffer: S } },
              { binding: 6, resource: { buffer: V } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(batch / 4));
          pass.end();
          return u;
        }
        const pipe = await getPipeline("solver", "gesvdj_batched_16");
        const u = makeUniform(new Uint32Array([batch, sweeps, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: U } }, { binding: 3, resource: { buffer: S } },
            { binding: 4, resource: { buffer: V } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 8));
        pass.end();
        return u;
      },

      async encodeSyevj32(encoder, { A, V, W, sweeps = 10, descending = true }) {
        const pipe = await getPipeline("solver", "syevj_32");
        const u = makeUniform(new Uint32Array([sweeps, descending ? 1 : 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: V } }, { binding: 3, resource: { buffer: W } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1);
        pass.end();
        return u;
      },

      async encodeGesvdj32(encoder, { A, U, S, V, sweeps = 10, nActive = 0 }) {
        const pipe = await getPipeline("solver", "gesvdj_32");
        const u = makeUniform(new Uint32Array([sweeps, nActive, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: U } }, { binding: 3, resource: { buffer: S } },
            { binding: 4, resource: { buffer: V } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(1);
        pass.end();
        return u;
      },

      async encodePotrfDiag64(encoder, { nb, ldA, offA = 0, stepJ = 0, A, LDiag, info }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodePotrfDiag64: nb must be in 1..64`);
        if (maxSmem < 16656) {
          if (nb > 32) {
            throw new RangeError(`encodePotrfDiag64: nb=${nb} > 32 requires 16,656 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "potrf_diag_32");
          const u = makeUniform(new Uint32Array([nb, ldA, offA, stepJ, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 4, resource: { buffer: A } },
              { binding: 5, resource: { buffer: LDiag } }, { binding: 7, resource: { buffer: info } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
          return u;
        }
        const pipe = await getPipeline("solver", "potrf_diag_64");
        const u = makeUniform(new Uint32Array([nb, ldA, offA, stepJ]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: LDiag } }, { binding: 3, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeGetrfPanel64(encoder, { N, j = 0, nb, ldA = N, A, ipiv, LDiag, LPanel, info }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodeGetrfPanel64: nb must be in 1..64`);
        const pipe = await getPipeline("solver", "getrf_panel_64");
        const u = makeUniform(new Uint32Array([N, j, nb, ldA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: ipiv } }, { binding: 3, resource: { buffer: LDiag } },
            { binding: 4, resource: { buffer: LPanel } }, { binding: 5, resource: { buffer: info } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeLaswpRows(encoder, { N, ldA = N, j = 0, nb, ipiv, A }) {
        const pipe = await getPipeline("solver", "laswp_rows");
        const u = makeUniform(new Uint32Array([N, ldA, j, nb]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: ipiv } },
            { binding: 2, resource: { buffer: A } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 256)); pass.end();
        return u;
      },

      async encodeStrsmLlnUnit64(encoder, { nb, rem, ldA, offA = 0, LDiag, A, UPanel }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 64) throw new RangeError(`encodeStrsmLlnUnit64: nb must be in 1..64`);
        if (maxSmem < 24832) {
          if (nb > 32) {
            throw new RangeError(`encodeStrsmLlnUnit64: nb=${nb} > 32 requires 24,832 B workgroup storage (device allows ${maxSmem} B); use nb <= 32 on 16 KiB devices`);
          }
          const pipe = await getPipeline("solver", "solver_extended", "strsm_lln_unit_32");
          const u = makeUniform(new Uint32Array([nb, rem, ldA, offA, 0, 0, 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: LDiag } },
              { binding: 4, resource: { buffer: A } }, { binding: 5, resource: { buffer: UPanel } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
          return u;
        }
        const pipe = await getPipeline("solver", "strsm_lln_unit_64");
        const u = makeUniform(new Uint32Array([nb, rem, ldA, offA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: LDiag } },
            { binding: 2, resource: { buffer: A } }, { binding: 3, resource: { buffer: UPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
        return u;
      },

      async encodeGeqrfPanel32(encoder, { M, j = 0, nb = 32, ldA, A, VPanel, TMat, tauOut }) {
        if (!Number.isInteger(nb) || nb < 1 || nb > 32) throw new RangeError(`encodeGeqrfPanel32: nb must be in 1..32`);
        const pipe = await getPipeline("solver", "geqrf_panel_32");
        const u = makeUniform(new Uint32Array([M, j, nb, ldA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: VPanel } }, { binding: 3, resource: { buffer: TMat } },
            { binding: 4, resource: { buffer: tauOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeQrApplyTw(encoder, { rows, rem, ldA, offA = 0, VPanel, TMat, A, WPanel }) {
        const pipe = await getPipeline("solver", "qr_apply_tw");
        const u = makeUniform(new Uint32Array([rows, rem, ldA, offA]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: VPanel } },
            { binding: 2, resource: { buffer: TMat } }, { binding: 3, resource: { buffer: A } },
            { binding: 4, resource: { buffer: WPanel } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(rem / 32)); pass.end();
        return u;
      },

      async encodeTsOrthQr32(encoder, { M, P = 32, Q, R, completeBasis = false }) {
        if (!Number.isInteger(P) || P < 1 || P > 32) throw new RangeError(`encodeTsOrthQr32: P must be in 1..32`);
        const pipe = await getPipeline("solver", "ts_orth_qr_32");
        const u = makeUniform(new Uint32Array([M, P, completeBasis ? 1 : 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: R } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      async encodeTsGemmNN32(encoder, { M, K, A, Q, Y }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gemm_nn_32");
        const u = makeUniform(new Uint32Array([M, 32, K, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: Q } }, { binding: 3, resource: { buffer: Y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(M / 32)); pass.end();
        return u;
      },

      async encodeTsGemmTN32(encoder, { M, N, A, Q, Z }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gemm_tn_32");
        const u = makeUniform(new Uint32Array([M, N, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: Q } }, { binding: 3, resource: { buffer: Z } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(N / 32)); pass.end();
        return u;
      },

      async encodeTsGram32(encoder, { M, Q, Y, B }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_gram_32");
        const u = makeUniform(new Uint32Array([M, 32, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: Y } }, { binding: 3, resource: { buffer: B } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(32); pass.end();
        return u;
      },

      async encodeTsLift32(encoder, { M, Q, W, out }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_lift_32");
        const u = makeUniform(new Uint32Array([M, 32, 32, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: W } }, { binding: 3, resource: { buffer: out } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(M / 8)); pass.end();
        return u;
      },

      async encodeTsTranspose32(encoder, { input, output }) {
        const pipe = await getPipeline("solver", "subspace_ops_32", "ts_transpose_32");
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 1, resource: { buffer: input } },
            { binding: 3, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return { destroy() {} };
      },

      /** Bunch-Kaufman symmetric indefinite factorization P A P^T = L * D * L^T (n <= 32, 1x1 + 2x2 pivots!). */
      async encodeLdlt32(encoder, { n, A, L, D, piv, ldA = n }) {
        if (!Number.isInteger(n) || n < 1 || n > 32) throw new RangeError(`encodeLdlt32: n must be in 1..32 (got ${n})`);
        const pipe = await getPipeline("solver", "solver_extended", "sytrf_ldlt_32");
        const u = makeUniform(new Uint32Array([n, ldA, 0, 0, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 4, resource: { buffer: L } }, { binding: 5, resource: { buffer: D } },
            { binding: 7, resource: { buffer: piv } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
        return u;
      },

      /** Solve A * X = B using symmetric indefinite LDL^T factors from `encodeLdlt32`. */
      async encodeLdltSolve32(encoder, { n, nrhs = 1, L, D, piv, B, X, ldB = nrhs, ldX = nrhs }) {
        if (!Number.isInteger(n) || n < 1 || n > 32) throw new RangeError(`encodeLdltSolve32: n must be in 1..32 (got ${n})`);
        const pipe = await getPipeline("solver", "solver_extended", "ldlt_solve_32");
        const u = makeUniform(new Uint32Array([n, nrhs, ldB, ldX, 0, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: L } },
            { binding: 2, resource: { buffer: D } }, { binding: 3, resource: { buffer: B } },
            { binding: 4, resource: { buffer: X } }, { binding: 8, resource: { buffer: piv } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nrhs / 32)); pass.end();
        return u;
      },

      /** Compute exact extended-precision df64 residual R = B - A * X (with auto-canary Dekker fallback). */
      async encodeRefineResidualDf64(encoder, { M, N, nrhs = 1, A, X, B, R, ldA = N, ldX = nrhs, ldB = nrhs, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const pipe = await getPipeline("solver", "solver_extended", "refine_residual_df64");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, nrhs, true);
        dv.setUint32(12, ldA, true); dv.setUint32(16, ldX, true); dv.setUint32(20, ldB, true);
        dv.setFloat32(24, 0.0, true); dv.setUint32(28, effectiveFma ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: X } }, { binding: 3, resource: { buffer: B } },
            { binding: 4, resource: { buffer: R } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((M * nrhs) / 256));
        pass.end();
        return u;
      },

      /** Turnkey blocked Cholesky factorization A = L * L^T (in-place lower triangle of A, 16 KiB device safe!). */
      async encodeBlockedPotrf(encoder, { N, A, info, ldA = N }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedPotrf: N must be positive (got ${N})`);
        const blockSz = (maxSmem >= 24704 && (N & 3) === 0 && (ldA & 3) === 0) ? 64 : 32;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];
        const LDiag = allocScratch(cleanup, Math.max(16, blockSz * blockSz * 4), S);
        const XPanel = allocScratch(cleanup, Math.max(16, N * blockSz * 4), S);
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          cleanup.push(await this.encodePotrfDiag64(encoder, { nb, ldA, offA: j * ldA + j, stepJ: j, A, LDiag, info }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await wg.blas.encodeTrsmRltDiag(encoder, {
              M: rem, nb, L: LDiag, B: A, XPanel, ldL: nb, ldB: ldA, offL: 0, offB: (j + nb) * ldA + j, alpha: 1.0,
            }));
            if ((nb & 3) === 0 && (ldA & 3) === 0 && (rem & 3) === 0 && (((j + nb) * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSyrkLower(encoder, {
                N: rem, K: nb, A: XPanel, C: A, alpha: -1.0, beta: 1.0, ldA: nb, ldC: ldA, offA: 0, offC: (j + nb) * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rem * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(A, ((j + nb + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rem, N: rem, K: nb, A: XPanel, B: XPanel, C: trail, transA: false, transB: true, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + nb + r) * ldA + (j + nb)) * 4, (r + 1) * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey blocked LU factorization with partial pivoting P * A = L * U (in-place A, 16 KiB device safe!). */
      async encodeBlockedGetrf(encoder, { N, A, ipiv, info, ldA = N }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedGetrf: N must be positive (got ${N})`);
        const blockSz = (maxSmem >= 24832 && (N & 3) === 0 && (ldA & 3) === 0) ? 64 : 32;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];
        const LDiag = allocScratch(cleanup, Math.max(16, blockSz * blockSz * 4), S);
        const LPanel = allocScratch(cleanup, Math.max(16, N * blockSz * 4), S);
        const UPanel = allocScratch(cleanup, Math.max(16, blockSz * N * 4), S);
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          cleanup.push(await this.encodeGetrfPanel64(encoder, { N, j, nb, ldA, A, ipiv, LDiag, LPanel, info }));
          cleanup.push(await this.encodeLaswpRows(encoder, { N, ldA, j, nb, ipiv, A }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await this.encodeStrsmLlnUnit64(encoder, { nb, rem, ldA, offA: j * ldA + (j + nb), LDiag, A, UPanel }));
            if ((rem & 3) === 0 && (nb & 3) === 0 && (ldA & 3) === 0 && (((j + nb) * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSgemm(encoder, {
                M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: A,
                alpha: -1.0, beta: 1.0, ldA: nb, ldB: rem, ldC: ldA, offA: 0, offB: 0, offC: (j + nb) * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rem * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(A, ((j + nb + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rem; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + nb + r) * ldA + (j + nb)) * 4, rem * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey blocked Householder QR factorization A = Q * R (in-place R + reflectors in A, tau in tauOut). */
      async encodeBlockedGeqrf(encoder, { M, N, A, tauOut, ldA = N }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || M < N || N < 1) {
          throw new RangeError(`encodeBlockedGeqrf: requires M >= N >= 1 (got ${M}x${N})`);
        }
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];
        const VPanel = allocScratch(cleanup, Math.max(16, M * 32 * 4), S);
        const TMat = allocScratch(cleanup, 32 * 32 * 4, S);
        const WPanel = allocScratch(cleanup, Math.max(16, 32 * N * 4), S);

        for (let j = 0; j < N; j += 32) {
          const nb = Math.min(32, N - j);
          const rows = M - j;
          cleanup.push(await this.encodeGeqrfPanel32(encoder, { M, j, nb, ldA, A, VPanel, TMat, tauOut }));
          const rem = N - j - nb;
          if (rem > 0) {
            cleanup.push(await this.encodeQrApplyTw(encoder, { rows, rem, ldA, offA: j * ldA + (j + nb), VPanel, TMat, A, WPanel }));
            if ((rem & 3) === 0 && (ldA & 3) === 0 && ((j * ldA + (j + nb)) & 3) === 0) {
              cleanup.push(await wg.blas.encodeSgemm(encoder, {
                M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: A,
                alpha: -1.0, beta: 1.0, ldA: nb, ldB: rem, ldC: ldA, offA: 0, offB: 0, offC: j * ldA + (j + nb),
              }));
            } else {
              const trail = device.createBuffer({ size: Math.max(16, rows * rem * 4), usage: S });
              cleanup.push(trail);
              for (let r = 0; r < rows; r++) {
                encoder.copyBufferToBuffer(A, ((j + r) * ldA + (j + nb)) * 4, trail, r * rem * 4, rem * 4);
              }
              cleanup.push(await encodeBatchedSgemmInternal(encoder, {
                batch: 1, M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
              for (let r = 0; r < rows; r++) {
                encoder.copyBufferToBuffer(trail, r * rem * 4, A, ((j + r) * ldA + (j + nb)) * 4, rem * 4);
              }
            }
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey SPD linear solver A * X = B via Blocked Cholesky + TRSM + optional df64 Iterative Refinement! */
      async solveCholesky({ N, A, B, X, nrhs = 1, refineIters = 0, useFma }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const AWork = device.createBuffer({ size: Math.max(16, N * N * 4), usage: S });
        const YBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const infoBuf = device.createBuffer({ size: 16, usage: S });
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const RBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const dXBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveCholesky" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 4);
          handles.push(await this.encodeBlockedPotrf(enc, { N, A: AWork, info: infoBuf }));
          handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B, C: YBuf, side: "left", upper: false, trans: false }));
          handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: YBuf, C: X, side: "left", upper: false, trans: true }));

          for (let it = 0; it < refineIters; it++) {
            handles.push(await this.encodeRefineResidualDf64(enc, { M: N, N, nrhs, A, X, B, R: RBuf, useFma }));
            handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: RBuf, C: YBuf, side: "left", upper: false, trans: false }));
            handles.push(await wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: AWork, B: YBuf, C: dXBuf, side: "left", upper: false, trans: true }));
            handles.push(await wg.tensor.encodeElementwise(enc, {
              shape: [N * nrhs], strA: [1], strB: [1], A: X, B: dXBuf, D: YBuf, op: 0, alpha: 1.0, beta: 1.0,
            }));
            enc.copyBufferToBuffer(YBuf, 0, X, 0, N * nrhs * 4);
          }
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          device.queue.submit([enc.finish()]);
          await rdInfo.mapAsync(GPUMapMode.READ);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          rdInfo.unmap();
          return { info };
        } finally {
          for (const h of handles) h?.destroy?.();
          [AWork, YBuf, infoBuf, rdInfo, RBuf, dXBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Turnkey general non-symmetric linear solver A * X = B via Blocked LU + Partial Pivoting + TRSM + optional df64 Iterative Refinement! */
      async solveLu({ N, A, B, X, nrhs = 1, refineIters = 0, useFma }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const AWork = device.createBuffer({ size: Math.max(16, N * N * 4), usage: S });
        const PBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const YBuf = device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S });
        const ipivBuf = device.createBuffer({ size: Math.max(16, N * 4), usage: S });
        const infoBuf = device.createBuffer({ size: 16, usage: S });
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const rdIpiv = device.createBuffer({ size: Math.max(16, N * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const RBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const dXBuf = refineIters > 0 ? device.createBuffer({ size: Math.max(16, N * nrhs * 4), usage: S }) : null;
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveLu" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 4);
          handles.push(await this.encodeBlockedGetrf(enc, { N, A: AWork, ipiv: ipivBuf, info: infoBuf }));
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          enc.copyBufferToBuffer(ipivBuf, 0, rdIpiv, 0, N * 4);
          device.queue.submit([enc.finish()]);

          await Promise.all([rdInfo.mapAsync(GPUMapMode.READ), rdIpiv.mapAsync(GPUMapMode.READ)]);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          const ipiv = new Uint32Array(rdIpiv.getMappedRange().slice(0));
          rdInfo.unmap(); rdIpiv.unmap();

          const perm = new Uint32Array(N);
          for (let i = 0; i < N; i++) perm[i] = i;
          for (let i = 0; i < N; i++) {
            const p = ipiv[i];
            if (p !== i && p < N) { const t = perm[i]; perm[i] = perm[p]; perm[p] = t; }
          }
          const idxFlat = new Uint32Array(N * nrhs);
          for (let r = 0; r < N; r++) {
            for (let c = 0; c < nrhs; c++) idxFlat[r * nrhs + c] = perm[r] * nrhs + c;
          }
          const idxBuf = device.createBuffer({ size: Math.max(16, idxFlat.byteLength), usage: S });
          device.queue.writeBuffer(idxBuf, 0, idxFlat);

          try {
            const enc2 = device.createCommandEncoder({ label: "wgnum:solveLu_trisolve" });
            handles.push(await wg.core.encodeGatherF32(enc2, { n: N * nrhs, src: B, indices: idxBuf, dst: PBuf }));
            handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: PBuf, C: YBuf, side: "left", upper: false, trans: false, unitDiag: true }));
            handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: YBuf, C: X, side: "left", upper: true, trans: false, unitDiag: false }));

            for (let it = 0; it < refineIters; it++) {
              handles.push(await this.encodeRefineResidualDf64(enc2, { M: N, N, nrhs, A, X, B, R: RBuf, useFma }));
              handles.push(await wg.core.encodeGatherF32(enc2, { n: N * nrhs, src: RBuf, indices: idxBuf, dst: PBuf }));
              handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: PBuf, C: YBuf, side: "left", upper: false, trans: false, unitDiag: true }));
              handles.push(await wg.blas.encodeTrsm(enc2, { M: N, N: nrhs, A: AWork, B: YBuf, C: dXBuf, side: "left", upper: true, trans: false, unitDiag: false }));
              handles.push(await wg.tensor.encodeElementwise(enc2, {
                shape: [N * nrhs], strA: [1], strB: [1], A: X, B: dXBuf, D: YBuf, op: 0, alpha: 1.0, beta: 1.0,
              }));
              enc2.copyBufferToBuffer(YBuf, 0, X, 0, N * nrhs * 4);
            }
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { info };
          } finally {
            idxBuf.destroy();
          }
        } finally {
          for (const h of handles) h?.destroy?.();
          [AWork, PBuf, YBuf, ipivBuf, infoBuf, rdInfo, rdIpiv, RBuf, dXBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Thin rectangular SVD A (M x N) = U (M x N) * diag(S[N]) * V^T (N x N) for M >= N, N <= 32! */
      async encodeSvdRectThin(encoder, { M, N, A, U, S, V, sweeps = 10 }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || N < 1 || N > 32 || M < N) {
          throw new RangeError(`encodeSvdRectThin: requires M >= N and N in 1..32 (got ${M}x${N})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Q32 = device.createBuffer({ size: Math.max(16, M * 32 * 4), usage: SB });
        const R32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Ur32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const S32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const V32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const U32 = N === 32 ? U : device.createBuffer({ size: Math.max(16, M * 32 * 4), usage: SB });
        const cleanup = [Q32, R32, Ur32, S32, V32];
        if (N !== 32) cleanup.push(U32);

        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(Q32, 0, M * 32 * 4);
          encoder.clearBuffer(R32, 0, 32 * 32 * 4);
        }
        if (N === 32) {
          encoder.copyBufferToBuffer(A, 0, Q32, 0, M * 32 * 4);
        } else {
          for (let r = 0; r < M; r++) {
            encoder.copyBufferToBuffer(A, r * N * 4, Q32, r * 32 * 4, N * 4);
          }
        }
        cleanup.push(await this.encodeTsOrthQr32(encoder, { M, P: N, Q: Q32, R: R32, completeBasis: true }));
        cleanup.push(await this.encodeGesvdj32(encoder, { A: R32, U: Ur32, S: S32, V: V32, sweeps, nActive: N }));
        cleanup.push(await this.encodeTsLift32(encoder, { M, Q: Q32, W: Ur32, out: U32 }));

        encoder.copyBufferToBuffer(S32, 0, S, 0, N * 4);
        if (N === 32) {
          encoder.copyBufferToBuffer(V32, 0, V, 0, 32 * 32 * 4);
        } else {
          for (let r = 0; r < M; r++) encoder.copyBufferToBuffer(U32, r * 32 * 4, U, r * N * 4, N * 4);
          for (let r = 0; r < N; r++) encoder.copyBufferToBuffer(V32, r * 32 * 4, V, r * N * 4, N * 4);
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey randomized Top-K symmetric eigensolver (Rayleigh-Ritz subspace iteration, K <= 32). */
      async solveSyevTopK({ N, A, V, W, k = 16, powerIters = 2, sweeps = 10, seed = 42n }) {
        if (!Number.isInteger(k) || k < 1 || k > 32 || N < 32) {
          throw new RangeError(`solveSyevTopK: requires N >= 32 and k in 1..32 (got N=${N}, k=${k})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Q = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const Y = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const R = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const B = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const V32 = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const W32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const VFull = k === 32 ? V : device.createBuffer({ size: N * 32 * 4, usage: SB });
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveSyevTopK" });
          handles.push(await wg.rand.encodePhiloxNormal(enc, { nVec4: (N * 32) >>> 2, output: Q, seed }));
          handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q, R }));
          for (let it = 0; it < powerIters; it++) {
            handles.push(await this.encodeTsGemmNN32(enc, { M: N, K: N, A, Q, Y }));
            enc.copyBufferToBuffer(Y, 0, Q, 0, N * 32 * 4);
            handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q, R }));
          }
          handles.push(await this.encodeTsGemmNN32(enc, { M: N, K: N, A, Q, Y }));
          handles.push(await this.encodeTsGram32(enc, { M: N, Q, Y, B }));
          handles.push(await this.encodeSyevj32(enc, { A: B, V: V32, W: W32, sweeps, descending: true }));
          handles.push(await this.encodeTsLift32(enc, { M: N, Q, W: V32, out: VFull }));
          enc.copyBufferToBuffer(W32, 0, W, 0, k * 4);
          if (k < 32) {
            for (let r = 0; r < N; r++) enc.copyBufferToBuffer(VFull, r * 32 * 4, V, r * k * 4, k * 4);
          }
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        } finally {
          for (const h of handles) h?.destroy?.();
          [Q, Y, R, B, V32, W32].forEach((b) => b.destroy());
          if (k !== 32) VFull.destroy();
        }
      },

      /** Turnkey randomized low-rank SVD (Halko-Martinsson-Tropp, rank <= 32, A is M x N). */
      async solveSvdLowRank({ M, N, A, U, S, V, rank = 16, powerIters = 1, sweeps = 10, seed = 42n }) {
        if (!Number.isInteger(rank) || rank < 1 || rank > 32 || M < 32 || N < 32) {
          throw new RangeError(`solveSvdLowRank: requires M, N >= 32 and rank in 1..32 (got ${M}x${N}, rank=${rank})`);
        }
        const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const Omega = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const Q = device.createBuffer({ size: M * 32 * 4, usage: SB });
        const Z = device.createBuffer({ size: N * 32 * 4, usage: SB });
        const R = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const B = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Ub = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const Vb = device.createBuffer({ size: 32 * 32 * 4, usage: SB });
        const S32 = device.createBuffer({ size: 32 * 4, usage: SB });
        const U32 = rank === 32 ? U : device.createBuffer({ size: M * 32 * 4, usage: SB });
        const V32 = rank === 32 ? V : device.createBuffer({ size: N * 32 * 4, usage: SB });
        const handles = [];
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveSvdLowRank" });
          handles.push(await wg.rand.encodePhiloxNormal(enc, { nVec4: (N * 32) >>> 2, output: Omega, seed }));
          handles.push(await this.encodeTsGemmNN32(enc, { M, K: N, A, Q: Omega, Y: Q }));
          handles.push(await this.encodeTsOrthQr32(enc, { M, P: 32, Q, R }));
          for (let it = 0; it < powerIters; it++) {
            handles.push(await this.encodeTsGemmTN32(enc, { M, N, A, Q, Z }));
            handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q: Z, R }));
            handles.push(await this.encodeTsGemmNN32(enc, { M, K: N, A, Q: Z, Y: Q }));
            handles.push(await this.encodeTsOrthQr32(enc, { M, P: 32, Q, R }));
          }
          handles.push(await this.encodeTsGemmTN32(enc, { M, N, A, Q, Z }));
          handles.push(await this.encodeTsOrthQr32(enc, { M: N, P: 32, Q: Z, R }));
          handles.push(await this.encodeTsTranspose32(enc, { input: R, output: B }));
          handles.push(await this.encodeGesvdj32(enc, { A: B, U: Ub, S: S32, V: Vb, sweeps }));
          handles.push(await this.encodeTsLift32(enc, { M, Q, W: Ub, out: U32 }));
          handles.push(await this.encodeTsLift32(enc, { M: N, Q: Z, W: Vb, out: V32 }));
          enc.copyBufferToBuffer(S32, 0, S, 0, rank * 4);
          if (rank < 32) {
            for (let r = 0; r < M; r++) enc.copyBufferToBuffer(U32, r * 32 * 4, U, r * rank * 4, rank * 4);
            for (let r = 0; r < N; r++) enc.copyBufferToBuffer(V32, r * 32 * 4, V, r * rank * 4, rank * 4);
          }
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        } finally {
          for (const h of handles) h?.destroy?.();
          [Omega, Q, Z, R, B, Ub, Vb, S32].forEach((b) => b.destroy());
          if (rank !== 32) { U32.destroy(); V32.destroy(); }
        }
      },

      // ---------------- Blocked IEEE-754 binary64 (f64) Dense Solvers (Ozaki-TC/DP4A Accelerated!) ----------------

      _packF64Solver({ p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0, shape = [], strides = [], beta = 0.0 }) {
        const ab = new ArrayBuffer(112), dv = new DataView(ab);
        dv.setUint32(0, p0 >>> 0, true); dv.setUint32(4, p1 >>> 0, true);
        dv.setUint32(8, p2 >>> 0, true); dv.setUint32(12, p3 >>> 0, true);
        dv.setUint32(16, p4 >>> 0, true); dv.setUint32(20, p5 >>> 0, true);
        dv.setUint32(24, p6 >>> 0, true); dv.setUint32(28, p7 >>> 0, true);
        for (let i = 0; i < 8; i++) {
          dv.setUint32(32 + i * 4, (shape[i] ?? 1) >>> 0, true);
          dv.setUint32(64 + i * 4, (strides[i] ?? 0) >>> 0, true);
        }
        dv.setFloat64(96, beta, true);
        dv.setUint32(104, 0, true); dv.setUint32(108, 0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** Strided IEEE-754 `f64` submatrix copy / triangle extract (`lowerOnly` / `upperOnly` / `zeroOutside`). */
      async encodeDsubmatrixCopy(encoder, {
        rows, cols, src, dst, ldSrc = cols, offSrc = 0, ldDst = cols, offDst = 0,
        lowerOnly = false, upperOnly = false, zeroOutside = false,
      }) {
        if (rows <= 0 || cols <= 0) return { destroy() {} };
        const pipe = await getPipeline("solver", "solver_f64", "dsubmatrix_copy");
        const flags = (lowerOnly ? 1 : 0) | (upperOnly ? 2 : 0) | (zeroOutside ? 4 : 0);
        const u = this._packF64Solver({ p0: rows, p1: cols, p2: ldSrc, p3: offSrc, p4: ldDst, p5: offDst, p6: flags });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil((rows * cols) / 256));
        pass.end();
        return u;
      },

      /** Apply full `N`-row LU pivot vector `ipiv` in-place to `f64` RHS `B[N, nrhs]`. */
      async encodeDlaswpRhs(encoder, { N, nrhs = 1, ipiv, B, ldB = nrhs }) {
        const pipe = await getPipeline("solver", "solver_f64", "dlaswp_rhs");
        const u = this._packF64Solver({ p0: N, p1: nrhs, p2: ldB });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: B } },
            { binding: 5, resource: { buffer: ipiv } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nrhs / 64));
        pass.end();
        return u;
      },

      /** Multi-RHS IEEE-754 `f64` triangular solve `op(T) * X = X` in-place (`0-ULP soft_f64`). */
      async encodeDtrsmSolveRhs(encoder, { N, nrhs = 1, T, X, ldT = N, ldX = nrhs, upper = false, trans = false, unitDiag = false }) {
        const pipe = await getPipeline("solver", "solver_f64", "dtrsm_solve_rhs");
        const flags = (upper ? 1 : 0) | (trans ? 2 : 0) | (unitDiag ? 4 : 0);
        const u = this._packF64Solver({ p0: N, p1: nrhs, p2: ldT, p3: ldX, p4: flags });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: T } },
            { binding: 2, resource: { buffer: X } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nrhs / 64));
        pass.end();
        return u;
      },

      /** Form explicit thin `f64` `Q[M, N]` from Householder QR factors `(A, tau)` in 0-ULP `soft_f64`. */
      async encodeDqrFormQ(encoder, { M, N, A, tau, Q, ldA = N }) {
        const pipe = await getPipeline("solver", "solver_f64", "dqr_form_q");
        const u = this._packF64Solver({ p0: M, p1: N, p2: ldA });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: tau } },
            { binding: 3, resource: { buffer: Q } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(N / 64));
        pass.end();
        return u;
      },

      /**
       * Turnkey Blocked IEEE-754 `f64` Cholesky Factorization `A = L * L^T` (in-place lower triangle of `A`).
       * Diagonal blocks & panel TRSMs run in 0-ULP `soft_f64`; O(N^3) trailing Schur updates dispatch
       * through Tensor-Core / DP4A Ozaki `encodeDgemmOzaki` (up to 588 GFLOPS on RTX 2070)!
       */
      async encodeBlockedDpotrf(encoder, { N, A, info, ldA = N, backend }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedDpotrf: N must be positive (got ${N})`);
        assertMinBufSize("encodeBlockedDpotrf", "A", A, N * ldA * 8);
        assertMinBufSize("encodeBlockedDpotrf", "info", info, 4);
        const blockSz = 32;
        const cleanup = [];
        const LDiag = allocScratch(cleanup, Math.max(16, blockSz * blockSz * 8));
        const XPanel = allocScratch(cleanup, Math.max(16, N * blockSz * 8));
        const XPanelT = allocScratch(cleanup, Math.max(16, blockSz * N * 8));
        const trail = N > blockSz ? allocScratch(cleanup, Math.max(16, (N - blockSz) * (N - blockSz) * 8)) : null;
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        const pDiag = await getPipeline("solver", "solver_f64", "dpotrf_diag_32");
        const pTrsm = await getPipeline("solver", "solver_f64", "dtrsm_rlt_panel");

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          const uD = this._packF64Solver({ p0: nb, p1: ldA, p2: j * ldA + j, p3: j });
          cleanup.push(uD);
          {
            const bg = device.createBindGroup({
              layout: pDiag.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uD } },
                { binding: 1, resource: { buffer: A } },
                { binding: 2, resource: { buffer: LDiag } },
                { binding: 6, resource: { buffer: info } },
              ],
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(pDiag); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
          }
          const rem = N - j - nb;
          if (rem > 0) {
            const uT = this._packF64Solver({ p0: rem, p1: nb, p2: ldA, p3: (j + nb) * ldA + j });
            cleanup.push(uT);
            {
              const bg = device.createBindGroup({
                layout: pTrsm.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uT } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 2, resource: { buffer: LDiag } },
                  { binding: 3, resource: { buffer: XPanel } },
                  { binding: 4, resource: { buffer: XPanelT } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pTrsm); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(rem / 64)); pass.end();
            }
            const trailOff = (j + nb) * ldA + (j + nb);
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows: rem, cols: rem, src: A, dst: trail, ldSrc: ldA, offSrc: trailOff, ldDst: rem, offDst: 0,
            }));
            if (rem * rem * nb <= 16384) {
              cleanup.push(await wg.blas.encodeDgemmExact(encoder, {
                M: rem, N: rem, K: nb, A: XPanel, B: XPanelT, C: trail, alpha: -1.0, beta: 1.0,
              }));
            } else {
              cleanup.push(await wg.blas.encodeDgemmOzaki(encoder, {
                M: rem, N: rem, K: nb, A: XPanel, B: XPanelT, C: trail, alpha: -1.0, beta: 1.0, backend,
              }));
            }
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows: rem, cols: rem, src: trail, dst: A, ldSrc: rem, offSrc: 0, ldDst: ldA, offDst: trailOff, lowerOnly: true,
            }));
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /**
       * Turnkey Blocked IEEE-754 `f64` LU Factorization with Partial Pivoting `P * A = L * U` (in-place `A`).
       * Panels & TRSM run in 0-ULP `soft_f64`; O(N^3) Schur updates dispatch through Ozaki Tensor Cores / DP4A!
       */
      async encodeBlockedDgetrf(encoder, { N, A, ipiv, info, ldA = N, backend }) {
        if (!Number.isInteger(N) || N < 1) throw new RangeError(`encodeBlockedDgetrf: N must be positive (got ${N})`);
        assertMinBufSize("encodeBlockedDgetrf", "A", A, N * ldA * 8);
        assertMinBufSize("encodeBlockedDgetrf", "ipiv", ipiv, N * 4);
        assertMinBufSize("encodeBlockedDgetrf", "info", info, 4);
        const blockSz = 32;
        const cleanup = [];
        const LDiag = allocScratch(cleanup, Math.max(16, blockSz * blockSz * 8));
        const LPanel = allocScratch(cleanup, Math.max(16, N * blockSz * 8));
        const UPanel = allocScratch(cleanup, Math.max(16, blockSz * N * 8));
        const trail = N > blockSz ? allocScratch(cleanup, Math.max(16, (N - blockSz) * (N - blockSz) * 8)) : null;
        if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(info, 0, 4);

        const pPanel = await getPipeline("solver", "solver_f64", "dgetrf_panel_32");
        const pSwap = await getPipeline("solver", "solver_f64", "dlaswp_rows");
        const pTrsm = await getPipeline("solver", "solver_f64", "dtrsm_lln_unit_panel");

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          const uP = this._packF64Solver({ p0: N, p1: j, p2: nb, p3: ldA });
          const uS = this._packF64Solver({ p0: N, p1: ldA, p2: j, p3: nb });
          cleanup.push(uP, uS);
          {
            const bg = device.createBindGroup({
              layout: pPanel.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uP } },
                { binding: 1, resource: { buffer: A } },
                { binding: 2, resource: { buffer: LDiag } },
                { binding: 3, resource: { buffer: LPanel } },
                { binding: 5, resource: { buffer: ipiv } },
                { binding: 6, resource: { buffer: info } },
              ],
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(pPanel); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
          }
          {
            const bg = device.createBindGroup({
              layout: pSwap.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uS } },
                { binding: 1, resource: { buffer: A } },
                { binding: 5, resource: { buffer: ipiv } },
              ],
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(pSwap); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(N / 256)); pass.end();
          }
          const rem = N - j - nb;
          if (rem > 0) {
            const uT = this._packF64Solver({ p0: nb, p1: rem, p2: ldA, p3: j * ldA + (j + nb) });
            cleanup.push(uT);
            {
              const bg = device.createBindGroup({
                layout: pTrsm.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uT } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 2, resource: { buffer: LDiag } },
                  { binding: 3, resource: { buffer: UPanel } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pTrsm); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(rem / 64)); pass.end();
            }
            const trailOff = (j + nb) * ldA + (j + nb);
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows: rem, cols: rem, src: A, dst: trail, ldSrc: ldA, offSrc: trailOff, ldDst: rem, offDst: 0,
            }));
            if (rem * rem * nb <= 16384) {
              cleanup.push(await wg.blas.encodeDgemmExact(encoder, {
                M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
            } else {
              cleanup.push(await wg.blas.encodeDgemmOzaki(encoder, {
                M: rem, N: rem, K: nb, A: LPanel, B: UPanel, C: trail, alpha: -1.0, beta: 1.0, backend,
              }));
            }
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows: rem, cols: rem, src: trail, dst: A, ldSrc: rem, offSrc: 0, ldDst: ldA, offDst: trailOff,
            }));
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /**
       * Turnkey Blocked IEEE-754 `f64` Householder QR Factorization `A = Q * R` (`M >= N`).
       * Compact-WY panels run in 0-ULP `soft_f64`; trailing updates dispatch through Ozaki Tensor Cores / DP4A!
       */
      async encodeBlockedDgeqrf(encoder, { M, N, A, tauOut, ldA = N, backend }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || M < N || N < 1) {
          throw new RangeError(`encodeBlockedDgeqrf: requires M >= N >= 1 (got ${M}x${N})`);
        }
        assertMinBufSize("encodeBlockedDgeqrf", "A", A, M * ldA * 8);
        assertMinBufSize("encodeBlockedDgeqrf", "tauOut", tauOut, N * 8);
        const blockSz = 32;
        const cleanup = [];
        const VPanel = allocScratch(cleanup, Math.max(16, M * blockSz * 8));
        const TMat = allocScratch(cleanup, Math.max(16, blockSz * blockSz * 8));
        const WPanel = allocScratch(cleanup, Math.max(16, blockSz * N * 8));
        const trail = N > blockSz ? allocScratch(cleanup, Math.max(16, M * (N - blockSz) * 8)) : null;

        const pPanel = await getPipeline("solver", "solver_f64", "dgeqrf_panel_32");
        const pTw = await getPipeline("solver", "solver_f64", "dqr_apply_tw");

        for (let j = 0; j < N; j += blockSz) {
          const nb = Math.min(blockSz, N - j);
          const rows = M - j;
          const uP = this._packF64Solver({ p0: M, p1: j, p2: nb, p3: ldA });
          cleanup.push(uP);
          {
            const bg = device.createBindGroup({
              layout: pPanel.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uP } },
                { binding: 1, resource: { buffer: A } },
                { binding: 2, resource: { buffer: VPanel } },
                { binding: 3, resource: { buffer: TMat } },
                { binding: 4, resource: { buffer: tauOut } },
              ],
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(pPanel); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
          }
          const rem = N - j - nb;
          if (rem > 0) {
            const trailOff = j * ldA + (j + nb);
            const uTw = this._packF64Solver({ p0: rows, p1: nb, p2: rem, p3: ldA, p4: trailOff });
            cleanup.push(uTw);
            {
              const bg = device.createBindGroup({
                layout: pTw.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uTw } },
                  { binding: 1, resource: { buffer: A } },
                  { binding: 2, resource: { buffer: VPanel } },
                  { binding: 3, resource: { buffer: TMat } },
                  { binding: 4, resource: { buffer: WPanel } },
                ],
              });
              const pass = encoder.beginComputePass();
              pass.setPipeline(pTw); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(rem / 64)); pass.end();
            }
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows, cols: rem, src: A, dst: trail, ldSrc: ldA, offSrc: trailOff, ldDst: rem, offDst: 0,
            }));
            if (rows * rem * nb <= 16384) {
              cleanup.push(await wg.blas.encodeDgemmExact(encoder, {
                M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: trail, alpha: -1.0, beta: 1.0,
              }));
            } else {
              cleanup.push(await wg.blas.encodeDgemmOzaki(encoder, {
                M: rows, N: rem, K: nb, A: VPanel, B: WPanel, C: trail, alpha: -1.0, beta: 1.0, backend,
              }));
            }
            cleanup.push(await this.encodeDsubmatrixCopy(encoder, {
              rows, cols: rem, src: trail, dst: A, ldSrc: rem, offSrc: 0, ldDst: ldA, offDst: trailOff,
            }));
          }
        }
        return makeCompositeHandle(cleanup);
      },

      /** Turnkey IEEE-754 `f64` SPD linear solver `A * X = B` via Blocked `f64` Cholesky + triangular solves! */
      async solveCholeskyF64({ N, A, B, X, nrhs = 1, backend }) {
        const cleanup = [];
        const AWork = allocScratch(cleanup, Math.max(16, N * N * 8));
        const infoBuf = allocScratch(cleanup, 16);
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveCholeskyF64" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 8);
          enc.copyBufferToBuffer(B, 0, X, 0, N * nrhs * 8);
          cleanup.push(await this.encodeBlockedDpotrf(enc, { N, A: AWork, info: infoBuf, backend }));
          cleanup.push(await this.encodeDtrsmSolveRhs(enc, { N, nrhs, T: AWork, X, upper: false, trans: false, unitDiag: false }));
          cleanup.push(await this.encodeDtrsmSolveRhs(enc, { N, nrhs, T: AWork, X, upper: false, trans: true, unitDiag: false }));
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          device.queue.submit([enc.finish()]);
          await rdInfo.mapAsync(GPUMapMode.READ);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          rdInfo.unmap();
          return { info };
        } finally {
          for (const h of cleanup) h?.destroy?.();
          rdInfo.destroy();
        }
      },

      /** Turnkey IEEE-754 `f64` general linear solver `A * X = B` via Blocked `f64` LU + partial pivoting (1 GPU submit!). */
      async solveLuF64({ N, A, B, X, nrhs = 1, backend }) {
        const cleanup = [];
        const AWork = allocScratch(cleanup, Math.max(16, N * N * 8));
        const ipivBuf = allocScratch(cleanup, Math.max(16, N * 4));
        const infoBuf = allocScratch(cleanup, 16);
        const rdInfo = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveLuF64" });
          enc.copyBufferToBuffer(A, 0, AWork, 0, N * N * 8);
          enc.copyBufferToBuffer(B, 0, X, 0, N * nrhs * 8);
          cleanup.push(await this.encodeBlockedDgetrf(enc, { N, A: AWork, ipiv: ipivBuf, info: infoBuf, backend }));
          cleanup.push(await this.encodeDlaswpRhs(enc, { N, nrhs, ipiv: ipivBuf, B: X, ldB: nrhs }));
          cleanup.push(await this.encodeDtrsmSolveRhs(enc, { N, nrhs, T: AWork, X, upper: false, trans: false, unitDiag: true }));
          cleanup.push(await this.encodeDtrsmSolveRhs(enc, { N, nrhs, T: AWork, X, upper: true, trans: false, unitDiag: false }));
          enc.copyBufferToBuffer(infoBuf, 0, rdInfo, 0, 16);
          device.queue.submit([enc.finish()]);
          await rdInfo.mapAsync(GPUMapMode.READ);
          const info = new Uint32Array(rdInfo.getMappedRange().slice(0))[0];
          rdInfo.unmap();
          return { info };
        } finally {
          for (const h of cleanup) h?.destroy?.();
          rdInfo.destroy();
        }
      },
    },

    /** Encode wgSPARSE high-throughput sparse routines onto a `GPUCommandEncoder`. */
    sparse: {
      csrToSell32,
      analyzeLevelSets,

      async encodeSpmvCsr(encoder, { rows, rowPtr, colIdx, vals, x, y, alpha = 1.0, beta = 0.0, mode = "scalar" }) {
        if (mode !== "scalar" && mode !== "vec8") {
          throw new RangeError(`encodeSpmvCsr: mode must be "scalar" or "vec8" (got "${mode}")`);
        }
        const ep = mode === "vec8" ? "spmv_csr_vec8" : "spmv_csr_scalar";
        const pipe = await getPipeline("sparse", "spmv_csr", ep);
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, beta, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(mode === "vec8" ? Math.ceil(rows / 32) : Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

      async encodeSpmvSell(encoder, { rows, numSlices, sliceOff, colIdx, vals, x, y, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmv_sell");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, numSlices, true);
        dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: sliceOff } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

      async encodeSpmvBsr3x3(encoder, { blockRows, rowPtr, colIdx, vals, x, y, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmv_bsr3x3");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, blockRows, true); dv.setFloat32(4, alpha, true); dv.setFloat32(8, beta, true); dv.setUint32(12, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: y } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(blockRows / 256)));
        pass.end();
        return u;
      },

      async encodeSpmmCsr(encoder, { rows, N, rowPtr, colIdx, vals, B, C, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("sparse", "spmm_csr");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, N, true); dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
            { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: C } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(rows / 8), Math.ceil(N / 32));
        pass.end();
        return u;
      },

      async encodeSddmmCsr(encoder, { rows, K, rowPtr, colIdx, A, B, CVals, alpha = 1.0, beta = 0.0 }) {
        if (!Number.isInteger(K) || K <= 0 || (K & 3) !== 0) {
          throw new RangeError(`encodeSddmmCsr: K must be a positive multiple of 4 (got ${K})`);
        }
        const pipe = await getPipeline("sparse", "sddmm_csr");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, K >>> 2, true); dv.setFloat32(8, alpha, true); dv.setFloat32(12, beta, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: A } },
            { binding: 4, resource: { buffer: B } }, { binding: 5, resource: { buffer: CVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(16384, Math.ceil(rows / 256)));
        pass.end();
        return u;
      },

      async encodeGtsvBatched64(encoder, { m, batch, dl, d, du, rhs, x, info }) {
        if (!Number.isInteger(m) || m < 2 || m > 64) {
          throw new RangeError(`encodeGtsvBatched64: m must be in 2..64 (got ${m})`);
        }
        const pipe = await getPipeline("sparse", "gtsv_batched_64", info ? "gtsv_batched_64_checked" : "main");
        const u = makeUniform(new Uint32Array([m, batch, 0, 0]));
        const entries = [
          { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: dl } },
          { binding: 2, resource: { buffer: d } }, { binding: 3, resource: { buffer: du } },
          { binding: 4, resource: { buffer: rhs } }, { binding: 5, resource: { buffer: x } },
        ];
        if (info) entries.push({ binding: 6, resource: { buffer: info } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(batch / 32));
        pass.end();
        return u;
      },

      async encodeCsrColorStep(encoder, { rows, roundColor, seed = 0x9e3779b9, rowPtr, colIdx, colorIn, colorOut }) {
        const pipe = await getPipeline("sparse", "csrcolor_jp");
        const u = makeUniform(new Uint32Array([rows, roundColor >>> 0, seed >>> 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: colorIn } },
            { binding: 4, resource: { buffer: colorOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(rows / 256));
        pass.end();
        return u;
      },

      async encodeSpsvLevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, vals, rhs, x, upper = false }) {
        const pipe = await getPipeline("sparse", "spsv_levelset", upper ? "spsv_upper" : "spsv_lower");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: vals } }, { binding: 5, resource: { buffer: rhs } },
            { binding: 6, resource: { buffer: x } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      async encodeIc0LevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, AVals, LVals }) {
        const pipe = await getPipeline("sparse", "ic0_levelset", "ic0_level_step");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: AVals } }, { binding: 5, resource: { buffer: LVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      async encodeTransposeLToU(encoder, { nnz, l2uMap, LIn, UOut }) {
        const pipe = await getPipeline("sparse", "ic0_levelset", "transpose_l_to_u");
        const u = makeUniform(new Uint32Array([nnz, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: l2uMap } },
            { binding: 2, resource: { buffer: LIn } }, { binding: 3, resource: { buffer: UOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(nnz / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey GPU Jacobi-Preconditioned Conjugate Gradient solver for SPD CSR matrices A*x = b.
       * Uses auto-canary df64 inner products (Dekker fallback on unfused-FMA devices), periodic
       * residual replacement (`r = b - A*x` every `refreshEvery` iterations), and ALWAYS computes
       * a fresh SpMV true residual `||b - A*x||_2 / ||b||_2` on exit!
       */
      async solvePcgJacobi({ rows, rowPtr, colIdx, vals, b, invDiag, x, maxIters = 120, refreshEvery = 40, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const [pipeSpmv, pInit, pRedIni, pPap, pRedPap, pUpdXr, pRedRz, pUpdP, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "pcg_ops", "pcg_init"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_init"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_update_xr_dot"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_rz_beta"),
          getPipeline("sparse", "pcg_ops", "pcg_update_p"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufZ = device.createBuffer({ size: rows * 4, usage: S });
        const bufP = device.createBuffer({ size: rows * 4, usage: S });
        const bufAp = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 48, usage: S | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 48, usage: CD | GPUBufferUsage.MAP_READ });
        const rdNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const abPcg = new ArrayBuffer(16), dvP = new DataView(abPcg);
        dvP.setUint32(0, rows, true); dvP.setUint32(4, wgRed, true);
        dvP.setFloat32(8, 0.0, true); dvP.setUint32(12, effectiveFma ? 1 : 0, true);
        const uPcg = makeUniform(new Uint8Array(abPcg));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true); // r = -1*A*x + 1*r (= b - A*x)
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpmv = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } },   { binding: 5, resource: { buffer: bufAp } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } },      { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgInit = device.createBindGroup({ layout: pInit.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 6, resource: { buffer: invDiag } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedIni = device.createBindGroup({ layout: pRedIni.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgPap = device.createBindGroup({ layout: pPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedPap = device.createBindGroup({ layout: pRedPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufAp } },
          { binding: 6, resource: { buffer: invDiag } }, { binding: 7, resource: { buffer: bufPart } },
          { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgRedRz = device.createBindGroup({ layout: pRedRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solvePcgJacobi" });
          // Compute ||b||_2^2 in df64
          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          // Initial true residual r = b - A*x
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pInit); pass.setBindGroup(0, bgInit); pass.dispatchWorkgroups(wgRed); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass();
            pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpmv); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pPap); pass.setBindGroup(0, bgPap); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pRedPap); pass.setBindGroup(0, bgRedPap); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pRedRz); pass.setBindGroup(0, bgRedRz); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass();
            pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();

            // Periodic true residual replacement (eliminates recursive residual drift!)
            if (refreshEvery > 0 && (it + 1) < maxIters && ((it + 1) % refreshEvery) === 0) {
              enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
              pass = enc.beginComputePass();
              pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
              pass = enc.beginComputePass();
              pass.setPipeline(pInit); pass.setBindGroup(0, bgInit); pass.dispatchWorkgroups(wgRed); pass.end();
              pass = enc.beginComputePass();
              pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();
            }
          }

          // Snapshot recursive state before final true residual SpMV
          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 48);

          // Mandatory fresh SpMV true residual r_true = b - A*x -> df64 norm!
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([
            rdState.mapAsync(GPUMapMode.READ),
            rdBNrm.mapAsync(GPUMapMode.READ),
            rdNrm.mapAsync(GPUMapMode.READ),
          ]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          const trueRelRes = Math.sqrt(Math.max(rTrue2, 0)) / denom;
          const recursiveRelRes = Math.sqrt(Math.max(st[6] + st[7], 0)) / denom;
          return { iterations: maxIters, trueRelRes, recursiveRelRes, bNorm };
        } finally {
          [bufR, bufZ, bufP, bufAp, bufPart, bufState, bufNrm, rdState, rdNrm, rdBNrm, uPcg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },

      /** Deadlock-free topological level-set ILU(0) factorization step for general non-symmetric CSR. */
      async encodeIlu0LevelStep(encoder, { levelStart, levelCount, levelRows, rowPtr, colIdx, diagPos, AVals, LUVals }) {
        const pipe = await getPipeline("sparse", "sparse_extended", "ilu0_level_step");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 4, resource: { buffer: diagPos } }, { binding: 5, resource: { buffer: AVals } },
            { binding: 8, resource: { buffer: LUVals } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 256));
        pass.end();
        return u;
      },

      /** Multi-RHS level-set sparse triangular solve (`SpSM`): L*X = B or U*X = B (row-major rows x nrhs). */
      async encodeSpsmLevelStep(encoder, { levelStart, levelCount, nrhs, levelRows, rowPtr, colIdx, vals, B, X, upper = false, unitDiag = false }) {
        const pipe = await getPipeline("sparse", "sparse_extended", upper ? "spsm_upper" : "spsm_lower");
        const u = makeUniform(new Uint32Array([levelStart, levelCount, nrhs, unitDiag ? 1 : 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: levelRows } },
            { binding: 2, resource: { buffer: rowPtr } }, { binding: 3, resource: { buffer: colIdx } },
            { binding: 5, resource: { buffer: B } }, { binding: 6, resource: { buffer: vals } },
            { binding: 8, resource: { buffer: X } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(levelCount / 8), Math.ceil(nrhs / 32));
        pass.end();
        return u;
      },

      /** Sorted COO row indices -> CSR `rowPtr[0..rows]` (race-free lower-bound binary search). */
      async encodeCooToCsrPtr(encoder, { rows, nnz, sortedCooRows, rowPtrOut }) {
        const pipe = await getPipeline("sparse", "sparse_extended", "coo_to_csr_ptr");
        const u = makeUniform(new Uint32Array([rows, nnz, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: sortedCooRows } },
            { binding: 7, resource: { buffer: rowPtrOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((rows + 1) / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey CSR x CSR Sparse Matrix-Matrix Multiply (SpGEMM): returns `{ rowPtrC, colIdxC, valsC, nnzC }`.
       * Fast 2-pass register path for <= 64 distinct output columns per row; automatically falls back to
       * 100% GPU Expand-Sort-Compress (ESC) for arbitrary-width output rows (no 64-column truncation!).
       */
      async spgemmCsr({ rowsA, rowPtrA, colIdxA, valsA, rowPtrB, colIdxB, valsB }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const rowPtrC = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
        if (rowsA === 0) {
          const colIdxC = device.createBuffer({ size: 16, usage: S });
          const valsC = device.createBuffer({ size: 16, usage: S });
          return { rowPtrC, colIdxC, valsC, nnzC: 0 };
        }
        const pCnt = await getPipeline("sparse", "sparse_extended", "spgemm_count");
        const pFill = await getPipeline("sparse", "sparse_extended", "spgemm_fill");
        const countsBuf = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
        const overflow = device.createBuffer({ size: 16, usage: S });
        const rdLast = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const uCnt = makeUniform(new Uint32Array([rowsA, 0, 0, 0]));
        const temps = [countsBuf, overflow, rdLast, uCnt];
        try {
          const enc1 = device.createCommandEncoder({ label: "wgnum:spgemm_symbolic" });
          if (typeof enc1.clearBuffer === "function") {
            enc1.clearBuffer(countsBuf, 0, (rowsA + 1) * 4);
            enc1.clearBuffer(overflow, 0, 16);
          }
          const bgCnt = device.createBindGroup({
            layout: pCnt.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uCnt } }, { binding: 1, resource: { buffer: rowPtrA } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 4, resource: { buffer: colIdxB } }, { binding: 7, resource: { buffer: countsBuf } },
              { binding: 9, resource: { buffer: overflow } },
            ],
          });
          const pass1 = enc1.beginComputePass();
          pass1.setPipeline(pCnt); pass1.setBindGroup(0, bgCnt); pass1.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass1.end();
          temps.push(await wg.core.encodeExclusiveScan(enc1, { n: rowsA + 1, input: countsBuf, output: rowPtrC }));
          enc1.copyBufferToBuffer(rowPtrC, rowsA * 4, rdLast, 0, 4);
          enc1.copyBufferToBuffer(overflow, 0, rdLast, 4, 4);
          device.queue.submit([enc1.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const [nnzFast, overflowRow] = new Uint32Array(rdLast.getMappedRange().slice(0));
          rdLast.unmap();

          if (overflowRow === 0) {
            // Fast path: every row has <= 64 distinct output columns
            const colIdxC = device.createBuffer({ size: Math.max(16, nnzFast * 4), usage: S });
            const valsC = device.createBuffer({ size: Math.max(16, nnzFast * 4), usage: S });
            if (nnzFast === 0) return { rowPtrC, colIdxC, valsC, nnzC: 0 };

            const ptrStride = rowsA + 1;
            const packedPtr = device.createBuffer({ size: Math.max(16, 2 * ptrStride * 4), usage: S });
            const uFill = makeUniform(new Uint32Array([rowsA, 0, ptrStride, 0]));
            temps.push(packedPtr, uFill);

            const enc2 = device.createCommandEncoder({ label: "wgnum:spgemm_numeric" });
            enc2.copyBufferToBuffer(rowPtrA, 0, packedPtr, 0, ptrStride * 4);
            enc2.copyBufferToBuffer(rowPtrC, 0, packedPtr, ptrStride * 4, ptrStride * 4);
            const bgFill = device.createBindGroup({
              layout: pFill.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uFill } }, { binding: 1, resource: { buffer: packedPtr } },
                { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
                { binding: 4, resource: { buffer: colIdxB } }, { binding: 5, resource: { buffer: valsA } },
                { binding: 6, resource: { buffer: valsB } }, { binding: 7, resource: { buffer: colIdxC } },
                { binding: 8, resource: { buffer: valsC } },
              ],
            });
            const pass2 = enc2.beginComputePass();
            pass2.setPipeline(pFill); pass2.setBindGroup(0, bgFill); pass2.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass2.end();
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { rowPtrC, colIdxC, valsC, nnzC: nnzFast };
          }

          // Unlimited GPU Expand-Sort-Compress (ESC) path for rows with > 64 distinct output columns!
          const [pEscCnt, pEscExp, pEscPrep, pEscGather, pEscMark, pEscComp] = await Promise.all([
            getPipeline("sparse", "sparse_extended", "spgemm_esc_count_prods"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_expand"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_prep_col"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_gather_row"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_mark"),
            getPipeline("sparse", "sparse_extended", "spgemm_esc_compress"),
          ]);

          const prodCounts = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
          const prodOff = device.createBuffer({ size: Math.max(16, (rowsA + 1) * 4), usage: S });
          temps.push(prodCounts, prodOff);

          // ESC Stage 1: count expanded products per row & exclusive scan -> totalProds
          const encE1 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_count" });
          if (typeof encE1.clearBuffer === "function") encE1.clearBuffer(prodCounts, 0, (rowsA + 1) * 4);
          const bgE1 = device.createBindGroup({
            layout: pEscCnt.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uCnt } }, { binding: 1, resource: { buffer: rowPtrA } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 7, resource: { buffer: prodCounts } },
            ],
          });
          let pass = encE1.beginComputePass();
          pass.setPipeline(pEscCnt); pass.setBindGroup(0, bgE1); pass.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass.end();
          temps.push(await wg.core.encodeExclusiveScan(encE1, { n: rowsA + 1, input: prodCounts, output: prodOff }));
          encE1.copyBufferToBuffer(prodOff, rowsA * 4, rdLast, 0, 4);
          device.queue.submit([encE1.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const totalProds = new Uint32Array(rdLast.getMappedRange().slice(0))[0];
          rdLast.unmap();

          if (totalProds === 0) {
            const colIdxC = device.createBuffer({ size: 16, usage: S });
            const valsC = device.createBuffer({ size: 16, usage: S });
            const encZ = device.createCommandEncoder({ label: "wgnum:spgemm_esc_zero" });
            if (typeof encZ.clearBuffer === "function") encZ.clearBuffer(rowPtrC, 0, (rowsA + 1) * 4);
            device.queue.submit([encZ.finish()]);
            await device.queue.onSubmittedWorkDone();
            return { rowPtrC, colIdxC, valsC, nnzC: 0 };
          }

          // ESC Stage 2: expand raw (col, row, val), stable 2-key radix sort by (row, col), mark unique runs
          const ptrStride = rowsA + 1;
          const packedPtr = device.createBuffer({ size: Math.max(16, 2 * ptrStride * 4), usage: S });
          const rawColRow = device.createBuffer({ size: Math.max(16, 2 * totalProds * 4), usage: S });
          const rawVal = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortKey = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortIdx = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortKeyTmp = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const sortIdxTmp = device.createBuffer({ size: Math.max(16, totalProds * 4), usage: S });
          const flags = device.createBuffer({ size: Math.max(16, (totalProds + 1) * 4), usage: S });
          const outOff = device.createBuffer({ size: Math.max(16, (totalProds + 1) * 4), usage: S });
          const uExp = makeUniform(new Uint32Array([rowsA, 0, ptrStride, totalProds]));
          const uProds = makeUniform(new Uint32Array([totalProds, 0, 0, 0]));
          temps.push(packedPtr, rawColRow, rawVal, sortKey, sortIdx, sortKeyTmp, sortIdxTmp, flags, outOff, uExp, uProds);

          const wgsP = Math.ceil(totalProds / 256);
          const encE2 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_sort" });
          encE2.copyBufferToBuffer(rowPtrA, 0, packedPtr, 0, ptrStride * 4);
          encE2.copyBufferToBuffer(prodOff, 0, packedPtr, ptrStride * 4, ptrStride * 4);

          const bgExp = device.createBindGroup({
            layout: pEscExp.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uExp } }, { binding: 1, resource: { buffer: packedPtr } },
              { binding: 2, resource: { buffer: colIdxA } }, { binding: 3, resource: { buffer: rowPtrB } },
              { binding: 4, resource: { buffer: colIdxB } }, { binding: 5, resource: { buffer: valsA } },
              { binding: 6, resource: { buffer: valsB } }, { binding: 7, resource: { buffer: rawColRow } },
              { binding: 8, resource: { buffer: rawVal } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscExp); pass.setBindGroup(0, bgExp); pass.dispatchWorkgroups(Math.ceil(rowsA / 256)); pass.end();

          // Sort Pass 1 (stable): key = raw_col, val = 0..totalProds-1
          encE2.copyBufferToBuffer(rawColRow, 0, sortKey, 0, totalProds * 4);
          const bgPrep = device.createBindGroup({
            layout: pEscPrep.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: uProds } }, { binding: 7, resource: { buffer: sortIdx } }],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscPrep); pass.setBindGroup(0, bgPrep); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeRadixSortKV(encE2, {
            n: totalProds, keysIn: sortKey, valsIn: sortIdx, keysTmp: sortKeyTmp, valsTmp: sortIdxTmp, bits: 32,
          }));

          // Sort Pass 2 (stable): key = raw_row[sortIdx[i]], val = sortIdx[i] -> globally sorted by (row, col)!
          const bgGather = device.createBindGroup({
            layout: pEscGather.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uProds } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 7, resource: { buffer: sortKey } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscGather); pass.setBindGroup(0, bgGather); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeRadixSortKV(encE2, {
            n: totalProds, keysIn: sortKey, valsIn: sortIdx, keysTmp: sortKeyTmp, valsTmp: sortIdxTmp, bits: 32,
          }));

          // Mark unique (row, col) starts & scan -> nnzC
          if (typeof encE2.clearBuffer === "function") encE2.clearBuffer(flags, 0, (totalProds + 1) * 4);
          const bgMark = device.createBindGroup({
            layout: pEscMark.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uProds } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 7, resource: { buffer: flags } },
            ],
          });
          pass = encE2.beginComputePass();
          pass.setPipeline(pEscMark); pass.setBindGroup(0, bgMark); pass.dispatchWorkgroups(wgsP); pass.end();
          temps.push(await wg.core.encodeExclusiveScan(encE2, { n: totalProds + 1, input: flags, output: outOff }));
          encE2.copyBufferToBuffer(outOff, totalProds * 4, rdLast, 0, 4);
          device.queue.submit([encE2.finish()]);

          await rdLast.mapAsync(GPUMapMode.READ);
          const nnzC = new Uint32Array(rdLast.getMappedRange().slice(0))[0];
          rdLast.unmap();

          // ESC Stage 3: compress duplicate (row, col) runs & build CSR rowPtrC
          const colIdxC = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const valsC = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const outColRow = device.createBuffer({ size: Math.max(16, 2 * nnzC * 4), usage: S });
          const outRows = device.createBuffer({ size: Math.max(16, nnzC * 4), usage: S });
          const uComp = makeUniform(new Uint32Array([totalProds, nnzC, 0, 0]));
          temps.push(outColRow, outRows, uComp);

          const encE3 = device.createCommandEncoder({ label: "wgnum:spgemm_esc_compress" });
          const bgComp = device.createBindGroup({
            layout: pEscComp.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uComp } }, { binding: 1, resource: { buffer: rawColRow } },
              { binding: 2, resource: { buffer: sortIdx } }, { binding: 3, resource: { buffer: flags } },
              { binding: 4, resource: { buffer: outOff } }, { binding: 5, resource: { buffer: rawVal } },
              { binding: 7, resource: { buffer: outColRow } }, { binding: 8, resource: { buffer: valsC } },
            ],
          });
          pass = encE3.beginComputePass();
          pass.setPipeline(pEscComp); pass.setBindGroup(0, bgComp); pass.dispatchWorkgroups(wgsP); pass.end();
          encE3.copyBufferToBuffer(outColRow, 0, colIdxC, 0, nnzC * 4);
          encE3.copyBufferToBuffer(outColRow, nnzC * 4, outRows, 0, nnzC * 4);
          temps.push(await this.encodeCooToCsrPtr(encE3, { rows: rowsA, nnz: nnzC, sortedCooRows: outRows, rowPtrOut: rowPtrC }));
          device.queue.submit([encE3.finish()]);
          await device.queue.onSubmittedWorkDone();
          return { rowPtrC, colIdxC, valsC, nnzC };
        } finally {
          for (const t of temps) t?.destroy?.();
        }
      },

      /**
       * Turnkey GPU BiCGSTAB solver for general NON-SYMMETRIC CSR systems A * x = b.
       * Uses exact df64 inner products (Dekker fallback on unfused-FMA devices) and
       * ALWAYS computes a fresh SpMV true residual `||b - A*x||_2 / ||b||_2` on exit!
       */
      async solveBiCGSTAB({ rows, rowPtr, colIdx, vals, b, x, maxIters = 120, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const [pipeSpmv, pDotR0R, pRedRho, pUpdP, pDotR0V, pRedAlp, pCompS, pDotTsTt, pRedOmg, pUpdXr, pRedRn, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_r0r"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_rho_beta"),
          getPipeline("sparse", "bicgstab_ops", "bicg_update_p"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_r0v"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_alpha"),
          getPipeline("sparse", "bicgstab_ops", "bicg_compute_s"),
          getPipeline("sparse", "bicgstab_ops", "bicg_dot_ts_tt"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_omega"),
          getPipeline("sparse", "bicgstab_ops", "bicg_update_xr_norm"),
          getPipeline("sparse", "bicgstab_ops", "bicg_reduce_rnorm"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufR0 = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufP = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufV = device.createBuffer({ size: rows * 4, usage: S | CD });
        const bufS = device.createBuffer({ size: rows * 4, usage: S });
        const bufT = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 64, usage: S | CD | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 64, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdRNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const initState = new Float32Array(16);
        initState[0] = 1.0; initState[4] = 1.0; initState[6] = 1.0;
        device.queue.writeBuffer(bufState, 0, initState);

        const abB = new ArrayBuffer(16), dvB = new DataView(abB);
        dvB.setUint32(0, rows, true); dvB.setUint32(4, wgRed, true);
        dvB.setFloat32(8, 0.0, true); dvB.setUint32(12, effectiveFma ? 1 : 0, true);
        const uBicg = makeUniform(new Uint8Array(abB));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true);
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpV = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } },
        ]});
        const bgSpT = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufS } }, { binding: 5, resource: { buffer: bufT } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgDotR0R = device.createBindGroup({ layout: pDotR0R.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufR0 } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedRho = device.createBindGroup({ layout: pRedRho.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufV } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgDotR0V = device.createBindGroup({ layout: pDotR0V.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 3, resource: { buffer: bufR0 } },
          { binding: 5, resource: { buffer: bufV } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedAlp = device.createBindGroup({ layout: pRedAlp.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgCompS = device.createBindGroup({ layout: pCompS.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 5, resource: { buffer: bufV } }, { binding: 6, resource: { buffer: bufS } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgDotTsTt = device.createBindGroup({ layout: pDotTsTt.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 6, resource: { buffer: bufS } },
          { binding: 7, resource: { buffer: bufT } }, { binding: 8, resource: { buffer: bufPart } },
        ]});
        const bgRedOmg = device.createBindGroup({ layout: pRedOmg.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 6, resource: { buffer: bufS } }, { binding: 7, resource: { buffer: bufT } },
          { binding: 8, resource: { buffer: bufPart } }, { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgRedRn = device.createBindGroup({ layout: pRedRn.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uBicg } }, { binding: 8, resource: { buffer: bufPart } },
          { binding: 9, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solveBiCGSTAB" });
          if (typeof enc.clearBuffer === "function") {
            enc.clearBuffer(bufP, 0, rows * 4);
            enc.clearBuffer(bufV, 0, rows * 4);
          }
          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass();
          pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          enc.copyBufferToBuffer(bufR, 0, bufR0, 0, rows * 4);

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass(); pass.setPipeline(pDotR0R); pass.setBindGroup(0, bgDotR0R); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRho); pass.setBindGroup(0, bgRedRho); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpV); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pDotR0V); pass.setBindGroup(0, bgDotR0V); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedAlp); pass.setBindGroup(0, bgRedAlp); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pCompS); pass.setBindGroup(0, bgCompS); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpT); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pDotTsTt); pass.setBindGroup(0, bgDotTsTt); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedOmg); pass.setBindGroup(0, bgRedOmg); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRn); pass.setBindGroup(0, bgRedRn); pass.dispatchWorkgroups(1); pass.end();
          }

          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 64);
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdRNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([rdState.mapAsync(GPUMapMode.READ), rdBNrm.mapAsync(GPUMapMode.READ), rdRNrm.mapAsync(GPUMapMode.READ)]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdRNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdRNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          return {
            iterations: maxIters,
            trueRelRes: Math.sqrt(Math.max(rTrue2, 0)) / denom,
            recursiveRelRes: Math.sqrt(Math.max(st[10] + st[11], 0)) / denom,
            bNorm,
          };
        } finally {
          [bufR, bufR0, bufP, bufV, bufS, bufT, bufPart, bufState, bufNrm, rdState, rdBNrm, rdRNrm, uBicg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },

      /**
       * Turnkey IC(0)-Preconditioned Conjugate Gradient solver for SPD CSR matrices.
       * Automatically runs deadlock-free topological level-set IC(0) factorization,
       * L -> U transpose, level-set SpSV preconditioning inside PCG, periodic true-residual
       * refresh, and mandatory final true residual verification!
       */
      async solvePcgIc0({ rows, rowPtr, colIdx, vals, lowerRowPtr, lowerColIdx, lowerVals, upperRowPtr, upperColIdx, l2uMap, lowerSchedule, upperSchedule, b, x, maxIters = 60, refreshEvery = 25, useFma }) {
        const effectiveFma = await resolveUseFma(useFma);
        const wgRed = Math.min(256, Math.max(1, Math.ceil(rows / 256)));
        const wgVec = Math.min(16384, Math.ceil(rows / 256));
        const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;

        const nnzLower = l2uMap.size >>> 2;
        const LVals = device.createBuffer({ size: Math.max(16, nnzLower * 4), usage: S | CD | CS });
        const UVals = device.createBuffer({ size: Math.max(16, nnzLower * 4), usage: S | CD | CS });
        const lowerLvlRowsBuf = device.createBuffer({ size: Math.max(16, lowerSchedule.levelRows.byteLength), usage: S | CD });
        const upperLvlRowsBuf = device.createBuffer({ size: Math.max(16, upperSchedule.levelRows.byteLength), usage: S | CD });
        device.queue.writeBuffer(lowerLvlRowsBuf, 0, lowerSchedule.levelRows);
        device.queue.writeBuffer(upperLvlRowsBuf, 0, upperSchedule.levelRows);

        const bufR = device.createBuffer({ size: rows * 4, usage: S | CD | CS });
        const bufY = device.createBuffer({ size: rows * 4, usage: S });
        const bufZ = device.createBuffer({ size: rows * 4, usage: S });
        const bufP = device.createBuffer({ size: rows * 4, usage: S });
        const bufAp = device.createBuffer({ size: rows * 4, usage: S });
        const bufPart = device.createBuffer({ size: wgRed * 16, usage: S });
        const bufState = device.createBuffer({ size: 48, usage: S | CS });
        const bufNrm = device.createBuffer({ size: wgRed * 8, usage: S | CS });
        const rdState = device.createBuffer({ size: 48, usage: CD | GPUBufferUsage.MAP_READ });
        const rdBNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });
        const rdRNrm = device.createBuffer({ size: wgRed * 8, usage: CD | GPUBufferUsage.MAP_READ });

        const [pipeSpmv, pInitZ, pRedIni, pPap, pRedPap, pUpdXr, pDotRz, pRedRz, pUpdP, pNrm] = await Promise.all([
          getPipeline("sparse", "spmv_csr", "spmv_csr_scalar"),
          getPipeline("sparse", "pcg_ops", "pcg_init_from_z"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_init"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_pap"),
          getPipeline("sparse", "pcg_ops", "pcg_update_xr_only"),
          getPipeline("sparse", "pcg_ops", "pcg_dot_rz_rr_only"),
          getPipeline("sparse", "pcg_ops", "pcg_reduce_rz_beta"),
          getPipeline("sparse", "pcg_ops", "pcg_update_p"),
          getPipeline("blas", "level2_gemv_ger", "nrm2_asum_pass1"),
        ]);

        const abPcg = new ArrayBuffer(16), dvP = new DataView(abPcg);
        dvP.setUint32(0, rows, true); dvP.setUint32(4, wgRed, true);
        dvP.setFloat32(8, 0.0, true); dvP.setUint32(12, effectiveFma ? 1 : 0, true);
        const uPcg = makeUniform(new Uint8Array(abPcg));

        const abSp1 = new ArrayBuffer(16), dvS1 = new DataView(abSp1);
        dvS1.setUint32(0, rows, true); dvS1.setFloat32(4, 1.0, true); dvS1.setFloat32(8, 0.0, true);
        const uSpPos = makeUniform(new Uint8Array(abSp1));

        const abSpRes = new ArrayBuffer(16), dvSR = new DataView(abSpRes);
        dvSR.setUint32(0, rows, true); dvSR.setFloat32(4, -1.0, true); dvSR.setFloat32(8, 1.0, true);
        const uSpRes = makeUniform(new Uint8Array(abSpRes));

        const abNrm = new ArrayBuffer(32), dvN = new DataView(abNrm);
        dvN.setUint32(0, rows, true); dvN.setUint32(12, 0, true);
        dvN.setFloat32(24, 0.0, true); dvN.setUint32(28, effectiveFma ? 1 : 0, true);
        const uNrm = makeUniform(new Uint8Array(abNrm));

        const bgSpmv = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpPos } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 5, resource: { buffer: bufAp } },
        ]});
        const bgTrueRes = device.createBindGroup({ layout: pipeSpmv.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uSpRes } }, { binding: 1, resource: { buffer: rowPtr } },
          { binding: 2, resource: { buffer: colIdx } }, { binding: 3, resource: { buffer: vals } },
          { binding: 4, resource: { buffer: x } }, { binding: 5, resource: { buffer: bufR } },
        ]});
        const bgInitZ = device.createBindGroup({ layout: pInitZ.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedIni = device.createBindGroup({ layout: pRedIni.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgPap = device.createBindGroup({ layout: pPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedPap = device.createBindGroup({ layout: pRedPap.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdXr = device.createBindGroup({ layout: pUpdXr.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 1, resource: { buffer: x } },
          { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufP } },
          { binding: 5, resource: { buffer: bufAp } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgDotRz = device.createBindGroup({ layout: pDotRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 2, resource: { buffer: bufR } },
          { binding: 3, resource: { buffer: bufZ } }, { binding: 7, resource: { buffer: bufPart } },
        ]});
        const bgRedRz = device.createBindGroup({ layout: pRedRz.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 7, resource: { buffer: bufPart } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgUpdP = device.createBindGroup({ layout: pUpdP.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uPcg } }, { binding: 3, resource: { buffer: bufZ } },
          { binding: 4, resource: { buffer: bufP } }, { binding: 8, resource: { buffer: bufState } },
        ]});
        const bgNrmB = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: b } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});
        const bgNrmR = device.createBindGroup({ layout: pNrm.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uNrm } }, { binding: 2, resource: { buffer: bufR } }, { binding: 4, resource: { buffer: bufNrm } },
        ]});

        const handles = [];
        const applyIc0Precond = async (enc) => {
          for (let lv = 0; lv < lowerSchedule.numLevels; lv++) {
            const st = lowerSchedule.levelPtr[lv], cnt = lowerSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeSpsvLevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: lowerLvlRowsBuf,
              rowPtr: lowerRowPtr, colIdx: lowerColIdx, vals: LVals, rhs: bufR, x: bufY, upper: false,
            }));
          }
          for (let lv = 0; lv < upperSchedule.numLevels; lv++) {
            const st = upperSchedule.levelPtr[lv], cnt = upperSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeSpsvLevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: upperLvlRowsBuf,
              rowPtr: upperRowPtr, colIdx: upperColIdx, vals: UVals, rhs: bufY, x: bufZ, upper: true,
            }));
          }
        };

        try {
          const enc = device.createCommandEncoder({ label: "wgnum:solvePcgIc0" });
          for (let lv = 0; lv < lowerSchedule.numLevels; lv++) {
            const st = lowerSchedule.levelPtr[lv], cnt = lowerSchedule.levelPtr[lv + 1] - st;
            handles.push(await this.encodeIc0LevelStep(enc, {
              levelStart: st, levelCount: cnt, levelRows: lowerLvlRowsBuf,
              rowPtr: lowerRowPtr, colIdx: lowerColIdx, AVals: lowerVals, LVals,
            }));
          }
          handles.push(await this.encodeTransposeLToU(enc, { nnz: nnzLower, l2uMap, LIn: LVals, UOut: UVals }));

          let pass = enc.beginComputePass();
          pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmB); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdBNrm, 0, wgRed * 8);

          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          await applyIc0Precond(enc);
          pass = enc.beginComputePass(); pass.setPipeline(pInitZ); pass.setBindGroup(0, bgInitZ); pass.dispatchWorkgroups(wgRed); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();

          for (let it = 0; it < maxIters; it++) {
            pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgSpmv); pass.dispatchWorkgroups(wgVec); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pPap); pass.setBindGroup(0, bgPap); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedPap); pass.setBindGroup(0, bgRedPap); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdXr); pass.setBindGroup(0, bgUpdXr); pass.dispatchWorkgroups(wgVec); pass.end();
            await applyIc0Precond(enc);
            pass = enc.beginComputePass(); pass.setPipeline(pDotRz); pass.setBindGroup(0, bgDotRz); pass.dispatchWorkgroups(wgRed); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pRedRz); pass.setBindGroup(0, bgRedRz); pass.dispatchWorkgroups(1); pass.end();
            pass = enc.beginComputePass(); pass.setPipeline(pUpdP); pass.setBindGroup(0, bgUpdP); pass.dispatchWorkgroups(wgVec); pass.end();

            if (refreshEvery > 0 && (it + 1) < maxIters && ((it + 1) % refreshEvery) === 0) {
              enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
              pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
              await applyIc0Precond(enc);
              pass = enc.beginComputePass(); pass.setPipeline(pInitZ); pass.setBindGroup(0, bgInitZ); pass.dispatchWorkgroups(wgRed); pass.end();
              pass = enc.beginComputePass(); pass.setPipeline(pRedIni); pass.setBindGroup(0, bgRedIni); pass.dispatchWorkgroups(1); pass.end();
            }
          }

          enc.copyBufferToBuffer(bufState, 0, rdState, 0, 48);
          enc.copyBufferToBuffer(b, 0, bufR, 0, rows * 4);
          pass = enc.beginComputePass(); pass.setPipeline(pipeSpmv); pass.setBindGroup(0, bgTrueRes); pass.dispatchWorkgroups(wgVec); pass.end();
          pass = enc.beginComputePass(); pass.setPipeline(pNrm); pass.setBindGroup(0, bgNrmR); pass.dispatchWorkgroups(wgRed); pass.end();
          enc.copyBufferToBuffer(bufNrm, 0, rdRNrm, 0, wgRed * 8);

          device.queue.submit([enc.finish()]);
          await Promise.all([rdState.mapAsync(GPUMapMode.READ), rdBNrm.mapAsync(GPUMapMode.READ), rdRNrm.mapAsync(GPUMapMode.READ)]);
          const st = new Float32Array(rdState.getMappedRange().slice(0));
          const bPart = new Float32Array(rdBNrm.getMappedRange().slice(0));
          const rPart = new Float32Array(rdRNrm.getMappedRange().slice(0));
          rdState.unmap(); rdBNrm.unmap(); rdRNrm.unmap();

          let bNorm2 = 0, rTrue2 = 0;
          for (let i = 0; i < wgRed; i++) {
            bNorm2 += bPart[2 * i] + bPart[2 * i + 1];
            rTrue2 += rPart[2 * i] + rPart[2 * i + 1];
          }
          const bNorm = Math.sqrt(Math.max(bNorm2, 0));
          const denom = Math.max(bNorm, 1e-30);
          return {
            iterations: maxIters,
            trueRelRes: Math.sqrt(Math.max(rTrue2, 0)) / denom,
            recursiveRelRes: Math.sqrt(Math.max(st[6] + st[7], 0)) / denom,
            bNorm,
          };
        } finally {
          for (const h of handles) h?.destroy?.();
          [LVals, UVals, lowerLvlRowsBuf, upperLvlRowsBuf, bufR, bufY, bufZ, bufP, bufAp, bufPart, bufState, bufNrm, rdState, rdBNrm, rdRNrm, uPcg, uSpPos, uSpRes, uNrm].forEach((buf) => buf.destroy());
        }
      },
    },

    /** Encode wgFFT (cuFFT pillar: 1D C2C, R2C/C2R, 2D C2C & Transpose, 14-digit df64 1D FFT). */
    fft: {
      buildDf64FftTwiddles,

      /** Half-precision 1D C2C FFT (`vec2<f16>` buffers, `n = 2..2048` power of 2, requires `shader-f16`). */
      async encodeFft1dC2CF16(encoder, { n, batch = 1, input, output, inverse = false }) {
        assertF16("encodeFft1dC2CF16");
        if (!isPow2(n) || n < 2 || n > 2048) {
          throw new RangeError(`encodeFft1dC2CF16: n must be a power of 2 in 2..2048 (got ${n})`);
        }
        if (!Number.isInteger(batch) || batch <= 0) {
          throw new RangeError(`encodeFft1dC2CF16: batch must be positive (got ${batch})`);
        }
        assertMinBufSize("encodeFft1dC2CF16", "input", input, batch * n * 4);
        assertMinBufSize("encodeFft1dC2CF16", "output", output, batch * n * 4);
        const log2n = Math.round(Math.log2(n));
        const pipe = await getPipeline("fft", "fft_1d_c2c_f16", "fft_1d_f16_smem");
        const u = makeUniform(new Uint32Array([n, log2n, batch, inverse ? 1 : 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, batch);
        pass.end();
        return u;
      },

      async encodeFft1dC2C(encoder, { n, batch, input, output, inverse = false, scale }) {
        if (!isPow2(n) || n < 64 || n > 2048) {
          throw new RangeError(`encodeFft1dC2C: n must be a power of 2 in 64..2048 (got ${n})`);
        }
        // The 4096 x 1024 four-step case needs 65,536 row transforms.
        // Pack 16 transforms per workgroup for n === 64, and fold any larger batch across 2D workgroups.
        const maxWgs = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
        if (n === 64 && batch > maxWgs) {
          return this.encodeFft1d64Multi(encoder, { batch, input, output, inverse, scale });
        }
        const log2n = Math.round(Math.log2(n));
        const ep = n === 1024 ? "fft_1d_1024_r4" : "fft_1d_smem";
        const pipe = await getPipeline("fft", "fft_1d_c2c", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2n, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, batch);
        pass.end();
        return u;
      },

      async encodeFft1d64Multi(encoder, { batch, input, output, inverse = false, scale }) {
        const pipe = await getPipeline("fft", "fft_1d_c2c", "fft_1d_64_multi");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, 64, true); dv.setUint32(4, 6, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / 64 : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, Math.ceil(batch / 16));
        pass.end();
        return u;
      },

      async encodeFft1dR2C(encoder, { n, batch, input, output, scale = 1.0 }) {
        if (!isPow2(n) || n < 128 || n > 4096) {
          throw new RangeError(`encodeFft1dR2C: n must be a power of 2 in 128..4096 (got ${n})`);
        }
        const log2m = Math.round(Math.log2(n >>> 1));
        const pipe = await getPipeline("fft", "fft_1d_r2c_c2r", "fft_r2c_1d");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, scale, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, batch);
        pass.end();
        return u;
      },

      async encodeFft1dC2R(encoder, { n, batch, input, output, scale }) {
        if (!isPow2(n) || n < 128 || n > 4096) {
          throw new RangeError(`encodeFft1dC2R: n must be a power of 2 in 128..4096 (got ${n})`);
        }
        const m = n >>> 1;
        const log2m = Math.round(Math.log2(m));
        const pipe = await getPipeline("fft", "fft_1d_r2c_c2r", "fft_c2r_1d");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, scale ?? (1.0 / m), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, batch);
        pass.end();
        return u;
      },

      async encodeTranspose2d(encoder, { H, W, batch = 1, input, output, twiddleDir = 0 }) {
        const ep = twiddleDir !== 0 ? "transpose_twiddle_c2c" : "transpose_c2c";
        const pipe = await getPipeline("fft", "fft_2d_c2c", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        const cols = Math.ceil(W / 32), rows = Math.ceil(H / 32);
        const limit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
        const flatten = cols > limit || rows > limit || batch > limit;
        dv.setUint32(0, H, true); dv.setUint32(4, W, true); dv.setUint32(8, batch, true); dv.setUint32(12, flatten ? 1 : 0, true);
        dv.setFloat32(16, twiddleDir, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        if (flatten) dispatchLinear(pass, cols * rows * batch);
        else pass.dispatchWorkgroups(cols, rows, batch);
        pass.end();
        return u;
      },

      /** Full 2D Complex-to-Complex FFT (row 1D FFT -> transpose -> col 1D FFT -> transpose). Supports input === output; scratch must be distinct. */
      async encodeFft2dC2C(encoder, { H, W, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 64 || W > 2048) {
          throw new RangeError(`encodeFft2dC2C: H and W must be powers of 2 in 64..2048 (got ${H}x${W})`);
        }
        if (scratch === input || scratch === output) {
          throw new RangeError("encodeFft2dC2C: scratch buffer must be distinct from input and output");
        }
        const sRow = inverse ? 1.0 / W : 1.0;
        const sCol = scale ?? (inverse ? 1.0 / H : 1.0);
        const u1 = await this.encodeFft1dC2C(encoder, { n: W, batch: batch * H, input, output: scratch, inverse, scale: sRow });
        const u2 = await this.encodeTranspose2d(encoder, { H, W, batch, input: scratch, output });
        const u3 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * W, input: output, output: scratch, inverse, scale: sCol });
        const u4 = await this.encodeTranspose2d(encoder, { H: W, W: H, batch, input: scratch, output });
        return makeCompositeHandle([u1, u2, u3, u4]);
      },

      async encodeFft1dDf64(encoder, { n, batch, input, twiddles, output, inverse = false, scale, useFma }) {
        if (!isPow2(n) || n < 64 || n > 1024) {
          throw new RangeError(`encodeFft1dDf64: n must be a power of 2 in 64..1024 (got ${n})`);
        }
        const effectiveFma = await resolveUseFma(useFma);
        const log2n = Math.round(Math.log2(n));
        const pipe = await getPipeline("fft", "fft_1d_df64", "main");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, log2n, true); dv.setUint32(8, batch, true);
        dv.setUint32(12, effectiveFma ? 1 : 0, true);
        dv.setFloat32(16, 0.0, true); dv.setFloat32(20, 1.0, true);
        dv.setFloat32(24, inverse ? -1.0 : 1.0, true);
        dv.setFloat32(28, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: twiddles } },
            { binding: 3, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); dispatchLinear(pass, batch);
        pass.end();
        return u;
      },

      /**
       * Four-Step Large-N 1D Complex-to-Complex FFT (4,096 .. 4,194,304!).
       * Uses Bailey's 4-step algorithm with fused `transpose_twiddle_c2c` (24-bit Cody-Waite trig).
       * Supports `input === output`; `scratch` must be distinct (`batch * n * 8` bytes).
       */
      async encodeFft1dFourStep(encoder, { n, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(n) || n < 4096 || n > 4194304) {
          throw new RangeError(`encodeFft1dFourStep: n must be a power of 2 in 4096..4194304 (got ${n})`);
        }
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({
          size: batch * n * 8,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft1dFourStep: scratch buffer must be distinct from input and output");
        }
        const logN = Math.round(Math.log2(n));
        const n1 = 1 << (logN >>> 1);
        const n2 = n / n1;
        const dir = inverse ? 1.0 : -1.0;
        const effScale = scale ?? (inverse ? 1.0 / n : 1.0);

        const handles = [];
        if (input !== output) {
          // Out-of-place: start in `output` so the 5th pass lands directly in `output` with zero copy pass!
          handles.push(
            await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input, output }),
            await this.encodeFft1dC2C(encoder, { n: n1, batch: batch * n2, input: output, output: scBuf, inverse, scale: 1.0 }),
            await this.encodeTranspose2d(encoder, { H: n2, W: n1, batch, input: scBuf, output, twiddleDir: dir }),
            await this.encodeFft1dC2C(encoder, { n: n2, batch: batch * n1, input: output, output: scBuf, inverse, scale: effScale }),
            await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input: scBuf, output }),
          );
        } else {
          handles.push(
            await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input, output: scBuf }),
            await this.encodeFft1dC2C(encoder, { n: n1, batch: batch * n2, input: scBuf, output, inverse, scale: 1.0 }),
            await this.encodeTranspose2d(encoder, { H: n2, W: n1, batch, input: output, output: scBuf, twiddleDir: dir }),
            await this.encodeFft1dC2C(encoder, { n: n2, batch: batch * n1, input: scBuf, output, inverse, scale: effScale }),
            await this.encodeTranspose2d(encoder, { H: n1, W: n2, batch, input: output, output: scBuf }),
          );
          await encodeFftCopy(encoder, scBuf, output, batch * n * 8, handles);
        }
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /**
       * Arbitrary-Length 1D Complex-to-Complex FFT (ANY integer n >= 2: primes, 96, 100, 300, 1000, ...!).
       * Automatically routes power-of-2 sizes to direct/four-step FFT and all non-power-of-2 or
       * small sizes through exact Bluestein Chirp-Z convolution with 24-bit Cody-Waite trig!
       */
      async encodeFft1dArbitrary(encoder, { n, batch = 1, input, output, inverse = false, scale }) {
        if (!Number.isInteger(n) || n < 2) {
          throw new RangeError(`encodeFft1dArbitrary: n must be an integer >= 2 (got ${n})`);
        }
        if (isPow2(n) && n >= 64 && n <= 2048) {
          return this.encodeFft1dC2C(encoder, { n, batch, input, output, inverse, scale });
        }
        if (isPow2(n) && n >= 4096 && n <= 4194304) {
          return this.encodeFft1dFourStep(encoder, { n, batch, input, output, inverse, scale });
        }
        // Bluestein padded power-of-2 length M >= max(64, 2*n - 1), capped at N <= 2,097,152 (M <= 4,194,304)
        if (n > 2097152) throw new RangeError(`encodeFft1dArbitrary: n=${n} exceeds max Bluestein length (2,097,152)`);
        let m = 64;
        while (m < 2 * n - 1) m *= 2;

        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const bufA = device.createBuffer({ size: batch * m * 8, usage: S });
        const bufFA = device.createBuffer({ size: batch * m * 8, usage: S });
        const bufB = device.createBuffer({ size: m * 8, usage: S });
        const bufFB = device.createBuffer({ size: m * 8, usage: S });

        const [pA, pB, pMul, pPost] = await Promise.all([
          getPipeline("fft", "fft_bluestein", "bluestein_prep_a"),
          getPipeline("fft", "fft_bluestein", "bluestein_prep_b"),
          getPipeline("fft", "fft_bluestein", "bluestein_cmul"),
          getPipeline("fft", "fft_bluestein", "bluestein_post"),
        ]);

        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true); dv.setUint32(4, m, true); dv.setUint32(8, batch, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, inverse ? 1.0 : -1.0, true);
        dv.setFloat32(20, scale ?? (inverse ? 1.0 / n : 1.0), true);
        const u = makeUniform(new Uint8Array(ab));

        const runPow2 = (inB, outB, bCnt, inv, sc) =>
          m <= 2048
            ? this.encodeFft1dC2C(encoder, { n: m, batch: bCnt, input: inB, output: outB, inverse: inv, scale: sc })
            : this.encodeFft1dFourStep(encoder, { n: m, batch: bCnt, input: inB, output: outB, inverse: inv, scale: sc });

        const bgA = device.createBindGroup({
          layout: pA.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } }, { binding: 3, resource: { buffer: bufA } }],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pA); pass.setBindGroup(0, bgA); dispatchLinear(pass, Math.ceil((batch * m) / 256)); pass.end();

        const bgB = device.createBindGroup({
          layout: pB.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 3, resource: { buffer: bufB } }],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pB); pass.setBindGroup(0, bgB); dispatchLinear(pass, Math.ceil(m / 256)); pass.end();

        const hFA = await runPow2(bufA, bufFA, batch, false, 1.0);
        const hFB = await runPow2(bufB, bufFB, 1, false, 1.0);

        const bgMul = device.createBindGroup({
          layout: pMul.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: bufFA } },
            { binding: 2, resource: { buffer: bufFB } }, { binding: 3, resource: { buffer: bufA } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pMul); pass.setBindGroup(0, bgMul); dispatchLinear(pass, Math.ceil((batch * m) / 256)); pass.end();

        const hInv = await runPow2(bufA, bufFA, batch, true, 1.0 / m);

        const bgPost = device.createBindGroup({
          layout: pPost.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: bufFA } }, { binding: 3, resource: { buffer: output } }],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pPost); pass.setBindGroup(0, bgPost); dispatchLinear(pass, Math.ceil((batch * n) / 256)); pass.end();

        return makeCompositeHandle([u, hFA, hFB, hInv, bufA, bufFA, bufB, bufFB]);
      },

      /** Full 2D Real-to-Complex FFT: real `[batch, H, W]` -> complex `[batch, H, W/2 + 1]`. */
      async encodeFft2dR2C(encoder, { H, W, batch = 1, input, scratch, output, scale = 1.0 }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 128 || W > 4096) {
          throw new RangeError(`encodeFft2dR2C: requires H in 64..2048 and W in 128..4096 (powers of 2; got ${H}x${W})`);
        }
        const halfW = (W >>> 1) + 1;
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({
          size: batch * H * halfW * 8,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft2dR2C: scratch must be distinct from input and output");
        }
        const u1 = await this.encodeFft1dR2C(encoder, { n: W, batch: batch * H, input, output: scBuf, scale: 1.0 });
        const u2 = await this.encodeTranspose2d(encoder, { H, W: halfW, batch, input: scBuf, output });
        const u3 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * halfW, input: output, output: scBuf, inverse: false, scale });
        const u4 = await this.encodeTranspose2d(encoder, { H: halfW, W: H, batch, input: scBuf, output });
        const handles = [u1, u2, u3, u4];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /** Full 2D Complex-to-Real Inverse FFT: complex `[batch, H, W/2 + 1]` -> real `[batch, H, W]`. */
      async encodeFft2dC2R(encoder, { H, W, batch = 1, input, scratch, output, scale }) {
        if (!isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 128 || W > 4096) {
          throw new RangeError(`encodeFft2dC2R: requires H in 64..2048 and W in 128..4096 (powers of 2; got ${H}x${W})`);
        }
        const halfW = (W >>> 1) + 1;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const ownScratch = !scratch;
        const scBuf = scratch ?? device.createBuffer({ size: batch * H * halfW * 8, usage: S });
        const tmpC = device.createBuffer({ size: batch * H * halfW * 8, usage: S });
        const u1 = await this.encodeTranspose2d(encoder, { H, W: halfW, batch, input, output: scBuf });
        const u2 = await this.encodeFft1dC2C(encoder, { n: H, batch: batch * halfW, input: scBuf, output: tmpC, inverse: true, scale: 1.0 / H });
        const u3 = await this.encodeTranspose2d(encoder, { H: halfW, W: H, batch, input: tmpC, output: scBuf });
        const u4 = await this.encodeFft1dC2R(encoder, { n: W, batch: batch * H, input: scBuf, output, scale: scale ?? (1.0 / (W >>> 1)) });
        const handles = [u1, u2, u3, u4, tmpC];
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /** Full 3D Complex-to-Complex FFT `[batch, D, H, W]` (D, H, W powers of 2 in 64..2048). */
      async encodeFft3dC2C(encoder, { D, H, W, batch = 1, input, scratch, output, inverse = false, scale }) {
        if (!isPow2(D) || D < 64 || D > 2048 || !isPow2(H) || H < 64 || H > 2048 || !isPow2(W) || W < 64 || W > 2048) {
          throw new RangeError(`encodeFft3dC2C: D, H, W must be powers of 2 in 64..2048 (got ${D}x${H}x${W})`);
        }
        const ownScratch = !scratch;
        const totalBytes = batch * D * H * W * 8;
        const scBuf = scratch ?? device.createBuffer({
          size: totalBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (scBuf === input || scBuf === output) {
          throw new RangeError("encodeFft3dC2C: scratch must be distinct from input and output");
        }
        const sD = scale ?? (inverse ? 1.0 / D : 1.0);
        const handles = [];
        if (input !== output) {
          // Out-of-place: write 2D FFT into `scBuf` (using `output` as scratch) so final transpose lands in `output` with zero copy pass!
          handles.push(
            await this.encodeFft2dC2C(encoder, { H, W, batch: batch * D, input, scratch: output, output: scBuf, inverse }),
            await this.encodeTranspose2d(encoder, { H: D, W: H * W, batch, input: scBuf, output }),
            await this.encodeFft1dC2C(encoder, { n: D, batch: batch * H * W, input: output, output: scBuf, inverse, scale: sD }),
            await this.encodeTranspose2d(encoder, { H: H * W, W: D, batch, input: scBuf, output }),
          );
        } else {
          handles.push(
            await this.encodeFft2dC2C(encoder, { H, W, batch: batch * D, input, scratch: scBuf, output, inverse }),
            await this.encodeTranspose2d(encoder, { H: D, W: H * W, batch, input: output, output: scBuf }),
            await this.encodeFft1dC2C(encoder, { n: D, batch: batch * H * W, input: scBuf, output, inverse, scale: sD }),
            await this.encodeTranspose2d(encoder, { H: H * W, W: D, batch, input: output, output: scBuf }),
          );
          await encodeFftCopy(encoder, scBuf, output, totalBytes, handles);
        }
        if (ownScratch) handles.push(scBuf);
        return makeCompositeHandle(handles);
      },

      /**
       * cuFFT-style reusable FFT Plan: pre-warms pipelines and allocates persistent scratch
       * once, exposing `.encode(encoder, { input, output })` and `.destroy()`.
       */
      async createPlan(config) {
        const { type = "1d", n, H, W, D, batch = 1, inverse = false, scale } = config;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        let scratch = null;
        if (type === "1d" && isPow2(n) && n >= 4096) {
          scratch = device.createBuffer({ size: batch * n * 8, usage: S });
        } else if (type === "2d") {
          scratch = device.createBuffer({ size: batch * H * W * 8, usage: S });
        } else if (type === "2d_r2c" || type === "2d_c2r") {
          scratch = device.createBuffer({ size: batch * H * ((W >>> 1) + 1) * 8, usage: S });
        } else if (type === "3d") {
          scratch = device.createBuffer({ size: batch * D * H * W * 8, usage: S });
        }
        const fftApi = this;
        return {
          config: { ...config },
          scratch,
          async encode(encoder, { input, output }) {
            if (type === "1d") {
              if (isPow2(n) && n >= 64 && n <= 2048) return fftApi.encodeFft1dC2C(encoder, { n, batch, input, output, inverse, scale });
              if (isPow2(n) && n >= 4096) return fftApi.encodeFft1dFourStep(encoder, { n, batch, input, scratch, output, inverse, scale });
              return fftApi.encodeFft1dArbitrary(encoder, { n, batch, input, output, inverse, scale });
            }
            if (type === "r2c") return fftApi.encodeFft1dR2C(encoder, { n, batch, input, output, scale });
            if (type === "c2r") return fftApi.encodeFft1dC2R(encoder, { n, batch, input, output, scale });
            if (type === "2d") return fftApi.encodeFft2dC2C(encoder, { H, W, batch, input, scratch, output, inverse, scale });
            if (type === "2d_r2c") return fftApi.encodeFft2dR2C(encoder, { H, W, batch, input, scratch, output, scale });
            if (type === "2d_c2r") return fftApi.encodeFft2dC2R(encoder, { H, W, batch, input, scratch, output, scale });
            if (type === "3d") return fftApi.encodeFft3dC2C(encoder, { D, H, W, batch, input, scratch, output, inverse, scale });
            throw new RangeError(`createPlan: unsupported FFT plan type "${type}"`);
          },
          destroy() { scratch?.destroy?.(); },
        };
      },
    },

    /** Encode wgRAND (cuRAND parity: Bit-Exact Philox4x32-10, Uniform/df64/Normal/LogNormal/Poisson/Exp/Gamma, Sobol32 QMC). */
    rand: {
      buildSobol32DirectionTable,

      async _encodePhilox(encoder, ep, outBinding, { nVec4, output, seed = 12345n, offset = 0, p0 = 0, p1 = 1, mode = 0, subseq = 0 }) {
        const pipe = await getPipeline("rand", "philox4x32", ep);
        const sBig = BigInt(seed);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVec4, true);
        dv.setUint32(4, Number(sBig & 0xFFFFFFFFn), true);
        dv.setUint32(8, Number((sBig >> 32n) & 0xFFFFFFFFn), true);
        dv.setUint32(12, offset >>> 0, true);
        dv.setFloat32(16, p0, true);
        dv.setFloat32(20, p1, true);
        dv.setUint32(24, mode >>> 0, true);
        dv.setUint32(28, subseq >>> 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: outBinding, resource: { buffer: output } }],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(nVec4 / 256)));
        pass.end();
        return u;
      },

      encodePhiloxU32(enc, opts)         { return this._encodePhilox(enc, "philox_u32", 1, opts); },
      encodePhiloxUniform(enc, opts)     { return this._encodePhilox(enc, "philox_uniform", 2, opts); },
      encodePhiloxUniformDf64(enc, opts) { return this._encodePhilox(enc, "philox_uniform_df64", 2, opts); },
      encodePhiloxNormal(enc, opts)      { return this._encodePhilox(enc, "philox_normal", 2, { ...opts, p0: opts.mean ?? 0, p1: opts.stddev ?? 1 }); },
      encodePhiloxLogNormal(enc, opts)   { return this._encodePhilox(enc, "philox_lognormal", 2, { ...opts, p0: opts.mean ?? 0, p1: opts.stddev ?? 1 }); },

      encodePhiloxPoisson(enc, opts) {
        const lam = opts.lambda ?? 1;
        if (!(lam >= 0) || !Number.isFinite(lam)) {
          throw new RangeError(`encodePhiloxPoisson: lambda must be finite and >= 0 (got ${lam})`);
        }
        return this._encodePhilox(enc, "philox_poisson", 1, { ...opts, p0: lam });
      },

      encodePhiloxExp(enc, opts) {
        if (opts.rate !== undefined && opts.lambda !== undefined && opts.rate !== opts.lambda) {
          throw new RangeError(`encodePhiloxExp: conflicting rate (${opts.rate}) and lambda (${opts.lambda})`);
        }
        const rate = opts.rate ?? opts.lambda ?? 1;
        if (!(rate > 0) || !Number.isFinite(rate)) {
          throw new RangeError(`encodePhiloxExp: rate/lambda must be finite and > 0 (got ${rate})`);
        }
        return this._encodePhilox(enc, "philox_gamma_exp", 2, { ...opts, p0: rate, mode: 0 });
      },

      encodePhiloxGamma(enc, opts) {
        if (opts.shape !== undefined && opts.alpha !== undefined && opts.shape !== opts.alpha) {
          throw new RangeError(`encodePhiloxGamma: conflicting shape (${opts.shape}) and alpha (${opts.alpha})`);
        }
        if (opts.scale !== undefined && opts.rate !== undefined) {
          throw new RangeError("encodePhiloxGamma: specify either scale (theta = 1/rate) or rate, not both");
        }
        const shape = opts.shape ?? opts.alpha ?? 2;
        const rate = opts.scale !== undefined ? (1.0 / opts.scale) : (opts.rate ?? 1);
        if (!(shape > 0) || !Number.isFinite(shape)) {
          throw new RangeError(`encodePhiloxGamma: shape/alpha must be finite and > 0 (got ${shape})`);
        }
        if (!(rate > 0) || !Number.isFinite(rate)) {
          throw new RangeError(`encodePhiloxGamma: scale/rate must be finite and > 0`);
        }
        return this._encodePhilox(enc, "philox_gamma_exp", 2, { ...opts, p0: shape, p1: rate, mode: 1 });
      },

      async encodeSobol32(encoder, { nPoints, dims, dirTable, output, offset = 1, scramble = false, scrambleSeed = 0x1337, normal = false }) {
        const pipe = await getPipeline("rand", "sobol32_qmc", "main");
        const u = makeUniform(new Uint32Array([nPoints, dims, offset, scrambleSeed >>> 0, scramble ? 1 : 0, normal ? 1 : 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: dirTable } },
            { binding: 2, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(nPoints / 2048), dims, 1);
        pass.end();
        return u;
      },

      async _encodeRandExt(encoder, ep, { n, p = 0.5, trials = 1, cdf, output, seed = 12345n, offset = 0, subseq = 0 }) {
        const pipe = await getPipeline("rand", "rand_extended", ep);
        const sBig = BigInt(seed);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, n, true);
        dv.setUint32(4, Number(sBig & 0xFFFFFFFFn), true);
        dv.setUint32(8, Number((sBig >> 32n) & 0xFFFFFFFFn), true);
        dv.setUint32(12, offset >>> 0, true);
        dv.setFloat32(16, p, true);
        dv.setUint32(20, trials >>> 0, true);
        dv.setUint32(24, subseq >>> 0, true);
        dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const entries = [{ binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: output } }];
        if (cdf) entries.push({ binding: 1, resource: { buffer: cdf } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(n / 256));
        pass.end();
        return u;
      },

      encodePhiloxBernoulli(enc, opts) {
        const p = opts.p ?? 0.5;
        if (!(p >= 0 && p <= 1)) throw new RangeError(`encodePhiloxBernoulli: p must be in [0, 1] (got ${p})`);
        return this._encodeRandExt(enc, "philox_bernoulli", { ...opts, p });
      },

      encodePhiloxBinomial(enc, opts) {
        const p = opts.p ?? 0.5;
        const trials = opts.trials ?? 10;
        if (!(p >= 0 && p <= 1) || !Number.isInteger(trials) || trials < 1) {
          throw new RangeError(`encodePhiloxBinomial: invalid p=${p}, trials=${trials}`);
        }
        return this._encodeRandExt(enc, "philox_binomial", { ...opts, p, trials });
      },

      encodePhiloxCategorical(enc, opts) {
        const K = opts.numClasses;
        if (!Number.isInteger(K) || K < 1 || !opts.cdf) {
          throw new RangeError(`encodePhiloxCategorical: requires numClasses >= 1 and cdf buffer`);
        }
        return this._encodeRandExt(enc, "philox_categorical", { ...opts, trials: K, cdf: opts.cdf });
      },
    },

    /** Encode wgTENSOR (cuTENSOR 2.0: N-D Permute, SMEM 2D Transpose, Broadcast Elementwise, df64 Reduce, Batched SGEMM & einsum). */
    tensor: {
      parseEinsumPlan,

      async encodePermute(encoder, opts) {
        let outShape, inStrideForOut;
        if (opts.srcShape && opts.perm) {
          const rank = opts.srcShape.length;
          if (rank < 1 || rank > 8 || opts.perm.length !== rank) {
            throw new RangeError(`encodePermute: invalid rank/perm (${opts.srcShape} vs ${opts.perm})`);
          }
          const seen = new Set(opts.perm);
          if (seen.size !== rank || opts.perm.some((p) => !Number.isInteger(p) || p < 0 || p >= rank)) {
            throw new RangeError(`encodePermute: perm must be a permutation of 0..${rank - 1}`);
          }
          const srcStrides = new Array(rank).fill(1);
          for (let i = rank - 2; i >= 0; i--) srcStrides[i] = srcStrides[i + 1] * opts.srcShape[i + 1];
          outShape = opts.perm.map((p) => opts.srcShape[p]);
          inStrideForOut = opts.perm.map((p) => srcStrides[p]);
        } else if (opts.dstShape && opts.srcPermStrides) {
          const rank = opts.dstShape.length;
          if (rank < 1 || rank > 8 || opts.srcPermStrides.length !== rank) {
            throw new RangeError("encodePermute: dstShape and srcPermStrides must have matching rank 1..8");
          }
          outShape = opts.dstShape;
          inStrideForOut = opts.srcPermStrides;
        } else {
          throw new RangeError("encodePermute: requires either { srcShape, perm } or { dstShape, srcPermStrides }");
        }
        const rank = outShape.length;
        const total = outShape.reduce((a, b) => a * b, 1);
        const alpha = opts.alpha ?? 1.0;

        const pipe = await getPipeline("tensor", "permute_nd", "main");
        const ab = new ArrayBuffer(80), dv = new DataView(ab);
        dv.setUint32(0, total, true); dv.setUint32(4, rank, true); dv.setFloat32(8, alpha, true); dv.setFloat32(12, opts.beta ?? 0, true);
        for (let i = 0; i < 8; i++) {
          dv.setUint32(16 + i * 4, i < rank ? outShape[i] : 1, true);
          dv.setUint32(48 + i * 4, i < rank ? inStrideForOut[i] : 0, true);
        }
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: opts.src } },
            { binding: 2, resource: { buffer: opts.dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(total / 256));
        pass.end();
        return u;
      },

      async encodePermute2D(encoder, { outer = 1, rows, cols, src, dst, alpha = 1.0 }) {
        const pipe = await getPipeline("tensor", "permute_tile_2d", "main");
        const cTiles = Math.ceil(cols / 32), rTiles = Math.ceil(rows / 32);
        const limit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
        const flatten = cTiles > limit || rTiles > limit || outer > limit;
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, outer, true); dv.setUint32(4, rows, true); dv.setUint32(8, cols, true); dv.setFloat32(12, alpha, true);
        dv.setUint32(16, flatten ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        if (flatten) dispatchLinear(pass, cTiles * rTiles * outer);
        else pass.dispatchWorkgroups(cTiles, rTiles, outer);
        pass.end();
        return u;
      },

      async encodeElementwise(encoder, { shape, strA, strB, strC, A, B, C, D, op = 0, act = 0, alpha = 1.0, beta = 1.0, gamma = 0.0 }) {
        const rank = shape.length;
        const total = shape.reduce((a, b) => a * b, 1);
        const pipe = await getPipeline("tensor", "elementwise", "main");
        const ab = new ArrayBuffer(160), dv = new DataView(ab);
        dv.setUint32(0, total, true); dv.setUint32(4, rank, true); dv.setUint32(8, op, true); dv.setUint32(12, act, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true); dv.setFloat32(24, gamma, true); dv.setFloat32(28, 0.0, true);
        for (let i = 0; i < 8; i++) {
          dv.setUint32(32 + i * 4, i < rank ? shape[i] : 1, true);
          dv.setUint32(64 + i * 4, i < rank ? strA[i] : 0, true);
          dv.setUint32(96 + i * 4, i < rank ? strB[i] : 0, true);
          dv.setUint32(128 + i * 4, i < rank ? (strC ? strC[i] : 0) : 0, true);
        }
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: A } },
            { binding: 2, resource: { buffer: B } },
            { binding: 3, resource: { buffer: C ?? B } },
            { binding: 4, resource: { buffer: D } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(total / 256));
        pass.end();
        return u;
      },

      async encodeReduceContig(encoder, { mOut, kRed, src, dst, dstDf64, op = 0, alpha = 1.0, beta = 0.0 }) {
        const pipe = await getPipeline("tensor", "reduce", "reduce_contig");
        const ab = new ArrayBuffer(96), dv = new DataView(ab);
        dv.setUint32(0, mOut, true); dv.setUint32(4, kRed, true); dv.setUint32(8, op, true);
        dv.setFloat32(12, alpha, true); dv.setFloat32(16, beta, true);
        dv.setUint32(20, 1, true); dv.setUint32(24, 1, true); dv.setFloat32(28, 0.0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
            { binding: 3, resource: { buffer: dstDf64 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, mOut);
        pass.end();
        return u;
      },

      async encodeReduceStrided(encoder, { outShape, outInStride, redShape, redInStride, src, dst, dstDf64, op = 0, alpha = 1.0, beta = 0.0 }) {
        if (outShape.length < 1 || outShape.length > 4 || redShape.length < 1 || redShape.length > 4) {
          throw new RangeError("encodeReduceStrided: outShape and redShape must each have rank 1..4");
        }
        const mOut = outShape.reduce((a, b) => a * b, 1);
        const kRed = redShape.reduce((a, b) => a * b, 1);
        const pipe = await getPipeline("tensor", "reduce", "reduce_strided_nd");
        const ab = new ArrayBuffer(96), dv = new DataView(ab);
        dv.setUint32(0, mOut, true); dv.setUint32(4, kRed, true); dv.setUint32(8, op, true);
        dv.setFloat32(12, alpha, true); dv.setFloat32(16, beta, true);
        dv.setUint32(20, outShape.length, true); dv.setUint32(24, redShape.length, true); dv.setFloat32(28, 0.0, true);
        for (let i = 0; i < 4; i++) {
          dv.setUint32(32 + i * 4, i < outShape.length ? outShape[i] : 1, true);
          dv.setUint32(48 + i * 4, i < outInStride.length ? outInStride[i] : 0, true);
          dv.setUint32(64 + i * 4, i < redShape.length ? redShape[i] : 1, true);
          dv.setUint32(80 + i * 4, i < redInStride.length ? redInStride[i] : 0, true);
        }
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
            { binding: 3, resource: { buffer: dstDf64 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, mOut);
        pass.end();
        return u;
      },

      encodeBatchedSgemm: encodeBatchedSgemmInternal,

      /**
       * Turnkey binary Einstein summation executor (`TTGT`: Permute -> Batched SGEMM -> Permute).
       * Supports ANY valid binary einsum expression (e.g. `"bhqd,bhkd->bhqk"`, `"ijkl,klmn->ijmn"`, `"ij,jk->ik"`).
       * Automatically allocates & destroys only the temporary permuted buffers needed!
       */
      async encodeEinsum(encoder, { expr, shapeA, shapeB, A, B, C, alpha = 1.0, beta = 0.0 }) {
        const plan = parseEinsumPlan(expr, shapeA, shapeB);
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];

        let bufA = A;
        const useTransA = plan.canTransA;
        if (plan.needsPermA && !useTransA) {
          const nA = shapeA.reduce((a, b) => a * b, 1);
          bufA = allocScratch(cleanup, Math.max(16, nA * 4), S);
          cleanup.push(await this.encodePermute(encoder, { srcShape: shapeA, perm: plan.permA, src: A, dst: bufA }));
        }

        let bufB = B;
        const useTransB = plan.canTransB;
        if (plan.needsPermB && !useTransB) {
          const nB = shapeB.reduce((a, b) => a * b, 1);
          bufB = allocScratch(cleanup, Math.max(16, nB * 4), S);
          cleanup.push(await this.encodePermute(encoder, { srcShape: shapeB, perm: plan.permB, src: B, dst: bufB }));
        }

        const nC = plan.batch * plan.M * plan.N;
        if (!plan.needsPermC) {
          cleanup.push(await encodeBatchedSgemmInternal(encoder, {
            batch: plan.batch, M: plan.M, N: plan.N, K: plan.K, A: bufA, B: bufB, C, transA: useTransA, transB: useTransB, alpha, beta,
          }));
        } else {
          const tmpC = allocScratch(cleanup, Math.max(16, nC * 4), S);
          cleanup.push(await encodeBatchedSgemmInternal(encoder, {
            batch: plan.batch, M: plan.M, N: plan.N, K: plan.K, A: bufA, B: bufB, C: tmpC, transA: useTransA, transB: useTransB, alpha, beta: 0.0,
          }));
          // The permute pass owns one output per invocation. Accumulate beta*C
          // there without copying C or allocating two more output tensors.
          cleanup.push(await this.encodePermute(encoder, {
            srcShape: plan.targetCShape, perm: plan.permC, src: tmpC, dst: C, beta,
          }));
        }
        const handle = makeCompositeHandle(cleanup);
        handle.plan = plan;
        return handle;
      },

      /** Arbitrary rank <= 8 IEEE-754 `f64` (`vec2<u32>`) tensor permutation with optional `beta` accumulation. */
      async encodePermuteF64(encoder, { srcShape, perm, src, dst, beta = 0.0 }) {
        const rank = srcShape.length;
        if (rank < 1 || rank > 8 || perm.length !== rank) {
          throw new RangeError(`encodePermuteF64: rank must be 1..8 (got ${rank})`);
        }
        const srcStr = new Array(rank);
        let s = 1;
        for (let i = rank - 1; i >= 0; i--) { srcStr[i] = s; s *= srcShape[i]; }
        const dstShape = perm.map((p) => srcShape[p]);
        const srcPermStrides = perm.map((p) => srcStr[p]);
        const total = dstShape.reduce((a, b) => a * b, 1);
        if (total === 0) return { destroy() {} };

        const pipe = await getPipeline("solver", "solver_f64", "dpermute_nd");
        const u = wg.solver._packF64Solver({
          p0: total, p1: rank, p2: beta !== 0.0 ? 1 : 0,
          shape: dstShape, strides: srcPermStrides, beta,
        });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: dst } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(total / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey IEEE-754 `f64` Binary Einstein Summation (`TTGT` powered by Tensor-Core / DP4A Ozaki DGEMM!).
       * Supports ANY valid binary `einsum` expression (e.g. `"bhqd,bhkd->bhqk"`, `"ijkl,klmn->ijmn"`, `"ij,kj->ik"`).
       */
      async encodeEinsumF64(encoder, { expr, shapeA, shapeB, A, B, C, alpha = 1.0, beta = 0.0, mode = "ozaki", backend }) {
        const plan = parseEinsumPlan(expr, shapeA, shapeB);
        const cleanup = [];
        let bufA = A;
        if (plan.needsPermA) {
          const nA = shapeA.reduce((a, b) => a * b, 1);
          bufA = allocScratch(cleanup, Math.max(16, nA * 8));
          cleanup.push(await this.encodePermuteF64(encoder, { srcShape: shapeA, perm: plan.permA, src: A, dst: bufA }));
        }
        let bufB = B;
        if (plan.needsPermB) {
          const nB = shapeB.reduce((a, b) => a * b, 1);
          bufB = allocScratch(cleanup, Math.max(16, nB * 8));
          cleanup.push(await this.encodePermuteF64(encoder, { srcShape: shapeB, perm: plan.permB, src: B, dst: bufB }));
        }

        const nC = plan.batch * plan.M * plan.N;
        const targetC = plan.needsPermC ? allocScratch(cleanup, Math.max(16, nC * 8)) : C;
        const gemmBeta = plan.needsPermC ? 0.0 : beta;
        const runDgemm = (dA, dB, dC) => (mode === "exact" || (plan.M * plan.N * plan.K <= 4096))
          ? wg.blas.encodeDgemmExact(encoder, { M: plan.M, N: plan.N, K: plan.K, A: dA, B: dB, C: dC, alpha, beta: gemmBeta })
          : wg.blas.encodeDgemmOzaki(encoder, { M: plan.M, N: plan.N, K: plan.K, A: dA, B: dB, C: dC, alpha, beta: gemmBeta, backend });

        if (plan.batch === 1) {
          cleanup.push(await runDgemm(bufA, bufB, targetC));
        } else {
          const bytesA = plan.M * plan.K * 8;
          const bytesB = plan.K * plan.N * 8;
          const bytesC = plan.M * plan.N * 8;
          const sA = allocScratch(cleanup, Math.max(16, bytesA));
          const sB = allocScratch(cleanup, Math.max(16, bytesB));
          const sC = allocScratch(cleanup, Math.max(16, bytesC));
          for (let b = 0; b < plan.batch; b++) {
            encoder.copyBufferToBuffer(bufA, b * bytesA, sA, 0, bytesA);
            encoder.copyBufferToBuffer(bufB, b * bytesB, sB, 0, bytesB);
            if (gemmBeta !== 0.0) encoder.copyBufferToBuffer(targetC, b * bytesC, sC, 0, bytesC);
            cleanup.push(await runDgemm(sA, sB, sC));
            encoder.copyBufferToBuffer(sC, 0, targetC, b * bytesC, bytesC);
          }
        }
        if (plan.needsPermC) {
          cleanup.push(await this.encodePermuteF64(encoder, {
            srcShape: plan.targetCShape, perm: plan.permC, src: targetC, dst: C, beta,
          }));
        }
        const handle = makeCompositeHandle(cleanup);
        handle.plan = plan;
        return handle;
      },
    },

    /** Encode wgDNN (cuDNN parity: Conv2D, Depthwise3x3, Softmax/Bwd, LayerNorm, RMSNorm, BatchNorm2D, Pool2D, Activations/SwiGLU, FlashAttention-2). */
    dnn: {
      _packConv(opts) {
        const { N, Cin, Hin, Win, Cout = Cin, Kh = 3, Kw = 3, strideH = 1, strideW = 1, padH = 1, padW = 1, dilH = 1, dilW = 1, act = 0 } = opts;
        const Hout = opts.Hout ?? Math.floor((Hin + 2 * padH - dilH * (Kh - 1) - 1) / strideH) + 1;
        const Wout = opts.Wout ?? Math.floor((Win + 2 * padW - dilW * (Kw - 1) - 1) / strideW) + 1;
        return {
          Hout, Wout,
          uni: makeUniform(new Uint32Array([N, Cin, Hin, Win, Cout, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, act])),
        };
      },

      async encodeIm2Col(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "im2col_nchw");
        const { Hout, Wout, uni } = this._packConv(opts);
        const total = opts.Cin * (opts.Kh ?? 3) * (opts.Kw ?? 3) * opts.N * Hout * Wout;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.input } },
            { binding: 3, resource: { buffer: opts.colOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(total / 256)));
        pass.end();
        return uni;
      },

      async encodeCol2Im(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "col2im_nchw");
        const { uni } = this._packConv(opts);
        const total = opts.N * opts.Cin * opts.Hin * opts.Win;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.dCol } },
            { binding: 3, resource: { buffer: opts.dXOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
        pass.end();
        return uni;
      },

      async encodeConvBiasAct(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "conv_bias_act_nchw");
        const { Hout, Wout, uni } = this._packConv(opts);
        const total = opts.N * opts.Cout * Hout * Wout;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.gemmOut } },
            { binding: 2, resource: { buffer: opts.bias } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.min(32768, Math.ceil(total / 256)));
        pass.end();
        return uni;
      },

      async encodeDepthwiseConv2d3x3(encoder, opts) {
        const pipe = await getPipeline("dnn", "conv2d_im2col", "depthwise_conv2d_3x3");
        const { Hout, Wout, uni } = this._packConv({ ...opts, Kh: 3, Kw: 3, strideH: 1, strideW: 1, padH: 1, padW: 1 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uni } },
            { binding: 1, resource: { buffer: opts.input } },
            { binding: 2, resource: { buffer: opts.weight } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Wout / 16), Math.ceil(Hout / 16), opts.N * opts.Cin);
        pass.end();
        return uni;
      },

      async encodeSoftmax(encoder, { rows, cols, input, output, logSoftmax = false }) {
        if ((cols & 3) === 0 && cols <= 1024) {
          const pipe = await getPipeline("dnn", "softmax_v4", "main");
          const u = makeUniform(new Uint32Array([rows, cols >>> 2, logSoftmax ? 1 : 0, 0]));
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: { buffer: input } },
              { binding: 2, resource: { buffer: output } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(rows);
          pass.end();
          return u;
        }
        const pipe = await getPipeline("dnn", "norm_softmax", "softmax_rows");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true); dv.setUint32(8, logSoftmax ? 1 : 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 4, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(rows);
        pass.end();
        return u;
      },

      async encodeSoftmaxBackward(encoder, { rows, cols, y, dy, dx }) {
        const pipe = await getPipeline("dnn", "norm_softmax", "softmax_backward");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 2, resource: { buffer: y } },
            { binding: 3, resource: { buffer: dy } },
            { binding: 4, resource: { buffer: dx } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(rows);
        pass.end();
        return u;
      },

      async encodeLayerNorm(encoder, { rows, cols, input, gamma, beta, output, eps = 1e-5, rmsOnly = false, xRowOff = 0 }) {
        const pipe = await getPipeline("dnn", "norm_softmax", "layernorm_rows");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, rows, true); dv.setUint32(4, cols, true); dv.setUint32(8, rmsOnly ? 1 : (beta ? 0 : 2), true);
        dv.setUint32(24, xRowOff, true);
        dv.setFloat32(16, eps, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: gamma } },
            { binding: 3, resource: { buffer: beta ?? gamma } },
            { binding: 4, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(rows);
        pass.end();
        return u;
      },

      encodeRmsNorm(encoder, { rows, cols, input, gamma, output, eps = 1e-5, xRowOff = 0 }) {
        return this.encodeLayerNorm(encoder, { rows, cols, input, gamma, beta: gamma, output, eps, rmsOnly: true, xRowOff });
      },

      async encodeBatchNorm2d(encoder, opts) {
        const { N, C, HW, input, output, eps = 1e-5 } = opts;
        const total = N * C * HW;
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, N, true); dv.setUint32(4, 0, true);
        dv.setUint32(12, C, true); dv.setFloat32(16, eps, true); dv.setUint32(20, HW, true);

        if (opts.params) {
          dv.setUint32(8, 0, true);
          const u = makeUniform(new Uint8Array(ab));
          const pipe = await getPipeline("dnn", "norm_softmax", "batchnorm2d_infer");
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: { buffer: input } },
              { binding: 2, resource: { buffer: opts.params } },
              { binding: 4, resource: { buffer: output } },
            ],
          });
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(total / 256));
          pass.end();
          return u;
        }

        const hasInvStd = opts.invStd !== undefined || opts.invVar !== undefined;
        const varBuf = opts.variance ?? opts.invStd ?? opts.invVar;
        if (!opts.mean || !varBuf || !opts.gamma || !opts.beta) {
          throw new TypeError("encodeBatchNorm2d: pass either packed `params` or `{ mean, variance (or invStd/invVar), gamma, beta }`");
        }
        dv.setUint32(8, opts.variance !== undefined ? 0 : (hasInvStd ? 1 : 0), true);
        const u = makeUniform(new Uint8Array(ab));
        const pipe = await getPipeline("dnn", "norm_softmax", "batchnorm2d_infer_split");
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: opts.gamma } },
            { binding: 3, resource: { buffer: opts.beta } },
            { binding: 4, resource: { buffer: output } },
            { binding: 5, resource: { buffer: opts.mean } },
            { binding: 6, resource: { buffer: varBuf } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(total / 256));
        pass.end();
        return u;
      },

      async encodePool2d(encoder, { N, C, Hin, Win, Kh = 2, Kw = 2, strideH = 2, strideW = 2, padH = 0, padW = 0, mode = 0, input, output, argmax }) {
        const Hout = Math.floor((Hin + 2 * padH - Kh) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - Kw) / strideW) + 1;
        const pipe = await getPipeline("dnn", "pool2d", "main");
        const u = makeUniform(new Uint32Array([N, C, Hin, Win, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, mode, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: output } },
            { binding: 3, resource: { buffer: argmax } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((N * C * Hout * Wout) / 256));
        pass.end();
        return u;
      },

      async encodeActivation(encoder, opts) {
        const count = opts.n ?? opts.total;
        const act = opts.act ?? 0;
        const isBackward = Boolean(opts.isBackward ?? false);
        const slope = opts.slope ?? opts.alpha ?? 0.01;
        const xBuf = opts.x ?? opts.input;
        const auxBuf = opts.aux ?? xBuf;
        if (!Number.isInteger(count) || count <= 0) {
          throw new RangeError(`encodeActivation: n/total must be a positive integer (got ${count})`);
        }
        if (act === 6 && isBackward) {
          throw new RangeError(
            "encodeActivation: SwiGLU backward (act=6, isBackward=true) requires two gradient outputs (dGate, dUp) and is not supported by single-output encodeActivation"
          );
        }
        const pipe = await getPipeline("dnn", "activation", "main");
        const ab = new ArrayBuffer(16), dv = new DataView(ab);
        dv.setUint32(0, count, true); dv.setUint32(4, act, true); dv.setUint32(8, isBackward ? 1 : 0, true); dv.setFloat32(12, slope, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: xBuf } },
            { binding: 2, resource: { buffer: auxBuf } },
            { binding: 3, resource: { buffer: opts.output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(count / 256));
        pass.end();
        return u;
      },

      encodeSwiGLU(encoder, opts) {
        const count = opts.total ?? opts.n;
        return this.encodeActivation(encoder, { n: count, act: 6, isBackward: false, x: opts.gate, aux: opts.up, output: opts.output });
      },

      /**
       * Mixed-precision FP16 FlashAttention-2 (`Q, K, V, O` as `f16`, `f32` online softmax & accumulators!).
       * Doubles K/V tile depth Bc in 8 KB SMEM (`Bc=32` for D=32/64, `Bc=16` for D=128). Requires `shader-f16`.
       */
      async encodeFlashAttentionF16(encoder, opts) {
        assertF16("encodeFlashAttentionF16");
        const {
          batchHeads,
          seqQ,
          seqK = seqQ,
          kvStride = 0,
          headDim = 64,
          causal = true,
          causalAlign = "upper-left",
          scale = 1.0 / Math.sqrt(headDim),
          numQHeads,
          numKvHeads,
          gqaRatio,
          Q, K, V, O,
        } = opts;
        if (headDim !== 32 && headDim !== 64 && headDim !== 128) {
          throw new RangeError(`encodeFlashAttentionF16: unsupported headDim=${headDim} (supported: 32, 64, 128)`);
        }
        if (!Number.isInteger(batchHeads) || batchHeads <= 0 || !Number.isInteger(seqQ) || seqQ <= 0 || !Number.isInteger(seqK) || seqK < 0) {
          throw new RangeError(`encodeFlashAttentionF16: invalid shape (batchHeads=${batchHeads}, seqQ=${seqQ}, seqK=${seqK})`);
        }
        let causalMode = 0;
        if (causal) {
          if (causalAlign === "upper-left") causalMode = 1;
          else if (causalAlign === "lower-right") causalMode = 2;
          else throw new RangeError(`encodeFlashAttentionF16: invalid causalAlign "${causalAlign}"`);
        }
        let ratio = gqaRatio ?? 1;
        if (numQHeads != null && numKvHeads != null) {
          if (numKvHeads <= 0 || (numQHeads % numKvHeads) !== 0) {
            throw new RangeError(`encodeFlashAttentionF16: invalid GQA heads (${numQHeads}/${numKvHeads})`);
          }
          ratio = numQHeads / numKvHeads;
        }
        const kvHeads = Math.ceil(batchHeads / ratio);
        const effKvStride = kvStride || seqK;
        assertMinBufSize("encodeFlashAttentionF16", "Q", Q, batchHeads * seqQ * headDim * 2);
        assertMinBufSize("encodeFlashAttentionF16", "K", K, kvHeads * effKvStride * headDim * 2);
        assertMinBufSize("encodeFlashAttentionF16", "V", V, kvHeads * effKvStride * headDim * 2);
        assertMinBufSize("encodeFlashAttentionF16", "O", O, batchHeads * seqQ * headDim * 2);

        const ep = headDim === 32 ? "fa2_f16_d32" : (headDim === 128 ? "fa2_f16_d128" : "fa2_f16_d64");
        const pipe = await getPipeline("dnn", "flash_attention_f16", ep);
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, batchHeads, true);
        dv.setUint32(4, seqQ, true);
        dv.setUint32(8, seqK, true);
        dv.setUint32(12, causalMode, true);
        dv.setFloat32(16, scale, true);
        dv.setUint32(20, ratio, true);
        dv.setUint32(24, kvStride, true);
        dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } },
            { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();
        return u;
      },

      async encodeFlashAttention(encoder, opts) {
        const {
          batchHeads,
          seqQ,
          seqK = seqQ,
          kvStride = 0,
          headDim = 64,
          causal = true,
          causalAlign = "upper-left",
          scale = 1.0 / Math.sqrt(headDim),
          numQHeads,
          numKvHeads,
          gqaRatio,
          Q, K, V, O, lse,
        } = opts;

        if (headDim !== 32 && headDim !== 64 && headDim !== 128) {
          throw new RangeError(`encodeFlashAttention: unsupported headDim=${headDim} (supported headDim values are 32, 64, 128)`);
        }
        if (!Number.isInteger(batchHeads) || batchHeads <= 0 || !Number.isInteger(seqQ) || seqQ <= 0 || !Number.isInteger(seqK) || seqK < 0) {
          throw new RangeError(`encodeFlashAttention: invalid shape (batchHeads=${batchHeads}, seqQ=${seqQ}, seqK=${seqK})`);
        }
        if (!Number.isInteger(kvStride) || kvStride < 0 || (kvStride > 0 && kvStride < seqK)) {
          throw new RangeError(`encodeFlashAttention: kvStride (${kvStride}) must be 0 or >= seqK (${seqK})`);
        }
        let causalMode = 0;
        if (causal) {
          if (causalAlign === "upper-left") causalMode = 1;
          else if (causalAlign === "lower-right") causalMode = 2;
          else throw new RangeError(`encodeFlashAttention: causalAlign must be "upper-left" or "lower-right" (got "${causalAlign}")`);
        }

        let effGqa = 1;
        if (gqaRatio !== undefined) {
          if (!Number.isInteger(gqaRatio) || gqaRatio < 1 || batchHeads % gqaRatio !== 0) {
            throw new RangeError(`encodeFlashAttention: gqaRatio (${gqaRatio}) must be a positive integer dividing batchHeads (${batchHeads})`);
          }
          effGqa = gqaRatio;
        } else if (numKvHeads !== undefined) {
          const qH = numQHeads ?? batchHeads;
          if (!Number.isInteger(numKvHeads) || numKvHeads < 1 || !Number.isInteger(qH) || qH % numKvHeads !== 0 || batchHeads % qH !== 0) {
            throw new RangeError(`encodeFlashAttention: invalid GQA head counts (batchHeads=${batchHeads}, numQHeads=${qH}, numKvHeads=${numKvHeads})`);
          }
          effGqa = qH / numKvHeads;
        }

        const kvBatchHeads = batchHeads / effGqa;
        const effKvStride = kvStride > 0 ? kvStride : Math.max(seqK, 1);
        assertMinBufSize("encodeFlashAttention", "Q", Q, batchHeads * seqQ * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "K", K, kvBatchHeads * effKvStride * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "V", V, kvBatchHeads * effKvStride * headDim * 4);
        assertMinBufSize("encodeFlashAttention", "O", O, batchHeads * seqQ * headDim * 4);
        if (lse) assertMinBufSize("encodeFlashAttention", "lse", lse, batchHeads * seqQ * 4);

        const useDecode = (seqQ === 1 && !lse && seqK > 0);
        const useDecodeW32Sg = useDecode && headDim === 128 && hasWarp32Subgroups;
        const pipe = useDecodeW32Sg
          ? await getPipeline("dnn", "flash_attention_subgroups", "fa2_d128_decode_w32_sg")
          : await getPipeline("dnn", "flash_attention", lse
              ? (headDim === 32 ? "fa2_d32_lse" : headDim === 128 ? "fa2_d128_lse" : "fa2_d64_lse")
              : useDecode
                ? (headDim === 32 ? "fa2_d32_decode" : headDim === 128 ? "fa2_d128_decode" : "fa2_d64_decode")
                : (headDim === 32 ? "fa2_d32" : headDim === 128 ? "fa2_d128" : "main"));
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, batchHeads, true); dv.setUint32(4, seqQ, true); dv.setUint32(8, seqK, true);
        dv.setUint32(12, causalMode, true); dv.setFloat32(16, scale, true); dv.setUint32(20, effGqa, true);
        dv.setUint32(24, kvStride, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const entries = [
          { binding: 0, resource: { buffer: u } },
          { binding: 1, resource: { buffer: Q } },
          { binding: 2, resource: { buffer: K } },
          { binding: 3, resource: { buffer: V } },
          { binding: 4, resource: { buffer: O } },
        ];
        if (lse) entries.push({ binding: 5, resource: { buffer: lse } });
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(useDecode ? 1 : Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();
        return u;
      },

      /**
       * Turnkey 2D Convolution (`im2col -> SGEMM -> optional bias + activation`).
       * Supports arbitrary `N, Cin, Hin, Win, Cout, Kh, Kw, stride, pad, dil, act`!
       */
      async encodeConv2d(encoder, opts) {
        const { N, Cin, Hin, Win, Cout, Kh = 3, Kw = 3, strideH = 1, strideW = 1, padH = 1, padW = 1, dilH = 1, dilW = 1, act = 0, input, weight, bias, output } = opts;
        const Hout = Math.floor((Hin + 2 * padH - dilH * (Kh - 1) - 1) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - dilW * (Kw - 1) - 1) / strideW) + 1;
        const K = Cin * Kh * Kw;
        const colCols = N * Hout * Wout;
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const colBuf = device.createBuffer({ size: Math.max(16, K * colCols * 4), usage: S });
        const gemmBuf = device.createBuffer({ size: Math.max(16, Cout * colCols * 4), usage: S });
        const zeroBias = bias ? null : device.createBuffer({ size: Math.max(16, Cout * 4), usage: S });
        const cleanup = [colBuf, gemmBuf];
        if (zeroBias) {
          cleanup.push(zeroBias);
          if (typeof encoder.clearBuffer === "function") encoder.clearBuffer(zeroBias, 0, Math.max(16, Cout * 4));
        }

        cleanup.push(await this.encodeIm2Col(encoder, { N, Cin, Hin, Win, Cout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, input, colOut: colBuf }));
        cleanup.push(await wg.blas.encodeSgemm(encoder, { M: Cout, N: colCols, K, A: weight, B: colBuf, C: gemmBuf, alpha: 1.0, beta: 0.0 }));
        cleanup.push(await this.encodeConvBiasAct(encoder, { N, Cin, Hin, Win, Cout, Hout, Wout, Kh, Kw, strideH, strideW, padH, padW, dilH, dilW, act, gemmOut: gemmBuf, bias: bias ?? zeroBias, output }));
        return makeCompositeHandle(cleanup);
      },

      _packTrain({ p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0, f0 = 0, f1 = 0, f2 = 0, f3 = 0, p8 = 0, p9 = 0, p10 = 0, p11 = 0 }) {
        const ab = new ArrayBuffer(64), dv = new DataView(ab);
        dv.setUint32(0, p0, true); dv.setUint32(4, p1, true); dv.setUint32(8, p2, true); dv.setUint32(12, p3, true);
        dv.setUint32(16, p4, true); dv.setUint32(20, p5, true); dv.setUint32(24, p6, true); dv.setUint32(28, p7, true);
        dv.setFloat32(32, f0, true); dv.setFloat32(36, f1, true); dv.setFloat32(40, f2, true); dv.setFloat32(44, f3, true);
        dv.setUint32(48, p8, true); dv.setUint32(52, p9, true); dv.setUint32(56, p10, true); dv.setUint32(60, p11, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** Exact LayerNorm (rmsOnly=false) or RMSNorm (rmsOnly=true) backward producing dX, dGamma, and dBeta! */
      async encodeLayerNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, dBeta, eps = 1e-5, rmsOnly = false }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const statsBuf = device.createBuffer({ size: Math.max(16, rows * 8), usage: S });
        const betaOut = dBeta ?? device.createBuffer({ size: Math.max(16, cols * 4), usage: S });
        const pDx = await getPipeline("dnn", "dnn_training", "layernorm_backward_dx");
        const pDgb = await getPipeline("dnn", "dnn_training", "layernorm_backward_dgb");
        const u = this._packTrain({ p0: rows, p1: cols, p2: rmsOnly ? 1 : 0, f0: eps });

        const bgDx = device.createBindGroup({
          layout: pDx.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: gamma } }, { binding: 3, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dX } }, { binding: 8, resource: { buffer: statsBuf } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDx); pass.setBindGroup(0, bgDx); pass.dispatchWorkgroups(rows); pass.end();

        const bgDgb = device.createBindGroup({
          layout: pDgb.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: statsBuf } },
            { binding: 7, resource: { buffer: dGamma } }, { binding: 8, resource: { buffer: betaOut } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDgb); pass.setBindGroup(0, bgDgb); pass.dispatchWorkgroups(cols); pass.end();

        const cleanup = [u, statsBuf];
        if (!dBeta) cleanup.push(betaOut);
        return makeCompositeHandle(cleanup);
      },

      encodeRmsNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, eps = 1e-5 }) {
        return this.encodeLayerNormBackward(encoder, { rows, cols, input, gamma, dY, dX, dGamma, eps, rmsOnly: true });
      },

      /** Exact dual-output SwiGLU backward: `(gate, up, dY) -> (dGate, dUp)`. */
      async encodeSwiGLUBackward(encoder, { n, gate, up, dY, dGate, dUp }) {
        const pipe = await getPipeline("dnn", "dnn_training", "swiglu_backward");
        const u = this._packTrain({ p0: n });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: gate } },
            { binding: 2, resource: { buffer: up } }, { binding: 3, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dGate } }, { binding: 8, resource: { buffer: dUp } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
        return u;
      },

      /** Race-free gather-based 2D Pooling backward (`mode=0` MaxPool via argmax, `mode=1` AvgPool). */
      async encodePool2dBackward(encoder, { N, C, Hin, Win, Kh = 2, Kw = 2, strideH = 2, strideW = 2, padH = 0, padW = 0, mode = 0, dY, argmax, dX }) {
        const Hout = Math.floor((Hin + 2 * padH - Kh) / strideH) + 1;
        const Wout = Math.floor((Win + 2 * padW - Kw) / strideW) + 1;
        const pipe = await getPipeline("dnn", "dnn_training", "pool2d_backward");
        const u = this._packTrain({ p0: N, p1: C, p2: Hin, p3: Win, p4: Hout, p5: Wout, p6: Kh, p7: Kw, p8: strideH, p9: strideW, p10: padH, p11: padW, f0: mode ? 1.0 : 0.0 });
        const dummyArgmax = argmax ? null : device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: dY } },
            { binding: 7, resource: { buffer: dX } }, { binding: 9, resource: { buffer: argmax ?? dummyArgmax } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((N * C * Hin * Win) / 256));
        pass.end();
        return dummyArgmax ? makeCompositeHandle([u, dummyArgmax]) : u;
      },

      /** Exact Spatial BatchNorm2D Backward producing `(dX, dGamma, dBeta)`. */
      async encodeBatchNorm2dBackward(encoder, { N, C, HW, input, dY, gamma, mean, variance, dX, dGamma, dBeta, eps = 1e-5 }) {
        const pDgb = await getPipeline("dnn", "dnn_training", "batchnorm2d_backward_dgb");
        const pDx = await getPipeline("dnn", "dnn_training", "batchnorm2d_backward_dx");
        const u = this._packTrain({ p0: N, p1: C, p2: HW, f0: eps });

        const bgDgb = device.createBindGroup({
          layout: pDgb.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: mean } },
            { binding: 4, resource: { buffer: variance } }, { binding: 7, resource: { buffer: dGamma } },
            { binding: 8, resource: { buffer: dBeta } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDgb); pass.setBindGroup(0, bgDgb); pass.dispatchWorkgroups(C); pass.end();

        const bgDx = device.createBindGroup({
          layout: pDx.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: dY } }, { binding: 3, resource: { buffer: gamma } },
            { binding: 4, resource: { buffer: mean } }, { binding: 5, resource: { buffer: variance } },
            { binding: 6, resource: { buffer: dGamma } }, { binding: 7, resource: { buffer: dX } },
            { binding: 10, resource: { buffer: dBeta } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDx); pass.setBindGroup(0, bgDx); pass.dispatchWorkgroups(Math.ceil((N * C * HW) / 256)); pass.end();
        return u;
      },

      /** Stateless Philox4x32-10 Inverted Dropout (identical call for forward & backward with same seed/offset!). */
      async encodeDropout(encoder, { n, pDrop = 0.1, input, output, seed = 12345n, offset = 0 }) {
        if (!(pDrop >= 0 && pDrop < 1)) throw new RangeError(`encodeDropout: pDrop must be in [0, 1) (got ${pDrop})`);
        const pipe = await getPipeline("dnn", "dnn_training", "dropout_fwd_bwd");
        const sBig = BigInt(seed);
        const u = this._packTrain({
          p0: n, p1: Number(sBig & 0xFFFFFFFFn), p2: Number((sBig >> 32n) & 0xFFFFFFFFn), p3: offset >>> 0, f0: pDrop,
        });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 7, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(Math.ceil(n / 4) / 256));
        pass.end();
        return u;
      },

      /**
       * O(N)-VRAM FlashAttention-2 Backward Pass (zero float atomics, <= 10 KiB SMEM!).
       * Supports D = 32 / 64 / 128, MHA / GQA / MQA, and full / upper-left / lower-right causal masking.
       * Computes exact `(dQ, dK, dV)` from `(Q, K, V, O, dO, lse)`.
       */
      async encodeFlashAttentionBackward(encoder, opts) {
        const {
          batchHeads, seqQ, seqK = seqQ, headDim = 64, causal = true, causalAlign = "upper-left",
          scale = 1.0 / Math.sqrt(headDim), numQHeads, numKvHeads, gqaRatio,
          Q, K, V, O, dO, lse, dQ, dK, dV,
        } = opts;
        if (headDim !== 32 && headDim !== 64 && headDim !== 128) {
          throw new RangeError(`encodeFlashAttentionBackward: unsupported headDim=${headDim} (supported: 32, 64, 128)`);
        }
        let causalMode = 0;
        if (causal) {
          if (causalAlign === "upper-left") causalMode = 1;
          else if (causalAlign === "lower-right") causalMode = 2;
          else throw new RangeError(`encodeFlashAttentionBackward: invalid causalAlign "${causalAlign}"`);
        }
        let effGqa = 1;
        if (gqaRatio !== undefined) {
          if (!Number.isInteger(gqaRatio) || gqaRatio < 1 || batchHeads % gqaRatio !== 0) {
            throw new RangeError(`encodeFlashAttentionBackward: invalid gqaRatio=${gqaRatio}`);
          }
          effGqa = gqaRatio;
        } else if (numKvHeads !== undefined) {
          const qH = numQHeads ?? batchHeads;
          if (!Number.isInteger(numKvHeads) || numKvHeads < 1 || qH % numKvHeads !== 0 || batchHeads % qH !== 0) {
            throw new RangeError(`encodeFlashAttentionBackward: invalid GQA counts`);
          }
          effGqa = qH / numKvHeads;
        }
        const kvBatchHeads = batchHeads / effGqa;

        const [pDq, pDkv] = await Promise.all([
          getPipeline("dnn", "dnn_training", "fa2_bwd_dq"),
          getPipeline("dnn", "dnn_training", "fa2_bwd_dkv"),
        ]);
        const u = this._packTrain({ p0: batchHeads, p1: seqQ, p2: seqK, p3: headDim, p4: causalMode, p5: effGqa, f0: scale });

        const bgDq = device.createBindGroup({
          layout: pDq.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } }, { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } }, { binding: 5, resource: { buffer: dO } },
            { binding: 6, resource: { buffer: lse } }, { binding: 7, resource: { buffer: dQ } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pDq); pass.setBindGroup(0, bgDq);
        pass.dispatchWorkgroups(Math.ceil(seqQ / 64), 1, batchHeads);
        pass.end();

        const bgDkv = device.createBindGroup({
          layout: pDkv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: Q } },
            { binding: 2, resource: { buffer: K } }, { binding: 3, resource: { buffer: V } },
            { binding: 4, resource: { buffer: O } }, { binding: 5, resource: { buffer: dO } },
            { binding: 6, resource: { buffer: lse } }, { binding: 7, resource: { buffer: dK } },
            { binding: 8, resource: { buffer: dV } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pDkv); pass.setBindGroup(0, bgDkv);
        pass.dispatchWorkgroups(Math.ceil(seqK / 64), 1, kvBatchHeads);
        pass.end();

        return u;
      },

      /** NeoX split-half 1D RoPE + Q transpose `[T,Hq,D]->[Hq,T,D]` + KV-cache scatter `[T,Hkv,D]->[Hkv,maxSeq,D]`. */
      async encodeRopeKv(encoder, { seqLen, posOffset = 0, maxSeq, numQHeads, numKvHeads, headDim, ropeTheta = 1000000.0, qIn, kIn, vIn, qOut, kCache, vCache }) {
        if (!Number.isSafeInteger(posOffset) || posOffset < 0 || !Number.isSafeInteger(seqLen) || seqLen < 1 ||
            !Number.isSafeInteger(maxSeq) || maxSeq > 0xffffffff || posOffset + seqLen > maxSeq) {
          throw new RangeError("encodeRopeKv: require 0 <= posOffset and posOffset + seqLen <= maxSeq");
        }
        const pipe = await getPipeline("dnn", "rope_kv", "rope_kv_scatter");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(4, posOffset, true); dv.setUint32(8, maxSeq, true);
        dv.setUint32(12, numQHeads, true); dv.setUint32(16, numKvHeads, true); dv.setUint32(20, headDim, true);
        dv.setFloat32(24, ropeTheta, true); dv.setUint32(28, 0, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: qIn } }, { binding: 2, resource: { buffer: kIn } },
            { binding: 3, resource: { buffer: vIn } }, { binding: 4, resource: { buffer: qOut } },
            { binding: 5, resource: { buffer: kCache } }, { binding: 6, resource: { buffer: vCache } },
          ],
        });
        const totalPairs = seqLen * (numQHeads + numKvHeads) * (headDim >> 1);
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(totalPairs / 256)); pass.end();
        return u;
      },

      /** Transpose FlashAttention output `[Hq, T, D] -> [T, Hq*D]`. */
      async encodeHeadMerge(encoder, { seqLen, numQHeads, headDim, input, output }) {
        const pipe = await getPipeline("dnn", "rope_kv", "head_merge");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(12, numQHeads, true); dv.setUint32(20, headDim, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 4, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil((seqLen * numQHeads * headDim) / 256));
        pass.end();
        return u;
      },

      /** Apply the repetition penalty once per distinct token ID, even with duplicate history entries. */
      async encodeApplyRepPenalty(encoder, { nSeen, vocabSize, penalty = 1.1, seenIds, logits }) {
        if (nSeen <= 0 || penalty === 1.0) return makeCompositeHandle([]);
        const pipe = await getPipeline("dnn", "rope_kv", "apply_rep_penalty_distinct");
        // Fresh WebGPU buffers are zero-initialized. Keep this scratch private to one dispatch.
        const claimed = device.createBuffer({
          size: Math.max(1, Math.ceil(vocabSize / 32)) * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nSeen, true); dv.setUint32(12, vocabSize, true); dv.setFloat32(24, penalty, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: seenIds } },
            { binding: 4, resource: { buffer: logits } },
            { binding: 9, resource: { buffer: claimed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nSeen / 256)); pass.end();
        return makeCompositeHandle([u, claimed]);
      },

      /** Interleaved GPU Logit Reduction (exact global argmax + top candidates in `numBuckets * 8` bytes!). */
      async encodeLogitArgmax(encoder, { vocabSize, numBuckets = 256, logits, outPairs }) {
        const pipe = await getPipeline("dnn", "rope_kv", "logit_argmax_reduce");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, numBuckets, true); dv.setUint32(12, vocabSize, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: logits } },
            { binding: 4, resource: { buffer: outPairs } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(numBuckets); pass.end();
        return u;
      },

      /** Fused Per-Head QK-RMSNorm + NeoX 1D RoPE + Q transpose + zero-copy KV-cache scatter (headDim <= 128). */
      async encodeQkNormRopeKv(encoder, { seqLen, posOffset = 0, maxSeq, numQHeads, numKvHeads, headDim, ropeTheta = 1000000.0, rmsEps = 1e-6, qIn, kIn, vIn, qGamma, kGamma, qOut, kCache, vCache }) {
        if (headDim > 128 || (headDim & 1) !== 0) {
          throw new RangeError(`encodeQkNormRopeKv: headDim must be an even integer <= 128 (got ${headDim})`);
        }
        if (!Number.isSafeInteger(posOffset) || posOffset < 0 || !Number.isSafeInteger(seqLen) || seqLen < 1 ||
            !Number.isSafeInteger(maxSeq) || maxSeq > 0xffffffff || posOffset + seqLen > maxSeq) {
          throw new RangeError("encodeQkNormRopeKv: require 0 <= posOffset and posOffset + seqLen <= maxSeq");
        }
        const pipe = await getPipeline("dnn", "rope_kv", "qk_norm_rope_kv");
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, seqLen, true); dv.setUint32(4, posOffset, true); dv.setUint32(8, maxSeq, true);
        dv.setUint32(12, numQHeads, true); dv.setUint32(16, numKvHeads, true); dv.setUint32(20, headDim, true);
        dv.setFloat32(24, ropeTheta, true); dv.setFloat32(28, rmsEps, true);
        const u = makeUniform(new Uint8Array(ab));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: qIn } }, { binding: 2, resource: { buffer: kIn } },
            { binding: 3, resource: { buffer: vIn } }, { binding: 4, resource: { buffer: qOut } },
            { binding: 5, resource: { buffer: kCache } }, { binding: 6, resource: { buffer: vCache } },
            { binding: 7, resource: { buffer: qGamma } }, { binding: 8, resource: { buffer: kGamma } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(numQHeads + numKvHeads, seqLen, 1);
        pass.end();
        return u;
      },

      _packW8A8({ M = 0, N = 0, K = 0, K4 = 0, ldA = K4, ldB = N, ldC = N, flags = 0, offA = 0, offB = 0, offC = 0 }) {
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, M, true); dv.setUint32(4, N, true); dv.setUint32(8, K, true); dv.setUint32(12, K4, true);
        dv.setUint32(16, ldA, true); dv.setUint32(20, ldB, true); dv.setUint32(24, ldC, true); dv.setUint32(28, flags, true);
        dv.setUint32(32, offA, true); dv.setUint32(36, offB, true); dv.setUint32(40, offC, true); dv.setUint32(44, 0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** Dynamic per-row symmetric quantization `X[M, K] (f32) -> Xq[M, ceil(K/4)] (packed 4xI8) + rowScales[M] (f32)`. */
      async encodeQuantizeRowwiseI8(encoder, { M, K, input, outPacked, outScales }) {
        if (!Number.isInteger(M) || !Number.isInteger(K) || M <= 0 || K <= 0) {
          throw new RangeError(`encodeQuantizeRowwiseI8: invalid dims (${M}x${K})`);
        }
        const K4 = Math.ceil(K / 4);
        const pipe = await getPipeline("dnn", "w8a8_linear", "quantize_rowwise_f32_to_i8");
        const u = this._packW8A8({ M, N: 0, K, K4 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: outPacked } },
            { binding: 3, resource: { buffer: outScales } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(M);
        pass.end();
        return u;
      },

      /** Per-column symmetric weight quantization `W[K, N] (f32) -> Wq[ceil(K/4), N] (packed 4xI8) + colScales[N] (f32)`. */
      async encodeQuantizeColwiseI8(encoder, { K, N, input, outPacked, outScales }) {
        if (!Number.isInteger(K) || !Number.isInteger(N) || K <= 0 || N <= 0) {
          throw new RangeError(`encodeQuantizeColwiseI8: invalid dims (${K}x${N})`);
        }
        const K4 = Math.ceil(K / 4);
        const pipe = await getPipeline("dnn", "w8a8_linear", "quantize_colwise_f32_to_i8");
        const u = this._packW8A8({ M: 0, N, K, K4 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: input } },
            { binding: 2, resource: { buffer: outPacked } },
            { binding: 3, resource: { buffer: outScales } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(N);
        pass.end();
        return u;
      },

      /** Fused dequantization + optional bias + activation (`0=none, 1=relu, 2=gelu, 3=silu`) + optional residual add. */
      async encodeDequantI32BiasAct(encoder, { M, N, inputI32, rowScales, colScales, output, bias = null, act = 0, addResidual = false }) {
        const actMap = { none: 0, relu: 1, gelu: 2, silu: 3 };
        const actCode = typeof act === "string" ? (actMap[act.toLowerCase()] ?? 0) : (act | 0);
        const flags = (bias ? 1 : 0) | (addResidual ? 2 : 0) | ((actCode & 0xF) << 4);
        const pipe = await getPipeline("dnn", "w8a8_linear", "dequant_i32_to_f32_bias_act");
        const u = this._packW8A8({ M, N, flags });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 4, resource: { buffer: inputI32 } },
            { binding: 5, resource: { buffer: rowScales } },
            { binding: 6, resource: { buffer: colScales } },
            { binding: 7, resource: { buffer: bias ?? colScales } },
            { binding: 8, resource: { buffer: output } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil((M * N) / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey Hardware-Accelerated W8A8 Quantized INT8 Linear Layer (`Y = act(X @ W + bias) + res`):
       * Dynamically quantizes `X[M, K] (f32)` per-row -> runs 25+ TOPS INT8 Tensor Core (`tc_gemm_i8`)
       * or 14+ TOPS DP4A (`igemm_dp4a`) -> fused dequant + bias + ReLU/GELU/SiLU!
       * All temporary scratch buffers automatically reuse `wg.pool`.
       */
      async encodeW8A8Linear(encoder, { M, N, K, X, Wq, colScales, Y, bias = null, act = "none", addResidual = false, backend }) {
        if (!Number.isInteger(M) || !Number.isInteger(N) || !Number.isInteger(K) || M <= 0 || N <= 0 || K <= 0) {
          throw new RangeError(`encodeW8A8Linear: invalid dimensions (${M}x${N}x${K})`);
        }
        const K4 = Math.ceil(K / 4);
        const cleanup = [];
        const dXq = allocScratch(cleanup, Math.max(16, M * K4 * 4));
        const dRowSc = allocScratch(cleanup, Math.max(16, M * 4));
        const dCi32 = allocScratch(cleanup, Math.max(1024, M * N * 4));
        cleanup.push(await this.encodeQuantizeRowwiseI8(encoder, { M, K, input: X, outPacked: dXq, outScales: dRowSc }));
        cleanup.push(await wg.blas.encodeIgemm(encoder, { M, N, K4, A: dXq, B: Wq, C: dCi32, backend }));
        cleanup.push(await this.encodeDequantI32BiasAct(encoder, {
          M, N, inputI32: dCi32, rowScales: dRowSc, colScales, output: Y, bias, act, addResidual,
        }));
        return makeCompositeHandle(cleanup);
      },
    },

    /** Encode wgGRAPH (cuGraph parity: Frontier BFS, Weighted SSSP, PageRank, Connected Components, Triangle Count & Jaccard). */
    graph: {
      _packG({ nVerts, nnz = 0, level = 0, alpha = 0.85, danglingMass = 0.0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVerts, true); dv.setUint32(4, nnz, true); dv.setUint32(8, level, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, alpha, true);
        dv.setFloat32(20, (1.0 - alpha + alpha * danglingMass) / Math.max(nVerts, 1), true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeBfsStep(encoder, { nVerts, level, rowPtr, colInd, dist, parent, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "bfs_level_step");
        const u = this._packG({ nVerts, level });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: dist } },
            { binding: 5, resource: { buffer: parent } }, { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeSsspStep(encoder, { nVerts, rowPtr, colInd, edgeW, distU32, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "sssp_relax_step");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: edgeW } },
            { binding: 4, resource: { buffer: distU32 } }, { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodePageRankStep(encoder, { nVerts, alpha = 0.85, danglingMass = 0.0, rowPtr, colInd, edgeW, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_pull_step");
        const u = this._packG({ nVerts, alpha, danglingMass });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: edgeW } },
            { binding: 7, resource: { buffer: rankIn } }, { binding: 8, resource: { buffer: rankOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodePageRankSell32Step(encoder, { nVerts, alpha = 0.85, danglingMass = 0.0, sliceOff, sellCol, sellVal, rankIn, rankOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "pagerank_sell32_step");
        const u = this._packG({ nVerts, alpha, danglingMass });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: sliceOff } },
            { binding: 2, resource: { buffer: sellCol } }, { binding: 3, resource: { buffer: sellVal } },
            { binding: 7, resource: { buffer: rankIn } }, { binding: 8, resource: { buffer: rankOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeCcHook(encoder, { nVerts, rowPtr, colInd, parent, changed }) {
        const pipe = await getPipeline("graph", "graph_traverse", "cc_hook");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: parent } },
            { binding: 6, resource: { buffer: changed } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeCcCompress(encoder, { nVerts, parent }) {
        const pipe = await getPipeline("graph", "graph_traverse", "cc_compress");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 4, resource: { buffer: parent } }],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      async encodeTriangleJaccard(encoder, { nVerts, rowPtr, colInd, triCountBuf, jaccardOut }) {
        const pipe = await getPipeline("graph", "graph_traverse", "triangle_jaccard_csr");
        const u = this._packG({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 4, resource: { buffer: triCountBuf } },
            { binding: 8, resource: { buffer: jaccardOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      _packGExt({ nVerts = 0, nnz = 0, paramU0 = 0, paramU1 = 0, alpha = 0.85, beta = 1.0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, nVerts, true); dv.setUint32(4, nnz, true);
        dv.setUint32(8, paramU0, true); dv.setUint32(12, paramU1, true);
        dv.setFloat32(16, alpha, true); dv.setFloat32(20, beta, true);
        dv.setFloat32(24, 0.0, true); dv.setFloat32(28, 0.0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /** GPU CSR Transpose (with optional `normalizeByOutDeg=true` to construct PageRank incoming-edge weights!). */
      async encodeCsrTranspose(encoder, { nRows, nCols = nRows, nnz, rowPtr, colInd, vals, tRowPtr, tColInd, tVals, normalizeByOutDeg = false }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const counts = device.createBuffer({ size: Math.max(16, (nCols + 1) * 4), usage: S });
        const cursors = device.createBuffer({ size: Math.max(16, nCols * 4), usage: S });
        const dummyVals = vals ? null : device.createBuffer({ size: Math.max(16, nnz * 4), usage: S });
        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(counts, 0, (nCols + 1) * 4);
          encoder.clearBuffer(cursors, 0, nCols * 4);
        }
        const pCnt = await getPipeline("graph", "graph_extended", "csr_transpose_count");
        const pFill = await getPipeline("graph", "graph_extended", "csr_transpose_fill");
        const uCnt = this._packGExt({ nVerts: nRows, nnz });
        const uFill = this._packGExt({ nVerts: nRows, nnz, paramU0: normalizeByOutDeg ? 1 : 0 });

        const bgCnt = device.createBindGroup({
          layout: pCnt.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uCnt } }, { binding: 2, resource: { buffer: colInd } },
            { binding: 7, resource: { buffer: counts } },
          ],
        });
        let pass = encoder.beginComputePass();
        pass.setPipeline(pCnt); pass.setBindGroup(0, bgCnt); pass.dispatchWorkgroups(Math.ceil(Math.max(nnz, 1) / 256)); pass.end();

        const hScan = await wg.core.encodeExclusiveScan(encoder, { n: nCols + 1, input: counts, output: tRowPtr });

        const bgFill = device.createBindGroup({
          layout: pFill.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uFill } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: vals ?? dummyVals } },
            { binding: 5, resource: { buffer: tVals } }, { binding: 6, resource: { buffer: tColInd } },
            { binding: 7, resource: { buffer: cursors } }, { binding: 8, resource: { buffer: tRowPtr } },
          ],
        });
        pass = encoder.beginComputePass();
        pass.setPipeline(pFill); pass.setBindGroup(0, bgFill); pass.dispatchWorkgroups(Math.ceil(nRows / 256)); pass.end();

        const cleanup = [uCnt, uFill, hScan, counts, cursors];
        if (dummyVals) cleanup.push(dummyVals);
        return makeCompositeHandle(cleanup);
      },

      /** Parallel Label Propagation Community Detection (LPA) step. */
      async encodeLpaStep(encoder, { nVerts, rowPtr, colInd, labelsIn, labelsOut, changed }) {
        const pipe = await getPipeline("graph", "graph_extended", "lpa_step");
        const u = this._packGExt({ nVerts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 6, resource: { buffer: labelsOut } },
            { binding: 7, resource: { buffer: changed } }, { binding: 8, resource: { buffer: labelsIn } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Double-buffered parallel k-Core peeling step. */
      async encodeKcoreStep(encoder, { nVerts, k, rowPtr, colInd, activeIn, activeOut, changed }) {
        const pipe = await getPipeline("graph", "graph_extended", "kcore_peel_step");
        const u = this._packGExt({ nVerts, paramU0: k });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 6, resource: { buffer: activeOut } },
            { binding: 7, resource: { buffer: changed } }, { binding: 8, resource: { buffer: activeIn } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Katz Centrality iteration: `c_out[v] = alpha * sum(w * c_in[nbr]) + beta`. */
      async encodeKatzStep(encoder, { nVerts, alpha = 0.1, beta = 1.0, rowPtr, colInd, edgeW, cIn, cOut, weighted = false }) {
        const pipe = await getPipeline("graph", "graph_extended", "katz_step");
        const u = this._packGExt({ nVerts, paramU0: weighted ? 1 : 0, alpha, beta });
        const wBuf = edgeW ?? cIn;
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: rowPtr } },
            { binding: 2, resource: { buffer: colInd } }, { binding: 3, resource: { buffer: wBuf } },
            { binding: 4, resource: { buffer: cIn } }, { binding: 5, resource: { buffer: cOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
        return u;
      },

      /** Turnkey full GPU Breadth-First Search until convergence (returns `{ levels }`). */
      async runBfs({ nVerts, source = 0, rowPtr, colInd, dist, parent, maxLevels = nVerts }) {
        const initDist = new Uint32Array(nVerts).fill(0xFFFFFFFF);
        initDist[source] = 0;
        const initPar = new Uint32Array(nVerts).fill(0xFFFFFFFF);
        initPar[source] = source;
        device.queue.writeBuffer(dist, 0, initDist);
        device.queue.writeBuffer(parent, 0, initPar);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let levels = 0;
        try {
          for (let lv = 0; lv < maxLevels; lv++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runBfs" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h = await this.encodeBfsStep(enc, { nVerts, level: lv, rowPtr, colInd, dist, parent, changed });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h.destroy();
            if (chg === 0) break;
            levels++;
          }
          return { levels };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
      },

      /** Turnkey full GPU Weighted Single-Source Shortest Paths (non-negative weights, returns `{ iterations }`). */
      async runSssp({ nVerts, source = 0, rowPtr, colInd, edgeW, dist, maxIters = nVerts }) {
        const initDist = new Float32Array(nVerts).fill(Infinity);
        initDist[source] = 0.0;
        device.queue.writeBuffer(dist, 0, initDist);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let iterations = 0;
        try {
          for (let it = 0; it < maxIters; it++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runSssp" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h = await this.encodeSsspStep(enc, { nVerts, rowPtr, colInd, edgeW, distU32: dist, changed });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h.destroy();
            iterations++;
            if (chg === 0) break;
          }
          return { iterations };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
      },

      /**
       * Turnkey GPU PageRank orchestrator with automatic GPU dangling-sink handling!
       * Pass `outRowPtr` (original outgoing CSR row pointers) to automatically collect & redistribute
       * dangling-sink probability mass 100% on GPU (ZERO CPU readbacks per iteration!).
       */
      async runPageRank({ nVerts, inRowPtr, inColInd, inWeights, outRowPtr, rankOut, alpha = 0.85, maxIters = 50 }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const rankA = device.createBuffer({ size: Math.max(16, nVerts * 4), usage: S });
        const rankB = device.createBuffer({ size: Math.max(16, nVerts * 4), usage: S });
        const initR = new Float32Array(nVerts).fill(1.0 / nVerts);
        device.queue.writeBuffer(rankA, 0, initR);

        const handles = [];
        let partBuf = null, infoBuf = null;
        try {
          const enc = device.createCommandEncoder({ label: "wgnum:runPageRank" });
          if (outRowPtr) {
            const wgD = Math.min(256, Math.max(1, Math.ceil(nVerts / 256)));
            partBuf = device.createBuffer({ size: wgD * 8, usage: S });
            infoBuf = device.createBuffer({ size: 16, usage: S });
            const [pSum, pFin, pPull] = await Promise.all([
              getPipeline("graph", "graph_extended", "pagerank_dangling_sum"),
              getPipeline("graph", "graph_extended", "pagerank_dangling_finalize"),
              getPipeline("graph", "graph_extended", "pagerank_pull_dangling"),
            ]);
            const uSum = this._packGExt({ nVerts, alpha });
            const uFin = this._packGExt({ nVerts, paramU0: wgD, alpha });
            handles.push(uSum, uFin);

            for (let it = 0; it < maxIters; it++) {
              const rIn = (it & 1) === 0 ? rankA : rankB;
              const rOut = (it & 1) === 0 ? rankB : rankA;
              const bgSum = device.createBindGroup({
                layout: pSum.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSum } }, { binding: 1, resource: { buffer: outRowPtr } },
                  { binding: 3, resource: { buffer: rIn } }, { binding: 5, resource: { buffer: partBuf } },
                ],
              });
              let pass = enc.beginComputePass();
              pass.setPipeline(pSum); pass.setBindGroup(0, bgSum); pass.dispatchWorkgroups(wgD); pass.end();

              const bgFin = device.createBindGroup({
                layout: pFin.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uFin } }, { binding: 3, resource: { buffer: partBuf } },
                  { binding: 5, resource: { buffer: infoBuf } },
                ],
              });
              pass = enc.beginComputePass();
              pass.setPipeline(pFin); pass.setBindGroup(0, bgFin); pass.dispatchWorkgroups(1); pass.end();

              const bgPull = device.createBindGroup({
                layout: pPull.getBindGroupLayout(0),
                entries: [
                  { binding: 0, resource: { buffer: uSum } }, { binding: 1, resource: { buffer: inRowPtr } },
                  { binding: 2, resource: { buffer: inColInd } }, { binding: 3, resource: { buffer: inWeights } },
                  { binding: 4, resource: { buffer: rIn } }, { binding: 5, resource: { buffer: rOut } },
                  { binding: 8, resource: { buffer: infoBuf } },
                ],
              });
              pass = enc.beginComputePass();
              pass.setPipeline(pPull); pass.setBindGroup(0, bgPull); pass.dispatchWorkgroups(Math.ceil(nVerts / 256)); pass.end();
            }
          } else {
            for (let it = 0; it < maxIters; it++) {
              const rIn = (it & 1) === 0 ? rankA : rankB;
              const rOut = (it & 1) === 0 ? rankB : rankA;
              handles.push(await this.encodePageRankStep(enc, {
                nVerts, alpha, rowPtr: inRowPtr, colInd: inColInd, edgeW: inWeights, rankIn: rIn, rankOut: rOut,
              }));
            }
          }
          const finalSrc = (maxIters & 1) === 0 ? rankA : rankB;
          enc.copyBufferToBuffer(finalSrc, 0, rankOut, 0, nVerts * 4);
          device.queue.submit([enc.finish()]);
          await device.queue.onSubmittedWorkDone();
          return { iterations: maxIters };
        } finally {
          for (const h of handles) h?.destroy?.();
          [rankA, rankB, partBuf, infoBuf].forEach((b) => b?.destroy?.());
        }
      },

      /** Turnkey Shiloach-Vishkin GPU Connected Components until convergence (returns `{ iterations }`). */
      async runConnectedComponents({ nVerts, rowPtr, colInd, parent, maxIters = 64 }) {
        const initP = new Uint32Array(nVerts);
        for (let i = 0; i < nVerts; i++) initP[i] = i;
        device.queue.writeBuffer(parent, 0, initP);
        const changed = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
        const rdChg = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let iterations = 0;
        try {
          for (let it = 0; it < maxIters; it++) {
            const enc = device.createCommandEncoder({ label: "wgnum:runConnectedComponents" });
            if (typeof enc.clearBuffer === "function") enc.clearBuffer(changed, 0, 4);
            const h1 = await this.encodeCcHook(enc, { nVerts, rowPtr, colInd, parent, changed });
            const h2 = await this.encodeCcCompress(enc, { nVerts, parent });
            enc.copyBufferToBuffer(changed, 0, rdChg, 0, 4);
            device.queue.submit([enc.finish()]);
            await rdChg.mapAsync(GPUMapMode.READ);
            const chg = new Uint32Array(rdChg.getMappedRange().slice(0))[0];
            rdChg.unmap();
            h1.destroy(); h2.destroy();
            iterations++;
            if (chg === 0) break;
          }
          return { iterations };
        } finally {
          changed.destroy(); rdChg.destroy();
        }
      },
    },

    /** Encode wgSPATIAL (cuSpatial / LBVH parity: Morton 3D, Karras LBVH, Exact k-NN, Radius Search, PIP, Haversine). */
    spatial: {
      _packSp({ nPts, nQueries = nPts, kNn = 8, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1], radius = 0.1 }) {
        const ab = new ArrayBuffer(64), dv = new DataView(ab);
        dv.setUint32(0, nPts, true); dv.setUint32(4, nQueries, true); dv.setUint32(8, kNn, true); dv.setUint32(12, 0, true);
        dv.setFloat32(16, bboxMin[0], true); dv.setFloat32(20, bboxMin[1], true); dv.setFloat32(24, bboxMin[2], true); dv.setFloat32(28, 0, true);
        dv.setFloat32(32, 1.0 / Math.max(bboxMax[0] - bboxMin[0], 1e-6), true);
        dv.setFloat32(36, 1.0 / Math.max(bboxMax[1] - bboxMin[1], 1e-6), true);
        dv.setFloat32(40, 1.0 / Math.max(bboxMax[2] - bboxMin[2], 1e-6), true);
        dv.setFloat32(44, 0, true);
        dv.setFloat32(48, radius * radius, true);
        return makeUniform(new Uint8Array(ab));
      },

      async encodeMorton3D(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "morton_encode_3d");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: opts.ptsIn } },
            { binding: 2, resource: { buffer: opts.keysOut } }, { binding: 3, resource: { buffer: opts.valsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nPts / 256)); pass.end();
        return u;
      },

      async encodeReorderInitLeaves(encoder, opts) {
        const pipe = await getPipeline("spatial", "lbvh_knn", "reorder_init_leaves");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: opts.ptsIn } },
            { binding: 3, resource: { buffer: opts.sortedIdx } }, { binding: 4, resource: { buffer: opts.ptsSorted } },
            { binding: 5, resource: { buffer: opts.nodes } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(opts.nPts / 256)); pass.end();
        return u;
      },

      async encodeLbvhBuild(encoder, opts) {
        if (opts.nPts <= 1) return { destroy() {} };
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_build_karras");
        const u = this._packSp(opts);
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: opts.sortedKeys } },
            { binding: 5, resource: { buffer: opts.nodes } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil((opts.nPts - 1) / 256)); pass.end();
        return u;
      },

      async encodeLbvhRefitWaves(encoder, opts) {
        if (opts.nPts <= 1) return { destroy() {} };
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_refit_wave");
        const u = this._packSp(opts);
        const flagBytes = Math.max(16, (opts.nPts - 1) * 4);
        const tmpA = opts.readyA ? null : device.createBuffer({ size: flagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const tmpB = opts.readyB ? null : device.createBuffer({ size: flagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const rA = opts.readyA ?? tmpA;
        const rB = opts.readyB ?? tmpB;
        if (typeof encoder.clearBuffer === "function") {
          encoder.clearBuffer(rA, 0, flagBytes);
        }
        const layout = pipe.getBindGroupLayout(0);
        const bgAB = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 9, resource: { buffer: rA } }, { binding: 10, resource: { buffer: rB } },
          ],
        });
        const bgBA = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 9, resource: { buffer: rB } }, { binding: 10, resource: { buffer: rA } },
          ],
        });
        // Worst-case Karras LBVH depth is min(nPts - 1, 64) (30-bit Morton + up to 32-bit index tie-break)
        const waves = opts.waves ?? Math.min(Math.max(opts.nPts - 1, 1), 64);
        const wg = Math.ceil((opts.nPts - 1) / 256);
        for (let w = 0; w < waves; w++) {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe); pass.setBindGroup(0, (w & 1) === 0 ? bgAB : bgBA); pass.dispatchWorkgroups(wg); pass.end();
        }
        if (tmpA || tmpB) {
          const origDestroy = u.destroy.bind(u);
          u.destroy = () => { origDestroy(); tmpA?.destroy(); tmpB?.destroy(); };
        }
        return u;
      },

      async encodeLbvhKnn8(encoder, opts) {
        const nQueries = opts.nQueries ?? opts.nPts;
        const kNn = opts.kNn ?? 8;
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 8) {
          throw new RangeError(`encodeLbvhKnn8: kNn must be an integer in 1..8 (got ${kNn})`);
        }
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_knn8_query");
        const u = this._packSp({ ...opts, nQueries, kNn });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.knnIdx } },
            { binding: 8, resource: { buffer: opts.knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      async encodeLbvhRadiusCount(encoder, opts) {
        const nQueries = opts.nQueries ?? opts.nPts;
        const pipe = await getPipeline("spatial", "lbvh_knn", "lbvh_radius_count");
        const u = this._packSp({ ...opts, nQueries });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: opts.nodes } },
            { binding: 6, resource: { buffer: opts.queries } }, { binding: 7, resource: { buffer: opts.countsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      async encodePointInPolygon(encoder, { nPts, nVerts, pts, poly, outU32 }) {
        const pipe = await getPipeline("spatial", "geo_ops", "point_in_polygon");
        const u = makeUniform(new Uint32Array([nPts, nVerts, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: pts } },
            { binding: 2, resource: { buffer: poly } }, { binding: 3, resource: { buffer: outU32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      async encodeHaversineKm(encoder, { nPts, ptsA, ptsB, outF32 }) {
        const pipe = await getPipeline("spatial", "geo_ops", "haversine_km");
        const u = makeUniform(new Uint32Array([nPts, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: ptsA } },
            { binding: 2, resource: { buffer: ptsB } }, { binding: 4, resource: { buffer: outF32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      _packSpExt({ p0 = 0, p1 = 0, p2 = 0, p3 = 0, f0 = 0 }) {
        const ab = new ArrayBuffer(32), dv = new DataView(ab);
        dv.setUint32(0, p0, true); dv.setUint32(4, p1, true); dv.setUint32(8, p2, true); dv.setUint32(12, p3, true);
        dv.setFloat32(16, f0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /**
       * Turnkey 1-call Karras (2012) LBVH Builder:
       * Morton3D -> 30-bit Radix Sort KV -> Reorder & Init Leaves -> Karras Build -> Race-Free Double-Buffered Refit!
       */
      async buildLbvh(encoder, { nPts, ptsIn, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1], keysOut, valsOut, ptsSorted, nodes, waves }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const kBuf = keysOut ?? device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const vBuf = valsOut ?? device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const kTmp = device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const vTmp = device.createBuffer({ size: Math.max(16, nPts * 4), usage: S });
        const pSort = ptsSorted ?? device.createBuffer({ size: Math.max(16, nPts * 16), usage: S });
        const cleanup = [kTmp, vTmp];
        if (!keysOut) cleanup.push(kBuf);
        if (!valsOut) cleanup.push(vBuf);
        if (!ptsSorted) cleanup.push(pSort);

        cleanup.push(await this.encodeMorton3D(encoder, { nPts, bboxMin, bboxMax, ptsIn, keysOut: kBuf, valsOut: vBuf }));
        cleanup.push(await wg.core.encodeRadixSortKV(encoder, { n: nPts, keysIn: kBuf, valsIn: vBuf, keysTmp: kTmp, valsTmp: vTmp, bits: 30 }));
        cleanup.push(await this.encodeReorderInitLeaves(encoder, { nPts, ptsIn, sortedIdx: vBuf, ptsSorted: pSort, nodes }));
        cleanup.push(await this.encodeLbvhBuild(encoder, { nPts, sortedKeys: kBuf, nodes }));
        cleanup.push(await this.encodeLbvhRefitWaves(encoder, { nPts, nodes, waves }));
        return makeCompositeHandle(cleanup);
      },

      /** Pass 2 of fixed-radius CSR neighbor-list extraction (writes `nbrIdx` & `nbrD2` using scanned `offsets`). */
      async encodeLbvhRadiusFill(encoder, { nPts, nQueries = nPts, radius, nodes, queries, offsets, maxOut, nbrIdx, nbrD2 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "lbvh_radius_fill");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p3: maxOut, f0: radius * radius });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: nodes } },
            { binding: 2, resource: { buffer: queries } }, { binding: 3, resource: { buffer: offsets } },
            { binding: 7, resource: { buffer: nbrIdx } }, { binding: 8, resource: { buffer: nbrD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /**
       * Turnkey exact fixed-radius CSR neighbor-list query (Baysor / SPH / molecular cutoffs!).
       * Runs `lbvh_radius_count -> exclusive scan -> allocate exact CSR -> lbvh_radius_fill`.
       * Returns `{ offsets, nbrIdx, nbrD2, totalEdges }` (caller destroys returned buffers).
       */
      async queryRadiusLists({ nPts, nQueries = nPts, radius, nodes, queries }) {
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const counts = device.createBuffer({ size: Math.max(16, (nQueries + 1) * 4), usage: S });
        const offsets = device.createBuffer({ size: Math.max(16, (nQueries + 1) * 4), usage: S });
        const rdTot = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let h1 = null, h2 = null, h3 = null;
        try {
          const enc1 = device.createCommandEncoder({ label: "wgnum:queryRadiusLists_count" });
          if (typeof enc1.clearBuffer === "function") enc1.clearBuffer(counts, 0, (nQueries + 1) * 4);
          h1 = await this.encodeLbvhRadiusCount(enc1, { nPts, nQueries, radius, nodes, queries, countsOut: counts });
          h2 = await wg.core.encodeExclusiveScan(enc1, { n: nQueries + 1, input: counts, output: offsets });
          enc1.copyBufferToBuffer(offsets, nQueries * 4, rdTot, 0, 4);
          device.queue.submit([enc1.finish()]);

          await rdTot.mapAsync(GPUMapMode.READ);
          const totalEdges = new Uint32Array(rdTot.getMappedRange().slice(0))[0];
          rdTot.unmap();

          const nbrIdx = device.createBuffer({ size: Math.max(16, totalEdges * 4), usage: S });
          const nbrD2 = device.createBuffer({ size: Math.max(16, totalEdges * 4), usage: S });
          if (totalEdges > 0) {
            const enc2 = device.createCommandEncoder({ label: "wgnum:queryRadiusLists_fill" });
            h3 = await this.encodeLbvhRadiusFill(enc2, { nPts, nQueries, radius, nodes, queries, offsets, maxOut: totalEdges, nbrIdx, nbrD2 });
            device.queue.submit([enc2.finish()]);
            await device.queue.onSubmittedWorkDone();
          }
          return { offsets, nbrIdx, nbrD2, totalEdges };
        } finally {
          [h1, h2, h3, counts, rdTot].forEach((b) => b?.destroy?.());
        }
      },

      /** Exact priority-order LBVH k-NN for `k = 1..32`! */
      async encodeLbvhKnn32(encoder, { nPts, nQueries = nPts, kNn = 16, nodes, queries, knnIdx, knnD2 }) {
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 32) {
          throw new RangeError(`encodeLbvhKnn32: kNn must be in 1..32 (got ${kNn})`);
        }
        const pipe = await getPipeline("spatial", "spatial_extended", "lbvh_knn32_query");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p2: kNn });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: nodes } },
            { binding: 2, resource: { buffer: queries } }, { binding: 7, resource: { buffer: knnIdx } },
            { binding: 8, resource: { buffer: knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /** Exact high-dimensional Euclidean k-NN (`dim = 1..128`, `kNn = 1..32`) for Gaia 5D/6D & embeddings! */
      async encodeKnnNd(encoder, { nPts, nQueries = nPts, dim, kNn = 8, refPts, queryPts, knnIdx, knnD2 }) {
        if (!Number.isInteger(dim) || dim < 1 || dim > 128) throw new RangeError(`encodeKnnNd: dim must be in 1..128 (got ${dim})`);
        if (!Number.isInteger(kNn) || kNn < 1 || kNn > 32) throw new RangeError(`encodeKnnNd: kNn must be in 1..32 (got ${kNn})`);
        const pipe = await getPipeline("spatial", "spatial_extended", "knn_nd_exact");
        const u = this._packSpExt({ p0: nPts, p1: nQueries, p2: kNn, p3: dim });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: refPts } },
            { binding: 6, resource: { buffer: queryPts } }, { binding: 7, resource: { buffer: knnIdx } },
            { binding: 8, resource: { buffer: knnD2 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nQueries / 256)); pass.end();
        return u;
      },

      /** Multi-polygon with holes point-in-polygon (even-odd parity across CSR rings per polygon). */
      async encodePointInMultiPolygon(encoder, { nPts, nPolys, pts, verts, polyRingOff, ringVertOff, outU32 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "point_in_multipolygon");
        const u = this._packSpExt({ p0: nPts, p1: nPolys });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 3, resource: { buffer: polyRingOff } },
            { binding: 4, resource: { buffer: ringVertOff } }, { binding: 5, resource: { buffer: pts } },
            { binding: 6, resource: { buffer: verts } }, { binding: 7, resource: { buffer: outU32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      /** True ellipsoidal WGS-84 Vincenty inverse geodesic distance (km, `a=6378.137, f=1/298.257223563`). */
      async encodeWgs84VincentyKm(encoder, { nPts, ptsA, ptsB, outF32 }) {
        const pipe = await getPipeline("spatial", "spatial_extended", "wgs84_vincenty_km");
        const u = this._packSpExt({ p0: nPts });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } }, { binding: 5, resource: { buffer: ptsA } },
            { binding: 6, resource: { buffer: ptsB } }, { binding: 8, resource: { buffer: outF32 } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(nPts / 256)); pass.end();
        return u;
      },

      // ---------------- General-Purpose Pure-WGSL Triangle BVH Raytracing ----------------

      _packRt({ nTris, nRays = 0, vertexStride = 3, flags = 0, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1] }) {
        const ab = new ArrayBuffer(48), dv = new DataView(ab);
        dv.setUint32(0, nTris, true);
        dv.setUint32(4, nRays, true);
        dv.setUint32(8, vertexStride, true);
        dv.setUint32(12, flags, true);
        dv.setFloat32(16, bboxMin[0], true);
        dv.setFloat32(20, bboxMin[1], true);
        dv.setFloat32(24, bboxMin[2], true);
        dv.setFloat32(28, 0, true);
        dv.setFloat32(32, 1.0 / Math.max(bboxMax[0] - bboxMin[0], 1e-6), true);
        dv.setFloat32(36, 1.0 / Math.max(bboxMax[1] - bboxMin[1], 1e-6), true);
        dv.setFloat32(40, 1.0 / Math.max(bboxMax[2] - bboxMin[2], 1e-6), true);
        dv.setFloat32(44, 0, true);
        return makeUniform(new Uint8Array(ab));
      },

      /**
       * Allocate reusable GPU buffers for a triangle BVH (`nodes`, `tris`, plus double-buffered
       * `readyA`/`readyB` refit flags so per-frame animated refits perform ZERO storage allocations!).
       */
      allocTriangleBvh(nTris) {
        const sz = bvhBufferSizes(nTris);
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const nodes = device.createBuffer({ label: "wgnum:rt_bvh_nodes", size: sz.nodeBytes, usage: S });
        const tris = device.createBuffer({ label: "wgnum:rt_bvh_tris", size: sz.triBytes, usage: S });
        const readyA = device.createBuffer({ label: "wgnum:rt_bvh_readyA", size: sz.refitFlagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const readyB = device.createBuffer({ label: "wgnum:rt_bvh_readyB", size: sz.refitFlagBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        return {
          nTris,
          nodeCount: sz.nodeCount,
          nodes,
          tris,
          readyA,
          readyB,
          destroy() {
            nodes.destroy();
            tris.destroy();
            readyA.destroy();
            readyB.destroy();
          },
        };
      },

      /** Step 1 of triangle BVH build: compute 30-bit Morton codes for triangle AABB centroids. */
      async encodeTriMorton(encoder, { nTris, vertices, indices = null, vertexStride = 3, bboxMin = [0, 0, 0], bboxMax = [1, 1, 1], keysOut, valsOut }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`encodeTriMorton: invalid nTris (${nTris})`);
        if (!Number.isInteger(vertexStride) || vertexStride < 3) throw new RangeError(`encodeTriMorton: vertexStride must be >= 3 (got ${vertexStride})`);
        if (nTris === 0) return { destroy() {} };
        const pipe = await getPipeline("spatial", "bvh_raytrace", "tri_morton_encode");
        const u = this._packRt({ nTris, vertexStride, flags: indices ? 1 : 0, bboxMin, bboxMax });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: vertices } },
            { binding: 2, resource: { buffer: indices ?? getDummyU32() } },
            { binding: 3, resource: { buffer: keysOut } },
            { binding: 4, resource: { buffer: valsOut } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nTris / 256));
        pass.end();
        return u;
      },

      /** Step 3 of triangle BVH build: pack leaf-ordered `PackedTri` and initialize leaf + internal BVH nodes. */
      async encodeTriReorderInitLeaves(encoder, { nTris, vertices, indices = null, vertexStride = 3, sortedIdx, nodes, tris }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`encodeTriReorderInitLeaves: invalid nTris (${nTris})`);
        if (!Number.isInteger(vertexStride) || vertexStride < 3) throw new RangeError(`encodeTriReorderInitLeaves: vertexStride must be >= 3 (got ${vertexStride})`);
        if (nTris === 0) return { destroy() {} };
        const pipe = await getPipeline("spatial", "bvh_raytrace", "tri_reorder_init_leaves");
        const u = this._packRt({ nTris, vertexStride, flags: indices ? 1 : 0 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: vertices } },
            { binding: 2, resource: { buffer: indices ?? getDummyU32() } },
            { binding: 4, resource: { buffer: sortedIdx } },
            { binding: 5, resource: { buffer: nodes } },
            { binding: 6, resource: { buffer: tris } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nTris / 256));
        pass.end();
        return u;
      },

      /** Update `PackedTri` edges and leaf AABBs in place for animated/deforming meshes (no topology rebuild!). */
      async encodeTriRefitLeaves(encoder, { nTris, vertices, indices = null, vertexStride = 3, nodes, tris }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`encodeTriRefitLeaves: invalid nTris (${nTris})`);
        if (!Number.isInteger(vertexStride) || vertexStride < 3) throw new RangeError(`encodeTriRefitLeaves: vertexStride must be >= 3 (got ${vertexStride})`);
        if (nTris === 0) return { destroy() {} };
        const pipe = await getPipeline("spatial", "bvh_raytrace", "tri_refit_leaves");
        const u = this._packRt({ nTris, vertexStride, flags: indices ? 1 : 0 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 1, resource: { buffer: vertices } },
            { binding: 2, resource: { buffer: indices ?? getDummyU32() } },
            { binding: 5, resource: { buffer: nodes } },
            { binding: 6, resource: { buffer: tris } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nTris / 256));
        pass.end();
        return u;
      },

      /**
       * Turnkey 1-call GPU Triangle BVH Builder (Karras 2012 LBVH + Race-Free Double-Buffered AABB Refit):
       * `tri_morton_encode -> 30-bit radix_sort_kv -> tri_reorder_init_leaves -> lbvh_build_karras -> lbvh_refit_wave`.
       * Supports tightly-packed xyz (`vertexStride = 3`, Three.js `BufferGeometry.attributes.position` directly!)
       * or padded `vec4` (`vertexStride = 4`), indexed (`indices`) or non-indexed meshes.
       * Returned handle destroys temporary build scratch buffers only (never `nodes`/`tris`/`readyA`/`readyB`).
       */
      async buildTriangleBvh(encoder, {
        nTris, vertices, indices = null, vertexStride = 3,
        bboxMin = [0, 0, 0], bboxMax = [1, 1, 1],
        nodes, tris, keysOut, valsOut, readyA, readyB, waves,
      }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`buildTriangleBvh: invalid nTris (${nTris})`);
        if (!Number.isInteger(vertexStride) || vertexStride < 3) throw new RangeError(`buildTriangleBvh: vertexStride must be >= 3 (got ${vertexStride})`);
        if (nTris === 0) return { destroy() {} };
        const sz = bvhBufferSizes(nTris);
        assertMinBufSize("buildTriangleBvh", "nodes", nodes, sz.nodeBytes);
        assertMinBufSize("buildTriangleBvh", "tris", tris, sz.triBytes);

        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const cleanup = [];
        const kBuf = keysOut ?? allocScratch(cleanup, Math.max(16, nTris * 4), S);
        const vBuf = valsOut ?? allocScratch(cleanup, Math.max(16, nTris * 4), S);

        cleanup.push(await this.encodeTriMorton(encoder, { nTris, vertices, indices, vertexStride, bboxMin, bboxMax, keysOut: kBuf, valsOut: vBuf }));
        if (nTris >= 2) {
          const kTmp = allocScratch(cleanup, Math.max(16, nTris * 4), S);
          const vTmp = allocScratch(cleanup, Math.max(16, nTris * 4), S);
          cleanup.push(await wg.core.encodeRadixSortKV(encoder, { n: nTris, keysIn: kBuf, valsIn: vBuf, keysTmp: kTmp, valsTmp: vTmp, bits: 30 }));
        }
        cleanup.push(await this.encodeTriReorderInitLeaves(encoder, { nTris, vertices, indices, vertexStride, sortedIdx: vBuf, nodes, tris }));
        if (nTris >= 2) {
          cleanup.push(await this.encodeLbvhBuild(encoder, { nPts: nTris, sortedKeys: kBuf, nodes }));
          cleanup.push(await this.encodeLbvhRefitWaves(encoder, { nPts: nTris, nodes, readyA, readyB, waves }));
        }
        return makeCompositeHandle(cleanup);
      },

      /**
       * Fast animated / deforming triangle BVH refit (zero radix sort, zero topology rebuild!).
       * Updates `PackedTri` geometry and refits all internal AABBs bottom-up in place.
       * Pass reusable `readyA` & `readyB` (from `allocTriangleBvh`) for zero storage allocations per frame!
       */
      async refitTriangleBvh(encoder, { nTris, vertices, indices = null, vertexStride = 3, nodes, tris, readyA, readyB, waves }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`refitTriangleBvh: invalid nTris (${nTris})`);
        if (!Number.isInteger(vertexStride) || vertexStride < 3) throw new RangeError(`refitTriangleBvh: vertexStride must be >= 3 (got ${vertexStride})`);
        if (nTris === 0) return { destroy() {} };
        const sz = bvhBufferSizes(nTris);
        assertMinBufSize("refitTriangleBvh", "nodes", nodes, sz.nodeBytes);
        assertMinBufSize("refitTriangleBvh", "tris", tris, sz.triBytes);

        const cleanup = [];
        cleanup.push(await this.encodeTriRefitLeaves(encoder, { nTris, vertices, indices, vertexStride, nodes, tris }));
        if (nTris >= 2) {
          cleanup.push(await this.encodeLbvhRefitWaves(encoder, { nPts: nTris, nodes, readyA, readyB, waves }));
        }
        return makeCompositeHandle(cleanup);
      },

      /**
       * Batch closest-hit raytracing over a `wgnum` triangle BVH.
       * `rays`: `Ray[nRays]` (`32 B` each: `[ox, oy, oz, tMin, dx, dy, dz, tMax]`).
       * `hits`: `RayHit[nRays]` (`16 B` each: `[t: f32, primId: u32 (0xFFFFFFFF on miss), u: f32, v: f32]`).
       */
      async encodeTraceClosest(encoder, { nTris, nRays, nodes, tris, rays, hits, cullBackface = false }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`encodeTraceClosest: invalid nTris (${nTris})`);
        if (!Number.isInteger(nRays) || nRays < 0) throw new RangeError(`encodeTraceClosest: invalid nRays (${nRays})`);
        if (nRays === 0) return { destroy() {} };
        const sz = bvhBufferSizes(nTris);
        assertMinBufSize("encodeTraceClosest", "nodes", nodes, sz.nodeBytes);
        assertMinBufSize("encodeTraceClosest", "tris", tris, sz.triBytes);
        assertMinBufSize("encodeTraceClosest", "rays", rays, nRays * 32);
        assertMinBufSize("encodeTraceClosest", "hits", hits, nRays * 16);

        const pipe = await getPipeline("spatial", "bvh_raytrace", "bvh_trace_closest");
        const u = this._packRt({ nTris, nRays, flags: cullBackface ? 1 : 0 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 7, resource: { buffer: nodes } },
            { binding: 8, resource: { buffer: tris } },
            { binding: 9, resource: { buffer: rays } },
            { binding: 10, resource: { buffer: hits } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nRays / 64));
        pass.end();
        return u;
      },

      /**
       * Batch any-hit occlusion raytracing (early-out shadow rays, ambient occlusion, line-of-sight).
       * `rays`: `Ray[nRays]` (`32 B` each: `[ox, oy, oz, tMin, dx, dy, dz, tMax]`).
       * `occluded`: `u32[nRays]` (`1u` if any triangle blocks `[tMin, tMax]`, `0u` if clear/lit).
       */
      async encodeTraceOccluded(encoder, { nTris, nRays, nodes, tris, rays, occluded, cullBackface = false }) {
        if (!Number.isInteger(nTris) || nTris < 0) throw new RangeError(`encodeTraceOccluded: invalid nTris (${nTris})`);
        if (!Number.isInteger(nRays) || nRays < 0) throw new RangeError(`encodeTraceOccluded: invalid nRays (${nRays})`);
        if (nRays === 0) return { destroy() {} };
        const sz = bvhBufferSizes(nTris);
        assertMinBufSize("encodeTraceOccluded", "nodes", nodes, sz.nodeBytes);
        assertMinBufSize("encodeTraceOccluded", "tris", tris, sz.triBytes);
        assertMinBufSize("encodeTraceOccluded", "rays", rays, nRays * 32);
        assertMinBufSize("encodeTraceOccluded", "occluded", occluded, nRays * 4);

        const pipe = await getPipeline("spatial", "bvh_raytrace", "bvh_trace_occluded");
        const u = this._packRt({ nTris, nRays, flags: cullBackface ? 1 : 0 });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: u } },
            { binding: 7, resource: { buffer: nodes } },
            { binding: 8, resource: { buffer: tris } },
            { binding: 9, resource: { buffer: rays } },
            { binding: 11, resource: { buffer: occluded } },
          ],
        });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        dispatchLinear(pass, Math.ceil(nRays / 64));
        pass.end();
        return u;
      },
    },
  };
  return wg;
}
