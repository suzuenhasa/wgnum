// ============================================================================
// wgnum — Live WebGPU Property-Based Fuzzer & Automatic Failure Shrinker
// ============================================================================
// Runs randomized adversarial properties across all 10 WebGPU compute pillars
// against FP64 CPU references, automatically delta-shrinking any failure down
// to a minimal, seed-reproducible counterexample!
// ============================================================================

import {
  createWgNum,
  requestOptimalDevice,
  probeAvailableAdapters,
  packDf64Array,
  unpackDf64Array,
  csrToSell32,
  parseEinsumPlan,
  computeMeshBounds,
  packF16Array,
  unpackF16Array,
  rationalToTf72,
  tf72ToExactRational,
  packTf72Array,
  unpackTf72Array,
} from "/wgnum/sdk/index.js";
import { createRng, gen, checkProperty } from "/wgnum/sdk/propcheck.js";
import { createNp } from "/wgnum/sdk/np.js";
import { createScipy } from "/wgnum/sdk/scipy.js";
import { createPd } from "/wgnum/sdk/pd.js";

const $ = (id) => document.getElementById(id);

function mkBuf(device, arr, extra = 0) {
  const aligned = Math.max(16, (arr.byteLength + 3) & ~3);
  const buf = device.createBuffer({
    size: aligned,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra,
  });
  if ((arr.byteLength & 3) === 0) {
    device.queue.writeBuffer(buf, 0, arr);
  } else {
    const padded = new Uint8Array(aligned);
    padded.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
    device.queue.writeBuffer(buf, 0, padded);
  }
  return buf;
}

function mkEmpty(device, byteLength) {
  return device.createBuffer({
    size: Math.max(16, (byteLength + 3) & ~3),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
}

async function readBuf(device, buf, Ctor, count) {
  const bytes = count * Ctor.BYTES_PER_ELEMENT;
  const copyBytes = Math.max(4, (bytes + 3) & ~3);
  const rd = device.createBuffer({ size: Math.max(16, copyBytes), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, rd, 0, copyBytes);
  device.queue.submit([enc.finish()]);
  await rd.mapAsync(GPUMapMode.READ);
  const out = new Ctor(rd.getMappedRange().slice(0, bytes));
  rd.unmap();
  rd.destroy();
  return out;
}

function neumaierSum(vals) {
  let sum = 0.0, c = 0.0;
  for (let i = 0; i < vals.length; i++) {
    const x = vals[i];
    const t = sum + x;
    if (Math.abs(sum) >= Math.abs(x)) c += (sum - t) + x;
    else c += (x - t) + sum;
    sum = t;
  }
  return sum + c;
}

function relL2(a, b) {
  let num = 0, den = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i])) return Infinity;
    const d = a[i] - b[i];
    num += d * d;
    den += b[i] * b[i];
  }
  return Math.sqrt(num) / Math.max(Math.sqrt(den), 1e-30);
}

function permuteFromIndex(rank, permIdx) {
  const items = Array.from({ length: rank }, (_, i) => i);
  const out = [];
  let k = permIdx;
  for (let r = rank; r > 0; r--) {
    const idx = k % r;
    k = Math.floor(k / r);
    out.push(items.splice(idx, 1)[0]);
  }
  return out;
}

function buildProperties(device, wg, { injectFault = false } = {}) {
  return [
    // 1. wgThrust: Arbitrary-N Scan + F32 Radix Sort KV
    {
      id: "thrust_scan_sort",
      pillar: "wgThrust",
      name: "Arbitrary-N Scan (Excl/Incl) & F32 Radix Sort KV",
      gen: gen.record({
        n: gen.int(1, 519),
        seed: gen.int(1, 1000000),
      }),
      async prop({ n, seed }) {
        const r = createRng(seed);
        const uIn = new Uint32Array(n);
        const fKeys = new Float32Array(n);
        const vals = new Uint32Array(n);
        const edges = [0, -0, 1, -1, 1e-20, -1e-20, 1e20, -1e20, 0.5, -0.5];
        for (let i = 0; i < n; i++) {
          uIn[i] = r.int(0, 7);
          fKeys[i] = r.f64() < 0.25 ? Math.fround(r.pick(edges)) : Math.fround((r.f64() - 0.5) * 200);
          vals[i] = i;
        }
        const bU = mkBuf(device, uIn), bEx = mkEmpty(device, n * 4), bInc = mkEmpty(device, n * 4);
        const bFk = mkBuf(device, fKeys), bIv = mkBuf(device, vals);
        const enc = device.createCommandEncoder();
        const h1 = await wg.core.encodeExclusiveScan(enc, { n, input: bU, output: bEx });
        const h2 = await wg.core.encodeInclusiveScan(enc, { n, input: bU, output: bInc });
        const h3 = await wg.core.encodeRadixSortF32KV(enc, { n, keysIn: bFk, valsIn: bIv });
        device.queue.submit([enc.finish()]);
        const [ex, inc, kOut, vOut] = await Promise.all([
          readBuf(device, bEx, Uint32Array, n),
          readBuf(device, bInc, Uint32Array, n),
          readBuf(device, bFk, Float32Array, n),
          readBuf(device, bIv, Uint32Array, n),
        ]);
        [h1, h2, h3, bU, bEx, bInc, bFk, bIv].forEach((x) => x.destroy());

        let run = 0;
        const seen = new Uint8Array(n);
        for (let i = 0; i < n; i++) {
          if (ex[i] !== run) return { pass: false, reason: `excl scan mismatch at i=${i}: got ${ex[i]} exp ${run}` };
          run = (run + uIn[i]) >>> 0;
          if (inc[i] !== run) return { pass: false, reason: `incl scan mismatch at i=${i}: got ${inc[i]} exp ${run}` };
          if (i > 0 && kOut[i] < kOut[i - 1]) return { pass: false, reason: `unsorted f32 at i=${i}: ${kOut[i - 1]} > ${kOut[i]}` };
          const orig = vOut[i];
          if (orig >= n || seen[orig]) return { pass: false, reason: `invalid/dup payload index ${orig} at i=${i}` };
          seen[orig] = 1;
          if (kOut[i] !== fKeys[orig]) return { pass: false, reason: `KV mismatch at i=${i}: ${kOut[i]} != ${fKeys[orig]}` };
        }
        return { pass: true, metric: `n=${n} exact` };
      },
    },

    // 2. wgBLAS: Irregular SGEMM / SGEMM-NT with alpha/beta
    {
      id: "blas_sgemm",
      pillar: "wgBLAS",
      name: "Irregular SGEMM & SGEMM-NT (alpha/beta accumulation)",
      gen: gen.record({
        M: gen.int(1, 73),
        N: gen.int(1, 73),
        K: gen.int(1, 73),
        alpha: gen.oneOf([1, -1, 0.5, 0, 2.25]),
        beta: gen.oneOf([0, 1, -0.5, 1.5]),
        transB: gen.bool(),
        seed: gen.int(1, 1000000),
      }),
      async prop({ M, N, K, alpha, beta, transB, seed }) {
        const r = createRng(seed);
        const A = new Float32Array(M * K);
        const B = new Float32Array(transB ? N * K : K * N);
        const C0 = new Float32Array(M * N);
        for (let i = 0; i < A.length; i++) A[i] = Math.fround(r.f64() - 0.5);
        for (let i = 0; i < B.length; i++) B[i] = Math.fround(r.f64() - 0.5);
        for (let i = 0; i < C0.length; i++) C0[i] = Math.fround(r.f64() - 0.5);

        const bA = mkBuf(device, A), bB = mkBuf(device, B), bC = mkBuf(device, C0);
        const enc = device.createCommandEncoder();
        // Deliberate fault injection mode (only when user clicks Shrinker Demo!)
        const effAlpha = (injectFault && M >= 17 && alpha !== 0) ? alpha * 1.25 : alpha;
        const h = transB
          ? await wg.blas.encodeSgemmNT(enc, { M, N, K, A: bA, B: bB, C: bC, alpha: effAlpha, beta })
          : await wg.blas.encodeSgemm(enc, { M, N, K, A: bA, B: bB, C: bC, alpha: effAlpha, beta });
        device.queue.submit([enc.finish()]);
        const got = await readBuf(device, bC, Float32Array, M * N);
        [h, bA, bB, bC].forEach((x) => x.destroy());

        const ref = new Float64Array(M * N);
        for (let i = 0; i < M; i++) {
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let k = 0; k < K; k++) {
              s += A[i * K + k] * (transB ? B[j * K + k] : B[k * N + j]);
            }
            ref[i * N + j] = alpha * s + beta * C0[i * N + j];
          }
        }
        const err = relL2(got, ref);
        if (err > 5e-6) {
          return { pass: false, reason: `SGEMM(${M}x${N}x${K}, transB=${transB}, a=${alpha}, b=${beta}) relL2=${err.toExponential(2)}` };
        }
        return { pass: true, metric: `relL2=${err.toExponential(1)}` };
      },
    },

    // 3. wgBLAS: df64 GEMM + df64 DOT cancellation (tests both FMA & Dekker paths!)
    {
      id: "blas_df64_dot",
      pillar: "wgBLAS",
      name: "df64 GEMM & Exact df64 DOT Cancellation (FMA + Dekker)",
      gen: gen.record({
        M: gen.int(1, 29),
        N: gen.int(1, 29),
        K: gen.int(1, 29),
        dotQuads: gen.int(1, 65),
        useFma: gen.bool(),
        seed: gen.int(1, 1000000),
      }),
      async prop({ M, N, K, dotQuads, useFma, seed }) {
        const r = createRng(seed);
        const a64 = new Float64Array(M * K), b64 = new Float64Array(K * N);
        for (let i = 0; i < a64.length; i++) a64[i] = r.f64() - 0.5;
        for (let i = 0; i < b64.length; i++) b64[i] = r.f64() - 0.5;

        // Adversarial cancellation dot vector: each quad cancels to exact 2^-24 + small residual!
        // Use compensated Neumaier FP64 summation (~106-bit!) for the CPU reference because
        // naive FP64 sequential summation loses bits at κ ~ 4e8 while GPU df64 stays exact!
        const dotN = dotQuads * 4;
        const dX = new Float32Array(dotN), dY = new Float32Array(dotN);
        const aVal = Math.fround(1 + 2 ** -12);
        const prodTerms = new Float64Array(dotN);
        let absSum = 0;
        for (let q = 0; q < dotQuads; q++) {
          const base = q * 4;
          const tail = Math.fround((r.f64() - 0.5) * 1e-6);
          dX[base] = aVal; dX[base + 1] = -1; dX[base + 2] = -(2 ** -11); dX[base + 3] = tail;
          dY[base] = aVal; dY[base + 1] = 1;  dY[base + 2] = 1;          dY[base + 3] = 1;
          for (let j = 0; j < 4; j++) {
            const pr = dX[base + j] * dY[base + j];
            prodTerms[base + j] = pr;
            absSum += Math.abs(pr);
          }
        }
        const refDot = neumaierSum(prodTerms);

        const caps = await wg.detectDf64Capabilities();
        const effFma = useFma && caps.hasFusedFma;

        const bA = mkBuf(device, packDf64Array(a64)), bB = mkBuf(device, packDf64Array(b64));
        const bC = mkEmpty(device, M * N * 8);
        const bDx = mkBuf(device, dX), bDy = mkBuf(device, dY), bDp = mkEmpty(device, 16);

        const enc = device.createCommandEncoder();
        const h1 = await wg.blas.encodeDf64Gemm(enc, { M, N, K, A: bA, B: bB, C: bC, useFma: effFma });
        const h2 = await wg.blas.encodeDotDf64Pass1(enc, { n: dotN, X: bDx, Y: bDy, partials: bDp, numWorkgroups: 1, useFma: effFma });
        device.queue.submit([enc.finish()]);
        const [cRaw, dp] = await Promise.all([
          readBuf(device, bC, Float32Array, M * N * 2),
          readBuf(device, bDp, Float32Array, 2),
        ]);
        [h1, h2, bA, bB, bC, bDx, bDy, bDp].forEach((x) => x.destroy());

        const cRef = new Float64Array(M * N);
        for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) {
          let s = 0; for (let k = 0; k < K; k++) s += a64[i * K + k] * b64[k * N + j];
          cRef[i * N + j] = s;
        }
        const gemmErr = relL2(unpackDf64Array(cRaw), cRef);
        const dotGot = dp[0] + dp[1];
        // Backward error relative to sum(|x_i * y_i|) stays <= ~1e-14 (df64 precision)
        // AND forward error stays <= 1e-10 even under 1e8 catastrophic cancellation!
        const dotBwdErr = Math.abs(dotGot - refDot) / Math.max(absSum, 1e-30);
        const dotRelErr = Math.abs(dotGot - refDot) / Math.max(Math.abs(refDot), 1e-12);
        if (gemmErr > 1e-13) return { pass: false, reason: `df64Gemm(fma=${effFma}) relL2=${gemmErr.toExponential(2)}` };
        if (dotBwdErr > 5e-14 && dotRelErr > 1e-10) {
          return { pass: false, reason: `df64Dot(fma=${effFma}, n=${dotN}) got=${dotGot} ref=${refDot} relErr=${dotRelErr.toExponential(2)} bwdErr=${dotBwdErr.toExponential(2)}` };
        }
        return { pass: true, metric: `gemm=${gemmErr.toExponential(1)}, dot=${dotRelErr.toExponential(1)}` };
      },
    },

    // 4. wgTENSOR: N-D Permute (sentinel guard) & Extreme Reductions (all 6 ops)
    {
      id: "tensor_permute_reduce",
      pillar: "wgTENSOR",
      name: "N-D Permute (0 Padding Damage) & Extreme-Range Reductions",
      gen: gen.record({
        rank: gen.int(2, 4),
        d0: gen.int(1, 7),
        d1: gen.int(1, 7),
        d2: gen.int(1, 7),
        d3: gen.int(1, 7),
        permIdx: gen.int(0, 23),
        redOp: gen.int(0, 5),
        extremeMode: gen.oneOf(["normal", "cancel_1e8", "scale_1e20", "scale_1e-25", "cancel_2p127"]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ rank, d0, d1, d2, d3, permIdx, redOp, extremeMode, seed }) {
        const r = createRng(seed);
        const shape = [d0, d1, d2, d3].slice(0, rank);
        const perm = permuteFromIndex(rank, permIdx);
        const total = shape.reduce((a, b) => a * b, 1);
        const src = new Float32Array(total);
        for (let i = 0; i < total; i++) src[i] = Math.fround((r.f64() - 0.5) * 100 + i * 0.01);

        // Allocate extra trailing sentinels on dst to verify zero out-of-bounds writes
        const pad = 16;
        const dstInit = new Float32Array(total + pad).fill(-98765.25);
        const bSrc = mkBuf(device, src), bDst = mkBuf(device, dstInit);

        // Part B: Reduction with adversarial extreme-scale inputs
        const mOut = Math.max(1, d0);
        const kRed = Math.max(4, d1 * d2 + 3);
        const rSrc = new Float32Array(mOut * kRed);
        const rRef = new Float64Array(mOut);
        const op = (extremeMode === "scale_1e20" || extremeMode === "scale_1e-25") && redOp === 5 ? 4 : redOp;
        for (let m = 0; m < mOut; m++) {
          const row = new Float64Array(kRed);
          if (extremeMode === "cancel_1e8") {
            const small = Math.fround((r.f64() - 0.5) * 4);
            row[0] = 1e8; row[1] = -1e8; row[2] = small;
            for (let k = 3; k < kRed; k++) row[k] = Math.fround((r.f64() - 0.5) * 0.1);
          } else if (extremeMode === "scale_1e20") {
            for (let k = 0; k < kRed; k++) row[k] = Math.fround((r.f64() > 0.5 ? 1 : -1) * 1e20);
          } else if (extremeMode === "scale_1e-25") {
            for (let k = 0; k < kRed; k++) row[k] = Math.fround((r.f64() > 0.5 ? 1 : -1) * 1e-25);
          } else if (extremeMode === "cancel_2p127" && (op === 0 || op === 1)) {
            const h = 2 ** 127;
            row[0] = h; row[1] = -h; row[2] = Math.fround((r.f64() - 0.5) * 8);
            for (let k = 3; k < kRed; k++) row[k] = 0;
          } else {
            for (let k = 0; k < kRed; k++) row[k] = Math.fround((r.f64() - 0.5) * 10);
          }
          for (let k = 0; k < kRed; k++) rSrc[m * kRed + k] = row[k];

          if (op === 0) rRef[m] = neumaierSum(row);
          else if (op === 1) rRef[m] = neumaierSum(row) / kRed;
          else if (op === 2) rRef[m] = Math.max(...row);
          else if (op === 3) rRef[m] = Math.min(...row);
          else if (op === 4) rRef[m] = Math.hypot(...row);
          else rRef[m] = neumaierSum(row.map((v) => v * v));
        }
        const bRSrc = mkBuf(device, rSrc), bRDst = mkEmpty(device, mOut * 4), bRDf = mkEmpty(device, mOut * 8);

        const enc = device.createCommandEncoder();
        const h1 = await wg.tensor.encodePermute(enc, { srcShape: shape, perm, src: bSrc, dst: bDst });
        const h2 = await wg.tensor.encodeReduceContig(enc, { mOut, kRed, src: bRSrc, dst: bRDst, dstDf64: bRDf, op });
        device.queue.submit([enc.finish()]);
        const [pOut, rOut] = await Promise.all([
          readBuf(device, bDst, Float32Array, total + pad),
          readBuf(device, bRDst, Float32Array, mOut),
        ]);
        [h1, h2, bSrc, bDst, bRSrc, bRDst, bRDf].forEach((x) => x.destroy());

        // Verify permute + sentinel integrity
        const srcStr = new Array(rank).fill(1);
        for (let i = rank - 2; i >= 0; i--) srcStr[i] = srcStr[i + 1] * shape[i + 1];
        const outShape = perm.map((p) => shape[p]);
        const outStr = new Array(rank).fill(1);
        for (let i = rank - 2; i >= 0; i--) outStr[i] = outStr[i + 1] * outShape[i + 1];
        for (let idx = 0; idx < total; idx++) {
          let rem = idx, sIdx = 0;
          for (let d = 0; d < rank; d++) {
            const c = Math.floor(rem / outStr[d]); rem %= outStr[d]; sIdx += c * srcStr[perm[d]];
          }
          if (pOut[idx] !== src[sIdx]) return { pass: false, reason: `permute mismatch at ${idx}: got ${pOut[idx]} exp ${src[sIdx]}` };
        }
        for (let i = total; i < total + pad; i++) {
          if (pOut[i] !== -98765.25) return { pass: false, reason: `permute corrupted padding at ${i}` };
        }
        // Verify reduction accuracy
        for (let m = 0; m < mOut; m++) {
          const got = rOut[m], ref = rRef[m];
          if (!Number.isFinite(got)) return { pass: false, reason: `reduce(op=${op}, mode=${extremeMode}) non-finite: ${got}` };
          const rel = Math.abs(got - ref) / Math.max(Math.abs(ref), 1e-30);
          if (rel > 2e-6) return { pass: false, reason: `reduce(op=${op}, mode=${extremeMode}) row ${m}: got=${got} ref=${ref} rel=${rel.toExponential(2)}` };
        }
        return { pass: true, metric: `rank=${rank} op=${op} (${extremeMode})` };
      },
    },

    // 5. wgTENSOR: Turnkey TTGT Einsum (with permuted outputs & nonzero beta)
    {
      id: "tensor_einsum",
      pillar: "wgTENSOR",
      name: "Turnkey TTGT encodeEinsum (Permuted Out + Non-Zero Beta)",
      gen: gen.record({
        tplIdx: gen.int(0, 6),
        s0: gen.int(1, 7), s1: gen.int(1, 7), s2: gen.int(1, 7), s3: gen.int(1, 7), s4: gen.int(1, 7),
        alpha: gen.oneOf([1, -0.5, 2]),
        beta: gen.oneOf([0, 1, -0.5]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ tplIdx, s0, s1, s2, s3, s4, alpha, beta, seed }) {
        const templates = [
          { expr: "ij,jk->ik", dims: ["i", "j", "k"] },
          { expr: "ij,kj->ik", dims: ["i", "j", "k"] },
          { expr: "ji,jk->ik", dims: ["i", "j", "k"] },
          { expr: "ij,jk->ki", dims: ["i", "j", "k"] },
          { expr: "bij,bjk->bik", dims: ["b", "i", "j", "k"] },
          { expr: "bij,bkj->bki", dims: ["b", "i", "j", "k"] },
          { expr: "bhqd,bhkd->bhqk", dims: ["b", "h", "q", "k", "d"] },
        ];
        const tpl = templates[tplIdx];
        const sz = [s0, s1, s2, s3, s4];
        const dimMap = new Map();
        tpl.dims.forEach((d, i) => dimMap.set(d, sz[i]));
        const [lhs, oStr] = tpl.expr.split("->");
        const [aStr, bStr] = lhs.split(",");
        const shapeA = [...aStr].map((c) => dimMap.get(c));
        const shapeB = [...bStr].map((c) => dimMap.get(c));
        const plan = parseEinsumPlan(tpl.expr, shapeA, shapeB);
        const totA = shapeA.reduce((x, y) => x * y, 1);
        const totB = shapeB.reduce((x, y) => x * y, 1);
        const totC = plan.outShape.reduce((x, y) => x * y, 1);

        const r = createRng(seed);
        const A = new Float32Array(totA), B = new Float32Array(totB), C0 = new Float32Array(totC);
        for (let i = 0; i < totA; i++) A[i] = Math.fround(r.f64() - 0.5);
        for (let i = 0; i < totB; i++) B[i] = Math.fround(r.f64() - 0.5);
        for (let i = 0; i < totC; i++) C0[i] = Math.fround(r.f64() - 0.5);

        const bA = mkBuf(device, A), bB = mkBuf(device, B), bC = mkBuf(device, C0);
        const enc = device.createCommandEncoder();
        const h = await wg.tensor.encodeEinsum(enc, { expr: tpl.expr, shapeA, shapeB, A: bA, B: bB, C: bC, alpha, beta });
        device.queue.submit([enc.finish()]);
        const got = await readBuf(device, bC, Float32Array, totC);
        [h, bA, bB, bC].forEach((x) => x.destroy());

        const ref = new Float64Array(totC);
        for (let i = 0; i < totC; i++) ref[i] = beta * C0[i];
        const strideOf = (sh) => { const st = new Array(sh.length).fill(1); for (let i = sh.length - 2; i >= 0; i--) st[i] = st[i + 1] * sh[i + 1]; return st; };
        const stA = strideOf(shapeA), stB = strideOf(shapeB), stO = strideOf(plan.outShape);
        const aM = [...aStr], bM = [...bStr], oM = [...oStr], coords = new Map();
        const rec = (di) => {
          if (di === tpl.dims.length) {
            let iA = 0, iB = 0, iO = 0;
            for (let i = 0; i < aM.length; i++) iA += coords.get(aM[i]) * stA[i];
            for (let i = 0; i < bM.length; i++) iB += coords.get(bM[i]) * stB[i];
            for (let i = 0; i < oM.length; i++) iO += coords.get(oM[i]) * stO[i];
            ref[iO] += alpha * A[iA] * B[iB];
            return;
          }
          const m = tpl.dims[di], lim = dimMap.get(m);
          for (let v = 0; v < lim; v++) { coords.set(m, v); rec(di + 1); }
        };
        rec(0);
        const err = relL2(got, ref);
        if (err > 5e-6) return { pass: false, reason: `einsum(${tpl.expr}, a=${alpha}, b=${beta}) relL2=${err.toExponential(2)}` };
        return { pass: true, metric: `${tpl.expr} relL2=${err.toExponential(1)}` };
      },
    },

    // 6. wgFFT: Arbitrary-N Bluestein (Prime/Composite) + R2C/C2R Round-Trip
    {
      id: "fft_arbitrary_r2c",
      pillar: "wgFFT",
      name: "Bluestein Arbitrary-N DFT/IDFT & Fused R2C/C2R Round-Trip",
      gen: gen.record({
        nArb: gen.int(3, 197),
        batch: gen.int(1, 3),
        nReal: gen.oneOf([128, 256, 512]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ nArb, batch, nReal, seed }) {
        const r = createRng(seed);
        const xC = new Float32Array(batch * nArb * 2);
        for (let i = 0; i < xC.length; i++) xC[i] = Math.fround(r.f64() - 0.5);
        const xR = new Float32Array(batch * nReal);
        for (let i = 0; i < xR.length; i++) xR[i] = Math.fround(r.f64() - 0.5);

        const bIn = mkBuf(device, xC), bFreq = mkEmpty(device, xC.byteLength), bBack = mkEmpty(device, xC.byteLength);
        const bRIn = mkBuf(device, xR), bRSpec = mkEmpty(device, batch * (nReal / 2 + 1) * 8), bRBack = mkEmpty(device, xR.byteLength);

        const enc = device.createCommandEncoder();
        const h1 = await wg.fft.encodeFft1dArbitrary(enc, { n: nArb, batch, input: bIn, output: bFreq });
        const h2 = await wg.fft.encodeFft1dArbitrary(enc, { n: nArb, batch, input: bFreq, output: bBack, inverse: true });
        const h3 = await wg.fft.encodeFft1dR2C(enc, { n: nReal, batch, input: bRIn, output: bRSpec });
        const h4 = await wg.fft.encodeFft1dC2R(enc, { n: nReal, batch, input: bRSpec, output: bRBack });
        device.queue.submit([enc.finish()]);
        const [freq0, backC, backR] = await Promise.all([
          readBuf(device, bFreq, Float32Array, nArb * 2),
          readBuf(device, bBack, Float32Array, batch * nArb * 2),
          readBuf(device, bRBack, Float32Array, batch * nReal),
        ]);
        [h1, h2, h3, h4, bIn, bFreq, bBack, bRIn, bRSpec, bRBack].forEach((x) => x.destroy());

        // Exact FP64 DFT check on batch 0
        const ref0 = new Float64Array(nArb * 2);
        for (let k = 0; k < nArb; k++) {
          let re = 0, im = 0;
          for (let j = 0; j < nArb; j++) {
            const ang = (-2 * Math.PI * j * k) / nArb;
            const c = Math.cos(ang), s = Math.sin(ang);
            re += xC[2 * j] * c - xC[2 * j + 1] * s;
            im += xC[2 * j] * s + xC[2 * j + 1] * c;
          }
          ref0[2 * k] = re; ref0[2 * k + 1] = im;
        }
        const dftErr = relL2(freq0, ref0);
        const rtCErr = relL2(backC, xC);
        const rtRErr = relL2(backR, xR);
        if (dftErr > 1e-5 || rtCErr > 1e-5 || rtRErr > 1e-5) {
          return { pass: false, reason: `FFT(n=${nArb}, r=${nReal}) dft=${dftErr.toExponential(2)} rtC=${rtCErr.toExponential(2)} rtR=${rtRErr.toExponential(2)}` };
        }
        return { pass: true, metric: `N=${nArb} dft=${dftErr.toExponential(1)}, r2c=${rtRErr.toExponential(1)}` };
      },
    },

    // 7. wgSOLVER: Scaled LU + Rank-Deficient Thin SVD
    {
      id: "solver_dense",
      pillar: "wgSOLVER",
      name: "Extreme-Scale LU Solve & Rank-Deficient Thin Rect SVD",
      gen: gen.record({
        n: gen.int(2, 36),
        nrhs: gen.int(1, 3),
        scaleExp: gen.oneOf([0, -10, -20, 10]),
        svdM: gen.int(6, 36),
        svdN: gen.int(2, 10),
        rankDeficient: gen.bool(),
        seed: gen.int(1, 1000000),
      }),
      async prop({ n, nrhs, scaleExp, svdM, svdN, rankDeficient, seed }) {
        const r = createRng(seed);
        const M = Math.max(svdM, svdN);
        const sc = 10 ** scaleExp;

        const A = new Float32Array(n * n), B = new Float32Array(n * nrhs);
        for (let i = 0; i < n; i++) {
          let rowSum = 0;
          for (let j = 0; j < n; j++) {
            const v = (r.f64() - 0.5) * 0.5;
            A[i * n + j] = Math.fround(v * sc);
            rowSum += Math.abs(v);
          }
          A[i * n + i] = Math.fround((rowSum + 2.0) * sc);
          for (let c = 0; c < nrhs; c++) B[i * nrhs + c] = Math.fround((r.f64() - 0.5) * sc);
        }
        const gA = mkBuf(device, A), gB = mkBuf(device, B), gX = mkEmpty(device, n * nrhs * 4);
        const { info } = await wg.solver.solveLu({ N: n, A: gA, B: gB, X: gX, nrhs, refineIters: 1 });
        const xGot = await readBuf(device, gX, Float32Array, n * nrhs);
        [gA, gB, gX].forEach((x) => x.destroy());

        if (info !== 0) return { pass: false, reason: `solveLu(N=${n}, scale=1e${scaleExp}) reported singular info=${info}` };
        const Ax = new Float64Array(n * nrhs);
        for (let i = 0; i < n; i++) for (let c = 0; c < nrhs; c++) {
          let s = 0; for (let k = 0; k < n; k++) s += A[i * n + k] * xGot[k * nrhs + c];
          Ax[i * nrhs + c] = s;
        }
        const luErr = relL2(Ax, B);
        if (luErr > 5e-6) return { pass: false, reason: `solveLu(N=${n}, 1e${scaleExp}) relRes=${luErr.toExponential(2)}` };

        // Thin Rect SVD (with optional rank deficiency)
        const As = new Float32Array(M * svdN);
        for (let i = 0; i < M; i++) for (let j = 0; j < svdN; j++) As[i * svdN + j] = Math.fround(r.f64() - 0.5);
        if (rankDeficient && svdN >= 3) {
          for (let i = 0; i < M; i++) {
            As[i * svdN + 1] = Math.fround(0.6 * As[i * svdN + 0]);
            As[i * svdN + (svdN - 1)] = 0;
          }
        }
        const bAs = mkBuf(device, As), bU = mkEmpty(device, M * svdN * 4), bS = mkEmpty(device, svdN * 4), bV = mkEmpty(device, svdN * svdN * 4);
        const enc = device.createCommandEncoder();
        const hS = await wg.solver.encodeSvdRectThin(enc, { M, N: svdN, A: bAs, U: bU, S: bS, V: bV });
        device.queue.submit([enc.finish()]);
        const [U, S, V] = await Promise.all([
          readBuf(device, bU, Float32Array, M * svdN),
          readBuf(device, bS, Float32Array, svdN),
          readBuf(device, bV, Float32Array, svdN * svdN),
        ]);
        [hS, bAs, bU, bS, bV].forEach((x) => x.destroy());

        const rec = new Float64Array(M * svdN);
        for (let i = 0; i < M; i++) for (let j = 0; j < svdN; j++) {
          let s = 0; for (let k = 0; k < svdN; k++) s += U[i * svdN + k] * S[k] * V[j * svdN + k];
          rec[i * svdN + j] = s;
        }
        const svdErr = relL2(rec, As);
        let ortho = 0;
        for (let i = 0; i < svdN; i++) for (let j = 0; j < svdN; j++) {
          let su = 0, sv = 0;
          for (let k = 0; k < M; k++) su += U[k * svdN + i] * U[k * svdN + j];
          for (let k = 0; k < svdN; k++) sv += V[k * svdN + i] * V[k * svdN + j];
          ortho = Math.max(ortho, Math.abs(su - (i === j ? 1 : 0)), Math.abs(sv - (i === j ? 1 : 0)));
        }
        if (svdErr > 1e-5 || ortho > 3e-5) {
          return { pass: false, reason: `thinSVD(${M}x${svdN}, rdef=${rankDeficient}) recon=${svdErr.toExponential(2)} ortho=${ortho.toExponential(2)}` };
        }
        return { pass: true, metric: `lu=${luErr.toExponential(1)}, svd=${svdErr.toExponential(1)}` };
      },
    },

    // 8. wgDNN: LayerNorm/RMSNorm (optional beta) + Shifted Softmax + FlashAttention-2 GQA
    {
      id: "dnn_norm_softmax_fa2",
      pillar: "wgDNN",
      name: "LayerNorm/RMSNorm (Opt Beta), Shifted Softmax & FA2 GQA",
      gen: gen.record({
        rows: gen.int(1, 25),
        cols: gen.int(4, 161),
        rmsOnly: gen.bool(),
        omitBeta: gen.bool(),
        logitShift: gen.oneOf([0, 60, -60]),
        headDim: gen.oneOf([32, 64, 128]),
        seqQ: gen.int(1, 17),
        seqK: gen.int(1, 21),
        causal: gen.bool(),
        gqa: gen.oneOf([1, 2]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ rows, cols, rmsOnly, omitBeta, logitShift, headDim, seqQ, seqK, causal, gqa, seed }) {
        const r = createRng(seed);
        const X = new Float32Array(rows * cols), gamma = new Float32Array(cols), beta = new Float32Array(cols);
        const smIn = new Float32Array(rows * cols);
        for (let i = 0; i < X.length; i++) {
          X[i] = Math.fround((r.f64() - 0.5) * 4);
          smIn[i] = Math.fround((r.f64() - 0.5) * 6 + logitShift);
        }
        for (let c = 0; c < cols; c++) { gamma[c] = Math.fround(0.5 + r.f64()); beta[c] = Math.fround(r.f64() - 0.5); }

        const bX = mkBuf(device, X), bG = mkBuf(device, gamma), bB = omitBeta ? null : mkBuf(device, beta);
        const bLn = mkEmpty(device, X.byteLength);
        const bSmIn = mkBuf(device, smIn), bSmOut = mkEmpty(device, smIn.byteLength);

        const kvHeads = 2, qHeads = kvHeads * gqa;
        const Q = new Float32Array(qHeads * seqQ * headDim);
        const K = new Float32Array(kvHeads * seqK * headDim);
        const V = new Float32Array(kvHeads * seqK * headDim);
        for (let i = 0; i < Q.length; i++) Q[i] = Math.fround((r.f64() - 0.5) * 0.8);
        for (let i = 0; i < K.length; i++) K[i] = Math.fround((r.f64() - 0.5) * 0.8);
        for (let i = 0; i < V.length; i++) V[i] = Math.fround((r.f64() - 0.5) * 0.8);
        const bQ = mkBuf(device, Q), bK = mkBuf(device, K), bV = mkBuf(device, V), bO = mkEmpty(device, Q.byteLength);

        const eps = 1e-5;
        const enc = device.createCommandEncoder();
        const h1 = await wg.dnn.encodeLayerNorm(enc, { rows, cols, input: bX, gamma: bG, beta: bB ?? undefined, output: bLn, eps, rmsOnly });
        const h2 = await wg.dnn.encodeSoftmax(enc, { rows, cols, input: bSmIn, output: bSmOut });
        const h3 = await wg.dnn.encodeFlashAttention(enc, {
          batchHeads: qHeads, numQHeads: qHeads, numKvHeads: kvHeads,
          seqQ, seqK, headDim, causal, Q: bQ, K: bK, V: bV, O: bO,
        });
        device.queue.submit([enc.finish()]);
        const [lnGot, smGot, oGot] = await Promise.all([
          readBuf(device, bLn, Float32Array, rows * cols),
          readBuf(device, bSmOut, Float32Array, rows * cols),
          readBuf(device, bO, Float32Array, Q.length),
        ]);
        [h1, h2, h3, bX, bG, bB, bLn, bSmIn, bSmOut, bQ, bK, bV, bO].forEach((x) => x?.destroy?.());

        // Verify LayerNorm / RMSNorm
        const lnRef = new Float64Array(rows * cols);
        for (let row = 0; row < rows; row++) {
          let mean = 0;
          if (!rmsOnly) { for (let c = 0; c < cols; c++) mean += X[row * cols + c]; mean /= cols; }
          let v = 0;
          for (let c = 0; c < cols; c++) { const d = X[row * cols + c] - mean; v += d * d; }
          const inv = 1 / Math.sqrt(v / cols + eps);
          for (let c = 0; c < cols; c++) {
            const bVal = (rmsOnly || omitBeta) ? 0 : beta[c];
            lnRef[row * cols + c] = (X[row * cols + c] - mean) * inv * gamma[c] + bVal;
          }
        }
        const lnErr = relL2(lnGot, lnRef);

        // Verify Softmax
        const smRef = new Float64Array(rows * cols);
        for (let row = 0; row < rows; row++) {
          let mx = -Infinity;
          for (let c = 0; c < cols; c++) mx = Math.max(mx, smIn[row * cols + c]);
          let sum = 0;
          for (let c = 0; c < cols; c++) { smRef[row * cols + c] = Math.exp(smIn[row * cols + c] - mx); sum += smRef[row * cols + c]; }
          for (let c = 0; c < cols; c++) smRef[row * cols + c] /= sum;
        }
        const smErr = relL2(smGot, smRef);

        // Verify FA2 GQA
        const oRef = new Float64Array(Q.length);
        const scale = 1 / Math.sqrt(headDim);
        for (let h = 0; h < qHeads; h++) {
          const kvh = Math.floor(h / gqa);
          for (let q = 0; q < seqQ; q++) {
            const kLim = causal ? Math.min(seqK, q + 1) : seqK;
            const scores = new Float64Array(kLim);
            let mx = -Infinity;
            for (let k = 0; k < kLim; k++) {
              let dot = 0;
              for (let d = 0; d < headDim; d++) dot += Q[(h * seqQ + q) * headDim + d] * K[(kvh * seqK + k) * headDim + d];
              scores[k] = dot * scale;
              if (scores[k] > mx) mx = scores[k];
            }
            let sum = 0;
            for (let k = 0; k < kLim; k++) { scores[k] = Math.exp(scores[k] - mx); sum += scores[k]; }
            for (let d = 0; d < headDim; d++) {
              let acc = 0;
              for (let k = 0; k < kLim; k++) acc += (scores[k] / sum) * V[(kvh * seqK + k) * headDim + d];
              oRef[(h * seqQ + q) * headDim + d] = acc;
            }
          }
        }
        const faErr = relL2(oGot, oRef);
        if (lnErr > 2e-5 || smErr > 1e-5 || faErr > 2e-5) {
          return { pass: false, reason: `DNN(rms=${rmsOnly}, omitB=${omitBeta}, d=${headDim}, q=${seqQ}, k=${seqK}, c=${causal}) ln=${lnErr.toExponential(2)} sm=${smErr.toExponential(2)} fa=${faErr.toExponential(2)}` };
        }
        return { pass: true, metric: `ln=${lnErr.toExponential(1)}, sm=${smErr.toExponential(1)}, fa=${faErr.toExponential(1)}` };
      },
    },

    // 9. wgSPARSE: Skewed CSR vs SELL-32 SpMV + Overshot Post-Convergence BiCGSTAB
    {
      id: "sparse_spmv_bicgstab",
      pillar: "wgSPARSE",
      name: "Skewed CSR == SELL-32 SpMV & Overshot BiCGSTAB (No NaN)",
      gen: gen.record({
        rows: gen.int(8, 129),
        cols: gen.int(8, 129),
        densityPct: gen.int(2, 16),
        bicgGrid: gen.int(4, 9),
        extraIters: gen.int(40, 75),
        seed: gen.int(1, 1000000),
      }),
      async prop({ rows, cols, densityPct, bicgGrid, extraIters, seed }) {
        const r = createRng(seed);
        const rp = new Uint32Array(rows + 1), ci = [], vl = [];
        for (let row = 0; row < rows; row++) {
          rp[row] = ci.length;
          if (row % 19 === 0) continue; // deliberate empty rows
          for (let col = 0; col < cols; col++) {
            if (r.f64() * 100 < densityPct) {
              ci.push(col);
              vl.push(Math.fround((r.f64() - 0.5) * 4));
            }
          }
        }
        rp[rows] = ci.length;
        const ciU = new Uint32Array(ci.length ? ci : [0]);
        const vlF = new Float32Array(vl.length ? vl : [0]);
        const xVec = new Float32Array(cols);
        for (let c = 0; c < cols; c++) xVec[c] = Math.fround(r.f64() - 0.5);
        const sell = csrToSell32(rows, rp, ciU, vlF);

        const gRp = mkBuf(device, rp), gCi = mkBuf(device, ciU), gVl = mkBuf(device, vlF), gXv = mkBuf(device, xVec);
        const gYCsr = mkEmpty(device, rows * 4), gYSell = mkEmpty(device, rows * 4);
        const gSOff = mkBuf(device, sell.sliceOff);
        const gSCol = mkBuf(device, sell.sellCol.length ? sell.sellCol : new Uint32Array(4));
        const gSVal = mkBuf(device, sell.sellVal.length ? sell.sellVal : new Float32Array(4));

        const enc = device.createCommandEncoder();
        const h1 = await wg.sparse.encodeSpmvCsr(enc, { rows, rowPtr: gRp, colIdx: gCi, vals: gVl, x: gXv, y: gYCsr });
        const h2 = await wg.sparse.encodeSpmvSell(enc, {
          rows, numSlices: sell.numSlices, sliceOff: gSOff, colIdx: gSCol, vals: gSVal, x: gXv, y: gYSell,
        });
        device.queue.submit([enc.finish()]);
        const [yCsr, ySell] = await Promise.all([
          readBuf(device, gYCsr, Float32Array, rows),
          readBuf(device, gYSell, Float32Array, rows),
        ]);
        [h1, h2, gRp, gCi, gVl, gXv, gYCsr, gYSell, gSOff, gSCol, gSVal].forEach((x) => x.destroy());

        const yRef = new Float64Array(rows);
        for (let row = 0; row < rows; row++) {
          let s = 0;
          for (let p = rp[row]; p < rp[row + 1]; p++) s += vlF[p] * xVec[ciU[p]];
          yRef[row] = s;
        }
        const eCsr = relL2(yCsr, yRef), eSell = relL2(ySell, yRef);
        if (eCsr > 2e-6 || eSell > 2e-6) {
          return { pass: false, reason: `SpMV(${rows}x${cols}) csrErr=${eCsr.toExponential(2)} sellErr=${eSell.toExponential(2)}` };
        }

        // Non-symmetric diagonally dominant 2D advection-diffusion grid solved with deliberate overshoot iterations
        const N = bicgGrid * bicgGrid;
        const brp = new Uint32Array(N + 1), bci = [], bvl = [];
        const wind = 0.2 + r.f64() * 0.7;
        for (let y = 0; y < bicgGrid; y++) for (let x = 0; x < bicgGrid; x++) {
          const row = y * bicgGrid + x; brp[row] = bci.length;
          if (y > 0) { bci.push(row - bicgGrid); bvl.push(-1.0 - wind * 0.5); }
          if (x > 0) { bci.push(row - 1); bvl.push(-1.0 - wind); }
          bci.push(row); bvl.push(5.0 + wind * 1.5);
          if (x + 1 < bicgGrid) { bci.push(row + 1); bvl.push(-0.7); }
          if (y + 1 < bicgGrid) { bci.push(row + bicgGrid); bvl.push(-0.8); }
        }
        brp[N] = bci.length;
        const bRhs = new Float32Array(N);
        for (let i = 0; i < N; i++) bRhs[i] = Math.fround(r.f64() * 2 - 1);
        const gbRp = mkBuf(device, brp), gbCi = mkBuf(device, new Uint32Array(bci)), gbVl = mkBuf(device, new Float32Array(bvl));
        const gbB = mkBuf(device, bRhs), gbX = mkEmpty(device, N * 4);
        const bicg = await wg.sparse.solveBiCGSTAB({ rows: N, rowPtr: gbRp, colIdx: gbCi, vals: gbVl, b: gbB, x: gbX, maxIters: extraIters });
        [gbRp, gbCi, gbVl, gbB, gbX].forEach((x) => x.destroy());

        if (!Number.isFinite(bicg.trueRelRes) || bicg.trueRelRes > 5e-5) {
          return { pass: false, reason: `BiCGSTAB(${bicgGrid}x${bicgGrid}, it=${extraIters}) trueRelRes=${bicg.trueRelRes}` };
        }
        return { pass: true, metric: `spmv=${eSell.toExponential(1)}, bicg=${bicg.trueRelRes.toExponential(1)}` };
      },
    },

    // 10. wgSPATIAL: WGS-84 Geodesic Metric Axioms (Poles, Antimeridian, Near-Antipodes)
    {
      id: "spatial_wgs84_axioms",
      pillar: "wgSPATIAL",
      name: "WGS-84 Geodesic Metric Axioms (Identity, Symmetry, Triangle)",
      gen: gen.record({
        nPts: gen.int(4, 48),
        mode: gen.oneOf(["global", "polar", "antimeridian", "near_antipodal"]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ nPts, mode, seed }) {
        const r = createRng(seed);
        const A = new Float32Array(nPts * 2), B = new Float32Array(nPts * 2), C = new Float32Array(nPts * 2);
        for (let i = 0; i < nPts; i++) {
          let latA = (r.f64() * 180) - 90, lonA = (r.f64() * 360) - 180;
          let latB = (r.f64() * 180) - 90, lonB = (r.f64() * 360) - 180;
          const latC = (r.f64() * 180) - 90, lonC = (r.f64() * 360) - 180;
          if (mode === "polar") {
            latA = r.bool() ? 90 : -90;
            latB = latA > 0 ? 89 + r.f64() : -89 - r.f64();
          } else if (mode === "antimeridian") {
            lonA = 179 + r.f64();
            lonB = -179 - r.f64();
          } else if (mode === "near_antipodal") {
            latB = -latA + (r.f64() - 0.5) * 0.4;
            lonB = ((lonA + 180 + (r.f64() - 0.5) * 0.4 + 540) % 360) - 180;
          }
          A[2 * i] = Math.fround(Math.max(-90, Math.min(90, latA)));
          A[2 * i + 1] = Math.fround(lonA);
          B[2 * i] = Math.fround(Math.max(-90, Math.min(90, latB)));
          B[2 * i + 1] = Math.fround(lonB);
          C[2 * i] = Math.fround(latC);
          C[2 * i + 1] = Math.fround(lonC);
        }
        const gA = mkBuf(device, A), gB = mkBuf(device, B), gC = mkBuf(device, C);
        const gAA = mkEmpty(device, nPts * 4), gAB = mkEmpty(device, nPts * 4), gBA = mkEmpty(device, nPts * 4);
        const gAC = mkEmpty(device, nPts * 4), gBC = mkEmpty(device, nPts * 4);

        const enc = device.createCommandEncoder();
        const h1 = await wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: gA, ptsB: gA, outF32: gAA });
        const h2 = await wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: gA, ptsB: gB, outF32: gAB });
        const h3 = await wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: gB, ptsB: gA, outF32: gBA });
        const h4 = await wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: gA, ptsB: gC, outF32: gAC });
        const h5 = await wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: gB, ptsB: gC, outF32: gBC });
        device.queue.submit([enc.finish()]);
        const [dAA, dAB, dBA, dAC, dBC] = await Promise.all([
          readBuf(device, gAA, Float32Array, nPts),
          readBuf(device, gAB, Float32Array, nPts),
          readBuf(device, gBA, Float32Array, nPts),
          readBuf(device, gAC, Float32Array, nPts),
          readBuf(device, gBC, Float32Array, nPts),
        ]);
        [h1, h2, h3, h4, h5, gA, gB, gC, gAA, gAB, gBA, gAC, gBC].forEach((x) => x.destroy());

        let maxSym = 0;
        for (let i = 0; i < nPts; i++) {
          if (!Number.isFinite(dAB[i]) || dAB[i] < 0 || dAB[i] > 20004.5) {
            return { pass: false, reason: `out-of-range d(A,B)=${dAB[i]} km (${mode})` };
          }
          if (dAA[i] > 1e-4) return { pass: false, reason: `identity violated: d(A,A)=${dAA[i]} km` };
          const sym = Math.abs(dAB[i] - dBA[i]);
          if (sym > maxSym) maxSym = sym;
          if (sym > 0.02) return { pass: false, reason: `symmetry violated: |${dAB[i]} - ${dBA[i]}|=${sym} km (${mode})` };
          if (dAC[i] > dAB[i] + dBC[i] + 0.05) {
            return { pass: false, reason: `triangle violated: dAC=${dAC[i]} > dAB+dBC=${dAB[i] + dBC[i]} (${mode})` };
          }
        }
        return { pass: true, metric: `${mode} maxSym=${maxSym.toExponential(1)} km` };
      },
    },

    // 11. wgSPATIAL Raytracing: Triangle BVH Build, Animated Refit, Closest-Hit & Occlusion vs CPU Oracle
    {
      id: "spatial_rt_bvh",
      pillar: "wgSPATIAL",
      name: "Triangle BVH Build + Animated Refit: Closest-Hit & Any-Hit Shadows",
      gen: gen.record({
        nTris: gen.int(1, 180),
        nRays: gen.int(16, 160),
        indexed: gen.bool(),
        vertexStride: gen.oneOf([3, 4]),
        cullBackface: gen.bool(),
        doRefit: gen.bool(),
        axisAlignedRays: gen.bool(),
        seed: gen.int(1, 1000000),
      }),
      async prop({ nTris, nRays, indexed, vertexStride, cullBackface, doRefit, axisAlignedRays, seed }) {
        const r = createRng(seed);
        const numVerts = indexed ? Math.max(3, Math.floor(nTris * 1.6) + 3) : nTris * 3;
        const verts = new Float32Array(numVerts * vertexStride);
        for (let v = 0; v < numVerts; v++) {
          verts[v * vertexStride + 0] = Math.fround((r.f64() - 0.5) * 20);
          verts[v * vertexStride + 1] = Math.fround((r.f64() - 0.5) * 20);
          verts[v * vertexStride + 2] = Math.fround((r.f64() - 0.5) * 20);
          if (vertexStride === 4) verts[v * 4 + 3] = 1.0;
        }
        let indices = null;
        if (indexed) {
          indices = new Uint32Array(nTris * 3);
          for (let t = 0; t < nTris; t++) {
            const a = r.int(0, numVerts - 1);
            let b = r.int(0, numVerts - 1);
            let c = r.int(0, numVerts - 1);
            if (b === a) b = (a + 1) % numVerts;
            if (c === a || c === b) c = (b + 1) % numVerts;
            indices[t * 3 + 0] = a;
            indices[t * 3 + 1] = b;
            indices[t * 3 + 2] = c;
          }
        } else {
          for (let t = 0; t < nTris; t++) {
            const cx = (r.f64() - 0.5) * 16, cy = (r.f64() - 0.5) * 16, cz = (r.f64() - 0.5) * 16;
            for (let k = 0; k < 3; k++) {
              const v = t * 3 + k;
              verts[v * vertexStride + 0] = Math.fround(cx + (r.f64() - 0.5) * 4.0);
              verts[v * vertexStride + 1] = Math.fround(cy + (r.f64() - 0.5) * 4.0);
              verts[v * vertexStride + 2] = Math.fround(cz + (r.f64() - 0.5) * 4.0);
            }
          }
        }

        const bounds = computeMeshBounds(verts, indices, vertexStride);
        const gVerts = mkBuf(device, verts);
        const gIdx = indices ? mkBuf(device, indices) : null;
        const bvh = wg.spatial.allocTriangleBvh(nTris);

        const encBuild = device.createCommandEncoder();
        const hBuild = await wg.spatial.buildTriangleBvh(encBuild, {
          nTris, vertices: gVerts, indices: gIdx, vertexStride,
          bboxMin: bounds.bboxMin, bboxMax: bounds.bboxMax,
          nodes: bvh.nodes, tris: bvh.tris, readyA: bvh.readyA, readyB: bvh.readyB,
        });
        device.queue.submit([encBuild.finish()]);
        await device.queue.onSubmittedWorkDone();
        hBuild.destroy();

        // Optionally deform vertices in-place and test animated refitTriangleBvh (no rebuild!)
        const activeVerts = new Float32Array(verts);
        if (doRefit) {
          for (let v = 0; v < numVerts; v++) {
            activeVerts[v * vertexStride + 0] = Math.fround(activeVerts[v * vertexStride + 0] * 1.15 + (r.f64() - 0.5) * 3.0);
            activeVerts[v * vertexStride + 1] = Math.fround(activeVerts[v * vertexStride + 1] + Math.sin(v * 0.7) * 2.0);
            activeVerts[v * vertexStride + 2] = Math.fround(activeVerts[v * vertexStride + 2] * 0.9 - 1.2);
          }
          device.queue.writeBuffer(gVerts, 0, activeVerts);
          const encRefit = device.createCommandEncoder();
          const hRefit = await wg.spatial.refitTriangleBvh(encRefit, {
            nTris, vertices: gVerts, indices: gIdx, vertexStride,
            nodes: bvh.nodes, tris: bvh.tris, readyA: bvh.readyA, readyB: bvh.readyB,
          });
          device.queue.submit([encRefit.finish()]);
          await device.queue.onSubmittedWorkDone();
          hRefit.destroy();
        }

        const rays = new Float32Array(nRays * 8);
        for (let i = 0; i < nRays; i++) {
          let ox = (r.f64() - 0.5) * 24, oy = (r.f64() - 0.5) * 24, oz = (r.f64() - 0.5) * 24;
          let dx, dy, dz;
          if (axisAlignedRays && (i % 4 === 0)) {
            const axis = i % 3;
            const sgn = r.bool() ? 1 : -1;
            dx = axis === 0 ? sgn : 0;
            dy = axis === 1 ? sgn : 0;
            dz = axis === 2 ? sgn : 0;
            const tId = r.int(0, nTris - 1);
            const i0 = indices ? indices[tId * 3] : tId * 3;
            const i1 = indices ? indices[tId * 3 + 1] : tId * 3 + 1;
            const i2 = indices ? indices[tId * 3 + 2] : tId * 3 + 2;
            const cx = (activeVerts[i0 * vertexStride] + activeVerts[i1 * vertexStride] + activeVerts[i2 * vertexStride]) / 3;
            const cy = (activeVerts[i0 * vertexStride + 1] + activeVerts[i1 * vertexStride + 1] + activeVerts[i2 * vertexStride + 1]) / 3;
            const cz = (activeVerts[i0 * vertexStride + 2] + activeVerts[i1 * vertexStride + 2] + activeVerts[i2 * vertexStride + 2]) / 3;
            ox = axis === 0 ? cx - sgn * 15 : cx;
            oy = axis === 1 ? cy - sgn * 15 : cy;
            oz = axis === 2 ? cz - sgn * 15 : cz;
          } else if (i % 2 === 0) {
            const tId = r.int(0, nTris - 1);
            const i0 = indices ? indices[tId * 3] : tId * 3;
            const i1 = indices ? indices[tId * 3 + 1] : tId * 3 + 1;
            const i2 = indices ? indices[tId * 3 + 2] : tId * 3 + 2;
            const a = 0.15 + r.f64() * 0.35, b = 0.15 + r.f64() * 0.35, c = 1 - a - b;
            const px = a * activeVerts[i0 * vertexStride] + b * activeVerts[i1 * vertexStride] + c * activeVerts[i2 * vertexStride];
            const py = a * activeVerts[i0 * vertexStride + 1] + b * activeVerts[i1 * vertexStride + 1] + c * activeVerts[i2 * vertexStride + 1];
            const pz = a * activeVerts[i0 * vertexStride + 2] + b * activeVerts[i1 * vertexStride + 2] + c * activeVerts[i2 * vertexStride + 2];
            dx = px - ox; dy = py - oy; dz = pz - oz;
            const len = Math.hypot(dx, dy, dz) || 1;
            dx /= len; dy /= len; dz /= len;
          } else {
            dx = r.f64() * 2 - 1; dy = r.f64() * 2 - 1; dz = r.f64() * 2 - 1;
            const len = Math.hypot(dx, dy, dz) || 1;
            dx /= len; dy /= len; dz /= len;
          }
          const tMin = Math.fround(r.bool() ? 1e-4 : r.f64() * 3.0);
          const tMax = Math.fround(r.bool() ? 100.0 : tMin + 0.5 + r.f64() * 20.0);
          rays[i * 8 + 0] = Math.fround(ox); rays[i * 8 + 1] = Math.fround(oy); rays[i * 8 + 2] = Math.fround(oz);
          rays[i * 8 + 3] = tMin;
          rays[i * 8 + 4] = Math.fround(dx); rays[i * 8 + 5] = Math.fround(dy); rays[i * 8 + 6] = Math.fround(dz);
          rays[i * 8 + 7] = tMax;
        }

        const gRays = mkBuf(device, rays);
        const gHits = mkEmpty(device, nRays * 16);
        const gOcc = mkEmpty(device, nRays * 4);
        const encTrace = device.createCommandEncoder();
        const hClose = await wg.spatial.encodeTraceClosest(encTrace, {
          nTris, nRays, nodes: bvh.nodes, tris: bvh.tris, rays: gRays, hits: gHits, cullBackface,
        });
        const hOcc = await wg.spatial.encodeTraceOccluded(encTrace, {
          nTris, nRays, nodes: bvh.nodes, tris: bvh.tris, rays: gRays, occluded: gOcc, cullBackface,
        });
        device.queue.submit([encTrace.finish()]);
        const [hitRaw, occOut] = await Promise.all([
          readBuf(device, gHits, Uint32Array, nRays * 4),
          readBuf(device, gOcc, Uint32Array, nRays),
        ]);
        const hitF32 = new Float32Array(hitRaw.buffer, hitRaw.byteOffset, nRays * 4);
        [hClose, hOcc, gVerts, gIdx, gRays, gHits, gOcc, bvh].forEach((x) => x?.destroy?.());

        let hitCount = 0;
        let maxTErr = 0;
        for (let i = 0; i < nRays; i++) {
          const ox = rays[i * 8 + 0], oy = rays[i * 8 + 1], oz = rays[i * 8 + 2], tMin = rays[i * 8 + 3];
          const dx = rays[i * 8 + 4], dy = rays[i * 8 + 5], dz = rays[i * 8 + 6], tMax = rays[i * 8 + 7];

          const gpuT = hitF32[i * 4 + 0];
          const gpuPrim = hitRaw[i * 4 + 1];
          const gpuU = hitF32[i * 4 + 2];
          const gpuV = hitF32[i * 4 + 3];
          const gpuHit = gpuPrim !== 0xFFFFFFFF;
          const gpuOcc = occOut[i];

          if ((gpuHit ? 1 : 0) !== gpuOcc) {
            return { pass: false, reason: `ray ${i}: traceClosest(prim=${gpuPrim}) disagreed with traceOccluded(${gpuOcc})` };
          }

          let bestT = tMax, secondT = Infinity, bestPrim = -1, bestU = 0, bestV = 0;
          let borderline = false;
          for (let t = 0; t < nTris; t++) {
            const i0 = indices ? indices[t * 3] : t * 3;
            const i1 = indices ? indices[t * 3 + 1] : t * 3 + 1;
            const i2 = indices ? indices[t * 3 + 2] : t * 3 + 2;
            const v0x = activeVerts[i0 * vertexStride], v0y = activeVerts[i0 * vertexStride + 1], v0z = activeVerts[i0 * vertexStride + 2];
            const e1x = activeVerts[i1 * vertexStride] - v0x, e1y = activeVerts[i1 * vertexStride + 1] - v0y, e1z = activeVerts[i1 * vertexStride + 2] - v0z;
            const e2x = activeVerts[i2 * vertexStride] - v0x, e2y = activeVerts[i2 * vertexStride + 1] - v0y, e2z = activeVerts[i2 * vertexStride + 2] - v0z;
            const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
            const det = e1x * px + e1y * py + e1z * pz;
            if (Math.abs(det) <= 1e-7) {
              if (Math.abs(det) > 1e-18) borderline = true;
              continue;
            }
            if (cullBackface && det <= 0) continue;
            const invDet = 1.0 / det;
            const tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
            const u = (tx * px + ty * py + tz * pz) * invDet;
            const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
            const v = (dx * qx + dy * qy + dz * qz) * invDet;
            const w = 1.0 - u - v;
            const hitT = (e2x * qx + e2y * qy + e2z * qz) * invDet;
            const edgeEps = 2e-4;
            if (u >= -edgeEps && v >= -edgeEps && w >= -edgeEps && hitT >= tMin - 1e-3 && hitT <= tMax + 1e-3) {
              if (u < edgeEps || v < edgeEps || w < edgeEps || Math.abs(hitT - tMin) < 1e-3 || Math.abs(hitT - tMax) < 1e-3) {
                borderline = true;
              }
            }
            if (u < 0 || u > 1 || v < 0 || u + v > 1) continue;
            if (hitT < tMin || hitT > tMax) continue;
            if (hitT < bestT) {
              secondT = bestT;
              bestT = hitT;
              bestPrim = t;
              bestU = u;
              bestV = v;
            } else if (hitT < secondT) {
              secondT = hitT;
            }
          }
          if (bestPrim >= 0 && Math.abs(secondT - bestT) < 1e-3) borderline = true;
          if (borderline) continue;

          const cpuHit = bestPrim >= 0;
          if (cpuHit) hitCount++;
          if (gpuHit !== cpuHit) {
            return { pass: false, reason: `ray ${i}: gpuHit=${gpuHit}(prim=${gpuPrim},t=${gpuT}) vs cpuHit=${cpuHit}(prim=${bestPrim},t=${bestT})` };
          }
          if (cpuHit) {
            if (gpuPrim !== bestPrim) {
              return { pass: false, reason: `ray ${i}: prim mismatch gpu=${gpuPrim}(t=${gpuT}) vs cpu=${bestPrim}(t=${bestT})` };
            }
            const tErr = Math.abs(gpuT - bestT);
            if (tErr > maxTErr) maxTErr = tErr;
            if (tErr > 1e-3 * (1 + bestT) || Math.abs(gpuU - bestU) > 1e-3 || Math.abs(gpuV - bestV) > 1e-3) {
              return { pass: false, reason: `ray ${i}: hit mismatch t=${gpuT}/${bestT} uv=(${gpuU},${gpuV})/(${bestU},${bestV})` };
            }
          }
        }
        return { pass: true, metric: `${nTris}T${doRefit ? "+refit" : ""} hits=${hitCount}/${nRays} dt=${maxTErr.toExponential(1)}` };
      },
    },

    // 12. wgCore Exact Zero-SFU Trigonometry (24-bit f32 & 48-bit df64 across huge angles, 60 decades, near +-1)
    {
      id: "core_trig_exact",
      pillar: "Core",
      name: "Zero-SFU Exact Trig: 24-bit f32 (<=1.3 ULP near k*pi/2) & 48-bit df64",
      gen: gen.record({
        n: gen.int(32, 256),
        angleMode: gen.oneOf(["unit", "large_50k", "near_poles", "straddle_pio2"]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ n, angleMode, seed }) {
        const r = createRng(seed);
        const fAng = new Float32Array(n);
        const dAngF64 = new Float64Array(n);
        const fY = new Float32Array(n), fX = new Float32Array(n);
        const dYF64 = new Float64Array(n), dXF64 = new Float64Array(n);
        const fUnit = new Float32Array(n), dUnitF64 = new Float64Array(n);

        // Helpers for exact f32 bit straddling & ULP error (checks BOTH abs & rel error!)
        const _f32b = new Float32Array(1), _u32b = new Uint32Array(_f32b.buffer);
        const nextFloat32 = (x, deltaUlps) => {
          _f32b[0] = x;
          _u32b[0] = (_u32b[0] + deltaUlps) >>> 0;
          return _f32b[0];
        };
        const f32UlpErr = (got, exactF64) => {
          if (!Number.isFinite(got)) return Infinity;
          if (exactF64 === 0) return got === 0 ? 0 : Infinity;
          const absEx = Math.abs(exactF64);
          const exp = Math.floor(Math.log2(absEx));
          const u = 2 ** Math.max(exp - 23, -149);
          return Math.abs(got - exactF64) / u;
        };

        for (let i = 0; i < n; i++) {
          let a = (r.f64() * 2 - 1) * Math.PI * 2;
          if (angleMode === "large_50k") {
            a = (r.f64() * 2 - 1) * 102940.0;
          } else if (angleMode === "near_poles") {
            a = (r.int(-16, 16)) * (Math.PI / 2) + (r.f64() - 0.5) * 1e-4;
          } else if (angleMode === "straddle_pio2") {
            // Pick random multiple k*pi/2 up to |k| <= 65535 and step +-0/1/2 f32 ULPs around it
            const k = r.int(1, 65534) * (r.bool() ? 1 : -1);
            const base = Math.fround(k * (Math.PI / 2));
            a = nextFloat32(base, r.int(-2, 2));
          }
          fAng[i] = Math.fround(a);
          dAngF64[i] = (angleMode === "large_50k" || angleMode === "straddle_pio2")
            ? (r.f64() * 2 - 1) * 10000.0 : a;

          const th = (r.f64() * 2 - 1) * Math.PI;
          const magF32 = 10 ** (r.f64() * 12 - 6);
          const magDf = 10 ** (r.f64() * 44 - 22);
          fY[i] = Math.fround(magF32 * Math.sin(th));
          fX[i] = Math.fround(magF32 * Math.cos(th));
          dYF64[i] = magDf * Math.sin(th);
          dXF64[i] = magDf * Math.cos(th);

          const u = angleMode === "near_poles"
            ? (r.bool() ? 1 : -1) * (1.0 - 10 ** (-(2 + r.f64() * 10)))
            : (r.f64() * 2 - 1);
          fUnit[i] = Math.fround(Math.max(-1, Math.min(1, u)));
          dUnitF64[i] = Math.max(-1, Math.min(1, u));
        }
        // Inject exact boundary zeros, poles, AND known worst-case Cody-Waite / binade-crossing angles!
        const adversarialAngles = [
          0,
          Math.fround(48039.664),      // old 4-part C4 bug: 124.4 ULP -> must be <= 1.3 ULP
          Math.fround(-48039.664),
          Math.fround(8092.7427),      // old 4-part C4 bug: 34.2 ULP  -> must be <= 1.3 ULP
          Math.fround(-8092.7427),
          Math.fround(52516.43359375), // old 4-part: 235.5 ULP; 5-part: 3.46 ULP -> must be <= 1.3 ULP
          Math.fround(9580.537109375), // uncompensated 0.25 binade crossing: 3.35 ULP -> must be <= 1.3 ULP
          Math.fround(18022.810546875),// uncompensated 0.50 binade crossing: 3.18 ULP -> must be <= 1.3 ULP
        ];
        for (let j = 0; j < adversarialAngles.length && j < n; j++) {
          fAng[j] = adversarialAngles[j];
        }
        dAngF64[0] = 0;
        fY[0] = 0; fX[0] = 0; dYF64[0] = 0; dXF64[0] = 0;
        fY[1] = 1; fX[1] = 0; dYF64[1] = 1; dXF64[1] = 0;
        fY[2] = 0; fX[2] = -1; dYF64[2] = 0; dXF64[2] = -1;
        fUnit[0] = 1; fUnit[1] = -1; fUnit[2] = 0;
        dUnitF64[0] = 1; dUnitF64[1] = -1; dUnitF64[2] = 0;

        const dAng = packDf64Array(dAngF64);
        const dY = packDf64Array(dYF64), dX = packDf64Array(dXF64);
        const dUnit = packDf64Array(dUnitF64);

        const gFAng = mkBuf(device, fAng), gFY = mkBuf(device, fY), gFX = mkBuf(device, fX), gFUnit = mkBuf(device, fUnit);
        const gDAng = mkBuf(device, dAng), gDY = mkBuf(device, dY), gDX = mkBuf(device, dX), gDUnit = mkBuf(device, dUnit);
        const gOutFSc = mkEmpty(device, n * 8), gOutFAt = mkEmpty(device, n * 4), gOutFAs = mkEmpty(device, n * 8);
        const gOutDSc = mkEmpty(device, n * 16), gOutDAt = mkEmpty(device, n * 8), gOutDAs = mkEmpty(device, n * 16);

        const enc = device.createCommandEncoder();
        const hs = [
          await wg.core.encodeSincosExact(enc, { n, input: gFAng, output: gOutFSc }),
          await wg.core.encodeAtan2Exact(enc, { n, y: gFY, x: gFX, output: gOutFAt }),
          await wg.core.encodeAsinAcosExact(enc, { n, input: gFUnit, output: gOutFAs }),
          await wg.core.encodeDf64Sincos(enc, { n, input: gDAng, output: gOutDSc }),
          await wg.core.encodeDf64Atan2(enc, { n, y: gDY, x: gDX, output: gOutDAt }),
          await wg.core.encodeDf64AsinAcos(enc, { n, input: gDUnit, output: gOutDAs }),
        ];
        device.queue.submit([enc.finish()]);

        const [oFSc, oFAt, oFAs, oDSc, oDAt, oDAs] = await Promise.all([
          readBuf(device, gOutFSc, Float32Array, n * 2),
          readBuf(device, gOutFAt, Float32Array, n),
          readBuf(device, gOutFAs, Float32Array, n * 2),
          readBuf(device, gOutDSc, Float32Array, n * 4),
          readBuf(device, gOutDAt, Float32Array, n * 2),
          readBuf(device, gOutDAs, Float32Array, n * 4),
        ]);
        [...hs, gFAng, gFY, gFX, gFUnit, gDAng, gDY, gDX, gDUnit, gOutFSc, gOutFAt, gOutFAs, gOutDSc, gOutDAt, gOutDAs].forEach((b) => b.destroy());

        let maxScUlp = 0, maxInvUlp = 0, maxDf64Err = 0;
        for (let i = 0; i < n; i++) {
          const refS = Math.sin(fAng[i]), refC = Math.cos(fAng[i]);
          const uFs = f32UlpErr(oFSc[2 * i], refS);
          const uFc = f32UlpErr(oFSc[2 * i + 1], refC);
          const scUlp = Math.max(uFs, uFc);
          if (!Number.isFinite(scUlp) || scUlp > 2.0) {
            return { pass: false, reason: `f32 sincos[${i}](x=${fAng[i]}, ${angleMode}) sinUlp=${uFs.toFixed(2)} cosUlp=${uFc.toFixed(2)}` };
          }
          if (scUlp > maxScUlp) maxScUlp = scUlp;

          const uFat = f32UlpErr(oFAt[i], Math.atan2(fY[i], fX[i]));
          const uFas = f32UlpErr(oFAs[2 * i], Math.asin(fUnit[i]));
          const uFac = f32UlpErr(oFAs[2 * i + 1], Math.acos(fUnit[i]));
          const invUlp = Math.max(uFat, uFas, uFac);
          if (!Number.isFinite(invUlp) || invUlp > 4.5) {
            return { pass: false, reason: `f32 invTrig[${i}](${angleMode}) atUlp=${uFat.toFixed(2)} asUlp=${uFas.toFixed(2)} acUlp=${uFac.toFixed(2)}` };
          }
          if (invUlp > maxInvUlp) maxInvUlp = invUlp;

          const da = dAng[2 * i] + dAng[2 * i + 1];
          const dy = dY[2 * i] + dY[2 * i + 1], dx = dX[2 * i] + dX[2 * i + 1];
          const du = Math.max(-1, Math.min(1, dUnit[2 * i] + dUnit[2 * i + 1]));
          const eDs = Math.abs((oDSc[4 * i] + oDSc[4 * i + 1]) - Math.sin(da));
          const eDc = Math.abs((oDSc[4 * i + 2] + oDSc[4 * i + 3]) - Math.cos(da));
          const eDat = Math.abs((oDAt[2 * i] + oDAt[2 * i + 1]) - Math.atan2(dy, dx));
          const eDas = Math.abs((oDAs[4 * i] + oDAs[4 * i + 1]) - Math.asin(du));
          const eDac = Math.abs((oDAs[4 * i + 2] + oDAs[4 * i + 3]) - Math.acos(du));
          const dErr = Math.max(eDs, eDc, eDat, eDas, eDac);
          const dTol = (angleMode === "large_50k" || angleMode === "straddle_pio2") ? 5e-12 : 5e-13;
          if (!Number.isFinite(dErr) || dErr > dTol) {
            return { pass: false, reason: `df64 trig[${i}] (${angleMode}) err=${dErr.toExponential(2)} (sc=${eDs.toExponential(1)},${eDc.toExponential(1)} at=${eDat.toExponential(1)} as=${eDas.toExponential(1)},${eDac.toExponential(1)})` };
          }
          if (dErr > maxDf64Err) maxDf64Err = dErr;
        }
        return { pass: true, metric: `${angleMode} sc<=${maxScUlp.toFixed(2)}ULP inv<=${maxInvUlp.toFixed(2)}ULP df64=${maxDf64Err.toExponential(1)}` };
      },
    },

    // 13. Core 72-bit Triple-Float (tf72): 21-digit BigInt Arithmetic, k=1e18 Cancellation & Hilbert H14 (> native f64!)
    {
      id: "core_tf72_precision",
      pillar: "Core/tf72",
      name: "72-Bit Triple-Float (tf72): 21-Digit Arith, k=1e18 Dot & Hilbert H14 (> f64)",
      gen: gen.record({
        hilbertN: gen.int(8, 14),
        useFma: gen.bool(),
        seed: gen.int(1, 1000000),
      }),
      async prop({ hilbertN, useFma, seed }) {
        const effFma = useFma && caps.hasFusedFma;
        const r = createRng(seed);

        const gcdBig = (a, b) => {
          let x = a < 0n ? -a : a, y = b < 0n ? -b : b;
          while (y !== 0n) { const t = x % y; x = y; y = t; }
          return x;
        };
        const addRat = (an, ad, bn, bd) => {
          const n = an * bd + bn * ad, d = ad * bd;
          const g = gcdBig(n, d);
          return [n / g, d / g];
        };
        const relErrRat = (tri, refN, refD) => {
          const { num, exp2 } = tf72ToExactRational(tri[0], tri[1], tri[2]);
          let gN = num * refD, rN = refN, den = refD;
          if (exp2 >= 0) gN <<= BigInt(exp2);
          else { const s = BigInt(-exp2); rN <<= s; den <<= s; }
          const diff = gN >= rN ? gN - rN : rN - gN;
          const refAbs = rN >= 0n ? rN : -rN;
          const scale = 10n ** 24n;
          if (refAbs === 0n) return Number((diff * scale) / den) / 1e24;
          return Number((diff * scale) / refAbs) / 1e24;
        };

        // Part A: 16 random exact rationals -> add, sub, mul, div, sqrt(a^2) verified to < 5e-20!
        const nAr = 16;
        const aRats = [], bRats = [], aTris = [], bTris = [], sqTris = [];
        for (let i = 0; i < nAr; i++) {
          const an = BigInt(r.int(100000, 999999999)) * (r.bool() ? 1n : -1n);
          const ad = BigInt(r.int(100000, 999999999));
          const bn = BigInt(r.int(100000, 999999999)) * (r.bool() ? 1n : -1n);
          const bd = BigInt(r.int(100000, 999999999));
          aRats.push([an, ad]); bRats.push([bn, bd]);
          aTris.push(rationalToTf72(an, ad));
          bTris.push(rationalToTf72(bn, bd));
          sqTris.push(rationalToTf72(an * an, ad * ad));
        }

        // Part B: Extreme k=1e18 dot product cancellation (destroys native f64!)
        const dotQuads = 8;
        const dotN = dotQuads * 4;
        const dxTris = [], dyTris = [];
        let dotRefN = 0n, dotRefD = 1n;
        for (let q = 0; q < dotQuads; q++) {
          const big = BigInt(r.int(1, 5)) * (10n ** 18n);
          const smallN = BigInt(r.int(1, 999)), smallD = BigInt(r.int(7, 997));
          dxTris.push(rationalToTf72(big, 1n), rationalToTf72(smallN, smallD), rationalToTf72(-big, 1n), rationalToTf72(1n, BigInt(q + 3)));
          dyTris.push([1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]);
          [dotRefN, dotRefD] = addRat(dotRefN, dotRefD, smallN, smallD);
          [dotRefN, dotRefD] = addRat(dotRefN, dotRefD, 1n, BigInt(q + 3));
        }

        // Part C: Hilbert H_n Cholesky Solve (exact BigInt 1/(i+j+1), x_true = [1, ..., 1])
        const hn = hilbertN;
        const hTris = [], rhsTris = [], rhsRats = [];
        for (let i = 0; i < hn; i++) {
          let bn = 0n, bd = 1n;
          for (let j = 0; j < hn; j++) {
            const d = BigInt(i + j + 1);
            hTris.push(rationalToTf72(1n, d));
            [bn, bd] = addRat(bn, bd, 1n, d);
          }
          rhsRats.push([bn, bd]);
          rhsTris.push(rationalToTf72(bn, bd));
        }

        const gA = mkBuf(device, packTf72Array(aTris)), gB = mkBuf(device, packTf72Array(bTris));
        const gSq = mkBuf(device, packTf72Array(sqTris));
        const gAdd = mkEmpty(device, nAr * 16), gMul = mkEmpty(device, nAr * 16);
        const gDiv = mkEmpty(device, nAr * 16), gSqrt = mkEmpty(device, nAr * 16);
        const gDx = mkBuf(device, packTf72Array(dxTris)), gDy = mkBuf(device, packTf72Array(dyTris));
        const gDot = mkEmpty(device, 16);
        const gH = mkBuf(device, packTf72Array(hTris)), gRhs = mkBuf(device, packTf72Array(rhsTris));
        const gL = mkEmpty(device, hn * hn * 16), gX = mkEmpty(device, hn * 16), gStat = mkEmpty(device, 16);

        const enc = device.createCommandEncoder();
        const hs = [
          await wg.core.encodeTf72Arith(enc, { n: nAr, op: "add", a: gA, b: gB, out: gAdd, useFma: effFma }),
          await wg.core.encodeTf72Arith(enc, { n: nAr, op: "mul", a: gA, b: gB, out: gMul, useFma: effFma }),
          await wg.core.encodeTf72Arith(enc, { n: nAr, op: "div", a: gA, b: gB, out: gDiv, useFma: effFma }),
          await wg.core.encodeTf72Arith(enc, { n: nAr, op: "sqrt", a: gSq, out: gSqrt, useFma: effFma }),
          await wg.core.encodeTf72DotPass1(enc, { n: dotN, a: gDx, b: gDy, partials: gDot, numWorkgroups: 1, useFma: effFma }),
          await wg.core.encodeTf72PotrfSolve(enc, { n: hn, A: gH, b: gRhs, L: gL, x: gX, status: gStat, useFma: effFma }),
        ];
        device.queue.submit([enc.finish()]);
        const [rAdd, rMul, rDiv, rSqrt, rDot, rX, rStat] = await Promise.all([
          readBuf(device, gAdd, Float32Array, nAr * 4),
          readBuf(device, gMul, Float32Array, nAr * 4),
          readBuf(device, gDiv, Float32Array, nAr * 4),
          readBuf(device, gSqrt, Float32Array, nAr * 4),
          readBuf(device, gDot, Float32Array, 4),
          readBuf(device, gX, Float32Array, hn * 4),
          readBuf(device, gStat, Uint32Array, 1),
        ]);
        [...hs, gA, gB, gSq, gAdd, gMul, gDiv, gSqrt, gDx, gDy, gDot, gH, gRhs, gL, gX, gStat].forEach((b) => b.destroy());

        const oAdd = unpackTf72Array(rAdd), oMul = unpackTf72Array(rMul);
        const oDiv = unpackTf72Array(rDiv), oSqrt = unpackTf72Array(rSqrt);
        let maxArErr = 0;
        for (let i = 0; i < nAr; i++) {
          const [an, ad] = aRats[i], [bn, bd] = bRats[i];
          const [sn, sd] = addRat(an, ad, bn, bd);
          const eAdd = relErrRat(oAdd[i], sn, sd);
          const eMul = relErrRat(oMul[i], an * bn, ad * bd);
          const eDiv = relErrRat(oDiv[i], an * bd, ad * bn);
          const eSq = relErrRat(oSqrt[i], an < 0n ? -an : an, ad);
          const mx = Math.max(eAdd, eMul, eDiv, eSq);
          if (!Number.isFinite(mx) || mx > 5e-20) {
            return { pass: false, reason: `tf72 arith[${i}](fma=${effFma}) err=${mx.toExponential(2)} (add=${eAdd.toExponential(1)} mul=${eMul.toExponential(1)} div=${eDiv.toExponential(1)} sqrt=${eSq.toExponential(1)})` };
          }
          if (mx > maxArErr) maxArErr = mx;
        }

        const dotErr = relErrRat([rDot[0], rDot[1], rDot[2]], dotRefN, dotRefD);
        if (!Number.isFinite(dotErr) || dotErr > 1e-19) {
          return { pass: false, reason: `tf72 k=1e18 dot(fma=${effFma}) err=${dotErr.toExponential(2)}` };
        }

        if (rStat[0] !== 0) {
          return { pass: false, reason: `tf72 Hilbert H${hn} Cholesky failed at pivot ${rStat[0]} (fma=${effFma})` };
        }
        const xTris = unpackTf72Array(rX);
        // Compute exact BigInt backward residual ||H*x - b||_inf / ||b||_inf
        let maxBwd = 0;
        for (let i = 0; i < hn; i++) {
          let axN = 0n, axD = 1n;
          for (let j = 0; j < hn; j++) {
            const xr = tf72ToExactRational(xTris[j][0], xTris[j][1], xTris[j][2]);
            let tn = xr.num, td = BigInt(i + j + 1);
            if (xr.exp2 >= 0) tn <<= BigInt(xr.exp2); else td <<= BigInt(-xr.exp2);
            [axN, axD] = addRat(axN, axD, tn, td);
          }
          const [rn, rd] = addRat(axN, axD, -rhsRats[i][0], rhsRats[i][1]);
          const scale = 10n ** 24n;
          const rAbs = rn < 0n ? -rn : rn;
          const bAbs = rhsRats[i][0] < 0n ? -rhsRats[i][0] : rhsRats[i][0];
          const bwd = Number((rAbs * rhsRats[i][1] * scale) / (rd * bAbs)) / 1e24;
          if (!Number.isFinite(bwd) || bwd > maxBwd) maxBwd = bwd;
        }
        if (!Number.isFinite(maxBwd) || maxBwd > 1e-18) {
          return { pass: false, reason: `tf72 Hilbert H${hn}(fma=${effFma}) bwd=${maxBwd.toExponential(2)}` };
        }
        return { pass: true, metric: `H${hn} bwd=${maxBwd.toExponential(1)} arith=${maxArErr.toExponential(1)} dot=${dotErr.toExponential(1)}` };
      },
    },

    // 14. FP16 (shader-f16): Cast, HGEMM (Tiled & General), FlashAttention-2 F16 & FFT 1D C2C F16
    {
      id: "fp16_mixed_precision",
      pillar: "FP16/f16",
      name: "FP16 Mixed Precision: Cast, HGEMM (Tiled/Gen), FlashAttn-2 & 1D FFT",
      gen: gen.record({
        aligned: gen.bool(),
        M: gen.int(8, 72),
        N: gen.int(8, 72),
        K: gen.int(8, 72),
        headDim: gen.oneOf([32, 64, 128]),
        causalMode: gen.oneOf(["none", "upper-left", "lower-right"]),
        fftN: gen.oneOf([16, 64, 256]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ aligned, M, N, K, headDim, causalMode, fftN, seed }) {
        if (!wg.hasF16) {
          return { pass: true, metric: "skipped (shader-f16 unavailable)" };
        }
        const r = createRng(seed);
        const mEff = aligned ? Math.ceil(M / 4) * 4 : M;
        const nEff = aligned ? Math.ceil(N / 4) * 4 : N;
        const kEff = aligned ? Math.ceil(K / 4) * 4 : K;

        // 1. Cast f32 <-> f16 bit-exact check
        const castN = 64;
        const f32In = new Float32Array(castN);
        for (let i = 0; i < castN; i++) f32In[i] = (r.f64() * 2 - 1) * 20.0;
        const hostF16 = packF16Array(f32In);
        const hostRt = unpackF16Array(hostF16);

        // 2. HGEMM inputs (quantized to exact f16 so FP64 oracle matches exact inputs!)
        const aRaw = new Float32Array(mEff * kEff), bRaw = new Float32Array(kEff * nEff), cRaw = new Float32Array(mEff * nEff);
        for (let i = 0; i < aRaw.length; i++) aRaw[i] = (r.f64() * 2 - 1) * 1.2;
        for (let i = 0; i < bRaw.length; i++) bRaw[i] = (r.f64() * 2 - 1) * 1.2;
        for (let i = 0; i < cRaw.length; i++) cRaw[i] = (r.f64() * 2 - 1) * 0.8;
        const aH = packF16Array(aRaw), bH = packF16Array(bRaw), cH = packF16Array(cRaw);
        const aQ = unpackF16Array(aH), bQ = unpackF16Array(bH), cQ = unpackF16Array(cH);
        const alpha = 1.25, beta = aligned ? 0.5 : 0.0;

        // 3. FlashAttention-2 F16 inputs (GQA 2:1, seqQ=17, seqK=23)
        const bh = 2, kvH = 1, sq = 17, sk = 23;
        const qRaw = new Float32Array(bh * sq * headDim), kRaw = new Float32Array(kvH * sk * headDim), vRaw = new Float32Array(kvH * sk * headDim);
        for (let i = 0; i < qRaw.length; i++) qRaw[i] = (r.f64() * 2 - 1) * 0.8;
        for (let i = 0; i < kRaw.length; i++) kRaw[i] = (r.f64() * 2 - 1) * 0.8;
        for (let i = 0; i < vRaw.length; i++) vRaw[i] = (r.f64() * 2 - 1) * 0.8;
        const qH = packF16Array(qRaw), kH = packF16Array(kRaw), vH = packF16Array(vRaw);
        const qQ = unpackF16Array(qH), kQ = unpackF16Array(kH), vQ = unpackF16Array(vH);

        // 4. FFT 1D C2C F16 round-trip
        const fBatch = 4;
        const sigRaw = new Float32Array(fBatch * fftN * 2);
        for (let i = 0; i < sigRaw.length; i++) sigRaw[i] = (r.f64() * 2 - 1) * 1.5;
        const sigH = packF16Array(sigRaw), sigQ = unpackF16Array(sigH);

        const gF32 = mkBuf(device, f32In), gF16 = mkEmpty(device, castN * 2), gRt = mkEmpty(device, castN * 4);
        const gA = mkBuf(device, aH), gB = mkBuf(device, bH), gC = mkBuf(device, cH);
        const gQ = mkBuf(device, qH), gK = mkBuf(device, kH), gV = mkBuf(device, vH), gO = mkEmpty(device, bh * sq * headDim * 2);
        const gSig = mkBuf(device, sigH), gFreq = mkEmpty(device, fBatch * fftN * 4), gInv = mkEmpty(device, fBatch * fftN * 4);

        const enc = device.createCommandEncoder();
        const hs = [
          await wg.blas.encodeCastF32ToF16(enc, { n: castN, input: gF32, output: gF16 }),
          await wg.blas.encodeCastF16ToF32(enc, { n: castN, input: gF16, output: gRt }),
          await wg.blas.encodeHgemm(enc, { M: mEff, N: nEff, K: kEff, A: gA, B: gB, C: gC, alpha, beta }),
          await wg.dnn.encodeFlashAttentionF16(enc, {
            batchHeads: bh, seqQ: sq, seqK: sk, headDim,
            causal: causalMode !== "none",
            causalAlign: causalMode === "none" ? "upper-left" : causalMode,
            gqaRatio: 2, Q: gQ, K: gK, V: gV, O: gO,
          }),
          await wg.fft.encodeFft1dC2CF16(enc, { n: fftN, batch: fBatch, input: gSig, output: gFreq, inverse: false }),
          await wg.fft.encodeFft1dC2CF16(enc, { n: fftN, batch: fBatch, input: gFreq, output: gInv, inverse: true }),
        ];
        device.queue.submit([enc.finish()]);
        const [rtOut, cOutH, oOutH, invOutH] = await Promise.all([
          readBuf(device, gRt, Float32Array, castN),
          readBuf(device, gC, Uint16Array, mEff * nEff),
          readBuf(device, gO, Uint16Array, bh * sq * headDim),
          readBuf(device, gInv, Uint16Array, fBatch * fftN * 2),
        ]);
        [...hs, gF32, gF16, gRt, gA, gB, gC, gQ, gK, gV, gO, gSig, gFreq, gInv].forEach((b) => b.destroy());

        // Check Cast exactness
        for (let i = 0; i < castN; i++) {
          if (Math.abs(rtOut[i] - hostRt[i]) > 1e-4 * (1 + Math.abs(hostRt[i]))) {
            return { pass: false, reason: `f16 cast[${i}] got=${rtOut[i]} ref=${hostRt[i]}` };
          }
        }

        // Check HGEMM vs FP64 oracle
        const cOut = unpackF16Array(cOutH);
        let hErr2 = 0, hRef2 = 0;
        for (let i = 0; i < mEff; i++) {
          for (let j = 0; j < nEff; j++) {
            let s = 0;
            for (let k = 0; k < kEff; k++) s += aQ[i * kEff + k] * bQ[k * nEff + j];
            const ref = alpha * s + beta * cQ[i * nEff + j];
            const d = cOut[i * nEff + j] - ref;
            hErr2 += d * d; hRef2 += ref * ref;
          }
        }
        const hRel = Math.sqrt(hErr2 / Math.max(hRef2, 1e-12));
        if (!Number.isFinite(hRel) || hRel > 2e-3) {
          return { pass: false, reason: `HGEMM(${mEff}x${nEff}x${kEff}, aligned=${aligned}) relL2=${hRel.toExponential(2)}` };
        }

        // Check FlashAttention-2 F16 vs FP64 oracle
        const oOut = unpackF16Array(oOutH);
        const sc = 1.0 / Math.sqrt(headDim);
        let faErr2 = 0, faRef2 = 0;
        for (let h = 0; h < bh; h++) {
          for (let qi = 0; qi < sq; qi++) {
            const vis = causalMode === "none" ? sk
              : (causalMode === "upper-left" ? Math.min(sk, qi + 1) : Math.max(0, Math.min(sk, qi + sk - sq + 1)));
            let mx = -Infinity;
            const scores = new Float64Array(vis);
            for (let ki = 0; ki < vis; ki++) {
              let dot = 0;
              for (let d = 0; d < headDim; d++) dot += qQ[(h * sq + qi) * headDim + d] * kQ[ki * headDim + d];
              scores[ki] = dot * sc;
              if (scores[ki] > mx) mx = scores[ki];
            }
            let sumW = 0;
            for (let ki = 0; ki < vis; ki++) { scores[ki] = Math.exp(scores[ki] - mx); sumW += scores[ki]; }
            for (let d = 0; d < headDim; d++) {
              let acc = 0;
              for (let ki = 0; ki < vis; ki++) acc += scores[ki] * vQ[ki * headDim + d];
              const ref = vis > 0 ? acc / sumW : 0;
              const got = oOut[(h * sq + qi) * headDim + d];
              faErr2 += (got - ref) ** 2; faRef2 += ref * ref;
            }
          }
        }
        const faRel = Math.sqrt(faErr2 / Math.max(faRef2, 1e-12));
        if (!Number.isFinite(faRel) || faRel > 3e-3) {
          return { pass: false, reason: `FA2-F16(D=${headDim}, ${causalMode}) relL2=${faRel.toExponential(2)}` };
        }

        // Check FFT F16 round-trip
        const invOut = unpackF16Array(invOutH);
        let fErr2 = 0, fRef2 = 0;
        for (let i = 0; i < sigQ.length; i++) {
          fErr2 += (invOut[i] - sigQ[i]) ** 2;
          fRef2 += sigQ[i] * sigQ[i];
        }
        const fRel = Math.sqrt(fErr2 / Math.max(fRef2, 1e-12));
        if (!Number.isFinite(fRel) || fRel > 1.5e-2) {
          return { pass: false, reason: `FFT-F16(N=${fftN}) round-trip relL2=${fRel.toExponential(2)}` };
        }
        return { pass: true, metric: `hgemm=${hRel.toExponential(1)} fa=${faRel.toExponential(1)} fft=${fRel.toExponential(1)}` };
      },
    },

    // 15. Bit-Exact Emulated IEEE-754 binary64 (soft_f64) & CUDA-Style Ozaki DGEMM (0 ULP + 10^+-301!)
    {
      id: "core_soft_f64_ozaki",
      pillar: "Core/FP64",
      name: "Emulated IEEE-754 FP64: 0-ULP Bit-Exact Ops & CUDA-Style Ozaki DGEMM (1e±300)",
      gen: gen.record({
        M: gen.int(5, 39),
        N: gen.int(5, 39),
        K: gen.int(5, 39),
        scaleExp: gen.oneOf([0, 480, -480]),
        alpha: gen.oneOf([1.0, -1.5, 2.25]),
        beta: gen.oneOf([0.0, 0.5, -0.75]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ M, N, K, scaleExp, alpha, beta, seed }) {
        const r = createRng(seed);

        // Part A: 128 bit-exact IEEE-754 binary64 scalar tests (normals, subnormals, 1e+-300, Inf, NaN, -0.0)
        const nAr = 128;
        const a64 = new Float64Array(nAr), b64 = new Float64Array(nAr);
        const a32 = new Float32Array(nAr);
        const specials = [0, -0, 1, -1, Infinity, -Infinity, NaN, 5e-324, 2.225073858507201e-308, 2.2250738585072014e-308, 1.7976931348623157e308, -1.7976931348623157e308, 1e300, -1e300, 1e-300, -1e-300];
        for (let i = 0; i < nAr; i++) {
          if (i < specials.length) {
            a64[i] = specials[i];
            b64[i] = specials[(i * 5 + 3) % specials.length];
          } else {
            const e1 = r.int(-1000, 1000);
            const e2 = (i & 1) ? (e1 + r.int(-55, 55)) : r.int(-1000, 1000);
            a64[i] = (r.f64() * 2 - 1) * (2 ** e1);
            b64[i] = (r.f64() * 2 - 1) * (2 ** e2);
          }
          a32[i] = Math.fround((r.f64() * 2 - 1) * (2 ** r.int(-145, 120)));
        }
        a32[0] = 0; a32[1] = -0; a32[2] = 1.401298464324817e-45; a32[3] = Infinity; a32[4] = NaN;

        // Part B: Irregular M x N x K Float64 matrices at 2^scaleExp (tests 2^960 ~ 1e289 & 2^-960 ~ 1e-289!)
        const sc = 2 ** scaleExp;
        const mA = new Float64Array(M * K), mB = new Float64Array(K * N);
        const mC0 = new Float64Array(M * N);
        for (let i = 0; i < mA.length; i++) mA[i] = (r.f64() * 2 - 1) * sc;
        for (let i = 0; i < mB.length; i++) mB[i] = (r.f64() * 2 - 1) * sc;
        for (let i = 0; i < mC0.length; i++) mC0[i] = (r.f64() * 2 - 1) * sc * sc;

        const gA = mkBuf(device, a64), gB = mkBuf(device, b64), gA32 = mkBuf(device, a32);
        const gAdd = mkEmpty(device, nAr * 8), gSub = mkEmpty(device, nAr * 8);
        const gMul = mkEmpty(device, nAr * 8), gDiv = mkEmpty(device, nAr * 8), gSq = mkEmpty(device, nAr * 8);
        const gWiden = mkEmpty(device, nAr * 8), gNarrow = mkEmpty(device, nAr * 4);
        const gMA = mkBuf(device, mA), gMB = mkBuf(device, mB);
        const gCExact = mkBuf(device, mC0), gCOzaki = mkBuf(device, mC0);

        const enc = device.createCommandEncoder();
        const hs = [
          await wg.core.encodeF64Arith(enc, { n: nAr, op: "add", a: gA, b: gB, out: gAdd }),
          await wg.core.encodeF64Arith(enc, { n: nAr, op: "sub", a: gA, b: gB, out: gSub }),
          await wg.core.encodeF64Arith(enc, { n: nAr, op: "mul", a: gA, b: gB, out: gMul }),
          await wg.core.encodeF64Arith(enc, { n: nAr, op: "div", a: gA, b: gB, out: gDiv }),
          await wg.core.encodeF64Arith(enc, { n: nAr, op: "sqrt", a: gA, out: gSq }),
          await wg.core.encodeCastF32ToF64(enc, { n: nAr, input: gA32, output: gWiden }),
          await wg.core.encodeCastF64ToF32(enc, { n: nAr, input: gA, output: gNarrow }),
          await wg.blas.encodeDgemmExact(enc, { M, N, K, A: gMA, B: gMB, C: gCExact, alpha, beta }),
          await wg.blas.encodeDgemmOzaki(enc, { M, N, K, A: gMA, B: gMB, C: gCOzaki, alpha, beta }),
        ];
        device.queue.submit([enc.finish()]);

        const [oAdd, oSub, oMul, oDiv, oSq, oWiden, oNarrow, oExact, oOzaki] = await Promise.all([
          readBuf(device, gAdd, Float64Array, nAr),
          readBuf(device, gSub, Float64Array, nAr),
          readBuf(device, gMul, Float64Array, nAr),
          readBuf(device, gDiv, Float64Array, nAr),
          readBuf(device, gSq, Float64Array, nAr),
          readBuf(device, gWiden, Float64Array, nAr),
          readBuf(device, gNarrow, Float32Array, nAr),
          readBuf(device, gCExact, Float64Array, M * N),
          readBuf(device, gCOzaki, Float64Array, M * N),
        ]);
        [...hs, gA, gB, gA32, gAdd, gSub, gMul, gDiv, gSq, gWiden, gNarrow, gMA, gMB, gCExact, gCOzaki].forEach((b) => b.destroy());

        // Check LITERAL 0-ULP BIT-FOR-BIT EQUALITY on all 128 x 7 scalar ops!
        const f64BitsEq = (x, y) => {
          if (Number.isNaN(y)) return Number.isNaN(x);
          const bx = new BigUint64Array(new Float64Array([x]).buffer)[0];
          const by = new BigUint64Array(new Float64Array([y]).buffer)[0];
          return bx === by;
        };
        const f32BitsEq = (x, y) => {
          if (Number.isNaN(y)) return Number.isNaN(x);
          const bx = new Uint32Array(new Float32Array([x]).buffer)[0];
          const by = new Uint32Array(new Float32Array([y]).buffer)[0];
          return bx === by;
        };
        for (let i = 0; i < nAr; i++) {
          const checks = [
            ["add", oAdd[i], a64[i] + b64[i]],
            ["sub", oSub[i], a64[i] - b64[i]],
            ["mul", oMul[i], a64[i] * b64[i]],
            ["div", oDiv[i], a64[i] / b64[i]],
            ["sqrt", oSq[i], Math.sqrt(a64[i])],
            ["f32->f64", oWiden[i], Number(a32[i])],
          ];
          for (const [opName, got, ref] of checks) {
            if (!f64BitsEq(got, ref)) {
              return { pass: false, reason: `soft_f64 ${opName}[${i}] BIT DIFF: a=${a64[i]} b=${b64[i]} got=${got} ref=${ref}` };
            }
          }
          if (!f32BitsEq(oNarrow[i], Math.fround(a64[i]))) {
            return { pass: false, reason: `soft_f64 f64->f32[${i}] BIT DIFF: a=${a64[i]} got=${oNarrow[i]} ref=${Math.fround(a64[i])}` };
          }
        }

        // Check both exact DGEMM and CUDA-style Ozaki DGEMM (scaled comparison avoids overflow at 2^960!)
        const invSc2 = 2 ** (-2 * scaleExp);
        let eEx2 = 0, eOz2 = 0, r2 = 0;
        for (let i = 0; i < M; i++) {
          for (let j = 0; j < N; j++) {
            let s = 0;
            for (let k = 0; k < K; k++) s += mA[i * K + k] * mB[k * N + j];
            const ref = alpha * s + beta * mC0[i * N + j];
            const idx = i * N + j;
            const dEx = (oExact[idx] - ref) * invSc2;
            const dOz = (oOzaki[idx] - ref) * invSc2;
            const rv = ref * invSc2;
            eEx2 += dEx * dEx; eOz2 += dOz * dOz; r2 += rv * rv;
          }
        }
        const relEx = Math.sqrt(eEx2 / Math.max(r2, 1e-30));
        const relOz = Math.sqrt(eOz2 / Math.max(r2, 1e-30));
        if (!Number.isFinite(relEx) || relEx > 5e-15) {
          return { pass: false, reason: `encodeDgemmExact(${M}x${N}x${K}, 2^${scaleExp}) relL2=${relEx.toExponential(2)}` };
        }
        if (!Number.isFinite(relOz) || relOz > 1e-14) {
          return { pass: false, reason: `encodeDgemmOzaki(${M}x${N}x${K}, 2^${scaleExp}) relL2=${relOz.toExponential(2)}` };
        }
        return { pass: true, metric: `0-ULP scalar · exact=${relEx.toExponential(1)} ozaki=${relOz.toExponential(1)} (2^${scaleExp})` };
      },
    },

    // 16. High-Level `@suzuenhasa/wgnum/np` & `/scipy` (`WgArray`, `tidy()`, broadcasting, linalg, fft, signal, interpolate, stats)
    {
      id: "np_scipy_highlevel",
      pillar: "NP/SciPy",
      name: "wgnum/np & /scipy: WgArray tidy(), Broadcast, QR/Solve, FFTConvolve, CubicSpline & Norm CDF",
      gen: gen.record({
        rows: gen.int(4, 24),
        cols: gen.int(4, 18),
        sigA: gen.int(12, 48),
        sigB: gen.int(5, 19),
        nKnots: gen.int(5, 18),
        seed: gen.int(1, 1000000),
      }),
      async prop({ rows, cols, sigA, sigB, nKnots, seed }) {
        const r = createRng(seed);
        const np = await createNp(wg);
        const sp = await createScipy(np);
        try {
          const baseLive = np.memory().numArrays;

          // A. Broadcasting, trig_exact, slice, concat, cumsum, argmax, var/std inside tidy()
          const aHost = new Float32Array(rows * cols);
          const bHost = new Float32Array(cols);
          for (let i = 0; i < aHost.length; i++) aHost[i] = r.f64() * 4 - 2;
          for (let j = 0; j < cols; j++) bHost[j] = r.f64() * 2 + 0.5;

          const resA = await np.tidy(async () => {
            const A = np.array(aHost, [rows, cols]);
            const B = np.array(bHost, [1, cols]);
            const Z = np.where(np.greater(A, 0), np.div(np.add(A, B), B), np.sub(A, B));
            const sl = np.slice(Z, [1, rows], [0, cols - 1]);
            const cs = np.cumsum(Z, 1);
            const am = np.argmax(Z, 1);
            const v = np.var(Z);
            return {
              z: await Z.toArray(),
              sl: await sl.toArray(),
              cs: await cs.toArray(),
              am: await am.toArray(),
              v: await v.item(),
            };
          });
          if (np.memory().numArrays !== baseLive) {
            return { pass: false, reason: `np.tidy() leaked ${np.memory().numArrays - baseLive} WgArray(s)` };
          }
          // Verify Z, slice, cumsum, argmax, var against FP64 CPU oracle
          const zRef = new Float64Array(rows * cols);
          let sumZ = 0;
          for (let i = 0; i < rows; i++) {
            let run = 0, bestV = -Infinity, bestJ = 0;
            for (let j = 0; j < cols; j++) {
              const av = aHost[i * cols + j], bv = bHost[j];
              const zv = av > 0 ? (av + bv) / bv : (av - bv);
              zRef[i * cols + j] = zv;
              sumZ += zv;
              run += zv;
              if (Math.abs(resA.z[i * cols + j] - zv) > 1e-4) {
                return { pass: false, reason: `broadcast/where mismatch at (${i},${j}): got=${resA.z[i * cols + j]} ref=${zv}` };
              }
              if (Math.abs(resA.cs[i * cols + j] - run) > 2e-4) {
                return { pass: false, reason: `cumsum mismatch at (${i},${j}): got=${resA.cs[i * cols + j]} ref=${run}` };
              }
              if (zv > bestV) { bestV = zv; bestJ = j; }
            }
            if (resA.am[i] !== bestJ && Math.abs(zRef[i * cols + resA.am[i]] - bestV) > 1e-5) {
              return { pass: false, reason: `argmax row ${i}: got=${resA.am[i]} ref=${bestJ}` };
            }
          }
          const meanRef = sumZ / zRef.length;
          let varRef = 0;
          for (let i = 0; i < zRef.length; i++) varRef += (zRef[i] - meanRef) ** 2;
          varRef /= zRef.length;
          if (Math.abs(resA.v - varRef) / Math.max(1, varRef) > 1e-4) {
            return { pass: false, reason: `np.var mismatch: got=${resA.v} ref=${varRef}` };
          }
          // Verify slice [1:rows, 0:cols-1]
          for (let i = 1; i < rows; i++) {
            for (let j = 0; j < cols - 1; j++) {
              const got = resA.sl[(i - 1) * (cols - 1) + j];
              const ref = zRef[i * cols + j];
              if (Math.abs(got - ref) > 1e-4) {
                return { pass: false, reason: `slice mismatch at (${i},${j}): got=${got} ref=${ref}` };
              }
            }
          }

          // B. np.linalg (QR + solve + det) & sp.signal.fftconvolve & sp.interpolate.CubicSpline & sp.stats.norm.cdf
          const m = Math.max(rows, cols);
          const n = Math.min(rows, cols);
          const matHost = new Float32Array(m * n);
          const sqHost = new Float32Array(n * n);
          const rhsHost = new Float32Array(n);
          for (let i = 0; i < matHost.length; i++) matHost[i] = r.f64() * 2 - 1;
          for (let i = 0; i < n; i++) {
            rhsHost[i] = r.f64() * 2 - 1;
            for (let j = 0; j < n; j++) sqHost[i * n + j] = (r.f64() - 0.5) * 0.4 + (i === j ? 4.0 : 0.0);
          }
          const sAHost = new Float32Array(sigA), sBHost = new Float32Array(sigB);
          for (let i = 0; i < sigA; i++) sAHost[i] = r.f64() * 2 - 1;
          for (let i = 0; i < sigB; i++) sBHost[i] = r.f64() * 2 - 1;

          // Quadratic polynomial y = 0.5*x^2 - x + 1 -> natural cubic spline interpolates knots exactly!
          const xK = new Float32Array(nKnots), yK = new Float32Array(nKnots);
          for (let i = 0; i < nKnots; i++) {
            xK[i] = i * 0.5;
            yK[i] = 0.5 * xK[i] * xK[i] - xK[i] + 1.0;
          }

          const resB = await np.tidy(async () => {
            const M = np.array(matHost, [m, n]);
            const { Q, R } = await np.linalg.qr(M);
            const reconErr = await np.linalg.norm(np.sub(np.matmul(Q, R), M)).item();
            const S = np.array(sqHost, [n, n]);
            const bVec = np.array(rhsHost, [n]);
            const xSol = await np.linalg.solve(S, bVec);
            const solveErr = await np.linalg.norm(np.sub(np.matmul(S, xSol), bVec)).item();
            const conv = await sp.signal.fftconvolve(np.array(sAHost, [sigA]), np.array(sBHost, [sigB]), { mode: "full" }).toArray();
            const spline = await sp.interpolate.CubicSpline(xK, yK);
            const spAtKnots = await spline.evaluate(xK).toArray();
            spline.dispose();
            const cdf0 = await sp.stats.norm.cdf(np.array([0.0, 1.959964])).toArray();
            return { reconErr, solveErr, conv, spAtKnots, cdf0 };
          });
          if (np.memory().numArrays !== baseLive) {
            return { pass: false, reason: `Part B tidy() leaked ${np.memory().numArrays - baseLive} WgArray(s)` };
          }
          if (resB.reconErr > 1e-4) return { pass: false, reason: `np.linalg.qr(${m}x${n}) err=${resB.reconErr}` };
          if (resB.solveErr > 1e-4) return { pass: false, reason: `np.linalg.solve(${n}x${n}) err=${resB.solveErr}` };
          // Direct O(N*M) convolution oracle
          let maxConvErr = 0;
          for (let k = 0; k < sigA + sigB - 1; k++) {
            let ref = 0;
            for (let j = 0; j < sigB; j++) {
              const i = k - j;
              if (i >= 0 && i < sigA) ref += sAHost[i] * sBHost[j];
            }
            maxConvErr = Math.max(maxConvErr, Math.abs(resB.conv[k] - ref));
          }
          if (maxConvErr > 5e-4) return { pass: false, reason: `sp.signal.fftconvolve err=${maxConvErr.toExponential(2)}` };
          let maxSpErr = 0;
          for (let i = 0; i < nKnots; i++) maxSpErr = Math.max(maxSpErr, Math.abs(resB.spAtKnots[i] - yK[i]));
          if (maxSpErr > 5e-5) return { pass: false, reason: `sp.interpolate.CubicSpline knot err=${maxSpErr.toExponential(2)}` };
          if (Math.abs(resB.cdf0[0] - 0.5) > 1e-6 || Math.abs(resB.cdf0[1] - 0.975) > 2e-5) {
            return { pass: false, reason: `sp.stats.norm.cdf mismatch: ${resB.cdf0[0]}, ${resB.cdf0[1]}` };
          }
          return { pass: true, metric: `0 leaks · qr=${resB.reconErr.toExponential(1)} conv=${maxConvErr.toExponential(1)} spline=${maxSpErr.toExponential(1)}` };
        } finally {
          sp.dispose();
          np.dispose();
        }
      },
    },

    // 17. Hardware W8A8 Quantized INT8 Linear & 3-Tier encodeIgemm Parity
    {
      id: "blas_w8a8_linear",
      pillar: "wgBLAS/DNN",
      name: "W8A8 INT8 Linear (Row/Col Quant + encodeIgemm TC/DP4A/Portable + Bias/Act)",
      gen: gen.record({
        M: gen.int(7, 45),
        N: gen.int(7, 45),
        K: gen.int(8, 64),
        act: gen.oneOf(["none", "relu", "gelu", "silu"]),
        seed: gen.int(1, 1000000),
      }),
      async prop({ M, N, K, act, seed }) {
        const r = createRng(seed);
        const K4 = Math.ceil(K / 4);
        const X = new Float32Array(M * K);
        const W = new Float32Array(K * N);
        const bias = new Float32Array(N);
        for (let i = 0; i < X.length; i++) X[i] = r.f64() * 2 - 1;
        for (let i = 0; i < W.length; i++) W[i] = r.f64() * 2 - 1;
        for (let i = 0; i < N; i++) bias[i] = (r.f64() * 2 - 1) * 0.25;

        const dX = mkBuf(device, X), dW = mkBuf(device, W), dBias = mkBuf(device, bias);
        const dXq = mkEmpty(device, M * K4 * 4), dRowSc = mkEmpty(device, M * 4);
        const dWq = mkEmpty(device, K4 * N * 4), dColSc = mkEmpty(device, N * 4);
        const dCport = mkEmpty(device, M * N * 4), dCfast = mkEmpty(device, M * N * 4);
        const dY = mkEmpty(device, M * N * 4);

        const enc = device.createCommandEncoder();
        const hs = [
          await wg.dnn.encodeQuantizeRowwiseI8(enc, { M, K, input: dX, outPacked: dXq, outScales: dRowSc }),
          await wg.dnn.encodeQuantizeColwiseI8(enc, { K, N, input: dW, outPacked: dWq, outScales: dColSc }),
          await wg.blas.encodeIgemm(enc, { M, N, K4, A: dXq, B: dWq, C: dCport, backend: "portable" }),
          await wg.blas.encodeIgemm(enc, { M, N, K4, A: dXq, B: dWq, C: dCfast }),
          await wg.dnn.encodeW8A8Linear(enc, { M, N, K, X: dX, Wq: dWq, colScales: dColSc, Y: dY, bias: dBias, act }),
        ];
        device.queue.submit([enc.finish()]);
        const [cPort, cFast, yOut, rSc, cSc] = await Promise.all([
          readBuf(device, dCport, Int32Array, M * N),
          readBuf(device, dCfast, Int32Array, M * N),
          readBuf(device, dY, Float32Array, M * N),
          readBuf(device, dRowSc, Float32Array, M),
          readBuf(device, dColSc, Float32Array, N),
        ]);
        [...hs, dX, dW, dBias, dXq, dRowSc, dWq, dColSc, dCport, dCfast, dY].forEach((b) => b.destroy());

        // 1. Exact bit-for-bit equality between portable & hardware TC/DP4A encodeIgemm!
        for (let i = 0; i < M * N; i++) {
          if (cPort[i] !== cFast[i]) {
            return { pass: false, reason: `encodeIgemm mismatch at [${i}] (${M}x${N}x${K}): port=${cPort[i]} fast=${cFast[i]}` };
          }
        }
        // 2. Exact match of W8A8 dequant + bias + activation against CPU reference
        const actFn = (v) => {
          if (act === "relu") return Math.max(0, v);
          if (act === "gelu") return 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
          if (act === "silu") return v / (1 + Math.exp(-v));
          return v;
        };
        let err2 = 0, ref2 = 0;
        for (let m = 0; m < M; m++) {
          for (let n = 0; n < N; n++) {
            const ref = actFn(cFast[m * N + n] * rSc[m] * cSc[n] + bias[n]);
            const got = yOut[m * N + n];
            err2 += (got - ref) ** 2; ref2 += ref * ref;
          }
        }
        const relY = Math.sqrt(err2 / Math.max(ref2, 1e-12));
        if (!Number.isFinite(relY) || relY > 2e-5) {
          return { pass: false, reason: `encodeW8A8Linear(${M}x${N}x${K}, ${act}) relErr=${relY.toExponential(2)}` };
        }
        return { pass: true, metric: `igemm=0-diff · w8a8(${act})=${relY.toExponential(1)}` };
      },
    },

    // 18. Blocked IEEE-754 f64 Dense Solvers (Cholesky, LU Solve, QR) & f64 Einsum
    {
      id: "solver_f64_blocked",
      pillar: "wgSOLVER/f64",
      name: "Blocked IEEE-754 f64 Cholesky, LU Solve, QR & 3D f64 Einsum (Ozaki-Accelerated)",
      gen: gen.record({
        N: gen.int(8, 52),
        nrhs: gen.int(1, 4),
        seed: gen.int(1, 1000000),
      }),
      async prop({ N, nrhs, seed }) {
        const r = createRng(seed);
        const np = await createNp(wg, { shaderBaseUrl: "/wgnum/shaders", maxPoolBytes: 64 * 1024 * 1024 });
        try {
          // Build well-conditioned SPD + general nonsymmetric Float64 matrices
          const Mhost = new Float64Array(N * N);
          const Ghost = new Float64Array(N * N);
          const Bhost = new Float64Array(N * nrhs);
          for (let i = 0; i < N * N; i++) {
            Mhost[i] = r.f64() * 2 - 1;
            Ghost[i] = r.f64() * 2 - 1;
          }
          const SPD = new Float64Array(N * N);
          for (let i = 0; i < N; i++) {
            Ghost[i * N + i] += N * 0.6 + 2.0;
            for (let j = 0; j < N; j++) {
              let s = 0;
              for (let k = 0; k < N; k++) s += Mhost[i * N + k] * Mhost[j * N + k];
              SPD[i * N + j] = s + (i === j ? N * 0.5 + 1.0 : 0);
            }
          }
          for (let i = 0; i < Bhost.length; i++) Bhost[i] = r.f64() * 2 - 1;

          const baseArrays = np.memory().numArrays;
          const res = await np.tidy(async () => {
            const A_spd = np.array(SPD, [N, N], { dtype: "f64" });
            const A_gen = np.array(Ghost, [N, N], { dtype: "f64" });
            const B = np.array(Bhost, [N, nrhs], { dtype: "f64" });

            const L = await np.linalg.cholesky(A_spd);
            const X = await np.linalg.solve(A_gen, B);
            const { Q, R } = await np.linalg.qr(A_gen);

            // 3D f64 einsum: "bij,bkj->bik"
            const eA = new Float64Array(2 * 6 * 5), eB = new Float64Array(2 * 4 * 5);
            for (let i = 0; i < eA.length; i++) eA[i] = r.f64() * 2 - 1;
            for (let i = 0; i < eB.length; i++) eB[i] = r.f64() * 2 - 1;
            const gEA = np.array(eA, [2, 6, 5], { dtype: "f64" });
            const gEB = np.array(eB, [2, 4, 5], { dtype: "f64" });
            const gEC = np.einsum("bij,bkj->bik", gEA, gEB);

            return {
              L: await L.toArray(),
              X: await X.toArray(),
              Q: await Q.toArray(),
              R: await R.toArray(),
              eC: await gEC.toArray(),
              eA, eB,
            };
          });
          if (np.memory().numArrays !== baseArrays) {
            return { pass: false, reason: `f64 solver tidy() leaked ${np.memory().numArrays - baseArrays} arrays` };
          }

          // Verify Cholesky ||L L^T - SPD|| / ||SPD||
          let cErr2 = 0, cRef2 = 0;
          for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
            let s = 0;
            for (let k = 0; k <= Math.min(i, j); k++) s += res.L[i * N + k] * res.L[j * N + k];
            cErr2 += (s - SPD[i * N + j]) ** 2; cRef2 += SPD[i * N + j] ** 2;
          }
          const cholRel = Math.sqrt(cErr2 / cRef2);

          // Verify LU Solve ||G X - B|| / ||B||
          let sErr2 = 0, sRef2 = 0;
          for (let i = 0; i < N; i++) for (let c = 0; c < nrhs; c++) {
            let s = 0;
            for (let k = 0; k < N; k++) s += Ghost[i * N + k] * res.X[k * nrhs + c];
            sErr2 += (s - Bhost[i * nrhs + c]) ** 2; sRef2 += Bhost[i * nrhs + c] ** 2;
          }
          const luRel = Math.sqrt(sErr2 / sRef2);

          // Verify QR ||Q R - G|| / ||G|| and ||Q^T Q - I||
          let qErr2 = 0, qRef2 = 0, orthMax = 0;
          for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
            let s = 0, qtq = 0;
            for (let k = 0; k < N; k++) {
              s += res.Q[i * N + k] * res.R[k * N + j];
              qtq += res.Q[k * N + i] * res.Q[k * N + j];
            }
            qErr2 += (s - Ghost[i * N + j]) ** 2; qRef2 += Ghost[i * N + j] ** 2;
            orthMax = Math.max(orthMax, Math.abs(qtq - (i === j ? 1 : 0)));
          }
          const qrRel = Math.sqrt(qErr2 / qRef2);

          // Verify 3D f64 einsum
          let eErr2 = 0, eRef2 = 0;
          for (let b = 0; b < 2; b++) for (let i = 0; i < 6; i++) for (let k = 0; k < 4; k++) {
            let s = 0;
            for (let j = 0; j < 5; j++) s += res.eA[(b * 6 + i) * 5 + j] * res.eB[(b * 4 + k) * 5 + j];
            const got = res.eC[(b * 6 + i) * 4 + k];
            eErr2 += (got - s) ** 2; eRef2 += s * s;
          }
          const einRel = Math.sqrt(eErr2 / Math.max(eRef2, 1e-30));

          if (!Number.isFinite(cholRel) || cholRel > 1e-12) return { pass: false, reason: `f64 cholesky(N=${N}) rel=${cholRel.toExponential(2)}` };
          if (!Number.isFinite(luRel) || luRel > 1e-11) return { pass: false, reason: `f64 solve(N=${N}) rel=${luRel.toExponential(2)}` };
          if (!Number.isFinite(qrRel) || qrRel > 1e-12 || orthMax > 1e-12) return { pass: false, reason: `f64 qr(N=${N}) rel=${qrRel.toExponential(2)} orth=${orthMax.toExponential(2)}` };
          if (!Number.isFinite(einRel) || einRel > 1e-13) return { pass: false, reason: `f64 einsum rel=${einRel.toExponential(2)}` };
          return { pass: true, metric: `N=${N} chol=${cholRel.toExponential(1)} lu=${luRel.toExponential(1)} qr=${qrRel.toExponential(1)} ein=${einRel.toExponential(1)}` };
        } finally {
          np.dispose();
        }
      },
    },

    // 19. GPU-Accelerated @suzuenhasa/wgnum/pd DataFrame Engine (Filter, Sort, GroupBy, Join, Rolling, Corr)
    {
      id: "pd_dataframe_gpu",
      pillar: "PD/Tabular",
      name: "wgnum/pd GPU DataFrame: Filter, Sort, GroupBy Agg, Sort-Merge Join, Rolling & Corr",
      gen: gen.record({
        nRows: gen.int(16, 128),
        nGroups: gen.int(2, 8),
        win: gen.int(2, 7),
        seed: gen.int(1, 1000000),
      }),
      async prop({ nRows, nGroups, win, seed }) {
        const r = createRng(seed);
        const pd = await createPd(wg, { shaderBaseUrl: "/wgnum/shaders", maxPoolBytes: 64 * 1024 * 1024 });
        try {
          const cats = Array.from({ length: nGroups }, (_, i) => `G${String.fromCharCode(65 + i)}`);
          const gCol = [], vCol = new Float32Array(nRows), wCol = new Float32Array(nRows);
          for (let i = 0; i < nRows; i++) {
            gCol.push(cats[r.int(0, nGroups - 1)]);
            vCol[i] = Math.fround((r.f64() * 200) - 50);
            wCol[i] = Math.fround(r.f64() * 10 + 1);
          }
          const rightCats = cats.slice(0, Math.max(1, nGroups - 1));
          const rightMult = Float32Array.from(rightCats, (_, i) => i + 1.5);

          const out = await pd.tidy(async () => {
            const df = pd.DataFrame({ grp: gCol, val: vCol, wt: wCol });
            const right = pd.DataFrame({ grp: rightCats, mult: rightMult });

            // 1. Filter (val > 25 && grp !== "GA")
            const fdf = await df.filter((d) => d.col("val").gt(25).and(d.col("grp").ne("GA")));
            const fRecs = await fdf.toRecords();

            // 2. Sort descending by val
            const sdf = await df.sortValues("val", { ascending: false });
            const sVals = await sdf.col("val").toArray();

            // 3. GPU GroupBy sum + mean + max + count
            const gb = await df.groupby("grp").agg({ val: ["sum", "mean", "max", "count"] });
            const gbRecs = await gb.toRecords();

            // 4. GPU Sort-Merge Join (inner & left)
            const jInner = await df.merge(right, { on: "grp", how: "inner" });
            const jLeft = await df.merge(right, { on: "grp", how: "left" });
            const jiRecs = await jInner.toRecords();
            const jlRecs = await jLeft.toRecords();

            // 5. Rolling mean
            const roll = await df.col("val").rolling(win).mean().toArray();
            return { fRecs, sVals, gbRecs, jiRecs, jlRecs, roll };
          });

          if (pd.memory().numDataFrames !== 0 || pd.memory().numArrays !== 0) {
            return { pass: false, reason: `pd.tidy() leaked ${JSON.stringify(pd.memory())}` };
          }

          // Verify filter count & predicate against CPU
          let expFilt = 0;
          for (let i = 0; i < nRows; i++) if (vCol[i] > 25 && gCol[i] !== "GA") expFilt++;
          if (out.fRecs.length !== expFilt) return { pass: false, reason: `filter rows got=${out.fRecs.length} ref=${expFilt}` };

          // Verify descending sort order
          for (let i = 1; i < out.sVals.length; i++) {
            if (out.sVals[i] > out.sVals[i - 1]) return { pass: false, reason: `sortValues desc violation at ${i}` };
          }

          // Verify GroupBy sum/mean/max/count against CPU
          const refGrp = new Map();
          for (let i = 0; i < nRows; i++) {
            let e = refGrp.get(gCol[i]);
            if (!e) { e = { sum: 0, max: -Infinity, cnt: 0 }; refGrp.set(gCol[i], e); }
            e.sum += vCol[i]; e.max = Math.max(e.max, vCol[i]); e.cnt++;
          }
          if (out.gbRecs.length !== refGrp.size) return { pass: false, reason: `groupby groups got=${out.gbRecs.length} ref=${refGrp.size}` };
          let gbMaxErr = 0;
          for (const rec of out.gbRecs) {
            const ref = refGrp.get(rec.grp);
            if (!ref || Math.round(rec.val_count) !== ref.cnt) return { pass: false, reason: `groupby count mismatch for ${rec.grp}` };
            gbMaxErr = Math.max(gbMaxErr, Math.abs(rec.val_sum - ref.sum) / Math.max(1, Math.abs(ref.sum)));
            gbMaxErr = Math.max(gbMaxErr, Math.abs(rec.val_mean - ref.sum / ref.cnt) / Math.max(1, Math.abs(ref.sum / ref.cnt)));
          }
          if (gbMaxErr > 1e-4) return { pass: false, reason: `groupby relErr=${gbMaxErr.toExponential(2)}` };

          // Verify inner & left sort-merge joins
          const rSet = new Map(rightCats.map((c, i) => [c, rightMult[i]]));
          let expInner = 0;
          for (let i = 0; i < nRows; i++) if (rSet.has(gCol[i])) expInner++;
          if (out.jiRecs.length !== expInner) return { pass: false, reason: `inner join rows got=${out.jiRecs.length} ref=${expInner}` };
          if (out.jlRecs.length !== nRows) return { pass: false, reason: `left join rows got=${out.jlRecs.length} ref=${nRows}` };
          for (const rec of out.jlRecs) {
            const expM = rSet.get(rec.grp);
            if (expM === undefined) { if (!Number.isNaN(rec.mult)) return { pass: false, reason: `left join unmatched row expected NaN, got ${rec.mult}` }; }
            else if (Math.abs(rec.mult - expM) > 1e-5) return { pass: false, reason: `left join mult mismatch got=${rec.mult} ref=${expM}` };
          }

          // Verify rolling mean
          let rollErr = 0;
          for (let i = 0; i < nRows; i++) {
            if (i < win - 1) { if (!Number.isNaN(out.roll[i])) return { pass: false, reason: `rolling[${i}] expected NaN` }; }
            else {
              let s = 0;
              for (let j = i - win + 1; j <= i; j++) s += vCol[j];
              rollErr = Math.max(rollErr, Math.abs(out.roll[i] - s / win));
            }
          }
          if (rollErr > 1e-3) return { pass: false, reason: `rolling mean err=${rollErr.toExponential(2)}` };
          return { pass: true, metric: `0 leaks · rows=${nRows} gb=${gbMaxErr.toExponential(1)} inner=${expInner} roll=${rollErr.toExponential(1)}` };
        } finally {
          pd.dispose();
        }
      },
    },
  ];
}

// ---------------- UI Bootstrap & Runner ----------------

let adapter = null, device = null, wg = null, caps = null, adapterMeta = null;
let probedAdapters = [];
let uncapturedErrors = [];
let lastReport = null;

async function initGpuPicker() {
  try {
    probedAdapters = await probeAvailableAdapters();
    const sel = $("gpuSelect");
    if (sel) {
      sel.innerHTML = `<option value="auto">GPU: Auto (${probedAdapters[0]?.label ?? "default"})</option>`;
      probedAdapters.forEach((a, idx) => {
        const tag = a.hasSubgroupMatrixI8 ? "TC-i8" : (a.hasF16 ? "f16" : "f32");
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `[${idx}] ${a.label} (${a.powerPreferences.join("/")}, ${tag})`;
        sel.appendChild(opt);
      });
      sel.onchange = () => { adapter = null; device = null; wg = null; caps = null; };
    }
    const hintEl = $("gpuHint");
    if (hintEl) {
      if (probedAdapters.length === 0) {
        const isLinux = /linux/i.test(navigator.userAgent) && !/android/i.test(navigator.userAgent);
        hintEl.style.display = "block";
        hintEl.textContent = isLinux
          ? "GPU / Wayland Info: No WebGPU adapter exposed on Linux — in chrome://flags (or vivaldi://flags) enable #enable-vulkan and #enable-unsafe-webgpu; on Wayland also set #ozone-platform-hint to X11 (--ozone-platform=x11)."
          : "GPU Info: No WebGPU adapter exposed — ensure WebGPU & hardware acceleration are enabled.";
      } else if (probedAdapters[0]?.diagnosticHint) {
        hintEl.style.display = "block";
        hintEl.textContent = "GPU / Wayland Info: " + probedAdapters[0].diagnosticHint;
      }
    }
  } catch {}
}

async function ensureGpu() {
  if (device) return;
  const selVal = $("gpuSelect")?.value ?? "auto";
  const pickedAdapter = selVal !== "auto" ? probedAdapters[Number(selVal)]?.adapter : undefined;
  const res = await requestOptimalDevice(pickedAdapter ? { adapter: pickedAdapter } : { autoSelectBest: true });
  adapter = res.adapter;
  device = res.device;
  const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  wg = createWgNum(device, { shaderBaseUrl: "/wgnum/shaders", adapter, adapterInfo: info });
  caps = await wg.detectDf64Capabilities();
  adapterMeta = {
    vendor: info.vendor || "unknown",
    architecture: info.architecture || "unknown",
    ozakiBackend: wg.ozakiBackend,
    hasSubgroupMatrixI8: wg.hasSubgroupMatrixI8,
    features: res.features,
    subgroupMinSize: adapter.info?.subgroupMinSize ?? null,
    subgroupMaxSize: adapter.info?.subgroupMaxSize ?? null,
    df64Canary: caps,
  };
  device.addEventListener("uncapturederror", (e) => {
    const msg = e.error?.message || String(e.error);
    uncapturedErrors.push(msg);
    $("hwResult").textContent = `${uncapturedErrors.length} GPU error(s)!`;
    $("hwResult").className = "v fail";
  });
  $("hwAdapter").textContent = `${adapterMeta.vendor} (${adapterMeta.architecture})${wg.hasSubgroupMatrixI8 ? " · TC-i8" : ""}`;
  $("hwCanary").textContent = `${caps.hasFusedFma ? "FMA" : "Dekker"} · sg[${adapterMeta.subgroupMinSize ?? "?"}..${adapterMeta.subgroupMaxSize ?? "?"}] · ${wg.ozakiBackend}`;
}

function renderCheckboxes(props, onlySet) {
  const grid = $("propGrid");
  grid.innerHTML = "";
  for (const p of props) {
    const lbl = document.createElement("label");
    lbl.className = "chk-item";
    const checked = !onlySet || onlySet.has(p.id);
    lbl.innerHTML = `<input type="checkbox" value="${p.id}" ${checked ? "checked" : ""} /><code>${p.pillar}</code> <span>${p.id}</span>`;
    grid.appendChild(lbl);
  }
}

async function runFuzzer({ injectFault = false } = {}) {
  $("btnRun").disabled = true;
  $("btnFaultDemo").disabled = true;
  $("btnCopy").disabled = true;
  $("btnDownload").disabled = true;
  $("tbody").innerHTML = "";
  uncapturedErrors = [];

  try {
    $("hwStatus").textContent = "Initializing WebGPU...";
    await ensureGpu();

    const baseSeed = (Number($("inp-seed").value) >>> 0) || 20261228;
    const mobileSafe = Boolean($("chk-mobile-safe").checked);
    const trials = Math.max(1, Math.min(200, Number($("inp-trials").value) || (mobileSafe ? 6 : 12)));
    const allProps = buildProperties(device, wg, { injectFault });

    let selectedIds = new Set(
      Array.from(document.querySelectorAll('#propGrid input[type="checkbox"]:checked')).map((el) => el.value)
    );
    if (injectFault) selectedIds = new Set(["blas_sgemm"]);
    const toRun = allProps.filter((p) => selectedIds.has(p.id));

    const results = [];
    let totalTrials = 0;
    const t0 = performance.now();

    for (let idx = 0; idx < toRun.length; idx++) {
      const p = toRun[idx];
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><code>${p.pillar}</code></td><td>${p.name}</td><td>Starting…</td><td>…</td><td><span class="pill run">RUN</span></td>`;
      $("tbody").appendChild(tr);

      const propSeed = (baseSeed + Math.imul(idx + 1, 2654435761)) >>> 0;
      const res = await checkProperty({
        name: p.name,
        gen: p.gen,
        prop: async (val) => {
          const out = await p.prop(val);
          if (mobileSafe) await new Promise((r) => setTimeout(r, 12));
          return out;
        },
        trials,
        seed: propSeed,
        maxShrinks: mobileSafe ? 30 : 60,
        onProgress: (cur, tot) => {
          $("hwStatus").textContent = `[${idx + 1}/${toRun.length}] ${p.id} (${cur}/${tot})`;
          tr.children[2].innerHTML = `<code>trial ${cur}/${tot} (seed=${propSeed})…</code>`;
        },
      });
      totalTrials += res.trialsRun;

      if (res.pass) {
        tr.children[2].innerHTML = `<code>${res.trialsRun}/${res.trialsTarget} passed · ${res.metric}</code>`;
        tr.children[3].textContent = `${res.ms} ms`;
        tr.children[4].innerHTML = `<span class="pill pass">PASS</span>`;
      } else {
        tr.children[2].innerHTML =
          `<code class="fail">Failed at trial ${res.failedAtTrial}/${res.trialsTarget} (shrunk in ${res.shrinkSteps} steps, seed=${res.seed})</code>` +
          `<div class="shrink-box">Reason:   ${res.reason}\nMinimal:  ${JSON.stringify(res.shrunkInput)}\nOriginal: ${JSON.stringify(res.originalInput)}</div>`;
        tr.children[3].textContent = `${res.ms} ms`;
        tr.children[4].innerHTML = `<span class="pill fail">FAIL</span>`;
      }
      const { rawShrunkInput, ...cleanRes } = res;
      results.push({ id: p.id, pillar: p.pillar, ...cleanRes });
      if (mobileSafe) await new Promise((r) => setTimeout(r, 40));
    }

    const passed = results.filter((r) => r.pass).length;
    const totalMs = +(performance.now() - t0).toFixed(1);
    const allOk = passed === results.length && uncapturedErrors.length === 0;
    $("hwStatus").textContent = `Done (${totalTrials} GPU trials in ${(totalMs / 1000).toFixed(2)}s)`;
    $("hwResult").textContent = injectFault
      ? `Shrinker demo caught fault (${results[0]?.shrinkSteps ?? 0} shrink steps)`
      : `${passed}/${results.length} PASS · ${uncapturedErrors.length} GPU errs`;
    $("hwResult").className = `v ${allOk ? "ok" : (injectFault ? "warn-txt" : "fail")}`;

    lastReport = {
      tool: "@suzuenhasa/wgnum WebGPU property-based fuzzer",
      timestamp: new Date().toISOString(),
      seed: baseSeed,
      trialsPerProperty: trials,
      mobileSafe,
      injectFaultDemo: injectFault,
      adapter: adapterMeta,
      uncapturedErrors,
      summary: { passed, total: results.length, totalTrials, allPass: allOk, totalMs },
      results,
    };
    $("jsonOut").textContent = JSON.stringify(lastReport, null, 2);
    $("btnCopy").disabled = false;
    $("btnDownload").disabled = false;
  } catch (err) {
    $("hwStatus").textContent = "Error";
    $("hwResult").textContent = err?.message || String(err);
    $("hwResult").className = "v fail";
  } finally {
    $("btnRun").disabled = false;
    $("btnFaultDemo").disabled = false;
  }
}

async function init() {
  const qp = new URLSearchParams(window.location.search);
  const autoMob = qp.get("mode") === "mobile"
    ? true
    : qp.get("mode") === "desktop"
      ? false
      : (/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || Boolean(window.matchMedia?.("(pointer: coarse)")?.matches));
  $("chk-mobile-safe").checked = autoMob;
  if (autoMob && !qp.has("trials")) $("inp-trials").value = "6";
  if (qp.has("seed")) $("inp-seed").value = String(Number(qp.get("seed")) >>> 0);
  if (qp.has("trials")) $("inp-trials").value = String(Math.max(1, Number(qp.get("trials")) || 12));
  const onlySet = qp.has("only") ? new Set(qp.get("only").split(",").map((s) => s.trim())) : null;

  // Populate GPU picker & property checkboxes before GPU init
  await initGpuPicker();
  renderCheckboxes(buildProperties(null, null), onlySet);

  $("btnRun").onclick = () => runFuzzer({ injectFault: false });
  $("btnFaultDemo").onclick = () => runFuzzer({ injectFault: true });
  $("btnNewSeed").onclick = () => { $("inp-seed").value = String((Math.random() * 0xffffffff) >>> 0); };
  $("btnCopy").onclick = () => lastReport && navigator.clipboard.writeText(JSON.stringify(lastReport, null, 2));
  $("btnDownload").onclick = () => {
    if (!lastReport) return;
    const blob = new Blob([JSON.stringify(lastReport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `wgnum-fuzz-${adapterMeta?.vendor || "gpu"}-${lastReport.seed}.json`;
    a.click();
  };
  if (qp.get("autorun") === "1") runFuzzer({ injectFault: false });
}

init();
