import { describe, test, expect } from "bun:test";
import {
  f64ToDf64,
  packDf64Array,
  unpackDf64Array,
  buildDf64FftTwiddles,
  csrToSell32,
  analyzeLevelSets,
  buildSobol32DirectionTable,
  parseEinsumPlan,
} from "./index.js";
import { gen, checkProperty, assertProperty } from "./propcheck.js";

describe("@suzuenhasa/wgnum property-based tests & automatic shrinking", () => {
  test("shrinker minimizes a failing array and multi-field record deterministically", async () => {
    // Deliberate failing property: fails whenever any element >= 10
    const res1 = await checkProperty({
      name: "demo-array-shrink",
      seed: 0xdecafbad,
      trials: 50,
      gen: gen.array(gen.int(0, 100), { minLen: 5, maxLen: 40 }),
      prop: (arr) => arr.every((x) => x < 10),
    });
    expect(res1.pass).toBe(false);
    expect(res1.shrinkSteps).toBeGreaterThan(0);
    // Must shrink length down to minLen=5 with minimal failing element 10 and zeros elsewhere
    expect(res1.rawShrunkInput.length).toBe(5);
    expect(res1.rawShrunkInput.filter((x) => x >= 10)).toEqual([10]);
    expect(res1.rawShrunkInput.filter((x) => x < 10).every((x) => x === 0)).toBe(true);

    // Determinism check: identical seed produces identical shrunk counterexample
    const res2 = await checkProperty({
      name: "demo-array-shrink",
      seed: 0xdecafbad,
      trials: 50,
      gen: gen.array(gen.int(0, 100), { minLen: 5, maxLen: 40 }),
      prop: (arr) => arr.every((x) => x < 10),
    });
    expect(res2.rawShrunkInput).toEqual(res1.rawShrunkInput);

    // Record shrinker: fails when a + b >= 12
    const rec = await checkProperty({
      name: "demo-record-shrink",
      seed: 12345,
      trials: 40,
      gen: gen.record({ a: gen.int(0, 50), b: gen.int(0, 50), tag: gen.bool() }),
      prop: ({ a, b }) => a + b < 12,
    });
    expect(rec.pass).toBe(false);
    expect(rec.rawShrunkInput.a + rec.rawShrunkInput.b).toBe(12);
    expect(rec.rawShrunkInput.tag).toBe(false);
  });

  test("df64 pack/unpack preserves ~48-bit precision across extreme magnitudes", async () => {
    await assertProperty({
      name: "df64-pack-unpack-fidelity",
      trials: 120,
      gen: gen.record({
        exp: gen.int(-28, 28),
        mant: gen.array(gen.f32({ min: -10, max: 10 }), { minLen: 1, maxLen: 32 }),
      }),
      prop: ({ exp, mant }) => {
        const scale = 10 ** exp;
        const src = new Float64Array(mant.length);
        for (let i = 0; i < mant.length; i++) {
          // Inject irrational-ish FP64 precision beyond FP32's 24-bit mantissa
          src[i] = (mant[i] + (i + 1) * 1.2345678901234e-7) * scale;
        }
        const packed = packDf64Array(src);
        const out = unpackDf64Array(packed);
        for (let i = 0; i < src.length; i++) {
          const [hi, lo] = f64ToDf64(src[i]);
          if (packed[2 * i] !== hi || packed[2 * i + 1] !== lo) {
            return { pass: false, reason: `f64ToDf64 mismatch at index ${i}` };
          }
          const denom = Math.max(Math.abs(src[i]), 1e-35);
          const rel = Math.abs(out[i] - src[i]) / denom;
          // Full 48-bit precision whenever |lo| >= FP32 min normal (|src| >= 2^-102 ~ 2e-31);
          // below that, lo enters FP32 subnormal range so error is bounded by FP32 min subnormal.
          const tol = Math.abs(src[i]) >= 1e-30 ? 2e-14 : 1e-7;
          if (rel > tol) {
            return { pass: false, reason: `relErr=${rel.toExponential(2)} at i=${i} (src=${src[i]})` };
          }
        }
        return true;
      },
    });
  });

  test("csrToSell32 reproduces exact CSR matrix-vector product for arbitrary skewed graphs", async () => {
    await assertProperty({
      name: "csr-to-sell32-equivalence",
      trials: 80,
      gen: gen.record({
        rows: gen.int(1, 137),
        cols: gen.int(1, 137),
        densityPct: gen.int(0, 25),
        seed: gen.int(1, 1000000),
      }),
      prop: ({ rows, cols, densityPct, seed }) => {
        let s = seed >>> 0;
        const rnd = () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296);

        const rowPtr = new Uint32Array(rows + 1);
        const ci = [], vl = [];
        for (let r = 0; r < rows; r++) {
          rowPtr[r] = ci.length;
          // Deliberately allow empty rows AND occasional dense rows for worst-case slice skew
          const rowProb = (r % 17 === 0) ? 0 : (r % 29 === 0 ? Math.min(0.6, densityPct / 50) : densityPct / 100);
          for (let c = 0; c < cols; c++) {
            if (rnd() < rowProb) {
              ci.push(c);
              vl.push(Math.fround((rnd() - 0.5) * 4));
            }
          }
        }
        rowPtr[rows] = ci.length;
        const colIdx = new Uint32Array(ci);
        const vals = new Float32Array(vl);
        const x = new Float32Array(cols);
        for (let c = 0; c < cols; c++) x[c] = Math.fround((rnd() - 0.5) * 4);

        const sell = csrToSell32(rows, rowPtr, colIdx, vals);
        for (let r = 0; r < rows; r++) {
          let yCsr = 0;
          for (let p = rowPtr[r]; p < rowPtr[r + 1]; p++) yCsr += vals[p] * x[colIdx[p]];
          const slice = r >>> 5;
          const lane = r & 31;
          let ySell = 0;
          for (let k = sell.sliceOff[slice]; k < sell.sliceOff[slice + 1]; k++) {
            const idx = (k << 5) + lane;
            ySell += sell.sellVal[idx] * x[sell.sellCol[idx]];
          }
          if (Math.abs(yCsr - ySell) > 1e-6 * (1 + Math.abs(yCsr))) {
            return { pass: false, reason: `row ${r}: yCsr=${yCsr} vs ySell=${ySell}` };
          }
        }
        return true;
      },
    });
  });

  test("analyzeLevelSets produces valid deadlock-free topological partitions for arbitrary lower DAGs", async () => {
    await assertProperty({
      name: "dag-level-set-topological-validity",
      trials: 100,
      gen: gen.record({
        rows: gen.int(1, 128),
        edgePct: gen.int(0, 30),
        seed: gen.int(1, 1000000),
      }),
      prop: ({ rows, edgePct, seed }) => {
        let s = seed >>> 0;
        const rnd = () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296);

        const rp = new Uint32Array(rows + 1);
        const ci = [], vl = [];
        for (let r = 0; r < rows; r++) {
          rp[r] = ci.length;
          for (let c = 0; c < r; c++) {
            if (rnd() * 100 < edgePct) {
              ci.push(c);
              vl.push(Math.fround((rnd() - 0.5) * 0.2));
            }
          }
          ci.push(r);
          vl.push(Math.fround(2.5 + rnd()));
        }
        rp[rows] = ci.length;
        const colIdx = new Uint32Array(ci);
        const vals = new Float32Array(vl);

        const sched = analyzeLevelSets(rows, rp, colIdx);
        // 1. Exact partition check (every row 0..rows-1 appears once)
        const seen = new Uint8Array(rows);
        if (sched.levelPtr[sched.numLevels] !== rows) {
          return { pass: false, reason: `levelPtr end ${sched.levelPtr[sched.numLevels]} != rows ${rows}` };
        }
        for (let l = 0; l < sched.numLevels; l++) {
          for (let k = sched.levelPtr[l]; k < sched.levelPtr[l + 1]; k++) {
            const r = sched.levelRows[k];
            if (r >= rows || seen[r]) return { pass: false, reason: `invalid/dup row ${r} in level ${l}` };
            if (sched.rowLevel[r] !== l) return { pass: false, reason: `rowLevel mismatch for row ${r}` };
            seen[r] = 1;
            // Every strictly lower dependency must live in an earlier wave
            for (let p = rp[r]; p < rp[r + 1] - 1; p++) {
              const c = colIdx[p];
              if (sched.rowLevel[c] >= l) {
                return { pass: false, reason: `DAG violation: row ${r} (lvl ${l}) depends on col ${c} (lvl ${sched.rowLevel[c]})` };
              }
            }
          }
        }
        if (seen.some((v) => v !== 1)) return { pass: false, reason: "omitted row in level schedule" };

        // 2. Parallel wave forward substitution must match sequential solve identically
        const b = new Float64Array(rows);
        for (let r = 0; r < rows; r++) b[r] = rnd() - 0.5;
        const xSeq = new Float64Array(rows);
        for (let r = 0; r < rows; r++) {
          let sum = b[r];
          for (let p = rp[r]; p < rp[r + 1] - 1; p++) sum -= vals[p] * xSeq[colIdx[p]];
          xSeq[r] = sum / vals[rp[r + 1] - 1];
        }
        const xWave = new Float64Array(rows);
        for (let l = 0; l < sched.numLevels; l++) {
          for (let k = sched.levelPtr[l]; k < sched.levelPtr[l + 1]; k++) {
            const r = sched.levelRows[k];
            let sum = b[r];
            for (let p = rp[r]; p < rp[r + 1] - 1; p++) sum -= vals[p] * xWave[colIdx[p]];
            xWave[r] = sum / vals[rp[r + 1] - 1];
          }
        }
        for (let r = 0; r < rows; r++) {
          if (Math.abs(xSeq[r] - xWave[r]) > 1e-14) {
            return { pass: false, reason: `wave solve diverged at row ${r}` };
          }
        }
        return true;
      },
    });
  });

  test("buildDf64FftTwiddles sits on unit circle to ~1e-14 for every power of 2", async () => {
    await assertProperty({
      name: "df64-fft-twiddles-unit-circle",
      trials: 10,
      gen: gen.oneOf([4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]),
      prop: (n) => {
        const half = n >>> 1;
        const tw = buildDf64FftTwiddles(n);
        if (tw.length !== half * 4) return { pass: false, reason: `len ${tw.length} != ${half * 4}` };
        for (let k = 0; k < half; k++) {
          const re = tw[4 * k] + tw[4 * k + 1];
          const im = tw[4 * k + 2] + tw[4 * k + 3];
          const ang = (-2 * Math.PI * k) / n;
          const err = Math.hypot(re - Math.cos(ang), im - Math.sin(ang));
          const rad = Math.abs(re * re + im * im - 1.0);
          if (err > 1e-13 || rad > 1e-13) {
            return { pass: false, reason: `n=${n} k=${k}: err=${err}, radErr=${rad}` };
          }
        }
        return true;
      },
    });
  });

  test("parseEinsumPlan TTGT execution matches direct nested-loop contraction across random 2D-4D plans", async () => {
    const templates = [
      { expr: "ij,jk->ik", dims: ["i", "j", "k"] },
      { expr: "ij,kj->ik", dims: ["i", "j", "k"] },
      { expr: "ji,jk->ik", dims: ["i", "j", "k"] },
      { expr: "ji,kj->ik", dims: ["i", "j", "k"] },
      { expr: "ij,jk->ki", dims: ["i", "j", "k"] },
      { expr: "bij,bjk->bik", dims: ["b", "i", "j", "k"] },
      { expr: "bij,bkj->bki", dims: ["b", "i", "j", "k"] },
      { expr: "bhqd,bhkd->bhqk", dims: ["b", "h", "q", "k", "d"] },
      { expr: "bhqd,bhkd->bqhk", dims: ["b", "h", "q", "k", "d"] },
      { expr: "ijkl,klmn->ijmn", dims: ["i", "j", "k", "l", "m", "n"] },
      { expr: "ijkl,klmn->mijn", dims: ["i", "j", "k", "l", "m", "n"] },
    ];

    function permuteCpu(data, srcShape, perm) {
      const rank = srcShape.length;
      const srcStr = new Array(rank).fill(1);
      for (let i = rank - 2; i >= 0; i--) srcStr[i] = srcStr[i + 1] * srcShape[i + 1];
      const outShape = perm.map((p) => srcShape[p]);
      const outStr = new Array(rank).fill(1);
      for (let i = rank - 2; i >= 0; i--) outStr[i] = outStr[i + 1] * outShape[i + 1];
      const total = outShape.reduce((a, b) => a * b, 1);
      const out = new Float64Array(total);
      for (let idx = 0; idx < total; idx++) {
        let rem = idx, srcIdx = 0;
        for (let d = 0; d < rank; d++) {
          const coord = Math.floor(rem / outStr[d]);
          rem %= outStr[d];
          srcIdx += coord * srcStr[perm[d]];
        }
        out[idx] = data[srcIdx];
      }
      return out;
    }

    await assertProperty({
      name: "einsum-ttgt-plan-correctness",
      trials: 60,
      gen: gen.record({
        tplIdx: gen.int(0, templates.length - 1),
        sizes: gen.array(gen.int(1, 5), { minLen: 6, maxLen: 6 }),
        seed: gen.int(1, 1000000),
      }),
      prop: ({ tplIdx, sizes, seed }) => {
        const tpl = templates[tplIdx];
        const dimMap = new Map();
        tpl.dims.forEach((d, i) => dimMap.set(d, sizes[i]));
        const [lhs, oStr] = tpl.expr.split("->");
        const [aStr, bStr] = lhs.split(",");
        const shapeA = [...aStr].map((c) => dimMap.get(c));
        const shapeB = [...bStr].map((c) => dimMap.get(c));

        const plan = parseEinsumPlan(tpl.expr, shapeA, shapeB);
        const totA = shapeA.reduce((x, y) => x * y, 1);
        const totB = shapeB.reduce((x, y) => x * y, 1);
        const totC = plan.outShape.reduce((x, y) => x * y, 1);
        if (plan.batch * plan.M * plan.K !== totA) return { pass: false, reason: "A volume mismatch" };
        if (plan.batch * plan.K * plan.N !== totB) return { pass: false, reason: "B volume mismatch" };
        if (plan.batch * plan.M * plan.N !== totC) return { pass: false, reason: "C volume mismatch" };

        let s = seed >>> 0;
        const rnd = () => ((s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296);
        const A = new Float64Array(totA); for (let i = 0; i < totA; i++) A[i] = Math.round((rnd() - 0.5) * 10);
        const B = new Float64Array(totB); for (let i = 0; i < totB; i++) B[i] = Math.round((rnd() - 0.5) * 10);

        // Execute plan via TTGT on CPU
        const Ap = plan.needsPermA ? permuteCpu(A, shapeA, plan.permA) : A;
        const Bp = plan.needsPermB ? permuteCpu(B, shapeB, plan.permB) : B;
        const Ct = new Float64Array(totC);
        for (let b = 0; b < plan.batch; b++) {
          for (let m = 0; m < plan.M; m++) {
            for (let n = 0; n < plan.N; n++) {
              let acc = 0;
              for (let k = 0; k < plan.K; k++) {
                acc += Ap[(b * plan.M + m) * plan.K + k] * Bp[(b * plan.K + k) * plan.N + n];
              }
              Ct[(b * plan.M + m) * plan.N + n] = acc;
            }
          }
        }
        const C = plan.needsPermC ? permuteCpu(Ct, plan.targetCShape, plan.permC) : Ct;

        // Direct oracle over all combined dimension coordinates
        const ref = new Float64Array(totC);
        const aModes = [...aStr], bModes = [...bStr], oModes = [...oStr];
        const strideOf = (sh) => {
          const st = new Array(sh.length).fill(1);
          for (let i = sh.length - 2; i >= 0; i--) st[i] = st[i + 1] * sh[i + 1];
          return st;
        };
        const stA = strideOf(shapeA), stB = strideOf(shapeB), stO = strideOf(plan.outShape);
        const allModes = tpl.dims;
        const coords = new Map();
        const recurse = (dIdx) => {
          if (dIdx === allModes.length) {
            let iA = 0, iB = 0, iO = 0;
            for (let i = 0; i < aModes.length; i++) iA += coords.get(aModes[i]) * stA[i];
            for (let i = 0; i < bModes.length; i++) iB += coords.get(bModes[i]) * stB[i];
            for (let i = 0; i < oModes.length; i++) iO += coords.get(oModes[i]) * stO[i];
            ref[iO] += A[iA] * B[iB];
            return;
          }
          const m = allModes[dIdx], lim = dimMap.get(m);
          for (let v = 0; v < lim; v++) { coords.set(m, v); recurse(dIdx + 1); }
        };
        recurse(0);

        for (let i = 0; i < totC; i++) {
          if (Math.abs(C[i] - ref[i]) > 1e-12) {
            return { pass: false, reason: `${tpl.expr} mismatch at flat ${i}: TTGT=${C[i]} vs ref=${ref[i]}` };
          }
        }
        return true;
      },
    });
  });

  test("buildSobol32DirectionTable generates strictly valid direction numbers & stratified points across 1..64D", async () => {
    const fullTable = buildSobol32DirectionTable(64);
    await assertProperty({
      name: "sobol32-table-invariants",
      trials: 50,
      gen: gen.record({
        dims: gen.int(1, 64),
        nPow: gen.int(3, 8),
      }),
      prop: ({ dims, nPow }) => {
        const tbl = buildSobol32DirectionTable(dims);
        if (tbl.length !== dims * 32) return { pass: false, reason: `len ${tbl.length} != ${dims * 32}` };
        // Must be exact prefix of 64D table and every direction word non-zero
        for (let i = 0; i < tbl.length; i++) {
          if (tbl[i] !== fullTable[i] || tbl[i] === 0) {
            return { pass: false, reason: `bad direction word at ${i}: ${tbl[i]}` };
          }
        }
        // Stratification property: for any N = 2^m points, every 1D projection covers every dyadic bin [k/N, (k+1)/N) ONCE!
        const N = 1 << nPow;
        const dTest = dims - 1;
        const bins = new Uint32Array(N);
        for (let idx = 0; idx < N; idx++) {
          const g = idx ^ (idx >>> 1);
          let x = 0;
          for (let b = 0; b < 32; b++) {
            if ((g >>> b) & 1) x = (x ^ tbl[dTest * 32 + b]) >>> 0;
          }
          const u = x / 4294967296;
          if (!(u >= 0 && u < 1)) return { pass: false, reason: `point out of [0,1): ${u}` };
          bins[Math.floor(u * N)]++;
        }
        for (let k = 0; k < N; k++) {
          if (bins[k] !== 1) {
            return { pass: false, reason: `dim ${dTest + 1} failed (0,m,1)-net stratification at bin ${k}: count=${bins[k]}` };
          }
        }
        return true;
      },
    });
  });
});
