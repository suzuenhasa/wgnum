import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "fs";
import { resolve } from "path";
import {
  listAllShaders,
  f64ToDf64,
  packDf64Array,
  unpackDf64Array,
  buildDf64FftTwiddles,
  csrToSell32,
  analyzeLevelSets,
  buildSobol32DirectionTable,
  parseEinsumPlan,
  bvhBufferSizes,
  computeMeshBounds,
  f32ToF16Bits,
  f16BitsToF32,
  packF16Array,
  unpackF16Array,
  rationalToTf72,
  decimalToTf72,
  f64ToTf72,
  tf72ToF64,
  tf72ToExactRational,
  tf72ToDecimal,
  packTf72Array,
  unpackTf72Array,
  createWgNum,
} from "./index.js";

const SHADERS_ROOT = resolve(import.meta.dir, "../shaders");

describe("@suzuenhasa/wgnum SDK integrity & math helpers", () => {
  test("every shader in manifest exists on disk and declares all listed entry points", () => {
    const all = listAllShaders();
    expect(all.length).toBeGreaterThanOrEqual(34);
    for (const s of all) {
      const full = resolve(SHADERS_ROOT, s.path);
      expect(existsSync(full)).toBe(true);
      const src = readFileSync(full, "utf8");
      for (const ep of s.entryPoints) {
        expect(src.includes(`fn ${ep}(`)).toBe(true);
      }
      // Verify zero personal paths leak into public shaders!
      expect(src.includes("/home/")).toBe(false);
      expect(src.includes("/mnt/c/")).toBe(false);
    }
  });

  test("df64 pack/unpack preserves ~48 bits (~14.4 decimal digits)", () => {
    const vals = new Float64Array([Math.PI, Math.E, 1.0 + 1e-13, -123456.789012345]);
    const packed = packDf64Array(vals);
    const roundTrip = unpackDf64Array(packed);
    for (let i = 0; i < vals.length; i++) {
      const relErr = Math.abs(roundTrip[i] - vals[i]) / Math.abs(vals[i]);
      expect(relErr).toBeLessThan(1e-14);
    }
    const [hi, lo] = f64ToDf64(1.0 + 1e-12);
    expect(Math.abs((hi + lo) - (1.0 + 1e-12))).toBeLessThan(1e-14);
  });

  test("csrToSell32 reproduces exact CSR matrix-vector product", () => {
    // 40-row tridiagonal matrix (2 slices: 32 + 8 padded rows)
    const N = 40;
    const rp = new Uint32Array(N + 1);
    const ci = [], vl = [];
    for (let r = 0; r < N; r++) {
      rp[r] = ci.length;
      if (r > 0)     { ci.push(r - 1); vl.push(-1.0); }
      ci.push(r); vl.push(4.0);
      if (r + 1 < N) { ci.push(r + 1); vl.push(-1.0); }
    }
    rp[N] = ci.length;
    const sell = csrToSell32(N, rp, new Uint32Array(ci), new Float32Array(vl));
    expect(sell.numSlices).toBe(2);

    const x = new Float32Array(N);
    for (let i = 0; i < N; i++) x[i] = Math.sin(i + 1);

    for (let r = 0; r < N; r++) {
      let csrY = 0;
      for (let p = rp[r]; p < rp[r + 1]; p++) csrY += vl[p] * x[ci[p]];
      const sl = r >>> 5, lane = r & 31;
      let sellY = 0;
      for (let k = sell.sliceOff[sl]; k < sell.sliceOff[sl + 1]; k++) {
        const idx = (k << 5) + lane;
        sellY += sell.sellVal[idx] * x[sell.sellCol[idx]];
      }
      expect(Math.abs(sellY - csrY)).toBeLessThan(1e-6);
    }
  });

  test("analyzeLevelSets produces valid deadlock-free topological waves on 2D grid DAG", () => {
    // 4x4 grid lower triangle -> exactly 7 diagonal waves (x + y = 0..6)
    const g = 4, N = 16;
    const rp = new Uint32Array(N + 1);
    const ci = [];
    for (let y = 0; y < g; y++) {
      for (let x = 0; x < g; x++) {
        const r = y * g + x;
        rp[r] = ci.length;
        if (y > 0) ci.push(r - g);
        if (x > 0) ci.push(r - 1);
        ci.push(r);
      }
    }
    rp[N] = ci.length;
    const ls = analyzeLevelSets(N, rp, new Uint32Array(ci));
    expect(ls.numLevels).toBe(7);
    expect(ls.levelRows.length).toBe(N);
    // Every off-diagonal dependency MUST live in a strictly earlier level!
    for (let r = 0; r < N; r++) {
      for (let p = rp[r]; p < rp[r + 1] - 1; p++) {
        expect(ls.rowLevel[ci[p]]).toBeLessThan(ls.rowLevel[r]);
      }
    }
  });

  test("buildDf64FftTwiddles delivers ~1e-14 accuracy for cos/sin", () => {
    const N = 1024;
    const tw = buildDf64FftTwiddles(N);
    expect(tw.length).toBe((N / 2) * 4);
    for (const k of [0, 1, 17, 128, 333, 511]) {
      const ang = (-2.0 * Math.PI * k) / N;
      const c = tw[k * 4 + 0] + tw[k * 4 + 1];
      const s = tw[k * 4 + 2] + tw[k * 4 + 3];
      expect(Math.abs(c - Math.cos(ang))).toBeLessThan(1e-14);
      expect(Math.abs(s - Math.sin(ang))).toBeLessThan(1e-14);
    }
  });

  test("SDK auto-detects unfused FMA (e.g. SwiftShader) via df64_canary and selects Dekker fallback", async () => {
    // Provide mock WebGPU enums if running headless under Bun
    globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };

    function makeMockDevice(simulateFusedFma) {
      const writtenUniforms = [];
      const mockCanaryOut = new Float32Array(52);
      mockCanaryOut[3] = Math.fround(1e-7 - (Math.fround(1.0 + 1e-7) - 1.0));
      mockCanaryOut[5] = 2 ** -24; // Dekker always passes
      mockCanaryOut[7] = simulateFusedFma ? 2 ** -24 : 0.0; // SwiftShader lowers fma() to unfused mul+add -> 0!
      const device = {
        createShaderModule: ({ label }) => ({ label }),
        createComputePipeline: ({ label }) => ({ label, getBindGroupLayout: () => ({}) }),
        createBuffer: ({ size }) => ({
          size,
          _ab: mockCanaryOut.buffer.slice(0),
          mapAsync: async () => {},
          getMappedRange: function () { return this._ab; },
          unmap: () => {},
          destroy: () => {},
        }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
          copyBufferToBuffer() {},
          finish: () => ({}),
        }),
        queue: {
          writeBuffer: (_buf, _off, data) => {
            writtenUniforms.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
          },
          submit: () => {},
        },
      };
      return { device, writtenUniforms };
    }

    const loadShaderText = async (p) => readFileSync(resolve(SHADERS_ROOT, p), "utf8");

    // Case 1: Unfused FMA backend (SwiftShader) -> SDK MUST auto-select use_fma = 0 (Dekker!)
    const sw = makeMockDevice(false);
    const wgSw = createWgNum(sw.device, { loadShaderText });
    const capsSw = await wgSw.detectDf64Capabilities();
    expect(capsSw.hasFusedFma).toBe(false);
    expect(capsSw.dekkerFallbackSafe).toBe(true);
    await wgSw.blas.encodeDf64Gemm(sw.device.createCommandEncoder(), { M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    const gemmUniSw = new DataView(sw.writtenUniforms.at(-1).buffer);
    expect(gemmUniSw.getUint32(12, true)).toBe(0); // use_fma == 0 automatically!

    // Case 2: Hardware FMA backend (RTX/RDNA/Metal) -> SDK auto-selects use_fma = 1!
    const hw = makeMockDevice(true);
    const wgHw = createWgNum(hw.device, { loadShaderText });
    await wgHw.blas.encodeDf64Gemm(hw.device.createCommandEncoder(), { M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    const gemmUniHw = new DataView(hw.writtenUniforms.at(-1).buffer);
    expect(gemmUniHw.getUint32(12, true)).toBe(1); // use_fma == 1 automatically!

    // Also verify new Tier-2 solver & 2D FFT transpose encoders dispatch cleanly
    await wgHw.solver.encodeSyevj32(hw.device.createCommandEncoder(), { A: {}, V: {}, W: {} });
    await wgHw.fft.encodeTranspose2d(hw.device.createCommandEncoder(), { H: 512, W: 512, input: {}, output: {} });

    // Verify Milestones 7-10 new pillar encoders dispatch cleanly
    await wgHw.rand.encodePhiloxUniform(hw.device.createCommandEncoder(), { nVec4: 1024, output: {} });
    await wgHw.rand.encodeSobol32(hw.device.createCommandEncoder(), { nPoints: 1024, dims: 8, dirTable: {}, output: {} });
    await wgHw.tensor.encodePermute2D(hw.device.createCommandEncoder(), { outer: 4, rows: 64, cols: 64, src: {}, dst: {} });
    await wgHw.tensor.encodeBatchedSgemm(hw.device.createCommandEncoder(), { batch: 8, M: 64, N: 64, K: 64, A: {}, B: {}, C: {} });
    await wgHw.dnn.encodeFlashAttention(hw.device.createCommandEncoder(), { batchHeads: 8, seqQ: 256, Q: {}, K: {}, V: {}, O: {} });
    await wgHw.graph.encodeBfsStep(hw.device.createCommandEncoder(), { nVerts: 1024, level: 0, rowPtr: {}, colInd: {}, dist: {}, parent: {}, changed: {} });
    const uRefit = await wgHw.spatial.encodeLbvhRefitWaves(hw.device.createCommandEncoder(), { nPts: 1024, nodes: {}, waves: 6 });
    uRefit.destroy();
    await wgHw.spatial.encodeLbvhKnn8(hw.device.createCommandEncoder(), { nPts: 1024, nQueries: 1024, nodes: {}, queries: {}, knnIdx: {}, knnD2: {} });
  });

  test("Sobol32 matches all 64 Joe-Kuo 6 dimensions from cuRAND", async () => {
    const table = buildSobol32DirectionTable(64);
    const le = new DataView(new ArrayBuffer(64 * 32 * 4));
    table.forEach((word, i) => le.setUint32(4 * i, word, true));
    expect(table[24 * 32 + 2]).toBe(0x20000000);
    const digest = await crypto.subtle.digest("SHA-256", le.buffer);
    expect(Array.from(new Uint8Array(digest), n => n.toString(16).padStart(2, "0")).join(""))
      .toBe("e7859e3870546b11d8387d204847023bd369691e746411bf304c8dd58411698d");
  });

  test("buildSobol32DirectionTable generates exact low-discrepancy 8D QMC sequence (>10x tighter than PRNG)", () => {
    const dims = 8;
    const tbl = buildSobol32DirectionTable(dims);
    expect(tbl.length).toBe(dims * 32);
    // Integrate f(x) = prod_{d=0..7} (|4*x_d - 2| + a_d)/(1 + a_d) (exact integral = 1.0!)
    const a = [0, 1, 2, 3, 4, 5, 6, 7];
    const N = 4096;
    let sumQmc = 0;
    for (let pt = 1; pt <= N; pt++) {
      let g = pt ^ (pt >>> 1);
      let prod = 1.0;
      for (let d = 0; d < dims; d++) {
        let v = 0, bit = 0, gg = g;
        while (gg !== 0) {
          if (gg & 1) v = (v ^ tbl[d * 32 + bit]) >>> 0;
          gg >>>= 1; bit++;
        }
        const x = (v + 0.5) / 4294967296;
        prod *= (Math.abs(4 * x - 2) + a[d]) / (1 + a[d]);
      }
      sumQmc += prod;
    }
    const errQmc = Math.abs(sumQmc / N - 1.0);
    expect(errQmc).toBeLessThan(0.005);
  });

  test("parseEinsumPlan classifies batch/free/contracted modes and TTGT permutations accurately", () => {
    const p1 = parseEinsumPlan("bhqd,bhkd->bhqk", [8, 12, 256, 64], [8, 12, 256, 64]);
    expect(p1.batch).toBe(96);
    expect(p1.M).toBe(256);
    expect(p1.N).toBe(256);
    expect(p1.K).toBe(64);
    expect(p1.outShape).toEqual([8, 12, 256, 256]);
    expect(p1.needsPermA).toBe(false);
    expect(p1.needsPermB).toBe(true); // k,d -> d,k!

    const p2 = parseEinsumPlan("ijkl,klmn->ijmn", [16, 16, 32, 32], [32, 32, 16, 16]);
    expect(p2.batch).toBe(1);
    expect(p2.M).toBe(256);
    expect(p2.N).toBe(256);
    expect(p2.K).toBe(1024);
    expect(p2.needsPermA).toBe(false);
    expect(p2.needsPermB).toBe(false);
    expect(p2.needsPermC).toBe(false);
    // Both .permC (TS declaration) and .permCOut (legacy alias) must match
    expect(p2.permC).toEqual(p2.permCOut);
    expect(p1.permC).toEqual(p1.permCOut);

    // Must reject invalid einsum equations loudly
    expect(() => parseEinsumPlan("ij,jk->iz", [4, 4], [4, 4])).toThrow(); // undeclared output index
    expect(() => parseEinsumPlan("ii,ij->j", [4, 4], [4, 4])).toThrow();  // repeated/diagonal index
    expect(() => parseEinsumPlan("ij,jk->kk", [4, 4], [4, 4])).toThrow(); // repeated output index
    expect(() => parseEinsumPlan("ij,jk->k", [4, 4], [4, 4])).toThrow();  // unilateral single-operand reduction
    expect(() => parseEinsumPlan("ij->ji", [4, 4], [4, 4])).toThrow();    // non-binary
  });

  test("rust/shaders stays byte-for-byte identical to canonical shaders/", () => {
    const RUST_SHADERS = resolve(import.meta.dir, "../rust/shaders");
    const all = listAllShaders();
    for (const s of all) {
      const a = readFileSync(resolve(SHADERS_ROOT, s.path), "utf8");
      const b = readFileSync(resolve(RUST_SHADERS, s.path), "utf8");
      expect(b).toBe(a);
    }
  });

  test("audit fixes: TS/JS API contracts, parameter aliases, validation guards, and expanded encoders", async () => {
    globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };

    const writtenUniforms = [];
    const dispatchedPipes = [];
    const dispatchedGrids = [];
    const device = {
      createShaderModule: ({ label }) => ({ label }),
      createComputePipeline: ({ label, compute }) => ({ label, entryPoint: compute.entryPoint, getBindGroupLayout: () => ({}) }),
      createBuffer: ({ size }) => ({ size, destroy: () => {} }),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        clearBuffer() {},
        beginComputePass: () => ({
          _pipe: null,
          setPipeline(p) { this._pipe = p; dispatchedPipes.push(p.label); },
          setBindGroup() {},
          dispatchWorkgroups(x, y = 1, z = 1) { dispatchedGrids.push([x, y, z]); },
          end() {},
        }),
        copyBufferToBuffer() {},
        finish: () => ({}),
      }),
      queue: {
        writeBuffer: (_buf, _off, data) => {
          writtenUniforms.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
        },
        submit: () => {},
      },
    };

    const loadShaderText = async (p) => readFileSync(resolve(SHADERS_ROOT, p), "utf8");
    const wg = createWgNum(device, { loadShaderText, useFma: true });
    const enc = device.createCommandEncoder();
    const mk = (size = 1024 * 1024) => ({ size, destroy() {} });

    // 1. FlashAttention headDim validation, GQA, causalAlign, and optional LSE
    await expect(wg.dnn.encodeFlashAttention(enc, { batchHeads: 2, seqQ: 8, seqK: 8, headDim: 96, Q: mk(), K: mk(), V: mk(), O: mk() })).rejects.toThrow();
    await expect(wg.dnn.encodeFlashAttention(enc, { batchHeads: 2, seqQ: 8, seqK: 8, headDim: 64, causalAlign: "bad", Q: mk(), K: mk(), V: mk(), O: mk() })).rejects.toThrow();
    await wg.dnn.encodeFlashAttention(enc, { batchHeads: 4, seqQ: 1, seqK: 5, headDim: 128, causal: true, causalAlign: "lower-right", numQHeads: 4, numKvHeads: 2, Q: mk(), K: mk(), V: mk(), O: mk(), lse: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention:fa2_d128_lse");
    const faUni = new DataView(writtenUniforms.at(-1).buffer);
    expect(faUni.getUint32(12, true)).toBe(2); // lower-right causal
    expect(faUni.getFloat32(16, true)).toBeCloseTo(1 / Math.sqrt(128), 6);
    expect(faUni.getUint32(20, true)).toBe(2); // gqa_ratio = 4 / 2

    // 2. Random Exp (lambda/rate) & Gamma (shape/scale and alpha/rate)
    await wg.rand.encodePhiloxExp(enc, { nVec4: 16, output: mk(), lambda: 4.0 });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(16, true)).toBeCloseTo(4.0, 6);
    await wg.rand.encodePhiloxGamma(enc, { nVec4: 16, output: mk(), shape: 3.0, scale: 2.0 });
    const gamUni = new DataView(writtenUniforms.at(-1).buffer);
    expect(gamUni.getFloat32(16, true)).toBeCloseTo(3.0, 6);
    expect(gamUni.getFloat32(20, true)).toBeCloseTo(0.5, 6); // rate = 1 / scale
    expect(() => wg.rand.encodePhiloxGamma(enc, { nVec4: 16, output: mk(), shape: 3, scale: 2, rate: 0.5 })).toThrow();

    // 3. SwiGLU backward throws explicitly; TS aliases (total/input/alpha) work
    await expect(wg.dnn.encodeActivation(enc, { total: 64, act: 6, isBackward: true, input: mk(), aux: mk(), output: mk() })).rejects.toThrow();
    await wg.dnn.encodeActivation(enc, { total: 64, act: 1, alpha: 0.2, input: mk(), output: mk() });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(12, true)).toBeCloseTo(0.2, 6);

    // 4. All 4 previously missing declared DNN methods exist and dispatch cleanly
    await wg.dnn.encodeRmsNorm(enc, { rows: 8, cols: 32, input: mk(), gamma: mk(), output: mk() });
    await wg.dnn.encodeSwiGLU(enc, { total: 128, gate: mk(), up: mk(), output: mk() });
    await wg.dnn.encodeSoftmaxBackward(enc, { rows: 8, cols: 32, y: mk(), dy: mk(), dx: mk() });
    await wg.dnn.encodeBatchNorm2d(enc, { N: 2, C: 4, HW: 16, input: mk(), gamma: mk(), beta: mk(), mean: mk(), variance: mk(), output: mk() });

    // 5. encodePermute supports both { dstShape, srcPermStrides } and { srcShape, perm }
    await wg.tensor.encodePermute(enc, { dstShape: [3, 4], srcPermStrides: [1, 3], src: mk(), dst: mk() });
    await wg.tensor.encodePermute(enc, { srcShape: [4, 3], perm: [1, 0], src: mk(), dst: mk() });

    // 6. Unaligned packed SGEMM routes to scalar-safe batched_sgemm; unaligned strided throws
    await wg.blas.encodeSgemm(enc, { M: 5, N: 5, K: 5, A: mk(), B: mk(), C: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:tensor/batched_sgemm:main");
    await expect(wg.blas.encodeSgemm(enc, { M: 5, N: 5, K: 5, ldA: 7, A: mk(), B: mk(), C: mk() })).rejects.toThrow();

    // 7. Spatial omitted nQueries resolves to nPts (not NaN!) & default refit waves >= 30 for 31 pts
    dispatchedGrids.length = 0;
    const uRef = await wg.spatial.encodeLbvhRefitWaves(enc, { nPts: 31, nodes: mk() });
    expect(dispatchedGrids.length).toBe(30);
    uRef.destroy();
    await wg.spatial.encodeLbvhKnn8(enc, { nPts: 64, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() });
    expect(dispatchedGrids.at(-1)[0]).toBe(1);
    await expect(wg.spatial.encodeLbvhKnn8(enc, { nPts: 64, kNn: 12, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() })).rejects.toThrow();

    // 8. Newly exposed Core/Thrust, BLAS, Solver, Sparse, FFT, and Tensor encoders
    (await wg.core.encodeExclusiveScan(enc, { n: 2048, input: mk(), output: mk() })).destroy();
    (await wg.core.encodeRadixSortKV(enc, { n: 256, keysIn: mk(), valsIn: mk(), keysTmp: mk(), valsTmp: mk(), bits: 16 })).destroy();
    await wg.blas.encodeSgemmNT(enc, { M: 8, N: 8, K: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeAxpy(enc, { n: 64, alpha: 2, X: mk(), Y: mk() });
    await wg.blas.encodeDotDf64Pass1(enc, { n: 64, X: mk(), Y: mk(), partials: mk() });
    await wg.blas.encodeSyrkLower(enc, { N: 16, K: 16, A: mk(), C: mk() });
    await wg.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 8, L: mk(), B: mk(), XPanel: mk(), ldL: 8, ldB: 8 });
    await wg.solver.encodePotrfDiag64(enc, { nb: 16, ldA: 16, A: mk(), LDiag: mk(), info: mk() });
    await wg.solver.encodeGetrfPanel64(enc, { N: 32, nb: 16, A: mk(), ipiv: mk(), LDiag: mk(), LPanel: mk(), info: mk() });
    await wg.solver.encodeLaswpRows(enc, { N: 32, nb: 16, ipiv: mk(), A: mk() });
    await wg.solver.encodeStrsmLlnUnit64(enc, { nb: 16, rem: 16, ldA: 32, LDiag: mk(), A: mk(), UPanel: mk() });
    await wg.solver.encodeGeqrfPanel32(enc, { M: 64, ldA: 32, A: mk(), VPanel: mk(), TMat: mk(), tauOut: mk() });
    await wg.solver.encodeQrApplyTw(enc, { rows: 64, rem: 32, ldA: 64, VPanel: mk(), TMat: mk(), A: mk(), WPanel: mk() });
    await wg.solver.encodeTsOrthQr32(enc, { M: 64, Q: mk(), R: mk() });
    await wg.solver.encodeTsGemmNN32(enc, { M: 64, K: 64, A: mk(), Q: mk(), Y: mk() });
    await wg.solver.encodeTsGemmTN32(enc, { M: 64, N: 64, A: mk(), Q: mk(), Z: mk() });
    await wg.solver.encodeTsGram32(enc, { M: 64, Q: mk(), Y: mk(), B: mk() });
    await wg.solver.encodeTsLift32(enc, { M: 64, Q: mk(), W: mk(), out: mk() });
    await wg.solver.encodeTsTranspose32(enc, { input: mk(), output: mk() });
    await wg.sparse.encodeSpmvCsr(enc, { rows: 64, rowPtr: mk(), colIdx: mk(), vals: mk(), x: mk(), y: mk(), mode: "vec8" });
    await wg.sparse.encodeSpmvBsr3x3(enc, { blockRows: 16, rowPtr: mk(), colIdx: mk(), vals: mk(), x: mk(), y: mk() });
    await wg.sparse.encodeSpmmCsr(enc, { rows: 32, N: 32, rowPtr: mk(), colIdx: mk(), vals: mk(), B: mk(), C: mk() });
    await wg.sparse.encodeSddmmCsr(enc, { rows: 32, K: 32, rowPtr: mk(), colIdx: mk(), A: mk(), B: mk(), CVals: mk() });
    await wg.sparse.encodeCsrColorStep(enc, { rows: 32, roundColor: 1, rowPtr: mk(), colIdx: mk(), colorIn: mk(), colorOut: mk() });
    await wg.sparse.encodeSpsvLevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), vals: mk(), rhs: mk(), x: mk() });
    await wg.sparse.encodeIc0LevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), AVals: mk(), LVals: mk() });
    await wg.sparse.encodeTransposeLToU(enc, { nnz: 64, l2uMap: mk(), LIn: mk(), UOut: mk() });
    await wg.fft.encodeFft1d64Multi(enc, { batch: 16, input: mk(), output: mk() });
    (await wg.fft.encodeFft2dC2C(enc, { H: 64, W: 64, input: mk(), scratch: mk(), output: mk() })).destroy();
    await wg.tensor.encodeReduceStrided(enc, { outShape: [4], outInStride: [8], redShape: [8], redInStride: [1], src: mk(), dst: mk(), dstDf64: mk() });

    // 9. New Level-1/2 BLAS encoders (GEMV N/T, GER, SCAL, NRM2, ASUM, IAMAX) + PageRank danglingMass + 16 KiB limit guard
    await wg.blas.encodeGemv(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), trans: false, alpha: 1.5, beta: 0.5 });
    await wg.blas.encodeGemv(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), trans: true, alpha: 1.5, beta: 0.5 });
    await wg.blas.encodeGer(enc, { M: 13, N: 19, A: mk(), x: mk(), y: mk(), alpha: 2.0 });
    await wg.blas.encodeScal(enc, { n: 37, alpha: 3.0, x: mk() });
    await wg.blas.encodeNrm2Pass1(enc, { n: 37, x: mk(), partials: mk() });
    await wg.blas.encodeAsumPass1(enc, { n: 37, x: mk(), partials: mk() });
    await wg.blas.encodeIamaxPass1(enc, { n: 37, x: mk(), maxVals: mk(), maxIdx: mk() });
    await wg.graph.encodePageRankStep(enc, { nVerts: 2, alpha: 0.85, danglingMass: 0.5, rowPtr: mk(), colInd: mk(), edgeW: mk(), rankIn: mk(), rankOut: mk() });
    expect(new DataView(writtenUniforms.at(-1).buffer).getFloat32(20, true)).toBeCloseTo(0.2875, 6);

    // 16 KiB baseline workgroup storage auto-fallbacks (100% portable even on default 16 KiB WebGPU devices!)
    const smallDev = { ...device, limits: { maxComputeWorkgroupStorageSize: 16384 } };
    const wgSmall = createWgNum(smallDev, { loadShaderText, useFma: false });
    await wgSmall.solver.encodeGesvdjBatched16(enc, { batch: 5, A: mk(), U: mk(), S: mk(), V: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:gesvdj_batched_16_16k");
    await wgSmall.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 16, L: mk(), B: mk(), XPanel: mk(), ldL: 16, ldB: 16 });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:strsm_rlt_diag_32");
    await wgSmall.solver.encodePotrfDiag64(enc, { nb: 16, ldA: 16, A: mk(), LDiag: mk(), info: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:potrf_diag_32");
    await wgSmall.solver.encodeStrsmLlnUnit64(enc, { nb: 16, rem: 16, ldA: 32, LDiag: mk(), A: mk(), UPanel: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:solver/solver_extended:strsm_lln_unit_32");
    await expect(wgSmall.blas.encodeTrsmRltDiag(enc, { M: 16, nb: 64, L: mk(), B: mk(), XPanel: mk(), ldL: 64, ldB: 64 })).rejects.toThrow(/16384/);

    // 10. Complete parity blitz: verify every single new extended encoder & turnkey orchestrator dispatches cleanly
    (await wg.core.encodeExclusiveScan(enc, { n: 13, input: mk(), output: mk() })).destroy(); // arbitrary non-mult-4 n!
    (await wg.core.encodeInclusiveScan(enc, { n: 13, input: mk(), output: mk() })).destroy();
    await wg.core.encodeReducePass1(enc, { n: 64, input: mk(), partials: mk(), op: "sumSq" });
    (await wg.core.encodeRadixSortF32KV(enc, { n: 64, keysIn: mk(), valsIn: mk() })).destroy();
    (await wg.core.encodeRadixSortI32KV(enc, { n: 64, keysIn: mk(), valsIn: mk() })).destroy();
    (await wg.core.encodeCompactF32(enc, { n: 64, input: mk(), flags: mk(), output: mk() })).destroy();
    (await wg.core.encodeCompactIndices(enc, { n: 64, flags: mk(), output: mk() })).destroy();
    (await wg.core.encodeUniqueU32(enc, { n: 64, sortedKeys: mk(), uniqueOut: mk() })).destroy();
    (await wg.core.encodeReduceByKey(enc, { n: 64, sortedKeys: mk(), values: mk(), uniqueKeysOut: mk(), sumsOut: mk() })).destroy();
    await wg.core.encodeGatherF32(enc, { n: 64, src: mk(), indices: mk(), dst: mk() });
    await wg.core.encodeScatterF32(enc, { n: 64, src: mk(), indices: mk(), dst: mk() });

    await wg.blas.encodeSwap(enc, { n: 64, X: mk(), Y: mk() });
    await wg.blas.encodeRot(enc, { n: 64, X: mk(), Y: mk(), c: 0.6, s: 0.8 });
    await wg.blas.encodeIaminPass1(enc, { n: 64, x: mk(), minVals: mk(), minIdx: mk() });
    await wg.blas.encodeSymv(enc, { N: 16, A: mk(), x: mk(), y: mk() });
    await wg.blas.encodeTrmv(enc, { N: 16, A: mk(), x: mk(), y: mk() });
    (await wg.blas.encodeTrsv(enc, { N: 16, A: mk(), b: mk(), x: mk() })).destroy();
    (await wg.blas.encodeTrsm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk(), side: "left", upper: true, trans: true })).destroy();
    await wg.blas.encodeSymm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeTrmm(enc, { M: 16, N: 8, A: mk(), B: mk(), C: mk() });
    await wg.blas.encodeCgemm(enc, { M: 16, N: 16, K: 16, A: mk(), B: mk(), C: mk(), conjA: true });
    await wg.blas.encodeQ4Linear(enc, { M: 1, N: 64, K: 128, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_gemv");
    await wg.blas.encodeQ4Linear(enc, { M: 16, N: 64, K: 128, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_gemm");
    await wg.blas.encodeQ4Embed(enc, { M: 4, N: 128, K: 128, tokenIds: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear:q4_embed");

    await wg.solver.encodeLdlt32(enc, { n: 16, A: mk(), L: mk(), D: mk(), piv: mk() });
    await wg.solver.encodeLdltSolve32(enc, { n: 16, nrhs: 4, L: mk(), D: mk(), piv: mk(), B: mk(), X: mk() });
    await wg.solver.encodeRefineResidualDf64(enc, { M: 16, N: 16, nrhs: 2, A: mk(), X: mk(), B: mk(), R: mk() });
    (await wg.solver.encodeBlockedPotrf(enc, { N: 64, A: mk(), info: mk() })).destroy();
    (await wg.solver.encodeBlockedGetrf(enc, { N: 64, A: mk(), ipiv: mk(), info: mk() })).destroy();
    (await wg.solver.encodeBlockedGeqrf(enc, { M: 64, N: 64, A: mk(), tauOut: mk() })).destroy();
    (await wg.solver.encodeSvdRectThin(enc, { M: 64, N: 16, A: mk(), U: mk(), S: mk(), V: mk() })).destroy();

    await wg.sparse.encodeGtsvBatched64(enc, { m: 16, batch: 32, dl: mk(), d: mk(), du: mk(), rhs: mk(), x: mk(), info: mk() });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:sparse/gtsv_batched_64:gtsv_batched_64_checked");
    await wg.sparse.encodeIlu0LevelStep(enc, { levelStart: 0, levelCount: 8, levelRows: mk(), rowPtr: mk(), colIdx: mk(), diagPos: mk(), AVals: mk(), LUVals: mk() });
    await wg.sparse.encodeSpsmLevelStep(enc, { levelStart: 0, levelCount: 8, nrhs: 4, levelRows: mk(), rowPtr: mk(), colIdx: mk(), vals: mk(), B: mk(), X: mk() });
    await wg.sparse.encodeCooToCsrPtr(enc, { rows: 16, nnz: 64, sortedCooRows: mk(), rowPtrOut: mk() });

    (await wg.fft.encodeFft1dFourStep(enc, { n: 4096, batch: 1, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft1dArbitrary(enc, { n: 100, batch: 2, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft2dR2C(enc, { H: 64, W: 128, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft2dC2R(enc, { H: 64, W: 128, input: mk(), output: mk() })).destroy();
    (await wg.fft.encodeFft3dC2C(enc, { D: 64, H: 64, W: 64, input: mk(), output: mk() })).destroy();
    const plan = await wg.fft.createPlan({ type: "2d", H: 64, W: 64 });
    (await plan.encode(enc, { input: mk(), output: mk() })).destroy();
    plan.destroy();

    await wg.rand.encodePhiloxBernoulli(enc, { n: 256, p: 0.3, output: mk() });
    await wg.rand.encodePhiloxBinomial(enc, { n: 256, trials: 10, p: 0.4, output: mk() });
    await wg.rand.encodePhiloxCategorical(enc, { n: 256, numClasses: 5, cdf: mk(), output: mk() });

    (await wg.tensor.encodeEinsum(enc, { expr: "bhqd,bhkd->bhqk", shapeA: [2, 2, 8, 4], shapeB: [2, 2, 8, 4], A: mk(), B: mk(), C: mk() })).destroy();

    (await wg.dnn.encodeConv2d(enc, { N: 1, Cin: 4, Hin: 8, Win: 8, Cout: 8, input: mk(), weight: mk(), bias: mk(), output: mk() })).destroy();
    (await wg.dnn.encodeLayerNormBackward(enc, { rows: 4, cols: 16, input: mk(), gamma: mk(), dY: mk(), dX: mk(), dGamma: mk(), dBeta: mk() })).destroy();
    (await wg.dnn.encodeRmsNormBackward(enc, { rows: 4, cols: 16, input: mk(), gamma: mk(), dY: mk(), dX: mk(), dGamma: mk() })).destroy();
    await wg.dnn.encodeSwiGLUBackward(enc, { n: 64, gate: mk(), up: mk(), dY: mk(), dGate: mk(), dUp: mk() });
    (await wg.dnn.encodePool2dBackward(enc, { N: 1, C: 4, Hin: 8, Win: 8, dY: mk(), argmax: mk(), dX: mk() })).destroy();
    await wg.dnn.encodeBatchNorm2dBackward(enc, { N: 2, C: 4, HW: 16, input: mk(), dY: mk(), gamma: mk(), mean: mk(), variance: mk(), dX: mk(), dGamma: mk(), dBeta: mk() });
    await wg.dnn.encodeDropout(enc, { n: 128, pDrop: 0.2, input: mk(), output: mk() });
    await wg.dnn.encodeFlashAttentionBackward(enc, { batchHeads: 4, seqQ: 16, seqK: 16, headDim: 64, Q: mk(), K: mk(), V: mk(), O: mk(), dO: mk(), lse: mk(), dQ: mk(), dK: mk(), dV: mk() });
    await wg.dnn.encodeFlashAttention(enc, { batchHeads: 16, numKvHeads: 8, seqQ: 1, seqK: 32, kvStride: 64, headDim: 128, causal: true, causalAlign: "lower-right", Q: mk(16 * 128 * 4), K: mk(8 * 64 * 128 * 4), V: mk(8 * 64 * 128 * 4), O: mk(16 * 128 * 4) });
    expect(dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention:fa2_d128_decode");
    await wg.dnn.encodeRopeKv(enc, { seqLen: 4, posOffset: 0, maxSeq: 64, numQHeads: 16, numKvHeads: 8, headDim: 128, qIn: mk(), kIn: mk(), vIn: mk(), qOut: mk(), kCache: mk(), vCache: mk() });
    await wg.dnn.encodeHeadMerge(enc, { seqLen: 4, numQHeads: 16, headDim: 128, input: mk(), output: mk() });
    await wg.dnn.encodeApplyRepPenalty(enc, { nSeen: 8, vocabSize: 1024, penalty: 1.1, seenIds: mk(), logits: mk() });
    await wg.dnn.encodeLogitArgmax(enc, { vocabSize: 1024, numBuckets: 256, logits: mk(), outPairs: mk() });

    (await wg.graph.encodeCsrTranspose(enc, { nRows: 16, nnz: 32, rowPtr: mk(), colInd: mk(), tRowPtr: mk(), tColInd: mk(), tVals: mk(), normalizeByOutDeg: true })).destroy();
    await wg.graph.encodeLpaStep(enc, { nVerts: 16, rowPtr: mk(), colInd: mk(), labelsIn: mk(), labelsOut: mk(), changed: mk() });
    await wg.graph.encodeKcoreStep(enc, { nVerts: 16, k: 3, rowPtr: mk(), colInd: mk(), activeIn: mk(), activeOut: mk(), changed: mk() });
    await wg.graph.encodeKatzStep(enc, { nVerts: 16, rowPtr: mk(), colInd: mk(), cIn: mk(), cOut: mk() });

    (await wg.spatial.buildLbvh(enc, { nPts: 32, ptsIn: mk(), nodes: mk() })).destroy();
    await wg.spatial.encodeLbvhRadiusFill(enc, { nPts: 32, radius: 0.2, nodes: mk(), queries: mk(), offsets: mk(), maxOut: 128, nbrIdx: mk(), nbrD2: mk() });
    await wg.spatial.encodeLbvhKnn32(enc, { nPts: 32, kNn: 16, nodes: mk(), queries: mk(), knnIdx: mk(), knnD2: mk() });
    await wg.spatial.encodeKnnNd(enc, { nPts: 32, nQueries: 8, dim: 6, kNn: 4, refPts: mk(), queryPts: mk(), knnIdx: mk(), knnD2: mk() });
    await wg.spatial.encodePointInMultiPolygon(enc, { nPts: 16, nPolys: 2, pts: mk(), verts: mk(), polyRingOff: mk(), ringVertOff: mk(), outU32: mk() });
    await wg.spatial.encodeWgs84VincentyKm(enc, { nPts: 16, ptsA: mk(), ptsB: mk(), outF32: mk() });

    // 11. Enforce 100% JS runtime parity against EVERY declared namespace method in index.d.ts!
    const dts = readFileSync(resolve(import.meta.dir, "index.d.ts"), "utf8");
    const nsNames = ["core", "blas", "solver", "sparse", "fft", "rand", "tensor", "dnn", "graph", "spatial"];
    let totalChecked = 0;
    for (const ns of nsNames) {
      const m = dts.match(new RegExp(`  ${ns}: \\{([\\s\\S]*?)\\n  \\};`));
      expect(m).toBeTruthy();
      const methodNames = [...m[1].matchAll(/^\s{4}([a-zA-Z0-9_]+)\s*[:(]/gm)].map((x) => x[1]);
      expect(methodNames.length).toBeGreaterThan(0);
      for (const fn of methodNames) {
        expect(typeof wg[ns][fn]).toBe("function");
        totalChecked++;
      }
    }
    expect(totalChecked).toBeGreaterThanOrEqual(146);
  });

  test("regression & subgroup dispatch: Warp-32/generic routing, FFT 2D grid, TRSM copy, LayerNorm modes, KV guards & einsum transB", async () => {
    globalThis.GPUBufferUsage ??= { UNIFORM: 64, COPY_DST: 8, STORAGE: 128, COPY_SRC: 4, MAP_READ: 1 };
    globalThis.GPUMapMode ??= { READ: 1 };

    function makeMock(featuresList = [], adapterInfo = null, maxWgs = 65535) {
      const writtenUniforms = [];
      const dispatchedPipes = [];
      const dispatchedGrids = [];
      const copies = [];
      const device = {
        features: new Set(featuresList),
        adapterInfo,
        limits: { maxComputeWorkgroupsPerDimension: maxWgs, maxComputeWorkgroupStorageSize: 32768 },
        createShaderModule: ({ label }) => ({ label }),
        createComputePipeline: ({ label, compute }) => ({ label, entryPoint: compute.entryPoint, getBindGroupLayout: () => ({}) }),
        createBuffer: ({ size }) => ({ size, destroy: () => {} }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          clearBuffer() {},
          beginComputePass: () => ({
            setPipeline(p) { dispatchedPipes.push(p.label); },
            setBindGroup() {},
            dispatchWorkgroups(x, y = 1, z = 1) { dispatchedGrids.push([x, y, z]); },
            end() {},
          }),
          copyBufferToBuffer(_src, srcOff, _dst, dstOff, size) { copies.push({ srcOff, dstOff, size }); },
          finish: () => ({}),
        }),
        queue: {
          writeBuffer: (_buf, _off, data) => {
            writtenUniforms.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
          },
          submit: () => {},
        },
      };
      return { device, writtenUniforms, dispatchedPipes, dispatchedGrids, copies };
    }

    const loadShaderText = async (p) => readFileSync(resolve(SHADERS_ROOT, p), "utf8");
    const mk = (size = 1024 * 1024) => ({ size, destroy() {} });

    // 1. Fixed Warp-32 subgroups (NVIDIA / Apple Silicon) -> auto-dispatches all specialized _w32_sg kernels!
    const w32 = makeMock(["subgroups"], { subgroupMinSize: 32, subgroupMaxSize: 32 });
    const wgW32 = createWgNum(w32.device, { loadShaderText, useFma: true });
    const enc32 = w32.device.createCommandEncoder();

    await wgW32.blas.encodeQ4Linear(enc32, { M: 1, N: 1024, K: 1024, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_gemv_w32_r8_sg");
    expect(w32.dispatchedGrids.at(-1)).toEqual([128, 1, 1]);

    await wgW32.blas.encodeQ4Linear(enc32, { M: 1, N: 4096, K: 1024, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_gemv_w32_sg");
    expect(w32.dispatchedGrids.at(-1)).toEqual([256, 1, 1]);

    await wgW32.blas.encodeQ4GateUpSwiGLU(enc32, { M: 2, N: 512, K: 1024, X: mk(), gateQweight: mk(), gateScales: mk(), upQweight: mk(), upScales: mk(), Y: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_gate_up_swiglu_w32_sg");
    expect(w32.dispatchedGrids.at(-1)).toEqual([64, 2, 1]);

    await wgW32.blas.encodeQ4RmsNormGateUpSwiGLU(enc32, { M: 1, N: 512, K: 1024, X: mk(), normGamma: mk(), gateQweight: mk(), gateScales: mk(), upQweight: mk(), upScales: mk(), Y: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_rmsnorm_gate_up_swiglu_w32_sg");

    // K > 2048 automatically falls back to encodeRmsNorm + encodeQ4GateUpSwiGLU
    w32.dispatchedPipes.length = 0;
    (await wgW32.blas.encodeQ4RmsNormGateUpSwiGLU(enc32, { M: 1, N: 64, K: 4096, X: mk(), normGamma: mk(), gateQweight: mk(), gateScales: mk(), upQweight: mk(), upScales: mk(), Y: mk() })).destroy();
    expect(w32.dispatchedPipes).toEqual(["wgnum:dnn/norm_softmax:layernorm_rows", "wgnum:blas/q4_linear_subgroups:q4_gate_up_swiglu_w32_sg"]);

    await wgW32.dnn.encodeFlashAttention(enc32, { batchHeads: 16, numKvHeads: 8, seqQ: 1, seqK: 32, kvStride: 64, headDim: 128, causal: true, causalAlign: "lower-right", Q: mk(), K: mk(), V: mk(), O: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention_subgroups:fa2_d128_decode_w32_sg");

    // 2. Variable / non-32 subgroups (Intel / AMD RDNA) -> routes to generic subgroup kernels, NOT _w32_sg!
    const sgVar = makeMock(["subgroups"], { subgroupMinSize: 16, subgroupMaxSize: 32 });
    const wgSg = createWgNum(sgVar.device, { loadShaderText, useFma: true });
    const encSg = sgVar.device.createCommandEncoder();
    await wgSg.blas.encodeQ4Linear(encSg, { M: 1, N: 512, K: 256, X: mk(), qweight: mk(), scales: mk(), Y: mk() });
    expect(sgVar.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_gemv_sg");
    await wgSg.blas.encodeQ4GateUpSwiGLU(encSg, { M: 1, N: 512, K: 256, X: mk(), gateQweight: mk(), gateScales: mk(), upQweight: mk(), upScales: mk(), Y: mk() });
    expect(sgVar.dispatchedPipes.at(-1)).toBe("wgnum:blas/q4_linear_subgroups:q4_gate_up_swiglu_sg");
    await wgSg.dnn.encodeFlashAttention(encSg, { batchHeads: 8, seqQ: 1, seqK: 32, headDim: 128, Q: mk(), K: mk(), V: mk(), O: mk() });
    expect(sgVar.dispatchedPipes.at(-1)).toBe("wgnum:dnn/flash_attention:fa2_d128_decode");

    // 3. Large-batch FFT dispatch respects maxComputeWorkgroupsPerDimension (both n=64 multi and general 2D grid)
    w32.dispatchedPipes.length = 0; w32.dispatchedGrids.length = 0;
    await wgW32.fft.encodeFft1dC2C(enc32, { n: 64, batch: 65536, input: mk(), output: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:fft/fft_1d_c2c:fft_1d_64_multi");
    expect(w32.dispatchedGrids.at(-1)).toEqual([4096, 1, 1]);

    await wgW32.fft.encodeFft1dC2C(enc32, { n: 128, batch: 70000, input: mk(), output: mk() });
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:fft/fft_1d_c2c:fft_1d_smem");
    expect(w32.dispatchedGrids.at(-1)).toEqual([35000, 2, 1]);

    // Real, double-float, Bluestein and tiled transposes can also cross the grid limit.
    for (const key of ["encodeFft1dR2C", "encodeFft1dC2R", "encodeFft1dDf64"]) {
      (await wgW32.fft[key](enc32, { n: 128, batch: 65537, input: mk(), output: mk(), twiddles: mk() })).destroy();
      expect(w32.dispatchedGrids.at(-1)).toEqual([32769, 2, 1]);
    }
    (await wgW32.fft.encodeTranspose2d(enc32, { H: 3, W: 7, batch: 65536, input: mk(), output: mk() })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(12, true)).toBe(1);
    w32.dispatchedGrids.length = 0;
    (await wgW32.fft.encodeFft1dArbitrary(enc32, { n: 97, batch: 65536, input: mk(), output: mk() })).destroy();
    expect(w32.dispatchedGrids[0]).toEqual([32768, 2, 1]);
    expect(w32.dispatchedGrids.every(grid => grid.every(d => d <= 65535))).toBe(true);

    // 4. LayerNorm modes: 0=with beta, 1=RMSNorm, 2=LayerNorm without beta
    await wgW32.dnn.encodeLayerNorm(enc32, { rows: 1, cols: 4, input: mk(), gamma: mk(), beta: mk(), output: mk() });
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(8, true)).toBe(0);
    await wgW32.dnn.encodeLayerNorm(enc32, { rows: 1, cols: 4, input: mk(), gamma: mk(), output: mk() });
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(8, true)).toBe(2);
    await wgW32.dnn.encodeRmsNorm(enc32, { rows: 1, cols: 4, input: mk(), gamma: mk(), output: mk() });
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(8, true)).toBe(1);

    // 5. Tightly-sized in-place TRSM copies exact 8 bytes (not 16)
    const rhs8 = mk(8);
    w32.copies.length = 0;
    (await wgW32.blas.encodeTrsm(enc32, { M: 2, N: 1, A: mk(16), B: rhs8 })).destroy();
    expect(w32.copies.at(-1)?.size).toBe(8);

    // 6. Repetition penalty dispatches race-free apply_rep_penalty_distinct
    (await wgW32.dnn.encodeApplyRepPenalty(enc32, { nSeen: 8, vocabSize: 64, penalty: 2, seenIds: mk(), logits: mk() })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:dnn/rope_kv:apply_rep_penalty_distinct");

    // 7. KV-cache boundary guards reject out-of-range appends
    await expect(wgW32.dnn.encodeRopeKv(enc32, { seqLen: 1, posOffset: 2, maxSeq: 2, numQHeads: 2, numKvHeads: 2, headDim: 32, qIn: mk(), kIn: mk(), vIn: mk(), qOut: mk(), kCache: mk(), vCache: mk() })).rejects.toThrow(RangeError);
    await expect(wgW32.dnn.encodeQkNormRopeKv(enc32, { seqLen: 1, posOffset: 2, maxSeq: 2, numQHeads: 2, numKvHeads: 2, headDim: 32, qIn: mk(), kIn: mk(), vIn: mk(), qGamma: mk(), kGamma: mk(), qOut: mk(), kCache: mk(), vCache: mk() })).rejects.toThrow(RangeError);

    // 8. encodeEinsum("bhqd,bhkd->bhqk") uses zero-copy transB=true fast path (zero tensor_permute dispatches!)
    w32.dispatchedPipes.length = 0;
    const hEin = await wgW32.tensor.encodeEinsum(enc32, { expr: "bhqd,bhkd->bhqk", shapeA: [2, 3, 16, 8], shapeB: [2, 3, 16, 8], A: mk(), B: mk(), C: mk() });
    expect(hEin.plan.canTransB).toBe(true);
    expect(w32.dispatchedPipes).toEqual(["wgnum:tensor/batched_sgemm:main"]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(28, true)).toBe(2); // transB flag bit 1!
    hEin.destroy();

    // General tensor operations also cross the 65,535 workgroup boundary at 64^4 / large batches.
    await wgW32.tensor.encodePermute(enc32, { srcShape: [64,64,64,64], perm: [0,2,3,1], src: mk(2**26), dst: mk(2**26) });
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    await wgW32.tensor.encodeElementwise(enc32, { shape: [2**24], strA: [1], strB: [1], A: mk(2**26), B: mk(2**26), D: mk(2**26) });
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    (await wgW32.tensor.encodePermute2D(enc32, { outer: 65536, rows: 4, cols: 5, src: mk(), dst: mk() })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(16, true)).toBe(1);
    (await wgW32.tensor.encodeReduceContig(enc32, { mOut: 65537, kRed: 4, src: mk(), dst: mk(), dstDf64: mk() })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32769, 2, 1]);
    (await wgW32.tensor.encodeReduceStrided(enc32, { outShape: [256, 257], outInStride: [257 * 4, 4], redShape: [4], redInStride: [1], src: mk(), dst: mk(), dstDf64: mk() })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32896, 2, 1]);
    (await wgW32.tensor.encodeBatchedSgemm(enc32, { batch: 65536, M: 2, N: 2, K: 2, A: mk(), B: mk(), C: mk() })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(28, true) & 4).toBe(4);

    w32.copies.length = 0;
    w32.dispatchedPipes.length = 0;
    (await wgW32.tensor.encodeEinsum(enc32, { expr: "km,nk->nm", shapeA: [5,3], shapeB: [7,5], A: mk(), B: mk(), C: mk(), beta: 0.5 })).destroy();
    expect(w32.copies).toHaveLength(0);
    expect(w32.dispatchedPipes).toEqual(["wgnum:tensor/batched_sgemm:main", "wgnum:tensor/permute_nd:main"]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getFloat32(12, true)).toBe(0.5);

    // Out-of-place Four-Step & 3D FFT land directly in output with ZERO copy pass; in-place uses copy/stream_copy!
    w32.copies.length = 0;
    w32.dispatchedPipes.length = 0;
    (await wgW32.fft.encodeFft1dFourStep(enc32, { n: 4096, batch: 1, input: mk(), output: mk() })).destroy();
    expect(w32.copies).toHaveLength(0);
    expect(w32.dispatchedPipes).toHaveLength(5);
    expect(w32.dispatchedPipes.includes("wgnum:core/stream_copy:main")).toBe(false);

    w32.copies.length = 0;
    w32.dispatchedPipes.length = 0;
    (await wgW32.fft.encodeFft3dC2C(enc32, { D: 64, H: 64, W: 64, input: mk(), output: mk() })).destroy();
    expect(w32.copies).toHaveLength(0);
    expect(w32.dispatchedPipes).toHaveLength(7);
    expect(w32.dispatchedPipes.includes("wgnum:core/stream_copy:main")).toBe(false);

    // In-place Four-Step with storage-only scratch uses stream_copy cleanly (no copyBufferToBuffer)
    const inPlaceBuf = mk();
    w32.copies.length = 0;
    w32.dispatchedPipes.length = 0;
    (await wgW32.fft.encodeFft1dFourStep(enc32, { n: 4096, batch: 1, input: inPlaceBuf, output: inPlaceBuf, scratch: { size: 4096 * 8, usage: GPUBufferUsage.STORAGE, destroy() {} } })).destroy();
    expect(w32.copies).toHaveLength(0);
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/stream_copy:main");

    // 9. Triangle BVH raytracing: host bounds/sizes, nTris=1 fast path, full build, animated refit & 2D grid trace!
    const bvhSz = bvhBufferSizes(100);
    expect(bvhSz).toEqual({ nodeCount: 199, nodeBytes: 199 * 48, triBytes: 100 * 48, refitFlagBytes: 99 * 4 });
    expect(bvhBufferSizes(0)).toEqual({ nodeCount: 1, nodeBytes: 48, triBytes: 48, refitFlagBytes: 16 });
    expect(() => bvhBufferSizes(-1)).toThrow(RangeError);

    const triVerts3 = new Float32Array([-2, 0.5, 1, 3, -1, 4, 0, 5, -3, 1, 2, 3]);
    expect(computeMeshBounds(triVerts3, null, 3)).toEqual({
      bboxMin: [-2, -1, -3], bboxMax: [3, 5, 4], numTris: 1,
    });
    expect(computeMeshBounds(triVerts3, new Uint16Array([0, 1, 2, 1, 2, 3]), 3)).toEqual({
      bboxMin: [-2, -1, -3], bboxMax: [3, 5, 4], numTris: 2,
    });
    const triVerts4 = new Float32Array([-1, 0, 2, 99, 4, -2, 0, 99, 0, 3, -5, 99]);
    expect(computeMeshBounds(triVerts4, null, 4)).toEqual({
      bboxMin: [-1, -2, -5], bboxMax: [4, 3, 2], numTris: 1,
    });
    expect(computeMeshBounds(new Float32Array(0), null, 3)).toEqual({
      bboxMin: [0, 0, 0], bboxMax: [1, 1, 1], numTris: 0,
    });
    expect(() => computeMeshBounds(triVerts3, new Uint32Array([0, 1, 9]), 3)).toThrow(RangeError);
    expect(() => computeMeshBounds(triVerts3, null, 2)).toThrow(RangeError);

    // nTris = 1 build skips radix sort, Karras build, and refit waves!
    const bvh1 = wgW32.spatial.allocTriangleBvh(1);
    expect(bvh1.nodeCount).toBe(1);
    w32.dispatchedPipes.length = 0;
    (await wgW32.spatial.buildTriangleBvh(enc32, {
      nTris: 1, vertices: mk(48), vertexStride: 3, nodes: bvh1.nodes, tris: bvh1.tris,
    })).destroy();
    expect(w32.dispatchedPipes).toEqual([
      "wgnum:spatial/bvh_raytrace:tri_morton_encode",
      "wgnum:spatial/bvh_raytrace:tri_reorder_init_leaves",
    ]);
    bvh1.destroy();

    // nTris = 8 indexed build + animated refit (zero radix sort / Karras on refit!)
    const bvh8 = wgW32.spatial.allocTriangleBvh(8);
    w32.dispatchedPipes.length = 0;
    (await wgW32.spatial.buildTriangleBvh(enc32, {
      nTris: 8, vertices: mk(1024), indices: mk(96), vertexStride: 4,
      nodes: bvh8.nodes, tris: bvh8.tris, readyA: bvh8.readyA, readyB: bvh8.readyB,
    })).destroy();
    expect(w32.dispatchedPipes[0]).toBe("wgnum:spatial/bvh_raytrace:tri_morton_encode");
    expect(w32.dispatchedPipes.includes("wgnum:spatial/lbvh_knn:lbvh_build_karras")).toBe(true);
    expect(w32.dispatchedPipes.includes("wgnum:spatial/lbvh_knn:lbvh_refit_wave")).toBe(true);

    w32.dispatchedPipes.length = 0;
    (await wgW32.spatial.refitTriangleBvh(enc32, {
      nTris: 8, vertices: mk(1024), indices: mk(96), vertexStride: 4,
      nodes: bvh8.nodes, tris: bvh8.tris, readyA: bvh8.readyA, readyB: bvh8.readyB,
    })).destroy();
    expect(w32.dispatchedPipes[0]).toBe("wgnum:spatial/bvh_raytrace:tri_refit_leaves");
    expect(w32.dispatchedPipes.includes("wgnum:core/radix_sort_kv:radix_hist")).toBe(false);
    expect(w32.dispatchedPipes.includes("wgnum:spatial/lbvh_knn:lbvh_build_karras")).toBe(false);
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:spatial/lbvh_knn:lbvh_refit_wave");

    // Large ray count wraps cleanly into balanced 2D grid + backface culling flag
    const hugeRays = 65536 * 64;
    w32.dispatchedGrids.length = 0;
    (await wgW32.spatial.encodeTraceClosest(enc32, {
      nTris: 8, nRays: hugeRays, nodes: bvh8.nodes, tris: bvh8.tris,
      rays: mk(hugeRays * 32), hits: mk(hugeRays * 16), cullBackface: true,
    })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(12, true)).toBe(1);

    (await wgW32.spatial.encodeTraceOccluded(enc32, {
      nTris: 8, nRays: hugeRays, nodes: bvh8.nodes, tris: bvh8.tris,
      rays: mk(hugeRays * 32), occluded: mk(hugeRays * 4), cullBackface: false,
    })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getUint32(12, true)).toBe(0);

    await expect(wgW32.spatial.encodeTraceClosest(enc32, {
      nTris: 8, nRays: 10, nodes: bvh8.nodes, tris: bvh8.tris, rays: mk(320), hits: mk(16),
    })).rejects.toThrow(RangeError);
    bvh8.destroy();

    // 10. Zero-SFU exact trigonometry (24-bit f32 & 48-bit df64): 2D grid dispatch + uniform guards!
    const hugeTrigN = 65536 * 256;
    w32.dispatchedGrids.length = 0;
    (await wgW32.core.encodeSincosExact(enc32, { n: hugeTrigN, input: mk(hugeTrigN * 4), output: mk(hugeTrigN * 8) })).destroy();
    expect(w32.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    (await wgW32.core.encodeAtan2Exact(enc32, { n: 1024, y: mk(4096), x: mk(4096), output: mk(4096) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/trig_exact_batch:trig_f32_atan2");
    (await wgW32.core.encodeAsinAcosExact(enc32, { n: 1024, input: mk(4096), output: mk(8192) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/trig_exact_batch:trig_f32_asin_acos");
    (await wgW32.core.encodeDf64Sincos(enc32, { n: 256, input: mk(2048), output: mk(4096) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/trig_exact_batch:trig_df64_sincos");
    expect(new DataView(w32.writtenUniforms.at(-1).buffer).getFloat32(12, true)).toBe(1.0);
    (await wgW32.core.encodeDf64Atan2(enc32, { n: 256, y: mk(2048), x: mk(2048), output: mk(2048) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/trig_exact_batch:trig_df64_atan2");
    (await wgW32.core.encodeDf64AsinAcos(enc32, { n: 256, input: mk(2048), output: mk(4096) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/trig_exact_batch:trig_df64_asin_acos");
    await expect(wgW32.core.encodeDf64Sincos(enc32, { n: 64, input: mk(512), output: mk(64) })).rejects.toThrow(RangeError);

    // 11. IEEE-754 FP16 host packers & feature-gated shader-f16 dispatch (HGEMM, FlashAttention-2, FFT)
    expect(f32ToF16Bits(0)).toBe(0x0000);
    expect(f32ToF16Bits(-0)).toBe(0x8000);
    expect(f32ToF16Bits(1.0)).toBe(0x3c00);
    expect(f32ToF16Bits(-2.0)).toBe(0xc000);
    expect(f32ToF16Bits(65504.0)).toBe(0x7bff);
    expect(f32ToF16Bits(Infinity)).toBe(0x7c00);
    expect(f16BitsToF32(0x0001)).toBe(2 ** -24);
    expect(f16BitsToF32(0x3c00)).toBe(1.0);
    const f16Vals = new Float32Array([-3.5, 0, 0.125, 1.5, 1024, 65504]);
    expect(Array.from(unpackF16Array(packF16Array(f16Vals)))).toEqual(Array.from(f16Vals));

    // Device WITHOUT shader-f16 rejects FP16 encoders cleanly
    expect(wgW32.hasF16).toBe(false);
    await expect(wgW32.blas.encodeHgemm(enc32, { M: 16, N: 16, K: 16, A: mk(512), B: mk(512), C: mk(512) })).rejects.toThrow(/shader-f16/);
    await expect(wgW32.dnn.encodeFlashAttentionF16(enc32, { batchHeads: 1, seqQ: 8, seqK: 8, headDim: 64, Q: mk(1024), K: mk(1024), V: mk(1024), O: mk(1024) })).rejects.toThrow(/shader-f16/);
    await expect(wgW32.fft.encodeFft1dC2CF16(enc32, { n: 64, batch: 1, input: mk(256), output: mk(256) })).rejects.toThrow(/shader-f16/);

    // Device WITH shader-f16 dispatches aligned HGEMM -> hgemm_nn_f16 (BM=128, BN=128, BK=32), irregular -> hgemm_general_f16
    const f16Mock = makeMock(["shader-f16"]);
    const wgF16 = createWgNum(f16Mock.device, { loadShaderText, useFma: true });
    const encF16 = f16Mock.device.createCommandEncoder();
    expect(wgF16.hasF16).toBe(true);
    (await wgF16.blas.encodeCastF32ToF16(encF16, { n: 65536 * 256, input: mk(65536 * 256 * 4), output: mk(65536 * 256 * 2) })).destroy();
    expect(f16Mock.dispatchedPipes.at(-1)).toBe("wgnum:blas/hgemm_f16:cast_f32_to_f16");
    expect(f16Mock.dispatchedGrids.at(-1)).toEqual([32768, 2, 1]);
    (await wgF16.blas.encodeCastF16ToF32(encF16, { n: 1024, input: mk(2048), output: mk(4096) })).destroy();
    expect(f16Mock.dispatchedPipes.at(-1)).toBe("wgnum:blas/hgemm_f16:cast_f16_to_f32");

    (await wgF16.blas.encodeHgemm(encF16, { M: 256, N: 256, K: 128, A: mk(256 * 128 * 2), B: mk(128 * 256 * 2), C: mk(256 * 256 * 2) })).destroy();
    expect(f16Mock.dispatchedPipes.at(-1)).toBe("wgnum:blas/hgemm_f16:hgemm_nn_f16");
    expect(f16Mock.dispatchedGrids.at(-1)).toEqual([2, 2, 1]);

    (await wgF16.blas.encodeHgemm(encF16, { M: 17, N: 19, K: 13, A: mk(1024), B: mk(1024), C: mk(1024), transB: true })).destroy();
    expect(f16Mock.dispatchedPipes.at(-1)).toBe("wgnum:blas/hgemm_f16:hgemm_general_f16");
    expect(f16Mock.dispatchedGrids.at(-1)).toEqual([2, 2, 1]);

    for (const d of [32, 64, 128]) {
      (await wgF16.dnn.encodeFlashAttentionF16(encF16, { batchHeads: 4, seqQ: 64, seqK: 64, headDim: d, Q: mk(4 * 64 * d * 2), K: mk(4 * 64 * d * 2), V: mk(4 * 64 * d * 2), O: mk(4 * 64 * d * 2) })).destroy();
      expect(f16Mock.dispatchedPipes.at(-1)).toBe(`wgnum:dnn/flash_attention_f16:fa2_f16_d${d}`);
    }
    (await wgF16.fft.encodeFft1dC2CF16(encF16, { n: 256, batch: 65537, input: mk(65537 * 256 * 4), output: mk(65537 * 256 * 4) })).destroy();
    expect(f16Mock.dispatchedPipes.at(-1)).toBe("wgnum:fft/fft_1d_c2c_f16:fft_1d_f16_smem");
    expect(f16Mock.dispatchedGrids.at(-1)).toEqual([32769, 2, 1]);

    // 12. 72-bit Triple-Float (tf72) exact BigInt packers (> 21 decimal digits!) & GPU dispatch contracts
    const piStr = "3.14159265358979323846264338";
    const piTf = decimalToTf72(piStr);
    const piDec = tf72ToDecimal(piTf[0], piTf[1], piTf[2], 22);
    expect(piDec.startsWith("3.14159265358979323846")).toBe(true); // 21+ exact digits (exceeds f64's 16!)
    const seventh = rationalToTf72(1n, 7n);
    const seventhRat = tf72ToExactRational(seventh[0], seventh[1], seventh[2]);
    // Verify |7 * (num * 2^exp2) - 1| < 1e-21 in exact BigInt!
    const scaled7 = (seventhRat.num * 7n) - (1n << BigInt(-seventhRat.exp2));
    const absScaled7 = scaled7 < 0n ? -scaled7 : scaled7;
    expect(Number((absScaled7 * (10n ** 24n)) >> BigInt(-seventhRat.exp2)) / 1e24).toBeLessThan(1e-21);
    const f64Pi = f64ToTf72(Math.PI);
    expect(tf72ToF64(f64Pi[0], f64Pi[1], f64Pi[2])).toBe(Math.PI);
    const packedTf = packTf72Array([piTf, seventh]);
    expect(packedTf.length).toBe(8);
    expect(unpackTf72Array(packedTf)).toEqual([piTf, seventh]);

    (await wgW32.core.encodeTf72Arith(enc32, { n: 64, op: "mul", a: mk(1024), b: mk(1024), out: mk(1024) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/tf72_ops:tf72_arith_batch");
    (await wgW32.core.encodeTf72DotPass1(enc32, { n: 512, a: mk(512 * 16), b: mk(512 * 16), partials: mk(64) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/tf72_ops:tf72_dot_pass1");
    (await wgW32.core.encodeTf72Gemm(enc32, { M: 16, N: 16, K: 16, A: mk(4096), B: mk(4096), C: mk(4096) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/tf72_ops:tf72_gemm");
    (await wgW32.core.encodeTf72PotrfSolve(enc32, { n: 14, A: mk(14 * 14 * 16), b: mk(14 * 16), L: mk(14 * 14 * 16), x: mk(14 * 16), status: mk(16) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/tf72_ops:tf72_potrf_solve");
    await expect(wgW32.core.encodeTf72PotrfSolve(enc32, { n: 33, A: mk(33 * 33 * 16), b: mk(33 * 16), L: mk(33 * 33 * 16), x: mk(33 * 16), status: mk(16) })).rejects.toThrow(RangeError);

    // 13. Bit-Exact Emulated IEEE-754 binary64 (soft_f64) & CUDA-style Ozaki DGEMM dispatch contracts
    (await wgW32.core.encodeF64Arith(enc32, { n: 128, op: "div", a: mk(1024), b: mk(1024), out: mk(1024) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:f64_arith_batch");
    (await wgW32.core.encodeCastF32ToF64(enc32, { n: 128, input: mk(512), output: mk(1024) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:f64_from_f32_batch");
    (await wgW32.core.encodeCastF64ToF32(enc32, { n: 128, input: mk(1024), output: mk(512) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:f64_to_f32_batch");
    (await wgW32.core.encodeF64DotPass1(enc32, { n: 512, a: mk(512 * 8), b: mk(512 * 8), partials: mk(64) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:f64_dot_pass1");
    (await wgW32.blas.encodeDgemm(enc32, { M: 16, N: 16, K: 16, A: mk(2048), B: mk(2048), C: mk(2048) })).destroy();
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:f64_gemm_exact");
    w32.dispatchedPipes.length = 0;
    (await wgW32.blas.encodeDgemmOzaki(enc32, { M: 64, N: 64, K: 64, A: mk(64 * 64 * 8), B: mk(64 * 64 * 8), C: mk(64 * 64 * 8), alpha: 1.5, beta: 0.5 })).destroy();
    expect(w32.dispatchedPipes[0]).toBe("wgnum:core/soft_f64_ops:ozaki_row_max_exp");
    expect(w32.dispatchedPipes[1]).toBe("wgnum:core/soft_f64_ops:ozaki_col_max_exp");
    expect(w32.dispatchedPipes.includes("wgnum:blas/sgemm_nn:main")).toBe(true);
    expect(w32.dispatchedPipes.filter((p) => p === "wgnum:core/soft_f64_ops:ozaki_accum_plane").length).toBe(7);
    expect(w32.dispatchedPipes.at(-1)).toBe("wgnum:core/soft_f64_ops:ozaki_finalize_c");
  });
});
