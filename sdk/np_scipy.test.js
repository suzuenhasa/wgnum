import { describe, test, expect } from "bun:test";
import { readFileSync } from "fs";
import { join } from "path";
import {
  createNp,
  WgArray,
  shapeSize,
  computeStrides,
  normalizeAxis,
  normalizeAxes,
  broadcastShapes,
  broadcastShapes3,
} from "./np.js";
import { createScipy } from "./scipy.js";

const SHADERS_DIR = join(import.meta.dir, "..", "shaders");
const loadShaderText = async (rel) => readFileSync(join(SHADERS_DIR, rel), "utf8");

if (typeof globalThis.GPUBufferUsage === "undefined") {
  globalThis.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
}
if (typeof globalThis.GPUMapMode === "undefined") {
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
}

function createMockGpuDevice({ hasF16 = true } = {}) {
  const dispatchedPipes = [];
  const createdBuffers = new Set();
  const destroyedBuffers = new Set();
  let submitCount = 0;

  const device = {
    features: new Set(hasF16 ? ["shader-f16", "timestamp-query"] : ["timestamp-query"]),
    limits: {
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createShaderModule({ label }) { return { label }; },
    createComputePipeline({ label }) {
      return { label, getBindGroupLayout: () => ({ label }) };
    },
    createBindGroup({ entries }) { return { entries }; },
    createBuffer({ size, usage, label }) {
      const data = new ArrayBuffer(size);
      const buf = {
        size, usage, label, _data: data, destroyed: false,
        mapAsync: async () => {},
        getMappedRange: () => data,
        unmap: () => {},
        destroy() {
          if (this.destroyed) return;
          this.destroyed = true;
          destroyedBuffers.add(this);
        },
      };
      createdBuffers.add(buf);
      return buf;
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          let curPipe = null;
          return {
            setPipeline(p) { curPipe = p; },
            setBindGroup() {},
            dispatchWorkgroups() { ops.push(curPipe?.label ?? "unknown"); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, size) {
          new Uint8Array(dst._data, dstOff, size).set(new Uint8Array(src._data, srcOff, size));
        },
        clearBuffer(dst, off = 0, size = dst.size - off) {
          new Uint8Array(dst._data, off, size).fill(0);
        },
        finish() { return { ops }; },
      };
    },
    queue: {
      writeBuffer(buf, off, data) {
        const src = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : new Uint8Array(data);
        new Uint8Array(buf._data, off, src.byteLength).set(src);
      },
      submit(cmdBufs) {
        submitCount++;
        for (const cb of cmdBufs) dispatchedPipes.push(...(cb.ops ?? []));
      },
      async onSubmittedWorkDone() {},
    },
  };
  return {
    device,
    dispatchedPipes,
    getSubmitCount: () => submitCount,
    resetCounters() { dispatchedPipes.length = 0; submitCount = 0; },
    getLiveBufferCount: () => createdBuffers.size - destroyedBuffers.size,
  };
}

describe("@suzuenhasa/wgnum/np & /scipy high-level API", () => {
  test("shape, strides, axis normalization, and 2-way/3-way NumPy broadcasting", () => {
    expect(shapeSize([2, 3, 4])).toBe(24);
    expect(computeStrides([2, 3, 4])).toEqual([12, 4, 1]);
    expect(normalizeAxis(-1, 3)).toBe(2);
    expect(normalizeAxes([-1, 0], 3)).toEqual([2, 0]);
    expect(() => normalizeAxis(3, 3)).toThrow(RangeError);
    expect(() => normalizeAxes([1, -2], 3)).toThrow(RangeError);

    const b1 = broadcastShapes([4, 1, 8], [1, 6, 8]);
    expect(b1.outShape).toEqual([4, 6, 8]);
    expect(b1.strA).toEqual([8, 0, 1]);
    expect(b1.strB).toEqual([0, 8, 1]);

    const b2 = broadcastShapes([3, 5], [5]);
    expect(b2.outShape).toEqual([3, 5]);
    expect(b2.strA).toEqual([5, 1]);
    expect(b2.strB).toEqual([0, 1]);

    const b3 = broadcastShapes3([1, 4], [3, 1], [1]);
    expect(b3.outShape).toEqual([3, 4]);
    expect(b3.strA).toEqual([0, 1]);
    expect(b3.strB).toEqual([1, 0]);
    expect(b3.strC).toEqual([0, 0]);

    expect(() => broadcastShapes([3, 4], [3, 5])).toThrow(RangeError);
  });

  test("WgArray ref-counted views, sync/async tidy(), keep(), and single-submit batching", async () => {
    const mock = createMockGpuDevice();
    const np = await createNp(mock.device, { loadShaderText });

    // 1. Sync tidy() with ref-counted reshape view & deferred destruction
    const out = np.tidy(() => {
      const a = np.linspace(0, 10, 16);
      const b = np.add(a, 2.5);
      const c = np.mul(b, b);
      const d = np.sin(c);
      const view = d.reshape([4, 4]); // shares d's GPUBuffer via refCount=2
      return view; // d is disposed on scope exit (refCount 2->1), view survives!
    });

    expect(out instanceof WgArray).toBe(true);
    expect(out.shape).toEqual([4, 4]);
    expect(out.disposed).toBe(false);
    // Nothing submitted yet — ALL ops batched!
    expect(mock.getSubmitCount()).toBe(0);
    expect(np.memory().numArrays).toBe(1);

    await np.flush();
    // Entire 4-stage pipeline flushed in ONE single queue.submit()!
    expect(mock.getSubmitCount()).toBe(1);
    expect(mock.dispatchedPipes).toContain("wgnum:core/array_ops:fill_f32");
    expect(mock.dispatchedPipes).toContain("wgnum:core/array_ops:binary_broadcast_f32");
    expect(mock.dispatchedPipes).toContain("wgnum:core/trig_exact_batch:trig_f32_sincos");

    out.dispose();
    await np.flush();
    expect(np.memory().numArrays).toBe(0);
    expect(np.memory().numBuffers).toBe(0);
    expect(mock.getLiveBufferCount()).toBe(0);

    // 2. Nested async tidy() + explicit keep()
    let keptRef = null;
    const res = await np.tidy(async () => {
      const x = np.ones([8]);
      const y = np.tidy(() => {
        const inner = np.mul(x, 3.0);
        keptRef = np.keep(np.add(inner, 1.0));
        return np.square(inner);
      });
      return { y, kept: keptRef };
    });
    expect(np.memory().numArrays).toBe(2);
    res.y.dispose();
    res.kept.dispose();
    await np.flush();
    expect(np.memory().numArrays).toBe(0);
    expect(mock.getLiveBufferCount()).toBe(0);
    np.dispose();
  });

  test("multi-precision matmul routing across f16, f32, df64, f64 (exact & Ozaki), tf72, c64", async () => {
    const mock = createMockGpuDevice({ hasF16: true });
    const np = await createNp(mock.device, { loadShaderText });

    const cases = [
      { dtype: "f32",  shape: [8, 8],   expectPipe: "wgnum:blas/sgemm_nn:main" },
      { dtype: "f16",  shape: [8, 8],   expectPipe: "wgnum:blas/hgemm_f16:hgemm_nn_f16" },
      { dtype: "df64", shape: [8, 8],   expectPipe: "wgnum:blas/df64_gemm:main" },
      { dtype: "f64",  shape: [8, 8],   expectPipe: "wgnum:core/soft_f64_ops:f64_gemm_exact" },
      { dtype: "f64",  shape: [16, 16], mode: "ozaki", expectPipe: "wgnum:core/soft_f64_ops:ozaki_accum_plane" },
      { dtype: "tf72", shape: [8, 8],   expectPipe: "wgnum:core/tf72_ops:tf72_gemm" },
      { dtype: "c64",  shape: [8, 8],   expectPipe: "wgnum:blas/blas_extended:cgemm_general" },
    ];

    for (const tc of cases) {
      mock.resetCounters();
      await np.tidy(async () => {
        const n = tc.shape[0] * tc.shape[1];
        const raw = tc.dtype === "c64" ? new Float32Array(2 * n).fill(1) : new Float64Array(n).fill(1);
        const A = np.array(raw, tc.shape, { dtype: tc.dtype });
        const B = np.array(raw, tc.shape, { dtype: tc.dtype });
        const C = np.matmul(A, B, { mode: tc.mode });
        expect(C.dtype).toBe(tc.dtype);
        expect(C.shape).toEqual(tc.shape);
        await np.flush();
      });
      expect(mock.dispatchedPipes).toContain(tc.expectPipe);
    }

    // Batched 3D matmul + einsum
    mock.resetCounters();
    await np.tidy(async () => {
      const A = np.ones([4, 8, 12]);
      const B = np.ones([4, 12, 6]);
      const C = np.matmul(A, B);
      expect(C.shape).toEqual([4, 8, 6]);
      const E = np.einsum("bij,bkj->bik", A, np.ones([4, 6, 12]));
      expect(E.shape).toEqual([4, 8, 6]);
      await np.flush();
    });
    expect(mock.dispatchedPipes).toContain("wgnum:tensor/batched_sgemm:main");
    expect(np.memory().numArrays).toBe(0);
    np.dispose();
  });

  test("camelCase & snake_case aliases + np.linalg / np.fft / np.random / scipy dispatch contracts", async () => {
    const mock = createMockGpuDevice();
    const np = await createNp(mock.device, { loadShaderText });
    const sp = await createScipy(np);

    // Alias parity checks
    expect(np.zeros_like).toBe(np.zerosLike);
    expect(np.ones_like).toBe(np.onesLike);
    expect(np.less_equal).toBe(np.lessEqual);
    expect(np.greater_equal).toBe(np.greaterEqual);
    expect(np.linalg.matrix_rank).toBe(np.linalg.matrixRank);
    expect(np.linalg.multi_dot).toBe(np.linalg.multiDot);
    expect(sp.linalg.cho_factor).toBe(sp.linalg.choFactor);
    expect(sp.linalg.cho_solve).toBe(sp.linalg.choSolve);
    expect(sp.linalg.lu_factor).toBe(sp.linalg.luFactor);
    expect(sp.linalg.lu_solve).toBe(sp.linalg.luSolve);
    expect(sp.linalg.solve_triangular).toBe(sp.linalg.solveTriangular);
    expect(sp.sparse.csr_matrix).toBe(sp.sparse.csrMatrix);
    expect(sp.sparse.linalg.spsolve_triangular).toBe(sp.sparse.linalg.spsolveTriangular);
    expect(sp.sparse.csgraph.breadth_first_order).toBe(sp.sparse.csgraph.breadthFirstOrder);
    expect(sp.sparse.csgraph.shortest_path).toBe(sp.sparse.csgraph.shortestPath);
    expect(sp.sparse.csgraph.connected_components).toBe(sp.sparse.csgraph.connectedComponents);
    expect(sp.spatial.point_in_polygon).toBe(sp.spatial.pointInPolygon);
    expect(sp.special.log_softmax).toBe(sp.special.logSoftmax);

    // Exercise np.fft (pow2 R2C/C2R + arbitrary-N Bluestein), np.random, sp.signal, sp.special, sp.stats, sp.linalg, sp.sparse, sp.spatial, sp.interpolate!
    mock.resetCounters();
    await np.tidy(async () => {
      const sig = np.linspace(0, 1, 128);
      const spec = np.fft.rfft(sig);
      expect(spec.shape).toEqual([65]);
      const rec = np.fft.irfft(spec);
      expect(rec.shape).toEqual([128]);

      const odd = np.linspace(0, 1, 37);
      const oddSpec = np.fft.fft(odd);
      expect(oddSpec.shape).toEqual([37]);

      const conv = sp.signal.fftconvolve(np.ones([20]), np.ones([11]), { mode: "same" });
      expect(conv.shape).toEqual([20]);
      const corr = sp.signal.correlate(np.ones([20]), np.ones([11]), { mode: "full" });
      expect(corr.shape).toEqual([30]);
      const { freqs, psd } = sp.signal.welch(np.ones([512]), { nperseg: 128 });
      expect(freqs.shape).toEqual([65]);
      expect(psd.shape).toEqual([65]);

      const z = np.linspace(-2, 2, 16);
      const cdf = sp.stats.norm.cdf(z);
      const pdf = sp.stats.norm.pdf(z);
      const sm = sp.special.softmax(z.reshape([4, 4]));
      const gl = sp.special.gammaln(np.add(np.abs(z), 1.0));
      expect(cdf.shape).toEqual([16]);
      expect(pdf.shape).toEqual([16]);
      expect(sm.shape).toEqual([4, 4]);
      expect(gl.shape).toEqual([16]);

      const sob = sp.stats.qmc.Sobol(8, { scramble: true });
      const qmcPts = sob.random(64);
      expect(qmcPts.shape).toEqual([64, 8]);

      const { U, P } = sp.linalg.polar(np.eye(3));
      expect(U.shape).toEqual([3, 3]);
      expect(P.shape).toEqual([3, 3]);

      const km = sp.spatial.distance.vincenty(np.array([[40.7, -74.0]]), np.array([[51.5, -0.1]]));
      expect(km.shape).toEqual([1]);

      const csr = sp.sparse.csr_matrix({
        rows: 3, cols: 3,
        rowPtr: new Uint32Array([0, 2, 4, 6]),
        colIdx: new Uint32Array([0, 1, 0, 1, 1, 2]),
        vals: new Float32Array([4, -1, -1, 4, -1, 4]),
      });
      const mv = csr.matvec(np.ones([3]));
      expect(mv.shape).toEqual([3]);
      const sell = await csr.to_sell32();
      const mv2 = sell.matvec(np.ones([3]));
      expect(mv2.shape).toEqual([3]);
      sell.dispose();
      csr.dispose();

      const spline = await sp.interpolate.CubicSpline([0, 1, 2, 3, 4], [0, 1, 4, 9, 16]);
      const yq = spline.evaluate([0.5, 1.5, 2.5, 3.5]);
      expect(yq.shape).toEqual([4]);
      spline.dispose();

      await np.flush();
    });

    expect(mock.dispatchedPipes).toContain("wgnum:fft/fft_1d_r2c_c2r:fft_r2c_1d");
    expect(mock.dispatchedPipes).toContain("wgnum:fft/fft_bluestein:bluestein_prep_a");
    expect(mock.dispatchedPipes).toContain("wgnum:rand/sobol32_qmc:main");
    expect(mock.dispatchedPipes).toContain("wgnum:solver/polar3x3_batched:main");
    expect(mock.dispatchedPipes).toContain("wgnum:spatial/spatial_extended:wgs84_vincenty_km");
    expect(mock.dispatchedPipes).toContain("wgnum:sparse/spmv_csr:spmv_csr_scalar");
    expect(mock.dispatchedPipes).toContain("wgnum:sparse/spmv_sell:main");
    expect(mock.dispatchedPipes).toContain("wgnum:sparse/gtsv_batched_64:main");
    expect(mock.dispatchedPipes).toContain("wgnum:core/array_ops:cubic_spline_eval");
    expect(np.memory().numArrays).toBe(0);

    // Verify scipy helper functions leak 0 intermediate arrays EVEN outside tidy()!
    const zSolo = np.linspace(-2, 2, 16);
    const pdfSolo = sp.stats.norm.pdf(zSolo);
    const cdfSolo = sp.stats.norm.cdf(zSolo);
    const { freqs: wF, psd: wP } = sp.signal.welch(np.ones([256]), { nperseg: 128 });
    // Only the explicit inputs/outputs we created should be live (Wait: np.ones([256]) was temp -> dispose it!)
    expect(np.memory().numArrays).toBe(6); // zSolo, pdfSolo, cdfSolo, ones(256), wF, wP
    pdfSolo.dispose(); cdfSolo.dispose(); wF.dispose(); wP.dispose(); zSolo.dispose();
    // Clean up the inline ones([256])
    np.dispose();
    sp.dispose();
    expect(mock.getLiveBufferCount()).toBe(0);
  });
});
