import { describe, test, expect } from "bun:test";
import { readFileSync } from "fs";
import { join } from "path";
import { createWgNum, createBufferPool, tlsfPoolBucket, scoreGpuAdapter, probeAvailableAdapters, requestOptimalDevice } from "./index.js";
import { createNp } from "./np.js";
import { createPd } from "./pd.js";

const SHADERS_DIR = join(import.meta.dir, "..", "shaders");
const loadShaderText = async (rel) => readFileSync(join(SHADERS_DIR, rel), "utf8");

if (typeof globalThis.GPUBufferUsage === "undefined") {
  globalThis.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
}
if (typeof globalThis.GPUMapMode === "undefined") {
  globalThis.GPUMapMode = { READ: 1, WRITE: 2 };
}

function createMockGpuDevice({ features = ["shader-f16", "subgroups", "timestamp-query"], maxWgStorage = 49152 } = {}) {
  const dispatchedPipes = [];
  const createdBuffers = new Set();
  const destroyedBuffers = new Set();
  let submitCount = 0;

  const device = {
    features: new Set(features),
    limits: {
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxComputeWorkgroupStorageSize: maxWgStorage,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    createShaderModule({ label }) { return { label }; },
    createComputePipeline({ label }) { return { label, getBindGroupLayout: () => ({ label }) }; },
    createBindGroup({ entries }) { return { entries }; },
    createBuffer({ size, usage, label }) {
      const data = new ArrayBuffer(size);
      const buf = {
        size, usage, label, _data: data,
        destroy() { destroyedBuffers.add(buf); },
        async mapAsync() {},
        getMappedRange() { return data; },
        unmap() {},
      };
      createdBuffers.add(buf);
      return buf;
    },
    createCommandEncoder() {
      const cmds = [];
      return {
        beginComputePass() {
          let curPipe = null;
          return {
            setPipeline(p) { curPipe = p; },
            setBindGroup() {},
            dispatchWorkgroups() { if (curPipe) dispatchedPipes.push(curPipe.label); },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, len) {
          cmds.push(() => {
            if (src._data && dst._data && len > 0) {
              new Uint8Array(dst._data, dstOff, len).set(new Uint8Array(src._data, srcOff, len));
            }
          });
        },
        clearBuffer(dst, off = 0, len = dst.size - off) {
          cmds.push(() => {
            if (dst._data && len > 0) new Uint8Array(dst._data, off, len).fill(0);
          });
        },
        finish() { return { _run: () => cmds.forEach((f) => f()) }; },
      };
    },
    queue: {
      writeBuffer(dst, dstOff, src) {
        const bytes = ArrayBuffer.isView(src)
          ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength)
          : new Uint8Array(src);
        new Uint8Array(dst._data, dstOff, bytes.byteLength).set(bytes);
      },
      submit(cbs) { submitCount++; for (const cb of cbs) cb?._run?.(); },
      async onSubmittedWorkDone() {},
    },
  };

  return {
    device,
    dispatchedPipes,
    getSubmitCount: () => submitCount,
    getLiveBufferCount: () => {
      let n = 0;
      for (const b of createdBuffers) if (!destroyedBuffers.has(b)) n++;
      return n;
    },
    resetCounters: () => { dispatchedPipes.length = 0; submitCount = 0; },
  };
}

describe("Core TLSF Pool, W8A8 INT8 Linear, Blocked f64 Solvers & @suzuenhasa/wgnum/pd", () => {
  test("Core createBufferPool + createWgNum({ maxPoolBytes }) recycles scratch across encoders with 0 leaks", async () => {
    expect(tlsfPoolBucket(100)).toBe(256);
    expect(tlsfPoolBucket(64 * 1024 * 1024 + 4096)).toBeLessThanOrEqual(72 * 1024 * 1024); // <= 12.5% padding!

    const mock = createMockGpuDevice();
    const wg = createWgNum(mock.device, { loadShaderText, maxPoolBytes: 64 * 1024 * 1024 });
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const A = mock.device.createBuffer({ size: 64 * 64 * 8, usage: SU });
    const B = mock.device.createBuffer({ size: 64 * 64 * 8, usage: SU });
    const C = mock.device.createBuffer({ size: 64 * 64 * 8, usage: SU });

    // First Ozaki call populates the core TLSF pool
    const enc1 = mock.device.createCommandEncoder();
    const h1 = await wg.blas.encodeDgemmOzaki(enc1, { M: 64, N: 64, K: 64, A, B, C });
    mock.device.queue.submit([enc1.finish()]);
    h1.destroy();
    const statsAfter1 = wg.poolStats();
    expect(statsAfter1.pooledBuffers).toBeGreaterThanOrEqual(5);

    // Second Ozaki call hits the pool with ZERO new storage misses!
    const hitsBefore = wg.poolStats().hits;
    const enc2 = mock.device.createCommandEncoder();
    const h2 = await wg.blas.encodeDgemmOzaki(enc2, { M: 64, N: 64, K: 64, A, B, C });
    mock.device.queue.submit([enc2.finish()]);
    h2.destroy();
    expect(wg.poolStats().hits).toBeGreaterThan(hitsBefore);

    A.destroy(); B.destroy(); C.destroy();
    wg.dispose();
    expect(mock.getLiveBufferCount()).toBe(0);
  });

  test("Unified encodeIgemm 3-tier routing (tensor-core-i8 -> dp4a -> portable) & W8A8 INT8 linear", async () => {
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

    // 1. Tensor Core I8 tier
    const mTc = createMockGpuDevice({ features: ["subgroups", "chromium-experimental-subgroup-matrix"], maxWgStorage: 49152 });
    const wgTc = createWgNum(mTc.device, {
      loadShaderText, maxPoolBytes: 16 * 1024 * 1024,
      adapterInfo: { subgroupMatrixConfigs: [{ componentType: "i8", resultComponentType: "i32", M: 16, N: 16, K: 32 }] },
    });
    const X = mTc.device.createBuffer({ size: 64 * 64 * 4, usage: SU });
    const Wq = mTc.device.createBuffer({ size: 16 * 64 * 4, usage: SU });
    const sc = mTc.device.createBuffer({ size: 64 * 4, usage: SU });
    const Y = mTc.device.createBuffer({ size: 64 * 64 * 4, usage: SU });
    const enc = mTc.device.createCommandEncoder();
    const h = await wgTc.dnn.encodeW8A8Linear(enc, { M: 64, N: 64, K: 64, X, Wq, colScales: sc, Y, act: "gelu" });
    mTc.device.queue.submit([enc.finish()]);
    h.destroy();
    expect(mTc.dispatchedPipes).toContain("wgnum:dnn/w8a8_linear:quantize_rowwise_f32_to_i8");
    expect(mTc.dispatchedPipes).toContain("wgnum:blas/tc_gemm_i8_subgroup_matrix:tc_gemm_i8_16x16x32");
    expect(mTc.dispatchedPipes).toContain("wgnum:dnn/w8a8_linear:dequant_i32_to_f32_bias_act");
    X.destroy(); Wq.destroy(); sc.destroy(); Y.destroy();
    wgTc.dispose();
    expect(mTc.getLiveBufferCount()).toBe(0);

    // 2. DP4A tier
    const mDp = createMockGpuDevice();
    const wgDp = createWgNum(mDp.device, { loadShaderText, hasDp4a: true });
    const bA = mDp.device.createBuffer({ size: 64 * 16 * 4, usage: SU });
    const bB = mDp.device.createBuffer({ size: 16 * 64 * 4, usage: SU });
    const bC = mDp.device.createBuffer({ size: 64 * 64 * 4, usage: SU });
    const eDp = mDp.device.createCommandEncoder();
    const hDp = await wgDp.blas.encodeIgemm(eDp, { M: 64, N: 64, K4: 16, A: bA, B: bB, C: bC });
    mDp.device.queue.submit([eDp.finish()]);
    hDp.destroy();
    expect(mDp.dispatchedPipes).toContain("wgnum:blas/igemm_dp4a:igemm_dp4a_nn");

    // 3. Portable zero-extension fallback tier (e.g. Apple Silicon / mobile without DP4A)
    mDp.resetCounters();
    const ePort = mDp.device.createCommandEncoder();
    const hPort = await wgDp.blas.encodeIgemm(ePort, { M: 64, N: 64, K4: 16, A: bA, B: bB, C: bC, backend: "portable" });
    mDp.device.queue.submit([ePort.finish()]);
    hPort.destroy();
    expect(mDp.dispatchedPipes).toContain("wgnum:dnn/w8a8_linear:igemm_portable_nn");
    bA.destroy(); bB.destroy(); bC.destroy();
    wgDp.dispose();
    expect(mDp.getLiveBufferCount()).toBe(0);
  });

  test("Blocked IEEE-754 f64 solvers (Cholesky, LU Solve, Inv, Det, QR) and f64 einsum dispatch & 0 leaks", async () => {
    const mock = createMockGpuDevice();
    const wg = createWgNum(mock.device, { loadShaderText, hasDp4a: true, maxPoolBytes: 32 * 1024 * 1024 });
    const np = await createNp(wg, { loadShaderText });

    await np.tidy(async () => {
      const A = np.eye(64, { dtype: "f64" });
      const b = np.array(new Float64Array(64).fill(1), [64], { dtype: "f64" });

      mock.resetCounters();
      const L = await np.linalg.cholesky(A);
      expect(L.dtype).toBe("f64");
      expect(L.shape).toEqual([64, 64]);
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dpotrf_diag_32");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dtrsm_rlt_panel");
      expect(mock.dispatchedPipes).toContain("wgnum:blas/igemm_dp4a:igemm_dp4a_nn"); // Ozaki Schur update!

      mock.resetCounters();
      const x = await np.linalg.solve(A, b);
      expect(x.dtype).toBe("f64");
      expect(x.shape).toEqual([64]);
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dgetrf_panel_32");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dlaswp_rhs");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dtrsm_solve_rhs");

      mock.resetCounters();
      const { Q, R } = await np.linalg.qr(A);
      expect(Q.dtype).toBe("f64");
      expect(R.dtype).toBe("f64");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dgeqrf_panel_32");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dqr_apply_tw");
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dqr_form_q");

      mock.resetCounters();
      const T1 = np.array(new Float64Array(2 * 8 * 8).fill(1), [2, 8, 8], { dtype: "f64" });
      const T2 = np.array(new Float64Array(2 * 8 * 8).fill(1), [2, 8, 8], { dtype: "f64" });
      const T3 = np.einsum("bij,bkj->bik", T1, T2);
      expect(T3.dtype).toBe("f64");
      expect(T3.shape).toEqual([2, 8, 8]);
      await np.flush();
      expect(mock.dispatchedPipes).toContain("wgnum:solver/solver_f64:dpermute_nd");
    });

    np.dispose();
    expect(mock.getLiveBufferCount()).toBe(0);
  });

  test("@suzuenhasa/wgnum/pd DataFrame, Series, readCsv, filter, sortValues, groupby, merge, rolling, corr & tidy()", async () => {
    const mock = createMockGpuDevice();
    const pd = await createPd(mock.device, { loadShaderText, maxPoolBytes: 16 * 1024 * 1024 });

    const csv = [
      "ticker,sector,price,volume",
      "AAPL,Tech,185.5,1000",
      "MSFT,Tech,420.0,800",
      "XOM,Energy,115.2,600",
      "NVDA,Tech,130.0,2500",
      "CVX,Energy,155.0,450",
    ].join("\n");

    await pd.tidy(async () => {
      const df = pd.readCsv(csv);
      expect(df.shape).toEqual([5, 4]);
      expect(df.dtypes).toEqual({ ticker: "string", sector: "string", price: "f32", volume: "f32" });

      // Vectorized assign + rolling + fillna
      const df2 = df.assign({
        notional: (d) => d.col("price").mul(d.col("volume")),
        ma3: (d) => d.col("price").rolling(3).mean(),
      }).fillna(0);
      expect(df2.columns).toContain("notional");
      expect(df2.columns).toContain("ma3");
      await pd.flush();
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:rolling_window_f32");
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:fillna_f32");

      // Predicate filter & mask logic
      mock.resetCounters();
      const mask = df.col("sector").eq("Tech").and(df.col("price").gt(120));
      const filtered = await df.filter(mask);
      expect(filtered.ncols).toBe(4);
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:compare_mask_u32");
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:compare_mask_f32");
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:mask_logic_u32");
      expect(mock.dispatchedPipes).toContain("wgnum:core/thrust_ops:compact_scatter_u32");

      // GPU radix sort_values (numeric descending + string lexicographic)
      mock.resetCounters();
      const sortedPrice = await df.sort_values("price", { ascending: false });
      expect(sortedPrice.shape).toEqual([5, 4]);
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:reverse_u32");
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:gather_f32_nullable");

      const sortedTicker = await df.sortValues("ticker");
      expect(sortedTicker.shape).toEqual([5, 4]);

      // GPU GroupBy + segmented agg (mock returns nGroups=0, so also test encodeGroupByAggF32 directly!)
      mock.resetCounters();
      const gb = await df.groupby("sector").agg({ price: ["mean", "max"], volume: "sum" });
      expect(gb.columns).toEqual(["sector", "price_mean", "price_max", "volume"]);
      expect(mock.dispatchedPipes).toContain("wgnum:core/thrust_ops:unique_mark_u32");
      const encGb = mock.device.createCommandEncoder();
      const hGb = await pd.wg.core.encodeGroupByAggF32(encGb, {
        nGroups: 2, totalRows: 5, op: "mean",
        segStarts: df.col("sector").buffer, sortedRowIdx: df.col("sector").buffer,
        values: df.col("price").buffer, output: df.col("price").buffer,
      });
      mock.device.queue.submit([encGb.finish()]);
      hGb.destroy();
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:groupby_agg_seg_f32");

      // GPU Sort-Merge Join (inner & left) + expand_join_pairs dispatch check
      const right = pd.DataFrame({ sector: ["Tech", "Energy", "Finance"], weight: [0.35, 0.15, 0.2] });
      mock.resetCounters();
      const joined = await df.merge(right, { on: "sector", how: "left" });
      expect(joined.columns).toEqual(["ticker", "sector", "price", "volume", "weight"]);
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:binary_search_join_bounds");
      const encEx = mock.device.createCommandEncoder();
      const hEx = await pd.wg.core.encodeExpandJoinPairs(encEx, {
        nLeft: 5, taggedFirst: df.col("sector").buffer, scanOffsets: df.col("sector").buffer,
        counts: df.col("sector").buffer, sortedRightRowIdx: df.col("sector").buffer,
        outLeftIdx: df.col("sector").buffer, outRightIdx: df.col("sector").buffer,
      });
      mock.device.queue.submit([encEx.finish()]);
      hEx.destroy();
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:expand_join_pairs");

      // GPU toMatrix + SGEMM Pearson correlation + concat
      mock.resetCounters();
      const corrDf = await df.corr(["price", "volume"]);
      expect(corrDf.columns).toEqual(["column", "price", "volume"]);
      expect(mock.dispatchedPipes).toContain("wgnum:core/dataframe_ops:pack_matrix_col_f32");

      const stacked = pd.concat([df, df]);
      expect(stacked.shape).toEqual([10, 4]);
    });

    // Verify tidy() freed every DataFrame & Series cleanly (0 live DataFrames, 0 leaks on dispose!)
    const mem = pd.memory();
    expect(mem.numDataFrames).toBe(0);
    expect(mem.numSeries).toBe(0);
    expect(mem.numArrays).toBe(0);
    pd.dispose();
    expect(mock.getLiveBufferCount()).toBe(0);
  });

  test("Dual-GPU probeAvailableAdapters() & scoreGpuAdapter() pick discrete/TC GPU over iGPU or llvmpipe", async () => {
    const mkFakeAdapter = (info, features = [], limits = {}) => ({
      info,
      features: new Set(features),
      limits: { maxBufferSize: 256 * 1024 * 1024, maxComputeWorkgroupStorageSize: 32768, ...limits },
      async requestDevice() { return createMockGpuDevice({ features }).device; },
    });
    const soft = mkFakeAdapter({ vendor: "mesa", architecture: "", description: "llvmpipe (LLVM 19)" });
    const igpu = mkFakeAdapter({ vendor: "intel", architecture: "gen-12lp", description: "Intel Iris Xe" }, ["shader-f16", "subgroups"]);
    const dgpu = mkFakeAdapter(
      { vendor: "nvidia", architecture: "turing", description: "NVIDIA GeForce RTX 2070", subgroupMatrixConfigs: [{ componentType: "i8", resultComponentType: "i32", M: 16, N: 16, K: 32 }] },
      ["subgroups", "chromium-experimental-subgroup-matrix"],
      { maxBufferSize: 4 * 1024 * 1024 * 1024, maxComputeWorkgroupStorageSize: 49152 },
    );

    expect(scoreGpuAdapter(dgpu)).toBeGreaterThan(scoreGpuAdapter(igpu));
    expect(scoreGpuAdapter(igpu)).toBeGreaterThan(scoreGpuAdapter(soft));

    // Simulate quirky dual-GPU browser where high-performance returns software/iGPU and low-power returns dGPU
    const origNav = globalThis.navigator;
    try {
      Object.defineProperty(globalThis, "navigator", {
        configurable: true,
        value: {
          userAgent: "Mozilla/5.0 (X11; Linux x86_64) Vivaldi/7.0",
          gpu: {
            async requestAdapter({ powerPreference } = {}) {
              return powerPreference === "low-power" ? dgpu : igpu;
            },
          },
        },
      });
      const probed = await probeAvailableAdapters();
      expect(probed.length).toBe(2);
      expect(probed[0].adapter).toBe(dgpu);
      expect(probed[0].hasSubgroupMatrixI8).toBe(true);
      expect(probed[0].diagnosticHint).toContain("2 GPUs exposed live");

      const res = await requestOptimalDevice();
      expect(res.adapter).toBe(dgpu);
      expect(res.availableAdapters.length).toBe(2);
    } finally {
      Object.defineProperty(globalThis, "navigator", { configurable: true, value: origNav });
    }
  });
});
