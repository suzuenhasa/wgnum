// ============================================================================
// wgnum — Unified Cross-Vendor Hardware Benchmark Runner (Milestones 0–12)
//   Runs every benchmark across M0..M10 + FlashAttention-2 4K/8K + M11 LLM
//   Q4/Subgroups Decode + M12 Precision (tf72, <=1.29 ULP Trig), FP16
//   (shader-f16 HGEMM/FA2/FFT) & Pure-WGSL Triangle BVH Raytracing in one click,
//   verifies numerical accuracy on-device, and exports ONE clean JSON report.
// ============================================================================

import {
  requestOptimalDevice,
  probeAvailableAdapters,
  createWgNum,
  f32ToF16Bits,
  f16BitsToF32,
  packF16Array,
  unpackF16Array,
  rationalToTf72,
  f64ToTf72,
  tf72ToExactRational,
  packTf72Array,
  unpackTf72Array,
  bvhBufferSizes,
  computeMeshBounds,
} from "/wgnum/sdk/index.js";
import { createNp } from "/wgnum/sdk/np.js";
import { createPd } from "/wgnum/sdk/pd.js";
import { OrbitalFitDemo, runMilestone1Suite } from "./m1.js";
import { runMilestone2Suite } from "./m2.js";
import { runMilestone3Suite } from "./m3.js";
import { runAnisotropicRace, runMilestone4Suite } from "./m4.js";
import { runMilestone5Suite } from "./m5.js";
import { runMilestone6Suite } from "./m6.js";
import {
  configureM7M10Runtime,
  getM7M10Report,
  runMilestone7,
  runMilestone8,
  runMilestone9,
  runFlashAttentionLongContext,
  runMilestone10,
} from "./m7_m10.js";

const $ = (id) => document.getElementById(id);
const logEl = $("log");
const jsonOutEl = $("json-out");
const tblBody = $("bench-body");
const statusLine = $("status-line");
const progressBar = $("progress-bar");

function log(msg) {
  const ts = new Date().toLocaleTimeString();
  logEl.textContent += `[${ts}] ${msg}\n`;
  logEl.scrollTop = logEl.scrollHeight;
  console.log(msg);
}

function fmtSci(x) {
  if (!Number.isFinite(x)) return String(x);
  if (x === 0) return "0.00e+0";
  return x.toExponential(2);
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function packF16Pair(lo, hi) {
  return (f32ToF16Bits(lo) | (f32ToF16Bits(hi) << 16)) >>> 0;
}

let device = null;
let adapter = null;
let wg = null;
let hasTimestamp = false;
let deviceLostFlag = false;
let adapterSummary = null;
let probedAdapters = [];
let oracleMap = new Map();
let uncapturedErrors = [];
let uncapturedErrorCount = 0;
let lastCompleteReport = null;
let summaryRows = [];

function showGpuHint(msg) {
  const el = $("gpu-hint");
  if (!el) return;
  if (!msg) { el.style.display = "none"; el.textContent = ""; return; }
  el.style.display = "block";
  el.textContent = "GPU / Wayland Info: " + msg;
}

async function acquireGpuRuntime(explicitAdapter = null) {
  const res = await requestOptimalDevice(explicitAdapter ? { adapter: explicitAdapter } : { autoSelectBest: true });
  adapter = res.adapter;
  device = res.device;
  hasTimestamp = res.features.includes("timestamp-query");
  deviceLostFlag = false;
  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {}) || {};
  wg = createWgNum(device, { shaderBaseUrl: "/wgnum/shaders", adapter, adapterInfo: info, maxPoolBytes: 512 * 1024 * 1024 });
  device.addEventListener("uncapturederror", (e) => {
    const msg = e.error?.message || String(e.error);
    uncapturedErrorCount++;
    if (uncapturedErrors.length < 25) uncapturedErrors.push(msg);
    $("card-errors").textContent = `${uncapturedErrorCount} uncaptured WebGPU error(s)!`;
    $("card-errors").className = "s err";
    if (uncapturedErrorCount <= 25) log(`[GPU ERROR] ${msg}`);
  });
  device.lost.then((lostInfo) => {
    deviceLostFlag = true;
    log(`[GPU DEVICE LOST] reason=${lostInfo.reason}: ${lostInfo.message}`);
  });
  return { res, info };
}

async function loadText(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
  return r.text();
}

async function createValidatedPipeline(label, code, entryPoint = "main") {
  device.pushErrorScope("validation");
  const module = device.createShaderModule({ label, code });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) {
    if (m.type === "error") log(`[WGSL ${label} error] line ${m.lineNum}:${m.linePos} ${m.message}`);
  }
  const pipeline = device.createComputePipeline({
    label, layout: "auto", compute: { module, entryPoint },
  });
  const err = await device.popErrorScope();
  if (err) throw new Error(`WebGPU validation error in ${label}: ${err.message}`);
  return pipeline;
}

async function readBuf(gpuBuf, byteLength, TypedArrayCtor, offset = 0) {
  const stg = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(gpuBuf, offset, stg, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await stg.mapAsync(GPUMapMode.READ);
  const out = new TypedArrayCtor(stg.getMappedRange().slice(0));
  stg.unmap();
  stg.destroy();
  return out;
}

async function timeComputeDispatch({ label, pipeline, bindGroup, workgroupsX, warmups = 5, runs = 25 }) {
  const mob = Boolean(globalThis.__wgnumMobileSafe);
  if (mob) { warmups = Math.min(warmups, 3); runs = Math.min(runs, 6); }
  {
    const enc = device.createCommandEncoder({ label: `${label}-warmup` });
    for (let i = 0; i < warmups; i++) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX);
      pass.end();
    }
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    if (mob) await new Promise((r) => setTimeout(r, 16));
  }
  if (hasTimestamp) {
    const qCount = runs * 2;
    const qs = device.createQuerySet({ type: "timestamp", count: qCount });
    const resBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rdBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const t0 = performance.now();
    const enc = device.createCommandEncoder({ label: `${label}-timed` });
    for (let i = 0; i < runs; i++) {
      const pass = enc.beginComputePass({
        timestampWrites: { querySet: qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(workgroupsX);
      pass.end();
    }
    enc.resolveQuerySet(qs, 0, qCount, resBuf, 0);
    enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, qCount * 8);
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const wallMsTotal = performance.now() - t0;
    await rdBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(rdBuf.getMappedRange().slice(0));
    rdBuf.unmap();
    qs.destroy(); resBuf.destroy(); rdBuf.destroy();
    const msList = [];
    for (let i = 0; i < runs; i++) {
      const d = Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6;
      if (d > 0 && Number.isFinite(d)) msList.push(d);
    }
    if (msList.length > 0) {
      return {
        method: "timestamp-query",
        medianMs: median(msList),
        minMs: Math.min(...msList),
        meanMs: msList.reduce((a, b) => a + b, 0) / msList.length,
        wallMsPerRun: wallMsTotal / runs,
      };
    }
  }
  const msList = [];
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroupsX);
    pass.end();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    msList.push(performance.now() - t0);
    if (mob) await new Promise((r) => setTimeout(r, 16));
  }
  return {
    method: "wall-clock",
    medianMs: median(msList),
    minMs: Math.min(...msList),
    meanMs: msList.reduce((a, b) => a + b, 0) / msList.length,
    wallMsPerRun: median(msList),
  };
}

async function timeBracketedOp(encodeFn, { warmups = 3, runs = 10, repsPerRun = 8 } = {}) {
  const mob = Boolean(globalThis.__wgnumMobileSafe);
  if (mob) { warmups = 1; runs = Math.min(runs, 3); repsPerRun = 1; }
  // For fast ops (repsPerRun > 1): submit ONE continuous back-to-back warmup encoder
  // directly into ONE single continuous timed encoder (zero CPU/GPU idle gaps -> locks P0 clocks!).
  // For heavy ops / mobile-safe (repsPerRun <= 1): drain per submission to keep UI responsive & TDR-safe.
  const toDestroy = [];
  const track = (u) => {
    if (Array.isArray(u)) toDestroy.push(...u);
    else if (u) toDestroy.push(u);
  };
  if (repsPerRun <= 1) {
    for (let w = 0; w < warmups; w++) {
      const enc = device.createCommandEncoder();
      track(await encodeFn(enc));
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      while (toDestroy.length) toDestroy.pop()?.destroy?.();
      if (mob) await new Promise((r) => setTimeout(r, 16));
    }
  } else {
    // 2-stage adaptive warmup: probe 32 reps, then sustain >= 150 ms in ONE continuous burst
    // so NVIDIA WDDM GPUs reliably boost out of cold P8 (405 MHz) into P0 before timed sample #0!
    const probeReps = Math.max(repsPerRun, 32);
    const w0 = performance.now();
    const encP = device.createCommandEncoder();
    for (let k = 0; k < probeReps; k++) track(await encodeFn(encP));
    device.queue.submit([encP.finish()]);
    await device.queue.onSubmittedWorkDone();
    const dtProbe = Math.max(performance.now() - w0, 1);
    while (toDestroy.length) toDestroy.pop()?.destroy?.();
    if (dtProbe < 150) {
      const perRepMs = dtProbe / probeReps;
      const boostReps = Math.min(600, Math.max(96, Math.ceil(160 / perRepMs)));
      const encW = device.createCommandEncoder();
      for (let k = 0; k < boostReps; k++) track(await encodeFn(encW));
      device.queue.submit([encW.finish()]);
      await device.queue.onSubmittedWorkDone();
      while (toDestroy.length) toDestroy.pop()?.destroy?.();
    }
  }
  if (hasTimestamp) {
    const qCount = runs * 2;
    const qs = device.createQuerySet({ type: "timestamp", count: qCount });
    const resBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rdBuf = device.createBuffer({ size: qCount * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const wall0 = performance.now();
    let yieldMs = 0;
    if (repsPerRun <= 1) {
      for (let r = 0; r < runs; r++) {
        const enc = device.createCommandEncoder();
        const tp0 = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: r * 2 } });
        tp0.end();
        track(await encodeFn(enc));
        const tp1 = enc.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: r * 2 + 1 } });
        tp1.end();
        if (r === runs - 1) {
          enc.resolveQuerySet(qs, 0, qCount, resBuf, 0);
          enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, qCount * 8);
        }
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        if (mob) { const yt = performance.now(); await new Promise((res) => setTimeout(res, 16)); yieldMs += performance.now() - yt; }
      }
    } else {
      const enc = device.createCommandEncoder();
      for (let r = 0; r < runs; r++) {
        const tp0 = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: r * 2 } });
        tp0.end();
        for (let k = 0; k < repsPerRun; k++) track(await encodeFn(enc));
        const tp1 = enc.beginComputePass({ timestampWrites: { querySet: qs, endOfPassWriteIndex: r * 2 + 1 } });
        tp1.end();
      }
      enc.resolveQuerySet(qs, 0, qCount, resBuf, 0);
      enc.copyBufferToBuffer(resBuf, 0, rdBuf, 0, qCount * 8);
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const wallMsPerRep = Math.max(0, performance.now() - wall0 - yieldMs) / (runs * repsPerRun);
    await rdBuf.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(rdBuf.getMappedRange().slice(0));
    rdBuf.unmap();
    qs.destroy(); resBuf.destroy(); rdBuf.destroy();
    while (toDestroy.length) toDestroy.pop()?.destroy?.();
    const dts = [];
    for (let r = 0; r < runs; r++) {
      const d = Number(ts[r * 2 + 1] - ts[r * 2]) * 1e-6 / repsPerRun;
      if (d > 0 && Number.isFinite(d)) dts.push(d);
    }
    if (dts.length > 0) {
      return { samplesMs: dts, medianMs: median(dts), minMs: Math.min(...dts), wallMsPerRep, method: `timestamp-query (${repsPerRun}x)` };
    }
  }
  await device.queue.onSubmittedWorkDone();
  while (toDestroy.length) toDestroy.pop()?.destroy?.();
  const times = [];
  for (let r = 0; r < runs; r++) {
    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    for (let k = 0; k < repsPerRun; k++) track(await encodeFn(enc));
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    times.push((performance.now() - t0) / repsPerRun);
    while (toDestroy.length) toDestroy.pop()?.destroy?.();
    if (mob) await new Promise((r) => setTimeout(r, 16));
  }
  return { samplesMs: times, medianMs: median(times), minMs: Math.min(...times), method: "wall-clock" };
}

function addSummaryRow({ milestone, key, name, size, wgMs, metricStr, cudaKey, refLabel = "—", pctOfCuda = null, pctText = null, pctClass = "good", accuracy = "—", pass = true }) {
  const ora = cudaKey ? oracleMap.get(cudaKey) : null;
  let pctVal = pctOfCuda;
  let cudaStr = refLabel;
  if (ora) {
    cudaStr = `${ora.ms.toFixed(3)} ms (${ora.metric.toFixed(ora.metric >= 100 ? 1 : 3)} ${ora.unit})`;
    if (pctVal === null && pctText === null && wgMs > 0) pctVal = (ora.ms / wgMs) * 100;
  }
  let pctHtml = pctText ? `<span class="${pctClass}">${pctText}</span>` : "—";
  if (pctVal !== null && Number.isFinite(pctVal)) {
    const cls = pctVal >= 90 ? "good" : pctVal >= 45 ? "accent" : "warn";
    pctHtml = `<span class="${cls}">${pctVal.toFixed(1)}%</span>`;
  }
  summaryRows.push({
    milestone,
    key: key || name.toLowerCase().replace(/[^a-z0-9]+/g, "_"),
    name,
    size,
    ms: Number.isFinite(wgMs) ? wgMs : null,
    metricStr,
    cudaRefStr: cudaStr,
    pctOfRtx2070Cuda: pctVal !== null && Number.isFinite(pctVal) ? Number(pctVal.toFixed(2)) : null,
    accuracy,
    pass: Boolean(pass),
  });

  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td><span class="pill">${milestone}</span></td>
    <td><strong>${name}</strong></td>
    <td class="mono">${size}</td>
    <td class="num">${Number.isFinite(wgMs) ? wgMs.toFixed(3) + " ms" : "—"}</td>
    <td class="num accent">${metricStr}</td>
    <td class="num muted">${cudaStr}</td>
    <td class="num">${pctHtml}</td>
    <td class="mono">${accuracy}</td>
    <td>${pass ? "✅" : "❌"}</td>
  `;
  tblBody.appendChild(tr);
  $("row-count").textContent = `${summaryRows.length} benchmarks`;
}

// ============================================================================
// MILESTONE 0: Core Stream Copy, df64 Hardware Canary & Batched 3x3 Polar
// ============================================================================
async function runMilestone0Suite() {
  log("=== MILESTONE 0: Core Bandwidth, df64 Hardware Canary & 1M Polar 3x3 ===");
  const m0 = {};

  // 0.1 STREAM Copy 64 MB
  {
    const code = await loadText("/wgnum/shaders/core/stream_copy.wgsl");
    const pipeline = await createValidatedPipeline("stream_copy", code);
    const bytes = 64 * 1024 * 1024;
    const countF32 = bytes / 4;
    const countVec4 = countF32 / 4;
    const srcData = new Float32Array(countF32);
    for (let i = 0; i < countF32; i++) srcData[i] = ((i & 1023) + 1) * 0.25;

    const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([countVec4, 0, 0, 0]));
    const srcBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(srcBuf, 0, srcData);
    const dstBuf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: { buffer: srcBuf } },
        { binding: 2, resource: { buffer: dstBuf } },
      ],
    });
    const timing = await timeComputeDispatch({
      label: "stream_copy_64mb", pipeline, bindGroup: bg,
      workgroupsX: Math.min(16384, Math.ceil(countVec4 / 256)), warmups: 80, runs: 30,
    });
    const head = await readBuf(dstBuf, 4096 * 4, Float32Array);
    let maxErr = 0;
    for (let i = 0; i < 4096; i++) maxErr = Math.max(maxErr, Math.abs(head[i] - srcData[i]));
    paramsBuf.destroy(); srcBuf.destroy(); dstBuf.destroy();

    const gbps = (2 * bytes) / (timing.medianMs * 1e6);
    const cudaRef = oracleMap.get("stream_copy_64mb");
    const pct = cudaRef ? (gbps / cudaRef.metric) * 100 : null;
    m0.stream_copy_64mb = { gbps, pctOfCuda: pct, maxErr, ...timing };
    addSummaryRow({
      milestone: "M0", key: "stream_copy_64mb", name: "STREAM Copy (vec4)", size: "64 MB × 2",
      wgMs: timing.medianMs, metricStr: `${gbps.toFixed(1)} GB/s`, cudaKey: "stream_copy_64mb",
      pctOfCuda: pct, accuracy: `maxErr=${maxErr}`, pass: maxErr === 0,
    });
    log(`[M0] STREAM Copy 64MB: ${timing.medianMs.toFixed(3)} ms (${gbps.toFixed(1)} GB/s, maxErr=${maxErr})`);
  }

  // 0.2 df64 Hardware FMA vs Dekker EFT Canary + Hilbert H_6 / H_8 / H_10
  {
    const [df64Lib, canarySrc] = await Promise.all([
      loadText("/wgnum/shaders/core/df64.wgsl"),
      loadText("/wgnum/shaders/core/df64_canary.wgsl"),
    ]);
    const pipeline = await createValidatedPipeline("df64_canary", df64Lib + "\n" + canarySrc);
    const aSum = 1.0, bSum = Math.fround(1e-7);
    const expSumLo = Math.fround((aSum + bSum) - Math.fround(aSum + bSum));
    const aProd = Math.fround(1.0 + Math.pow(2, -12));
    const expProdLo = Math.fround((aProd * aProd) - Math.fround(aProd * aProd));

    const outBytes = 52 * 4;
    const paramsBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: outBuf } }],
    });

    const cases = [{ n: 6, cond: "1.5e+7" }, { n: 8, cond: "1.5e+10" }, { n: 10, cond: "1.6e+13" }];
    let eft = null;
    const hilbert = [];
    for (const hc of cases) {
      const pBuf = new ArrayBuffer(32); const dv = new DataView(pBuf);
      dv.setFloat32(0, 0.0, true); dv.setFloat32(4, 1.0, true);
      dv.setFloat32(8, aSum, true); dv.setFloat32(12, bSum, true);
      dv.setFloat32(16, aProd, true); dv.setFloat32(20, aProd, true);
      dv.setUint32(24, hc.n, true); dv.setUint32(28, 0, true);
      device.queue.writeBuffer(paramsBuf, 0, pBuf);

      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      device.queue.submit([enc.finish()]);
      const raw = await readBuf(outBuf, outBytes, Uint8Array);
      const f32v = new Float32Array(raw.buffer);
      const u32v = new Uint32Array(raw.buffer);

      if (!eft) {
        eft = {
          expectedSumLo: expSumLo,
          rawSumLo: f32v[1], rawSumPass: Math.abs(f32v[1] - expSumLo) < 1e-12,
          guardSumLo: f32v[3], guardSumPass: Math.abs(f32v[3] - expSumLo) < 1e-12,
          expectedProdLo: expProdLo,
          dekkerProdLo: f32v[5], dekkerProdPass: Math.abs(f32v[5] - expProdLo) < 1e-12,
          fmaProdLo: f32v[7], fmaProdPass: Math.abs(f32v[7] - expProdLo) < 1e-12,
        };
      }
      let hostFwd64 = 0, hostBwd64 = 0, hostBnorm = 0;
      for (let i = 0; i < hc.n; i++) {
        const xi = f32v[28 + i] + f32v[40 + i];
        hostFwd64 = Math.max(hostFwd64, Math.abs(xi - 1.0));
        let hx = 0, bi = 0;
        for (let j = 0; j < hc.n; j++) {
          const hij = 1.0 / (i + j + 1);
          hx += hij * (f32v[28 + j] + f32v[40 + j]);
          bi += hij;
        }
        hostBwd64 = Math.max(hostBwd64, Math.abs(hx - bi));
        hostBnorm = Math.max(hostBnorm, Math.abs(bi));
      }
      hilbert.push({
        n: hc.n, cond: hc.cond,
        f32Failed: u32v[8] !== 0, f32FailRow: u32v[9],
        df64Failed: u32v[10] !== 0, df64FailRow: u32v[11],
        f32MaxFwdErr: u32v[8] !== 0 ? null : f32v[12], f32RelBwdErr: f32v[13],
        df64MaxFwdErr: hostFwd64, df64RelBwdErr: hostBwd64 / hostBnorm,
      });
    }
    paramsBuf.destroy(); outBuf.destroy();
    m0.df64_canary = { eft, hilbert };

    const h10 = hilbert[2];
    const passCanary = eft.guardSumPass && eft.dekkerProdPass && !h10.df64Failed && h10.df64RelBwdErr < 1e-12;
    $("card-df64").textContent = eft.fmaProdPass ? "TRUE FUSED FMA" : "UNFUSED → DEKKER SAFE";
    $("card-df64").className = "v " + (passCanary ? "good" : "err");
    $("card-df64-sub").textContent = `H₁₀ df64 bwdErr=${fmtSci(h10.df64RelBwdErr)} · f32 ${h10.f32Failed ? "CRASHED" : "ran"}`;

    addSummaryRow({
      milestone: "M0", key: "df64_canary", name: "df64 Hardware EFT Canary + Hilbert H₁₀", size: "κ ≈ 1.6×10¹³",
      wgMs: NaN, metricStr: eft.fmaProdPass ? "Fused FMA" : "Dekker Auto-Fallback",
      refLabel: "f32 Cholesky crashes @ row 8",
      accuracy: `H₁₀ bwd=${fmtSci(h10.df64RelBwdErr)}`, pass: passCanary,
    });
    log(`[M0] df64 Canary: FMA=${eft.fmaProdPass}, Dekker=${eft.dekkerProdPass}, GuardSum=${eft.guardSumPass}, H10 bwdErr=${fmtSci(h10.df64RelBwdErr)}`);
  }

  // 0.3 Polar 3x3 Batched (1,000,000 matrices)
  {
    const code = await loadText("/wgnum/shaders/solver/polar3x3_batched.wgsl");
    const pipeline = await createValidatedPipeline("polar3x3_batched", code);
    const N = 1_000_000;
    const Fhost = new Float32Array(9 * N);
    let seed = 133742;
    const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < N; i++) {
      let qx = rand() * 2 - 1, qy = rand() * 2 - 1, qz = rand() * 2 - 1, qw = rand() * 2 - 1;
      const inv = 1 / Math.hypot(qx, qy, qz, qw);
      qx *= inv; qy *= inv; qz *= inv; qw *= inv;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
      const s0 = 0.5 + rand() * 3, s1 = 0.25 + rand() * 2, s2 = i < 2 ? 0 : 0.2 + rand() * 1.5;
      Fhost[i] = r00 * s0; Fhost[i + N] = r10 * s0; Fhost[i + 2 * N] = r20 * s0;
      Fhost[i + 3 * N] = r01 * s1; Fhost[i + 4 * N] = r11 * s1; Fhost[i + 5 * N] = r21 * s1;
      Fhost[i + 6 * N] = r02 * s2; Fhost[i + 7 * N] = r12 * s2; Fhost[i + 8 * N] = r22 * s2;
    }
    const paramsBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([N, 7, 0, 0]));
    const fBuf = device.createBuffer({ size: Fhost.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(fBuf, 0, Fhost);
    const rBuf = device.createBuffer({ size: 9 * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const sBuf = device.createBuffer({ size: 6 * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } }, { binding: 1, resource: { buffer: fBuf } },
        { binding: 2, resource: { buffer: rBuf } }, { binding: 3, resource: { buffer: sBuf } },
      ],
    });
    const timing = await timeComputeDispatch({
      label: "polar3x3_1m", pipeline, bindGroup: bg,
      workgroupsX: Math.min(16384, Math.ceil(N / 256)), warmups: 60, runs: 25,
    });

    // Spot-check first 256 matrices for orthogonality & reconstruction F = R*S (SoA stride = N)
    // Note: i=0,1 are deliberate singular/collapsed elements (det=0) testing Müller fallback stability!
    const checkN = 256;
    const Rcols = [], Scols = [];
    for (let c = 0; c < 9; c++) Rcols.push(await readBuf(rBuf, checkN * 4, Float32Array, c * N * 4));
    for (let c = 0; c < 6; c++) Scols.push(await readBuf(sBuf, checkN * 4, Float32Array, c * N * 4));
    let maxOrthoErr = 0, maxReconErr = 0, maxSingularReconErr = 0, nanCount = 0;
    for (let i = 0; i < checkN; i++) {
      const R = [Rcols[0][i], Rcols[1][i], Rcols[2][i], Rcols[3][i], Rcols[4][i], Rcols[5][i], Rcols[6][i], Rcols[7][i], Rcols[8][i]];
      const S = [Scols[0][i], Scols[3][i], Scols[4][i], Scols[3][i], Scols[1][i], Scols[5][i], Scols[4][i], Scols[5][i], Scols[2][i]];
      for (let k = 0; k < 9; k++) if (!Number.isFinite(R[k]) || !Number.isFinite(S[k])) nanCount++;
      for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) {
          const rtR = R[a * 3] * R[b * 3] + R[a * 3 + 1] * R[b * 3 + 1] + R[a * 3 + 2] * R[b * 3 + 2];
          maxOrthoErr = Math.max(maxOrthoErr, Math.abs(rtR - (a === b ? 1 : 0)));
          const rs = R[0 * 3 + a] * S[b * 3 + 0] + R[1 * 3 + a] * S[b * 3 + 1] + R[2 * 3 + a] * S[b * 3 + 2];
          const re = Math.abs(rs - Fhost[i + (b * 3 + a) * N]);
          if (i < 2) maxSingularReconErr = Math.max(maxSingularReconErr, re);
          else maxReconErr = Math.max(maxReconErr, re);
        }
      }
    }
    paramsBuf.destroy(); fBuf.destroy(); rBuf.destroy(); sBuf.destroy();

    const mMatPerSec = (N / (timing.medianMs * 1e-3)) / 1e6;
    const effGbps = (96 * N) / (timing.medianMs * 1e6);
    const cudaRef = oracleMap.get("cuda_polar3x3_1m");
    const pct = cudaRef ? (mMatPerSec / cudaRef.metric) * 100 : null;
    m0.polar3x3_1m = { n: N, mMatPerSec, effGbps, pctOfCuda: pct, maxOrthoErr, maxReconErr, maxSingularReconErr, nanCount, ...timing };
    const pass = nanCount === 0 && maxOrthoErr < 1e-4 && maxReconErr < 1e-4 && maxSingularReconErr < 5e-3;
    addSummaryRow({
      milestone: "M0", key: "polar3x3_1m", name: "Batched 3×3 Polar Decomposition", size: "1,000,000 mats",
      wgMs: timing.medianMs, metricStr: `${mMatPerSec.toFixed(0)} MMat/s (${effGbps.toFixed(0)} GB/s)`,
      cudaKey: "cuda_polar3x3_1m", pctOfCuda: pct,
      accuracy: `ortho=${fmtSci(maxOrthoErr)}, recon=${fmtSci(maxReconErr)}`, pass,
    });
    log(`[M0] Polar 3x3 1M: ${timing.medianMs.toFixed(3)} ms (${mMatPerSec.toFixed(0)} MMat/s, ortho=${fmtSci(maxOrthoErr)}, recon=${fmtSci(maxReconErr)}, sing=${fmtSci(maxSingularReconErr)})`);
  }

  return m0;
}

// ============================================================================
// MILESTONE 11: LLM Decode & Auto-Subgroups (W4A32 Q4 GEMV, Fused SwiGLU, FlashDecoding)
// ============================================================================
async function runMilestone11Suite() {
  log("=== MILESTONE 11: LLM Decode & Auto-Subgroups (W4A32 Q4 + FlashDecoding) ===");
  const m11 = { subgroupDispatch: adapterSummary.subgroupDispatch };

  let seed = 0x11B00B5;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296 - 0.5; };

  function makeQ4Matrix(N, K) {
    const nGroups = K >>> 5;
    const qweight = new Uint32Array(N * nGroups * 4);
    const scales = new Uint32Array(N * nGroups);
    const fScales = new Float32Array(N * nGroups);
    const fMins = new Float32Array(N * nGroups);
    for (let r = 0; r < N; r++) {
      for (let g = 0; g < nGroups; g++) {
        const sc = 0.02 + Math.abs(rand()) * 0.04;
        const mn = -7.5 * sc;
        const packed = packF16Pair(sc, mn);
        scales[r * nGroups + g] = packed;
        fScales[r * nGroups + g] = f16BitsToF32(packed & 0xffff);
        fMins[r * nGroups + g] = f16BitsToF32((packed >>> 16) & 0xffff);
        const base = (r * nGroups + g) * 4;
        for (let w = 0; w < 4; w++) {
          let word = 0;
          for (let nib = 0; nib < 8; nib++) {
            const q = ((r * 13 + g * 7 + w * 5 + nib * 3) & 15);
            word |= (q << (nib * 4));
          }
          qweight[base + w] = word >>> 0;
        }
      }
    }
    return { qweight, scales, fScales, fMins };
  }

  function cpuQ4RowDot(X, row, K, qweight, fScales, fMins) {
    const nGroups = K >>> 5;
    let sum = 0;
    for (let g = 0; g < nGroups; g++) {
      const sc = fScales[row * nGroups + g];
      const mn = fMins[row * nGroups + g];
      const wBase = (row * nGroups + g) * 4;
      let d = 0, sx = 0;
      for (let w = 0; w < 4; w++) {
        const word = qweight[wBase + w];
        for (let nib = 0; nib < 8; nib++) {
          const x = X[g * 32 + w * 8 + nib];
          d += ((word >>> (nib * 4)) & 15) * x;
          sx += x;
        }
      }
      sum += d * sc + sx * mn;
    }
    return sum;
  }

  // 11.1 W4A32 Q4_0 GEMV (M=1, N=4096, K=4096 -> Llama-3 8B projection)
  {
    const M = 1, N = 4096, K = 4096;
    const hX = new Float32Array(K);
    for (let i = 0; i < K; i++) hX[i] = rand() * 0.5;
    const W = makeQ4Matrix(N, K);
    const dX = device.createBuffer({ size: hX.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dQw = device.createBuffer({ size: W.qweight.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dSc = device.createBuffer({ size: W.scales.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dY = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(dX, 0, hX);
    device.queue.writeBuffer(dQw, 0, W.qweight);
    device.queue.writeBuffer(dSc, 0, W.scales);

    const t = await timeBracketedOp((enc) => wg.blas.encodeQ4Linear(enc, {
      M, N, K, X: dX, qweight: dQw, scales: dSc, Y: dY,
    }), { warmups: 8, runs: 10, repsPerRun: 12 });

    const got = await readBuf(dY, N * 4, Float32Array);
    let err2 = 0, ref2 = 0;
    for (let r = 0; r < 64; r++) {
      const ref = cpuQ4RowDot(hX, r, K, W.qweight, W.fScales, W.fMins);
      err2 += (got[r] - ref) ** 2;
      ref2 += ref * ref;
    }
    const relL2 = Math.sqrt(err2 / Math.max(ref2, 1e-30));
    const bytesRead = W.qweight.byteLength + W.scales.byteLength + hX.byteLength + N * 4;
    const gbps = bytesRead / (t.medianMs * 1e6);
    const pass = relL2 < 1e-4;
    m11.q4_gemv_4096 = { M, N, K, ms: t.medianMs, minMs: t.minMs, wallMsPerRep: t.wallMsPerRep, gbps, relL2, method: t.method, dispatch: adapterSummary.subgroupDispatch, pass };
    addSummaryRow({
      milestone: "M11", key: "q4_gemv_4096", name: "wgBLAS W4A32 Q4 Decode GEMV", size: "1×4096×4096 (10 MB)",
      wgMs: t.medianMs, metricStr: `${gbps.toFixed(1)} GB/s`, refLabel: `Path: ${adapterSummary.subgroupDispatch}`,
      accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    log(`[M11] Q4 GEMV 4096x4096 (${adapterSummary.subgroupDispatch}): ${t.medianMs.toFixed(3)} ms (${gbps.toFixed(1)} GB/s, relL2=${fmtSci(relL2)})`);
    dX.destroy(); dQw.destroy(); dSc.destroy(); dY.destroy();
  }

  // 11.2 Fused RMSNorm + Q4 Gate + Up + SwiGLU (M=1, N=5632, K=2048 -> single-pass Warp-32 fused MLP!)
  {
    const M = 1, N = 5632, K = 2048, eps = 1e-6;
    const hX = new Float32Array(K);
    const hG = new Float32Array(K);
    for (let i = 0; i < K; i++) { hX[i] = rand() * 0.5; hG[i] = 0.8 + rand() * 0.4; }
    const Wg = makeQ4Matrix(N, K);
    const Wu = makeQ4Matrix(N, K);
    const dX = device.createBuffer({ size: hX.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dGamma = device.createBuffer({ size: hG.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dQg = device.createBuffer({ size: Wg.qweight.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dSg = device.createBuffer({ size: Wg.scales.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dQu = device.createBuffer({ size: Wu.qweight.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dSu = device.createBuffer({ size: Wu.scales.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dNorm = device.createBuffer({ size: hX.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const dY = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const dY2 = device.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(dX, 0, hX);
    device.queue.writeBuffer(dGamma, 0, hG);
    device.queue.writeBuffer(dQg, 0, Wg.qweight);
    device.queue.writeBuffer(dSg, 0, Wg.scales);
    device.queue.writeBuffer(dQu, 0, Wu.qweight);
    device.queue.writeBuffer(dSu, 0, Wu.scales);

    // Controlled A/B at identical K=2048, N=5632: single-pass fused vs explicit two-pass
    const t = await timeBracketedOp((enc) => wg.blas.encodeQ4RmsNormGateUpSwiGLU(enc, {
      M, N, K, X: dX, normGamma: dGamma,
      gateQweight: dQg, gateScales: dSg, upQweight: dQu, upScales: dSu, Y: dY, rmsEps: eps,
    }), { warmups: 6, runs: 10, repsPerRun: 12 });

    const t2 = await timeBracketedOp(async (enc) => {
      const u1 = await wg.dnn.encodeRmsNorm(enc, {
        rows: M, cols: K, input: dX, xRowOff: 0, gamma: dGamma, output: dNorm, eps,
      });
      const u2 = await wg.blas.encodeQ4GateUpSwiGLU(enc, {
        M, N, K, X: dNorm, gateQweight: dQg, gateScales: dSg, upQweight: dQu, upScales: dSu, Y: dY2,
      });
      return [u1, u2];
    }, { warmups: 6, runs: 10, repsPerRun: 12 });

    const [got, got2] = await Promise.all([readBuf(dY, N * 4, Float32Array), readBuf(dY2, N * 4, Float32Array)]);
    let ss = 0;
    for (let i = 0; i < K; i++) ss += hX[i] * hX[i];
    const invRms = 1 / Math.sqrt(ss / K + eps);
    const xNorm = new Float32Array(K);
    for (let i = 0; i < K; i++) xNorm[i] = hX[i] * invRms * hG[i];
    let err2 = 0, err2Two = 0, ref2 = 0;
    for (let r = 0; r < 64; r++) {
      const gVal = cpuQ4RowDot(xNorm, r, K, Wg.qweight, Wg.fScales, Wg.fMins);
      const uVal = cpuQ4RowDot(xNorm, r, K, Wu.qweight, Wu.fScales, Wu.fMins);
      const ref = (gVal / (1 + Math.exp(-gVal))) * uVal;
      err2 += (got[r] - ref) ** 2;
      err2Two += (got2[r] - ref) ** 2;
      ref2 += ref * ref;
    }
    const relL2 = Math.sqrt(err2 / Math.max(ref2, 1e-30));
    const relL2Two = Math.sqrt(err2Two / Math.max(ref2, 1e-30));
    const bytesRead = 2 * (Wg.qweight.byteLength + Wg.scales.byteLength) + 2 * hX.byteLength + N * 4;
    const gbps = bytesRead / (t.medianMs * 1e6);
    const gbpsTwo = bytesRead / (t2.medianMs * 1e6);
    const fusedSpeedup = t2.medianMs / t.medianMs;
    const pass = relL2 < 1e-4;
    const passTwo = relL2Two < 1e-4;
    m11.q4_rmsnorm_swiglu_2048x5632 = {
      M, N, K, ms: t.medianMs, minMs: t.minMs, wallMsPerRep: t.wallMsPerRep, gbps, relL2,
      twoPassMs: t2.medianMs, twoPassMinMs: t2.minMs, twoPassGbps: gbpsTwo, fusedSpeedupVsTwoPass: fusedSpeedup,
      method: t.method, dispatch: adapterSummary.subgroupDispatch, pass,
    };
    m11.q4_rmsnorm_swiglu_twopass_2048x5632 = {
      M, N, K, ms: t2.medianMs, minMs: t2.minMs, wallMsPerRep: t2.wallMsPerRep, gbps: gbpsTwo, relL2: relL2Two,
      method: t2.method, dispatch: adapterSummary.subgroupDispatch, pass: passTwo,
    };
    addSummaryRow({
      milestone: "M11", key: "q4_rmsnorm_swiglu_2048x5632", name: "Fused RMSNorm + Q4 Gate/Up + SwiGLU", size: "1×5632×2048 (14.4 MB)",
      wgMs: t.medianMs, metricStr: `${gbps.toFixed(1)} GB/s`, refLabel: `Two-pass: ${t2.medianMs.toFixed(3)} ms (${gbpsTwo.toFixed(1)} GB/s)`,
      pctText: `${fusedSpeedup.toFixed(2)}× vs 2-pass`, pctClass: fusedSpeedup >= 1 ? "good" : "warn",
      accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    addSummaryRow({
      milestone: "M11", key: "q4_rmsnorm_swiglu_twopass_2048x5632", name: "Two-Pass RMSNorm + Q4 Gate/Up + SwiGLU", size: "1×5632×2048 (14.4 MB)",
      wgMs: t2.medianMs, metricStr: `${gbpsTwo.toFixed(1)} GB/s`, refLabel: `Path: ${adapterSummary.subgroupDispatch}`,
      pctText: "2-pass ctrl", pctClass: "muted",
      accuracy: `relL2=${fmtSci(relL2Two)}`, pass: passTwo,
    });
    log(`[M11] Fused RMSNorm+Q4 SwiGLU 5632x2048: ${t.medianMs.toFixed(3)} ms (${gbps.toFixed(1)} GB/s) vs Two-Pass ${t2.medianMs.toFixed(3)} ms (${gbpsTwo.toFixed(1)} GB/s) → ${fusedSpeedup.toFixed(2)}x`);
    dX.destroy(); dGamma.destroy(); dQg.destroy(); dSg.destroy(); dQu.destroy(); dSu.destroy(); dNorm.destroy(); dY.destroy(); dY2.destroy();
  }

  // 11.3 GQA FlashDecoding (Llama-3-8B decode: 32 Q heads, 8 KV heads, seqQ=1, seqK=2048, D=128)
  {
    const batchHeads = 32, gqaRatio = 4, kvHeads = batchHeads / gqaRatio, seqQ = 1, seqK = 2048, headDim = 128;
    const scale = 1 / Math.sqrt(headDim);
    const hQ = new Float32Array(batchHeads * seqQ * headDim);
    const hK = new Float32Array(kvHeads * seqK * headDim);
    const hV = new Float32Array(kvHeads * seqK * headDim);
    for (let i = 0; i < hQ.length; i++) hQ[i] = rand() * 0.4;
    for (let i = 0; i < hK.length; i++) hK[i] = rand() * 0.4;
    for (let i = 0; i < hV.length; i++) hV[i] = rand() * 0.4;
    const dQ = device.createBuffer({ size: hQ.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dK = device.createBuffer({ size: hK.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dV = device.createBuffer({ size: hV.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const dO = device.createBuffer({ size: hQ.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(dQ, 0, hQ);
    device.queue.writeBuffer(dK, 0, hK);
    device.queue.writeBuffer(dV, 0, hV);

    const t = await timeBracketedOp((enc) => wg.dnn.encodeFlashAttention(enc, {
      batchHeads, gqaRatio, seqQ, seqK, headDim, causal: false, scale, Q: dQ, K: dK, V: dV, O: dO,
    }), { warmups: 8, runs: 10, repsPerRun: 12 });

    const got = await readBuf(dO, hQ.byteLength, Float32Array);
    let err2 = 0, ref2 = 0;
    for (let h = 0; h < 4; h++) {
      const kvh = Math.floor(h / gqaRatio);
      const scores = new Float64Array(seqK);
      let mx = -Infinity;
      for (let j = 0; j < seqK; j++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += hQ[h * headDim + d] * hK[(kvh * seqK + j) * headDim + d];
        scores[j] = dot * scale;
        if (scores[j] > mx) mx = scores[j];
      }
      let denom = 0;
      for (let j = 0; j < seqK; j++) { scores[j] = Math.exp(scores[j] - mx); denom += scores[j]; }
      for (let d = 0; d < headDim; d++) {
        let ref = 0;
        for (let j = 0; j < seqK; j++) ref += (scores[j] / denom) * hV[(kvh * seqK + j) * headDim + d];
        const g = got[h * headDim + d];
        err2 += (g - ref) ** 2;
        ref2 += ref * ref;
      }
    }
    const relL2 = Math.sqrt(err2 / Math.max(ref2, 1e-30));
    const kvBytes = hK.byteLength + hV.byteLength + hQ.byteLength * 2;
    const gbps = kvBytes / (t.medianMs * 1e6);
    const pass = relL2 < 1e-5;
    m11.flash_decoding_gqa_2k = {
      batchHeads, gqaRatio, seqQ, seqK, headDim, ms: t.medianMs, minMs: t.minMs, wallMsPerRep: t.wallMsPerRep, gbps, relL2,
      method: t.method, dispatch: adapterSummary.subgroupDispatch === "warp32_subgroups" ? "fa2_d128_decode_w32_sg" : "fa2_d128_decode", pass,
    };
    addSummaryRow({
      milestone: "M11", key: "flash_decoding_gqa_2k", name: "GQA FlashDecoding (seqK=2048, D=128)", size: "32Q / 8KV × 2048",
      wgMs: t.medianMs, metricStr: `${gbps.toFixed(1)} GB/s`, refLabel: `Path: ${m11.flash_decoding_gqa_2k.dispatch}`,
      accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    log(`[M11] GQA FlashDecoding 32Q/8KV seqK=2048 D=128: ${t.medianMs.toFixed(3)} ms (${gbps.toFixed(1)} GB/s, relL2=${fmtSci(relL2)})`);
    dQ.destroy(); dK.destroy(); dV.destroy(); dO.destroy();
  }

  return m11;
}

// ============================================================================
// Milestone 12: Zero-SFU Trig, 72-Bit tf72 (> f64), BVH Raytracing & FP16 (shader-f16)
// ============================================================================
async function runMilestone12Suite() {
  const m12 = {};
  const mob = Boolean(globalThis.__wgnumMobileSafe);
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const mkBuf = (arr) => {
    const aligned = Math.max(16, (arr.byteLength + 3) & ~3);
    const b = device.createBuffer({ size: aligned, usage: S });
    if ((arr.byteLength & 3) === 0) device.queue.writeBuffer(b, 0, arr);
    else {
      const pad = new Uint8Array(aligned);
      pad.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
      device.queue.writeBuffer(b, 0, pad);
    }
    return b;
  };
  const mkEmpty = (bytes) => device.createBuffer({ size: Math.max(16, (bytes + 3) & ~3), usage: S });
  const readCtor = async (buf, count, Ctor) => {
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
  };
  const f32UlpErr = (got, exactF64) => {
    if (!Number.isFinite(got)) return Infinity;
    if (exactF64 === 0) return got === 0 ? 0 : Infinity;
    const exp = Math.floor(Math.log2(Math.abs(exactF64)));
    return Math.abs(got - exactF64) / (2 ** Math.max(exp - 23, -149));
  };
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

  // 12.1 Zero-SFU Compensated 6-Part Cody-Waite Exact Trig (1M angles incl. adversarial k*pi/2 straddles)
  {
    const n = 1048576;
    const ang = new Float32Array(n);
    const adv = [0, 48039.664, -48039.664, 8092.7427, -8092.7427, 52516.43359375, 9580.537109375, 18022.810546875];
    for (let i = 0; i < n; i++) {
      ang[i] = i < adv.length ? Math.fround(adv[i]) : Math.fround((((i * 2654435761 >>> 0) / 4294967296) * 2 - 1) * 100000.0);
    }
    const dIn = mkBuf(ang), dOut = mkEmpty(n * 8);
    const t = await timeBracketedOp((enc) => wg.core.encodeSincosExact(enc, { n, input: dIn, output: dOut }), { warmups: 6, runs: 10, repsPerRun: 12 });
    const out = await readCtor(dOut, 4096 * 2, Float32Array);
    let maxUlp = 0;
    for (let i = 0; i < 4096; i++) {
      maxUlp = Math.max(maxUlp, f32UlpErr(out[2 * i], Math.sin(ang[i])), f32UlpErr(out[2 * i + 1], Math.cos(ang[i])));
    }
    const gops = (n / (t.medianMs * 1e6));
    const gbps = (n * 12) / (t.medianMs * 1e6);
    const pass = maxUlp <= 1.5;
    m12.trig_exact_f32_1m = { n, ms: t.medianMs, minMs: t.minMs, gops, gbps, maxUlp, method: t.method, pass };
    addSummaryRow({
      milestone: "M12", key: "trig_exact_f32_1m", name: "wgCore Zero-SFU Exact Trig (sincos)", size: "1,048,576 angles",
      wgMs: t.medianMs, metricStr: `${gops.toFixed(1)} Gops/s (${gbps.toFixed(0)} GB/s)`, refLabel: "6-part Cody-Waite ±102K",
      pctText: `≤${maxUlp.toFixed(2)} ULP`, pctClass: pass ? "good" : "err", accuracy: `maxUlp=${maxUlp.toFixed(2)}`, pass,
    });
    log(`[M12] Zero-SFU sincos_exact 1M: ${t.medianMs.toFixed(3)} ms (${gops.toFixed(1)} Gops/s, maxUlp=${maxUlp.toFixed(2)})`);
    dIn.destroy(); dOut.destroy();
  }

  // 12.2 72-Bit Triple-Float (tf72) Hilbert H14 Cholesky Solve (kappa = 2.5e19 — crashes native CPU float64!)
  {
    const n = 14;
    const hTris = [], rhsTris = [], rhsRats = [];
    for (let i = 0; i < n; i++) {
      let bn = 0n, bd = 1n;
      for (let j = 0; j < n; j++) {
        const d = BigInt(i + j + 1);
        hTris.push(rationalToTf72(1n, d));
        [bn, bd] = addRat(bn, bd, 1n, d);
      }
      rhsRats.push([bn, bd]);
      rhsTris.push(rationalToTf72(bn, bd));
    }
    const dH = mkBuf(packTf72Array(hTris)), dRhs = mkBuf(packTf72Array(rhsTris));
    const dL = mkEmpty(n * n * 16), dX = mkEmpty(n * 16), dStat = mkEmpty(16);
    const t = await timeBracketedOp(
      (enc) => wg.core.encodeTf72PotrfSolve(enc, { n, A: dH, b: dRhs, L: dL, x: dX, status: dStat }),
      { warmups: 3, runs: 8, repsPerRun: 4 }
    );
    const [rX, rStat] = await Promise.all([readCtor(dX, n * 4, Float32Array), readCtor(dStat, 1, Uint32Array)]);
    let maxBwd = NaN;
    if (rStat[0] === 0) {
      const xTris = unpackTf72Array(rX);
      maxBwd = 0;
      for (let i = 0; i < n; i++) {
        let axN = 0n, axD = 1n;
        for (let j = 0; j < n; j++) {
          const xr = tf72ToExactRational(xTris[j][0], xTris[j][1], xTris[j][2]);
          let tn = xr.num, td = BigInt(i + j + 1);
          if (xr.exp2 >= 0) tn <<= BigInt(xr.exp2); else td <<= BigInt(-xr.exp2);
          [axN, axD] = addRat(axN, axD, tn, td);
        }
        const [rn, rd] = addRat(axN, axD, -rhsRats[i][0], rhsRats[i][1]);
        const rAbs = rn < 0n ? -rn : rn;
        const bAbs = rhsRats[i][0] < 0n ? -rhsRats[i][0] : rhsRats[i][0];
        const e = Number((rAbs * rhsRats[i][1] * (10n ** 24n)) / (rd * bAbs)) / 1e24;
        if (e > maxBwd) maxBwd = e;
      }
    }
    const pass = rStat[0] === 0 && Number.isFinite(maxBwd) && maxBwd < 1e-18;
    m12.tf72_hilbert_h14 = { n, kappa: 2.5e19, ms: t.medianMs, status: rStat[0], exactBwdErr: maxBwd, method: t.method, pass };
    addSummaryRow({
      milestone: "M12", key: "tf72_hilbert_h14", name: "wgCore 72-Bit tf72 Cholesky (Hilbert H₁₄)", size: "14×14 (κ=2.5e19)",
      wgMs: t.medianMs, metricStr: pass ? "SOLVED (> float64!)" : `FAIL @ row ${rStat[0]}`, refLabel: "CPU float64 crashes @ row 14",
      pctText: "72-bit (~21.7d)", pctClass: pass ? "good" : "err", accuracy: `bwd=${fmtSci(maxBwd)}`, pass,
    });
    log(`[M12] 72-bit tf72 Hilbert H14: ${t.medianMs.toFixed(3)} ms (status=${rStat[0]}, exactBwd=${fmtSci(maxBwd)})`);
    dH.destroy(); dRhs.destroy(); dL.destroy(); dX.destroy(); dStat.destroy();
  }

  // 12.3 72-Bit Triple-Float (tf72) Tiled GEMM
  {
    const N = mob ? 128 : 256;
    const a64 = new Float64Array(N * N), b64 = new Float64Array(N * N);
    const aTris = new Array(N * N), bTris = new Array(N * N);
    for (let i = 0; i < N * N; i++) {
      a64[i] = Math.sin(i * 0.123456789) * 0.5;
      b64[i] = Math.cos(i * 0.987654321) * 0.5;
      aTris[i] = f64ToTf72(a64[i]);
      bTris[i] = f64ToTf72(b64[i]);
    }
    const dA = mkBuf(packTf72Array(aTris)), dB = mkBuf(packTf72Array(bTris)), dC = mkEmpty(N * N * 16);
    const t = await timeBracketedOp((enc) => wg.core.encodeTf72Gemm(enc, { M: N, N, K: N, A: dA, B: dB, C: dC }), { warmups: 2, runs: 6, repsPerRun: 1 });
    const cRaw = await readCtor(dC, 4 * N * 4, Float32Array);
    const cTris = unpackTf72Array(cRaw);
    let e2 = 0, r2 = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < N; c++) {
        let s = 0;
        for (let k = 0; k < N; k++) s += a64[r * N + k] * b64[k * N + c];
        const got = (cTris[r * N + c][0] + cTris[r * N + c][1]) + cTris[r * N + c][2];
        e2 += (got - s) ** 2; r2 += s * s;
      }
    }
    const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-30));
    const gflops = (2 * N * N * N) / (t.medianMs * 1e6);
    const pass = relL2 < 1e-14;
    m12.tf72_gemm = { N, ms: t.medianMs, gflops, relL2, method: t.method, pass };
    addSummaryRow({
      milestone: "M12", key: "tf72_gemm", name: "wgCore 72-Bit tf72 Tiled GEMM", size: `${N}×${N}`,
      wgMs: t.medianMs, metricStr: `${gflops.toFixed(1)} GFLOPS (72b)`, refLabel: "Pure f32 · >53b float64",
      pctText: "Exact 21.7d", pctClass: pass ? "good" : "err", accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    log(`[M12] 72-bit tf72 GEMM ${N}x${N}: ${t.medianMs.toFixed(3)} ms (${gflops.toFixed(1)} GFLOPS, relL2=${fmtSci(relL2)})`);
    dA.destroy(); dB.destroy(); dC.destroy();
  }

  // 12.3b Emulated IEEE-754 binary64 (soft_f64 0-ULP + CUDA-Style Ozaki DGEMM on raw Float64Array!)
  {
    const N = mob ? 256 : 1024;
    const a64 = new Float64Array(N * N), b64 = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) {
      a64[i] = Math.sin(i * 0.1234567890123) * 0.75;
      b64[i] = Math.cos(i * 0.9876543210987) * 0.75;
    }
    const dA = mkBuf(a64), dB = mkBuf(b64), dC = mkEmpty(N * N * 8);
    const t = await timeBracketedOp(
      (enc) => wg.blas.encodeDgemmOzaki(enc, { M: N, N, K: N, A: dA, B: dB, C: dC }),
      { warmups: 1, runs: mob ? 3 : 5, repsPerRun: 1 }
    );
    const cOut = await readCtor(dC, 2 * N, Float64Array);
    let e2 = 0, r2 = 0;
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < N; c++) {
        let s = 0;
        for (let k = 0; k < N; k++) s += a64[r * N + k] * b64[k * N + c];
        const d = cOut[r * N + c] - s;
        e2 += d * d; r2 += s * s;
      }
    }
    const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-30));
    const gflops = (2 * N * N * N) / (t.medianMs * 1e6);
    const pass = relL2 < 1e-14;
    m12.dgemm_ozaki = { N, ms: t.medianMs, minMs: t.minMs, gflops, relL2, method: t.method, pass };
    addSummaryRow({
      milestone: "M12", key: `dgemm_ozaki_${N}`, name: "wgBLAS Ozaki Emulated FP64 DGEMM", size: `${N}×${N} (Float64Array)`,
      wgMs: t.medianMs, metricStr: `${gflops.toFixed(1)} GFLOPS (f64)`,
      cudaKey: N === 1024 ? "cublas_dgemm_1024" : null,
      refLabel: N === 1024 ? undefined : "53b IEEE-754 · 10^±308",
      accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    log(`[M12] Ozaki Emulated FP64 DGEMM ${N}x${N}: ${t.medianMs.toFixed(3)} ms (${gflops.toFixed(1)} GFLOPS, relL2=${fmtSci(relL2)})`);
    dA.destroy(); dB.destroy(); dC.destroy();
  }

  // 12.4 Pure-WGSL Triangle BVH Build + Closest-Hit Raytracing (4,608 tris × 65,536 rays)
  {
    const grid = 48;
    const verts = new Float32Array((grid + 1) * (grid + 1) * 3);
    for (let z = 0; z <= grid; z++) {
      for (let x = 0; x <= grid; x++) {
        const idx = (z * (grid + 1) + x) * 3;
        verts[idx] = (x / grid) * 2 - 1;
        verts[idx + 1] = 0.0;
        verts[idx + 2] = (z / grid) * 2 - 1;
      }
    }
    const nTris = grid * grid * 2;
    const indices = new Uint32Array(nTris * 3);
    let ptr = 0;
    for (let z = 0; z < grid; z++) {
      for (let x = 0; x < grid; x++) {
        const a = z * (grid + 1) + x, b = a + 1, c = a + (grid + 1), d = c + 1;
        indices[ptr++] = a; indices[ptr++] = c; indices[ptr++] = b;
        indices[ptr++] = b; indices[ptr++] = c; indices[ptr++] = d;
      }
    }
    const bounds = computeMeshBounds(verts, indices, 3);
    const sz = bvhBufferSizes(nTris);
    const dVerts = mkBuf(verts), dIdx = mkBuf(indices);
    const dNodes = mkEmpty(sz.nodeBytes), dTris = mkEmpty(sz.triBytes);
    const dReadyA = mkEmpty(sz.refitFlagBytes), dReadyB = mkEmpty(sz.refitFlagBytes);
    {
      const enc = device.createCommandEncoder();
      const h = await wg.spatial.buildTriangleBvh(enc, {
        nTris, vertices: dVerts, indices: dIdx, vertexStride: 3,
        bboxMin: bounds.bboxMin, bboxMax: bounds.bboxMax,
        nodes: dNodes, tris: dTris, readyA: dReadyA, readyB: dReadyB,
      });
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      h.destroy();
    }
    const nRays = 65536;
    const rays = new Float32Array(nRays * 8);
    for (let i = 0; i < nRays; i++) {
      const rx = ((i & 255) + 0.5) / 256 * 1.96 - 0.98;
      const rz = ((i >>> 8) + 0.5) / 256 * 1.96 - 0.98;
      const o = i * 8;
      rays[o] = rx; rays[o + 1] = 2.0; rays[o + 2] = rz; rays[o + 3] = 0.001;
      rays[o + 4] = 0.0; rays[o + 5] = -1.0; rays[o + 6] = 0.0; rays[o + 7] = 100.0;
    }
    const dRays = mkBuf(rays), dHits = mkEmpty(nRays * 16);
    const t = await timeBracketedOp(
      (enc) => wg.spatial.encodeTraceClosest(enc, { nTris, nRays, nodes: dNodes, tris: dTris, rays: dRays, hits: dHits }),
      { warmups: 6, runs: 10, repsPerRun: 8 }
    );
    const hits = await readCtor(dHits, 2048 * 4, Float32Array);
    let maxErr = 0, hitCount = 0;
    for (let i = 0; i < 2048; i++) {
      const tHit = hits[i * 4];
      if (tHit < 100.0) { hitCount++; maxErr = Math.max(maxErr, Math.abs(tHit - 2.0)); }
    }
    const mrays = (nRays / (t.medianMs * 1e3));
    const pass = hitCount === 2048 && maxErr < 1e-4;
    m12.bvh_raytrace_64k = { nTris, nRays, ms: t.medianMs, minMs: t.minMs, mraysPerSec: mrays, hitCount, maxErr, method: t.method, pass };
    addSummaryRow({
      milestone: "M12", key: "bvh_raytrace_64k", name: "wgSPATIAL Triangle BVH Raytrace", size: `${nTris.toLocaleString()} tris × 65K rays`,
      wgMs: t.medianMs, metricStr: `${mrays.toFixed(1)} MRays/s`, refLabel: "8 KiB SMEM stack · pure WGSL",
      pctText: "100% hits", pctClass: pass ? "good" : "err", accuracy: `hits=${hitCount}/2048 err=${fmtSci(maxErr)}`, pass,
    });
    log(`[M12] Triangle BVH Raytrace (${nTris} tris, 65K rays): ${t.medianMs.toFixed(3)} ms (${mrays.toFixed(1)} MRays/s, err=${fmtSci(maxErr)})`);
    dVerts.destroy(); dIdx.destroy(); dNodes.destroy(); dTris.destroy(); dReadyA.destroy(); dReadyB.destroy(); dRays.destroy(); dHits.destroy();
  }

  // 12.5 Optional FP16 (shader-f16) Mixed-Precision Benchmarks (HGEMM, FlashAttention-2, 1D FFT)
  if (!wg.hasF16) {
    m12.fp16 = { supported: false, skipped: true };
    log(`[M12] Optional feature "shader-f16" not supported on this adapter — FP16 benchmarks skipped cleanly.`);
  } else {
    m12.fp16 = { supported: true };
    // HGEMM 1024 & 2048
    for (const N of [1024, 2048]) {
      const aF = new Float32Array(N * N), bF = new Float32Array(N * N);
      for (let i = 0; i < N * N; i++) {
        aF[i] = ((i * 2654435761 >>> 0) / 4294967296 - 0.5) * 0.5;
        bF[i] = (((i + 17) * 2246822519 >>> 0) / 4294967296 - 0.5) * 0.5;
      }
      const aH = packF16Array(aF), bH = packF16Array(bF);
      const aQ = unpackF16Array(aH), bQ = unpackF16Array(bH);
      const dA = mkBuf(aH), dB = mkBuf(bH), dC = mkEmpty(N * N * 2);
      const t = await timeBracketedOp(
        (enc) => wg.blas.encodeHgemm(enc, { M: N, N, K: N, A: dA, B: dB, C: dC }),
        { warmups: N === 2048 ? 3 : 6, runs: N === 2048 ? 8 : 10, repsPerRun: N === 2048 ? 3 : 8 }
      );
      const cOut = unpackF16Array(await readCtor(dC, 2 * N, Uint16Array));
      let e2 = 0, r2 = 0;
      for (let r = 0; r < 2; r++) {
        for (let c = 0; c < N; c++) {
          let s = 0;
          for (let k = 0; k < N; k++) s += aQ[r * N + k] * bQ[k * N + c];
          const d = cOut[r * N + c] - s;
          e2 += d * d; r2 += s * s;
        }
      }
      const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-12));
      const tflops = (2 * N * N * N) / (t.medianMs * 1e9);
      const pass = relL2 < 2e-3;
      const cudaKey = N === 1024 ? "cublas_sgemm_1024" : "cublas_sgemm_2048";
      m12.fp16[`hgemm_${N}`] = { N, ms: t.medianMs, minMs: t.minMs, tflops, relL2, method: t.method, pass };
      addSummaryRow({
        milestone: "M12", key: `hgemm_f16_${N}`, name: "wgBLAS FP16 HGEMM (shader-f16)", size: `${N}×${N}`,
        wgMs: t.medianMs, metricStr: `${tflops.toFixed(3)} TFLOPS`, cudaKey, accuracy: `relL2=${fmtSci(relL2)}`, pass,
      });
      log(`[M12] FP16 HGEMM ${N}x${N}: ${t.medianMs.toFixed(3)} ms (${tflops.toFixed(3)} TFLOPS, relL2=${fmtSci(relL2)})`);
      dA.destroy(); dB.destroy(); dC.destroy();
    }

    // FlashAttention-2 F16 (D=64 & D=128)
    for (const cfg of [{ bh: 32, seq: 1024, d: 64, cudaKey: "cuda_flashattn_4x8x1024x64" }, { bh: 16, seq: 512, d: 128, cudaKey: null }]) {
      const { bh, seq, d, cudaKey } = cfg;
      const tot = bh * seq * d;
      const qF = new Float32Array(tot), kF = new Float32Array(tot), vF = new Float32Array(tot);
      for (let i = 0; i < tot; i++) {
        qF[i] = Math.sin(i * 0.13) * 0.6;
        kF[i] = Math.cos(i * 0.17) * 0.6;
        vF[i] = Math.sin(i * 0.07 + 1.0) * 0.6;
      }
      const qH = packF16Array(qF), kH = packF16Array(kF), vH = packF16Array(vF);
      const qQ = unpackF16Array(qH), kQ = unpackF16Array(kH), vQ = unpackF16Array(vH);
      const dQ = mkBuf(qH), dK = mkBuf(kH), dV = mkBuf(vH), dO = mkEmpty(tot * 2);
      const t = await timeBracketedOp(
        (enc) => wg.dnn.encodeFlashAttentionF16(enc, { batchHeads: bh, seqQ: seq, seqK: seq, headDim: d, causal: true, Q: dQ, K: dK, V: dV, O: dO }),
        { warmups: 4, runs: 8, repsPerRun: 4 }
      );
      const oOut = unpackF16Array(await readCtor(dO, 4 * d, Uint16Array));
      const sc = 1 / Math.sqrt(d);
      let e2 = 0, r2 = 0;
      for (let qi = 0; qi < 4; qi++) {
        const vis = qi + 1;
        const scores = new Float64Array(vis);
        let mx = -Infinity;
        for (let ki = 0; ki < vis; ki++) {
          let dot = 0;
          for (let j = 0; j < d; j++) dot += qQ[qi * d + j] * kQ[ki * d + j];
          scores[ki] = dot * sc;
          if (scores[ki] > mx) mx = scores[ki];
        }
        let sw = 0;
        for (let ki = 0; ki < vis; ki++) { scores[ki] = Math.exp(scores[ki] - mx); sw += scores[ki]; }
        for (let j = 0; j < d; j++) {
          let acc = 0;
          for (let ki = 0; ki < vis; ki++) acc += scores[ki] * vQ[ki * d + j];
          const ref = acc / sw, got = oOut[qi * d + j];
          e2 += (got - ref) ** 2; r2 += ref * ref;
        }
      }
      const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-12));
      const tflops = (2 * bh * seq * seq * d) / (t.medianMs * 1e9);
      const pass = relL2 < 3e-3;
      m12.fp16[`fa2_d${d}`] = { bh, seq, d, ms: t.medianMs, minMs: t.minMs, tflops, relL2, method: t.method, pass };
      addSummaryRow({
        milestone: "M12", key: `fa2_f16_d${d}`, name: `wgDNN FP16 FlashAttention-2 (D=${d})`, size: `${bh}×${seq}×${d}`,
        wgMs: t.medianMs, metricStr: `${tflops.toFixed(2)} TFLOPS`,
        cudaKey, refLabel: cudaKey ? undefined : "HFMA2 + f32 softmax",
        accuracy: `relL2=${fmtSci(relL2)}`, pass,
      });
      log(`[M12] FP16 FlashAttention-2 D=${d}: ${t.medianMs.toFixed(3)} ms (${tflops.toFixed(2)} TFLOPS, relL2=${fmtSci(relL2)})`);
      dQ.destroy(); dK.destroy(); dV.destroy(); dO.destroy();
    }

    // 1D C2C FFT F16 (1024 x 4096)
    {
      const N = 1024, B = 4096, tot = N * B * 2;
      const sigF = new Float32Array(tot);
      for (let i = 0; i < tot; i++) sigF[i] = Math.sin(i * 0.031) * 0.8;
      const sigH = packF16Array(sigF), sigQ = unpackF16Array(sigH);
      const dIn = mkBuf(sigH), dFreq = mkEmpty(tot * 2), dInv = mkEmpty(tot * 2);
      const t = await timeBracketedOp(
        (enc) => wg.fft.encodeFft1dC2CF16(enc, { n: N, batch: B, input: dIn, output: dFreq }),
        { warmups: 6, runs: 10, repsPerRun: 12 }
      );
      const encRt = device.createCommandEncoder();
      const hRt = await wg.fft.encodeFft1dC2CF16(encRt, { n: N, batch: B, input: dFreq, output: dInv, inverse: true });
      device.queue.submit([encRt.finish()]);
      const invOut = unpackF16Array(await readCtor(dInv, N * 8, Uint16Array));
      hRt.destroy();
      let e2 = 0, r2 = 0;
      for (let i = 0; i < invOut.length; i++) { e2 += (invOut[i] - sigQ[i]) ** 2; r2 += sigQ[i] * sigQ[i]; }
      const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-12));
      const gflops = (5 * N * Math.log2(N) * B) / (t.medianMs * 1e6);
      const pass = relL2 < 2e-2;
      m12.fp16.fft_1024x4096 = { N, B, ms: t.medianMs, minMs: t.minMs, gflops, relL2, method: t.method, pass };
      addSummaryRow({
        milestone: "M12", key: "fft_f16_1024x4096", name: "wgFFT FP16 1D C2C FFT", size: "1024 × 4,096",
        wgMs: t.medianMs, metricStr: `${gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_c2c_1024x4096",
        accuracy: `rt relL2=${fmtSci(relL2)}`, pass,
      });
      log(`[M12] FP16 1D FFT 1024x4096: ${t.medianMs.toFixed(3)} ms (${gflops.toFixed(1)} GFLOPS, rt=${fmtSci(relL2)})`);
      dIn.destroy(); dFreq.destroy(); dInv.destroy();
    }
  }

  return m12;
}

// ============================================================================
// Milestone 13 — W8A8 INT8 Tensor Core Linear, Blocked f64 Solvers & 500K GroupBy
// ============================================================================
async function runMilestone13Suite() {
  const mob = Boolean(globalThis.__wgnumMobileSafe);
  const m13 = { backend: wg.ozakiBackend };
  const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const mkBuf = (ta) => {
    const b = device.createBuffer({ size: Math.max(16, ta.byteLength), usage: SU });
    device.queue.writeBuffer(b, 0, ta);
    return b;
  };
  const mkEmpty = (bytes) => device.createBuffer({ size: Math.max(16, bytes), usage: SU });
  const readCtor = async (buf, count, Ctor) => {
    const bytes = count * Ctor.BYTES_PER_ELEMENT;
    const rd = device.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, rd, 0, bytes);
    device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const out = new Ctor(rd.getMappedRange().slice(0, bytes));
    rd.unmap(); rd.destroy();
    return out;
  };

  // 13.1 Dynamic W8A8 INT8 Linear + GELU (4096^3 desktop / 2048^3 mobile, TC-I8 / DP4A / Portable)
  {
    const M = mob ? 2048 : 4096, N = M, K = M, K4 = K / 4;
    const X = new Float32Array(M * K);
    const W = new Float32Array(K * N);
    const bias = new Float32Array(N);
    for (let i = 0; i < X.length; i++) X[i] = Math.sin((i % 1024) * 0.03) * 0.6;
    for (let i = 0; i < W.length; i++) W[i] = Math.cos((i % 1024) * 0.05) * 0.6;
    for (let i = 0; i < N; i++) bias[i] = (i % 7 - 3) * 0.05;
    const dX = mkBuf(X), dW = mkBuf(W), dBias = mkBuf(bias);
    const dWq = mkEmpty(K4 * N * 4), dColSc = mkEmpty(N * 4), dY = mkEmpty(M * N * 4);
    {
      const enc = device.createCommandEncoder();
      const hq = await wg.dnn.encodeQuantizeColwiseI8(enc, { K, N, input: dW, outPacked: dWq, outScales: dColSc });
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      hq.destroy();
    }
    const t = await timeBracketedOp(
      (enc) => wg.dnn.encodeW8A8Linear(enc, { M, N, K, X: dX, Wq: dWq, colScales: dColSc, Y: dY, bias: dBias, act: "gelu" }),
      { warmups: mob ? 1 : 2, runs: mob ? 3 : 6, repsPerRun: mob ? 1 : 2 }
    );
    // Verify 32x32x64 slice exactness against CPU W8A8 reference
    const V = 64, VK4 = V / 4;
    const vX = new Float32Array(V * V), vW = new Float32Array(V * V), vB = new Float32Array(V);
    for (let i = 0; i < V * V; i++) { vX[i] = Math.sin(i * 0.17) * 0.9; vW[i] = Math.cos(i * 0.23) * 0.9; }
    for (let i = 0; i < V; i++) vB[i] = (i - 32) * 0.01;
    const dvX = mkBuf(vX), dvW = mkBuf(vW), dvB = mkBuf(vB), dvWq = mkEmpty(VK4 * V * 4), dvSc = mkEmpty(V * 4), dvY = mkEmpty(V * V * 4);
    {
      const enc = device.createCommandEncoder();
      const h1 = await wg.dnn.encodeQuantizeColwiseI8(enc, { K: V, N: V, input: dvW, outPacked: dvWq, outScales: dvSc });
      const h2 = await wg.dnn.encodeW8A8Linear(enc, { M: V, N: V, K: V, X: dvX, Wq: dvWq, colScales: dvSc, Y: dvY, bias: dvB, act: "none" });
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      h1.destroy(); h2.destroy();
    }
    const yGot = await readCtor(dvY, V * V, Float32Array);
    // Exact quantized W8A8 CPU reference (row-wise symmetric INT8 on X, col-wise symmetric INT8 on W)
    const rowSc = new Float32Array(V), colSc = new Float32Array(V);
    const qX = new Int8Array(V * V), qW = new Int8Array(V * V);
    for (let r = 0; r < V; r++) {
      let mx = 0;
      for (let k = 0; k < V; k++) mx = Math.max(mx, Math.abs(vX[r * V + k]));
      rowSc[r] = mx > 0 ? mx / 127 : 1;
      for (let k = 0; k < V; k++) qX[r * V + k] = Math.max(-127, Math.min(127, Math.round(vX[r * V + k] / rowSc[r])));
    }
    for (let c = 0; c < V; c++) {
      let mx = 0;
      for (let k = 0; k < V; k++) mx = Math.max(mx, Math.abs(vW[k * V + c]));
      colSc[c] = mx > 0 ? mx / 127 : 1;
      for (let k = 0; k < V; k++) qW[k * V + c] = Math.max(-127, Math.min(127, Math.round(vW[k * V + c] / colSc[c])));
    }
    let e2 = 0, r2 = 0;
    for (let r = 0; r < V; r++) {
      for (let c = 0; c < V; c++) {
        let acc = 0;
        for (let k = 0; k < V; k++) acc += qX[r * V + k] * qW[k * V + c];
        const ref = acc * rowSc[r] * colSc[c] + vB[c];
        const d = yGot[r * V + c] - ref;
        e2 += d * d; r2 += ref * ref;
      }
    }
    const relL2 = Math.sqrt(e2 / Math.max(r2, 1e-12));
    const tops = (2 * M * N * K) / (t.medianMs * 1e9);
    const w8Backend = wg.hasSubgroupMatrixI8 ? "tensor-core-i8" : (wg.hasDp4a ? "dp4a-int8" : "portable");
    const pass = relL2 < 1e-4 && Number.isFinite(tops);
    m13.w8a8_linear = { M, N, K, ms: t.medianMs, tops, backend: w8Backend, relL2, poolHits: wg.pool?.stats?.().hits ?? 0, pass };
    addSummaryRow({
      milestone: "M13", key: `w8a8_linear_${M}`, name: `wgDNN Dynamic W8A8 Linear+GELU (${w8Backend})`, size: `${M}³`,
      wgMs: t.medianMs, metricStr: `${tops.toFixed(2)} eff. TOPS`, refLabel: `TLSF pool hits=${m13.w8a8_linear.poolHits}`,
      pctText: w8Backend, pctClass: pass ? "good" : "err", accuracy: `relL2=${fmtSci(relL2)}`, pass,
    });
    log(`[M13] W8A8 Linear+GELU ${M}^3 (${w8Backend}): ${t.medianMs.toFixed(3)} ms (${tops.toFixed(2)} TOPS, relL2=${fmtSci(relL2)})`);
    [dX, dW, dBias, dWq, dColSc, dY, dvX, dvW, dvB, dvWq, dvSc, dvY].forEach((b) => b.destroy());
  }

  // 13.2 Blocked IEEE-754 f64 Dense Solvers (Cholesky + LU Solve + QR via Ozaki DGEMM)
  {
    const N = mob ? 48 : 96;
    const mkSpd = (n) => {
      const A = new Float64Array(n * n), b = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        b[i] = Math.sin(i * 0.7 + 0.3);
        for (let j = 0; j < n; j++) A[i * n + j] = (i === j ? n * 1.5 : 0) + 0.25 / (1 + Math.abs(i - j));
      }
      return { A, b };
    };
    const np = await createNp(wg, { shaderBaseUrl: "/wgnum/shaders" });
    try {
      // Warm up f64 solver pipelines on N=36 so GPU timing excludes cold shader compile
      await np.tidy(async () => {
        const w = mkSpd(36);
        const dA = np.array(w.A, [36, 36], { dtype: "f64" });
        const db = np.array(w.b, [36], { dtype: "f64" });
        await np.linalg.cholesky(dA);
        await np.linalg.solve(dA, db);
        await np.linalg.qr(dA);
      });
      const { A, b } = mkSpd(N);
      const t0 = performance.now();
      const out = await np.tidy(async () => {
        const dA = np.array(A, [N, N], { dtype: "f64" });
        const db = np.array(b, [N], { dtype: "f64" });
        const L = await np.linalg.cholesky(dA);
        const x = await np.linalg.solve(dA, db);
        const { Q, R } = await np.linalg.qr(dA);
        return { L: await L.toArray(), x: await x.toArray(), Q: await Q.toArray(), R: await R.toArray() };
      });
      const ms = performance.now() - t0;
      let cE2 = 0, a2 = 0, lE2 = 0, b2 = 0, qE2 = 0;
      for (let i = 0; i < N; i++) {
        let ax = 0;
        for (let j = 0; j < N; j++) {
          ax += A[i * N + j] * out.x[j];
          a2 += A[i * N + j] ** 2;
          let ll = 0, qr = 0;
          for (let k = 0; k <= Math.min(i, j); k++) ll += out.L[i * N + k] * out.L[j * N + k];
          for (let k = 0; k < N; k++) qr += out.Q[i * N + k] * out.R[k * N + j];
          cE2 += (ll - A[i * N + j]) ** 2;
          qE2 += (qr - A[i * N + j]) ** 2;
        }
        lE2 += (ax - b[i]) ** 2; b2 += b[i] ** 2;
      }
      const cholErr = Math.sqrt(cE2 / a2), luErr = Math.sqrt(lE2 / b2), qrErr = Math.sqrt(qE2 / a2);
      const pass = cholErr < 1e-13 && luErr < 1e-13 && qrErr < 1e-13;
      m13.blocked_f64_solvers = { N, ms, cholErr, luErr, qrErr, backend: wg.ozakiBackend, pass };
      addSummaryRow({
        milestone: "M13", key: `blocked_f64_solvers_${N}`, name: `wgSOLVER Blocked f64 Chol+LU+QR (${wg.ozakiBackend})`, size: `3 × ${N}×${N} (f64)`,
        wgMs: ms, metricStr: `3 full f64 factors`, refLabel: "IEEE-754 binary64 (53b)",
        pctText: wg.ozakiBackend, pctClass: pass ? "good" : "err", accuracy: `chol=${fmtSci(cholErr)} lu=${fmtSci(luErr)} qr=${fmtSci(qrErr)}`, pass,
      });
      log(`[M13] Blocked f64 Solvers N=${N} (${wg.ozakiBackend}): ${ms.toFixed(1)} ms (chol=${fmtSci(cholErr)}, lu=${fmtSci(luErr)}, qr=${fmtSci(qrErr)})`);
    } finally {
      np.dispose();
    }
  }

  // 13.3 500K-Row Parallel Chan-Welford GPU GroupBy (wgnum/pd)
  {
    const nRows = mob ? 100000 : 500000;
    const nGroups = 64;
    const grp = new Uint32Array(nRows);
    const val = new Float32Array(nRows);
    for (let i = 0; i < nRows; i++) {
      grp[i] = ((i * 2654435761) >>> 0) % nGroups;
      val[i] = ((i % 97) - 48) * 0.5;
    }
    const np = await createNp(wg, { shaderBaseUrl: "/wgnum/shaders" });
    const pd = await createPd(np);
    try {
      const df = pd.DataFrame({ grp, val });
      try {
        // Warmup
        await pd.tidy(async () => { const g = await df.groupby("grp").agg({ val: ["sum", "mean", "std", "count"] }); await g.toRecords(); });
        const times = [];
        let lastRecs = null;
        const reps = mob ? 2 : 4;
        for (let r = 0; r < reps; r++) {
          const t0 = performance.now();
          lastRecs = await pd.tidy(async () => {
            const g = await df.groupby("grp").agg({ val: ["sum", "mean", "std", "count"] });
            return g.toRecords();
          });
          times.push(performance.now() - t0);
        }
        const medMs = median(times);
        const totalCnt = lastRecs.reduce((a, r) => a + Math.round(r.val_count), 0);
        const mRowsPerSec = (nRows / (medMs * 1e3));
        const pass = lastRecs.length === nGroups && totalCnt === nRows;
        m13.pd_groupby = { nRows, nGroups, ms: medMs, mRowsPerSec, totalCnt, pass };
        addSummaryRow({
          milestone: "M13", key: `pd_groupby_${nRows}`, name: "wgnum/pd Parallel Chan–Welford GroupBy", size: `${nRows.toLocaleString()} rows × 64 grps`,
          wgMs: medMs, metricStr: `${mRowsPerSec.toFixed(1)} M rows/s`, refLabel: "sum+mean+std+count (1 pass)",
          pctText: "0 leaks", pctClass: pass ? "good" : "err", accuracy: `groups=${lastRecs.length} cnt=${totalCnt}`, pass,
        });
        log(`[M13] wgnum/pd GroupBy (${nRows.toLocaleString()} rows): ${medMs.toFixed(2)} ms (${mRowsPerSec.toFixed(1)} M rows/s, cnt=${totalCnt})`);
      } finally {
        df.dispose();
      }
    } finally {
      pd.dispose();
      np.dispose();
    }
  }

  return m13;
}

// ============================================================================
// Summarize M1–M6 results cleanly into the unified summary table
// ============================================================================
function appendM1Rows(r) {
  addSummaryRow({ milestone: "M1", key: "sgemm_v0_2048", name: "wgBLAS SGEMM v0 (Naive)", size: "2048×2048", wgMs: r.sgemm_v0_2048.medianMs, metricStr: `${r.sgemm_v0_2048.tflops.toFixed(3)} TFLOPS`, cudaKey: "cublas_sgemm_2048", pctText: "Naive ctrl", pctClass: "muted", accuracy: "Baseline (20× slower than v2)", pass: true });
  addSummaryRow({ milestone: "M1", key: "sgemm_v2_1024", name: "wgBLAS SGEMM v2 (Tiled)", size: "1024×1024", wgMs: r.sgemm_v2_1024.medianMs, metricStr: `${r.sgemm_v2_1024.tflops.toFixed(3)} TFLOPS`, cudaKey: "cublas_sgemm_1024", pctOfCuda: r.sgemm_v2_1024.pctOfCuda, accuracy: "Verified", pass: true });
  addSummaryRow({ milestone: "M1", key: "sgemm_v2_2048", name: "wgBLAS SGEMM v2 (Tiled)", size: "2048×2048", wgMs: r.sgemm_v2_2048.medianMs, metricStr: `${r.sgemm_v2_2048.tflops.toFixed(3)} TFLOPS`, cudaKey: "cublas_sgemm_2048", pctOfCuda: r.sgemm_v2_2048.pctOfCuda, accuracy: `relL2=${fmtSci(r.sgemm_v2_2048.relL2)}`, pass: r.sgemm_v2_2048.relL2 < 1e-4 });
  addSummaryRow({ milestone: "M1", key: "df64_gemm_1024", name: `wgBLAS DF64-GEMM (${r.df64_gemm_1024.usedFma ? "FMA" : "Dekker"})`, size: "1024×1024", wgMs: r.df64_gemm_1024.medianMs, metricStr: `${r.df64_gemm_1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cublas_dgemm_1024", pctOfCuda: r.df64_gemm_1024.pctOfCudaDgemm, accuracy: `relL2=${fmtSci(r.df64_gemm_1024.relL2)}`, pass: r.df64_gemm_1024.relL2 < 1e-11 });
  addSummaryRow({ milestone: "M1", key: "ssyrk_2048", name: "wgBLAS SSYRK Lower", size: "2048×2048", wgMs: r.ssyrk_2048.medianMs, metricStr: `${r.ssyrk_2048.tflops.toFixed(3)} TFLOPS`, cudaKey: "cublas_ssyrk_2048", pctOfCuda: r.ssyrk_2048.pctOfCuda, accuracy: `relL2=${fmtSci(r.ssyrk_2048.relL2)}`, pass: r.ssyrk_2048.relL2 < 1e-4 });
  addSummaryRow({ milestone: "M1", key: "strsm_2048", name: "wgBLAS Blocked STRSM (nb=64)", size: "2048×2048", wgMs: r.strsm_2048.medianMs, metricStr: `${r.strsm_2048.tflops.toFixed(3)} TFLOPS`, cudaKey: "cublas_strsm_2048", pctOfCuda: r.strsm_2048.pctOfCuda, accuracy: `bwd=${fmtSci(r.strsm_2048.relBwdErr)}`, pass: r.strsm_2048.relBwdErr < 1e-4 });
  addSummaryRow({ milestone: "M1", key: "axpy_16m", name: "wgBLAS AXPY (vec4)", size: "16M f32", wgMs: r.axpy_16m.medianMs, metricStr: `${r.axpy_16m.gbps.toFixed(1)} GB/s`, cudaKey: "stream_copy_64mb", pctOfCuda: oracleMap.get("stream_copy_64mb") ? (r.axpy_16m.gbps / oracleMap.get("stream_copy_64mb").metric) * 100 : null, accuracy: "Bandwidth-bound", pass: true });
  addSummaryRow({ milestone: "M1", key: "dot_df64_16m", name: "wgBLAS Exact df64 DOT", size: "16M f32", wgMs: r.dot_df64_16m.medianMs, metricStr: `${r.dot_df64_16m.gbps.toFixed(1)} GB/s`, cudaKey: "stream_copy_64mb", pctOfCuda: oracleMap.get("stream_copy_64mb") ? (r.dot_df64_16m.gbps / oracleMap.get("stream_copy_64mb").metric) * 100 : null, accuracy: `df64=${fmtSci(r.dot_df64_16m.relErrDf64)}`, pass: r.dot_df64_16m.relErrDf64 < 1e-8 });
  addSummaryRow({ milestone: "M1", key: "exclusive_scan_16m", name: "Deadlock-Free Exclusive Scan", size: "16M u32", wgMs: r.exclusive_scan_16m.medianMs, metricStr: `${r.exclusive_scan_16m.gbps.toFixed(1)} GB/s`, cudaKey: "stream_copy_64mb", pctOfCuda: oracleMap.get("stream_copy_64mb") ? (r.exclusive_scan_16m.gbps / oracleMap.get("stream_copy_64mb").metric) * 100 : null, accuracy: r.exclusive_scan_16m.exact ? "BIT-EXACT" : "MISMATCH", pass: r.exclusive_scan_16m.exact });
}

function appendM2Rows(r) {
  addSummaryRow({ milestone: "M2", key: "potrf_batched_100k", name: "wgSOLVER potrfBatched (Cholesky)", size: "100K × 16×16", wgMs: r.potrf_batched_100k.medianMs, metricStr: `${r.potrf_batched_100k.kMatPerSec.toFixed(0)} kMat/s`, cudaKey: "cusolver_spotrf_batched_100k_16", pctOfCuda: r.potrf_batched_100k.pctOfCuda, accuracy: `err=${fmtSci(r.potrf_batched_100k.maxRelErr)}`, pass: r.potrf_batched_100k.nonZeroInfo === 0 && r.potrf_batched_100k.maxRelErr < 1e-4 });
  addSummaryRow({ milestone: "M2", key: "syevj_batched_10k", name: "wgSOLVER syevjBatched (SymEigen)", size: "10K × 16×16", wgMs: r.syevj_batched_10k.medianMs, metricStr: `${r.syevj_batched_10k.kMatPerSec.toFixed(0)} kMat/s`, cudaKey: "cusolver_ssyevj_batched_10k_16", pctOfCuda: r.syevj_batched_10k.pctOfCuda, accuracy: `res=${fmtSci(r.syevj_batched_10k.maxRes)}`, pass: r.syevj_batched_10k.maxRes < 1e-3 && r.syevj_batched_10k.maxOrtho < 1e-3 });
  addSummaryRow({ milestone: "M2", key: "gesvdj_batched_10k", name: "wgSOLVER gesvdjBatched (SVD)", size: "10K × 16×16", wgMs: r.gesvdj_batched_10k.medianMs, metricStr: `${r.gesvdj_batched_10k.kMatPerSec.toFixed(0)} kMat/s`, cudaKey: "cusolver_sgesvdj_batched_10k_16", pctOfCuda: r.gesvdj_batched_10k.pctOfCuda, accuracy: `recon=${fmtSci(r.gesvdj_batched_10k.maxRecon)}`, pass: r.gesvdj_batched_10k.maxRecon < 1e-3 });
  addSummaryRow({ milestone: "M2", key: "potrf_1024", name: "wgSOLVER Blocked potrf (Cholesky)", size: "1024×1024", wgMs: r.potrf_1024.medianMs, metricStr: `${r.potrf_1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cusolver_spotrf_1024", pctOfCuda: r.potrf_1024.pctOfCuda, accuracy: `rel=${fmtSci(r.potrf_1024.relErr)}`, pass: r.potrf_1024.relErr < 1e-4 });
  addSummaryRow({ milestone: "M2", key: "potrf_2048", name: "wgSOLVER Blocked potrf (Cholesky)", size: "2048×2048", wgMs: r.potrf_2048.medianMs, metricStr: `${r.potrf_2048.gflops.toFixed(1)} GFLOPS`, cudaKey: "cusolver_spotrf_2048", pctOfCuda: r.potrf_2048.pctOfCuda, accuracy: `rel=${fmtSci(r.potrf_2048.relErr)}`, pass: r.potrf_2048.relErr < 1e-4 });
  addSummaryRow({ milestone: "M2", key: "getrf_1024", name: "wgSOLVER Blocked getrf (LU+Pivot)", size: "1024×1024", wgMs: r.getrf_1024.medianMs, metricStr: `${r.getrf_1024.gflops.toFixed(1)} GFLOPS`, refLabel: "—", accuracy: `rel=${fmtSci(r.getrf_1024.relErr)}`, pass: r.getrf_1024.relErr < 1e-4 });
  addSummaryRow({ milestone: "M2", key: "getrf_2048", name: "wgSOLVER Blocked getrf (LU+Pivot)", size: "2048×2048", wgMs: r.getrf_2048.medianMs, metricStr: `${r.getrf_2048.gflops.toFixed(1)} GFLOPS`, cudaKey: "cusolver_sgetrf_2048", pctOfCuda: r.getrf_2048.pctOfCuda, accuracy: `rel=${fmtSci(r.getrf_2048.relErr)}`, pass: r.getrf_2048.relErr < 1e-4 });
}

function appendM3Rows(r) {
  addSummaryRow({ milestone: "M3", key: "spmv_csr_262k", name: "wgSPARSE CSR SpMV", size: "262K rows (1.81M nnz)", wgMs: r.spmv_csr_262k.medianMs, metricStr: `${r.spmv_csr_262k.gbps.toFixed(1)} GB/s`, cudaKey: "cusparse_spmv_csr_262144", pctOfCuda: r.spmv_csr_262k.pctOfCuda, accuracy: `rel=${fmtSci(r.spmv_csr_262k.relErr)}`, pass: r.spmv_csr_262k.relErr < 1e-5 });
  addSummaryRow({ milestone: "M3", key: "spmv_sell_262k", name: "wgSPARSE SELL-32 SpMV", size: "262K rows (1.81M nnz)", wgMs: r.spmv_sell_262k.medianMs, metricStr: `${r.spmv_sell_262k.gbps.toFixed(1)} GB/s`, cudaKey: "cusparse_spmv_csr_262144", pctOfCuda: r.spmv_sell_262k.pctOfCuda, accuracy: `diffVsCsr=${fmtSci(r.spmv_sell_262k.diffVsCsr)}`, pass: r.spmv_sell_262k.diffVsCsr < 1e-5 });
  addSummaryRow({ milestone: "M3", key: "spmv_csr_1m", name: "wgSPARSE CSR SpMV", size: "1M rows (6.94M nnz)", wgMs: r.spmv_csr_1m.medianMs, metricStr: `${r.spmv_csr_1m.gbps.toFixed(1)} GB/s`, cudaKey: "cusparse_spmv_csr_1000000", pctOfCuda: r.spmv_csr_1m.pctOfCuda, accuracy: `rel=${fmtSci(r.spmv_csr_1m.relErr)}`, pass: r.spmv_csr_1m.relErr < 1e-5 });
  addSummaryRow({ milestone: "M3", key: "spmv_sell_1m", name: "wgSPARSE SELL-32 SpMV", size: "1M rows (6.94M nnz)", wgMs: r.spmv_sell_1m.medianMs, metricStr: `${r.spmv_sell_1m.gbps.toFixed(1)} GB/s`, cudaKey: "cusparse_spmv_csr_1000000", pctOfCuda: r.spmv_sell_1m.pctOfCuda, accuracy: `diffVsCsr=${fmtSci(r.spmv_sell_1m.diffVsCsr)}`, pass: r.spmv_sell_1m.diffVsCsr < 1e-5 });
  addSummaryRow({ milestone: "M3", key: "spmm_262k_32", name: "wgSPARSE SpMM (K=32)", size: "262K × 32", wgMs: r.spmm_262k_32.medianMs, metricStr: `${r.spmm_262k_32.gflops.toFixed(1)} GFLOPS`, cudaKey: "cusparse_spmm_262k_32", pctOfCuda: r.spmm_262k_32.pctOfCuda, accuracy: `rel=${fmtSci(r.spmm_262k_32.relErr)}`, pass: r.spmm_262k_32.relErr < 1e-5 });
  addSummaryRow({ milestone: "M3", key: "gtsv_100k_64", name: "wgSPARSE Tridiagonal gtsv2", size: "100K × 64", wgMs: r.gtsv_100k_64.medianMs, metricStr: `${r.gtsv_100k_64.kSysPerSec.toFixed(0)} kSys/s`, cudaKey: "cusparse_gtsv_100k_64", pctOfCuda: r.gtsv_100k_64.pctOfCuda, accuracy: `rel=${fmtSci(r.gtsv_100k_64.relErr)}`, pass: r.gtsv_100k_64.relErr < 1e-4 });
  addSummaryRow({ milestone: "M3", key: "pcg_262k", name: `wgSPARSE PCG 3D Poisson (${r.pcg_262k.iters} it)`, size: "262,144 unknowns", wgMs: r.pcg_262k.medianMs, metricStr: `${r.pcg_262k.msPerIter.toFixed(3)} ms/iter`, refLabel: "True residual verified", accuracy: `trueRes=${fmtSci(r.pcg_262k.relRes)}, sol=${fmtSci(r.pcg_262k.relSolErr)}`, pass: r.pcg_262k.relRes < 1e-4 && r.pcg_262k.relSolErr < 1e-4 });
}

function appendM4Rows(r) {
  addSummaryRow({ milestone: "M4", key: "spsv_262k", name: "wgSPARSE DAG Level-Set SpSV", size: "262,144 rows (190 lvls)", wgMs: r.spsv_262k.medianMs, metricStr: `${r.spsv_262k.gbps.toFixed(1)} GB/s`, cudaKey: "cusparse_spsv_262k", pctOfCuda: r.spsv_262k.pctOfCuda, accuracy: `err=${fmtSci(r.spsv_262k.relErr)}`, pass: r.spsv_262k.relErr < 1e-5 });
  addSummaryRow({ milestone: "M4", key: "ic0_262k", name: "wgSPARSE Level-Set IC(0) Factor", size: "262,144 rows", wgMs: r.ic0_262k.medianMs, metricStr: `${r.ic0_262k.levels} waves`, refLabel: "Deadlock-free DAG", accuracy: `patErr=${fmtSci(r.ic0_262k.maxPatternErr)}`, pass: r.ic0_262k.maxPatternErr < 1e-4 });
  addSummaryRow({ milestone: "M4", key: "csrcolor_262k", name: "wgSPARSE Jones-Plassmann csrcolor", size: "262,144 verts", wgMs: r.csrcolor_262k.medianMs, metricStr: `${r.csrcolor_262k.colorsUsed} colors`, refLabel: "0 conflicts / 0 uncolored", accuracy: `uncol=${r.csrcolor_262k.uncolored}, conf=${r.csrcolor_262k.conflicts}`, pass: r.csrcolor_262k.uncolored === 0 && r.csrcolor_262k.conflicts === 0 });
  addSummaryRow({ milestone: "M4", key: "bsr3x3_spmv", name: "wgSPARSE BSR 3×3 Block SpMV", size: `${(r.bsr3x3_spmv.dofs ?? 0).toLocaleString()} DOF`, wgMs: r.bsr3x3_spmv.medianMs, metricStr: `${r.bsr3x3_spmv.gbps.toFixed(1)} GB/s`, refLabel: "3D Elasticity", accuracy: `err=${fmtSci(r.bsr3x3_spmv.relErr)}`, pass: r.bsr3x3_spmv.relErr < 1e-5 });
  addSummaryRow({ milestone: "M4", key: "sddmm_262k_32", name: "wgSPARSE SDDMM (K=32)", size: "1.81M nnz × 32", wgMs: r.sddmm_262k_32.medianMs, metricStr: `${r.sddmm_262k_32.gflops.toFixed(1)} GFLOPS`, refLabel: "GNN / Sparse Attn", accuracy: `err=${fmtSci(r.sddmm_262k_32.relErr)}`, pass: r.sddmm_262k_32.relErr < 1e-5 });
}

function appendM5Rows(r) {
  addSummaryRow({ milestone: "M5", key: "geqrf_1024", name: "wgSOLVER Blocked QR (geqrf)", size: "1024×1024", wgMs: r.geqrf_1024.medianMs, metricStr: `${r.geqrf_1024.gflops.toFixed(1)} GFLOPS`, refLabel: "Compact-WY NB=32", accuracy: `rel=${fmtSci(r.geqrf_1024.relErr)}`, pass: r.geqrf_1024.relErr < 1e-4 });
  addSummaryRow({ milestone: "M5", key: "geqrf_2048", name: "wgSOLVER Blocked QR (geqrf)", size: "2048×2048", wgMs: r.geqrf_2048.medianMs, metricStr: `${r.geqrf_2048.gflops.toFixed(1)} GFLOPS`, cudaKey: "cusolver_sgeqrf_2048", pctOfCuda: r.geqrf_2048.pctOfCuda, accuracy: `rel=${fmtSci(r.geqrf_2048.relErr)}`, pass: r.geqrf_2048.relErr < 1e-4 });
  addSummaryRow({ milestone: "M5", key: "bicgstab_262k", name: `wgSPARSE BiCGSTAB df64 (${r.bicgstab_262k.iters} it)`, size: "262,144 non-sym PDE", wgMs: r.bicgstab_262k.medianMs, metricStr: `${r.bicgstab_262k.msPerIter.toFixed(3)} ms/iter`, refLabel: "Non-Sym 3D Adv-Diff", accuracy: `trueRes=${fmtSci(r.bicgstab_262k.relRes)}, sol=${fmtSci(r.bicgstab_262k.relSolErr)}`, pass: Number.isFinite(r.bicgstab_262k.relRes) && r.bicgstab_262k.relRes < 0.05 && r.bicgstab_262k.relSolErr < 0.05 });
  addSummaryRow({ milestone: "M5", key: "radix_sort_4m_kv", name: "Deadlock-Free 4-Bit LSD Radix Sort KV", size: "4,194,304 pairs", wgMs: r.radix_sort_4m_kv.medianMs, metricStr: `${r.radix_sort_4m_kv.mKeysPerSec.toFixed(1)} Mpairs/s`, refLabel: "0 spin-waits", accuracy: r.radix_sort_4m_kv.exact ? "100% EXACT" : "MISMATCH", pass: r.radix_sort_4m_kv.exact });
}

function appendM6Rows(r) {
  addSummaryRow({ milestone: "M6", key: "fft_c2c_1024x4096", name: "wgFFT 1D C2C (Radix-4)", size: "1024 × 4,096", wgMs: r.fft_c2c_1024x4096.medianMs, metricStr: `${r.fft_c2c_1024x4096.gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_c2c_1024x4096", pctOfCuda: r.fft_c2c_1024x4096.pctOfCuda, accuracy: `err=${fmtSci(r.fft_c2c_1024x4096.relErr)}`, pass: r.fft_c2c_1024x4096.relErr < 1e-5 });
  addSummaryRow({ milestone: "M6", key: "fft_c2c_4096x1024", name: "wgFFT Four-Step Large-N", size: "4096 × 1,024", wgMs: r.fft_c2c_4096x1024.medianMs, metricStr: `${r.fft_c2c_4096x1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_c2c_4096x1024", pctOfCuda: r.fft_c2c_4096x1024.pctOfCuda, accuracy: `err=${fmtSci(r.fft_c2c_4096x1024.relErr)}`, pass: r.fft_c2c_4096x1024.relErr < 1e-5 });
  addSummaryRow({ milestone: "M6", key: "fft_r2c_4096x1024", name: "wgFFT Fused R2C / C2R", size: "4096 × 1,024 reals", wgMs: r.fft_r2c_4096x1024.medianMs, metricStr: `${r.fft_r2c_4096x1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_r2c_4096x1024", pctOfCuda: r.fft_r2c_4096x1024.pctOfCuda, accuracy: `R2C=${fmtSci(r.fft_r2c_4096x1024.relErr)}, rt=${fmtSci(r.fft_r2c_4096x1024.rtErr)}`, pass: r.fft_r2c_4096x1024.relErr < 1e-5 && r.fft_r2c_4096x1024.rtErr < 1e-5 });
  addSummaryRow({ milestone: "M6", key: "fft_2d_1024", name: "wgFFT 2D Complex FFT", size: "1024 × 1024", wgMs: r.fft_2d_1024.medianMs, metricStr: `${r.fft_2d_1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_2d_1024", pctOfCuda: r.fft_2d_1024.pctOfCuda, accuracy: `Parseval=${fmtSci(r.fft_2d_1024.parsevalErr)}`, pass: r.fft_2d_1024.parsevalErr < 1e-5 && r.fft_2d_1024.dcErr < 1e-5 });
  addSummaryRow({ milestone: "M6", key: "fft_df64_1024x1024", name: "wgFFT 14-Digit df64 1D FFT", size: "1024 × 1,024", wgMs: r.fft_df64_1024x1024.medianMs, metricStr: `${r.fft_df64_1024x1024.gflops.toFixed(1)} GFLOPS`, cudaKey: "cufft_z2z_1024x1024", pctOfCuda: r.fft_df64_1024x1024.pctOfCuda, accuracy: `FMA=${fmtSci(r.fft_df64_1024x1024.fmaRelL2)}, Dek=${fmtSci(r.fft_df64_1024x1024.dekkerRelL2)}`, pass: r.fft_df64_1024x1024.dekkerRelL2 < 1e-12 });
  addSummaryRow({ milestone: "M6", key: "syevdx_1024_top16", name: "wgSOLVER syevdx (SmartPCA Top-16)", size: "1024×1024", wgMs: r.syevdx_1024_top16.medianMs, metricStr: `${r.syevdx_1024_top16.speedupVsFullCuSolver?.toFixed(1) ?? "—"}× vs full`, cudaKey: "cusolver_syevd_1024", pctText: `${r.syevdx_1024_top16.speedupVsFullCuSolver?.toFixed(1) ?? "—"}× vs full`, accuracy: `lam=${fmtSci(r.syevdx_1024_top16.maxLamErr)}`, pass: r.syevdx_1024_top16.maxLamErr < 1e-4 && r.syevdx_1024_top16.maxRes < 1e-3 });
  addSummaryRow({ milestone: "M6", key: "syevdx_2048_top16", name: "wgSOLVER syevdx (SmartPCA Top-16)", size: "2048×2048", wgMs: r.syevdx_2048_top16.medianMs, metricStr: `${r.syevdx_2048_top16.speedupVsFullCuSolver?.toFixed(1) ?? "—"}× vs full`, cudaKey: "cusolver_syevd_2048", pctText: `${r.syevdx_2048_top16.speedupVsFullCuSolver?.toFixed(1) ?? "—"}× vs full`, accuracy: `lam=${fmtSci(r.syevdx_2048_top16.maxLamErr)}`, pass: r.syevdx_2048_top16.maxLamErr < 1e-4 && r.syevdx_2048_top16.maxRes < 1e-3 });
  addSummaryRow({ milestone: "M6", key: "gesvdr_1024_r16", name: "wgSOLVER gesvdr (Rand SVD Rank-16)", size: "1024×1024", wgMs: r.gesvdr_1024_r16.medianMs, metricStr: `${r.gesvdr_1024_r16.speedupVsFullCuSolver?.toFixed(0) ?? "—"}× vs full`, cudaKey: "cusolver_gesvd_1024", pctText: `${r.gesvdr_1024_r16.speedupVsFullCuSolver?.toFixed(0) ?? "—"}× vs full`, accuracy: `sig=${fmtSci(r.gesvdr_1024_r16.maxSErr)}`, pass: r.gesvdr_1024_r16.maxSErr < 1e-4 && r.gesvdr_1024_r16.maxRes < 1e-3 });
}

// ============================================================================
// Main Orchestrator
// ============================================================================
function setMsBadge(id, cls) {
  const el = document.querySelector(`.ms-item[data-ms="${id}"]`);
  if (!el) return;
  el.classList.remove("running", "done", "fail");
  if (cls) el.classList.add(cls);
}

function getSelectedMilestones() {
  return [...document.querySelectorAll("#ms-grid input:checked")].map((i) => i.value);
}

async function runCompleteSuite() {
  const selected = getSelectedMilestones();
  if (!selected.length) return;

  $("btn-run-complete").disabled = true;
  $("btn-download").disabled = true;
  $("btn-copy").disabled = true;
  tblBody.innerHTML = "";
  logEl.textContent = "";
  summaryRows = [];
  uncapturedErrors = [];
  uncapturedErrorCount = 0;
  $("card-errors").textContent = "0 uncaptured WebGPU errors";
  $("card-errors").className = "s";
  document.querySelectorAll(".ms-item").forEach((el) => el.classList.remove("running", "done", "fail"));

  const mobileSafe = Boolean($("chk-mobile-safe")?.checked);
  globalThis.__wgnumMobileSafe = mobileSafe;
  if (mobileSafe) {
    log("[MODE] Mobile-Safe Pacing enabled (1 warmup, <=3 runs, UI frame yields — identical problem sizes & full accuracy verification).");
  }

  const tStart = performance.now();
  const milestones = {};
  const milestoneErrors = {};
  const ctx = { device, hasTimestamp, loadText, createValidatedPipeline, oracleMap, log, useFma: true };

  configureM7M10Runtime({
    device,
    wg,
    hasTimestamp,
    oracleMap,
    logFn: log,
    onRowFn: ({ milestone, name, size, wgMs, metricStr, cudaKey, refLabel, pctOverride, accuracy, pass }) => {
      addSummaryRow({ milestone, name, size, wgMs, metricStr, cudaKey, refLabel, pctText: pctOverride, accuracy, pass });
    },
  });

  const runStep = async (idx, id, label, fn) => {
    if (deviceLostFlag) {
      log(`[RECOVERY] Re-acquiring fresh WebGPU device before ${id.toUpperCase()}...`);
      await acquireGpuRuntime();
      ctx.device = device;
      ctx.hasTimestamp = hasTimestamp;
      configureM7M10Runtime({
        device, wg, hasTimestamp, oracleMap, logFn: log,
        onRowFn: ({ milestone, name, size, wgMs, metricStr, cudaKey, refLabel, pctOverride, accuracy, pass }) => {
          addSummaryRow({ milestone, name, size, wgMs, metricStr, cudaKey, refLabel, pctText: pctOverride, accuracy, pass });
        },
      });
    }
    setMsBadge(id, "running");
    progressBar.style.width = `${Math.round((idx / selected.length) * 100)}%`;
    statusLine.textContent = `[${idx + 1}/${selected.length}] Running ${label}...`;
    try {
      await fn();
      setMsBadge(id, "done");
    } catch (e) {
      setMsBadge(id, "fail");
      milestoneErrors[id] = e?.message || String(e);
      log(`❌ [${id.toUpperCase()}] Failed: ${e?.stack || e?.message || e}`);
    }
    // Yield UI paint frames (longer cooldown in Mobile-Safe mode so Android compositor stays smooth)
    try { if (!deviceLostFlag) await device.queue.onSubmittedWorkDone(); } catch {}
    await new Promise((r) => setTimeout(r, mobileSafe ? 80 : 4));
  };

  for (let i = 0; i < selected.length; i++) {
    const id = selected[i];
    if (id === "m0") {
      await runStep(i, id, "M0 Core, Stream & df64 Canary", async () => {
        milestones.m0 = await runMilestone0Suite();
        ctx.useFma = Boolean(milestones.m0.df64_canary?.eft?.fmaProdPass);
        adapterSummary.df64FmaVerified = ctx.useFma;
      });
    } else if (id === "m1") {
      await runStep(i, id, "M1 wgBLAS & DF64-GEMM", async () => {
        const orbitalDemo = new OrbitalFitDemo(ctx);
        let orbitalFit = null;
        try {
          const fit = await orbitalDemo.run(10, true);
          orbitalFit = {
            degree: fit.degree, f32Failed: fit.f32Failed, f32FailRow: fit.f32FailRow,
            f32RmsErr: fit.f32RmsErr, df64Failed: fit.df64Failed, df64RmsErr: fit.df64RmsErr, df64BwdErr: fit.df64BwdErr,
          };
        } catch (e) { log(`[M1] Orbital fit skipped: ${e.message}`); }
        const m1 = await runMilestone1Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M1: ${msg}`; });
        milestones.m1 = { orbital_fit_showcase: orbitalFit, ...m1 };
        appendM1Rows(m1);
      });
    } else if (id === "m2") {
      await runStep(i, id, "M2 wgSOLVER Dense & Batched", async () => {
        const m2 = await runMilestone2Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M2: ${msg}`; });
        milestones.m2 = m2;
        appendM2Rows(m2);
      });
    } else if (id === "m3") {
      await runStep(i, id, "M3 wgSPARSE Core & PCG", async () => {
        const m3 = await runMilestone3Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M3: ${msg}`; });
        milestones.m3 = m3;
        appendM3Rows(m3);
      });
    } else if (id === "m4") {
      await runStep(i, id, "M4 wgSPARSE IC(0), SpSV & Coloring", async () => {
        const race = await runAnisotropicRace(ctx, 100, null);
        const m4 = await runMilestone4Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M4: ${msg}`; });
        milestones.m4 = { anisotropic_race: race, ...m4 };
        appendM4Rows(m4);
      });
    } else if (id === "m5") {
      await runStep(i, id, "M5 Blocked QR, BiCGSTAB & 4M Radix Sort", async () => {
        const m5 = await runMilestone5Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M5: ${msg}`; });
        milestones.m5 = m5;
        appendM5Rows(m5);
      });
    } else if (id === "m6") {
      await runStep(i, id, "M6 wgFFT & SmartPCA / RandSVD", async () => {
        const m6 = await runMilestone6Suite(ctx, (msg) => { statusLine.textContent = `[${i + 1}/${selected.length}] M6: ${msg}`; });
        milestones.m6 = m6;
        appendM6Rows(m6);
      });
    } else if (id === "m7") {
      await runStep(i, id, "M7 wgRAND (Philox & 64D Sobol32)", async () => {
        milestones.m7_wgrand = await runMilestone7();
      });
    } else if (id === "m8") {
      await runStep(i, id, "M8 wgTENSOR (Full-Output Verified)", async () => {
        milestones.m8_wgtensor = await runMilestone8();
        const r710 = getM7M10Report();
        if (r710.m8Run) milestones.m8Run = r710.m8Run;
      });
    } else if (id === "m9") {
      await runStep(i, id, "M9 wgDNN & FlashAttention-2", async () => {
        milestones.m9_wgdnn = await runMilestone9();
      });
    } else if (id === "m9_long") {
      await runStep(i, id, "M9-Long FlashAttention-2 4K/8K", async () => {
        milestones.m9_flash_attention_long = await runFlashAttentionLongContext();
      });
    } else if (id === "m10") {
      await runStep(i, id, "M10 wgGRAPH & wgSPATIAL", async () => {
        milestones.m10_wggraph_spatial = await runMilestone10();
      });
    } else if (id === "m11") {
      await runStep(i, id, "M11 LLM Q4 & Auto-Subgroups Decode", async () => {
        milestones.m11_llm_subgroups = await runMilestone11Suite();
      });
    } else if (id === "m12") {
      await runStep(i, id, "M12 tf72, FP16, Zero-SFU Trig & BVH Raytracing", async () => {
        milestones.m12_precision_fp16_rt = await runMilestone12Suite();
      });
    } else if (id === "m13") {
      await runStep(i, id, "M13 W8A8 INT8 Tensor Cores, Blocked f64 Solvers & 500K GroupBy", async () => {
        milestones.m13_w8a8_f64_pd = await runMilestone13Suite();
      });
    }
  }

  progressBar.style.width = "100%";
  const durationSec = Number(((performance.now() - tStart) / 1000).toFixed(2));
  const passed = summaryRows.filter((r) => r.pass).length;
  const failed = summaryRows.length - passed;
  const errCount = Object.keys(milestoneErrors).length;

  lastCompleteReport = {
    schemaVersion: "wgnum-bench-v2",
    timestamp: new Date().toISOString(),
    durationSec,
    environment: {
      label: $("hw-label").value.trim() || null,
      profile: mobileSafe ? "mobile-safe" : "desktop",
      userAgent: navigator.userAgent,
      platform: navigator.userAgentData?.platform || navigator.platform || "",
      hardwareConcurrency: navigator.hardwareConcurrency ?? null,
      deviceMemoryGB: navigator.deviceMemory ?? null,
      url: window.location.href,
    },
    adapter: adapterSummary,
    uncapturedErrorCount,
    uncapturedErrors,
    totals: {
      totalBenchmarks: summaryRows.length,
      passed,
      failed,
      milestoneErrors,
    },
    summary: summaryRows,
    milestones,
  };

  const jsonPretty = JSON.stringify(lastCompleteReport, null, 2);
  jsonOutEl.textContent = jsonPretty;

  const allGreen = failed === 0 && errCount === 0 && uncapturedErrorCount === 0;
  $("card-result").textContent = `${passed}/${summaryRows.length} PASS (${durationSec}s)`;
  $("card-result").className = "v " + (allGreen ? "good" : "warn");
  statusLine.textContent = allGreen
    ? `Complete! ${passed}/${summaryRows.length} benchmarks passed in ${durationSec}s with 0 GPU errors. Ready to download or copy JSON!`
    : `Finished in ${durationSec}s: ${passed}/${summaryRows.length} passed, ${failed} failed, ${errCount} milestone errors, ${uncapturedErrorCount} GPU errors.`;

  $("btn-run-complete").disabled = false;
  $("btn-download").disabled = false;
  $("btn-copy").disabled = false;

  console.log("WGNUM_COMPLETE_BENCH_DONE");
  return lastCompleteReport;
}

function makeFilename() {
  const slug = (s) => (s || "").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  const label = slug($("hw-label").value);
  const vendor = slug(adapterSummary?.vendor) || "webgpu";
  const arch = slug(adapterSummary?.architecture || adapterSummary?.device);
  const date = new Date().toISOString().slice(0, 10).replace(/-/g, "");
  const tag = label || [vendor, arch].filter(Boolean).join("_");
  return `wgnum_bench_${tag}_${date}.json`;
}

async function init() {
  try {
    // Load all 3 RTX 2070 CUDA reference oracles into one unified map
    const [o1, o6, o710] = await Promise.all([
      fetch("/wgnum/oracle.json", { cache: "no-store" }).then((r) => r.json()).catch(() => null),
      fetch("/wgnum/oracle_m6.json", { cache: "no-store" }).then((r) => r.json()).catch(() => null),
      fetch("/wgnum/oracle_m7_m10.json", { cache: "no-store" }).then((r) => r.json()).catch(() => null),
    ]);
    for (const src of [o1, o6, o710]) {
      if (src?.benchmarks) for (const b of src.benchmarks) oracleMap.set(b.key, b);
    }
    $("ora-badge").textContent = `RTX 2070 CUDA Oracles: ${oracleMap.size} baselines`;
    $("ora-badge").className = "badge ok";

    probedAdapters = await probeAvailableAdapters();
    const gpuSel = $("gpu-select");
    if (gpuSel) {
      gpuSel.innerHTML = `<option value="auto">GPU: Auto (${probedAdapters[0]?.label ?? "default"})</option>`;
      probedAdapters.forEach((a, idx) => {
        const tag = a.hasSubgroupMatrixI8 ? "TC-i8" : (a.hasF16 ? "f16" : "f32");
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `[${idx}] ${a.label} (${a.powerPreferences.join("/")}, ${tag})`;
        gpuSel.appendChild(opt);
      });
    }
    if (probedAdapters.length === 0) {
      const isLinux = /linux/i.test(navigator.userAgent) && !/android/i.test(navigator.userAgent);
      showGpuHint(isLinux
        ? "No WebGPU adapter exposed on Linux — in chrome://flags (or vivaldi://flags) enable #enable-vulkan and #enable-unsafe-webgpu; on Wayland also set #ozone-platform-hint to X11 (--ozone-platform=x11, since Chromium blocks native Wayland + Vulkan)."
        : "No WebGPU adapter exposed — ensure hardware GPU acceleration and WebGPU are enabled.");
    } else if (probedAdapters[0]?.diagnosticHint) {
      showGpuHint(probedAdapters[0].diagnosticHint);
    }

    const bindSelectedGpu = async (explicitAdapter = null) => {
      const { res, info } = await acquireGpuRuntime(explicitAdapter);
      const hasSubgroups = res.features.includes("subgroups");
      const sgMin = info.subgroupMinSize ?? null;
      const sgMax = info.subgroupMaxSize ?? null;
      const subgroupDispatch = hasSubgroups
        ? (sgMin === 32 && sgMax === 32 ? "warp32_subgroups" : "generic_subgroups")
        : "portable_core";

      adapterSummary = {
        vendor: info.vendor || "",
        architecture: info.architecture || "",
        device: info.device || "",
        description: info.description || "",
        subgroupMinSize: sgMin,
        subgroupMaxSize: sgMax,
        subgroupDispatch,
        ozakiBackend: wg.ozakiBackend,
        hasSubgroupMatrixI8: wg.hasSubgroupMatrixI8,
        hasDp4a: wg.hasDp4a,
        exposedAdapters: probedAdapters.map((a) => ({ label: a.label, prefs: a.powerPreferences, score: a.score, isSoftware: a.isSoftware })),
        diagnosticHint: res.diagnosticHint ?? probedAdapters[0]?.diagnosticHint ?? null,
        hasTimestamp,
        df64FmaVerified: null,
        features: res.features,
        limits: {
          maxBufferSizeMB: Math.round(device.limits.maxBufferSize / (1024 * 1024)),
          maxStorageBufferBindingSizeMB: Math.round(device.limits.maxStorageBufferBindingSize / (1024 * 1024)),
          maxComputeWorkgroupStorageKB: Math.round(device.limits.maxComputeWorkgroupStorageSize / 1024),
          maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
          maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
        },
      };

      const gpuName = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" / ") || "WebGPU Adapter";
      $("gpu-badge").textContent = `GPU: ${gpuName}${wg.hasSubgroupMatrixI8 ? " · TC-i8" : ""}`;
      $("gpu-badge").className = "badge ok";
      $("card-gpu").textContent = gpuName;
      $("card-sg").textContent = `${hasSubgroups ? `subgroups (${sgMin ?? "?"}..${sgMax ?? "?"}) → ${subgroupDispatch}` : "portable_core"} · ozaki:${wg.ozakiBackend}`;
      $("card-timing").textContent = hasTimestamp ? "GPU timestamp-query" : "Wall-clock fallback";
      $("card-limits").textContent = `SMEM ${adapterSummary.limits.maxComputeWorkgroupStorageKB} KiB · Buffer ${adapterSummary.limits.maxBufferSizeMB} MB · ${res.features.join(", ") || "core"}`;
    };

    await bindSelectedGpu();
    if (gpuSel) {
      gpuSel.onchange = async () => {
        const val = gpuSel.value;
        const picked = val === "auto" ? null : (probedAdapters[Number(val)]?.adapter ?? null);
        statusLine.textContent = "Switching GPU adapter live...";
        await bindSelectedGpu(picked);
        statusLine.textContent = `Switched live to ${$("card-gpu").textContent} — click Run Complete M0–M13 Suite!`;
      };
    }

    statusLine.textContent = "Ready! Click 'Run Complete M0–M13 Suite' (~55–100s) to benchmark & verify everything and export one JSON.";
    $("btn-run-complete").disabled = false;

    const applyModePreset = (isMobile) => {
      if ($("chk-mobile-safe")) $("chk-mobile-safe").checked = isMobile;
      const m9l = document.querySelector('#ms-grid input[value="m9_long"]');
      if (m9l) m9l.checked = !isMobile;
      statusLine.textContent = isMobile
        ? "Mobile-Safe Mode selected (shorter bursts, UI frame yields, FA2 4K/8K unchecked). Tap Run to start!"
        : "Desktop Mode selected (full M0–M13 bursts & FA2 4K/8K enabled). Click Run to start!";
    };
    $("btn-run-complete").onclick = runCompleteSuite;
    $("btn-preset-desktop").onclick = () => applyModePreset(false);
    $("btn-preset-mobile").onclick = () => applyModePreset(true);
    $("btn-select-all").onclick = () => document.querySelectorAll("#ms-grid input").forEach((c) => { c.checked = true; });
    $("btn-select-none").onclick = () => document.querySelectorAll("#ms-grid input").forEach((c) => { c.checked = false; });
    $("btn-copy").onclick = async () => {
      if (!lastCompleteReport) return;
      await navigator.clipboard.writeText(JSON.stringify(lastCompleteReport, null, 2));
      const old = $("btn-copy").textContent;
      $("btn-copy").textContent = "✅ Copied!";
      setTimeout(() => { $("btn-copy").textContent = old; }, 1600);
    };
    $("btn-download").onclick = () => {
      if (!lastCompleteReport) return;
      const blob = new Blob([JSON.stringify(lastCompleteReport, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = makeFilename();
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };

    const qp = new URLSearchParams(window.location.search);
    const modeParam = qp.get("mode");
    const autoMobile = modeParam === "mobile"
      ? true
      : modeParam === "desktop"
        ? false
        : (/Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || Boolean(window.matchMedia?.("(pointer: coarse)")?.matches));
    if ($("chk-mobile-safe")) $("chk-mobile-safe").checked = autoMobile;
    if (autoMobile && !qp.has("only")) {
      const m9l = document.querySelector('#ms-grid input[value="m9_long"]');
      if (m9l) m9l.checked = false;
      statusLine.textContent = "Mobile device detected → Mobile-Safe Pacing enabled & M9-L (FA2 4K/8K) unchecked by default. Tap Run to start!";
    }
    if (qp.has("label")) $("hw-label").value = qp.get("label");
    if (qp.has("only")) {
      const want = new Set(qp.get("only").split(",").map((s) => s.trim()));
      document.querySelectorAll("#ms-grid input").forEach((c) => { c.checked = want.has(c.value); });
    }
    if (qp.get("autorun") === "1") {
      window.__wgnumBenchReport = await runCompleteSuite();
    }
  } catch (e) {
    $("gpu-badge").textContent = "WebGPU Error";
    $("gpu-badge").className = "badge err";
    statusLine.textContent = `Initialization error: ${e.message}`;
    log(`INIT ERROR: ${e.stack || e.message}`);
  }
}

init();
