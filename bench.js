// ============================================================================
// wgnum — Unified Cross-Vendor Hardware Benchmark Runner (Milestones 0–11)
//   Runs every benchmark across M0..M10 + FlashAttention-2 4K/8K + M11 LLM
//   Q4/Subgroups Decode in a single click, verifies numerical accuracy on the
//   target GPU, and exports ONE clean self-contained JSON report for sharing
//   across NVIDIA, AMD, Intel, Apple Silicon, and Qualcomm adapters.
// ============================================================================

import { requestOptimalDevice, createWgNum } from "/wgnum/sdk/index.js";
import { OrbitalFitDemo, runMilestone1Suite } from "/wgnum/m1.js";
import { runMilestone2Suite } from "/wgnum/m2.js";
import { runMilestone3Suite } from "/wgnum/m3.js";
import { runAnisotropicRace, runMilestone4Suite } from "/wgnum/m4.js";
import { runMilestone5Suite } from "/wgnum/m5.js";
import { runMilestone6Suite } from "/wgnum/m6.js";
import {
  configureM7M10Runtime,
  getM7M10Report,
  runMilestone7,
  runMilestone8,
  runMilestone9,
  runFlashAttentionLongContext,
  runMilestone10,
} from "/wgnum/m7_m10.js";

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

function f32ToF16Bits(val) {
  const f32 = new Float32Array([val]);
  const u32 = new Uint32Array(f32.buffer)[0];
  const sign = (u32 >>> 16) & 0x8000;
  let exp = ((u32 >>> 23) & 0xff) - 127 + 15;
  let mant = u32 & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function packF16Pair(lo, hi) {
  return (f32ToF16Bits(lo) | (f32ToF16Bits(hi) << 16)) >>> 0;
}

function f16BitsToF32(h) {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

let device = null;
let adapter = null;
let wg = null;
let hasTimestamp = false;
let deviceLostFlag = false;
let adapterSummary = null;
let oracleMap = new Map();
let uncapturedErrors = [];
let lastCompleteReport = null;
let summaryRows = [];

async function acquireGpuRuntime() {
  const res = await requestOptimalDevice();
  adapter = res.adapter;
  device = res.device;
  hasTimestamp = res.features.includes("timestamp-query");
  deviceLostFlag = false;
  const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {}) || {};
  wg = createWgNum(device, { shaderBaseUrl: "/wgnum/shaders", adapterInfo: info });
  device.addEventListener("uncapturederror", (e) => {
    const msg = e.error?.message || String(e.error);
    uncapturedErrors.push(msg);
    $("card-errors").textContent = `${uncapturedErrors.length} uncaptured WebGPU error(s)!`;
    $("card-errors").className = "s err";
    log(`[GPU ERROR] ${msg}`);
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

  const allGreen = failed === 0 && errCount === 0 && uncapturedErrors.length === 0;
  $("card-result").textContent = `${passed}/${summaryRows.length} PASS (${durationSec}s)`;
  $("card-result").className = "v " + (allGreen ? "good" : "warn");
  statusLine.textContent = allGreen
    ? `Complete! ${passed}/${summaryRows.length} benchmarks passed in ${durationSec}s with 0 GPU errors. Ready to download or copy JSON!`
    : `Finished in ${durationSec}s: ${passed}/${summaryRows.length} passed, ${failed} failed, ${errCount} milestone errors, ${uncapturedErrors.length} GPU errors.`;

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

    const { res, info } = await acquireGpuRuntime();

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
    $("gpu-badge").textContent = `GPU: ${gpuName}`;
    $("gpu-badge").className = "badge ok";
    $("card-gpu").textContent = gpuName;
    $("card-sg").textContent = hasSubgroups
      ? `subgroups (${sgMin ?? "?"}..${sgMax ?? "?"}) → ${subgroupDispatch}`
      : `no subgroups → portable_core`;
    $("card-timing").textContent = hasTimestamp ? "GPU timestamp-query" : "Wall-clock fallback";
    $("card-limits").textContent = `SMEM ${adapterSummary.limits.maxComputeWorkgroupStorageKB} KiB · Buffer ${adapterSummary.limits.maxBufferSizeMB} MB · ${res.features.join(", ") || "core"}`;

    statusLine.textContent = "Ready! Click 'Run Complete M0–M11 Suite' (~45–90s) to benchmark & verify everything and export one JSON.";
    $("btn-run-complete").disabled = false;

    $("btn-run-complete").onclick = runCompleteSuite;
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
