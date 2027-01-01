// ============================================================================
// @suzuenhasa/wgnum/np — High-Level NumPy-Style GPU Array Runtime (`WgArray`)
// ============================================================================
// Zero-dependency array-first frontend over `@suzuenhasa/wgnum`:
//   - `WgArray` (`NDArray`) with ref-counted views & multi-precision dtypes:
//       "f32", "f64" (zero-copy Float64Array soft_f64 + Ozaki!), "f16" (shader-f16),
//       "df64" (48-bit), "tf72" (72-bit > float64), "c64" (complex f32), "u32", "i32"
//   - `np.tidy(fn)` & `np.keep(x)` VRAM leak-free scopes (sync & async!)
//   - Automatic command batching: chained ops queue synchronously and flush in
//     ONE `GPUCommandEncoder` / `queue.submit()` on `.toArray()`, `.item()`, or `flush()`
//   - Full `np` core + `np.linalg` + `np.fft` + `np.random` with BOTH camelCase
//     and Python snake_case aliases!
// ============================================================================

import {
  requestOptimalDevice,
  createWgNum,
  packDf64Array,
  unpackDf64Array,
  packF16Array,
  unpackF16Array,
  packTf72Array,
  unpackTf72Array,
  tf72ToDecimal,
  buildDf64FftTwiddles,
  parseEinsumPlan,
} from "./index.js";

const SU = 0x80 | 0x04 | 0x08; // GPUBufferUsage.STORAGE | COPY_SRC | COPY_DST (works in mock tests too)

export const DTYPE_INFO = Object.freeze({
  f32:  { bytes: 4, components: 1, Ctor: Float32Array },
  f64:  { bytes: 8, components: 1, Ctor: Float64Array },
  f16:  { bytes: 2, components: 1, Ctor: Uint16Array },
  df64: { bytes: 8, components: 2, Ctor: Float32Array },
  tf72: { bytes: 16, components: 4, Ctor: Float32Array },
  c64:  { bytes: 8, components: 2, Ctor: Float32Array },
  u32:  { bytes: 4, components: 1, Ctor: Uint32Array },
  i32:  { bytes: 4, components: 1, Ctor: Int32Array },
});

export const UNARY_OP = Object.freeze({
  neg: 0, abs: 1, sqrt: 2, rsqrt: 3, square: 4, recip: 5,
  exp: 6, exp2: 7, expm1: 8, log: 9, log2: 10, log10: 11, log1p: 12,
  floor: 13, ceil: 14, round: 15, trunc: 16, sign: 17, clip: 18,
  sinh: 19, cosh: 20, tanh: 21, asinh: 22, acosh: 23, atanh: 24,
  erf: 25, erfc: 26, expit: 27, gammaln: 28, powScalar: 29, mulAddScalar: 30,
  realToC64: 31, c64Real: 32, c64Imag: 33, c64Abs: 34, c64Conj: 35,
});

export const BINARY_OP = Object.freeze({
  add: 0, sub: 1, mul: 2, div: 3, pow: 4, mod: 5, maximum: 6, minimum: 7,
  equal: 8, notEqual: 9, less: 10, lessEqual: 11, greater: 12, greaterEqual: 13,
  where: 14, cmul: 15, cmulConjB: 16,
});

export function shapeSize(shape) {
  let n = 1;
  for (let i = 0; i < shape.length; i++) {
    const d = shape[i];
    if (!Number.isInteger(d) || d < 0) throw new RangeError(`Invalid shape dimension: ${d}`);
    n *= d;
  }
  return n;
}

export function computeStrides(shape) {
  const rank = shape.length;
  const s = new Array(rank);
  let stride = 1;
  for (let i = rank - 1; i >= 0; i--) {
    s[i] = stride;
    stride *= shape[i];
  }
  return s;
}

export function normalizeAxis(axis, ndim) {
  if (!Number.isInteger(axis)) throw new RangeError(`axis must be an integer (got ${axis})`);
  const a = axis < 0 ? axis + ndim : axis;
  if (a < 0 || a >= ndim) throw new RangeError(`axis ${axis} is out of bounds for array of dimension ${ndim}`);
  return a;
}

export function normalizeAxes(axes, ndim) {
  const list = Array.isArray(axes) ? axes : [axes];
  const out = list.map((a) => normalizeAxis(a, ndim));
  if (new Set(out).size !== out.length) throw new RangeError(`duplicate axis in [${list.join(", ")}]`);
  return out;
}

/** NumPy right-aligned broadcasting for 2 shapes (rank <= 8). */
export function broadcastShapes(shapeA, shapeB) {
  const rank = Math.max(shapeA.length, shapeB.length, 1);
  if (rank > 8) throw new RangeError(`Broadcasting supports rank <= 8 (got ${rank})`);
  const aPad = new Array(rank - shapeA.length).fill(1).concat(shapeA);
  const bPad = new Array(rank - shapeB.length).fill(1).concat(shapeB);
  const aRaw = computeStrides(aPad);
  const bRaw = computeStrides(bPad);
  const outShape = new Array(rank);
  const strA = new Array(rank);
  const strB = new Array(rank);
  for (let i = 0; i < rank; i++) {
    const da = aPad[i], db = bPad[i];
    if (da !== db && da !== 1 && db !== 1) {
      throw new RangeError(`Shapes [${shapeA}] and [${shapeB}] are not broadcast-compatible`);
    }
    outShape[i] = Math.max(da, db);
    strA[i] = da === 1 ? 0 : aRaw[i];
    strB[i] = db === 1 ? 0 : bRaw[i];
  }
  return { outShape, strA, strB };
}

/** NumPy right-aligned broadcasting for 3 shapes (e.g. `where(cond, x, y)`). */
export function broadcastShapes3(shapeA, shapeB, shapeC) {
  const { outShape: ab } = broadcastShapes(shapeA, shapeB);
  const { outShape } = broadcastShapes(ab, shapeC);
  const rank = outShape.length;
  const strideFor = (sh) => {
    const pad = new Array(rank - sh.length).fill(1).concat(sh);
    const raw = computeStrides(pad);
    return pad.map((d, i) => (d === 1 ? 0 : raw[i]));
  };
  return { outShape, strA: strideFor(shapeA), strB: strideFor(shapeB), strC: strideFor(shapeC) };
}

function inferNestedData(data) {
  if (ArrayBuffer.isView(data)) {
    return { flat: data, inferredShape: [data.length] };
  }
  if (typeof data === "number") {
    return { flat: [data], inferredShape: [1] };
  }
  if (!Array.isArray(data)) {
    throw new TypeError("np.array: expected TypedArray, number, or nested JS Array");
  }
  const shape = [];
  let cur = data;
  while (Array.isArray(cur)) {
    shape.push(cur.length);
    cur = cur[0];
  }
  const flat = [];
  const walk = (node, depth) => {
    if (depth === shape.length) {
      if (typeof node !== "number") throw new TypeError("np.array: ragged or non-numeric nested array");
      flat.push(node);
      return;
    }
    if (!Array.isArray(node) || node.length !== shape[depth]) {
      throw new RangeError("np.array: ragged nested arrays are not supported");
    }
    for (let i = 0; i < node.length; i++) walk(node[i], depth + 1);
  };
  walk(data, 0);
  return { flat, inferredShape: shape };
}

function isPow2(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

function storageUsage() {
  return typeof GPUBufferUsage !== "undefined"
    ? (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    : SU;
}

function mapReadUsage() {
  return typeof GPUBufferUsage !== "undefined"
    ? (GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    : (0x08 | 0x01);
}

/**
 * High-level GPU N-D Array (`NDArray`) backed by a ref-counted WebGPU `GPUBuffer`.
 * Created through `np.array()`, `np.zeros()`, `np.matmul()`, etc.
 */
export class WgArray {
  constructor(ctx, bufRef, shape, dtype = "f32", strides = null) {
    this._ctx = ctx;
    this._bufRef = bufRef;
    this._bufRef.refCount++;
    this.shape = Object.freeze([...shape]);
    this.strides = Object.freeze(strides ? [...strides] : computeStrides(this.shape));
    this.ndim = this.shape.length;
    this.size = shapeSize(this.shape);
    this.dtype = dtype;
    this.disposed = false;
    ctx._track(this);
  }

  get buffer() {
    if (this.disposed && this._ctx._inFlushDepth === 0) throw new Error("WgArray has already been disposed");
    if (this._bufRef.destroyed) throw new Error("Underlying GPUBuffer has been destroyed");
    return this._bufRef.buffer;
  }

  get byteLength() {
    return this.size * DTYPE_INFO[this.dtype].bytes;
  }

  get T() {
    return this._ctx.transpose(this);
  }

  /** Zero-copy view with a new compatible shape (supports one `-1` inferred dimension). */
  reshape(...shapeArgs) {
    const raw = Array.isArray(shapeArgs[0]) ? shapeArgs[0] : shapeArgs;
    let inferIdx = -1;
    let known = 1;
    const next = [...raw];
    for (let i = 0; i < next.length; i++) {
      if (next[i] === -1) {
        if (inferIdx >= 0) throw new RangeError("reshape: can only specify one unknown dimension (-1)");
        inferIdx = i;
      } else {
        if (!Number.isInteger(next[i]) || next[i] < 0) throw new RangeError(`reshape: invalid dim ${next[i]}`);
        known *= next[i];
      }
    }
    if (inferIdx >= 0) {
      if (known === 0 || this.size % known !== 0) {
        throw new RangeError(`reshape: cannot reshape size ${this.size} into [${raw}]`);
      }
      next[inferIdx] = this.size / known;
    }
    if (shapeSize(next) !== this.size) {
      throw new RangeError(`reshape: cannot reshape size ${this.size} into shape [${next}]`);
    }
    return new WgArray(this._ctx, this._bufRef, next, this.dtype);
  }

  squeeze(axis = null) {
    if (axis === null) {
      const next = this.shape.filter((d) => d !== 1);
      return this.reshape(next.length ? next : [1]);
    }
    const a = normalizeAxis(axis, this.ndim);
    if (this.shape[a] !== 1) throw new RangeError(`squeeze: axis ${axis} has size ${this.shape[a]} != 1`);
    const next = this.shape.filter((_, i) => i !== a);
    return this.reshape(next.length ? next : [1]);
  }

  unsqueeze(axis) {
    const a = axis < 0 ? axis + this.ndim + 1 : axis;
    if (a < 0 || a > this.ndim) throw new RangeError(`unsqueeze: axis ${axis} out of range`);
    const next = [...this.shape];
    next.splice(a, 0, 1);
    return this.reshape(next);
  }

  transpose(axes = null) { return this._ctx.transpose(this, axes); }
  astype(dtype) { return this._ctx.astype(this, dtype); }
  copy() { return this._ctx.copy(this); }
  slice(...specs) { return this._ctx.slice(this, ...specs); }

  add(other) { return this._ctx.add(this, other); }
  sub(other) { return this._ctx.sub(this, other); }
  mul(other) { return this._ctx.mul(this, other); }
  div(other) { return this._ctx.div(this, other); }
  matmul(other, opts) { return this._ctx.matmul(this, other, opts); }
  sum(axis = null, opts) { return this._ctx.sum(this, axis, opts); }
  mean(axis = null, opts) { return this._ctx.mean(this, axis, opts); }

  /** Flush pending GPU ops and read back host TypedArray in ONE GPU fence (auto-unpacking `f16`/`df64`/`tf72`!). */
  async toArray({ raw = false } = {}) {
    if (this.disposed) throw new Error("Cannot read a disposed WgArray");
    const info = DTYPE_INFO[this.dtype];
    const bytes = this.size * info.bytes;
    if (bytes === 0) {
      await this._ctx.flush();
      return new info.Ctor(0);
    }
    const ab = await this._ctx._flushAndRead(this._bufRef.buffer, bytes);
    if (raw) return new info.Ctor(ab);
    if (this.dtype === "f16") return unpackF16Array(new Uint16Array(ab));
    if (this.dtype === "df64") return unpackDf64Array(new Float32Array(ab));
    if (this.dtype === "tf72") return unpackTf72Array(new Float32Array(ab));
    return new info.Ctor(ab);
  }

  /** For `tf72` arrays, return exact 22-digit decimal strings via BigInt rational formatting. */
  async toDecimals(digits = 22) {
    if (this.dtype !== "tf72") throw new TypeError("toDecimals() is only valid on dtype='tf72' arrays");
    const raw = await this.toArray({ raw: true });
    const out = new Array(this.size);
    for (let i = 0; i < this.size; i++) {
      out[i] = tf72ToDecimal(raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], digits);
    }
    return out;
  }

  /** Read back a 1-element array as a JS number (or `[re, im]` for `"c64"`). */
  async item() {
    if (this.size !== 1) throw new RangeError(`item() requires a 1-element array (got size ${this.size})`);
    const arr = await this.toArray();
    if (this.dtype === "c64") return [arr[0], arr[1]];
    return arr[0];
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this._ctx._release(this);
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

function collectArrays(val, out) {
  if (val instanceof WgArray) { out.add(val); return; }
  if (!val || typeof val !== "object") return;
  if (Array.isArray(val)) { for (const x of val) collectArrays(x, out); return; }
  if (val instanceof Set || val instanceof Map) {
    for (const x of val.values()) collectArrays(x, out);
    return;
  }
  if (Object.getPrototypeOf(val) === Object.prototype || Object.getPrototypeOf(val) === null) {
    for (const k of Object.keys(val)) collectArrays(val[k], out);
  }
}

/**
 * Create a high-level NumPy-style GPU runtime (`np`) over `@suzuenhasa/wgnum`.
 *
 * @param {GPUDevice | ReturnType<typeof createWgNum>} [deviceOrWg]
 * @param {{ shaderBaseUrl?: string, loadShaderText?: Function, seed?: bigint | number }} [opts]
 */
export async function createNp(deviceOrWg = null, opts = {}) {
  const maxPoolBytes = opts.maxPoolBytes ?? (512 * 1024 * 1024);
  let wg, device;
  if (!deviceOrWg) {
    const res = await requestOptimalDevice({ powerPreference: "high-performance" });
    device = res.device;
    wg = createWgNum(device, {
      shaderBaseUrl: opts.shaderBaseUrl ?? "/wgnum/shaders",
      loadShaderText: opts.loadShaderText,
      adapter: res.adapter,
      adapterInfo: res.adapter?.info,
      maxPoolBytes,
    });
  } else if (typeof deviceOrWg.getPipeline === "function" && deviceOrWg.device) {
    wg = deviceOrWg;
    device = wg.device;
    if (opts.maxPoolBytes !== undefined || wg.pool.stats().maxPoolBytes === 0) {
      wg.pool.setMaxBytes(maxPoolBytes);
    }
  } else {
    device = deviceOrWg;
    wg = createWgNum(device, {
      shaderBaseUrl: opts.shaderBaseUrl ?? "/wgnum/shaders",
      loadShaderText: opts.loadShaderText,
      adapter: opts.adapter,
      adapterInfo: opts.adapterInfo,
      maxPoolBytes,
    });
  }

  const scopeStack = [];
  const liveArrays = new Set();
  const deferredDestroyBufs = new Set();
  const pendingOps = [];
  const inFlightPromises = new Set();
  let inFlightSubmits = 0;
  const df64TwiddleCache = new Map();
  const pool = wg.pool;
  let rngSeed = BigInt(opts.seed ?? 20270101);
  let rngOffset = 0;

  function makeBufRef(bytes, label = undefined) {
    const buffer = pool.acquire(bytes, storageUsage(), label);
    const actualBytes = pool.bufferBytes(buffer);
    return { buffer, bytes: actualBytes, refCount: 0, destroyed: false, poolable: pool.stats().maxPoolBytes > 0 };
  }

  function clearPool() {
    pool.clear();
  }

  function writeAligned(buffer, typedArr) {
    const byteLen = typedArr.byteLength;
    if ((byteLen & 3) === 0) {
      device.queue.writeBuffer(buffer, 0, typedArr);
    } else {
      const aligned = (byteLen + 3) & ~3;
      const padded = new Uint8Array(aligned);
      padded.set(new Uint8Array(typedArr.buffer, typedArr.byteOffset, byteLen));
      device.queue.writeBuffer(buffer, 0, padded);
    }
  }

  async function readBufferBytes(buffer, bytes) {
    const copyBytes = Math.max(4, (bytes + 3) & ~3);
    const staging = device.createBuffer({ size: Math.max(16, copyBytes), usage: mapReadUsage() });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, staging, 0, copyBytes);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1);
    const slice = staging.getMappedRange().slice(0, bytes);
    staging.unmap();
    staging.destroy();
    return slice;
  }

  function destroyBufRefNow(ref, forceDestroy = false) {
    if (ref.destroyed) return;
    ref.destroyed = true;
    if (ref.poolable) {
      pool.release(ref.buffer, forceDestroy);
      return;
    }
    ref.buffer.destroy();
  }

  const ctx = {
    wg,
    device,
    _inFlushDepth: 0,
    _track(arr) {
      liveArrays.add(arr);
      if (scopeStack.length > 0) scopeStack[scopeStack.length - 1].add(arr);
    },
    _release(arr) {
      liveArrays.delete(arr);
      for (let i = scopeStack.length - 1; i >= 0; i--) scopeStack[i].delete(arr);
      arr._bufRef.refCount--;
      if (arr._bufRef.refCount <= 0) {
        if (pendingOps.length > 0 || inFlightSubmits > 0) {
          deferredDestroyBufs.add(arr._bufRef);
        } else {
          destroyBufRefNow(arr._bufRef);
        }
      }
    },
    _alloc(shape, dtype = "f32") {
      if (!DTYPE_INFO[dtype]) throw new RangeError(`Unsupported dtype "${dtype}"`);
      const n = shapeSize(shape);
      const ref = makeBufRef(n * DTYPE_INFO[dtype].bytes);
      return new WgArray(ctx, ref, shape, dtype);
    },
    _fromBuf(buffer, shape, dtype = "f32", bytes = null) {
      const n = shapeSize(shape);
      const ref = { buffer, bytes: bytes ?? Math.max(16, n * DTYPE_INFO[dtype].bytes), refCount: 0, destroyed: false, poolable: false };
      return new WgArray(ctx, ref, shape, dtype);
    },
    _enqueue(fn, deps = []) {
      // Validate live inputs immediately and pin buffer refs until the GPU batch completes!
      const pinned = [];
      for (const d of deps) {
        if (d instanceof WgArray) {
          if (d.disposed) throw new Error("Cannot enqueue operation on a disposed WgArray");
          d._bufRef.refCount++;
          pinned.push(d._bufRef);
        }
      }
      pendingOps.push({ fn, pinned });
    },
    _readBufferBytes: readBufferBytes,
    _flushAndRead: flushAndRead,
    _writeAligned: writeAligned,
    _makeBufRef: makeBufRef,
    submit,
    flush,
  };

  function releaseBatch(batch, handles) {
    for (const h of handles) h?.destroy?.();
    for (const op of batch) {
      for (const ref of op.pinned) {
        ref.refCount--;
        if (ref.refCount <= 0) deferredDestroyBufs.add(ref);
      }
    }
    if (pendingOps.length === 0 && inFlightSubmits === 0) {
      for (const ref of deferredDestroyBufs) destroyBufRefNow(ref);
      deferredDestroyBufs.clear();
    }
  }

  let encodeLock = Promise.resolve();
  function withEncodeLock(fn) {
    const next = encodeLock.then(fn, fn);
    encodeLock = next.catch(() => {});
    return next;
  }

  /**
   * Non-blocking GPU submit: encodes & dispatches all queued operations in ONE command encoder
   * WITHOUT stalling JS on `onSubmittedWorkDone()`! Pooled temporaries recycle asynchronously
   * as soon as the GPU finishes — ideal for zero-stall real-time animation & simulation loops.
   */
  async function submit() {
    inFlightSubmits++;
    let batch = null, handles = null;
    try {
      const res = await withEncodeLock(async () => {
        if (pendingOps.length === 0) return null;
        const b = pendingOps.splice(0, pendingOps.length);
        const hList = [];
        const enc = device.createCommandEncoder();
        ctx._inFlushDepth++;
        try {
          for (const op of b) {
            const h = await op.fn(enc);
            if (h) hList.push(h);
          }
          device.queue.submit([enc.finish()]);
          return { b, hList };
        } catch (err) {
          releaseBatch(b, hList);
          throw err;
        } finally {
          ctx._inFlushDepth--;
        }
      });
      if (!res) {
        inFlightSubmits--;
        if (pendingOps.length === 0 && inFlightSubmits === 0) {
          for (const ref of deferredDestroyBufs) destroyBufRefNow(ref);
          deferredDestroyBufs.clear();
        }
        return;
      }
      batch = res.b;
      handles = res.hList;
    } catch (err) {
      inFlightSubmits--;
      throw err;
    }
    if (typeof device.queue.onSubmittedWorkDone === "function") {
      let done;
      done = Promise.resolve(device.queue.onSubmittedWorkDone()).finally(() => {
        inFlightSubmits--;
        inFlightPromises.delete(done);
        releaseBatch(batch, handles);
      });
      inFlightPromises.add(done);
    } else {
      inFlightSubmits--;
      releaseBatch(batch, handles);
    }
  }

  /** Submit all queued GPU operations in ONE command encoder and await completion. */
  async function flush() {
    await submit();
    if (inFlightPromises.size > 0) {
      await Promise.all([...inFlightPromises]);
    }
    if (pendingOps.length === 0 && inFlightSubmits === 0) {
      for (const ref of deferredDestroyBufs) destroyBufRefNow(ref);
      deferredDestroyBufs.clear();
    }
  }

  /** Single-fence flush + readback: appends staging copy onto the SAME CommandEncoder! */
  async function flushAndRead(buffer, bytes) {
    const copyBytes = Math.max(4, (bytes + 3) & ~3);
    const staging = device.createBuffer({ size: Math.max(16, copyBytes), usage: mapReadUsage() });
    inFlightSubmits++;
    let batch = [];
    let handles = [];
    try {
      await withEncodeLock(async () => {
        batch = pendingOps.splice(0, pendingOps.length);
        const enc = device.createCommandEncoder();
        ctx._inFlushDepth++;
        try {
          for (const op of batch) {
            const h = await op.fn(enc);
            if (h) handles.push(h);
          }
          enc.copyBufferToBuffer(buffer, 0, staging, 0, copyBytes);
          device.queue.submit([enc.finish()]);
        } finally {
          ctx._inFlushDepth--;
        }
      });
      await staging.mapAsync(typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1);
      const slice = staging.getMappedRange().slice(0, bytes);
      staging.unmap();
      return slice;
    } finally {
      staging.destroy();
      inFlightSubmits--;
      releaseBatch(batch, handles);
    }
  }

  /**
   * Automatic VRAM scope: disposes every intermediate `WgArray` created inside `fn`
   * except arrays returned from `fn` or explicitly marked with `np.keep(arr)`.
   * Supports both synchronous and `async` callbacks!
   */
  function tidy(fn) {
    const scope = new Set();
    scopeStack.push(scope);
    const finishScope = (retVal, isErr) => {
      scopeStack.pop();
      const keepSet = new Set();
      if (!isErr) collectArrays(retVal, keepSet);
      const parent = scopeStack.length > 0 ? scopeStack[scopeStack.length - 1] : null;
      for (const arr of scope) {
        if (keepSet.has(arr)) {
          if (parent) parent.add(arr);
        } else {
          arr.dispose();
        }
      }
      return retVal;
    };
    let result;
    try {
      result = fn();
    } catch (err) {
      finishScope(null, true);
      throw err;
    }
    if (result && typeof result.then === "function") {
      return result.then(
        async (val) => {
          await flush();
          return finishScope(val, false);
        },
        (err) => {
          finishScope(null, true);
          throw err;
        }
      );
    }
    return finishScope(result, false);
  }

  /** Promote a `WgArray` out of the current `tidy()` scope (to parent scope or caller ownership). */
  function keep(arr) {
    if (!(arr instanceof WgArray)) return arr;
    if (scopeStack.length > 0) {
      scopeStack[scopeStack.length - 1].delete(arr);
      if (scopeStack.length > 1) scopeStack[scopeStack.length - 2].add(arr);
    }
    return arr;
  }

  function memory() {
    const seen = new Set();
    let numBytes = 0;
    for (const a of liveArrays) {
      if (!seen.has(a._bufRef)) {
        seen.add(a._bufRef);
        numBytes += a._bufRef.bytes;
      }
    }
    const pStats = pool.stats();
    return {
      numArrays: liveArrays.size,
      numBuffers: seen.size,
      numBytes,
      pooledBuffers: pStats.pooledBuffers,
      pooledBytes: pStats.pooledBytes,
      pendingOps: pendingOps.length,
    };
  }

  // ---------------- Array Creation & Conversion ----------------

  function array(data, shape = null, optsArg = {}) {
    const dtype = typeof shape === "string" ? shape : (optsArg.dtype ?? "f32");
    const explicitShape = Array.isArray(shape) ? shape : (optsArg.shape ?? null);
    if (data instanceof WgArray) {
      const a = data.dtype === dtype ? copy(data) : astype(data, dtype);
      return explicitShape ? a.reshape(explicitShape) : a;
    }
    const { flat, inferredShape } = inferNestedData(data);
    let finalShape = explicitShape ?? inferredShape;
    if (dtype === "c64" && !explicitShape && ArrayBuffer.isView(flat)) {
      if (flat.length % 2 !== 0) throw new RangeError("c64 array expects even-length interleaved [re, im, ...] data");
      finalShape = [flat.length / 2];
    }
    const n = shapeSize(finalShape);
    const out = ctx._alloc(finalShape, dtype);

    let hostBuf;
    if (dtype === "f32") {
      hostBuf = flat instanceof Float32Array ? flat : Float32Array.from(flat);
    } else if (dtype === "f64") {
      hostBuf = flat instanceof Float64Array ? flat : Float64Array.from(flat);
    } else if (dtype === "f16") {
      hostBuf = flat instanceof Uint16Array ? flat : packF16Array(flat instanceof Float32Array ? flat : Float32Array.from(flat));
    } else if (dtype === "df64") {
      hostBuf = packDf64Array(flat instanceof Float64Array ? flat : Float64Array.from(flat));
    } else if (dtype === "tf72") {
      hostBuf = packTf72Array(flat instanceof Float64Array ? flat : Float64Array.from(flat));
    } else if (dtype === "c64") {
      if (flat.length === 2 * n) {
        hostBuf = flat instanceof Float32Array ? flat : Float32Array.from(flat);
      } else if (flat.length === n) {
        hostBuf = new Float32Array(2 * n);
        for (let i = 0; i < n; i++) hostBuf[2 * i] = flat[i];
      } else {
        throw new RangeError(`c64 data length (${flat.length}) does not match shape [${finalShape}]`);
      }
    } else if (dtype === "u32") {
      hostBuf = flat instanceof Uint32Array ? flat : Uint32Array.from(flat);
    } else if (dtype === "i32") {
      hostBuf = flat instanceof Int32Array ? flat : Int32Array.from(flat);
    }

    const expectedElems = n * DTYPE_INFO[dtype].components;
    if (dtype !== "f16" && hostBuf.length !== expectedElems) {
      out.dispose();
      throw new RangeError(`np.array: data length ${hostBuf.length} does not match shape [${finalShape}] for dtype "${dtype}"`);
    }
    if (n > 0) writeAligned(out.buffer, hostBuf);
    return out;
  }

  function asScalar(v, dtype = "f32") {
    if (v instanceof WgArray) return v;
    if (typeof v === "number") return array([v], [1], { dtype });
    return array(v, null, { dtype });
  }

  function full(shape, fillValue, { dtype = "f32" } = {}) {
    const sh = Array.isArray(shape) ? shape : [shape];
    const n = shapeSize(sh);
    if (dtype === "f32") {
      const out = ctx._alloc(sh, "f32");
      ctx._enqueue((enc) => wg.core.encodeFillF32(enc, { n, value: fillValue, output: out.buffer }), [out]);
      return out;
    }
    if (dtype === "u32" || dtype === "i32") {
      const out = ctx._alloc(sh, dtype);
      ctx._enqueue((enc) => wg.core.encodeFillU32(enc, { n, value: fillValue >>> 0, output: out.buffer }), [out]);
      return out;
    }
    return array(new Float64Array(n).fill(fillValue), sh, { dtype });
  }

  const zeros = (shape, opts) => full(shape, 0, opts);
  const ones = (shape, opts) => full(shape, 1, opts);
  const zerosLike = (a, opts = {}) => zeros(a.shape, { dtype: opts.dtype ?? a.dtype });
  const onesLike = (a, opts = {}) => ones(a.shape, { dtype: opts.dtype ?? a.dtype });
  const fullLike = (a, v, opts = {}) => full(a.shape, v, { dtype: opts.dtype ?? a.dtype });

  function arange(start, stop = null, step = 1, { dtype = "f32" } = {}) {
    if (stop === null) { stop = start; start = 0; }
    if (step === 0) throw new RangeError("arange: step cannot be 0");
    const n = Math.max(0, Math.ceil((stop - start) / step));
    if (dtype === "f32") {
      const out = ctx._alloc([n], "f32");
      ctx._enqueue((enc) => wg.core.encodeFillF32(enc, { n, value: start, step, arange: true, output: out.buffer }), [out]);
      return out;
    }
    if (dtype === "u32" || dtype === "i32") {
      const out = ctx._alloc([n], dtype);
      ctx._enqueue((enc) => wg.core.encodeFillU32(enc, { n, value: start >>> 0, step: step >>> 0, arange: true, output: out.buffer }), [out]);
      return out;
    }
    const vals = new Float64Array(n);
    for (let i = 0; i < n; i++) vals[i] = start + i * step;
    return array(vals, [n], { dtype });
  }

  function linspace(start, stop, num = 50, { endpoint = true, dtype = "f32" } = {}) {
    if (!Number.isInteger(num) || num < 0) throw new RangeError(`linspace: invalid num ${num}`);
    const step = num <= 1 ? 0 : (stop - start) / (endpoint ? (num - 1) : num);
    if (dtype === "f32") {
      const out = ctx._alloc([num], "f32");
      ctx._enqueue((enc) => wg.core.encodeFillF32(enc, { n: num, value: start, step, arange: true, output: out.buffer }), [out]);
      return out;
    }
    const vals = new Float64Array(num);
    for (let i = 0; i < num; i++) vals[i] = (endpoint && i === num - 1 && num > 1) ? stop : (start + i * step);
    return array(vals, [num], { dtype });
  }

  function eye(N, M = N, k = 0, opts = {}) {
    if (typeof M === "object" && M !== null) { opts = M; M = N; k = 0; }
    else if (typeof k === "object" && k !== null) { opts = k; k = 0; }
    const dtype = opts.dtype ?? "f32";
    if (dtype === "f32") {
      const out = ctx._alloc([N, M], "f32");
      ctx._enqueue((enc) => wg.core.encodeEyeF32(enc, { rows: N, cols: M, k, output: out.buffer }), [out]);
      return out;
    }
    const vals = new Float64Array(N * M);
    for (let r = 0; r < N; r++) {
      const c = r + k;
      if (c >= 0 && c < M) vals[r * M + c] = 1;
    }
    return array(vals, [N, M], { dtype });
  }

  function diag(v, k = 0) {
    const a = asScalar(v);
    const ownsA = !(v instanceof WgArray);
    try {
      if (a.dtype !== "f32") throw new TypeError(`diag currently expects f32 (got ${a.dtype})`);
      if (a.ndim === 1) {
        const n = a.shape[0] + Math.abs(k);
        const out = ctx._alloc([n, n], "f32");
        ctx._enqueue((enc) => wg.core.encodeDiagTriF32(enc, { op: 1, rows: n, cols: n, k, input: a.buffer, output: out.buffer }), [a, out]);
        return out;
      }
      if (a.ndim === 2) {
        const [rows, cols] = a.shape;
        const len = k >= 0 ? Math.max(0, Math.min(rows, cols - k)) : Math.max(0, Math.min(rows + k, cols));
        const out = ctx._alloc([len], "f32");
        ctx._enqueue((enc) => wg.core.encodeDiagTriF32(enc, { op: 2, rows, cols, k, total: len, input: a.buffer, output: out.buffer }), [a, out]);
        return out;
      }
      throw new RangeError(`diag expects 1D or 2D array (got ${a.ndim}D)`);
    } finally {
      if (ownsA) a.dispose();
    }
  }

  function tril(a, k = 0) {
    if (a.ndim !== 2) throw new RangeError("tril expects a 2D array");
    const [rows, cols] = a.shape;
    if (a.dtype === "f64" && k === 0) {
      const out = ctx._alloc([rows, cols], "f64");
      ctx._enqueue((enc) => wg.solver.encodeDsubmatrixCopy(enc, {
        rows, cols, src: a.buffer, dst: out.buffer, lowerOnly: true, zeroOutside: true,
      }), [a, out]);
      return out;
    }
    if (a.dtype !== "f32") throw new RangeError("tril expects a 2D f32 (or f64 with k=0) array");
    const out = ctx._alloc([rows, cols], "f32");
    ctx._enqueue((enc) => wg.core.encodeDiagTriF32(enc, { op: 3, rows, cols, k, input: a.buffer, output: out.buffer }), [a, out]);
    return out;
  }

  function triu(a, k = 0) {
    if (a.ndim !== 2) throw new RangeError("triu expects a 2D array");
    const [rows, cols] = a.shape;
    if (a.dtype === "f64" && k === 0) {
      const out = ctx._alloc([rows, cols], "f64");
      ctx._enqueue((enc) => wg.solver.encodeDsubmatrixCopy(enc, {
        rows, cols, src: a.buffer, dst: out.buffer, upperOnly: true, zeroOutside: true,
      }), [a, out]);
      return out;
    }
    if (a.dtype !== "f32") throw new RangeError("triu expects a 2D f32 (or f64 with k=0) array");
    const out = ctx._alloc([rows, cols], "f32");
    ctx._enqueue((enc) => wg.core.encodeDiagTriF32(enc, { op: 4, rows, cols, k, input: a.buffer, output: out.buffer }), [a, out]);
    return out;
  }

  function copy(a) {
    const out = ctx._alloc(a.shape, a.dtype);
    const bytes = Math.max(4, (a.byteLength + 3) & ~3);
    if (a.size > 0) {
      ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(a.buffer, 0, out.buffer, 0, bytes); }, [a, out]);
    }
    return out;
  }

  function astype(a, targetDtype) {
    if (!DTYPE_INFO[targetDtype]) throw new RangeError(`Unknown dtype "${targetDtype}"`);
    if (a.dtype === targetDtype) return copy(a);
    const n = a.size;
    if (a.dtype === "f32" && targetDtype === "f16") {
      const out = ctx._alloc(a.shape, "f16");
      ctx._enqueue((enc) => wg.blas.encodeCastF32ToF16(enc, { n, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if (a.dtype === "f16" && targetDtype === "f32") {
      const out = ctx._alloc(a.shape, "f32");
      ctx._enqueue((enc) => wg.blas.encodeCastF16ToF32(enc, { n, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if (a.dtype === "f32" && targetDtype === "f64") {
      const out = ctx._alloc(a.shape, "f64");
      ctx._enqueue((enc) => wg.core.encodeCastF32ToF64(enc, { n, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if (a.dtype === "f64" && targetDtype === "f32") {
      const out = ctx._alloc(a.shape, "f32");
      ctx._enqueue((enc) => wg.core.encodeCastF64ToF32(enc, { n, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if (a.dtype === "f32" && targetDtype === "c64") {
      const out = ctx._alloc(a.shape, "c64");
      ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n, op: UNARY_OP.realToC64, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if (a.dtype === "f32" && (targetDtype === "u32" || targetDtype === "i32")) {
      const out = ctx._alloc(a.shape, targetDtype);
      ctx._enqueue((enc) => wg.core.encodeCastToU32(enc, { n, op: targetDtype === "i32" ? 1 : 0, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    if ((a.dtype === "u32" || a.dtype === "i32") && targetDtype === "f32") {
      const out = ctx._alloc(a.shape, "f32");
      ctx._enqueue((enc) => wg.core.encodeCastToF32(enc, { n, op: a.dtype === "i32" ? 1 : 0, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    throw new TypeError(`astype: unsupported GPU cast ${a.dtype} -> ${targetDtype} (cast via f32 first)`);
  }

  // ---------------- Shape, Permute, Slicing & Concatenation ----------------

  function transpose(a, axes = null) {
    if (a.ndim <= 1) return copy(a);
    const perm = axes
      ? normalizeAxes(axes, a.ndim)
      : Array.from({ length: a.ndim }, (_, i) => a.ndim - 1 - i);
    if (perm.length !== a.ndim) throw new RangeError(`transpose: expected ${a.ndim} axes (got ${perm.length})`);
    const outShape = perm.map((p) => a.shape[p]);
    if (a.dtype !== "f32") throw new TypeError(`transpose currently supports f32 (got ${a.dtype})`);
    const out = ctx._alloc(outShape, "f32");
    ctx._enqueue((enc) => wg.tensor.encodePermute(enc, { srcShape: a.shape, perm, src: a.buffer, dst: out.buffer }), [a, out]);
    return out;
  }

  function moveaxis(a, source, destination) {
    const s = normalizeAxis(source, a.ndim);
    const d = normalizeAxis(destination, a.ndim);
    const perm = Array.from({ length: a.ndim }, (_, i) => i);
    perm.splice(s, 1);
    perm.splice(d, 0, s);
    return transpose(a, perm);
  }

  /**
   * General N-D strided slice: each spec is `null` (full axis), an integer index,
   * or `[start, stop?, step?]` (supports negative start/stop like Python!).
   */
  function slice(a, ...specs) {
    if (a.dtype !== "f32") throw new TypeError(`slice currently supports f32 (got ${a.dtype})`);
    const list = (specs.length === 1 && Array.isArray(specs[0]) && specs[0].length === a.ndim && (specs[0][0] === null || Array.isArray(specs[0][0]) || Number.isInteger(specs[0][0])) && a.ndim > 1)
      ? specs[0]
      : specs;
    const rank = a.ndim;
    let inOffset = 0;
    const boxShape = [];
    const strIn = [];
    const outShape = [];
    for (let d = 0; d < rank; d++) {
      const dim = a.shape[d];
      const sp = d < list.length ? list[d] : null;
      if (sp === null || sp === undefined) {
        boxShape.push(dim);
        strIn.push(a.strides[d]);
        outShape.push(dim);
      } else if (typeof sp === "number") {
        const idx = sp < 0 ? sp + dim : sp;
        if (idx < 0 || idx >= dim) throw new RangeError(`slice index ${sp} out of bounds for axis ${d} (size ${dim})`);
        inOffset += idx * a.strides[d];
      } else if (Array.isArray(sp)) {
        const step = sp[2] ?? 1;
        if (!Number.isInteger(step) || step <= 0) throw new RangeError(`slice step must be a positive integer (got ${step})`);
        let s = sp[0] ?? 0;
        let e = sp[1] ?? dim;
        if (s < 0) s = Math.max(0, s + dim);
        if (e < 0) e = Math.max(0, e + dim);
        s = Math.min(dim, Math.max(0, s));
        e = Math.min(dim, Math.max(s, e));
        const len = Math.ceil((e - s) / step);
        inOffset += s * a.strides[d];
        boxShape.push(len);
        strIn.push(a.strides[d] * step);
        outShape.push(len);
      } else {
        throw new TypeError(`Invalid slice spec at axis ${d}`);
      }
    }
    const finalShape = outShape.length ? outShape : [1];
    const copyShape = boxShape.length ? boxShape : [1];
    const copyStrIn = strIn.length ? strIn : [1];
    const copyStrOut = computeStrides(copyShape);
    const out = ctx._alloc(finalShape, "f32");
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
      shape: copyShape, strIn: copyStrIn, strOut: copyStrOut, inOffset, outOffset: 0, input: a.buffer, output: out.buffer,
    }), [a, out]);
    return out;
  }

  function concatenate(arrays, axis = 0) {
    if (!Array.isArray(arrays) || arrays.length === 0) throw new RangeError("concatenate: non-empty array list required");
    const first = arrays[0];
    if (first.dtype !== "f32") throw new TypeError(`concatenate currently supports f32 (got ${first.dtype})`);
    const ax = normalizeAxis(axis, first.ndim);
    let totalAxis = 0;
    for (const a of arrays) {
      if (a.ndim !== first.ndim || a.dtype !== "f32") throw new RangeError("concatenate: all arrays must have matching rank & f32 dtype");
      for (let d = 0; d < first.ndim; d++) {
        if (d !== ax && a.shape[d] !== first.shape[d]) {
          throw new RangeError(`concatenate: dimension mismatch on axis ${d} (${a.shape[d]} vs ${first.shape[d]})`);
        }
      }
      totalAxis += a.shape[ax];
    }
    const outShape = [...first.shape];
    outShape[ax] = totalAxis;
    const outStrides = computeStrides(outShape);
    const out = ctx._alloc(outShape, "f32");
    let cursor = 0;
    for (const a of arrays) {
      const outOff = cursor * outStrides[ax];
      const sh = [...a.shape];
      const strIn = computeStrides(sh);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
        shape: sh, strIn, strOut: outStrides, inOffset: 0, outOffset: outOff, input: a.buffer, output: out.buffer,
      }), [a, out]);
      cursor += a.shape[ax];
    }
    return out;
  }

  function stack(arrays, axis = 0) {
    const first = arrays[0];
    const ax = axis < 0 ? axis + first.ndim + 1 : axis;
    const expanded = arrays.map((a) => a.unsqueeze(ax));
    const out = concatenate(expanded, ax);
    expanded.forEach((e) => e.dispose());
    return out;
  }

  const vstack = (arrays) => concatenate(arrays.map((a) => (a.ndim === 1 ? a.reshape([1, a.shape[0]]) : a)), 0);
  const hstack = (arrays) => concatenate(arrays, arrays[0].ndim === 1 ? 0 : 1);

  // ---------------- Unary, Trig, Binary, Comparison & Ternary Ufuncs ----------------

  function unaryOp(opCode, xIn, val0 = 0, val1 = 0) {
    const x = asScalar(xIn);
    const ownsX = !(xIn instanceof WgArray);
    try {
      if (x.dtype === "f64" && opCode === UNARY_OP.sqrt) {
        const out = ctx._alloc(x.shape, "f64");
        ctx._enqueue((enc) => wg.core.encodeF64Arith(enc, { n: x.size, op: "sqrt", a: x.buffer, out: out.buffer }), [x, out]);
        return out;
      }
      if (x.dtype === "tf72" && opCode === UNARY_OP.sqrt) {
        const out = ctx._alloc(x.shape, "tf72");
        ctx._enqueue((enc) => wg.core.encodeTf72Arith(enc, { n: x.size, op: "sqrt", a: x.buffer, out: out.buffer }), [x, out]);
        return out;
      }
      if (x.dtype !== "f32") throw new TypeError(`Unary op requires f32 (or f64/tf72 for sqrt); got ${x.dtype}`);
      const out = ctx._alloc(x.shape, "f32");
      ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n: x.size, op: opCode, input: x.buffer, output: out.buffer, val0, val1 }), [x, out]);
      return out;
    } finally {
      if (ownsX) x.dispose();
    }
  }

  function binaryOp(opCode, aIn, bIn) {
    // Fast scalar-operand path for f32: uses flat 1D mulAddScalar/powScalar with zero
    // scalar GPUBuffer allocation, zero queue.writeBuffer, and zero N-D broadcast div/mod!
    if (aIn instanceof WgArray && aIn.dtype === "f32" && typeof bIn === "number") {
      if (opCode === BINARY_OP.add) return unaryOp(UNARY_OP.mulAddScalar, aIn, 1.0, bIn);
      if (opCode === BINARY_OP.sub) return unaryOp(UNARY_OP.mulAddScalar, aIn, 1.0, -bIn);
      if (opCode === BINARY_OP.mul) return unaryOp(UNARY_OP.mulAddScalar, aIn, bIn, 0.0);
      if (opCode === BINARY_OP.div && bIn !== 0) return unaryOp(UNARY_OP.mulAddScalar, aIn, 1.0 / bIn, 0.0);
      if (opCode === BINARY_OP.pow) return unaryOp(UNARY_OP.powScalar, aIn, bIn, 0.0);
    } else if (typeof aIn === "number" && bIn instanceof WgArray && bIn.dtype === "f32") {
      if (opCode === BINARY_OP.add) return unaryOp(UNARY_OP.mulAddScalar, bIn, 1.0, aIn);
      if (opCode === BINARY_OP.sub) return unaryOp(UNARY_OP.mulAddScalar, bIn, -1.0, aIn);
      if (opCode === BINARY_OP.mul) return unaryOp(UNARY_OP.mulAddScalar, bIn, aIn, 0.0);
    }

    const dtype = (aIn instanceof WgArray) ? aIn.dtype : ((bIn instanceof WgArray) ? bIn.dtype : "f32");
    const a = asScalar(aIn, dtype);
    const b = asScalar(bIn, dtype);
    const ownsA = !(aIn instanceof WgArray);
    const ownsB = !(bIn instanceof WgArray);
    try {
      // Exact IEEE-754 f64 & 72-bit tf72 elementwise arithmetic!
      if ((a.dtype === "f64" || a.dtype === "tf72") && a.dtype === b.dtype) {
        const opName = { 0: "add", 1: "sub", 2: "mul", 3: "div" }[opCode];
        if (!opName) throw new TypeError(`Op ${opCode} is not supported on ${a.dtype}`);
        if (a.size !== b.size) throw new RangeError(`${a.dtype} ${opName} requires matching sizes (${a.size} vs ${b.size})`);
        const out = ctx._alloc(a.shape, a.dtype);
        if (a.dtype === "f64") {
          ctx._enqueue((enc) => wg.core.encodeF64Arith(enc, { n: a.size, op: opName, a: a.buffer, b: b.buffer, out: out.buffer }), [a, b, out]);
        } else {
          ctx._enqueue((enc) => wg.core.encodeTf72Arith(enc, { n: a.size, op: opName, a: a.buffer, b: b.buffer, out: out.buffer }), [a, b, out]);
        }
        return out;
      }

      if (a.dtype === "c64" && b.dtype === "c64" && (opCode === BINARY_OP.mul || opCode === BINARY_OP.cmul || opCode === BINARY_OP.cmulConjB)) {
        const out = ctx._alloc(a.shape, "c64");
        const bLen = a.size === b.size ? 0 : b.size;
        const code = opCode === BINARY_OP.cmulConjB ? BINARY_OP.cmulConjB : BINARY_OP.cmul;
        ctx._enqueue((enc) => wg.core.encodeBinaryBroadcastF32(enc, {
          total: a.size, op: code, a: a.buffer, b: b.buffer, output: out.buffer, bLenComplex: bLen,
        }), [a, b, out]);
        return out;
      }

      if (a.dtype !== "f32" || b.dtype !== "f32") {
        throw new TypeError(`Binary op requires matching f32 (or f64/tf72/c64) dtypes; got ${a.dtype} & ${b.dtype}`);
      }
      const { outShape, strA, strB } = broadcastShapes(a.shape, b.shape);
      const out = ctx._alloc(outShape, "f32");
      ctx._enqueue((enc) => wg.core.encodeBinaryBroadcastF32(enc, {
        shape: outShape, strA, strB, op: opCode, a: a.buffer, b: b.buffer, output: out.buffer,
      }), [a, b, out]);
      return out;
    } finally {
      if (ownsA) a.dispose();
      if (ownsB) b.dispose();
    }
  }

  function where(condIn, xIn, yIn) {
    const cond = asScalar(condIn, "f32");
    const x = asScalar(xIn, "f32");
    const y = asScalar(yIn, "f32");
    const ownsC = !(condIn instanceof WgArray), ownsX = !(xIn instanceof WgArray), ownsY = !(yIn instanceof WgArray);
    try {
      const { outShape, strA, strB, strC } = broadcastShapes3(cond.shape, x.shape, y.shape);
      const out = ctx._alloc(outShape, "f32");
      ctx._enqueue((enc) => wg.core.encodeBinaryBroadcastF32(enc, {
        shape: outShape, strA, strB, strC, op: BINARY_OP.where, a: cond.buffer, b: x.buffer, c: y.buffer, output: out.buffer,
      }), [cond, x, y, out]);
      return out;
    } finally {
      if (ownsC) cond.dispose();
      if (ownsX) x.dispose();
      if (ownsY) y.dispose();
    }
  }

  // Zero-SFU Exact Trig (<= 1.29 ULP across [-102k, +102k], or 48-bit df64!)
  function sincosPart(xIn, part) {
    const x = asScalar(xIn);
    const ownsX = !(xIn instanceof WgArray);
    try {
      const n = x.size;
      if (x.dtype === "df64") {
        const packed = ctx._alloc([n * 2], "df64");
        ctx._enqueue((enc) => wg.core.encodeDf64Sincos(enc, { n, input: x.buffer, output: packed.buffer }), [x, packed]);
        return packed;
      }
      const packed = ctx._alloc([n, 2], "f32");
      ctx._enqueue((enc) => wg.core.encodeSincosExact(enc, { n, input: x.buffer, output: packed.buffer }), [x, packed]);
      if (part === 0 || part === 1) {
        const out = ctx._alloc(x.shape, "f32");
        ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
          shape: [n], strIn: [2], strOut: [1], inOffset: part, outOffset: 0, input: packed.buffer, output: out.buffer,
        }), [packed, out]);
        packed.dispose();
        return out;
      }
      const s = ctx._alloc(x.shape, "f32");
      const c = ctx._alloc(x.shape, "f32");
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [n], strIn: [2], strOut: [1], inOffset: 0, outOffset: 0, input: packed.buffer, output: s.buffer }), [packed, s]);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [n], strIn: [2], strOut: [1], inOffset: 1, outOffset: 0, input: packed.buffer, output: c.buffer }), [packed, c]);
      packed.dispose();
      return { sin: s, cos: c };
    } finally {
      if (ownsX) x.dispose();
    }
  }

  function sincos(xIn) { return sincosPart(xIn, 2); }
  function sin(x) { return sincosPart(x, 0); }
  function cos(x) { return sincosPart(x, 1); }
  function tan(x) { const r = sincos(x); const t = binaryOp(BINARY_OP.div, r.sin, r.cos); r.sin.dispose(); r.cos.dispose(); return t; }

  function atan2(yIn, xIn) {
    const y = asScalar(yIn), x = asScalar(xIn);
    if (y.size !== x.size) throw new RangeError(`atan2 requires equal sizes (${y.size} vs ${x.size})`);
    const out = ctx._alloc(y.shape, y.dtype);
    if (y.dtype === "df64") {
      ctx._enqueue((enc) => wg.core.encodeDf64Atan2(enc, { n: y.size, y: y.buffer, x: x.buffer, output: out.buffer }), [y, x, out]);
    } else {
      ctx._enqueue((enc) => wg.core.encodeAtan2Exact(enc, { n: y.size, y: y.buffer, x: x.buffer, output: out.buffer }), [y, x, out]);
    }
    return out;
  }

  function atan(xIn) {
    const x = asScalar(xIn);
    const o = ones(x.shape, { dtype: x.dtype });
    const out = atan2(x, o);
    o.dispose();
    return out;
  }

  function asinAcos(xIn) {
    const x = asScalar(xIn);
    const n = x.size;
    const packed = ctx._alloc([n, 2], "f32");
    const a = ctx._alloc(x.shape, "f32");
    const b = ctx._alloc(x.shape, "f32");
    ctx._enqueue((enc) => wg.core.encodeAsinAcosExact(enc, { n, input: x.buffer, output: packed.buffer }), [x, packed]);
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [n], strIn: [2], strOut: [1], inOffset: 0, outOffset: 0, input: packed.buffer, output: a.buffer }), [packed, a]);
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [n], strIn: [2], strOut: [1], inOffset: 1, outOffset: 0, input: packed.buffer, output: b.buffer }), [packed, b]);
    packed.dispose();
    return { asin: a, acos: b };
  }
  function asin(x) { const r = asinAcos(x); r.acos.dispose(); return r.asin; }
  function acos(x) { const r = asinAcos(x); r.asin.dispose(); return r.acos; }

  // Complex helpers
  const real = (z) => {
    if (z.dtype !== "c64") return copy(z);
    const out = ctx._alloc(z.shape, "f32");
    ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n: z.size, op: UNARY_OP.c64Real, input: z.buffer, output: out.buffer }), [z, out]);
    return out;
  };
  const imag = (z) => {
    if (z.dtype !== "c64") return zeros(z.shape, { dtype: "f32" });
    const out = ctx._alloc(z.shape, "f32");
    ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n: z.size, op: UNARY_OP.c64Imag, input: z.buffer, output: out.buffer }), [z, out]);
    return out;
  };
  const conj = (z) => {
    if (z.dtype !== "c64") return copy(z);
    const out = ctx._alloc(z.shape, "c64");
    ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n: z.size, op: UNARY_OP.c64Conj, input: z.buffer, output: out.buffer }), [z, out]);
    return out;
  };
  const abs = (x) => {
    if (x instanceof WgArray && x.dtype === "c64") {
      const out = ctx._alloc(x.shape, "f32");
      ctx._enqueue((enc) => wg.core.encodeUnaryF32(enc, { n: x.size, op: UNARY_OP.c64Abs, input: x.buffer, output: out.buffer }), [x, out]);
      return out;
    }
    return unaryOp(UNARY_OP.abs, x);
  };

  // ---------------- Reductions, Cumsum, Sort, Argsort & Unique ----------------

  // op: 0=sum, 1=mean, 2=max, 3=min, 4=l2, 5=sumSq (uses exact df64 Knuth TwoSum!)
  function reduceOp(a, op, axis = null, { keepdims = false } = {}) {
    if (a.dtype !== "f32") throw new TypeError(`Reduction currently expects f32 (got ${a.dtype})`);
    if (axis === null || axis === undefined) {
      const outShape = keepdims ? a.shape.map(() => 1) : [1];
      // Multi-SM 256-workgroup pass-1 reduction for large arrays (> 4096 elems): 300x faster than 1-WG reduce_contig!
      if (a.size > 4096) {
        if (op === 4) {
          const ssq = reduceOp(a, 5, null, { keepdims });
          const out = unaryOp(UNARY_OP.sqrt, ssq);
          ssq.dispose();
          return out;
        }
        const wgs = Math.min(256, Math.ceil(a.size / 256));
        const p1Op = op === 0 || op === 1 ? "sum" : (op === 2 ? "max" : (op === 3 ? "min" : "sumSq"));
        const partials = ctx._alloc([wgs * 2], "f32"); // wgs * vec2<f32> df64 partials
        const out = ctx._alloc(outShape, "f32");
        const dfTmp = ctx._alloc([1], "df64");
        ctx._enqueue((enc) => wg.core.encodeReducePass1(enc, { n: a.size, input: a.buffer, partials: partials.buffer, op: p1Op, numWorkgroups: wgs }), [a, partials]);
        if (op === 2 || op === 3) {
          const vals = ctx._alloc([wgs], "f32");
          ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [wgs], strIn: [2], strOut: [1], inOffset: 0, outOffset: 0, input: partials.buffer, output: vals.buffer }), [partials, vals]);
          ctx._enqueue((enc) => wg.tensor.encodeReduceContig(enc, { mOut: 1, kRed: wgs, src: vals.buffer, dst: out.buffer, dstDf64: dfTmp.buffer, op }), [vals, out, dfTmp]);
          vals.dispose();
        } else {
          const alpha = op === 1 ? (1.0 / a.size) : 1.0;
          ctx._enqueue((enc) => wg.tensor.encodeReduceContig(enc, { mOut: 1, kRed: wgs * 2, src: partials.buffer, dst: out.buffer, dstDf64: dfTmp.buffer, op: 0, alpha }), [partials, out, dfTmp]);
        }
        partials.dispose();
        dfTmp.dispose();
        return out;
      }
      const out = ctx._alloc(outShape, "f32");
      const dfTmp = ctx._alloc([1], "df64");
      ctx._enqueue((enc) => wg.tensor.encodeReduceContig(enc, {
        mOut: 1, kRed: a.size, src: a.buffer, dst: out.buffer, dstDf64: dfTmp.buffer, op,
      }), [a, out, dfTmp]);
      dfTmp.dispose();
      return out;
    }
    const redAxes = normalizeAxes(axis, a.ndim).sort((x, y) => x - y);
    const redSet = new Set(redAxes);
    const outAxes = [];
    for (let d = 0; d < a.ndim; d++) if (!redSet.has(d)) outAxes.push(d);
    if (outAxes.length === 0) return reduceOp(a, op, null, { keepdims });

    const outShapeRaw = outAxes.map((d) => a.shape[d]);
    const finalShape = keepdims ? a.shape.map((s, d) => (redSet.has(d) ? 1 : s)) : outShapeRaw;
    const mOut = shapeSize(outShapeRaw);

    // Fast path: trailing contiguous reduction
    const isTrailing = redAxes.every((ax, i) => ax === outAxes.length + i);
    const out = ctx._alloc(finalShape, "f32");
    const dfTmp = ctx._alloc([mOut], "df64");
    if (isTrailing) {
      const kRed = redAxes.reduce((acc, d) => acc * a.shape[d], 1);
      ctx._enqueue((enc) => wg.tensor.encodeReduceContig(enc, {
        mOut, kRed, src: a.buffer, dst: out.buffer, dstDf64: dfTmp.buffer, op,
      }), [a, out, dfTmp]);
    } else {
      const outInStride = outAxes.map((d) => a.strides[d]);
      const redShape = redAxes.map((d) => a.shape[d]);
      const redInStride = redAxes.map((d) => a.strides[d]);
      ctx._enqueue((enc) => wg.tensor.encodeReduceStrided(enc, {
        outShape: outShapeRaw, outInStride, redShape, redInStride, src: a.buffer, dst: out.buffer, dstDf64: dfTmp.buffer, op,
      }), [a, out, dfTmp]);
    }
    dfTmp.dispose();
    return out;
  }

  const sum = (a, axis = null, opts) => reduceOp(a, 0, axis, opts);
  const mean = (a, axis = null, opts) => reduceOp(a, 1, axis, opts);
  const max = (a, axis = null, opts) => reduceOp(a, 2, axis, opts);
  const min = (a, axis = null, opts) => reduceOp(a, 3, axis, opts);

  /** Two-pass exact df64 variance (no catastrophic cancellation!). */
  function variance(a, axis = null, { ddof = 0, keepdims = false } = {}) {
    const mu = mean(a, axis, { keepdims: true });
    const diff = binaryOp(BINARY_OP.sub, a, mu);
    const ssq = reduceOp(diff, 5, axis, { keepdims });
    const redCount = axis === null
      ? a.size
      : normalizeAxes(axis, a.ndim).reduce((acc, d) => acc * a.shape[d], 1);
    const denom = Math.max(1, redCount - ddof);
    const out = unaryOp(UNARY_OP.mulAddScalar, ssq, 1.0 / denom, 0.0);
    mu.dispose(); diff.dispose(); ssq.dispose();
    return out;
  }

  function std(a, axis = null, opts) {
    const v = variance(a, axis, opts);
    const s = unaryOp(UNARY_OP.sqrt, v);
    v.dispose();
    return s;
  }

  function argExtreme(a, isMin, axis = null) {
    if (a.dtype !== "f32") throw new TypeError(`argmax/argmin expects f32 (got ${a.dtype})`);
    if (axis === null || axis === undefined) {
      const out = ctx._alloc([1], "u32");
      ctx._enqueue((enc) => wg.core.encodeArgmaxRows(enc, { mOut: 1, kRed: a.size, isMin, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    const ax = normalizeAxis(axis, a.ndim);
    const isLast = ax === a.ndim - 1;
    const src = isLast ? a : moveaxis(a, ax, a.ndim - 1);
    const outShape = src.shape.slice(0, -1);
    const mOut = shapeSize(outShape.length ? outShape : [1]);
    const kRed = src.shape[src.ndim - 1];
    const out = ctx._alloc(outShape.length ? outShape : [1], "u32");
    ctx._enqueue((enc) => wg.core.encodeArgmaxRows(enc, { mOut, kRed, isMin, input: src.buffer, output: out.buffer }), [src, out]);
    if (!isLast) src.dispose();
    return out;
  }

  const argmax = (a, axis = null) => argExtreme(a, false, axis);
  const argmin = (a, axis = null) => argExtreme(a, true, axis);

  function cumOp(a, isProd, axis = null) {
    if (a.dtype !== "f32") throw new TypeError(`cumsum/cumprod expects f32 (got ${a.dtype})`);
    if (axis === null || axis === undefined) {
      const out = ctx._alloc([a.size], "f32");
      ctx._enqueue((enc) => wg.core.encodeCumsumRowsF32(enc, { mOut: 1, kLen: a.size, isProd, input: a.buffer, output: out.buffer }), [a, out]);
      return out;
    }
    const ax = normalizeAxis(axis, a.ndim);
    const isLast = ax === a.ndim - 1;
    const src = isLast ? a : moveaxis(a, ax, a.ndim - 1);
    const mOut = shapeSize(src.shape.slice(0, -1));
    const kLen = src.shape[src.ndim - 1];
    const tmp = ctx._alloc(src.shape, "f32");
    ctx._enqueue((enc) => wg.core.encodeCumsumRowsF32(enc, { mOut, kLen, isProd, input: src.buffer, output: tmp.buffer }), [src, tmp]);
    if (!isLast) {
      const out = moveaxis(tmp, src.ndim - 1, ax);
      src.dispose(); tmp.dispose();
      return out;
    }
    return tmp;
  }

  const cumsum = (a, axis = null) => cumOp(a, false, axis);
  const cumprod = (a, axis = null) => cumOp(a, true, axis);

  function sortWithIndices(a) {
    if (a.ndim !== 1) throw new RangeError("sort/argsort currently expects a 1D array");
    const n = a.size;
    const keys = copy(a);
    const idx = arange(0, n, 1, { dtype: "u32" });
    if (a.dtype === "f32") {
      ctx._enqueue((enc) => wg.core.encodeRadixSortF32KV(enc, { n, keysIn: keys.buffer, valsIn: idx.buffer }), [keys, idx]);
    } else if (a.dtype === "u32") {
      ctx._enqueue((enc) => wg.core.encodeRadixSortKV(enc, { n, keysIn: keys.buffer, valsIn: idx.buffer }), [keys, idx]);
    } else if (a.dtype === "i32") {
      ctx._enqueue((enc) => wg.core.encodeRadixSortI32KV(enc, { n, keysIn: keys.buffer, valsIn: idx.buffer }), [keys, idx]);
    } else {
      keys.dispose(); idx.dispose();
      throw new TypeError(`sort/argsort supports f32, u32, i32 (got ${a.dtype})`);
    }
    return { values: keys, indices: idx };
  }

  function sort(a) { const r = sortWithIndices(a); r.indices.dispose(); return r.values; }
  function argsort(a) { const r = sortWithIndices(a); r.values.dispose(); return r.indices; }

  function take(a, indices) {
    if (a.dtype !== "f32") throw new TypeError("take expects f32 source array");
    const idx = indices instanceof WgArray
      ? (indices.dtype === "u32" ? indices : astype(indices, "u32"))
      : array(indices, null, { dtype: "u32" });
    const out = ctx._alloc(idx.shape, "f32");
    ctx._enqueue((enc) => wg.core.encodeGatherF32(enc, { n: idx.size, src: a.buffer, indices: idx.buffer, dst: out.buffer }), [a, idx, out]);
    if (idx !== indices && !(indices instanceof WgArray)) idx.dispose();
    return out;
  }

  /** Returns a compacted 1D array of sorted unique values (`u32` or `f32`). */
  async function unique(a) {
    if (a.ndim !== 1) throw new RangeError("unique expects a 1D array");
    const n = a.size;
    if (n === 0) return ctx._alloc([0], a.dtype);
    const sorted = sort(a);
    let keyU32 = sorted;
    if (a.dtype === "f32") {
      keyU32 = ctx._alloc([n], "u32");
      const pipe = await wg.getPipeline("core", "thrust_ops", "radix_f32_encode");
      ctx._enqueue(async (enc) => {
        const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(u, 0, new Uint32Array([n, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: sorted.buffer } }, { binding: 5, resource: { buffer: keyU32.buffer } }],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(n / 256)); pass.end();
        return u;
      }, [sorted, keyU32]);
    }
    const uniqBuf = ctx._alloc([n], "u32");
    const flagsBuf = ctx._alloc([n], "u32");
    const scanBuf = ctx._alloc([n], "u32");
    ctx._enqueue((enc) => wg.core.encodeUniqueU32(enc, {
      n, sortedKeys: keyU32.buffer, uniqueOut: uniqBuf.buffer, flagsOut: flagsBuf.buffer, scannedOut: scanBuf.buffer,
    }), [keyU32, uniqBuf, flagsBuf, scanBuf]);
    await flush();
    // Exact unique count = scanBuf[n - 1] + flagsBuf[n - 1]
    const lastScan = new Uint32Array(await readBufferBytes(scanBuf.buffer, n * 4))[n - 1];
    const lastFlag = new Uint32Array(await readBufferBytes(flagsBuf.buffer, n * 4))[n - 1];
    const count = lastScan + lastFlag;

    let out;
    if (a.dtype === "f32") {
      out = ctx._alloc([count], "f32");
      const pipe = await wg.getPipeline("core", "thrust_ops", "radix_f32_decode");
      ctx._enqueue(async (enc) => {
        const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(u, 0, new Uint32Array([count, 0, 0, 0]));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: uniqBuf.buffer } }, { binding: 4, resource: { buffer: out.buffer } }],
        });
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(count / 256)); pass.end();
        return u;
      }, [uniqBuf, out]);
      keyU32.dispose();
    } else {
      out = ctx._alloc([count], "u32");
      ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(uniqBuf.buffer, 0, out.buffer, 0, Math.max(4, count * 4)); }, [uniqBuf, out]);
    }
    sorted.dispose(); uniqBuf.dispose(); flagsBuf.dispose(); scanBuf.dispose();
    return out;
  }

  // ---------------- Products: matmul, dot, outer, einsum ----------------

  /**
   * Matrix multiply supporting ALL `wgnum` precision tiers:
   *   - `"f16"` -> `encodeHgemm` (requires `shader-f16`)
   *   - `"f32"` -> `encodeSgemm` / `encodeGemv` / `encodeBatchedSgemm`
   *   - `"df64"` -> `encodeDf64Gemm`
   *   - `"f64"` -> `encodeDgemm` (zero-copy `Float64Array`, exact `soft_f64` or CUDA-style Ozaki!)
   *   - `"tf72"` -> `encodeTf72Gemm` (72-bit!)
   *   - `"c64"` -> `encodeCgemm`
   */
  function matmul(A, B, opts = {}) {
    if (A.dtype !== B.dtype) throw new TypeError(`matmul: dtype mismatch (${A.dtype} vs ${B.dtype})`);
    const dt = A.dtype;

    // 1D @ 1D -> scalar dot product
    if (A.ndim === 1 && B.ndim === 1) return dot(A, B);

    // 2D @ 1D -> GEMV
    if (A.ndim === 2 && B.ndim === 1 && dt === "f32") {
      const [M, K] = A.shape;
      if (B.shape[0] !== K) throw new RangeError(`matmul shape mismatch: [${A.shape}] @ [${B.shape}]`);
      const out = ctx._alloc([M], "f32");
      ctx._enqueue((enc) => wg.blas.encodeGemv(enc, { M, N: K, A: A.buffer, x: B.buffer, y: out.buffer, trans: false }), [A, B, out]);
      return out;
    }

    // 1D @ 2D -> transposed GEMV
    if (A.ndim === 1 && B.ndim === 2 && dt === "f32") {
      const [K, N] = B.shape;
      if (A.shape[0] !== K) throw new RangeError(`matmul shape mismatch: [${A.shape}] @ [${B.shape}]`);
      const out = ctx._alloc([N], "f32");
      ctx._enqueue((enc) => wg.blas.encodeGemv(enc, { M: K, N, A: B.buffer, x: A.buffer, y: out.buffer, trans: true }), [A, B, out]);
      return out;
    }

    // 2D @ 2D (all 6 precision tiers!)
    if (A.ndim === 2 && B.ndim === 2) {
      const [M, K] = A.shape;
      const [K2, N] = B.shape;
      if (K !== K2) throw new RangeError(`matmul shape mismatch: [${M},${K}] @ [${K2},${N}]`);
      const out = ctx._alloc([M, N], dt);
      if (dt === "f32") {
        ctx._enqueue((enc) => wg.blas.encodeSgemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      } else if (dt === "f16") {
        ctx._enqueue((enc) => wg.blas.encodeHgemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      } else if (dt === "df64") {
        ctx._enqueue((enc) => wg.blas.encodeDf64Gemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      } else if (dt === "f64") {
        const useOzaki = opts.mode ? (opts.mode === "ozaki") : (M * N * K > 65536);
        if (useOzaki) {
          // Allocate Ozaki scratch from our LRU pool matching the active backend (`tensor-core` | `dp4a-int8` | `f32`)!
          const S = 7;
          const backend = opts.backend ?? wg.ozakiBackend ?? "f32";
          const isInt8 = backend === "dp4a-int8" || backend === "tensor-core-i8";
          const kBlkMax = isInt8
            ? Math.min(K, Math.max(4, Math.min(16384, opts.kBlock ?? 16384)))
            : Math.min(K, Math.max(4, Math.min(512, opts.kBlock ?? 512)));
          const kColUnits = isInt8 ? Math.ceil(kBlkMax / 4) : (Math.ceil(kBlkMax / 4) * 4);
          const nPad = Math.ceil(N / 4) * 4;
          const maxStorageBind = device.limits?.maxStorageBufferBindingSize ?? 134217728;
          const planeSizeC = M * nPad;
          const planeBytes = Math.max(16, planeSizeC * 4);
          const maxSlots = Math.min(S, Math.max(1, Math.floor(maxStorageBind / planeBytes)));
          const dExpA = ctx._alloc([Math.max(4, M)], "i32");
          const dExpB = ctx._alloc([Math.max(4, N)], "i32");
          const dAs   = ctx._alloc([Math.max(4, S * M * kColUnits)], isInt8 ? "u32" : "f32");
          const dBs   = ctx._alloc([Math.max(4, S * kColUnits * nPad)], isInt8 ? "u32" : "f32");
          const dP    = ctx._alloc([Math.max(4, maxSlots * planeSizeC)], isInt8 ? "i32" : "f32");
          const scratch = {
            dExpA: dExpA.buffer, dExpB: dExpB.buffer, dAs: dAs.buffer, dBs: dBs.buffer, dP: dP.buffer,
          };
          ctx._enqueue(
            (enc) => wg.blas.encodeDgemm(enc, {
              M, N, K, A: A.buffer, B: B.buffer, C: out.buffer,
              mode: "ozaki", backend, kBlock: opts.kBlock ?? (isInt8 ? 16384 : 512), scratch,
            }),
            [A, B, out, dExpA, dExpB, dAs, dBs, dP],
          );
          dExpA.dispose(); dExpB.dispose(); dAs.dispose(); dBs.dispose(); dP.dispose();
        } else {
          ctx._enqueue((enc) => wg.blas.encodeDgemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer, mode: "exact" }), [A, B, out]);
        }
      } else if (dt === "tf72") {
        ctx._enqueue((enc) => wg.core.encodeTf72Gemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      } else if (dt === "c64") {
        ctx._enqueue((enc) => wg.blas.encodeCgemm(enc, { M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      } else {
        out.dispose();
        throw new TypeError(`matmul: unsupported dtype "${dt}"`);
      }
      return out;
    }

    // Batched N-D @ N-D (f32)
    if (dt === "f32" && A.ndim >= 2 && B.ndim >= 2) {
      const M = A.shape[A.ndim - 2], K = A.shape[A.ndim - 1];
      const K2 = B.shape[B.ndim - 2], N = B.shape[B.ndim - 1];
      if (K !== K2) throw new RangeError(`batched matmul K mismatch: ${K} vs ${K2}`);
      const batchA = A.shape.slice(0, -2);
      const batchB = B.shape.slice(0, -2);
      if (batchA.join(",") !== batchB.join(",")) {
        throw new RangeError(`batched matmul requires matching batch dims (got [${batchA}] vs [${batchB}]; use np.einsum for general contractions)`);
      }
      const batch = shapeSize(batchA);
      const out = ctx._alloc([...batchA, M, N], "f32");
      ctx._enqueue((enc) => wg.tensor.encodeBatchedSgemm(enc, { batch, M, N, K, A: A.buffer, B: B.buffer, C: out.buffer }), [A, B, out]);
      return out;
    }
    throw new RangeError(`matmul: unsupported shapes [${A.shape}] @ [${B.shape}] for dtype "${dt}"`);
  }

  function dot(a, b) {
    if (a.ndim === 2 && b.ndim === 2) return matmul(a, b);
    if (a.ndim === 2 && b.ndim === 1) return matmul(a, b);
    if (a.ndim !== 1 || b.ndim !== 1 || a.size !== b.size) {
      throw new RangeError(`dot: shape mismatch [${a.shape}] vs [${b.shape}]`);
    }
    if (a.dtype === "f32" && b.dtype === "f32") {
      const prod = binaryOp(BINARY_OP.mul, a, b);
      const s = sum(prod);
      prod.dispose();
      return s;
    }
    if (a.dtype === "f64" && b.dtype === "f64") {
      const out = ctx._alloc([1], "f64");
      ctx._enqueue((enc) => wg.core.encodeF64DotPass1(enc, { n: a.size, a: a.buffer, b: b.buffer, partials: out.buffer, numWorkgroups: 1 }), [a, b, out]);
      return out;
    }
    if (a.dtype === "tf72" && b.dtype === "tf72") {
      const out = ctx._alloc([1], "tf72");
      ctx._enqueue((enc) => wg.core.encodeTf72DotPass1(enc, { n: a.size, a: a.buffer, b: b.buffer, partials: out.buffer, numWorkgroups: 1 }), [a, b, out]);
      return out;
    }
    throw new TypeError(`dot: unsupported dtypes ${a.dtype}, ${b.dtype}`);
  }

  function outer(a, b) {
    const x = a.ndim === 1 ? a : a.reshape([a.size]);
    const y = b.ndim === 1 ? b : b.reshape([b.size]);
    const out = zeros([x.size, y.size], { dtype: "f32" });
    ctx._enqueue((enc) => wg.blas.encodeGer(enc, { M: x.size, N: y.size, A: out.buffer, x: x.buffer, y: y.buffer, alpha: 1.0 }), [x, y, out]);
    if (x !== a) x.dispose();
    if (y !== b) y.dispose();
    return out;
  }

  function einsum(expr, A, B, { alpha = 1.0, beta = 0.0, mode = "ozaki", backend } = {}) {
    if (A.dtype === "f64" && B.dtype === "f64") {
      const plan = parseEinsumPlan(expr, A.shape, B.shape);
      const out = ctx._alloc(plan.outShape, "f64");
      ctx._enqueue((enc) => wg.tensor.encodeEinsumF64(enc, {
        expr, shapeA: A.shape, shapeB: B.shape, A: A.buffer, B: B.buffer, C: out.buffer, alpha, beta, mode, backend,
      }), [A, B, out]);
      return out;
    }
    if (A.dtype !== "f32" || B.dtype !== "f32") throw new TypeError("einsum requires matching f32 or f64 arrays");
    const plan = parseEinsumPlan(expr, A.shape, B.shape);
    const out = ctx._alloc(plan.outShape, "f32");
    ctx._enqueue((enc) => wg.tensor.encodeEinsum(enc, {
      expr, shapeA: A.shape, shapeB: B.shape, A: A.buffer, B: B.buffer, C: out.buffer, alpha, beta,
    }), [A, B, out]);
    return out;
  }

  // ---------------- np.linalg ----------------

  const linalg = {
    /** Lower-triangular Cholesky factor `L` such that `A = L @ L^T` (supports `"f32"`, `"f64"` Ozaki-TC, batched `[B, 16, 16]`, & `"tf72"`!). */
    async cholesky(A, { backend } = {}) {
      await flush();
      if (A.dtype === "f64") {
        if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("cholesky (f64) requires a square 2D matrix");
        const N = A.shape[0];
        const work = copy(A);
        const info = ctx._alloc([1], "u32");
        ctx._enqueue((enc) => wg.solver.encodeBlockedDpotrf(enc, { N, A: work.buffer, info: info.buffer, backend }), [work, info]);
        await flush();
        const code = await info.item();
        info.dispose();
        if (code !== 0) { work.dispose(); throw new Error(`linalg.cholesky (f64): matrix is not positive definite (info=${code})`); }
        const L = tril(work, 0);
        work.dispose();
        return L;
      }
      if (A.dtype === "tf72") {
        if (A.ndim !== 2 || A.shape[0] !== A.shape[1] || A.shape[0] > 32) {
          throw new RangeError("tf72 cholesky requires square matrix with N <= 32");
        }
        const n = A.shape[0];
        const bDummy = ctx._alloc([n], "tf72");
        const L = ctx._alloc([n, n], "tf72");
        const xDummy = ctx._alloc([n], "tf72");
        const st = ctx._alloc([1], "u32");
        ctx._enqueue((enc) => wg.core.encodeTf72PotrfSolve(enc, {
          n, A: A.buffer, b: bDummy.buffer, L: L.buffer, x: xDummy.buffer, status: st.buffer,
        }), [A, bDummy, L, xDummy, st]);
        await flush();
        const code = await st.item();
        bDummy.dispose(); xDummy.dispose(); st.dispose();
        if (code !== 0) { L.dispose(); throw new Error(`linalg.cholesky (tf72): matrix not SPD (failed at row ${code})`); }
        return L;
      }
      if (A.ndim === 3 && A.shape[1] === 16 && A.shape[2] === 16) {
        const batch = A.shape[0];
        const L = copy(A);
        const info = ctx._alloc([batch], "u32");
        ctx._enqueue((enc) => wg.solver.encodePotrfBatched16(enc, { batch, A: L.buffer, info: info.buffer }), [L, info]);
        await flush();
        info.dispose();
        return L;
      }
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("cholesky requires a square 2D matrix (or [B, 16, 16])");
      const N = A.shape[0];
      const work = copy(A);
      const info = ctx._alloc([1], "u32");
      ctx._enqueue((enc) => wg.solver.encodeBlockedPotrf(enc, { N, A: work.buffer, info: info.buffer }), [work, info]);
      await flush();
      const code = await info.item();
      info.dispose();
      if (code !== 0) { work.dispose(); throw new Error(`linalg.cholesky: matrix is not positive definite (info=${code})`); }
      const L = tril(work, 0);
      work.dispose();
      return L;
    },

    /** General linear solve `A @ X = B` (`A`: `[N, N]`, `B`: `[N]` or `[N, nrhs]`; supports `f32`, full IEEE-754 `f64` Ozaki-TC, & `tf72` SPD!). */
    async solve(A, b, { refineIters = 0, spd = false, backend } = {}) {
      await flush();
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("linalg.solve: A must be square 2D");
      const N = A.shape[0];
      const is1D = b.ndim === 1;
      const nrhs = is1D ? 1 : b.shape[1];
      if (b.shape[0] !== N) throw new RangeError(`linalg.solve: shape mismatch A[${N},${N}] vs b[${b.shape}]`);

      if (A.dtype === "f64" && b.dtype === "f64") {
        const X = ctx._alloc(is1D ? [N] : [N, nrhs], "f64");
        const { info } = spd
          ? await wg.solver.solveCholeskyF64({ N, A: A.buffer, B: b.buffer, X: X.buffer, nrhs, backend })
          : await wg.solver.solveLuF64({ N, A: A.buffer, B: b.buffer, X: X.buffer, nrhs, backend });
        if (info !== 0) { X.dispose(); throw new Error(`linalg.solve (f64): singular/non-SPD matrix (info=${info})`); }
        return X;
      }

      if (A.dtype === "tf72" && b.dtype === "tf72") {
        if (!is1D || N > 32) throw new RangeError("tf72 solve currently supports 1D RHS with N <= 32");
        const L = ctx._alloc([N, N], "tf72");
        const x = ctx._alloc([N], "tf72");
        const st = ctx._alloc([1], "u32");
        ctx._enqueue((enc) => wg.core.encodeTf72PotrfSolve(enc, { n: N, A: A.buffer, b: b.buffer, L: L.buffer, x: x.buffer, status: st.buffer }), [A, b, L, x, st]);
        await flush();
        const code = await st.item();
        L.dispose(); st.dispose();
        if (code !== 0) { x.dispose(); throw new Error(`linalg.solve (tf72): Cholesky failed at row ${code}`); }
        return x;
      }

      const X = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      const { info } = await wg.solver.solveLu({ N, A: A.buffer, B: b.buffer, X: X.buffer, nrhs, refineIters });
      if (info !== 0) { X.dispose(); throw new Error(`linalg.solve: singular matrix (info=${info})`); }
      return X;
    },

    /** Matrix inverse `A^{-1}` via blocked LU + partial pivoting (supports `"f32"` & `"f64"`!). */
    async inv(A, opts = {}) {
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("linalg.inv: A must be square 2D");
      const I = eye(A.shape[0], A.shape[0], 0, { dtype: A.dtype === "f64" ? "f64" : "f32" });
      try {
        return await linalg.solve(A, I, opts);
      } finally {
        I.dispose();
      }
    },

    /** Sign and natural log of `|det(A)|` via blocked LU + partial pivoting (supports `"f32"` & `"f64"`!). */
    async slogdet(A, { backend } = {}) {
      await flush();
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("linalg.slogdet: A must be square 2D");
      const N = A.shape[0];
      const work = copy(A);
      const ipiv = ctx._alloc([N], "u32");
      const info = ctx._alloc([1], "u32");
      if (A.dtype === "f64") {
        ctx._enqueue((enc) => wg.solver.encodeBlockedDgetrf(enc, { N, A: work.buffer, ipiv: ipiv.buffer, info: info.buffer, backend }), [work, ipiv, info]);
        await flush();
        const [pivArr, luArr, code] = await Promise.all([ipiv.toArray(), work.toArray(), info.item()]);
        work.dispose(); ipiv.dispose(); info.dispose();
        if (code !== 0) return { sign: 0, logabsdet: -Infinity };
        let sign = 1, logabs = 0;
        for (let i = 0; i < N; i++) {
          if (pivArr[i] !== i) sign = -sign;
          const v = luArr[i * N + i];
          if (v === 0) return { sign: 0, logabsdet: -Infinity };
          if (v < 0) sign = -sign;
          logabs += Math.log(Math.abs(v));
        }
        return { sign, logabsdet: logabs };
      }
      ctx._enqueue((enc) => wg.solver.encodeBlockedGetrf(enc, { N, A: work.buffer, ipiv: ipiv.buffer, info: info.buffer }), [work, ipiv, info]);
      const d = diag(work, 0);
      await flush();
      const [pivArr, diagArr, code] = await Promise.all([ipiv.toArray(), d.toArray(), info.item()]);
      work.dispose(); ipiv.dispose(); info.dispose(); d.dispose();
      if (code !== 0) return { sign: 0, logabsdet: -Infinity };
      let sign = 1;
      for (let i = 0; i < N; i++) if (pivArr[i] !== i) sign = -sign;
      let logabs = 0;
      for (let i = 0; i < N; i++) {
        const v = diagArr[i];
        if (v === 0) return { sign: 0, logabsdet: -Infinity };
        if (v < 0) sign = -sign;
        logabs += Math.log(Math.abs(v));
      }
      return { sign, logabsdet: logabs };
    },

    /** Matrix determinant `det(A)`. */
    async det(A, opts) {
      const { sign, logabsdet } = await linalg.slogdet(A, opts);
      return sign === 0 ? 0 : sign * Math.exp(logabsdet);
    },

    /** Thin QR factorization `A = Q @ R` (`M >= N`, supports `"f32"` AND full IEEE-754 `"f64"` GPU Householder QR!). */
    async qr(A, { backend } = {}) {
      await flush();
      if (A.ndim !== 2 || A.shape[0] < A.shape[1]) throw new RangeError(`linalg.qr requires 2D M >= N (got [${A.shape}])`);
      const [M, N] = A.shape;
      if (A.dtype === "f64") {
        const work = copy(A);
        const tau = ctx._alloc([N], "f64");
        const Q = ctx._alloc([M, N], "f64");
        const R = ctx._alloc([N, N], "f64");
        ctx._enqueue((enc) => wg.solver.encodeBlockedDgeqrf(enc, { M, N, A: work.buffer, tauOut: tau.buffer, backend }), [work, tau]);
        ctx._enqueue((enc) => wg.solver.encodeDqrFormQ(enc, { M, N, A: work.buffer, tau: tau.buffer, Q: Q.buffer }), [work, tau, Q]);
        ctx._enqueue((enc) => wg.solver.encodeDsubmatrixCopy(enc, {
          rows: N, cols: N, src: work.buffer, dst: R.buffer, ldSrc: N, ldDst: N, upperOnly: true, zeroOutside: true,
        }), [work, R]);
        await flush();
        work.dispose(); tau.dispose();
        return { Q, R };
      }
      if (N <= 32) {
        const Q32 = zeros([M, 32], { dtype: "f32" });
        const R32 = zeros([32, 32], { dtype: "f32" });
        ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
          shape: [M, N], strIn: [N, 1], strOut: [32, 1], inOffset: 0, outOffset: 0, input: A.buffer, output: Q32.buffer,
        }), [A, Q32]);
        ctx._enqueue((enc) => wg.solver.encodeTsOrthQr32(enc, { M, P: N, Q: Q32.buffer, R: R32.buffer, completeBasis: true }), [Q32, R32]);
        const Q = slice(Q32, null, [0, N]);
        const R = slice(R32, [0, N], [0, N]);
        Q32.dispose(); R32.dispose();
        await flush();
        return { Q, R };
      }
      // General blocked QR for N > 32: factor A into compact-WY Householder reflectors & reconstruct Q cleanly
      const work = copy(A);
      const tau = ctx._alloc([N], "f32");
      ctx._enqueue((enc) => wg.solver.encodeBlockedGeqrf(enc, { M, N, A: work.buffer, tauOut: tau.buffer }), [work, tau]);
      const Rfull = triu(work, 0);
      const R = slice(Rfull, [0, N], [0, N]);
      await flush();
      const [hHost, tauHost] = await Promise.all([work.toArray(), tau.toArray()]);
      work.dispose(); tau.dispose(); Rfull.dispose();
      // Backward Householder accumulation Q = H_0 H_1 ... H_{N-1} I_{M x N}
      const qHost = new Float32Array(M * N);
      for (let i = 0; i < N; i++) qHost[i * N + i] = 1.0;
      for (let j = N - 1; j >= 0; j--) {
        const tj = tauHost[j];
        if (tj === 0) continue;
        for (let c = j; c < N; c++) {
          let dotv = qHost[j * N + c];
          for (let r = j + 1; r < M; r++) dotv += hHost[r * N + j] * qHost[r * N + c];
          const s = tj * dotv;
          qHost[j * N + c] -= s;
          for (let r = j + 1; r < M; r++) qHost[r * N + c] -= s * hHost[r * N + j];
        }
      }
      const Q = array(qHost, [M, N], { dtype: "f32" });
      return { Q, R };
    },

    /** Singular Value Decomposition `A = U @ diag(S) @ Vt` (batched `[B, 16, 16]`, exact thin `min(M, N) <= 32`, or randomized low-rank `rank`!). */
    async svd(A, { rank = null, sweeps = 10, powerIters = 1 } = {}) {
      await flush();
      if (A.ndim === 3 && A.shape[1] === 16 && A.shape[2] === 16) {
        const B = A.shape[0];
        const U = ctx._alloc([B, 16, 16], "f32");
        const S = ctx._alloc([B, 16], "f32");
        const V = ctx._alloc([B, 16, 16], "f32");
        ctx._enqueue((enc) => wg.solver.encodeGesvdjBatched16(enc, { batch: B, A: A.buffer, U: U.buffer, S: S.buffer, V: V.buffer, sweeps }), [A, U, S, V]);
        const Vt = transpose(V, [0, 2, 1]);
        V.dispose();
        await flush();
        return { U, S, Vt };
      }
      if (A.ndim !== 2) throw new RangeError("linalg.svd requires a 2D matrix (or batched [B, 16, 16])");
      const [M, N] = A.shape;
      if (!rank && Math.min(M, N) <= 32) {
        if (M >= N) {
          const U = ctx._alloc([M, N], "f32");
          const S = ctx._alloc([N], "f32");
          const V = ctx._alloc([N, N], "f32");
          ctx._enqueue((enc) => wg.solver.encodeSvdRectThin(enc, { M, N, A: A.buffer, U: U.buffer, S: S.buffer, V: V.buffer, sweeps }), [A, U, S, V]);
          const Vt = transpose(V);
          V.dispose();
          await flush();
          return { U, S, Vt };
        }
        // Wide matrix M < N (M <= 32): SVD(A^T) -> U_t S V_t^T => A = V_t S U_t^T
        const At = transpose(A);
        const Ut = ctx._alloc([N, M], "f32");
        const S = ctx._alloc([M], "f32");
        const VtSmall = ctx._alloc([M, M], "f32");
        ctx._enqueue((enc) => wg.solver.encodeSvdRectThin(enc, { M: N, N: M, A: At.buffer, U: Ut.buffer, S: S.buffer, V: VtSmall.buffer, sweeps }), [At, Ut, S, VtSmall]);
        const Vt = transpose(Ut);
        At.dispose(); Ut.dispose();
        await flush();
        return { U: VtSmall, S, Vt };
      }
      // Large matrix -> turnkey randomized low-rank SVD (`gesvdr`)
      const k = Math.min(rank ?? 16, 32, M, N);
      const U = ctx._alloc([M, k], "f32");
      const S = ctx._alloc([k], "f32");
      const V = ctx._alloc([N, k], "f32");
      await wg.solver.solveSvdLowRank({ M, N, A: A.buffer, U: U.buffer, S: S.buffer, V: V.buffer, rank: k, powerIters, sweeps });
      const Vt = transpose(V);
      V.dispose();
      await flush();
      return { U, S, Vt };
    },

    /** Symmetric eigendecomposition `A @ V = V @ diag(W)` (batched `[B, 16, 16]`, exact `N <= 32`, or top-`k` randomized `syevdx`!). */
    async eigh(A, { k = null, sweeps = 10, powerIters = 2, descending = false } = {}) {
      await flush();
      if (A.ndim === 3 && A.shape[1] === 16 && A.shape[2] === 16) {
        const B = A.shape[0];
        const V = ctx._alloc([B, 16, 16], "f32");
        const W = ctx._alloc([B, 16], "f32");
        ctx._enqueue((enc) => wg.solver.encodeSyevjBatched16(enc, { batch: B, A: A.buffer, V: V.buffer, W: W.buffer, sweeps }), [A, V, W]);
        await flush();
        return { eigenvalues: W, eigenvectors: V, W, V };
      }
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("linalg.eigh requires a square symmetric matrix");
      const N = A.shape[0];
      if (!k && N <= 32) {
        const A32 = zeros([32, 32], { dtype: "f32" });
        const V32 = ctx._alloc([32, 32], "f32");
        const W32 = ctx._alloc([32], "f32");
        // Pad unused diagonal slots with huge sentinel so active N eigenvalues sort cleanly to front!
        const padVal = descending ? -1e30 : 1e30;
        const padDiag = full([32], padVal, { dtype: "f32" });
        const padMat = diag(padDiag, 0);
        padDiag.dispose();
        ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(padMat.buffer, 0, A32.buffer, 0, 32 * 32 * 4); }, [padMat, A32]);
        padMat.dispose();
        ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
          shape: [N, N], strIn: [N, 1], strOut: [32, 1], inOffset: 0, outOffset: 0, input: A.buffer, output: A32.buffer,
        }), [A, A32]);
        ctx._enqueue((enc) => wg.solver.encodeSyevj32(enc, { A: A32.buffer, V: V32.buffer, W: W32.buffer, sweeps, descending }), [A32, V32, W32]);
        const W = slice(W32, [0, N]);
        const V = slice(V32, [0, N], [0, N]);
        A32.dispose(); V32.dispose(); W32.dispose();
        await flush();
        return { eigenvalues: W, eigenvectors: V, W, V };
      }
      const topK = Math.min(k ?? 16, 32, N);
      const V = ctx._alloc([N, topK], "f32");
      const W = ctx._alloc([topK], "f32");
      await wg.solver.solveSyevTopK({ N, A: A.buffer, V: V.buffer, W: W.buffer, k: topK, powerIters, sweeps });
      return { eigenvalues: W, eigenvectors: V, W, V };
    },

    async eigvalsh(A, opts) {
      const r = await linalg.eigh(A, opts);
      r.V.dispose();
      return r.W;
    },

    /** Moore-Penrose pseudoinverse `A^+ = V @ diag(1/S) @ U^T`. */
    async pinv(A, { rcond = 1e-5, rank = null } = {}) {
      const { U, S, Vt } = await linalg.svd(A, { rank });
      const sHost = await S.toArray();
      let sMax = 0;
      for (let i = 0; i < sHost.length; i++) if (sHost[i] > sMax) sMax = sHost[i];
      const cut = rcond * sMax;
      const invS = new Float32Array(sHost.length);
      for (let i = 0; i < sHost.length; i++) invS[i] = sHost[i] > cut ? (1.0 / sHost[i]) : 0.0;
      const invSArr = array(invS, [invS.length, 1], { dtype: "f32" });
      const Ut = transpose(U);
      const V = transpose(Vt);
      const scaledUt = binaryOp(BINARY_OP.mul, invSArr, Ut);
      const out = matmul(V, scaledUt);
      U.dispose(); S.dispose(); Vt.dispose(); invSArr.dispose(); Ut.dispose(); V.dispose(); scaledUt.dispose();
      await flush();
      return out;
    },

    /** Least-squares solution `min ||A x - b||_2` via SVD pseudoinverse. */
    async lstsq(A, b, opts = {}) {
      const Ap = await linalg.pinv(A, opts);
      const x = matmul(Ap, b);
      Ap.dispose();
      await flush();
      return x;
    },

    /** Vector / Matrix norm (`ord`: `2` / `"fro"` (exact df64!), `1`, `Infinity`, `-Infinity`). */
    norm(x, ord = 2, axis = null, { keepdims = false } = {}) {
      if (ord === 2 || ord === "fro" || ord === null) return reduceOp(x, 4, axis, { keepdims });
      if (ord === 1) {
        const ax = abs(x);
        const r = sum(ax, axis, { keepdims });
        ax.dispose();
        return r;
      }
      if (ord === Infinity) {
        const ax = abs(x);
        const r = max(ax, axis, { keepdims });
        ax.dispose();
        return r;
      }
      if (ord === -Infinity) {
        const ax = abs(x);
        const r = min(ax, axis, { keepdims });
        ax.dispose();
        return r;
      }
      throw new RangeError(`linalg.norm: unsupported ord=${ord}`);
    },

    trace(A, offset = 0) {
      const d = diag(A, offset);
      const s = sum(d);
      d.dispose();
      return s;
    },

    async matrixRank(A, tol = null) {
      const { U, S, Vt } = await linalg.svd(A);
      const sHost = await S.toArray();
      U.dispose(); S.dispose(); Vt.dispose();
      let sMax = 0;
      for (const v of sHost) if (v > sMax) sMax = v;
      const t = tol ?? (sMax * Math.max(A.shape[0], A.shape[1]) * 1.1920929e-7);
      let r = 0;
      for (const v of sHost) if (v > t) r++;
      return r;
    },

    async cond(A) {
      const { U, S, Vt } = await linalg.svd(A);
      const sHost = await S.toArray();
      U.dispose(); S.dispose(); Vt.dispose();
      let mn = Infinity, mx = 0;
      for (const v of sHost) { if (v > mx) mx = v; if (v < mn) mn = v; }
      return mn === 0 ? Infinity : mx / mn;
    },

    multiDot(arrays) {
      if (!arrays.length) throw new RangeError("multiDot requires >= 1 matrix");
      let cur = copy(arrays[0]);
      for (let i = 1; i < arrays.length; i++) {
        const next = matmul(cur, arrays[i]);
        cur.dispose();
        cur = next;
      }
      return cur;
    },
  };
  linalg.matrix_rank = linalg.matrixRank;
  linalg.multi_dot = linalg.multiDot;

  // ---------------- np.fft (C2C, R2C, C2R, Arbitrary-N Bluestein, 2D, 3D, f16 & df64!) ----------------

  function getDf64Twiddles(n) {
    if (!df64TwiddleCache.has(n)) {
      const tw = buildDf64FftTwiddles(n);
      const ref = makeBufRef(tw.byteLength);
      writeAligned(ref.buffer, tw);
      df64TwiddleCache.set(n, ref);
    }
    return df64TwiddleCache.get(n).buffer;
  }

  function fft1d(x, { inverse = false, n = null, scale = undefined } = {}) {
    const N = n ?? x.shape[x.ndim - 1];
    const batch = x.ndim === 1 ? 1 : shapeSize(x.shape.slice(0, -1));
    const outShape = x.ndim === 1 ? [N] : [...x.shape.slice(0, -1), N];

    if (x.dtype === "df64") {
      if (!isPow2(N) || N < 64 || N > 1024) throw new RangeError("df64 FFT requires power-of-2 N in 64..1024");
      const out = ctx._alloc(outShape, "df64");
      const tw = getDf64Twiddles(N);
      ctx._enqueue((enc) => wg.fft.encodeFft1dDf64(enc, { n: N, batch, input: x.buffer, twiddles: tw, output: out.buffer, inverse, scale }), [x, out]);
      return out;
    }

    if (x.dtype === "f16") {
      const nC = n ?? (x.shape[x.ndim - 1] >>> 1);
      const out = ctx._alloc(x.shape, "f16");
      ctx._enqueue((enc) => wg.fft.encodeFft1dC2CF16(enc, { n: nC, batch, input: x.buffer, output: out.buffer, inverse }), [x, out]);
      return out;
    }

    let src = x;
    let ownsSrc = false;
    if (x.dtype === "f32") {
      src = astype(x, "c64");
      ownsSrc = true;
    } else if (x.dtype !== "c64") {
      throw new TypeError(`fft expects f32, c64, f16, or df64 (got ${x.dtype})`);
    }

    // Pad or truncate along last axis if explicit `n` differs
    if (N !== x.shape[x.ndim - 1]) {
      const curN = x.shape[x.ndim - 1];
      const padded = zeros([batch, N * 2], { dtype: "f32" });
      const copyN = Math.min(curN, N) * 2;
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
        shape: [batch, copyN], strIn: [curN * 2, 1], strOut: [N * 2, 1], inOffset: 0, outOffset: 0, input: src.buffer, output: padded.buffer,
      }), [src, padded]);
      if (ownsSrc) src.dispose();
      src = new WgArray(ctx, padded._bufRef, outShape, "c64");
      padded.dispose();
      ownsSrc = true;
    }

    const out = ctx._alloc(outShape, "c64");
    ctx._enqueue((enc) => wg.fft.encodeFft1dArbitrary(enc, { n: N, batch, input: src.buffer, output: out.buffer, inverse, scale }), [src, out]);
    if (ownsSrc) src.dispose();
    return out;
  }

  function rfft(x, { n = null } = {}) {
    if (x.dtype !== "f32") throw new TypeError("rfft expects real f32 input");
    const curN = x.shape[x.ndim - 1];
    const N = n ?? curN;
    const batch = x.ndim === 1 ? 1 : shapeSize(x.shape.slice(0, -1));
    let src = x, ownsSrc = false;
    if (N !== curN) {
      src = zeros(x.ndim === 1 ? [N] : [...x.shape.slice(0, -1), N], { dtype: "f32" });
      const copyN = Math.min(curN, N);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
        shape: [batch, copyN], strIn: [curN, 1], strOut: [N, 1], inOffset: 0, outOffset: 0, input: x.buffer, output: src.buffer,
      }), [x, src]);
      ownsSrc = true;
    }
    const half = (N >>> 1) + 1;
    const outShape = x.ndim === 1 ? [half] : [...x.shape.slice(0, -1), half];
    if (isPow2(N) && N >= 128 && N <= 4096) {
      const out = ctx._alloc(outShape, "c64");
      ctx._enqueue((enc) => wg.fft.encodeFft1dR2C(enc, { n: N, batch, input: src.buffer, output: out.buffer }), [src, out]);
      if (ownsSrc) src.dispose();
      return out;
    }
    // Arbitrary-N fallback via Bluestein C2C -> slice first N/2 + 1 complex bins!
    const fullSpec = fft1d(src, { inverse: false, n: N });
    if (ownsSrc) src.dispose();
    const out = ctx._alloc(outShape, "c64");
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
      shape: [batch, half * 2], strIn: [N * 2, 1], strOut: [half * 2, 1], inOffset: 0, outOffset: 0, input: fullSpec.buffer, output: out.buffer,
    }), [fullSpec, out]);
    fullSpec.dispose();
    return out;
  }

  function irfft(x, { n = null } = {}) {
    if (x.dtype !== "c64") throw new TypeError("irfft expects complex c64 input");
    const half = x.shape[x.ndim - 1];
    const N = n ?? ((half - 1) * 2);
    const batch = x.ndim === 1 ? 1 : shapeSize(x.shape.slice(0, -1));
    const outShape = x.ndim === 1 ? [N] : [...x.shape.slice(0, -1), N];
    if (isPow2(N) && N >= 128 && N <= 4096) {
      const out = ctx._alloc(outShape, "f32");
      ctx._enqueue((enc) => wg.fft.encodeFft1dC2R(enc, { n: N, batch, input: x.buffer, output: out.buffer }), [x, out]);
      return out;
    }
    // Arbitrary-N Hermitian reconstruction on host? Keep GPU-native via conjugate mirror if N small or full ifft!
    const full = ctx._alloc([batch, N], "c64");
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
      shape: [batch, Math.min(half, N) * 2], strIn: [half * 2, 1], strOut: [N * 2, 1], inOffset: 0, outOffset: 0, input: x.buffer, output: full.buffer,
    }), [x, full]);
    // Mirror Hermitian bins [1 .. ceil(N/2)-1] -> [N-1 .. half] via conj + strided copy?
    // Even cleaner: for arbitrary non-pow2 N, mirror k -> N - k with conj!
    const conjX = conj(x);
    const mirrorCount = N - half;
    if (mirrorCount > 0) {
      for (let k = 1; k <= mirrorCount; k++) {
        const dstIdx = N - k;
        ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
          shape: [batch, 2], strIn: [half * 2, 1], strOut: [N * 2, 1], inOffset: k * 2, outOffset: dstIdx * 2, input: conjX.buffer, output: full.buffer,
        }), [conjX, full]);
      }
    }
    conjX.dispose();
    const inv = fft1d(full, { inverse: true, n: N });
    full.dispose();
    const re = real(inv);
    inv.dispose();
    return re.reshape(outShape);
  }

  function fft2(x, { inverse = false } = {}) {
    if (x.ndim < 2) throw new RangeError("fft2 requires at least 2D array");
    const H = x.shape[x.ndim - 2], W = x.shape[x.ndim - 1];
    const batch = x.ndim === 2 ? 1 : shapeSize(x.shape.slice(0, -2));
    const src = x.dtype === "f32" ? astype(x, "c64") : x;
    const scratch = ctx._alloc(src.shape, "c64");
    const out = ctx._alloc(src.shape, "c64");
    ctx._enqueue((enc) => wg.fft.encodeFft2dC2C(enc, { H, W, batch, input: src.buffer, scratch: scratch.buffer, output: out.buffer, inverse }), [src, scratch, out]);
    scratch.dispose();
    if (src !== x) src.dispose();
    return out;
  }

  function rfft2(x) {
    if (x.ndim < 2 || x.dtype !== "f32") throw new RangeError("rfft2 requires >= 2D f32 input");
    const H = x.shape[x.ndim - 2], W = x.shape[x.ndim - 1];
    const batch = x.ndim === 2 ? 1 : shapeSize(x.shape.slice(0, -2));
    const outShape = [...x.shape.slice(0, -2), H, (W >>> 1) + 1];
    const scratch = ctx._alloc(outShape, "c64");
    const out = ctx._alloc(outShape, "c64");
    ctx._enqueue((enc) => wg.fft.encodeFft2dR2C(enc, { H, W, batch, input: x.buffer, scratch: scratch.buffer, output: out.buffer }), [x, scratch, out]);
    scratch.dispose();
    return out;
  }

  function irfft2(x, { s = null } = {}) {
    if (x.ndim < 2 || x.dtype !== "c64") throw new RangeError("irfft2 requires >= 2D c64 input");
    const H = s ? s[0] : x.shape[x.ndim - 2];
    const W = s ? s[1] : ((x.shape[x.ndim - 1] - 1) * 2);
    const batch = x.ndim === 2 ? 1 : shapeSize(x.shape.slice(0, -2));
    const scratch = ctx._alloc(x.shape, "c64");
    const out = ctx._alloc([...x.shape.slice(0, -2), H, W], "f32");
    ctx._enqueue((enc) => wg.fft.encodeFft2dC2R(enc, { H, W, batch, input: x.buffer, scratch: scratch.buffer, output: out.buffer }), [x, scratch, out]);
    scratch.dispose();
    return out;
  }

  function fftn(x, { inverse = false } = {}) {
    if (x.ndim === 1) return fft1d(x, { inverse });
    if (x.ndim === 2) return fft2(x, { inverse });
    if (x.ndim === 3) {
      const [D, H, W] = x.shape;
      const src = x.dtype === "f32" ? astype(x, "c64") : x;
      const scratch = ctx._alloc([D, H, W], "c64");
      const out = ctx._alloc([D, H, W], "c64");
      ctx._enqueue((enc) => wg.fft.encodeFft3dC2C(enc, { D, H, W, batch: 1, input: src.buffer, scratch: scratch.buffer, output: out.buffer, inverse }), [src, scratch, out]);
      scratch.dispose();
      if (src !== x) src.dispose();
      return out;
    }
    throw new RangeError(`fftn supports 1D, 2D, and 3D arrays (got ${x.ndim}D)`);
  }

  function fftfreq(n, d = 1.0) {
    const vals = new Float32Array(n);
    const inv = 1.0 / (n * d);
    const mid = Math.floor((n - 1) / 2) + 1;
    for (let i = 0; i < mid; i++) vals[i] = i * inv;
    for (let i = mid; i < n; i++) vals[i] = (i - n) * inv;
    return array(vals, [n], { dtype: "f32" });
  }

  function rfftfreq(n, d = 1.0) {
    const half = (n >>> 1) + 1;
    const vals = new Float32Array(half);
    const inv = 1.0 / (n * d);
    for (let i = 0; i < half; i++) vals[i] = i * inv;
    return array(vals, [half], { dtype: "f32" });
  }

  function fftshift(x) {
    if (x.ndim !== 1) throw new RangeError("fftshift currently supports 1D arrays");
    const n = x.shape[0];
    const half = n >>> 1;
    if (x.dtype === "f32") {
      const a = slice(x, [n - half, n]);
      const b = slice(x, [0, n - half]);
      const out = concatenate([a, b], 0);
      a.dispose(); b.dispose();
      return out;
    }
    if (x.dtype === "c64") {
      const out = ctx._alloc([n], "c64");
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [half * 2], strIn: [1], strOut: [1], inOffset: (n - half) * 2, outOffset: 0, input: x.buffer, output: out.buffer }), [x, out]);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [(n - half) * 2], strIn: [1], strOut: [1], inOffset: 0, outOffset: half * 2, input: x.buffer, output: out.buffer }), [x, out]);
      return out;
    }
    throw new TypeError(`fftshift supports f32 and c64 (got ${x.dtype})`);
  }

  function ifftshift(x) {
    if (x.ndim !== 1) throw new RangeError("ifftshift currently supports 1D arrays");
    const n = x.shape[0];
    const half = (n + 1) >>> 1;
    if (x.dtype === "f32") {
      const a = slice(x, [half, n]);
      const b = slice(x, [0, half]);
      const out = concatenate([a, b], 0);
      a.dispose(); b.dispose();
      return out;
    }
    if (x.dtype === "c64") {
      const out = ctx._alloc([n], "c64");
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [(n - half) * 2], strIn: [1], strOut: [1], inOffset: half * 2, outOffset: 0, input: x.buffer, output: out.buffer }), [x, out]);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [half * 2], strIn: [1], strOut: [1], inOffset: 0, outOffset: (n - half) * 2, input: x.buffer, output: out.buffer }), [x, out]);
      return out;
    }
    throw new TypeError(`ifftshift supports f32 and c64 (got ${x.dtype})`);
  }

  const fft = {
    fft: (x, opts) => fft1d(x, { ...(opts ?? {}), inverse: false }),
    ifft: (x, opts) => fft1d(x, { ...(opts ?? {}), inverse: true }),
    rfft,
    irfft,
    fft2: (x) => fft2(x, { inverse: false }),
    ifft2: (x) => fft2(x, { inverse: true }),
    rfft2,
    irfft2,
    fftn: (x) => fftn(x, { inverse: false }),
    ifftn: (x) => fftn(x, { inverse: true }),
    fftfreq,
    rfftfreq,
    fftshift,
    ifftshift,
  };

  // ---------------- np.random (Philox4x32-10 bit-exact GPU RNG!) ----------------

  function nextRng(n, seedOverride = null) {
    const seed = seedOverride !== null && seedOverride !== undefined ? BigInt(seedOverride) : rngSeed;
    const offset = rngOffset;
    rngOffset += Math.ceil(n / 4) + 1;
    return { seed, offset };
  }

  function allocPhilox(sh, dtype, nVec4) {
    const ref = makeBufRef(Math.max(16, nVec4 * 16));
    return new WgArray(ctx, ref, sh, dtype);
  }

  const random = {
    seed(s) { rngSeed = BigInt(s); rngOffset = 0; },

    uniform(low = 0.0, high = 1.0, shape = [1], { seed = null, dtype = "f32" } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      if (dtype === "df64") {
        const nVec4 = Math.ceil(n / 2);
        const { seed: sd, offset } = nextRng(nVec4 * 4, seed);
        const out = allocPhilox(sh, "df64", nVec4);
        ctx._enqueue((enc) => wg.rand.encodePhiloxUniformDf64(enc, { nVec4, output: out.buffer, seed: sd, offset }), [out]);
        return out;
      }
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const raw = allocPhilox(sh, "f32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxUniform(enc, { nVec4, output: raw.buffer, seed: sd, offset }), [raw]);
      if (low === 0.0 && high === 1.0) return raw;
      const out = unaryOp(UNARY_OP.mulAddScalar, raw, high - low, low);
      raw.dispose();
      return out;
    },

    rand(...dims) { return random.uniform(0.0, 1.0, dims.length ? dims : [1]); },

    normal(loc = 0.0, scale = 1.0, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = allocPhilox(sh, "f32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxNormal(enc, { nVec4, output: out.buffer, mean: loc, stddev: scale, seed: sd, offset }), [out]);
      return out;
    },

    randn(...dims) { return random.normal(0.0, 1.0, dims.length ? dims : [1]); },

    poisson(lam = 1.0, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = allocPhilox(sh, "u32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxPoisson(enc, { nVec4, output: out.buffer, lambda: lam, seed: sd, offset }), [out]);
      return out;
    },

    exponential(scale = 1.0, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = allocPhilox(sh, "f32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxExp(enc, { nVec4, output: out.buffer, rate: 1.0 / scale, seed: sd, offset }), [out]);
      return out;
    },

    gamma(shapeParam, scale = 1.0, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = allocPhilox(sh, "f32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxGamma(enc, { nVec4, output: out.buffer, shape: shapeParam, scale, seed: sd, offset }), [out]);
      return out;
    },

    lognormal(meanVal = 0.0, sigma = 1.0, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const nVec4 = Math.ceil(n / 4);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = allocPhilox(sh, "f32", nVec4);
      ctx._enqueue((enc) => wg.rand.encodePhiloxLogNormal(enc, { nVec4, output: out.buffer, mean: meanVal, stddev: sigma, seed: sd, offset }), [out]);
      return out;
    },

    bernoulli(p = 0.5, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = ctx._alloc(sh, "u32");
      ctx._enqueue((enc) => wg.rand.encodePhiloxBernoulli(enc, { n, output: out.buffer, p, seed: sd, offset }), [out]);
      return out;
    },

    binomial(trials, p, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = ctx._alloc(sh, "u32");
      ctx._enqueue((enc) => wg.rand.encodePhiloxBinomial(enc, { n, output: out.buffer, trials, p, seed: sd, offset }), [out]);
      return out;
    },

    integers(low, high = null, shape = [1], { seed = null } = {}) {
      if (high === null) { high = low; low = 0; }
      const u = random.uniform(low, high, shape, { seed });
      const f = unaryOp(UNARY_OP.floor, u);
      const out = astype(f, "i32");
      u.dispose(); f.dispose();
      return out;
    },

    categorical(probs, shape = [1], { seed = null } = {}) {
      const sh = Array.isArray(shape) ? shape : [shape];
      const n = shapeSize(sh);
      const pArr = probs instanceof WgArray ? probs : array(probs, null, { dtype: "f32" });
      const cdf = cumsum(pArr);
      const { seed: sd, offset } = nextRng(n, seed);
      const out = ctx._alloc(sh, "u32");
      ctx._enqueue((enc) => wg.rand.encodePhiloxCategorical(enc, { n, numClasses: pArr.size, cdf: cdf.buffer, output: out.buffer, seed: sd, offset }), [cdf, out]);
      cdf.dispose();
      if (pArr !== probs) pArr.dispose();
      return out;
    },
  };
  random.randint = random.integers;
  random.choice = random.categorical;

  function dispose() {
    for (const a of [...liveArrays]) a.dispose();
    for (const op of pendingOps.splice(0, pendingOps.length)) {
      for (const ref of op.pinned) {
        ref.refCount--;
        if (ref.refCount <= 0) deferredDestroyBufs.add(ref);
      }
    }
    for (const ref of deferredDestroyBufs) destroyBufRefNow(ref, true);
    deferredDestroyBufs.clear();
    clearPool();
    for (const ref of df64TwiddleCache.values()) destroyBufRefNow(ref, true);
    df64TwiddleCache.clear();
  }

  // Shared function references so camelCase & snake_case aliases are strictly identical (`===`)
  const expandDims = (a, ax) => a.unsqueeze(ax);
  const neg = (x) => unaryOp(UNARY_OP.neg, x);
  const asinh = (x) => unaryOp(UNARY_OP.asinh, x);
  const acosh = (x) => unaryOp(UNARY_OP.acosh, x);
  const atanh = (x) => unaryOp(UNARY_OP.atanh, x);
  const add = (a, b) => binaryOp(BINARY_OP.add, a, b);
  const sub = (a, b) => binaryOp(BINARY_OP.sub, a, b);
  const mul = (a, b) => binaryOp(BINARY_OP.mul, a, b);
  const div = (a, b) => binaryOp(BINARY_OP.div, a, b);
  const pow = (a, b) => binaryOp(BINARY_OP.pow, a, b);
  const mod = (a, b) => binaryOp(BINARY_OP.mod, a, b);
  const maximum = (a, b) => binaryOp(BINARY_OP.maximum, a, b);
  const minimum = (a, b) => binaryOp(BINARY_OP.minimum, a, b);
  const equal = (a, b) => binaryOp(BINARY_OP.equal, a, b);
  const notEqual = (a, b) => binaryOp(BINARY_OP.notEqual, a, b);
  const less = (a, b) => binaryOp(BINARY_OP.less, a, b);
  const lessEqual = (a, b) => binaryOp(BINARY_OP.lessEqual, a, b);
  const greater = (a, b) => binaryOp(BINARY_OP.greater, a, b);
  const greaterEqual = (a, b) => binaryOp(BINARY_OP.greaterEqual, a, b);

  // Build unified `np` API with BOTH camelCase & Python snake_case aliases!
  const np = {
    wg, device, _ctx: ctx,
    WgArray,
    tidy, keep, submit, flush, memory, clearPool, dispose,

    // Creation
    array, asarray: array, zeros, ones, full,
    zerosLike, zeros_like: zerosLike,
    onesLike, ones_like: onesLike,
    fullLike, full_like: fullLike,
    arange, linspace, eye, diag, tril, triu, copy, astype,

    // Shape & Indexing
    reshape: (a, ...s) => a.reshape(...s),
    squeeze: (a, ax) => a.squeeze(ax),
    unsqueeze: expandDims,
    expandDims, expand_dims: expandDims,
    transpose, moveaxis, moveAxis: moveaxis, slice, concatenate, stack, vstack, hstack, take, where,

    // Unary Ufuncs
    neg, negative: neg,
    abs, absolute: abs,
    sqrt: (x) => unaryOp(UNARY_OP.sqrt, x),
    rsqrt: (x) => unaryOp(UNARY_OP.rsqrt, x),
    square: (x) => unaryOp(UNARY_OP.square, x),
    reciprocal: (x) => unaryOp(UNARY_OP.recip, x),
    exp: (x) => unaryOp(UNARY_OP.exp, x),
    exp2: (x) => unaryOp(UNARY_OP.exp2, x),
    expm1: (x) => unaryOp(UNARY_OP.expm1, x),
    log: (x) => unaryOp(UNARY_OP.log, x),
    log2: (x) => unaryOp(UNARY_OP.log2, x),
    log10: (x) => unaryOp(UNARY_OP.log10, x),
    log1p: (x) => unaryOp(UNARY_OP.log1p, x),
    floor: (x) => unaryOp(UNARY_OP.floor, x),
    ceil: (x) => unaryOp(UNARY_OP.ceil, x),
    round: (x) => unaryOp(UNARY_OP.round, x),
    trunc: (x) => unaryOp(UNARY_OP.trunc, x),
    sign: (x) => unaryOp(UNARY_OP.sign, x),
    clip: (x, lo, hi) => unaryOp(UNARY_OP.clip, x, lo, hi),
    sinh: (x) => unaryOp(UNARY_OP.sinh, x),
    cosh: (x) => unaryOp(UNARY_OP.cosh, x),
    tanh: (x) => unaryOp(UNARY_OP.tanh, x),
    arcsinh: asinh, asinh,
    arccosh: acosh, acosh,
    arctanh: atanh, atanh,

    // Zero-SFU Exact Trig (<= 1.29 ULP!)
    sin, cos, tan, sincos,
    arcsin: asin, asin,
    arccos: acos, acos,
    arctan: atan, atan,
    arctan2: atan2, atan2,

    // Complex
    real, imag, conj,

    // Binary & Comparisons
    add,
    sub, subtract: sub,
    mul, multiply: mul,
    div, divide: div,
    pow, power: pow,
    mod, fmod: mod,
    maximum, minimum,
    equal,
    notEqual, not_equal: notEqual,
    less,
    lessEqual, less_equal: lessEqual,
    greater,
    greaterEqual, greater_equal: greaterEqual,

    // Reductions, Scan, Sort & Set
    sum, mean, var: variance, variance, std, min, max,
    argmax, argMax: argmax,
    argmin, argMin: argmin,
    cumsum, cumSum: cumsum,
    cumprod, cumProd: cumprod,
    sort, argsort, argSort: argsort, unique,

    // Linear Algebra, FFT & Random
    matmul, dot, outer, einsum,
    trace: linalg.trace,
    linalg, fft, random,

    // Internal hooks for `@suzuenhasa/wgnum/scipy`
    _unaryOp: unaryOp,
    _binaryOp: binaryOp,
  };

  // Wire convenience methods called by `WgArray` instances (`.T`, `.astype()`, `.add()`, etc.)
  Object.assign(ctx, { transpose, astype, copy, slice, add, sub, mul, div, matmul, sum, mean });

  return np;
}
