// ============================================================================
// @suzuenhasa/wgnum/pd — GPU-Accelerated Pandas / cuDF DataFrame & Series Engine
// ============================================================================
// Zero-dependency columnar GPU tabular analytics built directly on `@suzuenhasa/wgnum`:
//   - Columnar GPU storage: every numeric column is a zero-copy `WgArray` (`f32`/`f64`/`u32`/`i32`)
//     that hands directly into `np.matmul`, `sp.spatial.KDTree`, `sp.stats`, etc.
//   - String/categorical columns are dictionary-encoded (`u32` codes on GPU + JS `dict`),
//     so `filter`, `sort_values`, `groupby`, `value_counts`, and `merge` execute 100% on GPU!
//   - GPU `wgThrust` radix sort + segmented GroupBy (`sum`/`mean`/`min`/`max`/`count`/`var`/`std`)
//   - Deterministic zero-atomic GPU Sort-Merge Binary-Search Join (`inner` & `left`, 1:1 / 1:N / M:N!)
//   - GPU sliding windows (`rolling(w).mean/sum/min/max/std`), `dropna`, `fillna`,
//     GPU `SGEMM` Pearson correlation matrix (`corr()`), `describe()`, `read_csv()`, `tidy()`!
// ============================================================================

import { createNp, WgArray } from "./np.js";

const CMP_OP = Object.freeze({ eq: 0, ne: 1, lt: 2, le: 3, gt: 4, ge: 5, isna: 6, notna: 7 });
const LOGIC_OP = Object.freeze({ and: 0, or: 1, xor: 2, not: 3 });
const AGG_OP = Object.freeze({ sum: 0, mean: 1, min: 2, max: 3, count: 4, var: 5, std: 6 });
const NULL_CODE = 0xFFFFFFFF;

function parseCsvRows(text, delimiter = ",") {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field);
      field = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field);
      field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field !== "" || row.length > 0) {
    row.push(field);
    if (row.length > 1 || row[0] !== "") rows.push(row);
  }
  return rows;
}

function encodeStringColumn(values) {
  const dict = [];
  const map = new Map();
  const codes = new Uint32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || v === undefined) {
      codes[i] = NULL_CODE;
      continue;
    }
    const s = String(v);
    let id = map.get(s);
    if (id === undefined) {
      id = dict.length;
      dict.push(s);
      map.set(s, id);
    }
    codes[i] = id;
  }
  return { codes, dict };
}

function inferColumnInput(values, explicitDtype = null) {
  if (values instanceof WgArray) {
    if (values.ndim !== 1) throw new RangeError(`Series expects a 1D WgArray (got shape [${values.shape}])`);
    return { kind: "wgarray", array: values, dict: null };
  }
  if (values instanceof Float32Array) return { kind: "typed", data: values, dtype: explicitDtype ?? "f32", dict: null };
  if (values instanceof Float64Array) return { kind: "typed", data: values, dtype: explicitDtype ?? "f64", dict: null };
  if (values instanceof Uint32Array)  return { kind: "typed", data: values, dtype: explicitDtype ?? "u32", dict: null };
  if (values instanceof Int32Array)   return { kind: "typed", data: values, dtype: explicitDtype ?? "i32", dict: null };
  if (!Array.isArray(values)) throw new TypeError("Series/DataFrame column expects Array, TypedArray, WgArray, or Series");

  if (explicitDtype === "string" || explicitDtype === "category") {
    const { codes, dict } = encodeStringColumn(values);
    return { kind: "typed", data: codes, dtype: "u32", dict };
  }
  if (explicitDtype) {
    const arr = values.map((v) => (v === null || v === undefined ? NaN : Number(v)));
    return { kind: "typed", data: arr, dtype: explicitDtype, dict: null };
  }

  // Auto-detect string vs numeric
  let hasString = false;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || v === undefined) continue;
    if (typeof v === "string") { hasString = true; break; }
    if (typeof v === "number" || typeof v === "boolean") continue;
    hasString = true;
    break;
  }
  if (hasString) {
    const { codes, dict } = encodeStringColumn(values);
    return { kind: "typed", data: codes, dtype: "u32", dict };
  }
  const f32 = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    f32[i] = (v === null || v === undefined) ? NaN : Number(v);
  }
  return { kind: "typed", data: f32, dtype: "f32", dict: null };
}

function collectPdResources(val, out) {
  if (val instanceof Series || val instanceof DataFrame || val instanceof WgArray) {
    out.add(val);
    return;
  }
  if (!val || typeof val !== "object") return;
  if (Array.isArray(val)) { for (const x of val) collectPdResources(x, out); return; }
  if (val instanceof Set || val instanceof Map) {
    for (const x of val.values()) collectPdResources(x, out);
    return;
  }
  if (Object.getPrototypeOf(val) === Object.prototype || Object.getPrototypeOf(val) === null) {
    for (const k of Object.keys(val)) collectPdResources(val[k], out);
  }
}

/**
 * 1D GPU Column (`Series`), backed by a ref-counted `WgArray` (plus optional dictionary table for strings).
 */
export class Series {
  constructor(pdCtx, wgArr, { name = null, dict = null, cloneRef = false, hasNulls = true } = {}) {
    this._pd = pdCtx;
    this._arr = cloneRef ? wgArr.reshape([wgArr.size]) : wgArr; // shares underlying GPUBuffer with +1 refCount!
    this.name = name;
    this.dict = dict ? [...dict] : null;
    this._hasNulls = hasNulls;
    this.disposed = false;
    pdCtx._track(this);
  }

  get array() { return this._arr; }
  get buffer() { return this._arr.buffer; }
  get length() { return this._arr.size; }
  get size() { return this._arr.size; }
  get dtype() { return this.dict ? "string" : this._arr.dtype; }
  get rawDtype() { return this._arr.dtype; }
  get isString() { return this.dict !== null; }

  clone(newName = this.name) {
    return new Series(this._pd, this._arr, { name: newName, dict: this.dict, cloneRef: true });
  }

  copy(newName = this.name) {
    return new Series(this._pd, this._pd.np.copy(this._arr), { name: newName, dict: this.dict });
  }

  astype(dtype) {
    if (dtype === "string") throw new TypeError("Use toArray() to stringify numeric series");
    return new Series(this._pd, this._pd.np.astype(this._arr, dtype), { name: this.name });
  }

  // ---- Vectorized Arithmetic ----
  _numBin(op, other) {
    const { np } = this._pd;
    const rhs = other instanceof Series ? other._arr : other;
    return new Series(this._pd, np[op](this._arr, rhs), { name: this.name });
  }
  add(other) { return this._numBin("add", other); }
  sub(other) { return this._numBin("sub", other); }
  mul(other) { return this._numBin("mul", other); }
  div(other) { return this._numBin("div", other); }
  abs()  { return new Series(this._pd, this._pd.np.abs(this._arr), { name: this.name }); }
  sqrt() { return new Series(this._pd, this._pd.np.sqrt(this._arr), { name: this.name }); }
  log()  { return new Series(this._pd, this._pd.np.log(this._arr), { name: this.name }); }
  exp()  { return new Series(this._pd, this._pd.np.exp(this._arr), { name: this.name }); }
  clip(lo, hi) { return new Series(this._pd, this._pd.np.clip(this._arr, lo, hi), { name: this.name }); }

  fillna(value = 0.0) {
    if (this._arr.dtype !== "f32") return this.copy();
    const { np, wg } = this._pd;
    const out = np._ctx._alloc([this.length], "f32");
    np._ctx._enqueue((enc) => wg.core.encodeFillNaF32(enc, { n: this.length, input: this._arr.buffer, value, output: out.buffer }), [this._arr, out]);
    return new Series(this._pd, out, { name: this.name });
  }
  fill_na(v) { return this.fillna(v); }

  // ---- GPU Predicate Masks (`u32` 0/1 Series) ----
  _cmp(opName, other) {
    const { np, wg } = this._pd;
    const n = this.length;
    const op = CMP_OP[opName];
    const out = np._ctx._alloc([n], "u32");
    if (n === 0) return new Series(this._pd, out, { name: this.name });

    if (this.isString) {
      if (opName === "isna" || opName === "notna") {
        const cmpOp = opName === "isna" ? CMP_OP.eq : CMP_OP.ne;
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskU32(enc, { n, op: cmpOp, a: this._arr.buffer, val: NULL_CODE, outMask: out.buffer }), [this._arr, out]);
        return new Series(this._pd, out, { name: this.name });
      }
      if (other instanceof Series) {
        if (!other.isString) throw new TypeError("Cannot compare string Series with numeric Series");
        if (other.length !== n) throw new RangeError("Series length mismatch");
        // Remap other codes into this.dict space via tiny LUT
        const lut = new Uint32Array(Math.max(1, other.dict.length));
        const idxMap = new Map(this.dict.map((s, i) => [s, i]));
        for (let i = 0; i < other.dict.length; i++) lut[i] = idxMap.get(other.dict[i]) ?? (NULL_CODE - 1);
        const dLut = np.array(lut, [lut.length], { dtype: "u32" });
        const remapped = np._ctx._alloc([n], "u32");
        np._ctx._enqueue((enc) => wg.core.encodeGatherU32(enc, { n, src: dLut.buffer, indices: other._arr.buffer, dst: remapped.buffer, nullFill: NULL_CODE }), [dLut, other._arr, remapped]);
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskU32(enc, { n, op, a: this._arr.buffer, rhsBuf: remapped.buffer, outMask: out.buffer }), [this._arr, remapped, out]);
        dLut.dispose(); remapped.dispose();
        return new Series(this._pd, out, { name: this.name });
      }
      const code = other === null || other === undefined ? NULL_CODE : this.dict.indexOf(String(other));
      if (code < 0 && other !== null && other !== undefined) {
        // String not in dictionary -> all false for ==, all true for !=
        const fillVal = opName === "ne" ? 1 : 0;
        np._ctx._enqueue((enc) => wg.core.encodeFillU32(enc, { n, value: fillVal, output: out.buffer }), [out]);
        return new Series(this._pd, out, { name: this.name });
      }
      np._ctx._enqueue((enc) => wg.core.encodeCompareMaskU32(enc, { n, op, a: this._arr.buffer, val: code, outMask: out.buffer }), [this._arr, out]);
      return new Series(this._pd, out, { name: this.name });
    }

    if (this._arr.dtype === "f32") {
      if (other instanceof Series) {
        if (other.length !== n) throw new RangeError("Series length mismatch");
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskF32(enc, { n, op, a: this._arr.buffer, rhsBuf: other._arr.buffer, outMask: out.buffer }), [this._arr, other._arr, out]);
      } else {
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskF32(enc, { n, op, a: this._arr.buffer, val: Number(other ?? 0), outMask: out.buffer }), [this._arr, out]);
      }
      return new Series(this._pd, out, { name: this.name });
    }

    if (this._arr.dtype === "u32" || this._arr.dtype === "i32") {
      const signed = this._arr.dtype === "i32";
      if (other instanceof Series) {
        if (other.length !== n) throw new RangeError("Series length mismatch");
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskU32(enc, { n, op, a: this._arr.buffer, rhsBuf: other._arr.buffer, signed, outMask: out.buffer }), [this._arr, other._arr, out]);
      } else {
        np._ctx._enqueue((enc) => wg.core.encodeCompareMaskU32(enc, { n, op, a: this._arr.buffer, val: Number(other ?? 0) | 0, signed, outMask: out.buffer }), [this._arr, out]);
      }
      return new Series(this._pd, out, { name: this.name });
    }
    throw new TypeError(`Predicate comparison not supported for dtype "${this.dtype}"`);
  }

  eq(v) { return this._cmp("eq", v); }
  ne(v) { return this._cmp("ne", v); }
  lt(v) { return this._cmp("lt", v); }
  le(v) { return this._cmp("le", v); }
  gt(v) { return this._cmp("gt", v); }
  ge(v) { return this._cmp("ge", v); }
  isna() { return this._cmp("isna", 0); }
  notna() { return this._cmp("notna", 0); }

  _logic(opName, other = null) {
    const { np, wg } = this._pd;
    const n = this.length;
    const out = np._ctx._alloc([n], "u32");
    const deps = other ? [this._arr, other._arr, out] : [this._arr, out];
    np._ctx._enqueue((enc) => wg.core.encodeMaskLogicU32(enc, {
      n, op: LOGIC_OP[opName], a: this._arr.buffer, b: other?._arr?.buffer ?? null, output: out.buffer,
    }), deps);
    return new Series(this._pd, out, { name: this.name });
  }
  and(other) { return this._logic("and", other); }
  or(other)  { return this._logic("or", other); }
  xor(other) { return this._logic("xor", other); }
  not()      { return this._logic("not", null); }

  // ---- GPU Rolling Windows ----
  rolling(window, { minPeriods = window } = {}) {
    if (!Number.isInteger(window) || window < 1) throw new RangeError(`rolling window must be >= 1 (got ${window})`);
    const series = this;
    const run = (op) => {
      if (series._arr.dtype !== "f32") throw new TypeError("rolling() currently requires an f32 Series");
      const { np, wg } = series._pd;
      const out = np._ctx._alloc([series.length], "f32");
      np._ctx._enqueue((enc) => wg.core.encodeRollingWindowF32(enc, {
        n: series.length, window, op, minPeriods, input: series._arr.buffer, output: out.buffer,
      }), [series._arr, out]);
      return new Series(series._pd, out, { name: series.name });
    };
    return {
      sum: () => run("sum"),
      mean: () => run("mean"),
      min: () => run("min"),
      max: () => run("max"),
      std: () => run("std"),
    };
  }

  // ---- GPU Reductions ----
  async sum() {
    if (this.length === 0) return 0;
    const s = this._pd.np.sum(this._arr);
    try { return await s.item(); } finally { s.dispose(); }
  }
  async mean() {
    if (this.length === 0) return NaN;
    const m = this._pd.np.mean(this._arr);
    try { return await m.item(); } finally { m.dispose(); }
  }
  async min() {
    if (this.length === 0) return NaN;
    const m = this._pd.np.min(this._arr);
    try { return await m.item(); } finally { m.dispose(); }
  }
  async max() {
    if (this.length === 0) return NaN;
    const m = this._pd.np.max(this._arr);
    try { return await m.item(); } finally { m.dispose(); }
  }
  async var(ddof = 1) {
    if (this.length <= ddof) return NaN;
    const v = this._pd.np.var(this._arr, null, { ddof });
    try { return await v.item(); } finally { v.dispose(); }
  }
  async std(ddof = 1) {
    if (this.length <= ddof) return NaN;
    const s = this._pd.np.std(this._arr, null, { ddof });
    try { return await s.item(); } finally { s.dispose(); }
  }
  async count() {
    if (this.length === 0) return 0;
    const m = this.notna();
    try {
      const f = this._pd.np.astype(m._arr, "f32");
      const s = this._pd.np.sum(f);
      try { return Math.round(await s.item()); } finally { f.dispose(); s.dispose(); }
    } finally { m.dispose(); }
  }

  async unique() {
    if (this.length === 0) return [];
    const { np } = this._pd;
    const u = await np.unique(this._arr);
    try {
      const raw = await u.toArray();
      if (this.isString) {
        return Array.from(raw, (c) => (c === NULL_CODE ? null : this.dict[c]));
      }
      return Array.from(raw);
    } finally {
      u.dispose();
    }
  }

  async valueCounts() {
    const df = this._pd.DataFrame({ key: this.clone("key"), _one: this._pd.np.ones([this.length]) });
    try {
      const g = await df.groupby("key").agg({ _one: "count" });
      const renamed = g.rename({ _one_count: "count" });
      g.dispose();
      const sorted = await renamed.sortValues("count", { ascending: false });
      renamed.dispose();
      return sorted;
    } finally {
      df.dispose();
    }
  }
  value_counts() { return this.valueCounts(); }

  async toArray() {
    const raw = await this._arr.toArray();
    if (this.isString) {
      const out = new Array(raw.length);
      for (let i = 0; i < raw.length; i++) {
        const c = raw[i];
        out[i] = c === NULL_CODE ? null : (this.dict[c] ?? null);
      }
      return out;
    }
    return raw;
  }

  async head(n = 5) {
    const k = Math.min(n, this.length);
    const all = await this.toArray();
    return Array.isArray(all) ? all.slice(0, k) : Array.from(all.subarray(0, k));
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this._pd._untrack(this);
    this._arr.dispose();
  }

  [Symbol.dispose]() { this.dispose(); }
}

/**
 * Columnar GPU `DataFrame` backed by ref-counted GPU `Series` (`WgArray` + dict-encoded strings).
 */
export class DataFrame {
  constructor(pdCtx, colsMap, colOrder) {
    this._pd = pdCtx;
    this._cols = colsMap;
    this._order = [...colOrder];
    this.disposed = false;
    pdCtx._track(this);
  }

  get columns() { return [...this._order]; }
  get ncols() { return this._order.length; }
  get nrows() { return this._order.length === 0 ? 0 : this._cols.get(this._order[0]).length; }
  get shape() { return [this.nrows, this.ncols]; }
  get dtypes() {
    const out = {};
    for (const name of this._order) out[name] = this._cols.get(name).dtype;
    return out;
  }

  col(name) {
    const s = this._cols.get(name);
    if (!s) throw new RangeError(`DataFrame: unknown column "${name}" (available: ${this._order.join(", ")})`);
    return s;
  }

  select(cols) {
    const map = new Map();
    for (const c of cols) map.set(c, this.col(c).clone(c));
    return new DataFrame(this._pd, map, cols);
  }

  drop(cols) {
    const dropSet = new Set(Array.isArray(cols) ? cols : [cols]);
    return this.select(this._order.filter((c) => !dropSet.has(c)));
  }

  rename(mapping) {
    const map = new Map();
    const order = [];
    for (const c of this._order) {
      const next = mapping[c] ?? c;
      order.push(next);
      map.set(next, this._cols.get(c).clone(next));
    }
    return new DataFrame(this._pd, map, order);
  }

  assign(updates) {
    const map = new Map();
    const order = [...this._order];
    for (const c of order) map.set(c, this._cols.get(c).clone(c));
    for (const [k, v] of Object.entries(updates)) {
      const val = typeof v === "function" ? v(this) : v;
      const s = val instanceof Series ? val.clone(k) : this._pd.Series(val, { name: k });
      if (order.length > 0 && s.length !== this.nrows) {
        s.dispose();
        for (const x of map.values()) x.dispose();
        throw new RangeError(`assign("${k}"): length ${s.length} does not match DataFrame nrows ${this.nrows}`);
      }
      if (map.has(k)) map.get(k).dispose();
      else order.push(k);
      map.set(k, s);
    }
    return new DataFrame(this._pd, map, order);
  }

  copy() {
    const map = new Map();
    for (const c of this._order) map.set(c, this._cols.get(c).copy(c));
    return new DataFrame(this._pd, map, this._order);
  }

  /** Gather all columns by a GPU `u32` index array `idxArr` (supports `0xFFFFFFFF` null sentinel!). */
  _gatherByIndices(idxArr) {
    const { np, wg } = this._pd;
    const nOut = idxArr.size;
    const map = new Map();
    for (const c of this._order) {
      const src = this._cols.get(c);
      const dt = src.rawDtype;
      const outArr = np._ctx._alloc([nOut], dt);
      if (nOut > 0) {
        if (dt === "f32") {
          np._ctx._enqueue((enc) => wg.core.encodeGatherF32Nullable(enc, { n: nOut, src: src.buffer, indices: idxArr.buffer, dst: outArr.buffer }), [src._arr, idxArr, outArr]);
        } else if (dt === "f64") {
          np._ctx._enqueue((enc) => wg.core.encodeGatherF64(enc, { n: nOut, src: src.buffer, indices: idxArr.buffer, dst: outArr.buffer }), [src._arr, idxArr, outArr]);
        } else {
          np._ctx._enqueue((enc) => wg.core.encodeGatherU32(enc, { n: nOut, src: src.buffer, indices: idxArr.buffer, dst: outArr.buffer, nullFill: NULL_CODE }), [src._arr, idxArr, outArr]);
        }
      }
      map.set(c, new Series(this._pd, outArr, { name: c, dict: src.dict }));
    }
    return new DataFrame(this._pd, map, this._order);
  }

  /** GPU row filtering via `compact_indices` + multi-column GPU gather! */
  async filter(maskOrFn) {
    const { np, wg } = this._pd;
    const maskSeries = typeof maskOrFn === "function" ? maskOrFn(this) : maskOrFn;
    const ownsMask = typeof maskOrFn === "function";
    try {
      const n = this.nrows;
      if (n === 0) return this.copy();
      if (!(maskSeries instanceof Series) || maskSeries.length !== n) {
        throw new RangeError(`filter: mask length must equal DataFrame nrows (${n})`);
      }
      const maskArr = maskSeries._arr.dtype === "u32" ? maskSeries._arr : np.astype(maskSeries._arr, "u32");
      const ownsCast = maskArr !== maskSeries._arr;
      const scanBuf = np._ctx._alloc([n], "u32");
      const keepIdxFull = np._ctx._alloc([n], "u32");
      try {
        np._ctx._enqueue((enc) => wg.core.encodeCompactIndices(enc, {
          n, flags: maskArr.buffer, output: keepIdxFull.buffer, scannedOut: scanBuf.buffer,
        }), [maskArr, keepIdxFull, scanBuf]);
        await np.flush();
        const [scanHost, maskHost] = await Promise.all([scanBuf.toArray(), maskArr.toArray()]);
        const nOut = scanHost[n - 1] + (maskHost[n - 1] !== 0 ? 1 : 0);
        const keepIdx = np._ctx._alloc([nOut], "u32");
        try {
          if (nOut > 0) {
            np._ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(keepIdxFull.buffer, 0, keepIdx.buffer, 0, nOut * 4); }, [keepIdxFull, keepIdx]);
          }
          return this._gatherByIndices(keepIdx);
        } finally {
          keepIdx.dispose();
        }
      } finally {
        scanBuf.dispose();
        keepIdxFull.dispose();
        if (ownsCast) maskArr.dispose();
      }
    } finally {
      if (ownsMask) maskSeries.dispose();
    }
  }
  where(maskOrFn) { return this.filter(maskOrFn); }

  /** Drop rows containing `NaN` (numeric) or `null` (string) in `subset` (defaults to all columns). */
  async dropna(subset = null) {
    const cols = subset ?? this._order;
    if (cols.length === 0 || this.nrows === 0) return this.copy();
    let mask = this.col(cols[0]).notna();
    for (let i = 1; i < cols.length; i++) {
      const next = this.col(cols[i]).notna();
      const combined = mask.and(next);
      mask.dispose(); next.dispose();
      mask = combined;
    }
    try { return await this.filter(mask); } finally { mask.dispose(); }
  }
  drop_na(subset) { return this.dropna(subset); }

  /** Replace `NaN` values across numeric `f32` columns on GPU. */
  fillna(valueOrMap = 0.0) {
    const map = new Map();
    const isObj = valueOrMap && typeof valueOrMap === "object";
    for (const c of this._order) {
      const s = this._cols.get(c);
      if (s.rawDtype === "f32" && (!isObj || c in valueOrMap)) {
        map.set(c, s.fillna(isObj ? valueOrMap[c] : valueOrMap));
      } else {
        map.set(c, s.clone(c));
      }
    }
    return new DataFrame(this._pd, map, this._order);
  }
  fill_na(v) { return this.fillna(v); }

  /** GPU Radix-Sort (`wgThrust`) by column `by` (`f32`, `i32`, `u32`, or lexicographic `string`!). */
  async sortValues(by, { ascending = true } = {}) {
    const { np, wg } = this._pd;
    const n = this.nrows;
    if (n <= 1) return this.copy();
    const keyCol = this.col(by);

    const rowIdx = np.arange(0, n, 1, { dtype: "u32" });
    let keysWork = null;
    try {
      if (keyCol.isString) {
        // Compute exact lexicographic rank for each dictionary code (O(|dict| log |dict|)), then sort 100% on GPU!
        const order = keyCol.dict.map((s, i) => ({ s, i })).sort((a, b) => (a.s < b.s ? -1 : a.s > b.s ? 1 : 0));
        const rankLut = new Uint32Array(Math.max(1, keyCol.dict.length));
        for (let r = 0; r < order.length; r++) rankLut[order[r].i] = r;
        const dLut = np.array(rankLut, [rankLut.length], { dtype: "u32" });
        keysWork = np._ctx._alloc([n], "u32");
        np._ctx._enqueue((enc) => wg.core.encodeGatherU32(enc, { n, src: dLut.buffer, indices: keyCol.buffer, dst: keysWork.buffer, nullFill: NULL_CODE }), [dLut, keyCol._arr, keysWork]);
        dLut.dispose();
        const kTmp = np._ctx._alloc([n], "u32");
        const vTmp = np._ctx._alloc([n], "u32");
        np._ctx._enqueue((enc) => wg.core.encodeRadixSortKV(enc, { n, keysIn: keysWork.buffer, valsIn: rowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer, bits: 32 }), [keysWork, rowIdx, kTmp, vTmp]);
        kTmp.dispose(); vTmp.dispose();
      } else if (keyCol.rawDtype === "f32") {
        keysWork = np.copy(keyCol._arr);
        np._ctx._enqueue((enc) => wg.core.encodeRadixSortF32KV(enc, { n, keysIn: keysWork.buffer, valsIn: rowIdx.buffer }), [keysWork, rowIdx]);
      } else if (keyCol.rawDtype === "i32") {
        keysWork = np.copy(keyCol._arr);
        np._ctx._enqueue((enc) => wg.core.encodeRadixSortI32KV(enc, { n, keysIn: keysWork.buffer, valsIn: rowIdx.buffer }), [keysWork, rowIdx]);
      } else if (keyCol.rawDtype === "u32") {
        keysWork = np.copy(keyCol._arr);
        const kTmp = np._ctx._alloc([n], "u32");
        const vTmp = np._ctx._alloc([n], "u32");
        np._ctx._enqueue((enc) => wg.core.encodeRadixSortKV(enc, { n, keysIn: keysWork.buffer, valsIn: rowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer, bits: 32 }), [keysWork, rowIdx, kTmp, vTmp]);
        kTmp.dispose(); vTmp.dispose();
      } else {
        throw new TypeError(`sortValues: unsupported key dtype "${keyCol.dtype}"`);
      }

      if (!ascending) {
        const revIdx = np._ctx._alloc([n], "u32");
        np._ctx._enqueue((enc) => wg.core.encodeReverseU32(enc, { n, input: rowIdx.buffer, output: revIdx.buffer }), [rowIdx, revIdx]);
        const dfOut = this._gatherByIndices(revIdx);
        revIdx.dispose();
        await np.flush();
        return dfOut;
      }
      const dfOut = this._gatherByIndices(rowIdx);
      await np.flush();
      return dfOut;
    } finally {
      rowIdx.dispose();
      if (keysWork) keysWork.dispose();
    }
  }
  sort_values(by, opts) { return this.sortValues(by, opts); }

  /**
   * 100% GPU GroupBy (`wgThrust` radix sort -> `unique_mark` + `compact_indices` -> fused segmented Kahan/Welford agg!).
   * Supports `.agg({ col: "sum" | ["sum", "mean", "min", "max", "count", "var", "std"] })` and shorthands `.sum()/.mean()/.min()/.max()/.std()/.count()`.
   */
  groupby(by) {
    const df = this;
    const runAgg = async (spec) => {
      const { np, wg } = df._pd;
      const n = df.nrows;
      const keyCol = df.col(by);
      if (n === 0) {
        const emptyCols = { [by]: keyCol.isString ? [] : new Float32Array(0) };
        return df._pd.DataFrame(emptyCols);
      }

      // Normalize agg spec: { colName: "sum" | ["sum", "mean"] }
      const tasks = [];
      for (const [colName, ops] of Object.entries(spec)) {
        const list = Array.isArray(ops) ? ops : [ops];
        for (const op of list) {
          if (!(op in AGG_OP)) throw new RangeError(`groupby.agg: unsupported op "${op}"`);
          const outName = list.length === 1 && !Array.isArray(ops) ? colName : `${colName}_${op}`;
          tasks.push({ colName, op, outName });
        }
      }

      // 1. Sort keys & row indices on GPU
      const rowIdx = np.arange(0, n, 1, { dtype: "u32" });
      let sortedKeys = null;
      const kTmp = np._ctx._alloc([n], "u32");
      const vTmp = np._ctx._alloc([n], "u32");
      const flags = np._ctx._alloc([n], "u32");
      const scanBuf = np._ctx._alloc([n], "u32");
      const uniqKeysFull = np._ctx._alloc([n], "u32");
      const segStartsFull = np._ctx._alloc([n], "u32");

      try {
        if (keyCol.isString || keyCol.rawDtype === "u32") {
          sortedKeys = np.copy(keyCol._arr);
          // Exact minimal radix bit width for non-null dictionary strings (e.g. 64 cats -> 8 bits = 2 passes instead of 8!)
          const sortBits = (keyCol.isString && !keyCol._hasNulls && keyCol.dict.length > 0 && keyCol.dict.length <= 65536)
            ? Math.max(8, Math.ceil(Math.log2(keyCol.dict.length) / 8) * 8)
            : 32;
          np._ctx._enqueue((enc) => wg.core.encodeRadixSortKV(enc, { n, keysIn: sortedKeys.buffer, valsIn: rowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer, bits: sortBits }), [sortedKeys, rowIdx, kTmp, vTmp]);
        } else if (keyCol.rawDtype === "i32") {
          sortedKeys = np.copy(keyCol._arr);
          np._ctx._enqueue((enc) => wg.core.encodeRadixSortI32KV(enc, { n, keysIn: sortedKeys.buffer, valsIn: rowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer }), [sortedKeys, rowIdx, kTmp, vTmp]);
        } else if (keyCol.rawDtype === "f32") {
          sortedKeys = np.copy(keyCol._arr);
          np._ctx._enqueue((enc) => wg.core.encodeRadixSortF32KV(enc, { n, keysIn: sortedKeys.buffer, valsIn: rowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer }), [sortedKeys, rowIdx, kTmp, vTmp]);
        } else {
          throw new TypeError(`groupby: unsupported key dtype "${keyCol.dtype}"`);
        }

        // 2. Find unique group keys & segment start offsets on GPU
        np._ctx._enqueue((enc) => wg.core.encodeUniqueU32(enc, {
          n, sortedKeys: sortedKeys.buffer, uniqueOut: uniqKeysFull.buffer, flagsOut: flags.buffer, scannedOut: scanBuf.buffer,
        }), [sortedKeys, uniqKeysFull, flags, scanBuf]);
        np._ctx._enqueue((enc) => wg.core.encodeCompactIndices(enc, {
          n, flags: flags.buffer, output: segStartsFull.buffer,
        }), [flags, segStartsFull]);
        await np.flush();

        const [scanHost, flagHost] = await Promise.all([scanBuf.toArray(), flags.toArray()]);
        const nGroups = scanHost[n - 1] + (flagHost[n - 1] !== 0 ? 1 : 0);

        const outMap = new Map();
        const outOrder = [by];

        // Copy compact group keys [0..nGroups)
        const outKeyArr = np._ctx._alloc([nGroups], keyCol.rawDtype);
        if (nGroups > 0) {
          np._ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(uniqKeysFull.buffer, 0, outKeyArr.buffer, 0, nGroups * 4); }, [uniqKeysFull, outKeyArr]);
        }
        outMap.set(by, new Series(df._pd, outKeyArr, { name: by, dict: keyCol.dict }));

        // 3. Fused segmented GPU aggregations!
        //    When avg group size >= 32 (or multiple aggs on same column), launch 1 workgroup (256 threads)
        //    per group via Chan-Welford `groupby_agg_wg_f32` (1 pass computes ALL 7 metrics at full GPU saturation!).
        const tasksByCol = new Map();
        for (const t of tasks) {
          let list = tasksByCol.get(t.colName);
          if (!list) { list = []; tasksByCol.set(t.colName, list); }
          list.push(t);
        }
        const useWgParallel = nGroups > 0 && (n / nGroups >= 32 || tasks.some((t) => (tasksByCol.get(t.colName)?.length ?? 0) > 1));
        for (const [colName, colTasks] of tasksByCol.entries()) {
          const srcCol = df.col(colName);
          const f32Arr = srcCol.rawDtype === "f32" ? srcCol._arr : np.astype(srcCol._arr, "f32");
          const ownsF32 = f32Arr !== srcCol._arr;
          if (useWgParallel && nGroups <= 65535) {
            const stats7 = np._ctx._alloc([nGroups * 7], "f32");
            np._ctx._enqueue((enc) => wg.core.encodeGroupByAggAllF32(enc, {
              nGroups, totalRows: n, segStarts: segStartsFull.buffer, sortedRowIdx: rowIdx.buffer, values: f32Arr.buffer, outStats7: stats7.buffer,
            }), [segStartsFull, rowIdx, f32Arr, stats7]);
            for (const { op, outName } of colTasks) {
              const outAgg = np._ctx._alloc([nGroups], "f32");
              np._ctx._enqueue((enc) => wg.core.encodeExtractGroupByStatF32(enc, {
                nGroups, op, stats7: stats7.buffer, output: outAgg.buffer,
              }), [stats7, outAgg]);
              outOrder.push(outName);
              outMap.set(outName, new Series(df._pd, outAgg, { name: outName }));
            }
            stats7.dispose();
          } else {
            for (const { op, outName } of colTasks) {
              const outAgg = np._ctx._alloc([nGroups], "f32");
              np._ctx._enqueue((enc) => wg.core.encodeGroupByAggF32(enc, {
                nGroups, totalRows: n, op, segStarts: segStartsFull.buffer, sortedRowIdx: rowIdx.buffer, values: f32Arr.buffer, output: outAgg.buffer,
              }), [segStartsFull, rowIdx, f32Arr, outAgg]);
              outOrder.push(outName);
              outMap.set(outName, new Series(df._pd, outAgg, { name: outName }));
            }
          }
          if (ownsF32) f32Arr.dispose();
        }
        await np.flush();
        return new DataFrame(df._pd, outMap, outOrder);
      } finally {
        rowIdx.dispose();
        if (sortedKeys) sortedKeys.dispose();
        kTmp.dispose(); vTmp.dispose();
        flags.dispose(); scanBuf.dispose();
        uniqKeysFull.dispose(); segStartsFull.dispose();
      }
    };

    const allNumSpec = (op) => {
      const spec = {};
      for (const c of df._order) {
        if (c === by) continue;
        if (!df._cols.get(c).isString) spec[c] = op;
      }
      return spec;
    };

    return {
      agg: runAgg,
      sum:   () => runAgg(allNumSpec("sum")),
      mean:  () => runAgg(allNumSpec("mean")),
      min:   () => runAgg(allNumSpec("min")),
      max:   () => runAgg(allNumSpec("max")),
      var:   () => runAgg(allNumSpec("var")),
      std:   () => runAgg(allNumSpec("std")),
      count: () => runAgg(allNumSpec("count")),
    };
  }
  group_by(by) { return this.groupby(by); }

  /**
   * 100% GPU Sort-Merge Binary-Search Join (`inner` or `left`, supports 1:1, 1:N, and M:N duplicate keys!).
   */
  async merge(right, { on = null, leftOn = on, rightOn = on, how = "inner", suffixes = ["_x", "_y"] } = {}) {
    const { np, wg } = this._pd;
    if (!leftOn || !rightOn) throw new RangeError("merge: specify `on` or both `leftOn` and `rightOn`");
    if (how !== "inner" && how !== "left") throw new RangeError(`merge: how must be "inner" or "left" (got "${how}")`);

    const nL = this.nrows, nR = right.nrows;
    const lKeyCol = this.col(leftOn);
    const rKeyCol = right.col(rightOn);

    // Prepare aligned u32 key arrays on GPU
    let lKeys = null, rKeys = null, mergedDict = null;
    let ownsL = false, ownsR = false;
    if (lKeyCol.isString || rKeyCol.isString) {
      if (!lKeyCol.isString || !rKeyCol.isString) throw new TypeError("merge: cannot join string column with numeric column");
      mergedDict = [...lKeyCol.dict];
      const dMap = new Map(mergedDict.map((s, i) => [s, i]));
      const rLut = new Uint32Array(Math.max(1, rKeyCol.dict.length));
      for (let i = 0; i < rKeyCol.dict.length; i++) {
        let code = dMap.get(rKeyCol.dict[i]);
        if (code === undefined) { code = mergedDict.length; mergedDict.push(rKeyCol.dict[i]); dMap.set(rKeyCol.dict[i], code); }
        rLut[i] = code;
      }
      lKeys = lKeyCol._arr;
      const dLut = np.array(rLut, [rLut.length], { dtype: "u32" });
      rKeys = np._ctx._alloc([nR], "u32");
      ownsR = true;
      np._ctx._enqueue((enc) => wg.core.encodeGatherU32(enc, { n: nR, src: dLut.buffer, indices: rKeyCol.buffer, dst: rKeys.buffer, nullFill: NULL_CODE }), [dLut, rKeyCol._arr, rKeys]);
      dLut.dispose();
    } else if (lKeyCol.rawDtype === "u32" && rKeyCol.rawDtype === "u32") {
      lKeys = lKeyCol._arr;
      rKeys = np.copy(rKeyCol._arr); ownsR = true;
    } else if (lKeyCol.rawDtype === "i32" && rKeyCol.rawDtype === "i32") {
      lKeys = np.copy(lKeyCol._arr); ownsL = true;
      rKeys = np.copy(rKeyCol._arr); ownsR = true;
      // XOR sign-bit flip into sortable unsigned order
      const pFlip = await wg.getPipeline("core", "thrust_ops", "radix_i32_flip");
      const flipBuf = (arr) => {
        const out = np._ctx._alloc([arr.size], "u32");
        np._ctx._enqueue(async (enc) => {
          const u = wg.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          wg.device.queue.writeBuffer(u, 0, new Uint32Array([arr.size, 0, 0, 0]));
          const bg = wg.device.createBindGroup({
            layout: pFlip.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: u } }, { binding: 2, resource: { buffer: arr.buffer } }, { binding: 5, resource: { buffer: out.buffer } }],
          });
          const pass = enc.beginComputePass(); pass.setPipeline(pFlip); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(arr.size / 256)); pass.end();
          return u;
        }, [arr, out]);
        return out;
      };
      const lf = flipBuf(lKeys); lKeys.dispose(); lKeys = lf;
      const rf = flipBuf(rKeys); rKeys.dispose(); rKeys = rf;
    } else if (lKeyCol.rawDtype === "f32" && rKeyCol.rawDtype === "f32") {
      lKeys = np.astype(lKeyCol._arr, "i32"); ownsL = true;
      rKeys = np.astype(rKeyCol._arr, "i32"); ownsR = true;
      // Convert to u32 bit pattern (exact equality for integer-valued float keys, or f32 radix-encoded!)
      const pEnc = await wg.getPipeline("core", "thrust_ops", "radix_f32_encode");
      const encF32 = (src) => {
        const out = np._ctx._alloc([src.size], "u32");
        np._ctx._enqueue(async (enc) => {
          const u = wg.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          wg.device.queue.writeBuffer(u, 0, new Uint32Array([src.size, 0, 0, 0]));
          const bg = wg.device.createBindGroup({
            layout: pEnc.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: u } }, { binding: 1, resource: { buffer: src.buffer } }, { binding: 5, resource: { buffer: out.buffer } }],
          });
          const pass = enc.beginComputePass(); pass.setPipeline(pEnc); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(Math.ceil(src.size / 256)); pass.end();
          return u;
        }, [src, out]);
        return out;
      };
      lKeys.dispose(); rKeys.dispose();
      lKeys = encF32(lKeyCol._arr);
      rKeys = encF32(rKeyCol._arr);
    } else {
      throw new TypeError(`merge: incompatible join key dtypes "${lKeyCol.dtype}" vs "${rKeyCol.dtype}"`);
    }

    const rRowIdx = np.arange(0, nR, 1, { dtype: "u32" });
    const kTmp = np._ctx._alloc([Math.max(1, nR)], "u32");
    const vTmp = np._ctx._alloc([Math.max(1, nR)], "u32");
    const taggedFirst = np._ctx._alloc([Math.max(1, nL)], "u32");
    const emitCounts = np._ctx._alloc([Math.max(1, nL)], "u32");
    const scanOffsets = np._ctx._alloc([Math.max(1, nL)], "u32");

    try {
      if (nR > 1) {
        np._ctx._enqueue((enc) => wg.core.encodeRadixSortKV(enc, {
          n: nR, keysIn: rKeys.buffer, valsIn: rRowIdx.buffer, keysTmp: kTmp.buffer, valsTmp: vTmp.buffer, bits: 32,
        }), [rKeys, rRowIdx, kTmp, vTmp]);
      }
      if (nL > 0) {
        np._ctx._enqueue((enc) => wg.core.encodeJoinBoundsU32(enc, {
          nLeft: nL, nRight: nR, how, leftKeys: lKeys.buffer, sortedRightKeys: rKeys.buffer,
          outTaggedFirst: taggedFirst.buffer, outCounts: emitCounts.buffer,
        }), [lKeys, rKeys, taggedFirst, emitCounts]);
        np._ctx._enqueue((enc) => wg.core.encodeExclusiveScan(enc, {
          n: nL, input: emitCounts.buffer, output: scanOffsets.buffer,
        }), [emitCounts, scanOffsets]);
      }
      await np.flush();

      let nOut = 0;
      if (nL > 0) {
        const [scHost, cntHost] = await Promise.all([scanOffsets.toArray(), emitCounts.toArray()]);
        nOut = scHost[nL - 1] + cntHost[nL - 1];
      }

      const outLeftIdx = np._ctx._alloc([nOut], "u32");
      const outRightIdx = np._ctx._alloc([nOut], "u32");
      try {
        if (nOut > 0 && nL > 0) {
          np._ctx._enqueue((enc) => wg.core.encodeExpandJoinPairs(enc, {
            nLeft: nL, taggedFirst: taggedFirst.buffer, scanOffsets: scanOffsets.buffer,
            counts: emitCounts.buffer, sortedRightRowIdx: rRowIdx.buffer,
            outLeftIdx: outLeftIdx.buffer, outRightIdx: outRightIdx.buffer,
          }), [taggedFirst, scanOffsets, emitCounts, rRowIdx, outLeftIdx, outRightIdx]);
        }
        const leftGathered = this._gatherByIndices(outLeftIdx);
        const rightColsToKeep = right._order.filter((c) => !(c === rightOn && leftOn === rightOn));
        const rightSub = right.select(rightColsToKeep);
        const rightGathered = rightSub._gatherByIndices(outRightIdx);
        rightSub.dispose();

        // Combine columns (handling name collisions via suffixes!)
        const outMap = new Map();
        const outOrder = [];
        const rightSet = new Set(rightGathered._order);
        for (const c of leftGathered._order) {
          const outName = (c !== leftOn && rightSet.has(c)) ? `${c}${suffixes[0]}` : c;
          const s = leftGathered._cols.get(c);
          outOrder.push(outName);
          outMap.set(outName, new Series(this._pd, s._arr, { name: outName, dict: (c === leftOn && mergedDict) ? mergedDict : s.dict, cloneRef: true }));
        }
        const leftSet = new Set(leftGathered._order);
        for (const c of rightGathered._order) {
          const outName = leftSet.has(c) ? `${c}${suffixes[1]}` : c;
          const s = rightGathered._cols.get(c);
          outOrder.push(outName);
          outMap.set(outName, s.clone(outName));
        }
        leftGathered.dispose();
        rightGathered.dispose();
        await np.flush();
        return new DataFrame(this._pd, outMap, outOrder);
      } finally {
        outLeftIdx.dispose();
        outRightIdx.dispose();
      }
    } finally {
      if (ownsL) lKeys.dispose();
      if (ownsR) rKeys.dispose();
      rRowIdx.dispose(); kTmp.dispose(); vTmp.dispose();
      taggedFirst.dispose(); emitCounts.dispose(); scanOffsets.dispose();
    }
  }
  join(right, opts) { return this.merge(right, opts); }

  /** Zero-copy GPU columnar-to-matrix pack `M[nrows, cols.length]` (`f32` `WgArray`). */
  toMatrix(cols = null) {
    const { np, wg } = this._pd;
    const names = cols ?? this._order.filter((c) => !this._cols.get(c).isString);
    const nRows = this.nrows, nCols = names.length;
    const mat = np._ctx._alloc([nRows, nCols], "f32");
    for (let c = 0; c < nCols; c++) {
      const s = this.col(names[c]);
      const f32 = s.rawDtype === "f32" ? s._arr : np.astype(s._arr, "f32");
      const owns = f32 !== s._arr;
      np._ctx._enqueue((enc) => wg.core.encodePackMatrixColF32(enc, {
        nRows, col: c, nCols, colBuf: f32.buffer, matrixBuf: mat.buffer,
      }), [f32, mat]);
      if (owns) f32.dispose();
    }
    return mat;
  }
  to_matrix(cols) { return this.toMatrix(cols); }

  /** GPU `SGEMM` Pearson Correlation Matrix across numeric columns! */
  async corr(cols = null) {
    const { np } = this._pd;
    const names = cols ?? this._order.filter((c) => !this._cols.get(c).isString);
    const n = this.nrows, k = names.length;
    if (n < 2 || k === 0) throw new RangeError("corr() requires at least 2 rows and 1 numeric column");
    const X = this.toMatrix(names);
    try {
      const mu = np.mean(X, 0, { keepdims: true });
      const centered = np.sub(X, mu);
      const sd = np.std(X, 0, { keepdims: true, ddof: 1 });
      const Z = np.div(centered, sd);
      const Zt = np.transpose(Z);
      const cov = np.matmul(Zt, Z);
      const R = np.div(cov, n - 1);
      const rHost = await R.toArray();
      mu.dispose(); centered.dispose(); sd.dispose(); Z.dispose(); Zt.dispose(); cov.dispose(); R.dispose();
      const outCols = { column: names };
      for (let j = 0; j < k; j++) {
        const colArr = new Float32Array(k);
        for (let i = 0; i < k; i++) colArr[i] = i === j ? 1.0 : Math.max(-1, Math.min(1, rHost[i * k + j]));
        outCols[names[j]] = colArr;
      }
      return this._pd.DataFrame(outCols);
    } finally {
      X.dispose();
    }
  }

  /** Summary statistics (`count`, `mean`, `std`, `min`, `max`) across numeric columns on GPU! */
  async describe(cols = null) {
    const names = cols ?? this._order.filter((c) => !this._cols.get(c).isString);
    const out = { stat: ["count", "mean", "std", "min", "max"] };
    for (const c of names) {
      const s = this.col(c);
      const [cnt, mu, sd, mn, mx] = await Promise.all([s.count(), s.mean(), s.std(1), s.min(), s.max()]);
      out[c] = new Float32Array([cnt, mu, sd, mn, mx]);
    }
    return this._pd.DataFrame(out);
  }

  async toRecords({ limit = Infinity, offset = 0 } = {}) {
    const n = this.nrows;
    const start = Math.min(n, Math.max(0, offset));
    const end = Math.min(n, start + limit);
    const arrays = await Promise.all(this._order.map((c) => this._cols.get(c).toArray()));
    const rows = new Array(end - start);
    for (let r = start; r < end; r++) {
      const obj = {};
      for (let c = 0; c < this._order.length; c++) obj[this._order[c]] = arrays[c][r];
      rows[r - start] = obj;
    }
    return rows;
  }
  to_records(opts) { return this.toRecords(opts); }
  head(n = 5) { return this.toRecords({ limit: n, offset: 0 }); }
  tail(n = 5) { return this.toRecords({ limit: n, offset: Math.max(0, this.nrows - n) }); }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this._pd._untrack(this);
    for (const s of this._cols.values()) s.dispose();
    this._cols.clear();
  }

  [Symbol.dispose]() { this.dispose(); }
}

/**
 * Create a GPU-accelerated Pandas/cuDF runtime (`pd`) built on `@suzuenhasa/wgnum/np`.
 *
 * @param {Awaited<ReturnType<typeof createNp>> | GPUDevice | ReturnType<import("./index.js").createWgNum>} [npOrDevice]
 * @param {{ shaderBaseUrl?: string, loadShaderText?: Function, maxPoolBytes?: number }} [opts]
 */
export async function createPd(npOrDevice = null, opts = {}) {
  const ownsNp = !(npOrDevice && typeof npOrDevice.tidy === "function" && npOrDevice.wg && npOrDevice._ctx);
  const np = ownsNp ? await createNp(npOrDevice, opts) : npOrDevice;
  const wg = np.wg;
  const scopeStack = [];
  const liveObjs = new Set();

  const pdCtx = {
    np,
    wg,
    _track(obj) {
      liveObjs.add(obj);
      if (scopeStack.length > 0) scopeStack[scopeStack.length - 1].add(obj);
    },
    _untrack(obj) {
      liveObjs.delete(obj);
      for (let i = scopeStack.length - 1; i >= 0; i--) scopeStack[i].delete(obj);
    },
  };

  function makeSeries(values, { name = null, dtype = null, dict = null, hasNulls = null } = {}) {
    if (values instanceof Series) return values.clone(name ?? values.name);
    const info = inferColumnInput(values, dtype);
    if (info.kind === "wgarray") {
      return new Series(pdCtx, info.array, { name, dict, cloneRef: true, hasNulls: hasNulls ?? true });
    }
    const finalDict = dict ?? info.dict;
    let inferredNulls = hasNulls;
    if (inferredNulls === null && finalDict && info.data instanceof Uint32Array) {
      inferredNulls = false;
      for (let i = 0; i < info.data.length; i++) { if (info.data[i] === NULL_CODE) { inferredNulls = true; break; } }
    }
    const arr = np.array(info.data, [info.data.length], { dtype: info.dtype });
    return new Series(pdCtx, arr, { name, dict: finalDict, hasNulls: inferredNulls ?? true });
  }

  function makeDataFrame(columnsObj, { dtypes = {} } = {}) {
    if (Array.isArray(columnsObj)) return fromRecords(columnsObj, { dtypes });
    const colOrder = Object.keys(columnsObj);
    const colMap = new Map();
    let expectedLen = null;
    try {
      for (const name of colOrder) {
        const s = makeSeries(columnsObj[name], { name, dtype: dtypes[name] ?? null });
        if (expectedLen === null) expectedLen = s.length;
        else if (s.length !== expectedLen) {
          s.dispose();
          throw new RangeError(`DataFrame column "${name}" has length ${s.length} (expected ${expectedLen})`);
        }
        colMap.set(name, s);
      }
      return new DataFrame(pdCtx, colMap, colOrder);
    } catch (err) {
      for (const s of colMap.values()) s.dispose();
      throw err;
    }
  }

  function fromRecords(records, { columns = null, dtypes = {} } = {}) {
    if (!Array.isArray(records)) throw new TypeError("fromRecords expects an array of row objects");
    const colOrder = columns ?? (records.length > 0 ? Object.keys(records[0]) : []);
    const cols = {};
    for (const c of colOrder) {
      const arr = new Array(records.length);
      for (let i = 0; i < records.length; i++) arr[i] = records[i]?.[c] ?? null;
      cols[c] = arr;
    }
    return makeDataFrame(cols, { dtypes });
  }

  function readCsv(csvText, { delimiter = ",", header = true, columns = null, dtypes = {} } = {}) {
    const rows = parseCsvRows(csvText, delimiter);
    if (rows.length === 0) return makeDataFrame({});
    const colNames = header ? rows[0].map((s) => s.trim()) : (columns ?? rows[0].map((_, i) => `col_${i}`));
    const dataRows = header ? rows.slice(1) : rows;
    const nRows = dataRows.length;
    const colsObj = {};
    for (let c = 0; c < colNames.length; c++) {
      const name = colNames[c];
      const explicit = dtypes[name];
      if (explicit === "string") {
        colsObj[name] = dataRows.map((r) => (r[c] === undefined || r[c] === "" ? null : r[c]));
        continue;
      }
      // Try parsing as numeric; fallback to string if any non-empty cell is non-numeric
      let isNumeric = true;
      const nums = new Float64Array(nRows);
      for (let i = 0; i < nRows; i++) {
        const raw = (dataRows[i][c] ?? "").trim();
        if (raw === "" || raw === "NaN" || raw === "null" || raw === "NA") {
          nums[i] = NaN;
        } else {
          const v = Number(raw);
          if (Number.isNaN(v)) { isNumeric = false; break; }
          nums[i] = v;
        }
      }
      if (isNumeric) {
        if (explicit === "f64") colsObj[name] = nums;
        else if (explicit === "i32") colsObj[name] = Int32Array.from(nums);
        else if (explicit === "u32") colsObj[name] = Uint32Array.from(nums);
        else colsObj[name] = Float32Array.from(nums);
      } else {
        colsObj[name] = dataRows.map((r) => {
          const raw = (r[c] ?? "").trim();
          return raw === "" ? null : raw;
        });
      }
    }
    return makeDataFrame(colsObj, { dtypes });
  }

  /** Vertically concatenate DataFrames with matching columns on GPU. */
  function concat(dfs) {
    if (!Array.isArray(dfs) || dfs.length === 0) throw new RangeError("concat expects a non-empty array of DataFrames");
    const colOrder = dfs[0].columns;
    const map = new Map();
    for (const c of colOrder) {
      const first = dfs[0].col(c);
      if (first.isString) {
        // Merge dictionaries & remap each chunk's codes on GPU
        const dict = [];
        const dMap = new Map();
        const chunks = [];
        for (const df of dfs) {
          const s = df.col(c);
          const lut = new Uint32Array(Math.max(1, s.dict.length));
          for (let i = 0; i < s.dict.length; i++) {
            let code = dMap.get(s.dict[i]);
            if (code === undefined) { code = dict.length; dict.push(s.dict[i]); dMap.set(s.dict[i], code); }
            lut[i] = code;
          }
          const dLut = np.array(lut, [lut.length], { dtype: "u32" });
          const remapped = np._ctx._alloc([s.length], "u32");
          if (s.length > 0) {
            np._ctx._enqueue((enc) => wg.core.encodeGatherU32(enc, { n: s.length, src: dLut.buffer, indices: s.buffer, dst: remapped.buffer, nullFill: NULL_CODE }), [dLut, s._arr, remapped]);
          }
          dLut.dispose();
          chunks.push(remapped);
        }
        const total = chunks.reduce((a, b) => a + b.size, 0);
        const out = np._ctx._alloc([total], "u32");
        let byteOff = 0;
        for (const ch of chunks) {
          if (ch.size > 0) {
            const off = byteOff;
            np._ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(ch.buffer, 0, out.buffer, off, ch.size * 4); }, [ch, out]);
            byteOff += ch.size * 4;
          }
          ch.dispose();
        }
        map.set(c, new Series(pdCtx, out, { name: c, dict }));
      } else {
        const dt = first.rawDtype;
        const elemBytes = dt === "f64" ? 8 : 4;
        const total = dfs.reduce((a, d) => a + d.nrows, 0);
        const out = np._ctx._alloc([total], dt);
        let byteOff = 0;
        for (const df of dfs) {
          const s = df.col(c);
          if (s.length > 0) {
            const off = byteOff;
            np._ctx._enqueue(async (enc) => { enc.copyBufferToBuffer(s.buffer, 0, out.buffer, off, s.length * elemBytes); }, [s._arr, out]);
            byteOff += s.length * elemBytes;
          }
        }
        map.set(c, new Series(pdCtx, out, { name: c }));
      }
    }
    return new DataFrame(pdCtx, map, colOrder);
  }

  function tidy(fn) {
    const scope = new Set();
    scopeStack.push(scope);
    const finish = (res, isError) => {
      scopeStack.pop();
      const kept = new Set();
      if (!isError) collectPdResources(res, kept);
      // Also keep all column Series owned by any kept DataFrame!
      for (const obj of [...kept]) {
        if (obj instanceof DataFrame) {
          for (const s of obj._cols.values()) kept.add(s);
        }
      }
      for (const obj of scope) {
        if (!kept.has(obj)) obj.dispose();
        else if (scopeStack.length > 0) scopeStack[scopeStack.length - 1].add(obj);
      }
      return res;
    };
    let result;
    try {
      result = fn();
    } catch (err) {
      finish(null, true);
      throw err;
    }
    if (result && typeof result.then === "function") {
      return result.then(
        async (val) => { await np.flush(); return finish(val, false); },
        (err) => { finish(null, true); throw err; },
      );
    }
    return finish(result, false);
  }

  function keep(obj) {
    if (scopeStack.length > 0) {
      scopeStack[scopeStack.length - 1].delete(obj);
      if (obj instanceof DataFrame) {
        for (const s of obj._cols.values()) scopeStack[scopeStack.length - 1].delete(s);
      }
      if (scopeStack.length > 1) {
        scopeStack[scopeStack.length - 2].add(obj);
        if (obj instanceof DataFrame) {
          for (const s of obj._cols.values()) scopeStack[scopeStack.length - 2].add(s);
        }
      }
    }
    return obj;
  }

  function dispose() {
    for (const obj of [...liveObjs]) obj.dispose();
    liveObjs.clear();
    if (ownsNp) np.dispose();
  }

  // Expose helper constructors on pdCtx so class methods can instantiate cleanly
  pdCtx.Series = makeSeries;
  pdCtx.DataFrame = makeDataFrame;

  return {
    np,
    wg,
    device: np.device,
    Series: makeSeries,
    DataFrame: makeDataFrame,
    fromRecords, from_records: fromRecords,
    readCsv, read_csv: readCsv,
    concat,
    merge: (left, right, opts) => left.merge(right, opts),
    tidy,
    keep,
    flush: () => np.flush(),
    clearPool: () => np.clearPool(),
    memory: () => ({ ...np.memory(), numDataFrames: [...liveObjs].filter((x) => x instanceof DataFrame).length, numSeries: [...liveObjs].filter((x) => x instanceof Series).length }),
    dispose,
  };
}
