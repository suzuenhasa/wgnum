// ============================================================================
// @suzuenhasa/wgnum — Zero-Dependency Property-Based Testing & Shrinking Engine
// ============================================================================
// Inspired by QuickCheck / Hypothesis / Blood's `pkg/verify`:
//   - Deterministic seeded PRNG (mulberry32) -> every failure is 100% replayable
//   - Composable generators with automatic delta-shrinking to minimal counterexamples
//   - Works identically in Bun/Node (host SDK math) AND browsers (live WebGPU kernels)
// ============================================================================

export function createRng(seed = 0x517cc1b7) {
  let state = (seed >>> 0) || 1;
  const nextU32 = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
  return {
    seed: seed >>> 0,
    u32: nextU32,
    f64: () => nextU32() / 4294967296,
    int: (min, max) => {
      if (max <= min) return min;
      return min + (nextU32() % (max - min + 1));
    },
    bool: (pTrue = 0.5) => nextU32() / 4294967296 < pTrue,
    pick: (arr) => arr[nextU32() % arr.length],
  };
}

// Shrink an integer toward `target` (0 if inside [min, max], else min)
function* shrinkInt(v, min, max) {
  const target = (min <= 0 && max >= 0) ? 0 : min;
  if (v === target) return;
  const seen = new Set([v]);
  const emit = (c) => {
    const clamped = Math.max(min, Math.min(max, Math.trunc(c)));
    if (seen.has(clamped)) return null;
    seen.add(clamped);
    return clamped;
  };
  const t0 = emit(target);
  if (t0 !== null) yield t0;
  let diff = v - target;
  while (Math.abs(diff) > 1) {
    diff = diff > 0 ? Math.floor(diff / 2) : Math.ceil(diff / 2);
    const c = emit(v - diff);
    if (c !== null) yield c;
  }
  const step = emit(v > target ? v - 1 : v + 1);
  if (step !== null) yield step;
}

// Shrink an FP32 value toward 0, 1, -1, rounded integer, or halved magnitude
function* shrinkFloat(v) {
  if (!Number.isFinite(v) || v === 0) return;
  const seen = new Set([Object.is(v, -0) ? "-0" : String(v)]);
  const cands = [0, 1, -1, Math.fround(Math.trunc(v)), Math.fround(v * 0.5)];
  if (v < 0) cands.unshift(Math.fround(-v));
  for (const c of cands) {
    if (!Number.isFinite(c)) continue;
    const k = Object.is(c, -0) ? "-0" : String(c);
    if (!seen.has(k)) {
      seen.add(k);
      yield c;
    }
  }
}

export const gen = {
  constant(value) {
    return {
      sample: () => value,
      shrink: () => [],
    };
  },

  bool(pTrue = 0.5) {
    return {
      sample: (rng) => rng.bool(pTrue),
      *shrink(v) {
        if (v) yield false;
      },
    };
  },

  int(min, max) {
    return {
      sample: (rng) => rng.int(min, max),
      shrink: (v) => shrinkInt(v, min, max),
    };
  },

  oneOf(values) {
    if (!Array.isArray(values) || values.length === 0) {
      throw new RangeError("gen.oneOf requires a non-empty array");
    }
    return {
      sample: (rng) => rng.pick(values),
      *shrink(v) {
        const idx = values.indexOf(v);
        if (idx <= 0) return;
        yield values[0];
        if (idx > 1) yield values[Math.floor(idx / 2)];
        if (idx > 2) yield values[idx - 1];
      },
    };
  },

  /**
   * FP32 scalar generator.
   * When `edgeRate > 0`, mixes normal uniform floats with IEEE-754 boundary values
   * (zero, -0, ±1, 1+2^-12, tiny, huge, etc.) to catch numerical corner cases.
   */
  f32({ min = -10, max = 10, edgeRate = 0.15, edges = null } = {}) {
    const defaultEdges = edges ?? [
      0, -0, 1, -1, 0.5, -0.5,
      Math.fround(1 + 2 ** -12),
      Math.fround(2 ** -12),
      Math.fround(1e-6),
      Math.fround(-1e-6),
    ];
    return {
      sample(rng) {
        if (edgeRate > 0 && rng.f64() < edgeRate) {
          const e = rng.pick(defaultEdges);
          if (e >= min && e <= max) return Math.fround(e);
        }
        return Math.fround(min + rng.f64() * (max - min));
      },
      *shrink(v) {
        for (const c of shrinkFloat(v)) {
          if (c >= min && c <= max) yield c;
        }
      },
    };
  },

  /**
   * Extreme-magnitude IEEE-754 FP32 generator (mirrors adversarial reduction/norm tests).
   */
  extremeF32() {
    const pool = [
      0, -0, 1, -1,
      Math.fround(1 + 2 ** -12),
      Math.fround(2 ** -24),
      Math.fround(1e-25), Math.fround(-1e-25),
      Math.fround(1e20), Math.fround(-1e20),
      Math.fround(1e36), Math.fround(-1e36),
      Math.fround(2 ** 127), Math.fround(-(2 ** 127)),
      Math.fround(2 ** -118),
      Math.fround(1e8), Math.fround(-1e8),
    ];
    return {
      sample(rng) {
        if (rng.f64() < 0.55) return rng.pick(pool);
        return Math.fround((rng.f64() - 0.5) * 20);
      },
      shrink: (v) => shrinkFloat(v),
    };
  },

  array(elemGen, { minLen = 0, maxLen = 32 } = {}) {
    return {
      sample(rng) {
        const len = rng.int(minLen, maxLen);
        const out = new Array(len);
        for (let i = 0; i < len; i++) out[i] = elemGen.sample(rng);
        return out;
      },
      *shrink(arr) {
        const n = arr.length;
        // 1. Shrink length first (empty / halves / single-element drop)
        if (n > minLen) {
          if (minLen === 0) yield [];
          const half = Math.max(minLen, Math.floor(n / 2));
          if (half < n) {
            yield arr.slice(0, half);
            yield arr.slice(n - half);
          }
          // Try removing chunks or single elements (capped for large arrays)
          const step = Math.max(1, Math.floor(n / 8));
          for (let i = 0; i < n; i += step) {
            if (n - 1 >= minLen) {
              yield arr.slice(0, i).concat(arr.slice(i + 1));
            }
          }
        }
        // 2. Shrink individual elements
        const elemStep = Math.max(1, Math.floor(n / 12));
        for (let i = 0; i < n; i += elemStep) {
          for (const sv of elemGen.shrink(arr[i])) {
            const copy = arr.slice();
            copy[i] = sv;
            yield copy;
          }
        }
      },
    };
  },

  f32Array({ minLen = 1, maxLen = 64, elem = null } = {}) {
    const eGen = elem ?? gen.f32();
    const arrGen = gen.array(eGen, { minLen, maxLen });
    return {
      sample: (rng) => Float32Array.from(arrGen.sample(rng)),
      *shrink(ta) {
        for (const cand of arrGen.shrink(Array.from(ta))) {
          yield Float32Array.from(cand);
        }
      },
    };
  },

  permutation(rank) {
    return {
      sample(rng) {
        const p = Array.from({ length: rank }, (_, i) => i);
        for (let i = rank - 1; i > 0; i--) {
          const j = rng.int(0, i);
          const t = p[i]; p[i] = p[j]; p[j] = t;
        }
        return p;
      },
      *shrink(p) {
        // Move out-of-place elements closer to identity [0, 1, ..., rank-1]
        for (let i = 0; i < p.length; i++) {
          if (p[i] !== i) {
            const j = p.indexOf(i);
            const copy = p.slice();
            const t = copy[i]; copy[i] = copy[j]; copy[j] = t;
            yield copy;
          }
        }
      },
    };
  },

  record(spec) {
    const keys = Object.keys(spec);
    return {
      sample(rng) {
        const obj = {};
        for (const k of keys) obj[k] = spec[k].sample(rng);
        return obj;
      },
      *shrink(obj) {
        for (const k of keys) {
          for (const sv of spec[k].shrink(obj[k])) {
            yield { ...obj, [k]: sv };
          }
        }
      },
    };
  },

  tuple(...gens) {
    return {
      sample: (rng) => gens.map((g) => g.sample(rng)),
      *shrink(tup) {
        for (let i = 0; i < gens.length; i++) {
          for (const sv of gens[i].shrink(tup[i])) {
            const copy = tup.slice();
            copy[i] = sv;
            yield copy;
          }
        }
      },
    };
  },

  /**
   * Dependent/flatMap generator: generate `a` from `baseGen`, then pass `a` to
   * `fn(a)` which returns a generator for the final value. Shrinks `a` first,
   * re-sampling deterministically for shrunk `a` if needed.
   */
  chain(baseGen, fn) {
    return {
      sample(rng) {
        const subSeed = rng.u32();
        const a = baseGen.sample(rng);
        const subRng = createRng(subSeed);
        const bGen = fn(a);
        const b = bGen.sample(subRng);
        return { __chain: true, a, b, subSeed };
      },
      *shrink(box) {
        // First shrink inner value b for the same a
        const bGen = fn(box.a);
        for (const sb of bGen.shrink(box.b)) {
          yield { __chain: true, a: box.a, b: sb, subSeed: box.subSeed };
        }
        // Then shrink base value a (re-sampling b deterministically from subSeed)
        for (const sa of baseGen.shrink(box.a)) {
          const sb = fn(sa).sample(createRng(box.subSeed));
          yield { __chain: true, a: sa, b: sb, subSeed: box.subSeed };
        }
      },
      unwrap: (box) => (box && box.__chain ? box.b : box),
    };
  },
};

function unwrapValue(g, raw) {
  return typeof g.unwrap === "function" ? g.unwrap(raw) : raw;
}

export function summarizeValue(val, maxElems = 12) {
  if (val === null || val === undefined) return val;
  if (ArrayBuffer.isView(val)) {
    const arr = Array.from(val.slice(0, maxElems));
    return val.length > maxElems
      ? `${val.constructor.name}(${val.length})[${arr.join(", ")}, ...]`
      : `${val.constructor.name}(${val.length})[${arr.join(", ")}]`;
  }
  if (Array.isArray(val)) {
    const shown = val.slice(0, maxElems).map((x) => summarizeValue(x, 6));
    return val.length > maxElems ? [...shown, `...(+${val.length - maxElems})`] : shown;
  }
  if (typeof val === "object") {
    const out = {};
    for (const [k, v] of Object.entries(val)) out[k] = summarizeValue(v, maxElems);
    return out;
  }
  return val;
}

async function evalProp(prop, value) {
  try {
    const res = await prop(value);
    if (res === true || res === undefined) return { ok: true, metric: null };
    if (res === false) return { ok: false, reason: "Property returned false" };
    if (typeof res === "object" && res !== null) {
      if (res.pass) return { ok: true, metric: res.metric ?? null };
      return { ok: false, reason: res.reason || res.metric || "Property failed" };
    }
    return { ok: Boolean(res), reason: res ? null : "Property failed" };
  } catch (err) {
    return { ok: false, reason: err?.message || String(err) };
  }
}

/**
 * Run a property-based test with automatic greedy delta-shrinking on failure.
 *
 * @param {object} opts
 * @param {string} opts.name          Human-readable property name
 * @param {object} opts.gen           Generator with `{ sample(rng), shrink(val) }`
 * @param {function} opts.prop        `(val) => boolean | { pass, reason?, metric? }` (sync or async)
 * @param {number} [opts.trials=40]   Number of randomized trials to run
 * @param {number} [opts.seed]        Deterministic 32-bit seed (auto-derived from name if omitted)
 * @param {number} [opts.maxShrinks=60] Max shrinking rounds when minimizing a failing input
 * @param {function} [opts.onProgress] Optional callback `(trialIdx, totalTrials)`
 */
export async function checkProperty({
  name,
  gen: generator,
  prop,
  trials = 40,
  seed,
  maxShrinks = 60,
  onProgress = null,
}) {
  const effectiveSeed = (seed !== undefined && seed !== null)
    ? (seed >>> 0)
    : hashString(name);
  const rng = createRng(effectiveSeed);
  const t0 = performance.now();
  let lastMetric = null;

  for (let t = 0; t < trials; t++) {
    if (onProgress) onProgress(t + 1, trials);
    const raw = generator.sample(rng);
    const val = unwrapValue(generator, raw);
    const outcome = await evalProp(prop, val);
    if (outcome.ok) {
      if (outcome.metric) lastMetric = outcome.metric;
      continue;
    }

    // Failure found! Automatically delta-shrink to minimal counterexample.
    let bestRaw = raw;
    let bestVal = val;
    let bestReason = outcome.reason;
    let shrinkSteps = 0;

    for (let step = 0; step < maxShrinks; step++) {
      let improved = false;
      for (const candRaw of generator.shrink(bestRaw)) {
        const candVal = unwrapValue(generator, candRaw);
        const cOut = await evalProp(prop, candVal);
        if (!cOut.ok) {
          bestRaw = candRaw;
          bestVal = candVal;
          bestReason = cOut.reason;
          shrinkSteps++;
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }

    return {
      name,
      pass: false,
      seed: effectiveSeed,
      trialsRun: t + 1,
      trialsTarget: trials,
      failedAtTrial: t + 1,
      shrinkSteps,
      reason: bestReason,
      originalInput: summarizeValue(val),
      shrunkInput: summarizeValue(bestVal),
      rawShrunkInput: bestVal,
      ms: +(performance.now() - t0).toFixed(2),
    };
  }

  return {
    name,
    pass: true,
    seed: effectiveSeed,
    trialsRun: trials,
    trialsTarget: trials,
    shrinkSteps: 0,
    metric: lastMetric || `${trials}/${trials} trials passed`,
    ms: +(performance.now() - t0).toFixed(2),
  };
}

export async function assertProperty(opts) {
  const res = await checkProperty(opts);
  if (!res.pass) {
    throw new Error(
      `[propcheck] "${res.name}" FAILED at trial ${res.failedAtTrial}/${res.trialsTarget} ` +
      `(seed=${res.seed}, shrunk in ${res.shrinkSteps} steps)\n` +
      `  Reason:   ${res.reason}\n` +
      `  Minimal:  ${JSON.stringify(res.shrunkInput)}\n` +
      `  Original: ${JSON.stringify(res.originalInput)}`
    );
  }
  return res;
}

function hashString(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}
