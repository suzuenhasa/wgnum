// ============================================================================
// wgCore / wgPD — GPU Columnar DataFrame Primitives (cuDF / Pandas on WebGPU)
// ============================================================================
// Zero-atomic, deadlock-free GPU kernels powering `@suzuenhasa/wgnum/pd`:
//   1. `gather_u32`, `gather_f64`: Multi-dtype row gathering after sort/filter/join
//   2. `compact_scatter_u32_df`, `compact_scatter_f64`: Stream compaction for u32/i32/f64 columns
//   3. `compare_mask_f32`, `compare_mask_u32`, `mask_logic_u32`: Bit-safe predicate masks (NaN-safe!)
//   4. `fillna_f32`: Compiler-proof IEEE-754 bit-check NaN replacement
//   5. `groupby_agg_seg_f32`: Fused segmented GroupBy (`sum`, `count`, `min`, `max`, `mean`, `var`, `std`)
//      using Welford/compensated accumulation per group (100% GPU after radix sort!)
//   6. `rolling_window_f32`: Sliding window `sum`/`mean`/`min`/`max`/`std` with Pandas NaN semantics
//   7. `binary_search_bounds_u32` + `expand_join_pairs`: Deterministic zero-atomic GPU Sort-Merge Join
//      (supports inner & left joins, 1:1, 1:N, and M:N duplicate keys!)
//   8. `pack_matrix_col_f32`: Zero-copy columnar-to-row-major matrix packing (`df.toMatrix` / `df.corr`)
//   9. `reverse_u32`: Reverse index array for descending `sort_values`
// ============================================================================

struct DfParams {
  n: u32,
  p1: u32,
  p2: u32,
  p3: u32,
  valF32: f32,
  valF32_2: f32,
  valU32: u32,
  flags: u32,
}

@group(0) @binding(0) var<uniform> p: DfParams;
@group(0) @binding(1) var<storage, read> inF32: array<f32>;
@group(0) @binding(2) var<storage, read> inU32: array<u32>;
@group(0) @binding(3) var<storage, read> inU32B: array<u32>;
@group(0) @binding(4) var<storage, read> inF64: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> outF32: array<f32>;
@group(0) @binding(6) var<storage, read_write> outU32: array<u32>;
@group(0) @binding(7) var<storage, read_write> outU32B: array<u32>;
@group(0) @binding(8) var<storage, read_write> outF64: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> inF32B: array<f32>;

fn is_nan_f32(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

fn qnan_f32() -> f32 {
  // Runtime bitcast (never constant-folded by Tint WGSL!)
  let bits: u32 = 0x7FC00000u | (p.flags & 0u);
  return bitcast<f32>(bits);
}

// 1a. Gather u32/i32 column: outU32[i] = (idx == 0xFFFFFFFF ? p.valU32 : inU32[idx])
@compute @workgroup_size(256, 1, 1)
fn gather_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let idx = inU32B[i];
  if (idx == 0xFFFFFFFFu) {
    outU32[i] = p.valU32;
  } else {
    outU32[i] = inU32[idx];
  }
}

// 1b. Gather f32 column with null-sentinel support (idx == 0xFFFFFFFF -> NaN!)
@compute @workgroup_size(256, 1, 1)
fn gather_f32_nullable(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let idx = inU32B[i];
  if (idx == 0xFFFFFFFFu) {
    outF32[i] = qnan_f32();
  } else {
    outF32[i] = inF32[idx];
  }
}

// 1c. Gather f64 (vec2<u32>) column with null-sentinel support (idx == 0xFFFFFFFF -> f64 QNaN!)
@compute @workgroup_size(256, 1, 1)
fn gather_f64(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let idx = inU32B[i];
  if (idx == 0xFFFFFFFFu) {
    outF64[i] = vec2<u32>(0u, 0x7FF80000u);
  } else {
    outF64[i] = inF64[idx];
  }
}

// 2. Stream compact scatter for u32/i32 and f64 columns (flags in inU32, scanned offsets in inU32B)
@compute @workgroup_size(256, 1, 1)
fn compact_scatter_f64(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  if (inU32[i] != 0u) {
    outF64[inU32B[i]] = inF64[i];
  }
}

// 3a. Predicate mask on f32 column -> outU32[i] in {0, 1}
//     p1 = op: 0==, 1!=, 2<, 3<=, 4>, 5>=, 6=isNaN, 7=notNaN
//     flags bit0 = 1 -> rhs comes from inF32B[i], else scalar p.valF32
@compute @workgroup_size(256, 1, 1)
fn compare_mask_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let a = inF32[i];
  let op = p.p1;
  if (op == 6u) { outU32[i] = select(0u, 1u, is_nan_f32(a)); return; }
  if (op == 7u) { outU32[i] = select(0u, 1u, !is_nan_f32(a)); return; }
  let b = select(p.valF32, inF32B[i], (p.flags & 1u) != 0u);
  if (is_nan_f32(a) || is_nan_f32(b)) {
    outU32[i] = select(0u, 1u, op == 1u);
    return;
  }
  var ok: bool = false;
  switch (op) {
    case 0u: { ok = a == b; }
    case 1u: { ok = a != b; }
    case 2u: { ok = a < b; }
    case 3u: { ok = a <= b; }
    case 4u: { ok = a > b; }
    default: { ok = a >= b; }
  }
  outU32[i] = select(0u, 1u, ok);
}

// 3b. Predicate mask on u32/i32 (or dict-encoded string!) column -> outU32[i] in {0, 1}
//     p1 = op (0..5), flags bit0 = rhs from inU32B, bit1 = signed i32 comparison
@compute @workgroup_size(256, 1, 1)
fn compare_mask_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let a = inU32[i];
  let b = select(p.valU32, inU32B[i], (p.flags & 1u) != 0u);
  let op = p.p1;
  var ok: bool = false;
  if ((p.flags & 2u) != 0u) {
    let sa = bitcast<i32>(a);
    let sb = bitcast<i32>(b);
    switch (op) {
      case 0u: { ok = sa == sb; }
      case 1u: { ok = sa != sb; }
      case 2u: { ok = sa < sb; }
      case 3u: { ok = sa <= sb; }
      case 4u: { ok = sa > sb; }
      default: { ok = sa >= sb; }
    }
  } else {
    switch (op) {
      case 0u: { ok = a == b; }
      case 1u: { ok = a != b; }
      case 2u: { ok = a < b; }
      case 3u: { ok = a <= b; }
      case 4u: { ok = a > b; }
      default: { ok = a >= b; }
    }
  }
  outU32[i] = select(0u, 1u, ok);
}

// 3c. Boolean mask logic: p1 = 0 (AND), 1 (OR), 2 (XOR), 3 (NOT inU32)
@compute @workgroup_size(256, 1, 1)
fn mask_logic_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let a = inU32[i] != 0u;
  let b = inU32B[i] != 0u;
  var r: bool = false;
  switch (p.p1) {
    case 0u: { r = a && b; }
    case 1u: { r = a || b; }
    case 2u: { r = a != b; }
    default: { r = !a; }
  }
  outU32[i] = select(0u, 1u, r);
}

// 4. Fill NaN in f32 column with p.valF32 (bit-exact IEEE-754 NaN test!)
@compute @workgroup_size(256, 1, 1)
fn fillna_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let v = inF32[i];
  outF32[i] = select(v, p.valF32, is_nan_f32(v));
}

// 5. Fused Segmented GroupBy Aggregation on sorted rows (1 thread per group g in [0, nGroups)):
//    p.n = nGroups, p.p1 = totalRows, p.p2 = aggOp:
//      0 = sum, 1 = mean, 2 = min, 3 = max, 4 = count (non-NaN), 5 = var (ddof=1), 6 = std (ddof=1)
//    inU32 = segStarts[nGroups], inU32B = sortedRowIdx[totalRows], inF32 = unsorted value col
//    outF32[g] = aggregated metric for group g (uses compensated Kahan sum & Welford variance!)
@compute @workgroup_size(256, 1, 1)
fn groupby_agg_seg_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let g = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (g >= p.n) { return; }
  let start = inU32[g];
  let end = select(p.p1, inU32[g + 1u], g + 1u < p.n);
  let op = p.p2;

  var cnt: u32 = 0u;
  var sum: f32 = 0.0;
  var comp: f32 = 0.0; // Kahan compensation
  var mean: f32 = 0.0;
  var m2: f32 = 0.0;   // Welford M2
  var vmin: f32 = 3.4028234e38;
  var vmax: f32 = -3.4028234e38;

  for (var pos: u32 = start; pos < end; pos = pos + 1u) {
    let v = inF32[inU32B[pos]];
    if (is_nan_f32(v)) { continue; }
    cnt = cnt + 1u;
    // Compensated sum
    let y = v - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
    // Min / max
    if (v < vmin) { vmin = v; }
    if (v > vmax) { vmax = v; }
    // Welford online variance
    let delta = v - mean;
    mean = mean + delta / f32(cnt);
    let delta2 = v - mean;
    m2 = m2 + delta * delta2;
  }

  if (op == 4u) { outF32[g] = f32(cnt); return; }
  if (cnt == 0u) {
    outF32[g] = select(qnan_f32(), 0.0, op == 0u);
    return;
  }
  switch (op) {
    case 0u: { outF32[g] = sum; }
    case 1u: { outF32[g] = sum / f32(cnt); }
    case 2u: { outF32[g] = vmin; }
    case 3u: { outF32[g] = vmax; }
    case 5u: { outF32[g] = select(qnan_f32(), m2 / f32(cnt - 1u), cnt > 1u); }
    default: { outF32[g] = select(qnan_f32(), sqrt(max(0.0, m2 / f32(cnt - 1u))), cnt > 1u); }
  }
}

// 5b. High-Throughput Workgroup-Per-Group Parallel Chan-Welford GroupBy (`groupby_agg_wg_f32`):
//     1 workgroup (256 threads) per group g in [0, nGroups)!
//     Computes ALL 7 metrics in ONE pass into outF32[g * 7 + {0:sum, 1:mean, 2:min, 3:max, 4:count, 5:var, 6:std}]!
//     Only 6 KiB SMEM (<= 16 KiB baseline!) — saturates all GPU SMs when nGroups is small (e.g. 2..4096)!
var<workgroup> wgCnt: array<u32, 256>;
var<workgroup> wgSum: array<f32, 256>;
var<workgroup> wgMean: array<f32, 256>;
var<workgroup> wgM2: array<f32, 256>;
var<workgroup> wgMin: array<f32, 256>;
var<workgroup> wgMax: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn groupby_agg_wg_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let g = wid.y * nwg.x + wid.x;
  if (g >= p.n) { return; }
  let tid = lid.x;
  let start = inU32[g];
  let end = select(p.p1, inU32[g + 1u], g + 1u < p.n);

  var cnt: u32 = 0u;
  var sum: f32 = 0.0;
  var comp: f32 = 0.0;
  var mean: f32 = 0.0;
  var m2: f32 = 0.0;
  var vmin: f32 = 3.4028234e38;
  var vmax: f32 = -3.4028234e38;

  for (var pos: u32 = start + tid; pos < end; pos = pos + 256u) {
    let v = inF32[inU32B[pos]];
    if (is_nan_f32(v)) { continue; }
    cnt = cnt + 1u;
    let y = v - comp;
    let t = sum + y;
    comp = (t - sum) - y;
    sum = t;
    if (v < vmin) { vmin = v; }
    if (v > vmax) { vmax = v; }
    let d1 = v - mean;
    mean = mean + d1 / f32(cnt);
    m2 = m2 + d1 * (v - mean);
  }

  wgCnt[tid] = cnt;
  wgSum[tid] = sum;
  wgMean[tid] = mean;
  wgM2[tid] = m2;
  wgMin[tid] = vmin;
  wgMax[tid] = vmax;
  workgroupBarrier();

  // Exact Chan's parallel variance merge across 256 threads
  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      let cA = wgCnt[tid];
      let cB = wgCnt[tid + stride];
      let cTot = cA + cB;
      if (cB > 0u) {
        if (cA == 0u) {
          wgCnt[tid] = cB;
          wgSum[tid] = wgSum[tid + stride];
          wgMean[tid] = wgMean[tid + stride];
          wgM2[tid] = wgM2[tid + stride];
          wgMin[tid] = wgMin[tid + stride];
          wgMax[tid] = wgMax[tid + stride];
        } else {
          let mA = wgMean[tid];
          let mB = wgMean[tid + stride];
          let delta = mB - mA;
          let invTot = 1.0 / f32(cTot);
          wgCnt[tid] = cTot;
          wgSum[tid] = wgSum[tid] + wgSum[tid + stride];
          wgMean[tid] = mA + delta * (f32(cB) * invTot);
          wgM2[tid] = wgM2[tid] + wgM2[tid + stride] + delta * delta * (f32(cA) * f32(cB) * invTot);
          wgMin[tid] = min(wgMin[tid], wgMin[tid + stride]);
          wgMax[tid] = max(wgMax[tid], wgMax[tid + stride]);
        }
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let base = g * 7u;
    let c = wgCnt[0];
    let nanV = qnan_f32();
    outF32[base + 4u] = f32(c);
    if (c == 0u) {
      outF32[base + 0u] = 0.0;
      outF32[base + 1u] = nanV;
      outF32[base + 2u] = nanV;
      outF32[base + 3u] = nanV;
      outF32[base + 5u] = nanV;
      outF32[base + 6u] = nanV;
    } else {
      let s = wgSum[0];
      let v = select(nanV, wgM2[0] / f32(c - 1u), c > 1u);
      outF32[base + 0u] = s;
      outF32[base + 1u] = s / f32(c);
      outF32[base + 2u] = wgMin[0];
      outF32[base + 3u] = wgMax[0];
      outF32[base + 5u] = v;
      outF32[base + 6u] = select(nanV, sqrt(max(0.0, v)), c > 1u);
    }
  }
}

// 5c. Extract 1 metric column (p.p1 in 0..6) from fused [nGroups, 7] stats table -> outF32[nGroups]
@compute @workgroup_size(256, 1, 1)
fn extract_groupby_stat_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let g = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (g >= p.n) { return; }
  outF32[g] = inF32[g * 7u + p.p1];
}

// 6. Sliding Rolling Window on f32 column (`p.n = rows`, `p.p1 = window`, `p.p2 = op`, `p.p3 = minPeriods`)
//    op: 0 = sum, 1 = mean, 2 = min, 3 = max, 4 = std (ddof=1)
@compute @workgroup_size(256, 1, 1)
fn rolling_window_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let win = p.p1;
  let op = p.p2;
  let minP = p.p3;
  let start = select(0u, i + 1u - win, i + 1u >= win);

  var cnt: u32 = 0u;
  var sum: f32 = 0.0;
  var mean: f32 = 0.0;
  var m2: f32 = 0.0;
  var vmin: f32 = 3.4028234e38;
  var vmax: f32 = -3.4028234e38;

  for (var j: u32 = start; j <= i; j = j + 1u) {
    let v = inF32[j];
    if (is_nan_f32(v)) { continue; }
    cnt = cnt + 1u;
    sum = sum + v;
    if (v < vmin) { vmin = v; }
    if (v > vmax) { vmax = v; }
    let d1 = v - mean;
    mean = mean + d1 / f32(cnt);
    m2 = m2 + d1 * (v - mean);
  }

  if (cnt < minP) { outF32[i] = qnan_f32(); return; }
  switch (op) {
    case 0u: { outF32[i] = sum; }
    case 1u: { outF32[i] = sum / f32(cnt); }
    case 2u: { outF32[i] = vmin; }
    case 3u: { outF32[i] = vmax; }
    default: { outF32[i] = select(qnan_f32(), sqrt(max(0.0, m2 / f32(cnt - 1u))), cnt > 1u); }
  }
}

// 7a. GPU Sort-Merge Join Pass 1: Binary search [lo, hi) in sorted right keys for each left key!
//     p.n = nLeft, p.p1 = nRight, p.p2 = how (0 = inner, 1 = left)
//     inU32 = leftKeys[nLeft], inU32B = sortedRightKeys[nRight]
//     outU32[i] = first (bit31 set if unmatched left-join!), outU32B[i] = emitCount
@compute @workgroup_size(256, 1, 1)
fn binary_search_join_bounds(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let key = inU32[i];
  let nR = p.p1;

  var lo: u32 = 0u;
  var hi: u32 = nR;
  while (lo < hi) {
    let mid = lo + ((hi - lo) >> 1u);
    if (inU32B[mid] < key) { lo = mid + 1u; } else { hi = mid; }
  }
  let first = lo;

  lo = first;
  hi = nR;
  while (lo < hi) {
    let mid = lo + ((hi - lo) >> 1u);
    if (inU32B[mid] <= key) { lo = mid + 1u; } else { hi = mid; }
  }
  let cnt = lo - first;
  if (p.p2 == 1u && cnt == 0u) {
    outU32[i] = 0x80000000u;
    outU32B[i] = 1u;
  } else {
    outU32[i] = first;
    outU32B[i] = cnt;
  }
}

// 7b. GPU Sort-Merge Join Pass 2: Expand matched (leftIdx, rightIdx) output pairs in parallel!
//     p.n = nLeft
//     inU32 = taggedFirst[nLeft], inU32B = scanOffsets[nLeft],
//     inF32 = bitcast<f32>(emitCounts[nLeft]), inF32B = bitcast<f32>(sortedRightRowIdx[nRight])
//     outU32[pos] = leftRowIdx, outU32B[pos] = rightRowIdx (0xFFFFFFFF if unmatched left join!)
@compute @workgroup_size(256, 1, 1)
fn expand_join_pairs(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  let first = inU32[i];
  let outBase = inU32B[i];
  let emitCnt = bitcast<u32>(inF32[i]);
  let unmatched = (first & 0x80000000u) != 0u;
  let rStart = first & 0x7FFFFFFFu;
  for (var k: u32 = 0u; k < emitCnt; k = k + 1u) {
    outU32[outBase + k] = i;
    if (unmatched) {
      outU32B[outBase + k] = 0xFFFFFFFFu;
    } else {
      outU32B[outBase + k] = bitcast<u32>(inF32B[rStart + k]);
    }
  }
}

// 8. Pack 1D f32 column into row-major matrix M[nRows, nCols] at column p.p1 (for toMatrix & corr!)
@compute @workgroup_size(256, 1, 1)
fn pack_matrix_col_f32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let r = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (r >= p.n) { return; }
  let col = p.p1;
  let nCols = p.p2;
  outF32[r * nCols + col] = inF32[r];
}

// 9. Reverse u32 array outU32[i] = inU32[n - 1 - i] (for descending sort_values!)
@compute @workgroup_size(256, 1, 1)
fn reverse_u32(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= p.n) { return; }
  outU32[i] = inU32[p.n - 1u - i];
}
