// ============================================================================
// wgnum Core — 72-Bit Triple-Float (tf72) Compute Kernels
// Prepends: `core/df64.wgsl`, `core/tf72.wgsl`.
//
// Entry Points (all <= 5 storage buffers/stage, <= 12.7 KiB SMEM, 100% baseline):
//   1. `tf72_arith_batch` — elementwise add/sub/mul/div/sqrt (op = 0..4)
//   2. `tf72_dot_pass1`   — parallel 72-bit dot product partial sums (exact at k=1e18!)
//   3. `tf72_gemm`        — tiled 72-bit matrix multiply C = A * B (vec4<f32> layout)
//   4. `tf72_potrf_solve` — single-WG 72-bit Cholesky L*L^T = A & solve A*x = b (n <= 32,
//                           solves Hilbert H14 / H15 where native IEEE f64 crashes!)
// ============================================================================

struct Tf72Params {
  p0: u32,      // n (arith/dot/potrf) or M (gemm)
  p1: u32,      // op (arith) or N (gemm)
  p2: u32,      // K (gemm)
  use_fma: u32, // 1 = hardware FMA two_prod, 0 = Dekker split
  u0: f32,      // runtime 0.0 for df_init barrier
  u1: f32,      // runtime 1.0
  _f2: f32,
  _f3: f32,
}

@group(0) @binding(0) var<uniform> tp: Tf72Params;
@group(0) @binding(1) var<storage, read> in_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> in_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_vec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> status_out: array<u32>;

// Shared workgroup memory (total = 12,676 B < 16 KiB WebGPU baseline!)
var<workgroup> sm_x0: array<f32, 1024>;
var<workgroup> sm_x1: array<f32, 1024>;
var<workgroup> sm_x2: array<f32, 1024>;
var<workgroup> sm_v0: array<f32, 32>;
var<workgroup> sm_v1: array<f32, 32>;
var<workgroup> sm_v2: array<f32, 32>;
var<workgroup> sm_status: u32;

// 1. Batch 72-bit arithmetic (op: 0=add, 1=sub, 2=mul, 3=div, 4=sqrt(a))
@compute @workgroup_size(256)
fn tf72_arith_batch(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  tf_init(tp.u0, tp.u1, tp.use_fma);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.p0) { return; }
  let a = tf72_from_vec4(in_a[i]);
  let op = tp.p1;
  var res = tf72_zero();
  if (op == 4u) {
    res = tf72_sqrt(a);
  } else {
    let b = tf72_from_vec4(in_b[i]);
    if (op == 0u) {
      res = tf72_add(a, b);
    } else if (op == 1u) {
      res = tf72_sub(a, b);
    } else if (op == 2u) {
      res = tf72_mul(a, b);
    } else {
      res = tf72_div(a, b);
    }
  }
  out_c[i] = tf72_to_vec4(res);
}

// 2. Parallel 72-bit dot product pass 1 -> writes one tf72 partial sum per workgroup
@compute @workgroup_size(256)
fn tf72_dot_pass1(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  tf_init(tp.u0, tp.u1, tp.use_fma);
  let tid = lid.x;
  let n = tp.p0;
  let stride = nwg.x * 256u;
  var idx = wid.x * 256u + tid;

  var acc = tf72_zero();
  while (idx < n) {
    let a = tf72_from_vec4(in_a[idx]);
    let b = tf72_from_vec4(in_b[idx]);
    acc = tf72_fma(a, b, acc);
    idx = idx + stride;
  }

  sm_x0[tid] = acc.x0;
  sm_x1[tid] = acc.x1;
  sm_x2[tid] = acc.x2;
  workgroupBarrier();

  var step: u32 = 128u;
  while (step > 0u) {
    if (tid < step) {
      let lo = tf72(sm_x0[tid], sm_x1[tid], sm_x2[tid]);
      let hi = tf72(sm_x0[tid + step], sm_x1[tid + step], sm_x2[tid + step]);
      let s = tf72_add(lo, hi);
      sm_x0[tid] = s.x0;
      sm_x1[tid] = s.x1;
      sm_x2[tid] = s.x2;
    }
    workgroupBarrier();
    step = step >> 1u;
  }

  if (tid == 0u) {
    out_c[wid.x] = vec4<f32>(sm_x0[0], sm_x1[0], sm_x2[0], 0.0);
  }
}

// 3. Tiled 16x16 72-bit GEMM: C[M, N] = A[M, K] * B[K, N]
// Uses sm_x0/1/2[0..255] for A tile and [256..511] for B tile (6 KiB total!)
@compute @workgroup_size(16, 16)
fn tf72_gemm(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  tf_init(tp.u0, tp.u1, tp.use_fma);
  let M = tp.p0;
  let N = tp.p1;
  let K = tp.p2;
  let row = wid.y * 16u + lid.y;
  let col = wid.x * 16u + lid.x;
  let tid = lid.y * 16u + lid.x;

  var acc = tf72_zero();
  let tiles = (K + 15u) >> 4u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    let k_a = t * 16u + lid.x;
    var av = vec4<f32>(0.0);
    if (row < M && k_a < K) {
      av = in_a[row * K + k_a];
    }
    sm_x0[tid] = av.x;
    sm_x1[tid] = av.y;
    sm_x2[tid] = av.z;

    let k_b = t * 16u + lid.y;
    var bv = vec4<f32>(0.0);
    if (k_b < K && col < N) {
      bv = in_b[k_b * N + col];
    }
    sm_x0[256u + tid] = bv.x;
    sm_x1[256u + tid] = bv.y;
    sm_x2[256u + tid] = bv.z;
    workgroupBarrier();

    if (row < M && col < N) {
      for (var k: u32 = 0u; k < 16u; k = k + 1u) {
        let ai = lid.y * 16u + k;
        let bi = 256u + k * 16u + lid.x;
        let a = tf72(sm_x0[ai], sm_x1[ai], sm_x2[ai]);
        let b = tf72(sm_x0[bi], sm_x1[bi], sm_x2[bi]);
        acc = tf72_fma(a, b, acc);
      }
    }
    workgroupBarrier();
  }

  if (row < M && col < N) {
    out_c[row * N + col] = tf72_to_vec4(acc);
  }
}

// 4. Single-WG 72-bit Cholesky Factorization + Linear Solve (n = 1..32)
// Computes lower-triangular L (L * L^T = A) into `out_c` and solution x (A * x = b)
// into `out_vec`. Writes `status_out[0] = 0u` on success, or `k + 1u` if pivot k <= 0.
@compute @workgroup_size(32)
fn tf72_potrf_solve(@builtin(local_invocation_id) lid: vec3<u32>) {
  tf_init(tp.u0, tp.u1, tp.use_fma);
  let tid = lid.x;
  let n = tp.p0;
  if (n == 0u || n > 32u) {
    if (tid == 0u) { status_out[0] = 0xFFFFFFFFu; }
    return;
  }

  // Cooperative load of A[n x n] and b[n] into SMEM
  if (tid < n) {
    for (var j: u32 = 0u; j < n; j = j + 1u) {
      let v = in_a[tid * n + j];
      let idx = tid * 32u + j;
      sm_x0[idx] = v.x;
      sm_x1[idx] = v.y;
      sm_x2[idx] = v.z;
    }
    let bv = in_b[tid];
    sm_v0[tid] = bv.x;
    sm_v1[tid] = bv.y;
    sm_v2[tid] = bv.z;
  }
  if (tid == 0u) { sm_status = 0u; }
  workgroupBarrier();

  // Left-looking column-by-column 72-bit Cholesky factorization
  // All threads execute all n iterations uniformly so every workgroupBarrier()
  // stays strictly inside uniform control flow (Tint/Dawn uniformity compliant!).
  for (var k: u32 = 0u; k < n; k = k + 1u) {
    if (tid == 0u && sm_status == 0u) {
      var s = tf72(sm_x0[k * 32u + k], sm_x1[k * 32u + k], sm_x2[k * 32u + k]);
      for (var p: u32 = 0u; p < k; p = p + 1u) {
        let lp = tf72(sm_x0[k * 32u + p], sm_x1[k * 32u + p], sm_x2[k * 32u + p]);
        s = tf72_sub(s, tf72_mul(lp, lp));
      }
      if (s.x0 <= 0.0) {
        sm_status = k + 1u;
      } else {
        let d = tf72_sqrt(s);
        sm_x0[k * 32u + k] = d.x0;
        sm_x1[k * 32u + k] = d.x1;
        sm_x2[k * 32u + k] = d.x2;
      }
    }
    workgroupBarrier();

    if (sm_status == 0u && tid > k && tid < n) {
      let diag = tf72(sm_x0[k * 32u + k], sm_x1[k * 32u + k], sm_x2[k * 32u + k]);
      var s = tf72(sm_x0[tid * 32u + k], sm_x1[tid * 32u + k], sm_x2[tid * 32u + k]);
      for (var p: u32 = 0u; p < k; p = p + 1u) {
        let lip = tf72(sm_x0[tid * 32u + p], sm_x1[tid * 32u + p], sm_x2[tid * 32u + p]);
        let lkp = tf72(sm_x0[k * 32u + p], sm_x1[k * 32u + p], sm_x2[k * 32u + p]);
        s = tf72_sub(s, tf72_mul(lip, lkp));
      }
      let q = tf72_div(s, diag);
      sm_x0[tid * 32u + k] = q.x0;
      sm_x1[tid * 32u + k] = q.x1;
      sm_x2[tid * 32u + k] = q.x2;
    }
    workgroupBarrier();
  }

  // Forward solve (L * y = b) and backward solve (L^T * x = y) in full 72-bit precision
  if (tid == 0u && sm_status == 0u) {
    for (var i: u32 = 0u; i < n; i = i + 1u) {
      var s = tf72(sm_v0[i], sm_v1[i], sm_v2[i]);
      for (var j: u32 = 0u; j < i; j = j + 1u) {
        let lij = tf72(sm_x0[i * 32u + j], sm_x1[i * 32u + j], sm_x2[i * 32u + j]);
        let yj = tf72(sm_v0[j], sm_v1[j], sm_v2[j]);
        s = tf72_sub(s, tf72_mul(lij, yj));
      }
      let lii = tf72(sm_x0[i * 32u + i], sm_x1[i * 32u + i], sm_x2[i * 32u + i]);
      let yi = tf72_div(s, lii);
      sm_v0[i] = yi.x0;
      sm_v1[i] = yi.x1;
      sm_v2[i] = yi.x2;
    }
    for (var ri: u32 = 0u; ri < n; ri = ri + 1u) {
      let i = n - 1u - ri;
      var s = tf72(sm_v0[i], sm_v1[i], sm_v2[i]);
      for (var j: u32 = i + 1u; j < n; j = j + 1u) {
        let lji = tf72(sm_x0[j * 32u + i], sm_x1[j * 32u + i], sm_x2[j * 32u + i]);
        let xj = tf72(sm_v0[j], sm_v1[j], sm_v2[j]);
        s = tf72_sub(s, tf72_mul(lji, xj));
      }
      let lii = tf72(sm_x0[i * 32u + i], sm_x1[i * 32u + i], sm_x2[i * 32u + i]);
      let xi = tf72_div(s, lii);
      sm_v0[i] = xi.x0;
      sm_v1[i] = xi.x1;
      sm_v2[i] = xi.x2;
    }
  }
  workgroupBarrier();

  if (tid < n) {
    for (var j: u32 = 0u; j < n; j = j + 1u) {
      let idx = tid * 32u + j;
      if (j <= tid) {
        out_c[tid * n + j] = vec4<f32>(sm_x0[idx], sm_x1[idx], sm_x2[idx], 0.0);
      } else {
        out_c[tid * n + j] = vec4<f32>(0.0);
      }
    }
    out_vec[tid] = vec4<f32>(sm_v0[tid], sm_v1[tid], sm_v2[tid], 0.0);
  }
  if (tid == 0u) {
    status_out[0] = sm_status;
  }
}
