// ============================================================================
// wgSOLVER / wgTENSOR — Blocked IEEE-754 binary64 (f64) Dense Solvers & N-D Permute
// ============================================================================
// Prepends `core/soft_f64.wgsl` (0-ULP bit-exact IEEE-754 binary64 arithmetic on
// zero-copy raw `Float64Array` buffers as `array<vec2<u32>>`, full 10^+-308 range!).
//
// Combined with `wg.blas.encodeDgemmOzaki` (420-588 GFLOPS on INT8 Tensor Cores /
// DP4A), these panel & triangular kernels enable turnkey blocked IEEE-754 `f64`:
//   - `dpotrf_diag_32` + `dtrsm_rlt_panel`    -> Blocked `f64` Cholesky (`A = L * L^T`)
//   - `dgetrf_panel_32` + `dlaswp_rows` + `dtrsm_lln_unit_panel` -> Blocked `f64` LU (`P*A = L*U`)
//   - `dgeqrf_panel_32` + `dqr_apply_tw` + `dqr_form_q` -> Blocked `f64` Householder QR (`A = Q*R`)
//   - `dlaswp_rhs` + `dtrsm_solve_rhs`        -> Multi-RHS `f64` linear solves (`A * X = B`)
//   - `dsubmatrix_copy`                       -> Strided submatrix pack/unpack/triangle extract
//   - `dpermute_nd`                           -> Arbitrary rank<=8 `f64` tensor permute (`f64` einsum!)
//
// Shared memory: <= 8.5 KiB per entry point (<= 16 KiB WebGPU baseline safe!).
// ============================================================================

struct SolverF64Params {
  p0: u32,
  p1: u32,
  p2: u32,
  p3: u32,
  p4: u32,
  p5: u32,
  p6: u32,
  p7: u32,
  sh0: vec4<u32>,
  sh1: vec4<u32>,
  st0: vec4<u32>,
  st1: vec4<u32>,
  betaBits: vec2<u32>,
  _pad0: u32,
  _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: SolverF64Params;
@group(0) @binding(1) var<storage, read_write> matA: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> matB: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> matC: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> matD: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> idxBuf: array<u32>;
@group(0) @binding(6) var<storage, read_write> infoBuf: array<u32>;

var<workgroup> sm32: array<vec2<u32>, 1024>;   // 32x32 f64 tile (8 KiB)
var<workgroup> smVec: array<vec2<u32>, 32>;    // 32 f64 scratch (256 B)
var<workgroup> smIdx: array<u32, 32>;          // 32 u32 scratch (128 B)
var<workgroup> smScalar: vec2<u32>;            // broadcast f64 scalar
var<workgroup> smFlag: u32;                    // broadcast u32 scalar

// ============================================================================
// 1. Diagonal Block Cholesky (`dpotrf_diag_32`): nb <= 32, 0-ULP soft_f64!
//    p0 = nb, p1 = ldA, p2 = offA, p3 = stepJ
//    matA = A (updated in-place), matB = LDiag[nb, nb], infoBuf = info[1]
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn dpotrf_diag_32(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let nb = p.p0;
  let ldA = p.p1;
  let offA = p.p2;
  let stepJ = p.p3;

  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    if (tid < nb) {
      sm32[r * 32u + tid] = matA[offA + r * ldA + tid];
    }
  }
  workgroupBarrier();

  for (var k: u32 = 0u; k < nb; k = k + 1u) {
    if (tid == 0u) {
      let piv = sm32[k * 32u + k];
      if (f64_is_nan(piv) || f64_le(piv, F64_ZERO)) {
        if (infoBuf[0] == 0u) { infoBuf[0] = stepJ + k + 1u; }
        sm32[k * 32u + k] = F64_ONE;
        smScalar = F64_ONE;
        smFlag = 1u;
      } else {
        let lkk = f64_sqrt(piv);
        sm32[k * 32u + k] = lkk;
        smScalar = lkk;
        smFlag = 0u;
      }
    }
    workgroupBarrier();

    let lkk = smScalar;
    let bad = smFlag != 0u;
    if (!bad && tid > k && tid < nb) {
      sm32[tid * 32u + k] = f64_div(sm32[tid * 32u + k], lkk);
    }
    workgroupBarrier();

    if (!bad && tid > k && tid < nb) {
      let lrk = sm32[tid * 32u + k];
      for (var c: u32 = k + 1u; c <= tid; c = c + 1u) {
        let lck = sm32[c * 32u + k];
        sm32[tid * 32u + c] = f64_sub(sm32[tid * 32u + c], f64_mul(lrk, lck));
      }
    }
    workgroupBarrier();
  }

  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    if (tid < nb) {
      if (tid <= r) {
        let v = sm32[r * 32u + tid];
        matA[offA + r * ldA + tid] = v;
        matB[r * nb + tid] = v;
      } else {
        matB[r * nb + tid] = F64_ZERO;
      }
    }
  }
}

// ============================================================================
// 2. Right Lower-Transposed Panel Solve (`dtrsm_rlt_panel`): X * L^T = B
//    p0 = rem, p1 = nb (<= 32), p2 = ldA, p3 = offA
//    matA = A (updated in-place), matB = LDiag[nb, nb],
//    matC = XPanel[rem, nb], matD = XPanelT[nb, rem] (ready for Ozaki SYRK!)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dtrsm_rlt_panel(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let tid = lid.x;
  let rem = p.p0;
  let nb = p.p1;
  let ldA = p.p2;
  let offA = p.p3;

  // Cooperatively load LDiag[nb, nb] into sm32 (64 threads x <=16 elems)
  let totalL = nb * nb;
  for (var i: u32 = tid; i < totalL; i = i + 64u) {
    let r = i / nb;
    let c = i - r * nb;
    sm32[r * 32u + c] = matB[i];
  }
  workgroupBarrier();

  let wgIdx = wid.y * nwg.x + wid.x;
  let row = wgIdx * 64u + tid;
  if (row >= rem) { return; }

  var xRow: array<vec2<u32>, 32>;
  let aRowOff = offA + row * ldA;
  for (var c: u32 = 0u; c < nb; c = c + 1u) {
    var s = matA[aRowOff + c];
    for (var k: u32 = 0u; k < c; k = k + 1u) {
      s = f64_sub(s, f64_mul(xRow[k], sm32[c * 32u + k]));
    }
    let val = f64_div(s, sm32[c * 32u + c]);
    xRow[c] = val;
    matA[aRowOff + c] = val;
    matC[row * nb + c] = val;
    matD[c * rem + row] = val;
  }
}

// ============================================================================
// 3. Tall Panel LU with Full Partial Pivoting (`dgetrf_panel_32`): nb <= 32
//    p0 = N, p1 = j, p2 = nb, p3 = ldA
//    matA = A (updated in-place), matB = LDiag[nb, nb], matC = LPanel[rem, nb]
//    idxBuf = ipiv[N], infoBuf = info[1]
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn dgetrf_panel_32(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let N = p.p0;
  let j = p.p1;
  let nb = p.p2;
  let ldA = p.p3;

  for (var k: u32 = 0u; k < nb; k = k + 1u) {
    let col = j + k;

    // Parallel partial-pivot search over rows [j+k, N)
    var bestVal = F64_NEG_ONE;
    var bestRow = col;
    for (var r: u32 = col + tid; r < N; r = r + 32u) {
      let av = f64_abs(matA[r * ldA + col]);
      if (f64_gt(av, bestVal)) {
        bestVal = av;
        bestRow = r;
      }
    }
    smVec[tid] = bestVal;
    smIdx[tid] = bestRow;
    workgroupBarrier();

    if (tid == 0u) {
      var gVal = smVec[0];
      var gRow = smIdx[0];
      for (var t: u32 = 1u; t < 32u; t = t + 1u) {
        let v = smVec[t];
        let r = smIdx[t];
        if (f64_gt(v, gVal) || (f64_eq(v, gVal) && r < gRow)) {
          gVal = v;
          gRow = r;
        }
      }
      idxBuf[col] = gRow;
      smFlag = gRow;
      let piv = matA[gRow * ldA + col];
      smScalar = piv;
      if (f64_is_zero(piv) || f64_is_nan(piv)) {
        if (infoBuf[0] == 0u) { infoBuf[0] = col + 1u; }
      }
    }
    workgroupBarrier();

    let pivRow = smFlag;
    let piv = smScalar;
    let pivBad = f64_is_zero(piv) || f64_is_nan(piv);

    // Swap rows (col <-> pivRow) across panel columns [j, j+nb)
    if (pivRow != col && tid < nb) {
      let a0 = matA[col * ldA + (j + tid)];
      let a1 = matA[pivRow * ldA + (j + tid)];
      matA[col * ldA + (j + tid)] = a1;
      matA[pivRow * ldA + (j + tid)] = a0;
    }
    workgroupBarrier();

    // Cache pivot row U[k, k..nb-1] in smVec
    if (tid < nb) {
      smVec[tid] = matA[col * ldA + (j + tid)];
    }
    workgroupBarrier();

    // Divide subdiagonal L[r, k] by pivot and rank-1 update panel columns (k+1..nb-1)
    if (!pivBad) {
      for (var r: u32 = col + 1u + tid; r < N; r = r + 32u) {
        let lik = f64_div(matA[r * ldA + col], piv);
        matA[r * ldA + col] = lik;
        for (var c: u32 = k + 1u; c < nb; c = c + 1u) {
          let cur = matA[r * ldA + (j + c)];
          matA[r * ldA + (j + c)] = f64_sub(cur, f64_mul(lik, smVec[c]));
        }
      }
    }
    workgroupBarrier();
  }

  // Export compact unit-lower LDiag[nb, nb] -> matB
  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    if (tid < nb) {
      var v = F64_ZERO;
      if (tid == r) { v = F64_ONE; }
      else if (tid < r) { v = matA[(j + r) * ldA + (j + tid)]; }
      matB[r * nb + tid] = v;
    }
  }

  // Export compact LPanel[rem, nb] -> matC
  let rem = N - (j + nb);
  for (var r: u32 = tid; r < rem; r = r + 32u) {
    let gRow = j + nb + r;
    for (var c: u32 = 0u; c < nb; c = c + 1u) {
      matC[r * nb + c] = matA[gRow * ldA + (j + c)];
    }
  }
}

// ============================================================================
// 4. Apply Panel Row Swaps Outside [j, j+nb) (`dlaswp_rows`)
//    p0 = N, p1 = ldA, p2 = j, p3 = nb
//    matA = A, idxBuf = ipiv[N]
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn dlaswp_rows(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 256u + lid.x;
  let N = p.p0;
  let ldA = p.p1;
  let j = p.p2;
  let nb = p.p3;
  if (col >= N || (col >= j && col < j + nb)) { return; }

  for (var k: u32 = 0u; k < nb; k = k + 1u) {
    let r0 = j + k;
    let r1 = idxBuf[r0];
    if (r1 != r0) {
      let tmp = matA[r0 * ldA + col];
      matA[r0 * ldA + col] = matA[r1 * ldA + col];
      matA[r1 * ldA + col] = tmp;
    }
  }
}

// ============================================================================
// 5. Left Unit-Lower Panel Solve (`dtrsm_lln_unit_panel`): LDiag * U = A_top
//    p0 = nb (<= 32), p1 = rem, p2 = ldA, p3 = offA
//    matA = A (updated in-place), matB = LDiag[nb, nb], matC = UPanel[nb, rem]
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dtrsm_lln_unit_panel(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let tid = lid.x;
  let nb = p.p0;
  let rem = p.p1;
  let ldA = p.p2;
  let offA = p.p3;

  let totalL = nb * nb;
  for (var i: u32 = tid; i < totalL; i = i + 64u) {
    let r = i / nb;
    let c = i - r * nb;
    sm32[r * 32u + c] = matB[i];
  }
  workgroupBarrier();

  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 64u + tid;
  if (col >= rem) { return; }

  var uCol: array<vec2<u32>, 32>;
  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    var s = matA[offA + r * ldA + col];
    for (var k: u32 = 0u; k < r; k = k + 1u) {
      s = f64_sub(s, f64_mul(sm32[r * 32u + k], uCol[k]));
    }
    uCol[r] = s;
    matA[offA + r * ldA + col] = s;
    matC[r * rem + col] = s;
  }
}

// ============================================================================
// 6. Householder QR Panel + Compact WY T-Factor (`dgeqrf_panel_32`): nb <= 32
//    p0 = M, p1 = j, p2 = nb, p3 = ldA
//    matA = A (in-place R + subdiag v), matB = VPanel[rows, nb],
//    matC = TMat[nb, nb], matD = tauOut[N]
// ============================================================================
@compute @workgroup_size(32, 1, 1)
fn dgeqrf_panel_32(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let M = p.p0;
  let j = p.p1;
  let nb = p.p2;
  let ldA = p.p3;
  let rows = M - j;

  // Zero TMat in sm32
  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    if (tid < nb) { sm32[r * 32u + tid] = F64_ZERO; }
  }
  workgroupBarrier();

  for (var k: u32 = 0u; k < nb; k = k + 1u) {
    let col = j + k;

    // Parallel sum-of-squares of subdiagonal x[j+k+1 .. M-1]
    var localSig = F64_ZERO;
    for (var r: u32 = col + 1u + tid; r < M; r = r + 32u) {
      let xr = matA[r * ldA + col];
      localSig = f64_add(localSig, f64_mul(xr, xr));
    }
    smVec[tid] = localSig;
    workgroupBarrier();

    if (tid == 0u) {
      var sigma = F64_ZERO;
      for (var t: u32 = 0u; t < 32u; t = t + 1u) {
        sigma = f64_add(sigma, smVec[t]);
      }
      let x0 = matA[col * ldA + col];
      if (f64_is_zero(sigma)) {
        matD[col] = F64_ZERO;
        smScalar = F64_ZERO;       // tau
        smVec[0] = F64_ONE;        // v0 (unused when tau=0)
        smFlag = 1u;               // zero reflector
      } else {
        let norm = f64_sqrt(f64_add(f64_mul(x0, x0), sigma));
        var beta = norm;
        if (f64_ge(x0, F64_ZERO)) { beta = f64_neg(norm); }
        let v0 = f64_sub(x0, beta);
        let tau = f64_div(f64_sub(beta, x0), beta);
        matA[col * ldA + col] = beta;
        matD[col] = tau;
        smScalar = tau;
        smVec[0] = v0;
        smFlag = 0u;
      }
    }
    workgroupBarrier();

    let tau = smScalar;
    let v0 = smVec[0];
    let isZeroRef = smFlag != 0u;

    // Normalize subdiagonal v[k+1..rows-1] and populate VPanel[:, k]
    for (var r: u32 = tid; r < rows; r = r + 32u) {
      var vr = F64_ZERO;
      if (r == k) {
        vr = F64_ONE;
      } else if (r > k) {
        if (!isZeroRef) {
          vr = f64_div(matA[(j + r) * ldA + col], v0);
          matA[(j + r) * ldA + col] = vr;
        }
      }
      matB[r * nb + k] = vr;
    }
    workgroupBarrier();

    // Apply H_k = I - tau * v * v^T to remaining panel columns c = k+1 .. nb-1
    for (var c: u32 = k + 1u; c < nb; c = c + 1u) {
      var localDot = F64_ZERO;
      if (!isZeroRef) {
        for (var r: u32 = k + tid; r < rows; r = r + 32u) {
          localDot = f64_add(localDot, f64_mul(matB[r * nb + k], matA[(j + r) * ldA + (j + c)]));
        }
      }
      smVec[tid] = localDot;
      workgroupBarrier();

      if (tid == 0u) {
        var dot = F64_ZERO;
        for (var t: u32 = 0u; t < 32u; t = t + 1u) {
          dot = f64_add(dot, smVec[t]);
        }
        smVec[0] = f64_mul(tau, dot);
      }
      workgroupBarrier();

      let scale = smVec[0];
      if (!isZeroRef) {
        for (var r: u32 = k + tid; r < rows; r = r + 32u) {
          let gIdx = (j + r) * ldA + (j + c);
          matA[gIdx] = f64_sub(matA[gIdx], f64_mul(scale, matB[r * nb + k]));
        }
      }
      workgroupBarrier();
    }

    // Compact WY update: z[i] = V[:, i]^T * v_k for i = 0..k-1
    if (tid == 0u) {
      sm32[k * 32u + k] = tau;
    }
    for (var i: u32 = 0u; i < k; i = i + 1u) {
      var lDot = F64_ZERO;
      if (!isZeroRef) {
        for (var r: u32 = k + tid; r < rows; r = r + 32u) {
          lDot = f64_add(lDot, f64_mul(matB[r * nb + i], matB[r * nb + k]));
        }
      }
      smVec[tid] = lDot;
      workgroupBarrier();

      if (tid == 0u) {
        var z = F64_ZERO;
        for (var t: u32 = 0u; t < 32u; t = t + 1u) {
          z = f64_add(z, smVec[t]);
        }
        // Store z[i] temporarily in sm32[i * 32 + k]
        sm32[i * 32u + k] = z;
      }
      workgroupBarrier();
    }

    // T[i, k] = -tau * sum_{m=i..k-1} T[i, m] * z[m]
    if (tid < k) {
      var s = F64_ZERO;
      for (var m: u32 = tid; m < k; m = m + 1u) {
        s = f64_add(s, f64_mul(sm32[tid * 32u + m], sm32[m * 32u + k]));
      }
      smVec[tid] = f64_mul(f64_neg(tau), s);
    }
    workgroupBarrier();

    if (tid < k) {
      sm32[tid * 32u + k] = smVec[tid];
    }
    workgroupBarrier();
  }

  // Export TMat[nb, nb] -> matC
  for (var r: u32 = 0u; r < nb; r = r + 1u) {
    if (tid < nb) {
      matC[r * nb + tid] = sm32[r * 32u + tid];
    }
  }
}

// ============================================================================
// 7. Compute WPanel = T^T * (VPanel^T * A_trail) (`dqr_apply_tw`)
//    p0 = rows, p1 = nb (<= 32), p2 = rem, p3 = ldA, p4 = offA
//    matA = A, matB = VPanel[rows, nb], matC = TMat[nb, nb], matD = WPanel[nb, rem]
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dqr_apply_tw(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let tid = lid.x;
  let rows = p.p0;
  let nb = p.p1;
  let rem = p.p2;
  let ldA = p.p3;
  let offA = p.p4;

  let totalT = nb * nb;
  for (var i: u32 = tid; i < totalT; i = i + 64u) {
    let r = i / nb;
    let c = i - r * nb;
    sm32[r * 32u + c] = matC[i];
  }
  workgroupBarrier();

  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 64u + tid;
  if (col >= rem) { return; }

  var z: array<vec2<u32>, 32>;
  for (var k: u32 = 0u; k < nb; k = k + 1u) {
    var acc = F64_ZERO;
    for (var r: u32 = k; r < rows; r = r + 1u) {
      acc = f64_add(acc, f64_mul(matB[r * nb + k], matA[offA + r * ldA + col]));
    }
    z[k] = acc;
  }

  // W[i, col] = sum_{m=0..i} T[m, i] * z[m]  (= (T^T * z)[i], since T is upper triangular!)
  for (var i: u32 = 0u; i < nb; i = i + 1u) {
    var w = F64_ZERO;
    for (var m: u32 = 0u; m <= i; m = m + 1u) {
      w = f64_add(w, f64_mul(sm32[m * 32u + i], z[m]));
    }
    matD[i * rem + col] = w;
  }
}

// ============================================================================
// 8. Form Thin Explicit Q[M, N] from Householder Factors (`dqr_form_q`)
//    p0 = M, p1 = N, p2 = ldA
//    matA = factored A, matB = tau[N], matC = Q[M, N]
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dqr_form_q(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 64u + lid.x;
  let M = p.p0;
  let N = p.p1;
  let ldA = p.p2;
  if (col >= N) { return; }

  for (var r: u32 = 0u; r < M; r = r + 1u) {
    matC[r * N + col] = select(F64_ZERO, F64_ONE, r == col);
  }

  // Apply H_{N-1}, ..., H_0 from left (starting at k = min(N-1, col) since Q[k:, col] = e_col for k > col!)
  var ki: i32 = i32(col);
  loop {
    if (ki < 0) { break; }
    let k = u32(ki);
    let tau = matB[k];
    if (!f64_is_zero(tau)) {
      var dot = matC[k * N + col];
      for (var r: u32 = k + 1u; r < M; r = r + 1u) {
        dot = f64_add(dot, f64_mul(matA[r * ldA + k], matC[r * N + col]));
      }
      let scale = f64_mul(tau, dot);
      matC[k * N + col] = f64_sub(matC[k * N + col], scale);
      for (var r: u32 = k + 1u; r < M; r = r + 1u) {
        matC[r * N + col] = f64_sub(matC[r * N + col], f64_mul(scale, matA[r * ldA + k]));
      }
    }
    ki = ki - 1;
  }
}

// ============================================================================
// 9. Apply Full LU Pivot Vector to RHS B[N, nrhs] (`dlaswp_rhs`)
//    p0 = N, p1 = nrhs, p2 = ldB
//    matA = B (in-place), idxBuf = ipiv[N]
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dlaswp_rhs(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 64u + lid.x;
  let N = p.p0;
  let nrhs = p.p1;
  let ldB = p.p2;
  if (col >= nrhs) { return; }

  for (var k: u32 = 0u; k < N; k = k + 1u) {
    let piv = idxBuf[k];
    if (piv != k) {
      let tmp = matA[k * ldB + col];
      matA[k * ldB + col] = matA[piv * ldB + col];
      matA[piv * ldB + col] = tmp;
    }
  }
}

// ============================================================================
// 10. General Multi-RHS f64 Triangular Solve (`dtrsm_solve_rhs`): op(T) * X = X
//     p0 = N, p1 = nrhs, p2 = ldT, p3 = ldX, p4 = flags
//     flags: bit0 = upper (0=L, 1=U), bit1 = trans (0=N, 1=T), bit2 = unitDiag
//     matA = T[N, ldT], matB = X[N, ldX] (in-place!)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn dtrsm_solve_rhs(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let col = wgIdx * 64u + lid.x;
  let N = p.p0;
  let nrhs = p.p1;
  let ldT = p.p2;
  let ldX = p.p3;
  let upper = (p.p4 & 1u) != 0u;
  let trans = (p.p4 & 2u) != 0u;
  let unitDiag = (p.p4 & 4u) != 0u;
  if (col >= nrhs) { return; }

  let forward = (upper == trans); // L (0==0) or U^T (1==1) -> forward; U (1!=0) or L^T (0!=1) -> backward
  if (forward) {
    for (var i: u32 = 0u; i < N; i = i + 1u) {
      var s = matB[i * ldX + col];
      for (var k: u32 = 0u; k < i; k = k + 1u) {
        let tVal = select(matA[i * ldT + k], matA[k * ldT + i], trans);
        s = f64_sub(s, f64_mul(tVal, matB[k * ldX + col]));
      }
      if (!unitDiag) {
        s = f64_div(s, matA[i * ldT + i]);
      }
      matB[i * ldX + col] = s;
    }
  } else {
    var ii: i32 = i32(N) - 1;
    loop {
      if (ii < 0) { break; }
      let i = u32(ii);
      var s = matB[i * ldX + col];
      for (var k: u32 = i + 1u; k < N; k = k + 1u) {
        let tVal = select(matA[i * ldT + k], matA[k * ldT + i], trans);
        s = f64_sub(s, f64_mul(tVal, matB[k * ldX + col]));
      }
      if (!unitDiag) {
        s = f64_div(s, matA[i * ldT + i]);
      }
      matB[i * ldX + col] = s;
      ii = ii - 1;
    }
  }
}

// ============================================================================
// 11. Strided f64 Submatrix Copy / Triangle Extract (`dsubmatrix_copy`)
//     p0 = rows, p1 = cols, p2 = ldSrc, p3 = offSrc, p4 = ldDst, p5 = offDst, p6 = flags
//     flags: bit0 = lowerOnly (r >= c), bit1 = upperOnly (r <= c), bit2 = zeroOutside
//     matA = src, matB = dst
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn dsubmatrix_copy(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let idx = wgIdx * 256u + lid.x;
  let rows = p.p0;
  let cols = p.p1;
  if (idx >= rows * cols) { return; }
  let r = idx / cols;
  let c = idx - r * cols;
  let lowerOnly = (p.p6 & 1u) != 0u;
  let upperOnly = (p.p6 & 2u) != 0u;
  let zeroOutside = (p.p6 & 4u) != 0u;

  let inside = (!lowerOnly || r >= c) && (!upperOnly || r <= c);
  let dstOff = p.p5 + r * p.p4 + c;
  if (inside) {
    matB[dstOff] = matA[p.p3 + r * p.p2 + c];
  } else if (zeroOutside) {
    matB[dstOff] = F64_ZERO;
  }
}

// ============================================================================
// 12. Arbitrary Rank<=8 N-D IEEE-754 f64 Tensor Permute (`dpermute_nd`)
//     p0 = total, p1 = rank, p2 = flags (bit0 = hasBeta)
//     sh0/sh1 = dstShape[0..7], st0/st1 = srcPermStrides[0..7], betaBits = f64 beta
//     matA = src, matB = dst
// ============================================================================
fn _get_u8(v0: vec4<u32>, v1: vec4<u32>, i: u32) -> u32 {
  switch (i) {
    case 0u: { return v0.x; }
    case 1u: { return v0.y; }
    case 2u: { return v0.z; }
    case 3u: { return v0.w; }
    case 4u: { return v1.x; }
    case 5u: { return v1.y; }
    case 6u: { return v1.z; }
    default: { return v1.w; }
  }
}

@compute @workgroup_size(256, 1, 1)
fn dpermute_nd(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let wgIdx = wid.y * nwg.x + wid.x;
  let idx = wgIdx * 256u + lid.x;
  if (idx >= p.p0) { return; }
  let rank = p.p1;

  var rem = idx;
  var srcIdx: u32 = 0u;
  var di: i32 = i32(rank) - 1;
  loop {
    if (di < 0) { break; }
    let d = u32(di);
    let dim = _get_u8(p.sh0, p.sh1, d);
    let coord = rem % dim;
    rem = rem / dim;
    srcIdx = srcIdx + coord * _get_u8(p.st0, p.st1, d);
    di = di - 1;
  }

  let v = matA[srcIdx];
  if ((p.p2 & 1u) != 0u) {
    matB[idx] = f64_add(v, f64_mul(p.betaBits, matB[idx]));
  } else {
    matB[idx] = v;
  }
}
