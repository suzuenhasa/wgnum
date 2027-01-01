// ============================================================================
// @suzuenhasa/wgnum/scipy — High-Level SciPy-Style GPU Scientific Suite
// ============================================================================
// Built directly on `@suzuenhasa/wgnum/np` (`WgArray`) & `@suzuenhasa/wgnum`:
//   - `sp.linalg`       : cho_factor/cho_solve, lu_factor/lu_solve, ldl, polar,
//                         solve_triangular, solve_banded_tridiagonal
//   - `sp.sparse`       : CsrMatrix, Sell32Matrix, sp.sparse.linalg (cg, bicgstab,
//                         spsolve_triangular, eigsh, svds, spgemm),
//                         sp.sparse.csgraph (bfs, shortest_path, cc, pagerank)
//   - `sp.spatial`      : GPU KDTree (3D Karras LBVH + 1..128D exact k-NN +
//                         query_ball_point), distance.{haversine, vincenty},
//                         point_in_polygon
//   - `sp.signal`       : fftconvolve (1D/2D), correlate, stft, welch, hann/hamming/blackman
//   - `sp.interpolate`  : GPU-batched CubicSpline (solved via gtsv2 + cubic_spline_eval!)
//   - `sp.special`      : erf, erfc, expit, gammaln, softmax, log_softmax
//   - `sp.stats`        : qmc.Sobol (64D Joe-Kuo + Owen), norm.{rvs, pdf, cdf},
//                         uniform, poisson, gamma, expon, lognorm, binom, bernoulli
//
// Exposes BOTH camelCase and Python snake_case aliases across every namespace!
// ============================================================================

import {
  csrToSell32,
  analyzeLevelSets,
  buildSobol32DirectionTable,
} from "./index.js";
import { createNp, WgArray, UNARY_OP, BINARY_OP, shapeSize } from "./np.js";

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * Create a high-level SciPy-style GPU runtime (`sp`) sharing an `np` runtime (or creating one).
 *
 * @param {Awaited<ReturnType<typeof createNp>> | GPUDevice | null} [npOrDevice]
 * @param {Parameters<typeof createNp>[1]} [opts]
 */
export async function createScipy(npOrDevice = null, opts = {}) {
  const np = (npOrDevice && npOrDevice.WgArray && npOrDevice._ctx)
    ? npOrDevice
    : await createNp(npOrDevice, opts);
  const { wg, device, _ctx: ctx } = np;

  // ==========================================================================
  // 1. sp.linalg
  // ==========================================================================
  const linalg = {
    cholesky: np.linalg.cholesky,
    solve: np.linalg.solve,
    inv: np.linalg.inv,
    det: np.linalg.det,
    slogdet: np.linalg.slogdet,
    qr: np.linalg.qr,
    svd: np.linalg.svd,
    eigh: np.linalg.eigh,
    eigvalsh: np.linalg.eigvalsh,
    pinv: np.linalg.pinv,
    lstsq: np.linalg.lstsq,
    norm: np.linalg.norm,

    /** Cholesky factorization returning `{ L, lower: true }` for `choSolve`. */
    async choFactor(A) {
      const L = await np.linalg.cholesky(A);
      return { L, lower: true };
    },

    /** Solve `A @ X = B` from a `choFactor` result via two GPU `TRSM` passes! */
    async choSolve({ L }, b) {
      await np.flush();
      const N = L.shape[0];
      const is1D = b.ndim === 1;
      const nrhs = is1D ? 1 : b.shape[1];
      const Y = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      const X = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      ctx._enqueue((enc) => wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: L.buffer, B: b.buffer, C: Y.buffer, side: "left", upper: false, trans: false }), [L, b, Y]);
      ctx._enqueue((enc) => wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: L.buffer, B: Y.buffer, C: X.buffer, side: "left", upper: false, trans: true }), [L, Y, X]);
      Y.dispose();
      await np.flush();
      return X;
    },

    /** Blocked LU factorization with partial pivoting returning `{ lu, ipiv, info }`. */
    async luFactor(A) {
      await np.flush();
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("luFactor requires a square 2D matrix");
      const N = A.shape[0];
      const lu = np.copy(A);
      const ipiv = ctx._alloc([N], "u32");
      const info = ctx._alloc([1], "u32");
      ctx._enqueue((enc) => wg.solver.encodeBlockedGetrf(enc, { N, A: lu.buffer, ipiv: ipiv.buffer, info: info.buffer }), [lu, ipiv, info]);
      await np.flush();
      const code = await info.item();
      info.dispose();
      return { lu, ipiv, info: code };
    },

    /** Solve `A @ X = B` reusing `{ lu, ipiv }` from `luFactor`. */
    async luSolve({ lu, ipiv }, b) {
      await np.flush();
      const N = lu.shape[0];
      const is1D = b.ndim === 1;
      const nrhs = is1D ? 1 : b.shape[1];
      const pivArr = await ipiv.toArray();
      const perm = new Uint32Array(N);
      for (let i = 0; i < N; i++) perm[i] = i;
      for (let i = 0; i < N; i++) {
        const p = pivArr[i];
        if (p !== i && p < N) { const t = perm[i]; perm[i] = perm[p]; perm[p] = t; }
      }
      const idxFlat = new Uint32Array(N * nrhs);
      for (let r = 0; r < N; r++) for (let c = 0; c < nrhs; c++) idxFlat[r * nrhs + c] = perm[r] * nrhs + c;
      const idxArr = np.array(idxFlat, [N * nrhs], { dtype: "u32" });
      const Pb = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      const Y = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      const X = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      ctx._enqueue((enc) => wg.core.encodeGatherF32(enc, { n: N * nrhs, src: b.buffer, indices: idxArr.buffer, dst: Pb.buffer }), [b, idxArr, Pb]);
      ctx._enqueue((enc) => wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: lu.buffer, B: Pb.buffer, C: Y.buffer, side: "left", upper: false, unitDiag: true }), [lu, Pb, Y]);
      ctx._enqueue((enc) => wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: lu.buffer, B: Y.buffer, C: X.buffer, side: "left", upper: true, unitDiag: false }), [lu, Y, X]);
      idxArr.dispose(); Pb.dispose(); Y.dispose();
      await np.flush();
      return X;
    },

    /** Symmetric indefinite Bunch-Kaufman `LDL^T` (`1x1` + `2x2` pivots) for `N <= 32`. */
    async ldl(A) {
      await np.flush();
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1] || A.shape[0] > 32) {
        throw new RangeError(`sp.linalg.ldl requires square matrix with N <= 32 (got [${A.shape}])`);
      }
      const n = A.shape[0];
      const L = ctx._alloc([n, n], "f32");
      const D = ctx._alloc([n, n], "f32");
      const piv = ctx._alloc([n], "i32");
      ctx._enqueue((enc) => wg.solver.encodeLdlt32(enc, { n, A: A.buffer, L: L.buffer, D: D.buffer, piv: piv.buffer }), [A, L, D, piv]);
      await np.flush();
      return { L, D, piv };
    },

    /** Solve `A @ X = B` from `sp.linalg.ldl(A)` factors (`N <= 32`). */
    async ldlSolve({ L, D, piv }, b) {
      await np.flush();
      const n = L.shape[0];
      const is1D = b.ndim === 1;
      const nrhs = is1D ? 1 : b.shape[1];
      const X = ctx._alloc(is1D ? [n] : [n, nrhs], "f32");
      ctx._enqueue((enc) => wg.solver.encodeLdltSolve32(enc, { n, nrhs, L: L.buffer, D: D.buffer, piv: piv.buffer, B: b.buffer, X: X.buffer }), [L, D, piv, b, X]);
      await np.flush();
      return X;
    },

    /** Polar decomposition `A = U @ P` (batched `[B, 3, 3]` or single `[3, 3]` via `encodePolar3x3Batched`!). */
    polar(A, { iters = 7 } = {}) {
      const isSingle = A.ndim === 2 && A.shape[0] === 3 && A.shape[1] === 3;
      const isBatched = A.ndim === 3 && A.shape[1] === 3 && A.shape[2] === 3;
      if (!isSingle && !isBatched) throw new RangeError("sp.linalg.polar supports [3, 3] or [B, 3, 3] f32 matrices");
      const count = isSingle ? 1 : A.shape[0];
      const shape = isSingle ? [3, 3] : [count, 3, 3];
      const U = ctx._alloc(shape, "f32");
      const P = ctx._alloc(shape, "f32");
      ctx._enqueue((enc) => wg.solver.encodePolar3x3Batched(enc, { count, F: A.buffer, R: U.buffer, S: P.buffer, iters }), [A, U, P]);
      return { U, P, R: U, S: P };
    },

    /** Triangular system solve `op(A) @ X = B` (`TRSV`/`TRSM`). */
    solveTriangular(A, b, { lower = true, trans = false, unitDiagonal = false, unit_diagonal } = {}) {
      const unitDiag = unit_diagonal ?? unitDiagonal;
      if (A.ndim !== 2 || A.shape[0] !== A.shape[1]) throw new RangeError("solveTriangular requires square 2D A");
      const N = A.shape[0];
      const is1D = b.ndim === 1;
      const nrhs = is1D ? 1 : b.shape[1];
      const X = ctx._alloc(is1D ? [N] : [N, nrhs], "f32");
      if (is1D) {
        ctx._enqueue((enc) => wg.blas.encodeTrsv(enc, { N, A: A.buffer, b: b.buffer, x: X.buffer, upper: !lower, trans, unitDiag }), [A, b, X]);
      } else {
        ctx._enqueue((enc) => wg.blas.encodeTrsm(enc, { M: N, N: nrhs, A: A.buffer, B: b.buffer, C: X.buffer, side: "left", upper: !lower, trans, unitDiag }), [A, b, X]);
      }
      return X;
    },

    /** Batched Structure-of-Arrays (SoA `[m, batch]`) tridiagonal solve (`gtsv2`, `m in 2..64`). */
    solveBandedTridiagonal(dl, d, du, rhs, { checked = false } = {}) {
      const [m, batch] = d.ndim === 2 ? d.shape : [d.shape[0], 1];
      const x = ctx._alloc(rhs.shape, "f32");
      if (checked) {
        const info = ctx._alloc([batch], "u32");
        ctx._enqueue((enc) => wg.sparse.encodeGtsvBatched64(enc, { m, batch, dl: dl.buffer, d: d.buffer, du: du.buffer, rhs: rhs.buffer, x: x.buffer, info: info.buffer }), [dl, d, du, rhs, x, info]);
        return { x, info };
      }
      ctx._enqueue((enc) => wg.sparse.encodeGtsvBatched64(enc, { m, batch, dl: dl.buffer, d: d.buffer, du: du.buffer, rhs: rhs.buffer, x: x.buffer }), [dl, d, du, rhs, x]);
      return x;
    },
  };
  linalg.cho_factor = linalg.choFactor;
  linalg.cho_solve = linalg.choSolve;
  linalg.lu_factor = linalg.luFactor;
  linalg.lu_solve = linalg.luSolve;
  linalg.ldl_solve = linalg.ldlSolve;
  linalg.solve_triangular = linalg.solveTriangular;
  linalg.solve_banded_tridiagonal = linalg.solveBandedTridiagonal;

  // ==========================================================================
  // 2. sp.sparse (`CsrMatrix`, `Sell32Matrix`, `linalg`, `csgraph`)
  // ==========================================================================

  class Sell32Matrix {
    constructor({ rows, cols, numSlices, sliceOff, colIdx, vals }) {
      this.rows = rows;
      this.cols = cols;
      this.numSlices = numSlices;
      this.sliceOff = sliceOff instanceof WgArray ? sliceOff : np.array(sliceOff, [sliceOff.length], { dtype: "u32" });
      this.colIdx = colIdx instanceof WgArray ? colIdx : np.array(colIdx, [colIdx.length], { dtype: "u32" });
      this.vals = vals instanceof WgArray ? vals : np.array(vals, [vals.length], { dtype: "f32" });
    }
    matvec(x, { alpha = 1.0, beta = 0.0 } = {}) {
      const y = ctx._alloc([this.rows], "f32");
      ctx._enqueue((enc) => wg.sparse.encodeSpmvSell(enc, {
        rows: this.rows, numSlices: this.numSlices,
        sliceOff: this.sliceOff.buffer, colIdx: this.colIdx.buffer, vals: this.vals.buffer,
        x: x.buffer, y: y.buffer, alpha, beta,
      }), [this.sliceOff, this.colIdx, this.vals, x, y]);
      return y;
    }
    dispose() {
      this.sliceOff.dispose();
      this.colIdx.dispose();
      this.vals.dispose();
    }
    [Symbol.dispose]() { this.dispose(); }
  }

  class CsrMatrix {
    constructor({ rows, cols = rows, rowPtr, colIdx, vals }) {
      this.rows = rows;
      this.cols = cols;
      this.rowPtr = rowPtr instanceof WgArray ? rowPtr : np.array(rowPtr, [rowPtr.length], { dtype: "u32" });
      this.colIdx = colIdx instanceof WgArray ? colIdx : np.array(colIdx, [colIdx.length], { dtype: "u32" });
      this.vals = vals instanceof WgArray ? vals : np.array(vals, [vals.length], { dtype: "f32" });
      this.nnz = this.vals.size;
      this._hostRowPtr = rowPtr instanceof Uint32Array ? rowPtr : (Array.isArray(rowPtr) ? Uint32Array.from(rowPtr) : null);
      this._hostColIdx = colIdx instanceof Uint32Array ? colIdx : (Array.isArray(colIdx) ? Uint32Array.from(colIdx) : null);
      this._hostVals = vals instanceof Float32Array ? vals : (Array.isArray(vals) ? Float32Array.from(vals) : null);
    }

    matvec(x, { alpha = 1.0, beta = 0.0, mode = "scalar" } = {}) {
      const y = ctx._alloc([this.rows], "f32");
      ctx._enqueue((enc) => wg.sparse.encodeSpmvCsr(enc, {
        rows: this.rows, rowPtr: this.rowPtr.buffer, colIdx: this.colIdx.buffer, vals: this.vals.buffer,
        x: x.buffer, y: y.buffer, alpha, beta, mode,
      }), [this.rowPtr, this.colIdx, this.vals, x, y]);
      return y;
    }

    /** Multiply `CSR @ Dense` (`SpMM`) OR `CSR @ CSR` (`SpGEMM`, returns Promise<CsrMatrix>). */
    matmul(B, { alpha = 1.0, beta = 0.0 } = {}) {
      if (B instanceof CsrMatrix) return sparseLinalg.spgemm(this, B);
      if (B.ndim === 1) return this.matvec(B, { alpha, beta });
      const N = B.shape[1];
      const C = ctx._alloc([this.rows, N], "f32");
      ctx._enqueue((enc) => wg.sparse.encodeSpmmCsr(enc, {
        rows: this.rows, N, rowPtr: this.rowPtr.buffer, colIdx: this.colIdx.buffer, vals: this.vals.buffer,
        B: B.buffer, C: C.buffer, alpha, beta,
      }), [this.rowPtr, this.colIdx, this.vals, B, C]);
      return C;
    }

    /** GPU CSR transpose `A^T` (exact parallel count-scan-fill via `encodeCsrTranspose`). */
    transpose({ normalizeByOutDeg = false } = {}) {
      const tRowPtr = ctx._alloc([this.cols + 1], "u32");
      const tColInd = ctx._alloc([Math.max(1, this.nnz)], "u32");
      const tVals = ctx._alloc([Math.max(1, this.nnz)], "f32");
      ctx._enqueue((enc) => wg.graph.encodeCsrTranspose(enc, {
        nRows: this.rows, nCols: this.cols, nnz: this.nnz,
        rowPtr: this.rowPtr.buffer, colInd: this.colIdx.buffer, vals: this.vals.buffer,
        tRowPtr: tRowPtr.buffer, tColInd: tColInd.buffer, tVals: tVals.buffer, normalizeByOutDeg,
      }), [this.rowPtr, this.colIdx, this.vals, tRowPtr, tColInd, tVals]);
      return new CsrMatrix({ rows: this.cols, cols: this.rows, rowPtr: tRowPtr, colIdx: tColInd, vals: tVals });
    }

    get T() { return this.transpose(); }

    /** Convert CSR to CUDA 12/13 warp-coalesced `Sell32Matrix`. */
    async toSell32() {
      const rp = this._hostRowPtr ?? await this.rowPtr.toArray();
      const ci = this._hostColIdx ?? await this.colIdx.toArray();
      const va = this._hostVals ?? await this.vals.toArray();
      const sell = csrToSell32(this.rows, rp, ci, va);
      return new Sell32Matrix({
        rows: this.rows, cols: this.cols, numSlices: sell.numSlices,
        sliceOff: sell.sliceOff, colIdx: sell.sellCol, vals: sell.sellVal,
      });
    }

    dispose() {
      this.rowPtr.dispose();
      this.colIdx.dispose();
      this.vals.dispose();
    }
    [Symbol.dispose]() { this.dispose(); }
  }
  CsrMatrix.prototype.to_sell32 = CsrMatrix.prototype.toSell32;

  const sparseLinalg = {
    /** Jacobi-preconditioned Conjugate Gradient (`A x = b`, SPD CSR matrix) with true-SpMV residual verification. */
    async cg(A, b, { maxIters = 120, refreshEvery = 40, invDiag = null, x0 = null } = {}) {
      await np.flush();
      const rows = A.rows;
      let invD = invDiag;
      let ownsInvD = false;
      if (!invD) {
        const rp = A._hostRowPtr ?? await A.rowPtr.toArray();
        const ci = A._hostColIdx ?? await A.colIdx.toArray();
        const va = A._hostVals ?? await A.vals.toArray();
        const dArr = new Float32Array(rows).fill(1.0);
        for (let r = 0; r < rows; r++) {
          for (let k = rp[r]; k < rp[r + 1]; k++) {
            if (ci[k] === r && va[k] !== 0) { dArr[r] = 1.0 / va[k]; break; }
          }
        }
        invD = np.array(dArr, [rows], { dtype: "f32" });
        ownsInvD = true;
      }
      const x = x0 ? np.copy(x0) : np.zeros([rows], { dtype: "f32" });
      await np.flush();
      try {
        const res = await wg.sparse.solvePcgJacobi({
          rows, rowPtr: A.rowPtr.buffer, colIdx: A.colIdx.buffer, vals: A.vals.buffer,
          b: b.buffer, invDiag: invD.buffer, x: x.buffer, maxIters, refreshEvery,
        });
        return { x, ...res };
      } finally {
        if (ownsInvD) invD.dispose();
      }
    },

    /** Non-symmetric BiCGSTAB (`A x = b`, CSR matrix) with df64 dots & true residual check. */
    async bicgstab(A, b, { maxIters = 120, x0 = null } = {}) {
      await np.flush();
      const x = x0 ? np.copy(x0) : np.zeros([A.rows], { dtype: "f32" });
      await np.flush();
      const res = await wg.sparse.solveBiCGSTAB({
        rows: A.rows, rowPtr: A.rowPtr.buffer, colIdx: A.colIdx.buffer, vals: A.vals.buffer,
        b: b.buffer, x: x.buffer, maxIters,
      });
      return { x, ...res };
    },

    /** Deadlock-free topological level-set sparse triangular solve `L x = b` or `U x = b`. */
    async spsolveTriangular(A, b, { lower = true } = {}) {
      await np.flush();
      const rp = A._hostRowPtr ?? await A.rowPtr.toArray();
      const ci = A._hostColIdx ?? await A.colIdx.toArray();
      const sched = analyzeLevelSets(A.rows, rp, ci);
      const levelRows = np.array(sched.levelRows, [sched.levelRows.length], { dtype: "u32" });
      const x = np.zeros([A.rows], { dtype: "f32" });
      const numLevels = sched.numLevels;
      if (lower) {
        for (let lv = 0; lv < numLevels; lv++) {
          const start = sched.levelPtr[lv];
          const count = sched.levelPtr[lv + 1] - start;
          if (count > 0) {
            ctx._enqueue((enc) => wg.sparse.encodeSpsvLevelStep(enc, {
              levelStart: start, levelCount: count, levelRows: levelRows.buffer,
              rowPtr: A.rowPtr.buffer, colIdx: A.colIdx.buffer, vals: A.vals.buffer,
              rhs: b.buffer, x: x.buffer, upper: false,
            }), [levelRows, A.rowPtr, A.colIdx, A.vals, b, x]);
          }
        }
      } else {
        for (let lv = numLevels - 1; lv >= 0; lv--) {
          const start = sched.levelPtr[lv];
          const count = sched.levelPtr[lv + 1] - start;
          if (count > 0) {
            ctx._enqueue((enc) => wg.sparse.encodeSpsvLevelStep(enc, {
              levelStart: start, levelCount: count, levelRows: levelRows.buffer,
              rowPtr: A.rowPtr.buffer, colIdx: A.colIdx.buffer, vals: A.vals.buffer,
              rhs: b.buffer, x: x.buffer, upper: true,
            }), [levelRows, A.rowPtr, A.colIdx, A.vals, b, x]);
          }
        }
      }
      levelRows.dispose();
      await np.flush();
      return x;
    },

    /** Sparse × Sparse CSR matrix multiply `C = A @ B` (`spgemmCsr`). */
    async spgemm(A, B) {
      await np.flush();
      const { rowPtrC, colIdxC, valsC, nnzC } = await wg.sparse.spgemmCsr({
        rowsA: A.rows,
        rowPtrA: A.rowPtr.buffer, colIdxA: A.colIdx.buffer, valsA: A.vals.buffer,
        rowPtrB: B.rowPtr.buffer, colIdxB: B.colIdx.buffer, valsB: B.vals.buffer,
      });
      return new CsrMatrix({
        rows: A.rows,
        cols: B.cols,
        rowPtr: ctx._fromBuf(rowPtrC, [A.rows + 1], "u32"),
        colIdx: ctx._fromBuf(colIdxC, [nnzC], "u32"),
        vals: ctx._fromBuf(valsC, [nnzC], "f32"),
      });
    },

    /** Top-`k` symmetric eigenvalues/vectors (`syevdx` subspace iteration). */
    eigsh: (A, opts = {}) => np.linalg.eigh(A, { k: opts.k ?? 6, ...opts }),

    /** Top-`k` singular triplets (`gesvdr` randomized SVD). */
    svds: (A, opts = {}) => np.linalg.svd(A, { rank: opts.k ?? 6, ...opts }),
  };
  sparseLinalg.spsolve_triangular = sparseLinalg.spsolveTriangular;

  const csgraph = {
    /** Frontier BFS from `source` returning `{ dist, parent, levels }`. */
    async breadthFirstOrder(G, source = 0, { maxLevels } = {}) {
      await np.flush();
      const dist = ctx._alloc([G.rows], "u32");
      const parent = ctx._alloc([G.rows], "u32");
      const { levels } = await wg.graph.runBfs({
        nVerts: G.rows, source, rowPtr: G.rowPtr.buffer, colInd: G.colIdx.buffer,
        dist: dist.buffer, parent: parent.buffer, maxLevels,
      });
      return { dist, parent, levels };
    },

    /** Weighted Single-Source Shortest Path (SSSP) from `source` returning `{ dist, iterations }`. */
    async shortestPath(G, source = 0, { maxIters } = {}) {
      await np.flush();
      const dist = ctx._alloc([G.rows], "f32");
      const { iterations } = await wg.graph.runSssp({
        nVerts: G.rows, source, rowPtr: G.rowPtr.buffer, colInd: G.colIdx.buffer, edgeW: G.vals.buffer,
        dist: dist.buffer, maxIters,
      });
      return { dist, iterations };
    },

    /** Shiloach-Vishkin Connected Components returning `{ labels, iterations }`. */
    async connectedComponents(G, { maxIters = 64 } = {}) {
      await np.flush();
      const labels = ctx._alloc([G.rows], "u32");
      const { iterations } = await wg.graph.runConnectedComponents({
        nVerts: G.rows, rowPtr: G.rowPtr.buffer, colInd: G.colIdx.buffer, parent: labels.buffer, maxIters,
      });
      return { labels, iterations };
    },

    /** Zero-sync GPU dangling-sink PageRank (auto-transposes & row-normalizes `G` on GPU!). */
    async pagerank(G, { alpha = 0.85, maxIters = 50 } = {}) {
      const Gt = G.transpose({ normalizeByOutDeg: true });
      await np.flush();
      const ranks = ctx._alloc([G.rows], "f32");
      try {
        await wg.graph.runPageRank({
          nVerts: G.rows,
          inRowPtr: Gt.rowPtr.buffer, inColInd: Gt.colIdx.buffer, inWeights: Gt.vals.buffer,
          outRowPtr: G.rowPtr.buffer, rankOut: ranks.buffer, alpha, maxIters,
        });
        return ranks;
      } finally {
        Gt.dispose();
      }
    },
  };
  csgraph.breadth_first_order = csgraph.breadthFirstOrder;
  csgraph.shortest_path = csgraph.shortestPath;
  csgraph.connected_components = csgraph.connectedComponents;

  const csrMatrix = (args) => new CsrMatrix(args);
  const sparse = {
    CsrMatrix,
    Sell32Matrix,
    csrMatrix,
    csr_matrix: csrMatrix,
    linalg: sparseLinalg,
    csgraph,
  };

  // ==========================================================================
  // 3. sp.spatial (`KDTree` via Karras LBVH / high-D exact k-NN, geodesic, PIP)
  // ==========================================================================

  class GpuKDTree {
    constructor({ nPts, dim, ptsRef, nodes, bboxMin, bboxMax }) {
      this.nPts = nPts;
      this.dim = dim;
      this._pts = ptsRef; // [nPts, 4] for 3D LBVH or [nPts, dim] for high-D
      this._nodes = nodes; // null when dim != 3
      this.bboxMin = bboxMin;
      this.bboxMax = bboxMax;
    }

    /** Exact `k`-nearest neighbors (`k in 1..32`): returns `{ distances, indices }` (`WgArray`s). */
    query(queryPts, { k = 1 } = {}) {
      const q = queryPts instanceof WgArray ? queryPts : np.array(queryPts, null, { dtype: "f32" });
      const ownsQ = !(queryPts instanceof WgArray);
      const nQueries = q.ndim === 1 ? 1 : q.shape[0];
      const idxOut = ctx._alloc([nQueries, k], "u32");
      const d2Out = ctx._alloc([nQueries, k], "f32");

      if (this.dim === 3 && this._nodes) {
        let q4 = q, ownsQ4 = false;
        if (q.shape[q.ndim - 1] === 3) {
          q4 = np.zeros([nQueries, 4], { dtype: "f32" });
          ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
            shape: [nQueries, 3], strIn: [3, 1], strOut: [4, 1], inOffset: 0, outOffset: 0, input: q.buffer, output: q4.buffer,
          }), [q, q4]);
          ownsQ4 = true;
        }
        if (k <= 8) {
          ctx._enqueue((enc) => wg.spatial.encodeLbvhKnn8(enc, {
            nPts: this.nPts, nQueries, kNn: k, nodes: this._nodes.buffer, queries: q4.buffer, knnIdx: idxOut.buffer, knnD2: d2Out.buffer,
          }), [this._nodes, q4, idxOut, d2Out]);
        } else {
          ctx._enqueue((enc) => wg.spatial.encodeLbvhKnn32(enc, {
            nPts: this.nPts, nQueries, kNn: k, nodes: this._nodes.buffer, queries: q4.buffer, knnIdx: idxOut.buffer, knnD2: d2Out.buffer,
          }), [this._nodes, q4, idxOut, d2Out]);
        }
        if (ownsQ4) q4.dispose();
      } else {
        ctx._enqueue((enc) => wg.spatial.encodeKnnNd(enc, {
          nPts: this.nPts, nQueries, dim: this.dim, kNn: k,
          refPts: this._pts.buffer, queryPts: q.buffer, knnIdx: idxOut.buffer, knnD2: d2Out.buffer,
        }), [this._pts, q, idxOut, d2Out]);
      }

      if (ownsQ) q.dispose();
      const distances = np.tidy(() => np.sqrt(np.maximum(d2Out, 0.0)));
      d2Out.dispose();
      return { distances, indices: idxOut };
    }

    /** Exact fixed-radius CSR neighbor lists (3D LBVH): returns `{ offsets, indices, totalPairs }`. */
    async queryBallPoint(queryPts, radius) {
      if (this.dim !== 3 || !this._nodes) throw new RangeError("queryBallPoint currently requires 3D KDTree");
      await np.flush();
      const q = queryPts instanceof WgArray ? queryPts : np.array(queryPts, null, { dtype: "f32" });
      const ownsQ = !(queryPts instanceof WgArray);
      const nQueries = q.ndim === 1 ? 1 : q.shape[0];
      let q4 = q, ownsQ4 = false;
      if (q.shape[q.ndim - 1] === 3) {
        q4 = np.zeros([nQueries, 4], { dtype: "f32" });
        ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
          shape: [nQueries, 3], strIn: [3, 1], strOut: [4, 1], inOffset: 0, outOffset: 0, input: q.buffer, output: q4.buffer,
        }), [q, q4]);
        ownsQ4 = true;
        await np.flush();
      }
      try {
        const res = await wg.spatial.queryRadiusLists({
          nPts: this.nPts, nQueries, radius, nodes: this._nodes.buffer, queries: q4.buffer,
        });
        return {
          offsets: ctx._fromBuf(res.offsets, [nQueries + 1], "u32"),
          indices: ctx._fromBuf(res.indices, [res.totalPairs], "u32"),
          totalPairs: res.totalPairs,
        };
      } finally {
        if (ownsQ4) q4.dispose();
        if (ownsQ) q.dispose();
      }
    }

    dispose() {
      this._pts?.dispose();
      this._nodes?.dispose();
    }
    [Symbol.dispose]() { this.dispose(); }
  }
  GpuKDTree.prototype.query_ball_point = GpuKDTree.prototype.queryBallPoint;

  /** Build a GPU KDTree (3D uses race-free Karras LBVH; arbitrary `1..128D` uses exact high-D GPU k-NN). */
  async function KDTree(points) {
    const pts = points instanceof WgArray ? points : np.array(points, null, { dtype: "f32" });
    const ownsPts = !(points instanceof WgArray);
    if (pts.ndim !== 2) throw new RangeError("KDTree expects 2D [N, D] array");
    const [nPts, dim] = pts.shape;
    if (dim === 3) {
      // Compute tight AABB on GPU for Morton encoding, pack [N, 3] -> [N, 4]
      const mn = np.min(pts, 0);
      const mx = np.max(pts, 0);
      const pts4 = np.zeros([nPts, 4], { dtype: "f32" });
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
        shape: [nPts, 3], strIn: [3, 1], strOut: [4, 1], inOffset: 0, outOffset: 0, input: pts.buffer, output: pts4.buffer,
      }), [pts, pts4]);
      await np.flush();
      const [bMin, bMax] = await Promise.all([mn.toArray(), mx.toArray()]);
      mn.dispose(); mx.dispose();
      const bboxMin = [bMin[0], bMin[1], bMin[2]];
      const bboxMax = [
        bMax[0] > bMin[0] ? bMax[0] : bMin[0] + 1,
        bMax[1] > bMin[1] ? bMax[1] : bMin[1] + 1,
        bMax[2] > bMin[2] ? bMax[2] : bMin[2] + 1,
      ];
      // Each LBVH node is 48 bytes (12 f32s); 2*nPts - 1 nodes
      const nodeCount = Math.max(1, 2 * nPts - 1);
      const nodes = ctx._alloc([nodeCount * 12], "f32");
      ctx._enqueue((enc) => wg.spatial.buildLbvh(enc, { nPts, ptsIn: pts4.buffer, bboxMin, bboxMax, nodes: nodes.buffer }), [pts4, nodes]);
      await np.flush();
      if (ownsPts) pts.dispose();
      return new GpuKDTree({ nPts, dim: 3, ptsRef: pts4, nodes, bboxMin, bboxMax });
    }
    const stored = ownsPts ? pts : np.copy(pts);
    return new GpuKDTree({ nPts, dim, ptsRef: stored, nodes: null, bboxMin: null, bboxMax: null });
  }

  const distance = {
    /** Spherical Haversine distance in km for paired `[N, 2]` `(latDeg, lonDeg)` arrays. */
    haversine(ptsA, ptsB) {
      const a = ptsA instanceof WgArray ? ptsA : np.array(ptsA, null, { dtype: "f32" });
      const b = ptsB instanceof WgArray ? ptsB : np.array(ptsB, null, { dtype: "f32" });
      const nPts = a.shape[0];
      const out = ctx._alloc([nPts], "f32");
      ctx._enqueue((enc) => wg.spatial.encodeHaversineKm(enc, { nPts, ptsA: a.buffer, ptsB: b.buffer, outF32: out.buffer }), [a, b, out]);
      if (a !== ptsA) a.dispose();
      if (b !== ptsB) b.dispose();
      return out;
    },

    /** True ellipsoidal WGS-84 Vincenty geodesic distance in km for paired `[N, 2]` `(latDeg, lonDeg)` arrays. */
    vincenty(ptsA, ptsB) {
      const a = ptsA instanceof WgArray ? ptsA : np.array(ptsA, null, { dtype: "f32" });
      const b = ptsB instanceof WgArray ? ptsB : np.array(ptsB, null, { dtype: "f32" });
      const nPts = a.shape[0];
      const out = ctx._alloc([nPts], "f32");
      ctx._enqueue((enc) => wg.spatial.encodeWgs84VincentyKm(enc, { nPts, ptsA: a.buffer, ptsB: b.buffer, outF32: out.buffer }), [a, b, out]);
      if (a !== ptsA) a.dispose();
      if (b !== ptsB) b.dispose();
      return out;
    },
  };

  function pointInPolygon(pts, poly) {
    const p = pts instanceof WgArray ? pts : np.array(pts, null, { dtype: "f32" });
    const g = poly instanceof WgArray ? poly : np.array(poly, null, { dtype: "f32" });
    const nPts = p.shape[0], nVerts = g.shape[0];
    const out = ctx._alloc([nPts], "u32");
    ctx._enqueue((enc) => wg.spatial.encodePointInPolygon(enc, { nPts, nVerts, pts: p.buffer, poly: g.buffer, outU32: out.buffer }), [p, g, out]);
    if (p !== pts) p.dispose();
    if (g !== poly) g.dispose();
    return out;
  }

  const spatial = {
    KDTree,
    distance,
    pointInPolygon,
    point_in_polygon: pointInPolygon,
  };

  // ==========================================================================
  // 4. sp.signal (`hann`/`hamming`/`blackman`, `fftconvolve`, `correlate`, `stft`, `welch`)
  // ==========================================================================

  function makeWindow(M, type) {
    const w = new Float32Array(M);
    if (M <= 1) { if (M === 1) w[0] = 1.0; return np.array(w, [M], { dtype: "f32" }); }
    const denom = M - 1;
    for (let i = 0; i < M; i++) {
      const t = (2 * Math.PI * i) / denom;
      if (type === "hann") w[i] = 0.5 - 0.5 * Math.cos(t);
      else if (type === "hamming") w[i] = 0.54 - 0.46 * Math.cos(t);
      else w[i] = 0.42 - 0.5 * Math.cos(t) + 0.08 * Math.cos(2 * t);
    }
    return np.array(w, [M], { dtype: "f32" });
  }

  function _fftConvolveOrCorrelate(a, b, { mode = "full", isCorrelate = false } = {}) {
    if (a.ndim === 1 && b.ndim === 1) {
      const nA = a.shape[0], nB = b.shape[0];
      const fullLen = nA + nB - 1;
      const fftN = Math.max(128, nextPow2(fullLen));
      const padA = np.zeros([fftN], { dtype: "f32" });
      const padB = np.zeros([fftN], { dtype: "f32" });
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [nA], strIn: [1], strOut: [1], input: a.buffer, output: padA.buffer }), [a, padA]);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [nB], strIn: [1], strOut: [1], input: b.buffer, output: padB.buffer }), [b, padB]);

      let fullOut;
      if (isCorrelate) {
        // Cross-correlation: reverse b -> shift by nB - 1, OR IFFT(FFT(a) * conj(FFT(b))) circularly shifted!
        const fA = np.fft.rfft(padA);
        const fB = np.fft.rfft(padB);
        const prod = np._binaryOp(BINARY_OP.cmulConjB, fA, fB);
        const circ = np.fft.irfft(prod, { n: fftN });
        fA.dispose(); fB.dispose(); prod.dispose();
        // Linear correlation lags [-(nB-1) .. +(nA-1)] sit at [fftN-(nB-1) .. fftN-1] followed by [0 .. nA-1]
        const tail = nB > 1 ? np.slice(circ, [fftN - (nB - 1), fftN]) : null;
        const head = np.slice(circ, [0, nA]);
        fullOut = tail ? np.concatenate([tail, head], 0) : head;
        if (tail) { tail.dispose(); head.dispose(); }
        circ.dispose();
      } else {
        const fA = np.fft.rfft(padA);
        const fB = np.fft.rfft(padB);
        const prod = np._binaryOp(BINARY_OP.cmul, fA, fB);
        const conv = np.fft.irfft(prod, { n: fftN });
        fA.dispose(); fB.dispose(); prod.dispose();
        fullOut = np.slice(conv, [0, fullLen]);
        conv.dispose();
      }
      padA.dispose(); padB.dispose();

      if (mode === "full") return fullOut;
      if (mode === "same") {
        const start = Math.floor((nB - 1) / 2);
        const res = np.slice(fullOut, [start, start + nA]);
        fullOut.dispose();
        return res;
      }
      if (mode === "valid") {
        const validLen = Math.max(0, Math.abs(nA - nB) + 1);
        const start = Math.min(nA, nB) - 1;
        const res = np.slice(fullOut, [start, start + validLen]);
        fullOut.dispose();
        return res;
      }
      fullOut.dispose();
      throw new RangeError(`fftconvolve: invalid mode "${mode}" (expected "full", "same", or "valid")`);
    }

    if (a.ndim === 2 && b.ndim === 2) {
      const [hA, wA] = a.shape, [hB, wB] = b.shape;
      const fullH = hA + hB - 1, fullW = wA + wB - 1;
      const fftH = Math.max(64, nextPow2(fullH));
      const fftW = Math.max(128, nextPow2(fullW));
      const padA = np.zeros([fftH, fftW], { dtype: "f32" });
      const padB = np.zeros([fftH, fftW], { dtype: "f32" });
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [hA, wA], strIn: [wA, 1], strOut: [fftW, 1], input: a.buffer, output: padA.buffer }), [a, padA]);
      ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, { shape: [hB, wB], strIn: [wB, 1], strOut: [fftW, 1], input: b.buffer, output: padB.buffer }), [b, padB]);
      const fA = np.fft.rfft2(padA);
      const fB = np.fft.rfft2(padB);
      const prod = np._binaryOp(isCorrelate ? BINARY_OP.cmulConjB : BINARY_OP.cmul, fA, fB);
      const conv = np.fft.irfft2(prod, { s: [fftH, fftW] });
      padA.dispose(); padB.dispose(); fA.dispose(); fB.dispose(); prod.dispose();
      const fullOut = np.slice(conv, [0, fullH], [0, fullW]);
      conv.dispose();
      if (mode === "full") return fullOut;
      if (mode === "same") {
        const sH = Math.floor((hB - 1) / 2), sW = Math.floor((wB - 1) / 2);
        const res = np.slice(fullOut, [sH, sH + hA], [sW, sW + wA]);
        fullOut.dispose();
        return res;
      }
      if (mode === "valid") {
        const sH = Math.min(hA, hB) - 1, sW = Math.min(wA, wB) - 1;
        const vH = Math.abs(hA - hB) + 1, vW = Math.abs(wA - wB) + 1;
        const res = np.slice(fullOut, [sH, sH + vH], [sW, sW + vW]);
        fullOut.dispose();
        return res;
      }
      fullOut.dispose();
      throw new RangeError(`fftconvolve: invalid mode "${mode}"`);
    }
    throw new RangeError("fftconvolve/correlate supports 1D or 2D f32 arrays");
  }

  /** Short-Time Fourier Transform (1D real signal -> `{ freqs, Zxx }` `[nFrames, nperseg/2 + 1]` c64!). */
  function stft(x, { fs = 1.0, nperseg = 256, noverlap = null, window = "hann" } = {}) {
    if (x.ndim !== 1 || x.dtype !== "f32") throw new RangeError("stft requires a 1D f32 signal");
    const ov = noverlap ?? (nperseg >>> 1);
    const hop = nperseg - ov;
    if (hop <= 0) throw new RangeError("stft: noverlap must be < nperseg");
    const nFrames = Math.max(1, Math.floor((x.shape[0] - nperseg) / hop) + 1);
    const frames = ctx._alloc([nFrames, nperseg], "f32");
    ctx._enqueue((enc) => wg.core.encodeSliceCopyNdF32(enc, {
      shape: [nFrames, nperseg], strIn: [hop, 1], strOut: [nperseg, 1], inOffset: 0, outOffset: 0, input: x.buffer, output: frames.buffer,
    }), [x, frames]);
    const win = window instanceof WgArray ? window : makeWindow(nperseg, window);
    const winRow = win.reshape([1, nperseg]);
    const windowed = np.mul(frames, winRow);
    const Zxx = np.fft.rfft(windowed);
    const freqs = np.fft.rfftfreq(nperseg, 1.0 / fs);
    frames.dispose(); winRow.dispose(); windowed.dispose();
    if (win !== window) win.dispose();
    return { freqs, Zxx };
  }

  /** Welch Power Spectral Density estimate (`{ freqs, psd }`). */
  function welch(x, { fs = 1.0, nperseg = 256, noverlap = null, window = "hann" } = {}) {
    return np.tidy(() => {
      const win = window instanceof WgArray ? window : makeWindow(nperseg, window);
      const { freqs, Zxx } = stft(x, { fs, nperseg, noverlap, window: win });
      const meanPwr = np.mean(np.square(np.abs(Zxx)), 0);
      const scale = np.mul(np.sum(np.square(win)), fs);
      const psd = np.div(meanPwr, scale);
      return { freqs, psd };
    });
  }

  const signal = {
    hann: (M) => makeWindow(M, "hann"),
    hamming: (M) => makeWindow(M, "hamming"),
    blackman: (M) => makeWindow(M, "blackman"),
    fftconvolve: (a, b, opts) => _fftConvolveOrCorrelate(a, b, { ...(opts ?? {}), isCorrelate: false }),
    correlate: (a, b, opts) => _fftConvolveOrCorrelate(a, b, { ...(opts ?? {}), isCorrelate: true }),
    stft,
    welch,
  };

  // ==========================================================================
  // 5. sp.interpolate (`CubicSpline` solved via GPU `gtsv2` + `cubic_spline_eval`!)
  // ==========================================================================

  /**
   * Batched Natural Cubic Spline (`x`: `[m]`, `y`: `[m]` or `[batch, m]`).
   * Solves all `batch` tridiagonal second-derivative systems simultaneously on GPU
   * via `encodeGtsvBatched64` (`m in 3..64`) and evaluates arbitrarily many query
   * points on GPU via `cubic_spline_eval`!
   */
  async function CubicSpline(xIn, yIn) {
    const xHost = xIn instanceof WgArray ? await xIn.toArray() : Float32Array.from(xIn);
    const yArr = yIn instanceof WgArray ? yIn : np.array(yIn, null, { dtype: "f32" });
    const yHost = await yArr.toArray();
    const is1D = yArr.ndim === 1;
    const m = xHost.length;
    const batch = is1D ? 1 : yArr.shape[0];
    if (m < 3) throw new RangeError("CubicSpline requires at least 3 knots");

    const nInt = m - 2; // interior unknowns M[1..m-2], natural BC: M[0] = M[m-1] = 0
    const mHost = new Float32Array(batch * m);

    if (nInt >= 2 && nInt <= 64) {
      // Build SoA tridiagonal arrays [nInt, batch] and solve ALL splines on GPU via gtsv2!
      const dl = new Float32Array(nInt * batch);
      const d = new Float32Array(nInt * batch);
      const du = new Float32Array(nInt * batch);
      const rhs = new Float32Array(nInt * batch);
      for (let i = 0; i < nInt; i++) {
        const h0 = xHost[i + 1] - xHost[i];
        const h1 = xHost[i + 2] - xHost[i + 1];
        for (let b = 0; b < batch; b++) {
          const off = i * batch + b;
          dl[off] = i === 0 ? 0.0 : h0;
          d[off] = 2.0 * (h0 + h1);
          du[off] = i === nInt - 1 ? 0.0 : h1;
          const y0 = yHost[b * m + i], y1 = yHost[b * m + i + 1], y2 = yHost[b * m + i + 2];
          rhs[off] = 6.0 * ((y2 - y1) / h1 - (y1 - y0) / h0);
        }
      }
      const gDl = np.array(dl, [nInt, batch], { dtype: "f32" });
      const gD = np.array(d, [nInt, batch], { dtype: "f32" });
      const gDu = np.array(du, [nInt, batch], { dtype: "f32" });
      const gRhs = np.array(rhs, [nInt, batch], { dtype: "f32" });
      const gSol = linalg.solveBandedTridiagonal(gDl, gD, gDu, gRhs);
      const solHost = await gSol.toArray();
      gDl.dispose(); gD.dispose(); gDu.dispose(); gRhs.dispose(); gSol.dispose();
      for (let b = 0; b < batch; b++) {
        for (let i = 0; i < nInt; i++) mHost[b * m + i + 1] = solHost[i * batch + b];
      }
    } else {
      // Fallback Thomas solve on host for m == 3 (nInt == 1) or m > 66
      const cPrime = new Float64Array(nInt);
      const dPrime = new Float64Array(nInt);
      for (let b = 0; b < batch; b++) {
        for (let i = 0; i < nInt; i++) {
          const h0 = xHost[i + 1] - xHost[i], h1 = xHost[i + 2] - xHost[i + 1];
          const a = i === 0 ? 0 : h0, diagv = 2 * (h0 + h1), c = i === nInt - 1 ? 0 : h1;
          const r = 6 * ((yHost[b * m + i + 2] - yHost[b * m + i + 1]) / h1 - (yHost[b * m + i + 1] - yHost[b * m + i]) / h0);
          const denom = i === 0 ? diagv : (diagv - a * cPrime[i - 1]);
          cPrime[i] = c / denom;
          dPrime[i] = (i === 0 ? r : (r - a * dPrime[i - 1])) / denom;
        }
        mHost[b * m + nInt] = dPrime[nInt - 1];
        for (let i = nInt - 2; i >= 0; i--) mHost[b * m + i + 1] = dPrime[i] - cPrime[i] * mHost[b * m + i + 2];
      }
    }

    const xKnots = np.array(xHost, [m], { dtype: "f32" });
    const yKnots = yIn instanceof WgArray ? np.copy(yArr) : yArr;
    const mCoeffs = np.array(mHost, [batch, m], { dtype: "f32" });

    return {
      nKnots: m,
      batch,
      xKnots,
      yKnots,
      mCoeffs,
      /** Evaluate all `batch` cubic splines at query array `xq` on GPU! */
      evaluate(xqIn) {
        const xq = xqIn instanceof WgArray ? xqIn : np.array(xqIn, null, { dtype: "f32" });
        const nQueries = xq.size;
        const out = ctx._alloc(is1D ? [nQueries] : [batch, nQueries], "f32");
        ctx._enqueue((enc) => wg.core.encodeCubicSplineEval(enc, {
          nKnots: m, nQueries, batch,
          xKnots: xKnots.buffer, yKnots: yKnots.buffer, mCoeffs: mCoeffs.buffer,
          xQueries: xq.buffer, yOut: out.buffer,
        }), [xKnots, yKnots, mCoeffs, xq, out]);
        if (xq !== xqIn) xq.dispose();
        return out;
      },
      dispose() {
        xKnots.dispose(); yKnots.dispose(); mCoeffs.dispose();
      },
      [Symbol.dispose]() { this.dispose(); },
    };
  }

  const interpolate = {
    CubicSpline,
    cubicSpline: CubicSpline,
  };

  // ==========================================================================
  // 6. sp.special (`erf`, `erfc`, `expit`, `gammaln`, `softmax`, `logSoftmax`)
  // ==========================================================================

  function softmaxOp(x, logSoftmax = false) {
    if (x.dtype !== "f32") throw new TypeError("softmax requires f32");
    const cols = x.shape[x.ndim - 1];
    const rows = x.size / cols;
    const out = ctx._alloc(x.shape, "f32");
    ctx._enqueue((enc) => wg.dnn.encodeSoftmax(enc, { rows, cols, input: x.buffer, output: out.buffer, logSoftmax }), [x, out]);
    return out;
  }

  const expit = (x) => np._unaryOp(UNARY_OP.expit, x);
  const logSoftmax = (x) => softmaxOp(x, true);
  const special = {
    erf: (x) => np._unaryOp(UNARY_OP.erf, x),
    erfc: (x) => np._unaryOp(UNARY_OP.erfc, x),
    expit,
    sigmoid: expit,
    gammaln: (x) => np._unaryOp(UNARY_OP.gammaln, x),
    softmax: (x) => softmaxOp(x, false),
    logSoftmax,
    log_softmax: logSoftmax,
  };

  // ==========================================================================
  // 7. sp.stats & sp.stats.qmc (64D Joe-Kuo Sobol32 QMC + Norm PDF/CDF + Philox RVS)
  // ==========================================================================

  const sobolDirCache = new Map();
  function getSobolDirTable(d) {
    if (!sobolDirCache.has(d)) {
      const tbl = buildSobol32DirectionTable(d);
      const ref = ctx._makeBufRef(tbl.byteLength);
      ctx._writeAligned(ref.buffer, tbl);
      sobolDirCache.set(d, ref);
    }
    return sobolDirCache.get(d).buffer;
  }

  function Sobol(d, { scramble = true, seed = 0x1337 } = {}) {
    if (!Number.isInteger(d) || d < 1 || d > 64) throw new RangeError(`qmc.Sobol: d must be in 1..64 (got ${d})`);
    let cursor = 1;
    const genPts = (n, normal) => {
      const out = ctx._alloc([n, d], "f32");
      const dirTable = getSobolDirTable(d);
      const offset = cursor;
      cursor += n;
      ctx._enqueue((enc) => wg.rand.encodeSobol32(enc, {
        nPoints: n, dims: d, dirTable, output: out.buffer, offset, scramble, scrambleSeed: seed, normal,
      }), [out]);
      return out;
    };
    return {
      d,
      random: (n) => genPts(n, false),
      randomNormal: (n) => genPts(n, true),
      random_normal: (n) => genPts(n, true),
      reset() { cursor = 1; },
    };
  }

  const INV_SQRT_2PI = 0.3989422804014327;
  const INV_SQRT_2 = 0.7071067811865476;

  const normDist = {
    rvs(size = [1], { loc = 0, scale = 1, seed = null } = {}) {
      return np.random.normal(loc, scale, size, { seed });
    },
    pdf(x, { loc = 0, scale = 1 } = {}) {
      return np.tidy(() => {
        const z = (loc === 0 && scale === 1) ? x : np._unaryOp(UNARY_OP.mulAddScalar, x, 1.0 / scale, -loc / scale);
        return np._unaryOp(
          UNARY_OP.mulAddScalar,
          np.exp(np._unaryOp(UNARY_OP.mulAddScalar, np.square(z), -0.5, 0.0)),
          INV_SQRT_2PI / scale,
          0.0,
        );
      });
    },
    cdf(x, { loc = 0, scale = 1 } = {}) {
      return np.tidy(() => {
        const s = INV_SQRT_2 / scale;
        const scaled = np._unaryOp(UNARY_OP.mulAddScalar, x, s, -loc * s);
        return np._unaryOp(UNARY_OP.mulAddScalar, special.erf(scaled), 0.5, 0.5);
      });
    },
  };

  const stats = {
    qmc: { Sobol },
    norm: normDist,
    uniform: { rvs: (size = [1], { loc = 0, scale = 1, seed = null } = {}) => np.random.uniform(loc, loc + scale, size, { seed }) },
    poisson: { rvs: (mu, size = [1], { seed = null } = {}) => np.random.poisson(mu, size, { seed }) },
    expon: { rvs: (size = [1], { scale = 1, seed = null } = {}) => np.random.exponential(scale, size, { seed }) },
    gamma: { rvs: (a, size = [1], { scale = 1, seed = null } = {}) => np.random.gamma(a, scale, size, { seed }) },
    lognorm: { rvs: (s, size = [1], { loc = 0, seed = null } = {}) => np.random.lognormal(loc, s, size, { seed }) },
    binom: { rvs: (n, p, size = [1], { seed = null } = {}) => np.random.binomial(n, p, size, { seed }) },
    bernoulli: { rvs: (p, size = [1], { seed = null } = {}) => np.random.bernoulli(p, size, { seed }) },
  };

  function dispose() {
    for (const ref of sobolDirCache.values()) {
      if (!ref.destroyed) { ref.destroyed = true; ref.buffer.destroy(); }
    }
    sobolDirCache.clear();
  }

  return {
    np,
    wg,
    device,
    tidy: np.tidy,
    keep: np.keep,
    flush: np.flush,
    linalg,
    sparse,
    spatial,
    signal,
    interpolate,
    special,
    stats,
    dispose,
  };
}
