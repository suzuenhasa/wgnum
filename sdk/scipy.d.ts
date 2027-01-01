import type { WgNumRuntime } from "./index.js";
import type { WgNpRuntime, WgArray, ArrayLikeInput } from "./np.js";

export declare class Sell32Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly numSlices: number;
  readonly sliceOff: WgArray;
  readonly colIdx: WgArray;
  readonly vals: WgArray;
  matvec(x: WgArray, opts?: { alpha?: number; beta?: number }): WgArray;
  dispose(): void;
  [Symbol.dispose](): void;
}

export declare class CsrMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly nnz: number;
  readonly rowPtr: WgArray;
  readonly colIdx: WgArray;
  readonly vals: WgArray;
  readonly T: CsrMatrix;
  matvec(x: WgArray, opts?: { alpha?: number; beta?: number; mode?: "scalar" | "vec8" }): WgArray;
  matmul(B: WgArray, opts?: { alpha?: number; beta?: number }): WgArray;
  matmul(B: CsrMatrix): Promise<CsrMatrix>;
  transpose(opts?: { normalizeByOutDeg?: boolean }): CsrMatrix;
  toSell32(): Promise<Sell32Matrix>;
  to_sell32(): Promise<Sell32Matrix>;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface GpuKDTree {
  readonly nPts: number;
  readonly dim: number;
  readonly bboxMin: [number, number, number] | null;
  readonly bboxMax: [number, number, number] | null;
  query(queryPts: ArrayLikeInput, opts?: { k?: number }): { distances: WgArray; indices: WgArray };
  queryBallPoint(queryPts: ArrayLikeInput, radius: number): Promise<{ offsets: WgArray; indices: WgArray; totalPairs: number }>;
  query_ball_point(queryPts: ArrayLikeInput, radius: number): Promise<{ offsets: WgArray; indices: WgArray; totalPairs: number }>;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface GpuCubicSpline {
  readonly nKnots: number;
  readonly batch: number;
  readonly xKnots: WgArray;
  readonly yKnots: WgArray;
  readonly mCoeffs: WgArray;
  evaluate(xq: ArrayLikeInput): WgArray;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface WgScipyRuntime {
  np: WgNpRuntime;
  wg: WgNumRuntime;
  device: GPUDevice;
  tidy: WgNpRuntime["tidy"];
  keep: WgNpRuntime["keep"];
  flush: WgNpRuntime["flush"];
  dispose(): void;

  linalg: WgNpRuntime["linalg"] & {
    choFactor(A: WgArray): Promise<{ L: WgArray; lower: true }>;
    cho_factor(A: WgArray): Promise<{ L: WgArray; lower: true }>;
    choSolve(factor: { L: WgArray }, b: WgArray): Promise<WgArray>;
    cho_solve(factor: { L: WgArray }, b: WgArray): Promise<WgArray>;
    luFactor(A: WgArray): Promise<{ lu: WgArray; ipiv: WgArray; info: number }>;
    lu_factor(A: WgArray): Promise<{ lu: WgArray; ipiv: WgArray; info: number }>;
    luSolve(factor: { lu: WgArray; ipiv: WgArray }, b: WgArray): Promise<WgArray>;
    lu_solve(factor: { lu: WgArray; ipiv: WgArray }, b: WgArray): Promise<WgArray>;
    ldl(A: WgArray): Promise<{ L: WgArray; D: WgArray; piv: WgArray }>;
    ldlSolve(factor: { L: WgArray; D: WgArray; piv: WgArray }, b: WgArray): Promise<WgArray>;
    ldl_solve(factor: { L: WgArray; D: WgArray; piv: WgArray }, b: WgArray): Promise<WgArray>;
    polar(A: WgArray, opts?: { iters?: number }): { U: WgArray; P: WgArray; R: WgArray; S: WgArray };
    solveTriangular(A: WgArray, b: WgArray, opts?: { lower?: boolean; trans?: boolean; unitDiagonal?: boolean; unit_diagonal?: boolean }): WgArray;
    solve_triangular(A: WgArray, b: WgArray, opts?: { lower?: boolean; trans?: boolean; unitDiagonal?: boolean; unit_diagonal?: boolean }): WgArray;
    solveBandedTridiagonal(dl: WgArray, d: WgArray, du: WgArray, rhs: WgArray, opts?: { checked?: boolean }): WgArray | { x: WgArray; info: WgArray };
    solve_banded_tridiagonal(dl: WgArray, d: WgArray, du: WgArray, rhs: WgArray, opts?: { checked?: boolean }): WgArray | { x: WgArray; info: WgArray };
  };

  sparse: {
    CsrMatrix: typeof CsrMatrix;
    Sell32Matrix: typeof Sell32Matrix;
    csrMatrix(args: { rows: number; cols?: number; rowPtr: WgArray | Uint32Array | number[]; colIdx: WgArray | Uint32Array | number[]; vals: WgArray | Float32Array | number[] }): CsrMatrix;
    csr_matrix(args: { rows: number; cols?: number; rowPtr: WgArray | Uint32Array | number[]; colIdx: WgArray | Uint32Array | number[]; vals: WgArray | Float32Array | number[] }): CsrMatrix;
    linalg: {
      cg(A: CsrMatrix, b: WgArray, opts?: { maxIters?: number; refreshEvery?: number; invDiag?: WgArray | null; x0?: WgArray | null }): Promise<{ x: WgArray; trueRelRes: number; [k: string]: unknown }>;
      bicgstab(A: CsrMatrix, b: WgArray, opts?: { maxIters?: number; x0?: WgArray | null }): Promise<{ x: WgArray; trueRelRes: number; [k: string]: unknown }>;
      spsolveTriangular(A: CsrMatrix, b: WgArray, opts?: { lower?: boolean }): Promise<WgArray>;
      spsolve_triangular(A: CsrMatrix, b: WgArray, opts?: { lower?: boolean }): Promise<WgArray>;
      spgemm(A: CsrMatrix, B: CsrMatrix): Promise<CsrMatrix>;
      eigsh(A: WgArray, opts?: { k?: number; powerIters?: number; sweeps?: number }): ReturnType<WgNpRuntime["linalg"]["eigh"]>;
      svds(A: WgArray, opts?: { k?: number; powerIters?: number; sweeps?: number }): ReturnType<WgNpRuntime["linalg"]["svd"]>;
    };
    csgraph: {
      breadthFirstOrder(G: CsrMatrix, source?: number, opts?: { maxLevels?: number }): Promise<{ dist: WgArray; parent: WgArray; levels: number }>;
      breadth_first_order(G: CsrMatrix, source?: number, opts?: { maxLevels?: number }): Promise<{ dist: WgArray; parent: WgArray; levels: number }>;
      shortestPath(G: CsrMatrix, source?: number, opts?: { maxIters?: number }): Promise<{ dist: WgArray; iterations: number }>;
      shortest_path(G: CsrMatrix, source?: number, opts?: { maxIters?: number }): Promise<{ dist: WgArray; iterations: number }>;
      connectedComponents(G: CsrMatrix, opts?: { maxIters?: number }): Promise<{ labels: WgArray; iterations: number }>;
      connected_components(G: CsrMatrix, opts?: { maxIters?: number }): Promise<{ labels: WgArray; iterations: number }>;
      pagerank(G: CsrMatrix, opts?: { alpha?: number; maxIters?: number }): Promise<WgArray>;
    };
  };

  spatial: {
    KDTree(points: ArrayLikeInput): Promise<GpuKDTree>;
    distance: {
      haversine(ptsA: ArrayLikeInput, ptsB: ArrayLikeInput): WgArray;
      vincenty(ptsA: ArrayLikeInput, ptsB: ArrayLikeInput): WgArray;
    };
    pointInPolygon(pts: ArrayLikeInput, poly: ArrayLikeInput): WgArray;
    point_in_polygon(pts: ArrayLikeInput, poly: ArrayLikeInput): WgArray;
  };

  signal: {
    hann(M: number): WgArray;
    hamming(M: number): WgArray;
    blackman(M: number): WgArray;
    fftconvolve(a: WgArray, b: WgArray, opts?: { mode?: "full" | "same" | "valid" }): WgArray;
    correlate(a: WgArray, b: WgArray, opts?: { mode?: "full" | "same" | "valid" }): WgArray;
    stft(x: WgArray, opts?: { fs?: number; nperseg?: number; noverlap?: number | null; window?: "hann" | "hamming" | "blackman" | WgArray }): { freqs: WgArray; Zxx: WgArray };
    welch(x: WgArray, opts?: { fs?: number; nperseg?: number; noverlap?: number | null; window?: "hann" | "hamming" | "blackman" | WgArray }): { freqs: WgArray; psd: WgArray };
  };

  interpolate: {
    CubicSpline(x: ArrayLikeInput, y: ArrayLikeInput): Promise<GpuCubicSpline>;
    cubicSpline(x: ArrayLikeInput, y: ArrayLikeInput): Promise<GpuCubicSpline>;
  };

  special: {
    erf(x: ArrayLikeInput): WgArray;
    erfc(x: ArrayLikeInput): WgArray;
    expit(x: ArrayLikeInput): WgArray;
    sigmoid(x: ArrayLikeInput): WgArray;
    gammaln(x: ArrayLikeInput): WgArray;
    softmax(x: WgArray): WgArray;
    logSoftmax(x: WgArray): WgArray;
    log_softmax(x: WgArray): WgArray;
  };

  stats: {
    qmc: {
      Sobol(d: number, opts?: { scramble?: boolean; seed?: number }): {
        readonly d: number;
        random(n: number): WgArray;
        randomNormal(n: number): WgArray;
        random_normal(n: number): WgArray;
        reset(): void;
      };
    };
    norm: {
      rvs(size?: number | number[], opts?: { loc?: number; scale?: number; seed?: bigint | number | null }): WgArray;
      pdf(x: ArrayLikeInput, opts?: { loc?: number; scale?: number }): WgArray;
      cdf(x: ArrayLikeInput, opts?: { loc?: number; scale?: number }): WgArray;
    };
    uniform: { rvs(size?: number | number[], opts?: { loc?: number; scale?: number; seed?: bigint | number | null }): WgArray };
    poisson: { rvs(mu: number, size?: number | number[], opts?: { seed?: bigint | number | null }): WgArray };
    expon: { rvs(size?: number | number[], opts?: { scale?: number; seed?: bigint | number | null }): WgArray };
    gamma: { rvs(a: number, size?: number | number[], opts?: { scale?: number; seed?: bigint | number | null }): WgArray };
    lognorm: { rvs(s: number, size?: number | number[], opts?: { loc?: number; seed?: bigint | number | null }): WgArray };
    binom: { rvs(n: number, p: number, size?: number | number[], opts?: { seed?: bigint | number | null }): WgArray };
    bernoulli: { rvs(p: number, size?: number | number[], opts?: { seed?: bigint | number | null }): WgArray };
  };
}

export declare function createScipy(
  npOrDevice?: WgNpRuntime | GPUDevice | null,
  opts?: Parameters<typeof import("./np.js").createNp>[1]
): Promise<WgScipyRuntime>;
