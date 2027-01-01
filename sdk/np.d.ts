import type { WgNumRuntime } from "./index.js";

export type WgDtype = "f32" | "f64" | "f16" | "df64" | "tf72" | "c64" | "u32" | "i32";
export type ArrayLikeInput = WgArray | number | number[] | number[][] | number[][][] | Float32Array | Float64Array | Uint16Array | Uint32Array | Int32Array;
export type SliceSpec = null | undefined | number | [number | null | undefined, (number | null | undefined)?, number?];

export interface WgMemoryInfo {
  numArrays: number;
  numBuffers: number;
  numBytes: number;
  pooledBuffers: number;
  pooledBytes: number;
  pendingOps: number;
}

export declare function shapeSize(shape: readonly number[]): number;
export declare function computeStrides(shape: readonly number[]): number[];
export declare function normalizeAxis(axis: number, ndim: number): number;
export declare function normalizeAxes(axes: number | number[], ndim: number): number[];
export declare function broadcastShapes(shapeA: readonly number[], shapeB: readonly number[]): {
  outShape: number[];
  strA: number[];
  strB: number[];
};
export declare function broadcastShapes3(shapeA: readonly number[], shapeB: readonly number[], shapeC: readonly number[]): {
  outShape: number[];
  strA: number[];
  strB: number[];
  strC: number[];
};

export declare class WgArray {
  readonly shape: readonly number[];
  readonly strides: readonly number[];
  readonly ndim: number;
  readonly size: number;
  readonly dtype: WgDtype;
  readonly disposed: boolean;
  readonly buffer: GPUBuffer;
  readonly byteLength: number;
  readonly T: WgArray;

  reshape(...shape: number[] | [number[]]): WgArray;
  squeeze(axis?: number | null): WgArray;
  unsqueeze(axis: number): WgArray;
  transpose(axes?: number[] | null): WgArray;
  astype(dtype: WgDtype): WgArray;
  copy(): WgArray;
  slice(...specs: SliceSpec[]): WgArray;

  add(other: ArrayLikeInput): WgArray;
  sub(other: ArrayLikeInput): WgArray;
  mul(other: ArrayLikeInput): WgArray;
  div(other: ArrayLikeInput): WgArray;
  matmul(other: WgArray, opts?: { mode?: "exact" | "ozaki" }): WgArray;
  sum(axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  mean(axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;

  toArray(opts?: { raw?: boolean }): Promise<Float32Array | Float64Array | Uint16Array | Uint32Array | Int32Array>;
  toDecimals(digits?: number): Promise<string[]>;
  item(): Promise<number | [number, number]>;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface WgNpLinalg {
  cholesky(A: WgArray): Promise<WgArray>;
  solve(A: WgArray, b: WgArray, opts?: { refineIters?: number }): Promise<WgArray>;
  inv(A: WgArray, opts?: { refineIters?: number }): Promise<WgArray>;
  slogdet(A: WgArray): Promise<{ sign: number; logabsdet: number }>;
  det(A: WgArray): Promise<number>;
  qr(A: WgArray): Promise<{ Q: WgArray; R: WgArray }>;
  svd(A: WgArray, opts?: { rank?: number | null; sweeps?: number; powerIters?: number }): Promise<{ U: WgArray; S: WgArray; Vt: WgArray }>;
  eigh(A: WgArray, opts?: { k?: number | null; sweeps?: number; powerIters?: number; descending?: boolean }): Promise<{ eigenvalues: WgArray; eigenvectors: WgArray; W: WgArray; V: WgArray }>;
  eigvalsh(A: WgArray, opts?: { k?: number | null; sweeps?: number; powerIters?: number; descending?: boolean }): Promise<WgArray>;
  pinv(A: WgArray, opts?: { rcond?: number; rank?: number | null }): Promise<WgArray>;
  lstsq(A: WgArray, b: WgArray, opts?: { rcond?: number; rank?: number | null }): Promise<WgArray>;
  norm(x: WgArray, ord?: number | "fro" | null, axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  trace(A: WgArray, offset?: number): WgArray;
  matrixRank(A: WgArray, tol?: number | null): Promise<number>;
  matrix_rank(A: WgArray, tol?: number | null): Promise<number>;
  cond(A: WgArray): Promise<number>;
  multiDot(arrays: WgArray[]): WgArray;
  multi_dot(arrays: WgArray[]): WgArray;
}

export interface WgNpFft {
  fft(x: WgArray, opts?: { n?: number | null; scale?: number }): WgArray;
  ifft(x: WgArray, opts?: { n?: number | null; scale?: number }): WgArray;
  rfft(x: WgArray, opts?: { n?: number | null }): WgArray;
  irfft(x: WgArray, opts?: { n?: number | null }): WgArray;
  fft2(x: WgArray): WgArray;
  ifft2(x: WgArray): WgArray;
  rfft2(x: WgArray): WgArray;
  irfft2(x: WgArray, opts?: { s?: [number, number] | null }): WgArray;
  fftn(x: WgArray): WgArray;
  ifftn(x: WgArray): WgArray;
  fftfreq(n: number, d?: number): WgArray;
  rfftfreq(n: number, d?: number): WgArray;
  fftshift(x: WgArray): WgArray;
  ifftshift(x: WgArray): WgArray;
}

export interface WgNpRandom {
  seed(s: bigint | number): void;
  uniform(low?: number, high?: number, shape?: number | number[], opts?: { seed?: bigint | number | null; dtype?: "f32" | "df64" }): WgArray;
  rand(...dims: number[]): WgArray;
  normal(loc?: number, scale?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  randn(...dims: number[]): WgArray;
  poisson(lam?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  exponential(scale?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  gamma(shapeParam: number, scale?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  lognormal(mean?: number, sigma?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  bernoulli(p?: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  binomial(trials: number, p: number, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  integers(low: number, high?: number | null, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  randint(low: number, high?: number | null, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  categorical(probs: ArrayLikeInput, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
  choice(probs: ArrayLikeInput, shape?: number | number[], opts?: { seed?: bigint | number | null }): WgArray;
}

export interface WgNpRuntime {
  wg: WgNumRuntime;
  device: GPUDevice;
  WgArray: typeof WgArray;
  tidy<T>(fn: () => T): T;
  keep<T>(arr: T): T;
  submit(): Promise<void>;
  flush(): Promise<void>;
  memory(): WgMemoryInfo;
  clearPool(): void;
  dispose(): void;

  array(data: ArrayLikeInput, shape?: number[] | WgDtype | null, opts?: { dtype?: WgDtype; shape?: number[] }): WgArray;
  asarray(data: ArrayLikeInput, shape?: number[] | WgDtype | null, opts?: { dtype?: WgDtype; shape?: number[] }): WgArray;
  zeros(shape: number | number[], opts?: { dtype?: WgDtype }): WgArray;
  ones(shape: number | number[], opts?: { dtype?: WgDtype }): WgArray;
  full(shape: number | number[], fillValue: number, opts?: { dtype?: WgDtype }): WgArray;
  zerosLike(a: WgArray, opts?: { dtype?: WgDtype }): WgArray;
  zeros_like(a: WgArray, opts?: { dtype?: WgDtype }): WgArray;
  onesLike(a: WgArray, opts?: { dtype?: WgDtype }): WgArray;
  ones_like(a: WgArray, opts?: { dtype?: WgDtype }): WgArray;
  fullLike(a: WgArray, fillValue: number, opts?: { dtype?: WgDtype }): WgArray;
  full_like(a: WgArray, fillValue: number, opts?: { dtype?: WgDtype }): WgArray;
  arange(start: number, stop?: number | null, step?: number, opts?: { dtype?: WgDtype }): WgArray;
  linspace(start: number, stop: number, num?: number, opts?: { endpoint?: boolean; dtype?: WgDtype }): WgArray;
  eye(N: number, M?: number, k?: number, opts?: { dtype?: WgDtype }): WgArray;
  diag(v: ArrayLikeInput, k?: number): WgArray;
  tril(a: WgArray, k?: number): WgArray;
  triu(a: WgArray, k?: number): WgArray;
  copy(a: WgArray): WgArray;
  astype(a: WgArray, dtype: WgDtype): WgArray;

  reshape(a: WgArray, ...shape: number[] | [number[]]): WgArray;
  squeeze(a: WgArray, axis?: number | null): WgArray;
  unsqueeze(a: WgArray, axis: number): WgArray;
  expandDims(a: WgArray, axis: number): WgArray;
  expand_dims(a: WgArray, axis: number): WgArray;
  transpose(a: WgArray, axes?: number[] | null): WgArray;
  moveaxis(a: WgArray, source: number, destination: number): WgArray;
  moveAxis(a: WgArray, source: number, destination: number): WgArray;
  slice(a: WgArray, ...specs: SliceSpec[]): WgArray;
  concatenate(arrays: WgArray[], axis?: number): WgArray;
  stack(arrays: WgArray[], axis?: number): WgArray;
  vstack(arrays: WgArray[]): WgArray;
  hstack(arrays: WgArray[]): WgArray;
  take(a: WgArray, indices: ArrayLikeInput): WgArray;
  where(cond: ArrayLikeInput, x: ArrayLikeInput, y: ArrayLikeInput): WgArray;

  neg(x: ArrayLikeInput): WgArray;
  negative(x: ArrayLikeInput): WgArray;
  abs(x: ArrayLikeInput): WgArray;
  absolute(x: ArrayLikeInput): WgArray;
  sqrt(x: ArrayLikeInput): WgArray;
  rsqrt(x: ArrayLikeInput): WgArray;
  square(x: ArrayLikeInput): WgArray;
  reciprocal(x: ArrayLikeInput): WgArray;
  exp(x: ArrayLikeInput): WgArray;
  exp2(x: ArrayLikeInput): WgArray;
  expm1(x: ArrayLikeInput): WgArray;
  log(x: ArrayLikeInput): WgArray;
  log2(x: ArrayLikeInput): WgArray;
  log10(x: ArrayLikeInput): WgArray;
  log1p(x: ArrayLikeInput): WgArray;
  floor(x: ArrayLikeInput): WgArray;
  ceil(x: ArrayLikeInput): WgArray;
  round(x: ArrayLikeInput): WgArray;
  trunc(x: ArrayLikeInput): WgArray;
  sign(x: ArrayLikeInput): WgArray;
  clip(x: ArrayLikeInput, lo: number, hi: number): WgArray;
  sinh(x: ArrayLikeInput): WgArray;
  cosh(x: ArrayLikeInput): WgArray;
  tanh(x: ArrayLikeInput): WgArray;
  asinh(x: ArrayLikeInput): WgArray;
  arcsinh(x: ArrayLikeInput): WgArray;
  acosh(x: ArrayLikeInput): WgArray;
  arccosh(x: ArrayLikeInput): WgArray;
  atanh(x: ArrayLikeInput): WgArray;
  arctanh(x: ArrayLikeInput): WgArray;
  sin(x: ArrayLikeInput): WgArray;
  cos(x: ArrayLikeInput): WgArray;
  tan(x: ArrayLikeInput): WgArray;
  sincos(x: ArrayLikeInput): { sin: WgArray; cos: WgArray } | WgArray;
  asin(x: ArrayLikeInput): WgArray;
  arcsin(x: ArrayLikeInput): WgArray;
  acos(x: ArrayLikeInput): WgArray;
  arccos(x: ArrayLikeInput): WgArray;
  atan(x: ArrayLikeInput): WgArray;
  arctan(x: ArrayLikeInput): WgArray;
  atan2(y: ArrayLikeInput, x: ArrayLikeInput): WgArray;
  arctan2(y: ArrayLikeInput, x: ArrayLikeInput): WgArray;
  real(z: WgArray): WgArray;
  imag(z: WgArray): WgArray;
  conj(z: WgArray): WgArray;

  add(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  sub(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  subtract(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  mul(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  multiply(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  div(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  divide(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  pow(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  power(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  mod(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  fmod(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  maximum(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  minimum(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  equal(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  notEqual(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  not_equal(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  less(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  lessEqual(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  less_equal(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  greater(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  greaterEqual(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;
  greater_equal(a: ArrayLikeInput, b: ArrayLikeInput): WgArray;

  sum(a: WgArray, axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  mean(a: WgArray, axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  var(a: WgArray, axis?: number | number[] | null, opts?: { ddof?: number; keepdims?: boolean }): WgArray;
  variance(a: WgArray, axis?: number | number[] | null, opts?: { ddof?: number; keepdims?: boolean }): WgArray;
  std(a: WgArray, axis?: number | number[] | null, opts?: { ddof?: number; keepdims?: boolean }): WgArray;
  min(a: WgArray, axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  max(a: WgArray, axis?: number | number[] | null, opts?: { keepdims?: boolean }): WgArray;
  argmax(a: WgArray, axis?: number | null): WgArray;
  argMax(a: WgArray, axis?: number | null): WgArray;
  argmin(a: WgArray, axis?: number | null): WgArray;
  argMin(a: WgArray, axis?: number | null): WgArray;
  cumsum(a: WgArray, axis?: number | null): WgArray;
  cumSum(a: WgArray, axis?: number | null): WgArray;
  cumprod(a: WgArray, axis?: number | null): WgArray;
  cumProd(a: WgArray, axis?: number | null): WgArray;
  sort(a: WgArray): WgArray;
  argsort(a: WgArray): WgArray;
  argSort(a: WgArray): WgArray;
  unique(a: WgArray): Promise<WgArray>;

  matmul(A: WgArray, B: WgArray, opts?: { mode?: "exact" | "ozaki" }): WgArray;
  dot(a: WgArray, b: WgArray): WgArray;
  outer(a: WgArray, b: WgArray): WgArray;
  einsum(expr: string, A: WgArray, B: WgArray, opts?: { alpha?: number; beta?: number }): WgArray;
  trace(A: WgArray, offset?: number): WgArray;

  linalg: WgNpLinalg;
  fft: WgNpFft;
  random: WgNpRandom;
}

export declare function createNp(
  deviceOrWg?: GPUDevice | WgNumRuntime | null,
  opts?: { shaderBaseUrl?: string; loadShaderText?: (path: string) => Promise<string>; seed?: bigint | number; adapter?: GPUAdapter; adapterInfo?: GPUAdapterInfo }
): Promise<WgNpRuntime>;
