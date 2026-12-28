export interface SeededRng {
  readonly seed: number;
  u32(): number;
  f64(): number;
  int(min: number, max: number): number;
  bool(pTrue?: number): boolean;
  pick<T>(arr: readonly T[]): T;
}

export interface Generator<T> {
  sample(rng: SeededRng): T;
  shrink(value: T): Iterable<T>;
}

export function createRng(seed?: number): SeededRng;

export const gen: {
  constant<T>(value: T): Generator<T>;
  bool(pTrue?: number): Generator<boolean>;
  int(min: number, max: number): Generator<number>;
  oneOf<T>(values: readonly T[]): Generator<T>;
  f32(opts?: { min?: number; max?: number; edgeRate?: number; edges?: readonly number[] | null }): Generator<number>;
  extremeF32(): Generator<number>;
  array<T>(elemGen: Generator<T>, opts?: { minLen?: number; maxLen?: number }): Generator<T[]>;
  f32Array(opts?: { minLen?: number; maxLen?: number; elem?: Generator<number> | null }): Generator<Float32Array>;
  permutation(rank: number): Generator<number[]>;
  record<S extends Record<string, Generator<any>>>(spec: S): Generator<{ [K in keyof S]: S[K] extends Generator<infer V> ? V : never }>;
  tuple<T extends Generator<any>[]>(...gens: T): Generator<{ [K in keyof T]: T[K] extends Generator<infer V> ? V : never }>;
  chain<A, B>(baseGen: Generator<A>, fn: (a: A) => Generator<B>): Generator<B>;
};

export interface PropertyOutcome {
  pass: boolean;
  reason?: string;
  metric?: string;
}

export interface PropertyReport<T = unknown> {
  name: string;
  pass: boolean;
  seed: number;
  trialsRun: number;
  trialsTarget: number;
  failedAtTrial?: number;
  shrinkSteps: number;
  reason?: string;
  metric?: string;
  originalInput?: unknown;
  shrunkInput?: unknown;
  rawShrunkInput?: T;
  ms: number;
}

export function summarizeValue(val: unknown, maxElems?: number): unknown;

export function checkProperty<T>(opts: {
  name: string;
  gen: Generator<T>;
  prop: (value: T) => boolean | PropertyOutcome | void | Promise<boolean | PropertyOutcome | void>;
  trials?: number;
  seed?: number;
  maxShrinks?: number;
  onProgress?: ((trialIdx: number, totalTrials: number) => void) | null;
}): Promise<PropertyReport<T>>;

export function assertProperty<T>(opts: {
  name: string;
  gen: Generator<T>;
  prop: (value: T) => boolean | PropertyOutcome | void | Promise<boolean | PropertyOutcome | void>;
  trials?: number;
  seed?: number;
  maxShrinks?: number;
}): Promise<PropertyReport<T>>;
