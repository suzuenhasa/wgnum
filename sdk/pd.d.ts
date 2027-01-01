import type { WgArray, WgNumNp } from "./np.js";
import type { createWgNum } from "./index.js";

export type PdDtype = "f32" | "f64" | "u32" | "i32" | "string";
export type GroupByAggOp = "sum" | "mean" | "min" | "max" | "count" | "var" | "std";

export declare class Series {
  readonly name: string | null;
  readonly dict: string[] | null;
  readonly disposed: boolean;
  readonly array: WgArray;
  readonly buffer: GPUBuffer;
  readonly length: number;
  readonly size: number;
  readonly dtype: PdDtype;
  readonly rawDtype: "f32" | "f64" | "u32" | "i32";
  readonly isString: boolean;

  clone(newName?: string | null): Series;
  copy(newName?: string | null): Series;
  astype(dtype: "f32" | "f64" | "u32" | "i32"): Series;

  add(other: Series | number): Series;
  sub(other: Series | number): Series;
  mul(other: Series | number): Series;
  div(other: Series | number): Series;
  abs(): Series;
  sqrt(): Series;
  log(): Series;
  exp(): Series;
  clip(lo: number, hi: number): Series;
  fillna(value?: number): Series;
  fill_na(value?: number): Series;

  eq(other: Series | number | string | null): Series;
  ne(other: Series | number | string | null): Series;
  lt(other: Series | number): Series;
  le(other: Series | number): Series;
  gt(other: Series | number): Series;
  ge(other: Series | number): Series;
  isna(): Series;
  notna(): Series;

  and(other: Series): Series;
  or(other: Series): Series;
  xor(other: Series): Series;
  not(): Series;

  rolling(window: number, opts?: { minPeriods?: number }): {
    sum(): Series;
    mean(): Series;
    min(): Series;
    max(): Series;
    std(): Series;
  };

  sum(): Promise<number>;
  mean(): Promise<number>;
  min(): Promise<number>;
  max(): Promise<number>;
  var(ddof?: number): Promise<number>;
  std(ddof?: number): Promise<number>;
  count(): Promise<number>;
  unique(): Promise<Array<number | string | null>>;
  valueCounts(): Promise<DataFrame>;
  value_counts(): Promise<DataFrame>;
  toArray(): Promise<Float32Array | Float64Array | Uint32Array | Int32Array | Array<string | null>>;
  head(n?: number): Promise<Array<number | string | null>>;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface GroupByHandle {
  agg(spec: Record<string, GroupByAggOp | GroupByAggOp[]>): Promise<DataFrame>;
  sum(): Promise<DataFrame>;
  mean(): Promise<DataFrame>;
  min(): Promise<DataFrame>;
  max(): Promise<DataFrame>;
  var(): Promise<DataFrame>;
  std(): Promise<DataFrame>;
  count(): Promise<DataFrame>;
}

export declare class DataFrame {
  readonly disposed: boolean;
  readonly columns: string[];
  readonly ncols: number;
  readonly nrows: number;
  readonly shape: [number, number];
  readonly dtypes: Record<string, PdDtype>;

  col(name: string): Series;
  select(cols: string[]): DataFrame;
  drop(cols: string | string[]): DataFrame;
  rename(mapping: Record<string, string>): DataFrame;
  assign(updates: Record<string, Series | WgArray | ArrayLike<number | string | null> | ((df: DataFrame) => Series | WgArray | ArrayLike<number | string | null>)>): DataFrame;
  copy(): DataFrame;

  filter(maskOrFn: Series | ((df: DataFrame) => Series)): Promise<DataFrame>;
  where(maskOrFn: Series | ((df: DataFrame) => Series)): Promise<DataFrame>;
  dropna(subset?: string[] | null): Promise<DataFrame>;
  drop_na(subset?: string[] | null): Promise<DataFrame>;
  fillna(valueOrMap?: number | Record<string, number>): DataFrame;
  fill_na(valueOrMap?: number | Record<string, number>): DataFrame;

  sortValues(by: string, opts?: { ascending?: boolean }): Promise<DataFrame>;
  sort_values(by: string, opts?: { ascending?: boolean }): Promise<DataFrame>;
  groupby(by: string): GroupByHandle;
  group_by(by: string): GroupByHandle;
  merge(right: DataFrame, opts: {
    on?: string; leftOn?: string; rightOn?: string;
    how?: "inner" | "left"; suffixes?: [string, string];
  }): Promise<DataFrame>;
  join(right: DataFrame, opts: {
    on?: string; leftOn?: string; rightOn?: string;
    how?: "inner" | "left"; suffixes?: [string, string];
  }): Promise<DataFrame>;

  toMatrix(cols?: string[] | null): WgArray;
  to_matrix(cols?: string[] | null): WgArray;
  corr(cols?: string[] | null): Promise<DataFrame>;
  describe(cols?: string[] | null): Promise<DataFrame>;
  toRecords(opts?: { limit?: number; offset?: number }): Promise<Array<Record<string, number | string | null>>>;
  to_records(opts?: { limit?: number; offset?: number }): Promise<Array<Record<string, number | string | null>>>;
  head(n?: number): Promise<Array<Record<string, number | string | null>>>;
  tail(n?: number): Promise<Array<Record<string, number | string | null>>>;
  dispose(): void;
  [Symbol.dispose](): void;
}

export interface WgNumPd {
  np: WgNumNp;
  wg: ReturnType<typeof createWgNum>;
  device: GPUDevice;
  Series(values: Series | WgArray | ArrayLike<number | string | null>, opts?: { name?: string; dtype?: PdDtype; dict?: string[] }): Series;
  DataFrame(columns: Record<string, Series | WgArray | ArrayLike<number | string | null>> | Array<Record<string, number | string | null>>, opts?: { dtypes?: Record<string, PdDtype> }): DataFrame;
  fromRecords(records: Array<Record<string, number | string | null>>, opts?: { columns?: string[]; dtypes?: Record<string, PdDtype> }): DataFrame;
  from_records: WgNumPd["fromRecords"];
  readCsv(csvText: string, opts?: { delimiter?: string; header?: boolean; columns?: string[]; dtypes?: Record<string, PdDtype> }): DataFrame;
  read_csv: WgNumPd["readCsv"];
  concat(dfs: DataFrame[]): DataFrame;
  merge(left: DataFrame, right: DataFrame, opts: Parameters<DataFrame["merge"]>[1]): Promise<DataFrame>;
  tidy<T>(fn: () => T): T;
  keep<T extends DataFrame | Series>(obj: T): T;
  flush(): Promise<void>;
  clearPool(): void;
  memory(): { numArrays: number; numBuffers: number; numBytes: number; pooledBuffers: number; pooledBytes: number; pendingOps: number; numDataFrames: number; numSeries: number };
  dispose(): void;
}

export declare function createPd(
  npOrDevice?: WgNumNp | GPUDevice | ReturnType<typeof createWgNum> | null,
  opts?: { shaderBaseUrl?: string; loadShaderText?: (relPath: string) => Promise<string>; maxPoolBytes?: number },
): Promise<WgNumPd>;
