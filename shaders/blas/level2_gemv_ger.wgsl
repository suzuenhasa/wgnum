// ============================================================================
// wgBLAS — Level-1 & Level-2 Primitives (GEMV N/T, GER, SCAL, df64 NRM2/ASUM, IAMAX)
// NVIDIA cuBLAS `Sgemv`, `Sger`, `Sscal`, `Snrm2`, `Sasum`, `Isamax` Parity!
//
// Strictly <= 4 KB workgroup storage (100% baseline 16 KiB WebGPU compatible)
// and supports arbitrary unaligned M, N, ldA, and vector lengths!
//
// Entry points:
//   - gemv_n          : y = alpha * A * x + beta * y       (A: M x N row-major)
//   - gemv_t          : y = alpha * A^T * x + beta * y     (A: M x N row-major)
//   - ger             : A = alpha * x * y^T + A            (A: M x N row-major)
//   - scal            : x = alpha * x                      (arbitrary length M)
//   - nrm2_asum_pass1 : mode=0 -> df64 sum(x^2), mode=1 -> df64 sum(|x|) (FMA/Dekker!)
//   - iamax_pass1     : per-WG argmax |x[i]| with deterministic smallest-index tie-break
// ============================================================================

struct Blas2Params {
    M: u32,       // rows of A (or vector length n for Level-1 ops)
    N: u32,       // cols of A
    ldA: u32,     // leading dimension of A (>= N)
    mode: u32,    // nrm2_asum: 0 = sum(x^2), 1 = sum(|x|)
    alpha: f32,
    beta: f32,
    df_zero: f32, // runtime 0.0 anti-reassociation guard
    use_fma: u32, // 1 = hardware FMA twoProd, 0 = portable Veltkamp-Dekker fallback
}

@group(0) @binding(0) var<uniform> p: Blas2Params;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;        // M x ldA (read-only in gemv, rw in ger)
@group(0) @binding(2) var<storage, read_write> X: array<f32>;        // vector x (rw for scal)
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;        // vector y (or partials_df64 / max_vals)
@group(0) @binding(4) var<storage, read_write> out_df: array<vec2<f32>>; // df64 partials (nrm2_asum)
@group(0) @binding(5) var<storage, read_write> out_idx: array<u32>;      // argmax indices (iamax)

var<workgroup> sm_f: array<f32, 256>;
var<workgroup> sm_u: array<u32, 256>;
var<workgroup> sm_df: array<vec2<f32>, 256>;
var<private> _zm_l2: u32 = 0u;

fn keep_l2(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ _zm_l2);
}

fn df_add_l2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = keep_l2(a.x + b.x);
    let v = keep_l2(s - a.x);
    let e = keep_l2(a.x - keep_l2(s - v)) + keep_l2(b.x - v);
    let lo = keep_l2(a.y + b.y) + e;
    let hi = keep_l2(s + lo);
    return vec2<f32>(hi, keep_l2(lo - keep_l2(hi - s)));
}

fn df_fma_l2_fast(a: f32, b: f32, acc: vec2<f32>) -> vec2<f32> {
    let pr = keep_l2(a * b);
    let pe = fma(a, b, -pr);
    let s = keep_l2(acc.x + pr);
    let v = keep_l2(s - acc.x);
    let e = keep_l2(acc.x - keep_l2(s - v)) + keep_l2(pr - v);
    let lo = keep_l2(acc.y + pe) + e;
    let hi = keep_l2(s + lo);
    return vec2<f32>(hi, keep_l2(lo - keep_l2(hi - s)));
}

fn df_fma_l2_dekker(a: f32, b: f32, acc: vec2<f32>) -> vec2<f32> {
    let pr = keep_l2(a * b);
    let ca = keep_l2(4097.0 * a);
    let a_hi = keep_l2(ca - keep_l2(ca - a));
    let a_lo = keep_l2(a - a_hi);
    let cb = keep_l2(4097.0 * b);
    let b_hi = keep_l2(cb - keep_l2(cb - b));
    let b_lo = keep_l2(b - b_hi);
    let pe = keep_l2(keep_l2(keep_l2(a_hi * b_hi - pr) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    let s = keep_l2(acc.x + pr);
    let v = keep_l2(s - acc.x);
    let e = keep_l2(acc.x - keep_l2(s - v)) + keep_l2(pr - v);
    let lo = keep_l2(acc.y + pe) + e;
    let hi = keep_l2(s + lo);
    return vec2<f32>(hi, keep_l2(lo - keep_l2(hi - s)));
}

// 1. GEMV No-Trans: y[M] = alpha * A[M x N] * x[N] + beta * y[M]
//    Dispatch: ceil(M / 8) workgroups, workgroup_size(32, 8) -> 1 coalesced warp per row!
@compute @workgroup_size(32, 8)
fn gemv_n(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let lane = lid.x;
    let r_loc = lid.y;
    let row = wgid.x * 8u + r_loc;
    let tid = r_loc * 32u + lane;

    var acc = 0.0;
    if (row < p.M) {
        let base = row * p.ldA;
        var c = lane;
        loop {
            if (c >= p.N) { break; }
            acc = fma(A[base + c], X[c], acc);
            c = c + 32u;
        }
    }
    sm_f[tid] = acc;
    workgroupBarrier();

    if (lane < 16u) { sm_f[tid] = sm_f[tid] + sm_f[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sm_f[tid] = sm_f[tid] + sm_f[tid + 2u]; }
    workgroupBarrier();

    if (lane == 0u && row < p.M) {
        let sum = sm_f[tid] + sm_f[tid + 1u];
        if (p.beta == 0.0) {
            Y[row] = p.alpha * sum;
        } else {
            Y[row] = fma(p.alpha, sum, p.beta * Y[row]);
        }
    }
}

// 2. GEMV Transposed: y[N] = alpha * A[M x N]^T * x[M] + beta * y[N]
//    Dispatch: ceil(N / 256) workgroups, workgroup_size(256) -> 100% coalesced across cols of A!
@compute @workgroup_size(256)
fn gemv_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= p.N) { return; }
    let ldA = p.ldA;
    var acc = 0.0;
    for (var r = 0u; r < p.M; r = r + 1u) {
        acc = fma(A[r * ldA + col], X[r], acc);
    }
    if (p.beta == 0.0) {
        Y[col] = p.alpha * acc;
    } else {
        Y[col] = fma(p.alpha, acc, p.beta * Y[col]);
    }
}

// 3. GER Rank-1 Update: A[M x N] = alpha * x[M] * y[N]^T + A[M x N]
//    Dispatch: (ceil(N / 16), ceil(M / 16), 1), workgroup_size(16, 16)
@compute @workgroup_size(16, 16)
fn ger(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= p.M || col >= p.N) { return; }
    let idx = row * p.ldA + col;
    A[idx] = fma(p.alpha * X[row], Y[col], A[idx]);
}

// 4. SCAL: x[i] = alpha * x[i] (arbitrary length p.M)
//    Dispatch: min(32768, ceil(M / 256)), workgroup_size(256)
@compute @workgroup_size(256)
fn scal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let stride = num_wg.x * 256u;
    var i = gid.x;
    loop {
        if (i >= p.M) { break; }
        X[i] = p.alpha * X[i];
        i = i + stride;
    }
}

// 5. NRM2 / ASUM Pass 1 (df64-accumulated, FMA/Dekker portable!)
//    mode == 0: out_df[wg] = sum(x_i^2)  (caller sums partials & takes sqrt)
//    mode == 1: out_df[wg] = sum(|x_i|)  (caller sums partials)
@compute @workgroup_size(256)
fn nrm2_asum_pass1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = p.M;
    let stride = num_wg.x * 256u;
    _zm_l2 = bitcast<u32>(p.df_zero) & 0x7fffffffu;
    var acc = vec2<f32>(0.0, 0.0);

    var i = wgid.x * 256u + lid.x;
    if (p.mode == 0u) {
        if (p.use_fma != 0u) {
            loop {
                if (i >= n) { break; }
                let v = X[i];
                acc = df_fma_l2_fast(v, v, acc);
                i = i + stride;
            }
        } else {
            loop {
                if (i >= n) { break; }
                let v = X[i];
                acc = df_fma_l2_dekker(v, v, acc);
                i = i + stride;
            }
        }
    } else {
        loop {
            if (i >= n) { break; }
            let v = X[i];
            acc = df_add_l2(acc, vec2<f32>(abs(v), 0.0));
            i = i + stride;
        }
    }

    sm_df[lid.x] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            sm_df[lid.x] = df_add_l2(sm_df[lid.x], sm_df[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        out_df[wgid.x] = sm_df[0];
    }
}

// 6. IAMAX Pass 1: per-workgroup (max_abs_val -> Y[wg], min_idx -> out_idx[wg])
//    Deterministic tie-breaking: smallest index wins when |x[i]| == |x[j]|!
@compute @workgroup_size(256)
fn iamax_pass1(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = p.M;
    let stride = num_wg.x * 256u;
    var best_v: f32 = -1.0;
    var best_i: u32 = 0xFFFFFFFFu;

    var i = wgid.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let av = abs(X[i]);
        if (av > best_v || (av == best_v && i < best_i)) {
            best_v = av;
            best_i = i;
        }
        i = i + stride;
    }

    sm_f[lid.x] = best_v;
    sm_u[lid.x] = best_i;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let rv = sm_f[lid.x + s];
            let ri = sm_u[lid.x + s];
            let lv = sm_f[lid.x];
            let li = sm_u[lid.x];
            if (rv > lv || (rv == lv && ri < li)) {
                sm_f[lid.x] = rv;
                sm_u[lid.x] = ri;
            }
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        Y[wgid.x] = sm_f[0];
        out_idx[wgid.x] = sm_u[0];
    }
}
