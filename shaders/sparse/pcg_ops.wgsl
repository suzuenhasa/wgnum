// ============================================================================
// wgSPARSE Tier 1 — Fused Jacobi-PCG Sparse Linear Solver Kernels (with df64 Dots!)
// ============================================================================
// Solves symmetric positive-definite sparse systems A * x = b completely in VRAM
// using Preconditioned Conjugate Gradient (PCG) with:
//   - Jacobi diagonal preconditioner M^{-1} = diag(A)^{-1}
//   - Exact df64 (vec2<f32>) GPU inner-product reductions (zero FP32 Krylov drift!)
//   - On-GPU scalar alpha/beta step computation (ZERO CPU readbacks per iteration!)
// ============================================================================

struct PcgParams {
    n: u32,
    wg_count: u32,
    df_zero: f32,
    use_fma: u32, // 1 = hardware FMA twoProd, 0 = portable Veltkamp-Dekker fallback
}

// Persistent GPU scalar state for zero-CPU-sync PCG iterations:
//   state[0] = rz_curr (df64)
//   state[1] = rz_prev (df64)
//   state[2] = pAp     (df64)
//   state[3] = r_norm2 (df64)  // ||r||^2 for convergence monitoring
//   state[4] = alpha   (f32, 0)
//   state[5] = beta    (f32, 0)
@group(0) @binding(0) var<uniform> params: PcgParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> z: array<f32>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;
@group(0) @binding(5) var<storage, read> Ap: array<f32>;
@group(0) @binding(6) var<storage, read> inv_diag: array<f32>;
@group(0) @binding(7) var<storage, read_write> partials: array<vec4<f32>>; // per-WG (df64_a, df64_b)
@group(0) @binding(8) var<storage, read_write> state: array<vec2<f32>>;    // 6 scalar slots

var<workgroup> s_a: array<vec2<f32>, 256>;
var<workgroup> s_b: array<vec2<f32>, 256>;
var<private> _zm_pcg: u32 = 0u;

fn keep_pcg(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ _zm_pcg);
}

fn df_add_pcg(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = keep_pcg(a.x + b.x);
    let v = keep_pcg(s - a.x);
    let e = keep_pcg(a.x - keep_pcg(s - v)) + keep_pcg(b.x - v);
    let lo = keep_pcg(a.y + b.y) + e;
    let hi = keep_pcg(s + lo);
    return vec2<f32>(hi, keep_pcg(lo - keep_pcg(hi - s)));
}

fn df_fma_pcg_fast(a: f32, b: f32, acc: vec2<f32>) -> vec2<f32> {
    let pr = keep_pcg(a * b);
    let pe = fma(a, b, -pr);
    let s = keep_pcg(acc.x + pr);
    let v = keep_pcg(s - acc.x);
    let e = keep_pcg(acc.x - keep_pcg(s - v)) + keep_pcg(pr - v);
    let lo = keep_pcg(acc.y + pe) + e;
    let hi = keep_pcg(s + lo);
    return vec2<f32>(hi, keep_pcg(lo - keep_pcg(hi - s)));
}

fn df_fma_pcg_dekker(a: f32, b: f32, acc: vec2<f32>) -> vec2<f32> {
    let pr = keep_pcg(a * b);
    let ca = keep_pcg(4097.0 * a);
    let a_hi = keep_pcg(ca - keep_pcg(ca - a));
    let a_lo = keep_pcg(a - a_hi);
    let cb = keep_pcg(4097.0 * b);
    let b_hi = keep_pcg(cb - keep_pcg(cb - b));
    let b_lo = keep_pcg(b - b_hi);
    let pe = keep_pcg(keep_pcg(keep_pcg(a_hi * b_hi - pr) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    let s = keep_pcg(acc.x + pr);
    let v = keep_pcg(s - acc.x);
    let e = keep_pcg(acc.x - keep_pcg(s - v)) + keep_pcg(pr - v);
    let lo = keep_pcg(acc.y + pe) + e;
    let hi = keep_pcg(s + lo);
    return vec2<f32>(hi, keep_pcg(lo - keep_pcg(hi - s)));
}

// Step A: Init PCG: z = inv_diag * r, p = z, partials = (r.z, r.r) in exact df64!
@compute @workgroup_size(256)
fn pcg_init(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);

    var i = wg_id.x * 256u + lid.x;
    if (params.use_fma != 0u) {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            let zi = ri * inv_diag[i];
            z[i] = zi;
            p[i] = zi;
            rz = df_fma_pcg_fast(ri, zi, rz);
            rr = df_fma_pcg_fast(ri, ri, rr);
            i = i + stride;
        }
    } else {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            let zi = ri * inv_diag[i];
            z[i] = zi;
            p[i] = zi;
            rz = df_fma_pcg_dekker(ri, zi, rz);
            rr = df_fma_pcg_dekker(ri, ri, rr);
            i = i + stride;
        }
    }
    s_a[lid.x] = rz;
    s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_init(@builtin(local_invocation_id) lid: vec3<u32>) {
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let cnt = params.wg_count;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        rz = df_add_pcg(rz, vec2<f32>(pv.x, pv.y));
        rr = df_add_pcg(rr, vec2<f32>(pv.z, pv.w));
        i = i + 256u;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        state[0] = s_a[0]; // rz_curr
        state[1] = s_a[0]; // rz_prev
        state[3] = s_b[0]; // r_norm2
    }
}

// Step B (after SpMV computes Ap = A * p): compute p.Ap in df64 -> alpha = rz / pAp!
@compute @workgroup_size(256)
fn pcg_dot_pap(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let stride = num_wg.x * 256u;
    var pap = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    if (params.use_fma != 0u) {
        loop {
            if (i >= n) { break; }
            pap = df_fma_pcg_fast(p[i], Ap[i], pap);
            i = i + stride;
        }
    } else {
        loop {
            if (i >= n) { break; }
            pap = df_fma_pcg_dekker(p[i], Ap[i], pap);
            i = i + stride;
        }
    }
    s_a[lid.x] = pap;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_pap(@builtin(local_invocation_id) lid: vec3<u32>) {
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let cnt = params.wg_count;
    var pap = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        pap = df_add_pcg(pap, vec2<f32>(pv.x, pv.y));
        i = i + 256u;
    }
    s_a[lid.x] = pap;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let pap_val = s_a[0].x + s_a[0].y;
        let rz_val = state[0].x + state[0].y;
        state[2] = s_a[0];
        state[1] = state[0]; // save rz_prev = rz_curr
        var alpha = 0.0;
        if (abs(pap_val) > 1e-30 && abs(rz_val) > 1e-35) {
            let cand = rz_val / pap_val;
            if (abs(cand) < 1e12) { alpha = cand; }
        }
        state[4] = vec2<f32>(alpha, 0.0);
    }
}

// Step C: Fused update x += alpha*p, r -= alpha*Ap, z = inv_diag*r, AND reduce new (r.z, r.r)!
@compute @workgroup_size(256)
fn pcg_update_xr_dot(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let stride = num_wg.x * 256u;
    let alpha = state[4].x;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);

    var i = wg_id.x * 256u + lid.x;
    if (params.use_fma != 0u) {
        loop {
            if (i >= n) { break; }
            let pi = p[i];
            x[i] = fma(alpha, pi, x[i]);
            let ri = fma(-alpha, Ap[i], r[i]);
            r[i] = ri;
            let zi = ri * inv_diag[i];
            z[i] = zi;
            rz = df_fma_pcg_fast(ri, zi, rz);
            rr = df_fma_pcg_fast(ri, ri, rr);
            i = i + stride;
        }
    } else {
        loop {
            if (i >= n) { break; }
            let pi = p[i];
            x[i] = fma(alpha, pi, x[i]);
            let ri = fma(-alpha, Ap[i], r[i]);
            r[i] = ri;
            let zi = ri * inv_diag[i];
            z[i] = zi;
            rz = df_fma_pcg_dekker(ri, zi, rz);
            rr = df_fma_pcg_dekker(ri, ri, rr);
            i = i + stride;
        }
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_rz_beta(@builtin(local_invocation_id) lid: vec3<u32>) {
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let cnt = params.wg_count;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        rz = df_add_pcg(rz, vec2<f32>(pv.x, pv.y));
        rr = df_add_pcg(rr, vec2<f32>(pv.z, pv.w));
        i = i + 256u;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let rz_new = s_a[0].x + s_a[0].y;
        let rz_old = state[1].x + state[1].y;
        state[0] = s_a[0];
        state[3] = s_b[0];
        var beta = 0.0;
        if (abs(rz_old) > 1e-30 && abs(rz_new) > 1e-35) {
            let cand = rz_new / rz_old;
            if (abs(cand) < 1e12) { beta = cand; }
        }
        state[5] = vec2<f32>(beta, 0.0);
    }
}

// Step D: Update search direction p = z + beta * p
@compute @workgroup_size(256)
fn pcg_update_p(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    let stride = num_wg.x * 256u;
    let beta = state[5].x;
    var i = gid.x;
    loop {
        if (i >= n) { break; }
        p[i] = fma(beta, p[i], z[i]);
        i = i + stride;
    }
}

// Generic-Preconditioner Hooks (for IC(0)-PCG, AMG-PCG, Block-Jacobi-PCG!):
// Step C1: Update x += alpha*p, r -= alpha*Ap (preconditioner then solves M z = r externally!)
@compute @workgroup_size(256)
fn pcg_update_xr_only(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    let stride = num_wg.x * 256u;
    let alpha = state[4].x;
    var i = gid.x;
    loop {
        if (i >= n) { break; }
        x[i] = fma(alpha, p[i], x[i]);
        r[i] = fma(-alpha, Ap[i], r[i]);
        i = i + stride;
    }
}

// Step C2: After external preconditioner computes z = M^{-1} r, reduce (r.z, r.r) in exact df64!
@compute @workgroup_size(256)
fn pcg_dot_rz_rr_only(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    if (params.use_fma != 0u) {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            rz = df_fma_pcg_fast(ri, z[i], rz);
            rr = df_fma_pcg_fast(ri, ri, rr);
            i = i + stride;
        }
    } else {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            rz = df_fma_pcg_dekker(ri, z[i], rz);
            rr = df_fma_pcg_dekker(ri, ri, rr);
            i = i + stride;
        }
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}

// Init hook for external preconditioner: p = z (after z = M^{-1} r) + reduce (r.z, r.r)
@compute @workgroup_size(256)
fn pcg_init_from_z(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    _zm_pcg = bitcast<u32>(params.df_zero) & 0x7fffffffu;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    if (params.use_fma != 0u) {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            let zi = z[i];
            p[i] = zi;
            rz = df_fma_pcg_fast(ri, zi, rz);
            rr = df_fma_pcg_fast(ri, ri, rr);
            i = i + stride;
        }
    } else {
        loop {
            if (i >= n) { break; }
            let ri = r[i];
            let zi = z[i];
            p[i] = zi;
            rz = df_fma_pcg_dekker(ri, zi, rz);
            rr = df_fma_pcg_dekker(ri, ri, rr);
            i = i + stride;
        }
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s]);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s]);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}
