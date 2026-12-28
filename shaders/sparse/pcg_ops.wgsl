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

fn keep_pcg(x: f32, z0: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ (bitcast<u32>(z0) & 0x7fffffffu));
}

fn df_add_pcg(a: vec2<f32>, b: vec2<f32>, z0: f32) -> vec2<f32> {
    let s = keep_pcg(a.x + b.x, z0);
    let v = keep_pcg(s - a.x, z0);
    let e = keep_pcg(a.x - keep_pcg(s - v, z0), z0) + keep_pcg(b.x - v, z0);
    let lo = keep_pcg(a.y + b.y, z0) + e;
    let hi = keep_pcg(s + lo, z0);
    return vec2<f32>(hi, keep_pcg(lo - keep_pcg(hi - s, z0), z0));
}

fn df_fma_pcg(a: f32, b: f32, acc: vec2<f32>, z0: f32) -> vec2<f32> {
    let pr = keep_pcg(a * b, z0);
    var pe: f32;
    if (params.use_fma != 0u) {
        pe = fma(a, b, -pr);
    } else {
        let ca = keep_pcg(4097.0 * a, z0);
        let a_hi = keep_pcg(ca - keep_pcg(ca - a, z0), z0);
        let a_lo = keep_pcg(a - a_hi, z0);
        let cb = keep_pcg(4097.0 * b, z0);
        let b_hi = keep_pcg(cb - keep_pcg(cb - b, z0), z0);
        let b_lo = keep_pcg(b - b_hi, z0);
        pe = keep_pcg(keep_pcg(keep_pcg(a_hi * b_hi - pr, z0) + a_hi * b_lo, z0) + a_lo * b_hi, z0) + a_lo * b_lo;
    }
    let s = keep_pcg(acc.x + pr, z0);
    let v = keep_pcg(s - acc.x, z0);
    let e = keep_pcg(acc.x - keep_pcg(s - v, z0), z0) + keep_pcg(pr - v, z0);
    let lo = keep_pcg(acc.y + pe, z0) + e;
    let hi = keep_pcg(s + lo, z0);
    return vec2<f32>(hi, keep_pcg(lo - keep_pcg(hi - s, z0), z0));
}

// Step A: Init PCG: z = inv_diag * r, p = z, partials = (r.z, r.r) in exact df64!
@compute @workgroup_size(256)
fn pcg_init(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n;
    let z0 = params.df_zero;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);

    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let ri = r[i];
        let zi = ri * inv_diag[i];
        z[i] = zi;
        p[i] = zi;
        rz = df_fma_pcg(ri, zi, rz, z0);
        rr = df_fma_pcg(ri, ri, rr, z0);
        i = i + stride;
    }
    s_a[lid.x] = rz;
    s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_init(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero;
    let cnt = params.wg_count;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        rz = df_add_pcg(rz, vec2<f32>(pv.x, pv.y), z0);
        rr = df_add_pcg(rr, vec2<f32>(pv.z, pv.w), z0);
        i = i + 256u;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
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
    let z0 = params.df_zero;
    let stride = num_wg.x * 256u;
    var pap = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        pap = df_fma_pcg(p[i], Ap[i], pap, z0);
        i = i + stride;
    }
    s_a[lid.x] = pap;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, 0.0, 0.0);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_pap(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero;
    let cnt = params.wg_count;
    var pap = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        pap = df_add_pcg(pap, vec2<f32>(pv.x, pv.y), z0);
        i = i + 256u;
    }
    s_a[lid.x] = pap;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let pap_val = s_a[0].x + s_a[0].y;
        let rz_val = state[0].x + state[0].y;
        state[2] = s_a[0];
        state[1] = state[0]; // save rz_prev = rz_curr
        let alpha = select(0.0, rz_val / pap_val, abs(pap_val) > 1e-30);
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
    let z0 = params.df_zero;
    let stride = num_wg.x * 256u;
    let alpha = state[4].x;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);

    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let pi = p[i];
        x[i] = fma(alpha, pi, x[i]);
        let ri = fma(-alpha, Ap[i], r[i]);
        r[i] = ri;
        let zi = ri * inv_diag[i];
        z[i] = zi;
        rz = df_fma_pcg(ri, zi, rz, z0);
        rr = df_fma_pcg(ri, ri, rr, z0);
        i = i + stride;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}

@compute @workgroup_size(256)
fn pcg_reduce_rz_beta(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero;
    let cnt = params.wg_count;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        rz = df_add_pcg(rz, vec2<f32>(pv.x, pv.y), z0);
        rr = df_add_pcg(rr, vec2<f32>(pv.z, pv.w), z0);
        i = i + 256u;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let rz_new = s_a[0].x + s_a[0].y;
        let rz_old = state[1].x + state[1].y;
        state[0] = s_a[0];
        state[3] = s_b[0];
        let beta = select(0.0, rz_new / rz_old, abs(rz_old) > 1e-30);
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
    let z0 = params.df_zero;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let ri = r[i];
        rz = df_fma_pcg(ri, z[i], rz, z0);
        rr = df_fma_pcg(ri, ri, rr, z0);
        i = i + stride;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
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
    let z0 = params.df_zero;
    let stride = num_wg.x * 256u;
    var rz = vec2<f32>(0.0);
    var rr = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let ri = r[i];
        let zi = z[i];
        p[i] = zi;
        rz = df_fma_pcg(ri, zi, rz, z0);
        rr = df_fma_pcg(ri, ri, rr, z0);
        i = i + stride;
    }
    s_a[lid.x] = rz; s_b[lid.x] = rr;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            s_a[lid.x] = df_add_pcg(s_a[lid.x], s_a[lid.x + s], z0);
            s_b[lid.x] = df_add_pcg(s_b[lid.x], s_b[lid.x + s], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg_id.x] = vec4<f32>(s_a[0].x, s_a[0].y, s_b[0].x, s_b[0].y);
    }
}
