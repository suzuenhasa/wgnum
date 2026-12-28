// ============================================================================
// wgSPARSE Tier 1 — Non-Symmetric `BiCGSTAB` Sparse Solver Kernels (with df64 Dots!)
// ============================================================================
// Solves general NON-SYMMETRIC sparse linear systems A * x = b (e.g. 3D
// Convection-Diffusion PDEs where A != A^T and PCG cannot run!) completely in
// VRAM with ZERO CPU syncs per iteration and exact df64 inner products!
// ============================================================================

struct BicgParams {
    n: u32,
    wg_count: u32,
    df_zero: f32,
    use_fma: u32, // 1 = hardware FMA twoProd, 0 = portable Veltkamp-Dekker fallback
}

// Persistent GPU scalar state slots (vec2<f32> df64):
//   0: rho_prev    1: rho_curr    2: alpha     3: omega
//   4: beta        5: r_norm2     6: tmp_a     7: tmp_b
@group(0) @binding(0) var<uniform> params: BicgParams;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
@group(0) @binding(3) var<storage, read> r0: array<f32>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;
@group(0) @binding(5) var<storage, read_write> v: array<f32>;
@group(0) @binding(6) var<storage, read_write> s: array<f32>;
@group(0) @binding(7) var<storage, read_write> t: array<f32>;
@group(0) @binding(8) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> state: array<vec2<f32>>;

var<workgroup> sa: array<vec2<f32>, 256>;
var<workgroup> sb: array<vec2<f32>, 256>;

fn keep_b(x: f32, z0: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ (bitcast<u32>(z0) & 0x7fffffffu));
}

fn df_add_b(a: vec2<f32>, b: vec2<f32>, z0: f32) -> vec2<f32> {
    let sm = keep_b(a.x + b.x, z0);
    let vv = keep_b(sm - a.x, z0);
    let e = keep_b(a.x - keep_b(sm - vv, z0), z0) + keep_b(b.x - vv, z0);
    let lo = keep_b(a.y + b.y, z0) + e;
    let hi = keep_b(sm + lo, z0);
    return vec2<f32>(hi, keep_b(lo - keep_b(hi - sm, z0), z0));
}

fn df_fma_b(a: f32, b: f32, acc: vec2<f32>, z0: f32) -> vec2<f32> {
    let pr = keep_b(a * b, z0);
    var pe: f32;
    if (params.use_fma != 0u) {
        pe = fma(a, b, -pr);
    } else {
        let ca = keep_b(4097.0 * a, z0);
        let a_hi = keep_b(ca - keep_b(ca - a, z0), z0);
        let a_lo = keep_b(a - a_hi, z0);
        let cb = keep_b(4097.0 * b, z0);
        let b_hi = keep_b(cb - keep_b(cb - b, z0), z0);
        let b_lo = keep_b(b - b_hi, z0);
        pe = keep_b(keep_b(keep_b(a_hi * b_hi - pr, z0) + a_hi * b_lo, z0) + a_lo * b_hi, z0) + a_lo * b_lo;
    }
    let sm = keep_b(acc.x + pr, z0);
    let vv = keep_b(sm - acc.x, z0);
    let e = keep_b(acc.x - keep_b(sm - vv, z0), z0) + keep_b(pr - vv, z0);
    let lo = keep_b(acc.y + pe, z0) + e;
    let hi = keep_b(sm + lo, z0);
    return vec2<f32>(hi, keep_b(lo - keep_b(hi - sm, z0), z0));
}

// 1. Dot(r0, r) -> partials (for rho_curr)
@compute @workgroup_size(256)
fn bicg_dot_r0r(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let z0 = params.df_zero; let stride = num_wg.x * 256u;
    var acc = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        acc = df_fma_b(r0[i], r[i], acc, z0);
        i = i + stride;
    }
    sa[lid.x] = acc; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partials[wg_id.x] = vec4<f32>(sa[0].x, sa[0].y, 0.0, 0.0); }
}

@compute @workgroup_size(256)
fn bicg_reduce_rho_beta(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero; let cnt = params.wg_count;
    var acc = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        acc = df_add_b(acc, vec2<f32>(pv.x, pv.y), z0);
        i = i + 256u;
    }
    sa[lid.x] = acc; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let rho_new = sa[0].x + sa[0].y;
        let rho_old = state[0].x + state[0].y;
        let alpha = state[2].x;
        let omega = state[3].x;
        let denom = rho_old * omega;
        let beta = select(0.0, (rho_new / denom) * alpha, abs(denom) > 1e-30);
        state[1] = sa[0]; // rho_curr
        state[4] = vec2<f32>(beta, 0.0);
    }
}

// 2. Update p = r + beta * (p - omega * v)
@compute @workgroup_size(256)
fn bicg_update_p(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let stride = num_wg.x * 256u;
    let beta = state[4].x;
    let omega = state[3].x;
    var i = gid.x;
    loop {
        if (i >= n) { break; }
        p[i] = fma(beta, fma(-omega, v[i], p[i]), r[i]);
        i = i + stride;
    }
}

// 3. After SpMV computes v = A * p: dot(r0, v) -> alpha = rho_curr / (r0.v)
@compute @workgroup_size(256)
fn bicg_dot_r0v(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let z0 = params.df_zero; let stride = num_wg.x * 256u;
    var acc = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        acc = df_fma_b(r0[i], v[i], acc, z0);
        i = i + stride;
    }
    sa[lid.x] = acc; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partials[wg_id.x] = vec4<f32>(sa[0].x, sa[0].y, 0.0, 0.0); }
}

@compute @workgroup_size(256)
fn bicg_reduce_alpha(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero; let cnt = params.wg_count;
    var acc = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        acc = df_add_b(acc, vec2<f32>(pv.x, pv.y), z0);
        i = i + 256u;
    }
    sa[lid.x] = acc; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let r0v = sa[0].x + sa[0].y;
        let rho = state[1].x + state[1].y;
        let alpha = select(0.0, rho / r0v, abs(r0v) > 1e-30);
        state[2] = vec2<f32>(alpha, 0.0);
        state[0] = state[1]; // rho_prev = rho_curr for next iter!
    }
}

// 4. Compute s = r - alpha * v
@compute @workgroup_size(256)
fn bicg_compute_s(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let stride = num_wg.x * 256u;
    let alpha = state[2].x;
    var i = gid.x;
    loop {
        if (i >= n) { break; }
        s[i] = fma(-alpha, v[i], r[i]);
        i = i + stride;
    }
}

// 5. After SpMV computes t = A * s: reduce (t.s, t.t) -> omega = (t.s) / (t.t)
@compute @workgroup_size(256)
fn bicg_dot_ts_tt(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let z0 = params.df_zero; let stride = num_wg.x * 256u;
    var ts = vec2<f32>(0.0);
    var tt = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        let ti = t[i];
        ts = df_fma_b(ti, s[i], ts, z0);
        tt = df_fma_b(ti, ti, tt, z0);
        i = i + stride;
    }
    sa[lid.x] = ts; sb[lid.x] = tt; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) {
            sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0);
            sb[lid.x] = df_add_b(sb[lid.x], sb[lid.x + k], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partials[wg_id.x] = vec4<f32>(sa[0].x, sa[0].y, sb[0].x, sb[0].y); }
}

@compute @workgroup_size(256)
fn bicg_reduce_omega(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero; let cnt = params.wg_count;
    var ts = vec2<f32>(0.0); var tt = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        ts = df_add_b(ts, vec2<f32>(pv.x, pv.y), z0);
        tt = df_add_b(tt, vec2<f32>(pv.z, pv.w), z0);
        i = i + 256u;
    }
    sa[lid.x] = ts; sb[lid.x] = tt; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) {
            sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0);
            sb[lid.x] = df_add_b(sb[lid.x], sb[lid.x + k], z0);
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let tsv = sa[0].x + sa[0].y;
        let ttv = sb[0].x + sb[0].y;
        let omega = select(0.0, tsv / ttv, abs(ttv) > 1e-30);
        state[3] = vec2<f32>(omega, 0.0);
    }
}

// 6. Update x += alpha*p + omega*s, r = s - omega*t, AND reduce ||r||^2!
@compute @workgroup_size(256)
fn bicg_update_xr_norm(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let n = params.n; let z0 = params.df_zero; let stride = num_wg.x * 256u;
    let alpha = state[2].x;
    let omega = state[3].x;
    var rr = vec2<f32>(0.0);
    var i = wg_id.x * 256u + lid.x;
    loop {
        if (i >= n) { break; }
        x[i] = fma(omega, s[i], fma(alpha, p[i], x[i]));
        let ri = fma(-omega, t[i], s[i]);
        r[i] = ri;
        rr = df_fma_b(ri, ri, rr, z0);
        i = i + stride;
    }
    sa[lid.x] = rr; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partials[wg_id.x] = vec4<f32>(sa[0].x, sa[0].y, 0.0, 0.0); }
}

@compute @workgroup_size(256)
fn bicg_reduce_rnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let z0 = params.df_zero; let cnt = params.wg_count;
    var rr = vec2<f32>(0.0);
    var i = lid.x;
    loop {
        if (i >= cnt) { break; }
        let pv = partials[i];
        rr = df_add_b(rr, vec2<f32>(pv.x, pv.y), z0);
        i = i + 256u;
    }
    sa[lid.x] = rr; workgroupBarrier();
    for (var k = 128u; k > 0u; k = k >> 1u) {
        if (lid.x < k) { sa[lid.x] = df_add_b(sa[lid.x], sa[lid.x + k], z0); }
        workgroupBarrier();
    }
    if (lid.x == 0u) { state[5] = sa[0]; }
}
