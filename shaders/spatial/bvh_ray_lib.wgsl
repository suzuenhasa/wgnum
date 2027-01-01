// ============================================================================
// wgSPATIAL Raytracing — Reusable Pure-WGSL BVH2 & Triangle Intersection Library
// Prepend this library snippet (just like `core/df64.wgsl`) to any custom
// compute or fragment shader (e.g. Three.js WebGPU shadows, path tracers,
// GIS viewsheds, lidar raycasters) to traverse `wgnum`-built triangle BVHs!
//
// 100% Portable WGSL 1.0 (0 workgroup storage, 0 spin-waits, NaN-safe across
// DX12 / Vulkan / Metal / ARM Valhall / SwiftShader).
// ============================================================================

const RT_MISS: u32 = 0xFFFFFFFFu;
const RT_AABB_EPS: f32 = 1e-5;
const RT_FLAG_INDEXED: u32 = 1u;
const RT_FLAG_CULL_BACKFACE: u32 = 1u;

// 48 bytes — exact binary layout match with wgSPATIAL `lbvh_knn.wgsl` BvhNode!
//   [0 .. N-2]:    internal nodes (left/right = child node indices)
//   [N-1 .. 2N-2]: leaf nodes (left = orig_tri_id, right = sorted_tri_idx, ready = 1)
struct BvhNode {
  left: u32,
  right: u32,
  parent: u32,
  ready: u32,
  bmin: vec4<f32>,
  bmax: vec4<f32>,
}

// 48 bytes — BVH-leaf-ordered triangle with precomputed edges (zero index indirection!)
// Uses typed u32 `orig_id` (no bitcast<f32>) so subnormal FTZ on mobile GPUs cannot corrupt IDs.
struct PackedTri {
  v0: vec3<f32>,
  orig_id: u32,
  e1: vec3<f32>,
  _pad1: u32,
  e2: vec3<f32>,
  _pad2: u32,
}

// 32 bytes — standard ray payload ([ox, oy, oz, t_min, dx, dy, dz, t_max])
struct Ray {
  origin: vec3<f32>,
  t_min: f32,
  dir: vec3<f32>,
  t_max: f32,
}

// 16 bytes — closest-hit intersection record (prim_id == RT_MISS on miss)
struct RayHit {
  t: f32,
  prim_id: u32,
  u: f32,
  v: f32,
}

struct RtAabbHit {
  hit: bool,
  t_near: f32,
}

fn rt_expand_bits_10(v_in: u32) -> u32 {
  var v = v_in & 0x3FFu;
  v = (v * 0x00010001u) & 0xFF0000FFu;
  v = (v * 0x00000101u) & 0x0F00F00Fu;
  v = (v * 0x00000011u) & 0xC30C30C3u;
  v = (v * 0x00000005u) & 0x49249249u;
  return v;
}

fn rt_morton_3d(p: vec3<f32>, bbox_min: vec3<f32>, bbox_inv: vec3<f32>) -> u32 {
  let u = clamp((p - bbox_min) * bbox_inv, vec3<f32>(0.0), vec3<f32>(0.999999));
  let ix = u32(u.x * 1023.0);
  let iy = u32(u.y * 1023.0);
  let iz = u32(u.z * 1023.0);
  return (rt_expand_bits_10(ix) << 2u) | (rt_expand_bits_10(iy) << 1u) | rt_expand_bits_10(iz);
}

// NaN-free reciprocal ray direction: replaces near-zero components with +-1e-20
// so `0.0 * inv_dir` never produces `0.0 * Inf = NaN` in AABB slab tests.
fn rt_safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
  let eps = vec3<f32>(1e-20);
  let fallback = select(eps, -eps, d < vec3<f32>(0.0));
  let safe_d = select(d, fallback, abs(d) < eps);
  return vec3<f32>(1.0) / safe_d;
}

// Kay-Kajiya slab intersection against padded AABB [bmin, bmax] over [t_min, t_max].
fn rt_aabb_hit(
  bmin: vec3<f32>,
  bmax: vec3<f32>,
  orig: vec3<f32>,
  inv_dir: vec3<f32>,
  t_min: f32,
  t_max: f32,
) -> RtAabbHit {
  let t0 = (bmin - orig) * inv_dir;
  let t1 = (bmax - orig) * inv_dir;
  let t_lo = min(t0, t1);
  let t_hi = max(t0, t1);
  let t_enter = max(max(t_lo.x, t_lo.y), max(t_lo.z, t_min));
  let t_exit = min(min(t_hi.x, t_hi.y), min(t_hi.z, t_max));
  return RtAabbHit(t_enter <= t_exit, t_enter);
}

// FMA-accelerated slab intersection using precomputed `neg_orig_inv = -orig * inv_dir` (2x fewer ALU ops!).
fn rt_aabb_hit_fast(
  bmin: vec3<f32>,
  bmax: vec3<f32>,
  neg_orig_inv: vec3<f32>,
  inv_dir: vec3<f32>,
  t_min: f32,
  t_max: f32,
) -> RtAabbHit {
  let t0 = fma(bmin, inv_dir, neg_orig_inv);
  let t1 = fma(bmax, inv_dir, neg_orig_inv);
  let t_lo = min(t0, t1);
  let t_hi = max(t0, t1);
  let t_enter = max(max(t_lo.x, t_lo.y), max(t_lo.z, t_min));
  let t_exit = min(min(t_hi.x, t_hi.y), min(t_hi.z, t_max));
  return RtAabbHit(t_enter <= t_exit, t_enter);
}

// Moller-Trumbore ray-triangle intersection (branch-guarded reciprocal, zero NaN/Inf traps).
// Barycentrics satisfy: P(t) = (1 - u - v) * v0 + u * v1 + v * v2.
fn rt_tri_hit(
  orig: vec3<f32>,
  dir: vec3<f32>,
  t_min: f32,
  t_max: f32,
  tri: PackedTri,
  cull_backface: bool,
) -> RayHit {
  let pvec = cross(dir, tri.e2);
  let det = dot(tri.e1, pvec);
  if (cull_backface) {
    if (det <= 1e-15) {
      return RayHit(t_max, RT_MISS, 0.0, 0.0);
    }
  } else {
    if (abs(det) <= 1e-15) {
      return RayHit(t_max, RT_MISS, 0.0, 0.0);
    }
  }
  let inv_det = 1.0 / det;
  let tvec = orig - tri.v0;
  // Tiny barycentric edge epsilon prevents floating-point pinhole cracks on shared mesh seams.
  const RT_BARY_EPS: f32 = 1e-6;
  let u = dot(tvec, pvec) * inv_det;
  if (u < -RT_BARY_EPS || u > (1.0 + RT_BARY_EPS)) {
    return RayHit(t_max, RT_MISS, 0.0, 0.0);
  }
  let qvec = cross(tvec, tri.e1);
  let v = dot(dir, qvec) * inv_det;
  if (v < -RT_BARY_EPS || (u + v) > (1.0 + RT_BARY_EPS)) {
    return RayHit(t_max, RT_MISS, 0.0, 0.0);
  }
  let t = dot(tri.e2, qvec) * inv_det;
  if (t < t_min || t > t_max) {
    return RayHit(t_max, RT_MISS, 0.0, 0.0);
  }
  return RayHit(t, tri.orig_id, u, v);
}

// Unit geometric normal of a PackedTri (falls back to +Y for degenerate zero-area triangles).
fn rt_tri_normal(tri: PackedTri) -> vec3<f32> {
  let n = cross(tri.e1, tri.e2);
  let len_sq = dot(n, n);
  if (len_sq <= 1e-30) {
    return vec3<f32>(0.0, 1.0, 0.0);
  }
  return n * inverseSqrt(len_sq);
}

fn rt_bary_interp_vec3(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>, u: f32, v: f32) -> vec3<f32> {
  let w = 1.0 - u - v;
  return a0 * w + a1 * u + a2 * v;
}

fn rt_bary_interp_vec2(a0: vec2<f32>, a1: vec2<f32>, a2: vec2<f32>, u: f32, v: f32) -> vec2<f32> {
  let w = 1.0 - u - v;
  return a0 * w + a1 * u + a2 * v;
}
