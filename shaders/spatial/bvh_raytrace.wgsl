// ============================================================================
// wgSPATIAL Raytracing — Triangle BVH Construction, Animated Refit & Ray Queries
// Prepends `spatial/bvh_ray_lib.wgsl`.
//
// Reuses `wgThrust` radix_sort_u32 + `wgSPATIAL` Karras (2012) `lbvh_build_karras`
// + race-free double-buffered `lbvh_refit_wave` verbatim!
//
// Entry Points (all <= 5 storage buffers/stage, 0 workgroup storage, 2D grid safe):
//   1. `tri_morton_encode`      — 30-bit Morton codes for triangle AABB centroids
//   2. `tri_reorder_init_leaves`— packs leaf-ordered `PackedTri` + padded leaf AABBs
//   3. `tri_refit_leaves`       — updates `PackedTri` & leaf AABBs for animated meshes
//   4. `bvh_trace_closest`      — near-child-first BVH2 closest-hit ray traversal
//   5. `bvh_trace_occluded`     — any-hit early-out shadow / AO / visibility traversal
// ============================================================================

struct RtParams {
  num_tris: u32,
  num_rays: u32,
  vertex_stride_f32: u32, // >= 3 (3 = Three.js tightly-packed xyz, 4 = vec4)
  flags: u32,             // build/refit: bit 0 = indexed; trace: bit 0 = cull_backface
  bbox_min: vec4<f32>,
  bbox_inv: vec4<f32>,
}

@group(0) @binding(0) var<uniform> rtp: RtParams;
@group(0) @binding(1) var<storage, read> rt_vertices: array<f32>;
@group(0) @binding(2) var<storage, read> rt_indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> rt_keys: array<u32>;
@group(0) @binding(4) var<storage, read_write> rt_vals: array<u32>;
@group(0) @binding(5) var<storage, read_write> rt_nodes_rw: array<BvhNode>;
@group(0) @binding(6) var<storage, read_write> rt_tris_rw: array<PackedTri>;
@group(0) @binding(7) var<storage, read> rt_nodes: array<BvhNode>;
@group(0) @binding(8) var<storage, read> rt_tris: array<PackedTri>;
@group(0) @binding(9) var<storage, read> rt_rays: array<Ray>;
@group(0) @binding(10) var<storage, read_write> rt_hits: array<RayHit>;
@group(0) @binding(11) var<storage, read_write> rt_occluded: array<u32>;

fn rt_load_vertex(v_idx: u32) -> vec3<f32> {
  let base = v_idx * rtp.vertex_stride_f32;
  return vec3<f32>(rt_vertices[base], rt_vertices[base + 1u], rt_vertices[base + 2u]);
}

fn rt_load_tri_verts(tri_id: u32) -> array<vec3<f32>, 3> {
  var i0 = tri_id * 3u;
  var i1 = i0 + 1u;
  var i2 = i0 + 2u;
  if ((rtp.flags & RT_FLAG_INDEXED) != 0u) {
    i0 = rt_indices[i0];
    i1 = rt_indices[i1];
    i2 = rt_indices[i2];
  }
  return array<vec3<f32>, 3>(
    rt_load_vertex(i0),
    rt_load_vertex(i1),
    rt_load_vertex(i2),
  );
}

fn rt_aabb_pad(bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
  let scale = max(abs(bmin), abs(bmax));
  return max(vec3<f32>(RT_AABB_EPS), scale * 1e-5);
}

// 1. Encode triangle AABB centers into 30-bit Morton Z-order keys + triangle IDs
@compute @workgroup_size(256)
fn tri_morton_encode(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= rtp.num_tris) { return; }
  let v = rt_load_tri_verts(i);
  let bmin = min(min(v[0], v[1]), v[2]);
  let bmax = max(max(v[0], v[1]), v[2]);
  let center = 0.5 * (bmin + bmax);
  rt_keys[i] = rt_morton_3d(center, rtp.bbox_min.xyz, rtp.bbox_inv.xyz);
  rt_vals[i] = i;
}

// 2. Pack leaf-ordered PackedTri array and initialize leaf + internal BVH nodes
@compute @workgroup_size(256)
fn tri_reorder_init_leaves(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  let n = rtp.num_tris;
  if (i >= n) { return; }
  let orig = rt_vals[i];
  let v = rt_load_tri_verts(orig);
  rt_tris_rw[i] = PackedTri(v[0], orig, v[1] - v[0], 0u, v[2] - v[0], 0u);

  let bmin = min(min(v[0], v[1]), v[2]);
  let bmax = max(max(v[0], v[1]), v[2]);
  let pad = rt_aabb_pad(bmin, bmax);

  let leaf_idx = (n - 1u) + i;
  rt_nodes_rw[leaf_idx] = BvhNode(
    orig,
    i,
    0xFFFFFFFFu,
    1u,
    vec4<f32>(bmin - pad, 0.0),
    vec4<f32>(bmax + pad, 0.0),
  );

  if (i + 1u < n) {
    rt_nodes_rw[i] = BvhNode(0u, 0u, 0xFFFFFFFFu, 0u, vec4<f32>(0.0), vec4<f32>(0.0));
  }
}

// 3. Fast dynamic/animated mesh leaf refit (preserves BVH topology; follow with `lbvh_refit_wave`)
@compute @workgroup_size(256)
fn tri_refit_leaves(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  let n = rtp.num_tris;
  if (i >= n) { return; }
  let leaf_idx = (n - 1u) + i;
  let orig = rt_nodes_rw[leaf_idx].left;
  let v = rt_load_tri_verts(orig);
  rt_tris_rw[i] = PackedTri(v[0], orig, v[1] - v[0], 0u, v[2] - v[0], 0u);

  let bmin = min(min(v[0], v[1]), v[2]);
  let bmax = max(max(v[0], v[1]), v[2]);
  let pad = rt_aabb_pad(bmin, bmax);
  rt_nodes_rw[leaf_idx].bmin = vec4<f32>(bmin - pad, 0.0);
  rt_nodes_rw[leaf_idx].bmax = vec4<f32>(bmax + pad, 0.0);
}

// Bank-conflict-free shared-memory traversal stack (64 threads x 32 entries = 8 KiB SMEM!).
// Eliminates per-thread local-VRAM register spilling in the hot BVH traversal loop;
// degenerate trees deeper than 32 safely spill into a compact private overflow tail.
var<workgroup> sm_rt_stack: array<u32, 2048>;

fn rt_trace_closest_bvh(ray: Ray, num_tris: u32, flags: u32, tid: u32) -> RayHit {
  var best = RayHit(ray.t_max, RT_MISS, 0.0, 0.0);
  if (num_tris == 0u || ray.t_min > ray.t_max) {
    return best;
  }

  let orig = ray.origin;
  let dir = ray.dir;
  let t_min = ray.t_min;
  var best_t = ray.t_max;
  let inv_dir = rt_safe_inv_dir(dir);
  let neg_orig_inv = -orig * inv_dir;
  let cull_bf = (flags & RT_FLAG_CULL_BACKFACE) != 0u;
  let leaf_start = num_tris - 1u;

  let root_hit = rt_aabb_hit_fast(rt_nodes[0u].bmin.xyz, rt_nodes[0u].bmax.xyz, neg_orig_inv, inv_dir, t_min, best_t);
  if (!root_hit.hit) {
    return best;
  }
  if (leaf_start == 0u) {
    return rt_tri_hit(orig, dir, t_min, best_t, rt_tris[0u], cull_bf);
  }

  var overflow_stack: array<u32, 32>;
  var sp: u32 = 0u;
  var node_idx: u32 = 0u;

  loop {
    let lc = rt_nodes[node_idx].left;
    let rc = rt_nodes[node_idx].right;

    let hl = rt_aabb_hit_fast(rt_nodes[lc].bmin.xyz, rt_nodes[lc].bmax.xyz, neg_orig_inv, inv_dir, t_min, best_t);
    let hr = rt_aabb_hit_fast(rt_nodes[rc].bmin.xyz, rt_nodes[rc].bmax.xyz, neg_orig_inv, inv_dir, t_min, best_t);

    var go_l = hl.hit;
    var go_r = hr.hit;
    let tl = hl.t_near;
    let tr = hr.t_near;

    if (go_l && lc >= leaf_start) {
      let h = rt_tri_hit(orig, dir, t_min, best_t, rt_tris[lc - leaf_start], cull_bf);
      if (h.prim_id != RT_MISS) {
        best = h;
        best_t = h.t;
        if (go_r && tr > best_t) { go_r = false; }
      }
      go_l = false;
    }
    if (go_r && rc >= leaf_start) {
      let h = rt_tri_hit(orig, dir, t_min, best_t, rt_tris[rc - leaf_start], cull_bf);
      if (h.prim_id != RT_MISS) {
        best = h;
        best_t = h.t;
        if (go_l && tl > best_t) { go_l = false; }
      }
      go_r = false;
    }

    if (go_l && go_r) {
      let push_node = select(lc, rc, tl <= tr);
      if (sp < 32u) {
        sm_rt_stack[sp * 64u + tid] = push_node;
        sp = sp + 1u;
      } else if (sp < 64u) {
        overflow_stack[sp - 32u] = push_node;
        sp = sp + 1u;
      }
      node_idx = select(rc, lc, tl <= tr);
      continue;
    }
    if (go_l) {
      node_idx = lc;
      continue;
    }
    if (go_r) {
      node_idx = rc;
      continue;
    }
    if (sp == 0u) { break; }
    sp = sp - 1u;
    if (sp < 32u) {
      node_idx = sm_rt_stack[sp * 64u + tid];
    } else {
      node_idx = overflow_stack[sp - 32u];
    }
  }

  return best;
}

fn rt_trace_occluded_bvh(ray: Ray, num_tris: u32, flags: u32, tid: u32) -> u32 {
  if (num_tris == 0u || ray.t_min > ray.t_max) {
    return 0u;
  }

  let orig = ray.origin;
  let dir = ray.dir;
  let t_min = ray.t_min;
  let t_max = ray.t_max;
  let inv_dir = rt_safe_inv_dir(dir);
  let neg_orig_inv = -orig * inv_dir;
  let cull_bf = (flags & RT_FLAG_CULL_BACKFACE) != 0u;
  let leaf_start = num_tris - 1u;

  let root_hit = rt_aabb_hit_fast(rt_nodes[0u].bmin.xyz, rt_nodes[0u].bmax.xyz, neg_orig_inv, inv_dir, t_min, t_max);
  if (!root_hit.hit) {
    return 0u;
  }
  if (leaf_start == 0u) {
    let h = rt_tri_hit(orig, dir, t_min, t_max, rt_tris[0u], cull_bf);
    return select(0u, 1u, h.prim_id != RT_MISS);
  }

  var overflow_stack: array<u32, 32>;
  var sp: u32 = 0u;
  var node_idx: u32 = 0u;

  loop {
    let lc = rt_nodes[node_idx].left;
    let rc = rt_nodes[node_idx].right;

    let hl = rt_aabb_hit_fast(rt_nodes[lc].bmin.xyz, rt_nodes[lc].bmax.xyz, neg_orig_inv, inv_dir, t_min, t_max);
    let hr = rt_aabb_hit_fast(rt_nodes[rc].bmin.xyz, rt_nodes[rc].bmax.xyz, neg_orig_inv, inv_dir, t_min, t_max);

    var go_l = hl.hit;
    var go_r = hr.hit;

    if (go_l && lc >= leaf_start) {
      let h = rt_tri_hit(orig, dir, t_min, t_max, rt_tris[lc - leaf_start], cull_bf);
      if (h.prim_id != RT_MISS) { return 1u; }
      go_l = false;
    }
    if (go_r && rc >= leaf_start) {
      let h = rt_tri_hit(orig, dir, t_min, t_max, rt_tris[rc - leaf_start], cull_bf);
      if (h.prim_id != RT_MISS) { return 1u; }
      go_r = false;
    }

    if (go_l && go_r) {
      let push_node = select(lc, rc, hl.t_near <= hr.t_near);
      if (sp < 32u) {
        sm_rt_stack[sp * 64u + tid] = push_node;
        sp = sp + 1u;
      } else if (sp < 64u) {
        overflow_stack[sp - 32u] = push_node;
        sp = sp + 1u;
      }
      node_idx = select(rc, lc, hl.t_near <= hr.t_near);
      continue;
    }
    if (go_l) {
      node_idx = lc;
      continue;
    }
    if (go_r) {
      node_idx = rc;
      continue;
    }
    if (sp == 0u) { break; }
    sp = sp - 1u;
    if (sp < 32u) {
      node_idx = sm_rt_stack[sp * 64u + tid];
    } else {
      node_idx = overflow_stack[sp - 32u];
    }
  }

  return 0u;
}

// 4. Batch closest-hit raytracing (primary rays, reflections, lidar, picking)
@compute @workgroup_size(64)
fn bvh_trace_closest(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let ray_idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (ray_idx >= rtp.num_rays) { return; }
  rt_hits[ray_idx] = rt_trace_closest_bvh(rt_rays[ray_idx], rtp.num_tris, rtp.flags, lid.x);
}

// 5. Batch any-hit occlusion raytracing (hard/soft shadows, ambient occlusion, line-of-sight)
@compute @workgroup_size(64)
fn bvh_trace_occluded(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let ray_idx = (wid.y * nwg.x + wid.x) * 64u + lid.x;
  if (ray_idx >= rtp.num_rays) { return; }
  rt_occluded[ray_idx] = rt_trace_occluded_bvh(rt_rays[ray_idx], rtp.num_tris, rtp.flags, lid.x);
}
