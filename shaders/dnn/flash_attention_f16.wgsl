enable f16;
// ============================================================================
// wgDNN — Mixed-Precision FP16 (shader-f16) FlashAttention-2 Forward Attention
// ============================================================================
// Optional feature-gated module (`device.features.has("shader-f16")`).
// Stores Q, K, V, O in `vec4<f16>` (2x VRAM bandwidth!) and caches K/V tiles
// in `f16` SMEM (8 KB total < 16 KiB WebGPU baseline), DOUBLING key tile width
// Bc (32 keys/tile for D=32/64, 16 keys/tile for D=128) while keeping online
// softmax `(m_i, l_i)` and output accumulators strictly in `f32`!
//
// Entry points: `fa2_f16_d32`, `fa2_f16_d64`, `fa2_f16_d128`
// Supports MHA / GQA / MQA, Full / Upper-Left Causal / Lower-Right Causal,
// and custom `kv_stride` for zero-copy FP16 KV-cache decoding.
// ============================================================================

struct FlashAttnF16Params {
  batch_heads: u32,
  seq_q: u32,
  seq_k: u32,
  causal_mode: u32, // 0=full, 1=upper-left, 2=lower-right
  scale: f32,
  gqa_ratio: u32,
  kv_stride: u32,
  _p0: u32,
}

@group(0) @binding(0) var<uniform> fp: FlashAttnF16Params;
@group(0) @binding(1) var<storage, read> Q: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> K: array<vec4<f16>>;
@group(0) @binding(3) var<storage, read> V: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> O: array<vec4<f16>>;

// 512 vec4<f16> x 8 B = 4,096 B each -> 8,192 B total SMEM (< 16 KiB!)
// Doubles Bc vs FP32: Bc=32 for D=32/64, Bc=16 for D=128!
var<workgroup> Ks: array<vec4<f16>, 512>;
var<workgroup> Vs: array<vec4<f16>, 512>;

fn visible_k_count(q_idx: u32) -> u32 {
  if (fp.causal_mode == 0u) {
    return fp.seq_k;
  }
  if (fp.causal_mode == 1u) {
    return min(fp.seq_k, q_idx + 1u);
  }
  let end_i = i32(q_idx) + i32(fp.seq_k) - i32(fp.seq_q) + 1;
  return u32(clamp(end_i, 0, i32(fp.seq_k)));
}

// ---------------- D = 32 (8 vec4<f16>/row, Bc = 32 keys/tile) ----------------
@compute @workgroup_size(64)
fn fa2_f16_d32(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 8u;
  let kv_bh_base = kv_bh * kv_s * 8u;

  let z4 = vec4<f32>(0.0);
  let z4h = vec4<f16>(0.0h);
  var q0 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  var q1 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  if (valid_q) {
    let sc = f16(fp.scale);
    q0 = mat4x4<f16>(Q[q_base + 0u] * sc, Q[q_base + 1u] * sc, Q[q_base + 2u] * sc, Q[q_base + 3u] * sc);
    q1 = mat4x4<f16>(Q[q_base + 4u] * sc, Q[q_base + 5u] * sc, Q[q_base + 6u] * sc, Q[q_base + 7u] * sc);
  }

  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 31u) >> 5u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 32u;
    // Coalesced load of 32x32 K and V tiles (64 threads x 4 vec4<f16> = 256 vec4<f16>)
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 3u;
      let d4 = elem & 7u;
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 8u + d4;
      Ks[elem] = select(z4h, K[kv_off], valid_k);
      Vs[elem] = select(z4h, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(32u, my_vis_k - k_base_idx);
      var scores: array<f32, 32>;
      var m_blk: f32 = -3.402823e38;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 8u;
        let s_h =
          (dot(q0[0], Ks[jb + 0u]) + dot(q0[1], Ks[jb + 1u]) + dot(q0[2], Ks[jb + 2u]) + dot(q0[3], Ks[jb + 3u])) +
          (dot(q1[0], Ks[jb + 4u]) + dot(q1[1], Ks[jb + 5u]) + dot(q1[2], Ks[jb + 6u]) + dot(q1[3], Ks[jb + 7u]));
        let s = f32(s_h);
        scores[j] = s;
        m_blk = max(m_blk, s);
      }
      let m_new = max(m_i, m_blk);
      let alpha = exp(m_i - m_new);
      o0[0] *= alpha; o0[1] *= alpha; o0[2] *= alpha; o0[3] *= alpha;
      o1[0] *= alpha; o1[1] *= alpha; o1[2] *= alpha; o1[3] *= alpha;
      var l_blk: f32 = 0.0;
      var t0 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      var t1 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let w = exp(scores[j] - m_new);
        l_blk = l_blk + w;
        let jb = j * 8u;
        let w4h = vec4<f16>(f16(w));
        t0[0] = fma(w4h, Vs[jb + 0u], t0[0]); t0[1] = fma(w4h, Vs[jb + 1u], t0[1]);
        t0[2] = fma(w4h, Vs[jb + 2u], t0[2]); t0[3] = fma(w4h, Vs[jb + 3u], t0[3]);
        t1[0] = fma(w4h, Vs[jb + 4u], t1[0]); t1[1] = fma(w4h, Vs[jb + 5u], t1[1]);
        t1[2] = fma(w4h, Vs[jb + 6u], t1[2]); t1[3] = fma(w4h, Vs[jb + 7u], t1[3]);
      }
      o0[0] += vec4<f32>(t0[0]); o0[1] += vec4<f32>(t0[1]); o0[2] += vec4<f32>(t0[2]); o0[3] += vec4<f32>(t0[3]);
      o1[0] += vec4<f32>(t1[0]); o1[1] += vec4<f32>(t1[1]); o1[2] += vec4<f32>(t1[2]); o1[3] += vec4<f32>(t1[3]);
      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }
    workgroupBarrier();
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    O[q_base + 0u] = vec4<f16>(o0[0] * inv_l); O[q_base + 1u] = vec4<f16>(o0[1] * inv_l);
    O[q_base + 2u] = vec4<f16>(o0[2] * inv_l); O[q_base + 3u] = vec4<f16>(o0[3] * inv_l);
    O[q_base + 4u] = vec4<f16>(o1[0] * inv_l); O[q_base + 5u] = vec4<f16>(o1[1] * inv_l);
    O[q_base + 6u] = vec4<f16>(o1[2] * inv_l); O[q_base + 7u] = vec4<f16>(o1[3] * inv_l);
  }
}

// ---------------- D = 64 (16 vec4<f16>/row, Bc = 32 keys/tile!) ----------------
@compute @workgroup_size(64)
fn fa2_f16_d64(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 16u;
  let kv_bh_base = kv_bh * kv_s * 16u;

  let z4 = vec4<f32>(0.0);
  let z4h = vec4<f16>(0.0h);
  var q0 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  var q1 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  var q2 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  var q3 = mat4x4<f16>(z4h, z4h, z4h, z4h);
  if (valid_q) {
    let sc = f16(fp.scale);
    q0 = mat4x4<f16>(Q[q_base + 0u] * sc, Q[q_base + 1u] * sc, Q[q_base + 2u] * sc, Q[q_base + 3u] * sc);
    q1 = mat4x4<f16>(Q[q_base + 4u] * sc, Q[q_base + 5u] * sc, Q[q_base + 6u] * sc, Q[q_base + 7u] * sc);
    q2 = mat4x4<f16>(Q[q_base + 8u] * sc, Q[q_base + 9u] * sc, Q[q_base + 10u] * sc, Q[q_base + 11u] * sc);
    q3 = mat4x4<f16>(Q[q_base + 12u] * sc, Q[q_base + 13u] * sc, Q[q_base + 14u] * sc, Q[q_base + 15u] * sc);
  }

  var o0 = mat4x4<f32>(z4, z4, z4, z4);
  var o1 = mat4x4<f32>(z4, z4, z4, z4);
  var o2 = mat4x4<f32>(z4, z4, z4, z4);
  var o3 = mat4x4<f32>(z4, z4, z4, z4);
  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 31u) >> 5u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 32u;
    // Coalesced load of 32x64 K and V tiles (64 threads x 8 vec4<f16> = 512 vec4<f16>)
    for (var p: u32 = 0u; p < 8u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 4u;
      let d4 = elem & 15u;
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 16u + d4;
      Ks[elem] = select(z4h, K[kv_off], valid_k);
      Vs[elem] = select(z4h, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(32u, my_vis_k - k_base_idx);
      var scores: array<f32, 32>;
      var m_blk: f32 = -3.402823e38;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 16u;
        let s_h =
          (dot(q0[0], Ks[jb + 0u]) + dot(q0[1], Ks[jb + 1u]) + dot(q0[2], Ks[jb + 2u]) + dot(q0[3], Ks[jb + 3u])) +
          (dot(q1[0], Ks[jb + 4u]) + dot(q1[1], Ks[jb + 5u]) + dot(q1[2], Ks[jb + 6u]) + dot(q1[3], Ks[jb + 7u])) +
          (dot(q2[0], Ks[jb + 8u]) + dot(q2[1], Ks[jb + 9u]) + dot(q2[2], Ks[jb + 10u]) + dot(q2[3], Ks[jb + 11u])) +
          (dot(q3[0], Ks[jb + 12u]) + dot(q3[1], Ks[jb + 13u]) + dot(q3[2], Ks[jb + 14u]) + dot(q3[3], Ks[jb + 15u]));
        let s = f32(s_h);
        scores[j] = s;
        m_blk = max(m_blk, s);
      }
      let m_new = max(m_i, m_blk);
      let alpha = exp(m_i - m_new);
      o0[0] *= alpha; o0[1] *= alpha; o0[2] *= alpha; o0[3] *= alpha;
      o1[0] *= alpha; o1[1] *= alpha; o1[2] *= alpha; o1[3] *= alpha;
      o2[0] *= alpha; o2[1] *= alpha; o2[2] *= alpha; o2[3] *= alpha;
      o3[0] *= alpha; o3[1] *= alpha; o3[2] *= alpha; o3[3] *= alpha;
      var l_blk: f32 = 0.0;
      var t0 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      var t1 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      var t2 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      var t3 = mat4x4<f16>(z4h, z4h, z4h, z4h);
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let w = exp(scores[j] - m_new);
        l_blk = l_blk + w;
        let jb = j * 16u;
        let w4h = vec4<f16>(f16(w));
        t0[0] = fma(w4h, Vs[jb + 0u], t0[0]);  t0[1] = fma(w4h, Vs[jb + 1u], t0[1]);
        t0[2] = fma(w4h, Vs[jb + 2u], t0[2]);  t0[3] = fma(w4h, Vs[jb + 3u], t0[3]);
        t1[0] = fma(w4h, Vs[jb + 4u], t1[0]);  t1[1] = fma(w4h, Vs[jb + 5u], t1[1]);
        t1[2] = fma(w4h, Vs[jb + 6u], t1[2]);  t1[3] = fma(w4h, Vs[jb + 7u], t1[3]);
        t2[0] = fma(w4h, Vs[jb + 8u], t2[0]);  t2[1] = fma(w4h, Vs[jb + 9u], t2[1]);
        t2[2] = fma(w4h, Vs[jb + 10u], t2[2]); t2[3] = fma(w4h, Vs[jb + 11u], t2[3]);
        t3[0] = fma(w4h, Vs[jb + 12u], t3[0]); t3[1] = fma(w4h, Vs[jb + 13u], t3[1]);
        t3[2] = fma(w4h, Vs[jb + 14u], t3[2]); t3[3] = fma(w4h, Vs[jb + 15u], t3[3]);
      }
      o0[0] += vec4<f32>(t0[0]); o0[1] += vec4<f32>(t0[1]); o0[2] += vec4<f32>(t0[2]); o0[3] += vec4<f32>(t0[3]);
      o1[0] += vec4<f32>(t1[0]); o1[1] += vec4<f32>(t1[1]); o1[2] += vec4<f32>(t1[2]); o1[3] += vec4<f32>(t1[3]);
      o2[0] += vec4<f32>(t2[0]); o2[1] += vec4<f32>(t2[1]); o2[2] += vec4<f32>(t2[2]); o2[3] += vec4<f32>(t2[3]);
      o3[0] += vec4<f32>(t3[0]); o3[1] += vec4<f32>(t3[1]); o3[2] += vec4<f32>(t3[2]); o3[3] += vec4<f32>(t3[3]);
      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }
    workgroupBarrier();
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    O[q_base + 0u] = vec4<f16>(o0[0] * inv_l);  O[q_base + 1u] = vec4<f16>(o0[1] * inv_l);
    O[q_base + 2u] = vec4<f16>(o0[2] * inv_l);  O[q_base + 3u] = vec4<f16>(o0[3] * inv_l);
    O[q_base + 4u] = vec4<f16>(o1[0] * inv_l);  O[q_base + 5u] = vec4<f16>(o1[1] * inv_l);
    O[q_base + 6u] = vec4<f16>(o1[2] * inv_l);  O[q_base + 7u] = vec4<f16>(o1[3] * inv_l);
    O[q_base + 8u] = vec4<f16>(o2[0] * inv_l);  O[q_base + 9u] = vec4<f16>(o2[1] * inv_l);
    O[q_base + 10u] = vec4<f16>(o2[2] * inv_l); O[q_base + 11u] = vec4<f16>(o2[3] * inv_l);
    O[q_base + 12u] = vec4<f16>(o3[0] * inv_l); O[q_base + 13u] = vec4<f16>(o3[1] * inv_l);
    O[q_base + 14u] = vec4<f16>(o3[2] * inv_l); O[q_base + 15u] = vec4<f16>(o3[3] * inv_l);
  }
}

// ---------------- D = 128 (32 vec4<f16>/row, Bc = 16 keys/tile!) ----------------
@compute @workgroup_size(64)
fn fa2_f16_d128(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let bh = wgid.z;
  let tid = lid.x;
  let q_idx = wgid.x * 64u + tid;
  let valid_q = q_idx < fp.seq_q;

  let gqa = max(fp.gqa_ratio, 1u);
  let kv_bh = bh / gqa;
  let kv_s = select(fp.kv_stride, fp.seq_k, fp.kv_stride == 0u);
  let q_base = (bh * fp.seq_q + min(q_idx, fp.seq_q - 1u)) * 32u;
  let kv_bh_base = kv_bh * kv_s * 32u;

  let z4 = vec4<f32>(0.0);
  let z4h = vec4<f16>(0.0h);
  let sc_h = f16(fp.scale);
  var qv: array<vec4<f16>, 32>;
  var ov: array<vec4<f32>, 32>;
  for (var i: u32 = 0u; i < 32u; i = i + 1u) {
    qv[i] = select(z4h, Q[q_base + i] * sc_h, valid_q);
    ov[i] = z4;
  }

  var m_i: f32 = -3.402823e38;
  var l_i: f32 = 0.0;

  let my_vis_k = select(0u, visible_k_count(q_idx), valid_q);
  let max_q_in_wg = min((wgid.x + 1u) * 64u, fp.seq_q) - 1u;
  let k_limit = visible_k_count(max_q_in_wg);
  let num_k_tiles = (k_limit + 15u) >> 4u;

  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k_base_idx = kt * 16u;
    // Coalesced load of 16x128 K and V tiles (64 threads x 8 vec4<f16> = 512 vec4<f16>)
    for (var p: u32 = 0u; p < 8u; p = p + 1u) {
      let elem = tid + p * 64u;
      let kr = elem >> 5u;
      let d4 = elem & 31u;
      let k_row = k_base_idx + kr;
      let valid_k = k_row < fp.seq_k;
      let kv_off = kv_bh_base + min(k_row, fp.seq_k - 1u) * 32u + d4;
      Ks[elem] = select(z4h, K[kv_off], valid_k);
      Vs[elem] = select(z4h, V[kv_off], valid_k);
    }
    workgroupBarrier();

    if (valid_q && k_base_idx < my_vis_k) {
      let active_cols = min(16u, my_vis_k - k_base_idx);
      var scores: array<f32, 16>;
      var m_blk: f32 = -3.402823e38;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let jb = j * 32u;
        var s_h: f16 = 0.0h;
        for (var d: u32 = 0u; d < 32u; d = d + 1u) {
          s_h = s_h + dot(qv[d], Ks[jb + d]);
        }
        let s = f32(s_h);
        scores[j] = s;
        m_blk = max(m_blk, s);
      }
      let m_new = max(m_i, m_blk);
      let alpha = exp(m_i - m_new);
      var tv: array<vec4<f16>, 32>;
      for (var d: u32 = 0u; d < 32u; d = d + 1u) {
        ov[d] = ov[d] * alpha;
        tv[d] = z4h;
      }
      var l_blk: f32 = 0.0;
      for (var j: u32 = 0u; j < active_cols; j = j + 1u) {
        let w = exp(scores[j] - m_new);
        l_blk = l_blk + w;
        let jb = j * 32u;
        let w4h = vec4<f16>(f16(w));
        for (var d: u32 = 0u; d < 32u; d = d + 1u) {
          tv[d] = fma(w4h, Vs[jb + d], tv[d]);
        }
      }
      for (var d: u32 = 0u; d < 32u; d = d + 1u) {
        ov[d] = ov[d] + vec4<f32>(tv[d]);
      }
      l_i = l_i * alpha + l_blk;
      m_i = m_new;
    }
    workgroupBarrier();
  }

  if (valid_q) {
    let inv_l = select(0.0, 1.0 / l_i, l_i > 0.0);
    for (var d: u32 = 0u; d < 32u; d = d + 1u) {
      O[q_base + d] = vec4<f16>(ov[d] * inv_l);
    }
  }
}
