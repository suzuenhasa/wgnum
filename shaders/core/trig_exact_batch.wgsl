// ============================================================================
// wgnum Core — Batch Exact Trigonometry Compute Kernels (24-bit f32 & 48-bit df64)
// Prepends: `core/df64.wgsl`, `core/trig_exact.wgsl`, `core/df64_trig.wgsl`.
// All entry points use 2D grid linearization (supports > 16M elements) and <= 3
// storage buffers per stage for 100% baseline WebGPU portability.
// ============================================================================

struct TrigBatchParams {
  n: u32,
  _p0: u32,
  u0: f32, // runtime 0.0 for df_init anti-reassociation guard
  u1: f32, // runtime 1.0
}

@group(0) @binding(0) var<uniform> tp: TrigBatchParams;
@group(0) @binding(1) var<storage, read> in_f32_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_f32_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_v2: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> in_df_a: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> in_df_b: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> out_v4: array<vec4<f32>>;

@compute @workgroup_size(256)
fn trig_f32_sincos(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  trig_init(tp.u0);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  out_v2[i] = sincos_exact(in_f32_a[i]);
}

@compute @workgroup_size(256)
fn trig_f32_atan2(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  trig_init(tp.u0);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  out_f32[i] = atan2_exact(in_f32_a[i], in_f32_b[i]);
}

@compute @workgroup_size(256)
fn trig_f32_asin_acos(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  trig_init(tp.u0);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  let x = in_f32_a[i];
  out_v2[i] = vec2<f32>(asin_exact(x), acos_exact(x));
}

@compute @workgroup_size(256)
fn trig_df64_sincos(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  df_init(tp.u0, tp.u1);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  out_v4[i] = df_sincos(in_df_a[i]);
}

@compute @workgroup_size(256)
fn trig_df64_atan2(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  df_init(tp.u0, tp.u1);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  out_v2[i] = df_atan2(in_df_a[i], in_df_b[i]);
}

@compute @workgroup_size(256)
fn trig_df64_asin_acos(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  df_init(tp.u0, tp.u1);
  let i = (wid.y * nwg.x + wid.x) * 256u + lid.x;
  if (i >= tp.n) { return; }
  let x = in_df_a[i];
  out_v4[i] = vec4<f32>(df_asin(x), df_acos(x));
}
