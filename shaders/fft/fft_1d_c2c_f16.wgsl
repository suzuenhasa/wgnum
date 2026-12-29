enable f16;
// ============================================================================
// wgFFT — Half-Precision Complex 1D C2C FFT (shader-f16, N = 2..2048)
// ============================================================================
// Optional feature-gated module (`device.features.has("shader-f16")`).
// Stores complex signals as `vec2<f16>` in VRAM & SMEM (8 KiB < 16 KiB -> 2x
// bandwidth efficiency!), evaluates butterfly rotations in `f32` to prevent
// intermediate precision drift, and linearizes workgroup_id.xy for >65,535 batches.
// ============================================================================

struct FftF16Params {
  n: u32,
  log2_n: u32,
  batch: u32,
  inverse: u32, // 0 = forward (-2*pi), 1 = inverse (+2*pi, scaled by 1/N)
}

@group(0) @binding(0) var<uniform> fp: FftF16Params;
@group(0) @binding(1) var<storage, read> src: array<vec2<f16>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec2<f16>>;

var<workgroup> sm_data: array<vec2<f16>, 2048>; // 8,192 B (< 16 KiB WebGPU baseline!)

const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(256)
fn fft_1d_f16_smem(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let b = wid.y * nwg.x + wid.x;
  if (b >= fp.batch) { return; }
  let N = fp.n;
  let log2_n = fp.log2_n;
  let tid = lid.x;
  let base = b * N;
  let shift = 32u - log2_n;

  // Bit-reversal load into FP16 SMEM
  var idx = tid;
  while (idx < N) {
    let rev = reverseBits(idx) >> shift;
    sm_data[rev] = src[base + idx];
    idx = idx + 256u;
  }
  workgroupBarrier();

  let dir_sign = select(-1.0, 1.0, fp.inverse != 0u);
  let half_n = N >> 1u;

  for (var s: u32 = 0u; s < log2_n; s = s + 1u) {
    let half_m = 1u << s;
    let m = half_m << 1u;
    let ang_step = dir_sign * TWO_PI / f32(m);

    var bf = tid;
    while (bf < half_n) {
      let k = bf & (half_m - 1u);
      let grp = bf >> s;
      let i0 = grp * m + k;
      let i1 = i0 + half_m;

      let ang = ang_step * f32(k);
      let wr = cos(ang);
      let wi = sin(ang);

      let u = vec2<f32>(sm_data[i0]);
      let v = vec2<f32>(sm_data[i1]);
      let tr = v.x * wr - v.y * wi;
      let ti = v.x * wi + v.y * wr;

      sm_data[i0] = vec2<f16>(f16(u.x + tr), f16(u.y + ti));
      sm_data[i1] = vec2<f16>(f16(u.x - tr), f16(u.y - ti));
      bf = bf + 256u;
    }
    workgroupBarrier();
  }

  let scale = select(1.0, 1.0 / f32(N), fp.inverse != 0u);
  idx = tid;
  while (idx < N) {
    let val = vec2<f32>(sm_data[idx]) * scale;
    dst[base + idx] = vec2<f16>(val);
    idx = idx + 256u;
  }
}
