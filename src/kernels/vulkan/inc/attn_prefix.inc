layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;

layout(local_size_x = HD, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;
layout(std430, set=0, binding=3) buffer B3 { uint w[]; } b3;
layout(std430, set=0, binding=4) buffer B4 { uint w[]; } b4;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"


#include "inc/io_b3.inc"


#include "inc/io_b4.inc"

shared float qs[16 * 128];
shared float ws[HD * 16];
shared float part_top[256];
shared float part_sum[256];

void main() {
  uint tid = gl_LocalInvocationID.x;
  uint lane = gl_SubgroupInvocationID;
  uint warp = gl_SubgroupID;
  uint W = gl_NumSubgroups;
  uint heads = pc.c[1], kv_heads = pc.c[2], D = pc.c[3], chunk = pc.c[4];
  uint prefix_len = pc.p[0], prefix_cap = pc.p[1], tail_cap = pc.p[2], agent_stride = pc.p[3];
  uint n_prefix_parts = pc.p[4];
  float scale = uintBitsToFloat(pc.p[6]);
  uint pos0 = pc.p[7];
  uint g = 0u, row_slice = 0u;
  uint total = 0u;
  g = gl_WorkGroupID.y;
  row_slice = gl_WorkGroupID.x;
  uint start = gl_WorkGroupID.z * chunk;
  uint nt = start < prefix_len ? min(chunk, prefix_len - start) : 0u;
  total = nt;
  uint startv = start;
  total = total;
  const uint RR = heads / kv_heads;
  uint B = (pc.c[0] == 1u ? 1u : 8u);
  uint M = B * RR;
  const uint P = 16u;
  for (uint first = 0u; first < M; first += P) {
    uint N = min(P, M - first);
    uint qoff[16];
    uint ooff[16];
    uint moff[16];
    uint seenv[16];
    bool okrow[16];
    for (uint r = 0u; r < N; r++) {
      uint rg = first + r;
      uint i = rg % B, h = rg / B;
            i = rg % B; h = rg / B;
      uint globalrow = (row_slice * B + i) * heads + g * RR + h;
      uint outrow = gl_WorkGroupID.z * pc.c[0] * heads + globalrow;
      bool ok = true;
      uint se = total;
      qoff[r] = pc.o[0] + (globalrow * D) * 4u;
      ooff[r] = pc.o[3] + (outrow * D) * 4u;
      moff[r] = pc.o[4] + outrow * 8u;
      seenv[r] = se;
      okrow[r] = ok;
    }
    for (uint i = tid; i < N * D; i += HD) {
      uint r = i / D, c = i % D;
      float val = okrow[r] ? ldf_b0(qoff[r] + c * 4u) : 0.0;
      qs[r * 128u + c] = val;
    }
    barrier();
    float o[16], m[16], z[16], fv[16], s[16];
    for (uint r = 0u; r < N; r++) { o[r] = 0.0; m[r] = uintBitsToFloat(0xFF7FFFFFu); z[r] = 0.0; }
    for (uint t0 = 0u; t0 < total; t0 += HD) {
      uint used = min(HD, total - t0);
      uint t = t0 + tid;
      for (uint r = 0u; r < N; r++) s[r] = 0.0;
      if (tid < used) {
        for (uint c = 0u; c < D; c++) {
          uint koff = pc.o[1] + ((g * prefix_cap + startv) * D) * 2u + (t * D + c) * 2u;
          float kv = unpackHalf2x16(ld16_b1(koff))[0];
          for (uint r = 0u; r < N; r++) s[r] += qs[r * 128u + c] * kv;
        }
      }
      for (uint r = 0u; r < N; r++) {
        bool valid = tid < used && okrow[r] && (t < seenv[r]);
        s[r] = valid ? s[r] * scale : uintBitsToFloat(0xFF7FFFFFu);
        float top = subgroupMax(s[r]);
        if (lane == 0u) part_top[warp * 16u + r] = top;
      }
      barrier();
      for (uint r = 0u; r < N; r++) {
        float old = m[r];
        float nm = old;
        for (uint i = 0u; i < W; i++) nm = max(nm, part_top[i * 16u + r]);
        float f = exp(old - nm);
        m[r] = nm; fv[r] = f;
        float w = s[r] > uintBitsToFloat(0xFF7FFFFFu) ? exp(s[r] - nm) : 0.0;
        ws[tid * 16u + r] = w;
        o[r] *= f;
        float wsum = subgroupAdd(w);
        if (lane == 0u) part_sum[warp * 16u + r] = wsum;
      }
      barrier();
      for (uint r = 0u; r < N; r++) {
        float cs = 0.0;
        for (uint i = 0u; i < W; i++) cs += part_sum[i * 16u + r];
        z[r] = z[r] * fv[r] + cs;
      }
      if (tid < D) {
        for (uint j = 0u; j < used; j++) {
          uint voff = pc.o[2] + ((g * prefix_cap + startv) * D) * 2u + ((t0 + j) * D + tid) * 2u;
          float x = unpackHalf2x16(ld16_b2(voff))[0];
          for (uint r = 0u; r < N; r++) o[r] += ws[j * 16u + r] * x;
        }
      }
      barrier();
    }
    for (uint r = 0u; r < N; r++) {
      if (tid < D) {
                stf_b3(ooff[r] + tid * 4u, o[r]);
        if (tid == 0u) {
          uint mo = moff[r];
          stf_b4(mo, z[r] > 0.0 ? m[r] : uintBitsToFloat(0xFF800000u));
          stf_b4(mo + 4u, z[r]);
        }
      }
    }
    barrier();
  }
}

