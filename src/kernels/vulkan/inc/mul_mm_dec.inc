layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = LSX, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"
#include "inc/quant_b0.inc"
void main() {
  uint tid = gl_LocalInvocationID.x;
  uint lane = gl_SubgroupInvocationID;
  uint warp = gl_SubgroupID;
  uint warps = gl_NumSubgroups;
  uint n_in = pc.p[0], n_out = pc.p[1], n_rows = pc.p[2], row_bytes = pc.p[3];
  uint o0 = (gl_WorkGroupID.x * warps + warp) * O0MUL;
  uint part = lane % 4u;
  uint k0 = (lane / 4u) * 32u;
  float acc[ACCN];
  for (int i = 0; i < ACCN; i++) acc[i] = 0.0;
  for (uint k = k0; k < n_in; k += 256u) {
    vec4 v0[NF], v1[NF];
    for (uint f = 0u; f < NFU; f++) {
      KDEC(pc.o[0] + (o0 + f) * row_bytes, k, part, v0[f], v1[f]);
    }
    for (uint a = 0u; a < NA; a++) {
      uint xp = pc.o[1] + (a * n_in + k + 8u * part) * 4u;
      vec4 x0 = vec4(ldf_b1(xp), ldf_b1(xp+4u), ldf_b1(xp+8u), ldf_b1(xp+12u));
      vec4 x1 = vec4(ldf_b1(xp + 16u), ldf_b1(xp + 16u+4u), ldf_b1(xp + 16u+8u), ldf_b1(xp + 16u+12u));
      for (uint f = 0u; f < NFU; f++) {
        float s = dot(v0[f], x0) + dot(v1[f], x1);
        acc[f * STRIDE + a] += s;
      }
    }
  }
  for (uint f = 0u; f < NFU; f++) {
    for (uint a = 0u; a < NA; a++) {
      float s = subgroupAdd(acc[f * STRIDE + a]);
      if (gl_SubgroupInvocationID == 0u)
        stf_b2(pc.o[2] + (a * n_out + o0 + f) * 4u, s);
    }
  }
}

