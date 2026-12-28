layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = MSX, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"

void main() {
  uint row = gl_WorkGroupID.x;
  uint col = gl_LocalInvocationID.x;
  uint rows = pc.c[0] * pc.c[1];
  uint width = pc.c[3] / 4u;
  uint n_parts = pc.p[5];
  float top = uintBitsToFloat(0xFF7FFFFFu);
  for (uint i = 0u; i < n_parts; i++) {
    uint mo = pc.o[1] + (i * rows + row) * 8u;
    float mm = ldf_b1(mo), zz = ldf_b1(mo + 4u);
    if (zz > 0.0) top = max(top, mm);
  }
  vec4 o = vec4(0.0); float zs = 0.0;
  for (uint i = 0u; i < n_parts; i++) {
    uint mo = pc.o[1] + (i * rows + row) * 8u;
    float mm = ldf_b1(mo), zz = ldf_b1(mo + 4u);
    if (!(zz > 0.0)) continue;
    float f = exp(mm - top);
    uint oo = pc.o[0] + ((i * rows + row) * width + col) * 16u;
    vec4 x = vec4(ldf_b0(oo), ldf_b0(oo+4u), ldf_b0(oo+8u), ldf_b0(oo+12u));
    o += f * x;
    zs += f * zz;
  }
  float inv = zs > 0.0 ? 1.0 / zs : 0.0;
  uint oo = pc.o[2] + (row * width + col) * 16u;
  stf_b2(oo, (o * inv).x); stf_b2(oo+4u, (o * inv).y); stf_b2(oo+8u, (o * inv).z); stf_b2(oo+12u, (o * inv).w);
}

