layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"
#include "inc/quant_b1.inc"
void main() {
  uint j = gl_GlobalInvocationID.x;
  uint row = gl_GlobalInvocationID.y;
  uint n = pc.p[0], nrows = pc.p[1], row_bytes = pc.p[2];
  if (j >= n || row >= nrows) return;
  uint tok = ld32_b0(pc.o[0] + row * 4u);
  uint wrow = pc.o[1] + tok * row_bytes;
  uint k = (j / 32u) * 32u;
  uint part = (j % 32u) / 8u;
  vec4 v0, v1;
  EDEC(wrow, k, part, v0, v1);
  float tmp[8] = float[8](v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
  stf_b2(pc.o[2] + (row * n + j) * 4u, tmp[j % 8u]);
}

