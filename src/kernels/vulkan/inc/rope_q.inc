layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;
layout(std430, set=0, binding=3) buffer B3 { uint w[]; } b3;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"


#include "inc/io_b3.inc"

#include "inc/rope_math.inc"

void main() {
  uint x = gl_GlobalInvocationID.x;
  uint row = gl_GlobalInvocationID.y;
  uint n = pc.p[0], nh = pc.p[1], hd = pc.p[2];
  uint half_d = hd / 2u;
  if (x >= nh * half_d || row >= n) return;
  uint h = x / half_d, i = x % half_d;
  uint step = KSTEP;
  uint at = (row * nh + h) * hd + (KD);
  float a = ldf_b0(pc.o[0] + at * 4u);
  float b = ldf_b0(pc.o[0] + (at + step) * 4u);
  float f = ldf_b2(pc.o[2] + i * 4u);
  uint pos = ld32_b3(pc.o[3] + row * 4u);
  vec2 r = rot_pair(a, b, f, pos);
  stf_b1(pc.o[1] + at * 4u, r.x);
  stf_b1(pc.o[1] + (at + step) * 4u, r.y);
}

