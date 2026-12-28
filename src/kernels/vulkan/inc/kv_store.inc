layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;
layout(std430, set=0, binding=3) buffer B3 { uint w[]; } b3;
layout(std430, set=0, binding=4) buffer B4 { uint w[]; } b4;
layout(std430, set=0, binding=5) buffer B5 { uint w[]; } b5;
layout(std430, set=0, binding=6) buffer B6 { uint w[]; } b6;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2_kv.inc"


#include "inc/io_b3_kv.inc"


#include "inc/io_b4.inc"


#include "inc/io_b5.inc"


#include "inc/io_b6.inc"

#include "inc/rope_math.inc"

void main() {
  uint x = gl_GlobalInvocationID.x;
  uint row = gl_GlobalInvocationID.y;
  uint n = pc.p[0], nh = pc.p[1], hd = pc.p[2], head_stride = pc.p[3];
  uint half_d = hd / 2u;
  if (x >= nh * half_d || row >= n) return;
  uint g = x / half_d, i = x % half_d;
  uint step = KSTEP;
  uint d = KD;
  uint src = (row * nh + g) * hd + d;
  float ka = ldf_b0(pc.o[0] + src * 4u);
  float kb = ldf_b0(pc.o[0] + (src + step) * 4u);
  float f = ldf_b4(pc.o[4] + i * 4u);
  uint pos = ld32_b5(pc.o[5] + row * 4u);
  vec2 r = rot_pair(ka, kb, f, pos);
  uint base = ld32_b6(pc.o[6] + row * 4u);
  uint dst = base + g * head_stride + d;
  st16_b2(pc.o[2] + dst * 2u, packHalf2x16(vec2(r.x, 0.0)) & 0xFFFFu);
  st16_b2(pc.o[2] + (dst + step) * 2u, packHalf2x16(vec2(r.y, 0.0)) & 0xFFFFu);
  float va = ldf_b1(pc.o[1] + src * 4u);
  float vb = ldf_b1(pc.o[1] + (src + step) * 4u);
  st16_b3(pc.o[3] + dst * 2u, packHalf2x16(vec2(va, 0.0)) & 0xFFFFu);
  st16_b3(pc.o[3] + (dst + step) * 2u, packHalf2x16(vec2(vb, 0.0)) & 0xFFFFu);
}

