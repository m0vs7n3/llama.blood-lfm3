layout(push_constant, std430) uniform PC { uint c[5]; uint p[10]; uint o[8]; } pc;
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(std430, set=0, binding=0) buffer B0 { uint w[]; } b0;
layout(std430, set=0, binding=1) buffer B1 { uint w[]; } b1;
layout(std430, set=0, binding=2) buffer B2 { uint w[]; } b2;

#include "inc/io_b0.inc"


#include "inc/io_b1.inc"


#include "inc/io_b2.inc"
#include "inc/quant_b0.inc"
// Prefill tile: 128 rows x 128 outputs, 256 threads, each 8 rows x 8 outputs over vec4
// k-slices; rows/cols XOR-swizzled in shared memory for conflict-free 128-bit loads.
shared vec4 xs[128 * 8];
shared vec4 ws[128 * 8];
uint swz(uint row) { return ((row & 7u) ^ ((row >> 3) & 7u)) & 7u; }
void main() {
  uint tid = gl_LocalInvocationID.x;
  uint o0 = gl_WorkGroupID.x * 128u;
  uint r0 = gl_WorkGroupID.y * 128u;
  uint n_in = pc.p[0], n_out = pc.p[1], n_rows = pc.p[2], row_bytes = pc.p[3];
  uint tc = tid & 15u, tr = tid >> 4;
  uint xoff = pc.o[1], yoff = pc.o[2];

  float a00 = 0.0; float a01 = 0.0; float a02 = 0.0; float a03 = 0.0; float a04 = 0.0; float a05 = 0.0; float a06 = 0.0; float a07 = 0.0;
  float a10 = 0.0; float a11 = 0.0; float a12 = 0.0; float a13 = 0.0; float a14 = 0.0; float a15 = 0.0; float a16 = 0.0; float a17 = 0.0;
  float a20 = 0.0; float a21 = 0.0; float a22 = 0.0; float a23 = 0.0; float a24 = 0.0; float a25 = 0.0; float a26 = 0.0; float a27 = 0.0;
  float a30 = 0.0; float a31 = 0.0; float a32 = 0.0; float a33 = 0.0; float a34 = 0.0; float a35 = 0.0; float a36 = 0.0; float a37 = 0.0;
  float a40 = 0.0; float a41 = 0.0; float a42 = 0.0; float a43 = 0.0; float a44 = 0.0; float a45 = 0.0; float a46 = 0.0; float a47 = 0.0;
  float a50 = 0.0; float a51 = 0.0; float a52 = 0.0; float a53 = 0.0; float a54 = 0.0; float a55 = 0.0; float a56 = 0.0; float a57 = 0.0;
  float a60 = 0.0; float a61 = 0.0; float a62 = 0.0; float a63 = 0.0; float a64 = 0.0; float a65 = 0.0; float a66 = 0.0; float a67 = 0.0;
  float a70 = 0.0; float a71 = 0.0; float a72 = 0.0; float a73 = 0.0; float a74 = 0.0; float a75 = 0.0; float a76 = 0.0; float a77 = 0.0;
  for (uint k = 0u; k < n_in; k += 32u) {
    for (uint i = 0u; i < 4u; i++) {
      uint idx = tid + i * 256u;
      uint row = idx >> 3;
      uint k4 = idx & 7u;
      uint gr = r0 + row;
      vec4 xv = vec4(0.0);
      if (gr < n_rows) {
        uint q = (xoff + (gr * n_in + k + 4u * k4) * 4u) >> 2;
        xv = vec4(uintBitsToFloat(b1.w[q]), uintBitsToFloat(b1.w[q + 1u]),
                  uintBitsToFloat(b1.w[q + 2u]), uintBitsToFloat(b1.w[q + 3u]));
      }
      xs[row * 8u + (k4 ^ swz(row))] = xv;
    }
    for (uint i = 0u; i < 2u; i++) {
      uint pair = tid + i * 256u;
      uint col = pair >> 2;
      uint part = pair & 3u;
      uint gcol = o0 + col;
      vec4 v0 = vec4(0.0), v1 = vec4(0.0);
      if (gcol < n_out) KDEC(pc.o[0] + gcol * row_bytes, k, part, v0, v1);
      uint sg = swz(col);
      ws[col * 8u + ((2u * part) ^ sg)] = v0;
      ws[col * 8u + ((2u * part + 1u) ^ sg)] = v1;
    }
    barrier();
    for (uint k4 = 0u; k4 < 8u; k4++) {

      vec4 x0 = xs[(tr * 8u + 0u) * 8u + (k4 ^ swz(tr * 8u + 0u))];
      vec4 x1 = xs[(tr * 8u + 1u) * 8u + (k4 ^ swz(tr * 8u + 1u))];
      vec4 x2 = xs[(tr * 8u + 2u) * 8u + (k4 ^ swz(tr * 8u + 2u))];
      vec4 x3 = xs[(tr * 8u + 3u) * 8u + (k4 ^ swz(tr * 8u + 3u))];
      vec4 x4 = xs[(tr * 8u + 4u) * 8u + (k4 ^ swz(tr * 8u + 4u))];
      vec4 x5 = xs[(tr * 8u + 5u) * 8u + (k4 ^ swz(tr * 8u + 5u))];
      vec4 x6 = xs[(tr * 8u + 6u) * 8u + (k4 ^ swz(tr * 8u + 6u))];
      vec4 x7 = xs[(tr * 8u + 7u) * 8u + (k4 ^ swz(tr * 8u + 7u))];
      vec4 w0 = ws[(tc * 8u + 0u) * 8u + (k4 ^ swz(tc * 8u + 0u))];
      vec4 w1 = ws[(tc * 8u + 1u) * 8u + (k4 ^ swz(tc * 8u + 1u))];
      vec4 w2 = ws[(tc * 8u + 2u) * 8u + (k4 ^ swz(tc * 8u + 2u))];
      vec4 w3 = ws[(tc * 8u + 3u) * 8u + (k4 ^ swz(tc * 8u + 3u))];
      vec4 w4 = ws[(tc * 8u + 4u) * 8u + (k4 ^ swz(tc * 8u + 4u))];
      vec4 w5 = ws[(tc * 8u + 5u) * 8u + (k4 ^ swz(tc * 8u + 5u))];
      vec4 w6 = ws[(tc * 8u + 6u) * 8u + (k4 ^ swz(tc * 8u + 6u))];
      vec4 w7 = ws[(tc * 8u + 7u) * 8u + (k4 ^ swz(tc * 8u + 7u))];
      a00 += x0.x * w0.x;
      a01 += x0.x * w1.x;
      a02 += x0.x * w2.x;
      a03 += x0.x * w3.x;
      a04 += x0.x * w4.x;
      a05 += x0.x * w5.x;
      a06 += x0.x * w6.x;
      a07 += x0.x * w7.x;
      a10 += x1.x * w0.x;
      a11 += x1.x * w1.x;
      a12 += x1.x * w2.x;
      a13 += x1.x * w3.x;
      a14 += x1.x * w4.x;
      a15 += x1.x * w5.x;
      a16 += x1.x * w6.x;
      a17 += x1.x * w7.x;
      a20 += x2.x * w0.x;
      a21 += x2.x * w1.x;
      a22 += x2.x * w2.x;
      a23 += x2.x * w3.x;
      a24 += x2.x * w4.x;
      a25 += x2.x * w5.x;
      a26 += x2.x * w6.x;
      a27 += x2.x * w7.x;
      a30 += x3.x * w0.x;
      a31 += x3.x * w1.x;
      a32 += x3.x * w2.x;
      a33 += x3.x * w3.x;
      a34 += x3.x * w4.x;
      a35 += x3.x * w5.x;
      a36 += x3.x * w6.x;
      a37 += x3.x * w7.x;
      a40 += x4.x * w0.x;
      a41 += x4.x * w1.x;
      a42 += x4.x * w2.x;
      a43 += x4.x * w3.x;
      a44 += x4.x * w4.x;
      a45 += x4.x * w5.x;
      a46 += x4.x * w6.x;
      a47 += x4.x * w7.x;
      a50 += x5.x * w0.x;
      a51 += x5.x * w1.x;
      a52 += x5.x * w2.x;
      a53 += x5.x * w3.x;
      a54 += x5.x * w4.x;
      a55 += x5.x * w5.x;
      a56 += x5.x * w6.x;
      a57 += x5.x * w7.x;
      a60 += x6.x * w0.x;
      a61 += x6.x * w1.x;
      a62 += x6.x * w2.x;
      a63 += x6.x * w3.x;
      a64 += x6.x * w4.x;
      a65 += x6.x * w5.x;
      a66 += x6.x * w6.x;
      a67 += x6.x * w7.x;
      a70 += x7.x * w0.x;
      a71 += x7.x * w1.x;
      a72 += x7.x * w2.x;
      a73 += x7.x * w3.x;
      a74 += x7.x * w4.x;
      a75 += x7.x * w5.x;
      a76 += x7.x * w6.x;
      a77 += x7.x * w7.x;
      a00 += x0.y * w0.y;
      a01 += x0.y * w1.y;
      a02 += x0.y * w2.y;
      a03 += x0.y * w3.y;
      a04 += x0.y * w4.y;
      a05 += x0.y * w5.y;
      a06 += x0.y * w6.y;
      a07 += x0.y * w7.y;
      a10 += x1.y * w0.y;
      a11 += x1.y * w1.y;
      a12 += x1.y * w2.y;
      a13 += x1.y * w3.y;
      a14 += x1.y * w4.y;
      a15 += x1.y * w5.y;
      a16 += x1.y * w6.y;
      a17 += x1.y * w7.y;
      a20 += x2.y * w0.y;
      a21 += x2.y * w1.y;
      a22 += x2.y * w2.y;
      a23 += x2.y * w3.y;
      a24 += x2.y * w4.y;
      a25 += x2.y * w5.y;
      a26 += x2.y * w6.y;
      a27 += x2.y * w7.y;
      a30 += x3.y * w0.y;
      a31 += x3.y * w1.y;
      a32 += x3.y * w2.y;
      a33 += x3.y * w3.y;
      a34 += x3.y * w4.y;
      a35 += x3.y * w5.y;
      a36 += x3.y * w6.y;
      a37 += x3.y * w7.y;
      a40 += x4.y * w0.y;
      a41 += x4.y * w1.y;
      a42 += x4.y * w2.y;
      a43 += x4.y * w3.y;
      a44 += x4.y * w4.y;
      a45 += x4.y * w5.y;
      a46 += x4.y * w6.y;
      a47 += x4.y * w7.y;
      a50 += x5.y * w0.y;
      a51 += x5.y * w1.y;
      a52 += x5.y * w2.y;
      a53 += x5.y * w3.y;
      a54 += x5.y * w4.y;
      a55 += x5.y * w5.y;
      a56 += x5.y * w6.y;
      a57 += x5.y * w7.y;
      a60 += x6.y * w0.y;
      a61 += x6.y * w1.y;
      a62 += x6.y * w2.y;
      a63 += x6.y * w3.y;
      a64 += x6.y * w4.y;
      a65 += x6.y * w5.y;
      a66 += x6.y * w6.y;
      a67 += x6.y * w7.y;
      a70 += x7.y * w0.y;
      a71 += x7.y * w1.y;
      a72 += x7.y * w2.y;
      a73 += x7.y * w3.y;
      a74 += x7.y * w4.y;
      a75 += x7.y * w5.y;
      a76 += x7.y * w6.y;
      a77 += x7.y * w7.y;
      a00 += x0.z * w0.z;
      a01 += x0.z * w1.z;
      a02 += x0.z * w2.z;
      a03 += x0.z * w3.z;
      a04 += x0.z * w4.z;
      a05 += x0.z * w5.z;
      a06 += x0.z * w6.z;
      a07 += x0.z * w7.z;
      a10 += x1.z * w0.z;
      a11 += x1.z * w1.z;
      a12 += x1.z * w2.z;
      a13 += x1.z * w3.z;
      a14 += x1.z * w4.z;
      a15 += x1.z * w5.z;
      a16 += x1.z * w6.z;
      a17 += x1.z * w7.z;
      a20 += x2.z * w0.z;
      a21 += x2.z * w1.z;
      a22 += x2.z * w2.z;
      a23 += x2.z * w3.z;
      a24 += x2.z * w4.z;
      a25 += x2.z * w5.z;
      a26 += x2.z * w6.z;
      a27 += x2.z * w7.z;
      a30 += x3.z * w0.z;
      a31 += x3.z * w1.z;
      a32 += x3.z * w2.z;
      a33 += x3.z * w3.z;
      a34 += x3.z * w4.z;
      a35 += x3.z * w5.z;
      a36 += x3.z * w6.z;
      a37 += x3.z * w7.z;
      a40 += x4.z * w0.z;
      a41 += x4.z * w1.z;
      a42 += x4.z * w2.z;
      a43 += x4.z * w3.z;
      a44 += x4.z * w4.z;
      a45 += x4.z * w5.z;
      a46 += x4.z * w6.z;
      a47 += x4.z * w7.z;
      a50 += x5.z * w0.z;
      a51 += x5.z * w1.z;
      a52 += x5.z * w2.z;
      a53 += x5.z * w3.z;
      a54 += x5.z * w4.z;
      a55 += x5.z * w5.z;
      a56 += x5.z * w6.z;
      a57 += x5.z * w7.z;
      a60 += x6.z * w0.z;
      a61 += x6.z * w1.z;
      a62 += x6.z * w2.z;
      a63 += x6.z * w3.z;
      a64 += x6.z * w4.z;
      a65 += x6.z * w5.z;
      a66 += x6.z * w6.z;
      a67 += x6.z * w7.z;
      a70 += x7.z * w0.z;
      a71 += x7.z * w1.z;
      a72 += x7.z * w2.z;
      a73 += x7.z * w3.z;
      a74 += x7.z * w4.z;
      a75 += x7.z * w5.z;
      a76 += x7.z * w6.z;
      a77 += x7.z * w7.z;
      a00 += x0.w * w0.w;
      a01 += x0.w * w1.w;
      a02 += x0.w * w2.w;
      a03 += x0.w * w3.w;
      a04 += x0.w * w4.w;
      a05 += x0.w * w5.w;
      a06 += x0.w * w6.w;
      a07 += x0.w * w7.w;
      a10 += x1.w * w0.w;
      a11 += x1.w * w1.w;
      a12 += x1.w * w2.w;
      a13 += x1.w * w3.w;
      a14 += x1.w * w4.w;
      a15 += x1.w * w5.w;
      a16 += x1.w * w6.w;
      a17 += x1.w * w7.w;
      a20 += x2.w * w0.w;
      a21 += x2.w * w1.w;
      a22 += x2.w * w2.w;
      a23 += x2.w * w3.w;
      a24 += x2.w * w4.w;
      a25 += x2.w * w5.w;
      a26 += x2.w * w6.w;
      a27 += x2.w * w7.w;
      a30 += x3.w * w0.w;
      a31 += x3.w * w1.w;
      a32 += x3.w * w2.w;
      a33 += x3.w * w3.w;
      a34 += x3.w * w4.w;
      a35 += x3.w * w5.w;
      a36 += x3.w * w6.w;
      a37 += x3.w * w7.w;
      a40 += x4.w * w0.w;
      a41 += x4.w * w1.w;
      a42 += x4.w * w2.w;
      a43 += x4.w * w3.w;
      a44 += x4.w * w4.w;
      a45 += x4.w * w5.w;
      a46 += x4.w * w6.w;
      a47 += x4.w * w7.w;
      a50 += x5.w * w0.w;
      a51 += x5.w * w1.w;
      a52 += x5.w * w2.w;
      a53 += x5.w * w3.w;
      a54 += x5.w * w4.w;
      a55 += x5.w * w5.w;
      a56 += x5.w * w6.w;
      a57 += x5.w * w7.w;
      a60 += x6.w * w0.w;
      a61 += x6.w * w1.w;
      a62 += x6.w * w2.w;
      a63 += x6.w * w3.w;
      a64 += x6.w * w4.w;
      a65 += x6.w * w5.w;
      a66 += x6.w * w6.w;
      a67 += x6.w * w7.w;
      a70 += x7.w * w0.w;
      a71 += x7.w * w1.w;
      a72 += x7.w * w2.w;
      a73 += x7.w * w3.w;
      a74 += x7.w * w4.w;
      a75 += x7.w * w5.w;
      a76 += x7.w * w6.w;
      a77 += x7.w * w7.w;
    }
    barrier();
  }
  { uint row = r0 + tr * 8u + 0u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a00);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a01);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a02);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a03);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a04);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a05);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a06);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a07);
    } }
  { uint row = r0 + tr * 8u + 1u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a10);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a11);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a12);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a13);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a14);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a15);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a16);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a17);
    } }
  { uint row = r0 + tr * 8u + 2u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a20);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a21);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a22);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a23);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a24);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a25);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a26);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a27);
    } }
  { uint row = r0 + tr * 8u + 3u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a30);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a31);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a32);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a33);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a34);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a35);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a36);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a37);
    } }
  { uint row = r0 + tr * 8u + 4u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a40);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a41);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a42);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a43);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a44);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a45);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a46);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a47);
    } }
  { uint row = r0 + tr * 8u + 5u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a50);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a51);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a52);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a53);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a54);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a55);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a56);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a57);
    } }
  { uint row = r0 + tr * 8u + 6u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a60);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a61);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a62);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a63);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a64);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a65);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a66);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a67);
    } }
  { uint row = r0 + tr * 8u + 7u;
    if (row < n_rows) {
      uint q0 = (yoff + (row * n_out + o0 + tc * 8u) * 4u) >> 2;
      if (o0 + tc * 8u + 0u < n_out) b2.w[q0 + 0u] = floatBitsToUint(a70);
      if (o0 + tc * 8u + 1u < n_out) b2.w[q0 + 1u] = floatBitsToUint(a71);
      if (o0 + tc * 8u + 2u < n_out) b2.w[q0 + 2u] = floatBitsToUint(a72);
      if (o0 + tc * 8u + 3u < n_out) b2.w[q0 + 3u] = floatBitsToUint(a73);
      if (o0 + tc * 8u + 4u < n_out) b2.w[q0 + 4u] = floatBitsToUint(a74);
      if (o0 + tc * 8u + 5u < n_out) b2.w[q0 + 5u] = floatBitsToUint(a75);
      if (o0 + tc * 8u + 6u < n_out) b2.w[q0 + 6u] = floatBitsToUint(a76);
      if (o0 + tc * 8u + 7u < n_out) b2.w[q0 + 7u] = floatBitsToUint(a77);
    } }
}
