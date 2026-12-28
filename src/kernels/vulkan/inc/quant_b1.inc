int s8i(uint x) { int v = int(x & 255u); return v >= 128 ? v - 256 : v; }
vec4 codes4(uint c) { return vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float((c >> 24) & 255u)); }
float f16_b1(uint off) { return unpackHalf2x16(ld16_b1(off))[0]; }
void dec_q4_0(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint b = row + (k / 32u) * 18u;
  uint q = b + 2u + 8u * (part & 1u);
  uint sh = 4u * (part / 2u);
  float d = f16_b1(b);
  uint c0 = (ld32_b1(q) >> sh) & 0x0F0F0F0Fu;
  uint c1 = (ld32_b1(q + 4u) >> sh) & 0x0F0F0F0Fu;
  v0 = (codes4(c0) - vec4(8.0)) * d;
  v1 = (codes4(c1) - vec4(8.0)) * d;
}
void dec_q4_1(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint b = row + (k / 32u) * 20u;
  uint q = b + 4u + 8u * (part & 1u);
  uint sh = 4u * (part / 2u);
  float d = f16_b1(b);
  float m = f16_b1(b + 2u);
  uint c0 = (ld32_b1(q) >> sh) & 0x0F0F0F0Fu;
  uint c1 = (ld32_b1(q + 4u) >> sh) & 0x0F0F0F0Fu;
  v0 = codes4(c0) * d + m;
  v1 = codes4(c1) * d + m;
}
void dec_q4_K(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint b = row + (k / 256u) * 144u;
  uint sc = b + 4u;
  uint j = (k % 256u) / 32u;
  uint sh = 4u * (j & 1u);
  uint ls = j < 4u ? (ld8_b1(sc + j) & 63u)
                   : ((ld8_b1(sc + j + 4u) & 15u) | ((ld8_b1(sc + j - 4u) >> 6u) << 4u));
  uint lm = j < 4u ? (ld8_b1(sc + j + 4u) & 63u)
                   : ((ld8_b1(sc + j + 4u) >> 4u) | ((ld8_b1(sc + j) >> 6u) << 4u));
  float d = f16_b1(b) * float(ls);
  float m = f16_b1(b + 2u) * float(lm);
  uint q = b + 16u + 32u * (j / 2u) + 8u * part;
  uint c0 = (ld32_b1(q) >> sh) & 0x0F0F0F0Fu;
  uint c1 = (ld32_b1(q + 4u) >> sh) & 0x0F0F0F0Fu;
  v0 = codes4(c0) * d - m;
  v1 = codes4(c1) * d - m;
}
void dec_q6_K(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint b = row + (k / 256u) * 210u;
  uint hh = (k % 256u) / 128u;
  uint ss = (k % 128u) / 32u;
  uint lshift = 4u * (ss / 2u);
  uint hshift = 2u * ss;
  uint lo = b + 64u * hh + 32u * (ss & 1u) + 8u * part;
  uint hi = b + 128u + 32u * hh + 8u * part;
  float d = f16_b1(b + 208u) * float(s8i(ld8_b1(b + 192u + 8u * hh + 2u * ss + part / 2u)));
  uint c0 = (ld32_b1(lo) >> lshift) & 0x0F0F0F0Fu;
  uint c0h = (ld32_b1(hi) >> hshift) & 0x03030303u;
  uint code8 = (c0 | (c0h << 4u)) ;
  uint c1 = (ld32_b1(lo + 4u) >> lshift) & 0x0F0F0F0Fu;
  uint c1h = (ld32_b1(hi + 4u) >> hshift) & 0x03030303u;
  uint code8b = (c1 | (c1h << 4u));
  v0 = (codes4(code8) - vec4(32.0)) * d;
  v1 = (codes4(code8b) - vec4(32.0)) * d;
}
void dec_q8_0(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint b = row + (k / 32u) * 34u;
  float d = f16_b1(b);
  uint q0 = ld32_b1(b + 2u + 8u * part);
  uint q1 = ld32_b1(b + 6u + 8u * part);
  v0 = vec4(float(s8i(q0)), float(s8i(q0 >> 8u)), float(s8i(q0 >> 16u)), float(s8i(q0 >> 24u))) * d;
  v1 = vec4(float(s8i(q1)), float(s8i(q1 >> 8u)), float(s8i(q1 >> 16u)), float(s8i(q1 >> 24u))) * d;
}
void dec_f16(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint p = row + 2u * (k + 8u * part);
  v0 = vec4(f16_b1(p), f16_b1(p + 2u), f16_b1(p + 4u), f16_b1(p + 6u));
  v1 = vec4(f16_b1(p + 8u), f16_b1(p + 10u), f16_b1(p + 12u), f16_b1(p + 14u));
}
float bf16_b1(uint off) { return uintBitsToFloat(ld16_b1(off) << 16u); }
void dec_bf16(uint row, uint k, uint part, out vec4 v0, out vec4 v1) {
  uint p = row + 2u * (k + 8u * part);
  v0 = vec4(bf16_b1(p), bf16_b1(p + 2u), bf16_b1(p + 4u), bf16_b1(p + 6u));
  v1 = vec4(bf16_b1(p + 8u), bf16_b1(p + 10u), bf16_b1(p + 12u), bf16_b1(p + 14u));
}
