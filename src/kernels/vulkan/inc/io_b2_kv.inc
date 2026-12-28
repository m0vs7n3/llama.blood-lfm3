uint ld32_b2(uint off) { uint q = off >> 2; uint sh = (off & 3u) * 8u; uint v = b2.w[q] >> sh; if (sh != 0u) v |= b2.w[q + 1u] << (32u - sh); return v; }
uint ld16_b2(uint off) { return ld32_b2(off) & 0xFFFFu; }
uint ld8_b2(uint off) { return ld32_b2(off) & 0xFFu; }
float ldf_b2(uint off) { return uintBitsToFloat(ld32_b2(off)); }
void st32_b2(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  if (sh == 0u) { b2.w[q] = v; }
  else {
    uint lo = b2.w[q] & ((1u << sh) - 1u);
    b2.w[q] = lo | (v << sh);
    b2.w[q + 1u] = (b2.w[q + 1u] & ~((1u << sh) - 1u)) | (v >> (32u - sh));
  }
}
void st16_b2(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  uint mask = 0xFFFFu << sh;
  atomicAnd(b2.w[q], ~mask);
  atomicOr(b2.w[q], (v & 0xFFFFu) << sh);
}
void stf_b2(uint off, float v) { st32_b2(off, floatBitsToUint(v)); }
