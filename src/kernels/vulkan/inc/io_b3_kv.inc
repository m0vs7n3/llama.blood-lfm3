uint ld32_b3(uint off) { uint q = off >> 2; uint sh = (off & 3u) * 8u; uint v = b3.w[q] >> sh; if (sh != 0u) v |= b3.w[q + 1u] << (32u - sh); return v; }
uint ld16_b3(uint off) { return ld32_b3(off) & 0xFFFFu; }
uint ld8_b3(uint off) { return ld32_b3(off) & 0xFFu; }
float ldf_b3(uint off) { return uintBitsToFloat(ld32_b3(off)); }
void st32_b3(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  if (sh == 0u) { b3.w[q] = v; }
  else {
    uint lo = b3.w[q] & ((1u << sh) - 1u);
    b3.w[q] = lo | (v << sh);
    b3.w[q + 1u] = (b3.w[q + 1u] & ~((1u << sh) - 1u)) | (v >> (32u - sh));
  }
}
void st16_b3(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  uint mask = 0xFFFFu << sh;
  atomicAnd(b3.w[q], ~mask);
  atomicOr(b3.w[q], (v & 0xFFFFu) << sh);
}
void stf_b3(uint off, float v) { st32_b3(off, floatBitsToUint(v)); }
