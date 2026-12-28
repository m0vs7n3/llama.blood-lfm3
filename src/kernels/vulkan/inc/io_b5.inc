uint ld32_b5(uint off) { uint q = off >> 2; uint sh = (off & 3u) * 8u; uint v = b5.w[q] >> sh; if (sh != 0u) v |= b5.w[q + 1u] << (32u - sh); return v; }
uint ld16_b5(uint off) { return ld32_b5(off) & 0xFFFFu; }
uint ld8_b5(uint off) { return ld32_b5(off) & 0xFFu; }
float ldf_b5(uint off) { return uintBitsToFloat(ld32_b5(off)); }
void st32_b5(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  if (sh == 0u) { b5.w[q] = v; }
  else {
    uint lo = b5.w[q] & ((1u << sh) - 1u);
    b5.w[q] = lo | (v << sh);
    b5.w[q + 1u] = (b5.w[q + 1u] & ~((1u << sh) - 1u)) | (v >> (32u - sh));
  }
}
void st16_b5(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  uint mask = 0xFFFFu << sh;
  b5.w[q] = (b5.w[q] & ~mask) | ((v & 0xFFFFu) << sh);
}
void stf_b5(uint off, float v) { st32_b5(off, floatBitsToUint(v)); }
