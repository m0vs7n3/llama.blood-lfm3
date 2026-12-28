uint ld32_b4(uint off) { uint q = off >> 2; uint sh = (off & 3u) * 8u; uint v = b4.w[q] >> sh; if (sh != 0u) v |= b4.w[q + 1u] << (32u - sh); return v; }
uint ld16_b4(uint off) { return ld32_b4(off) & 0xFFFFu; }
uint ld8_b4(uint off) { return ld32_b4(off) & 0xFFu; }
float ldf_b4(uint off) { return uintBitsToFloat(ld32_b4(off)); }
void st32_b4(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  if (sh == 0u) { b4.w[q] = v; }
  else {
    uint lo = b4.w[q] & ((1u << sh) - 1u);
    b4.w[q] = lo | (v << sh);
    b4.w[q + 1u] = (b4.w[q + 1u] & ~((1u << sh) - 1u)) | (v >> (32u - sh));
  }
}
void st16_b4(uint off, uint v) {
  uint q = off >> 2; uint sh = (off & 3u) * 8u;
  uint mask = 0xFFFFu << sh;
  b4.w[q] = (b4.w[q] & ~mask) | ((v & 0xFFFFu) << sh);
}
void stf_b4(uint off, float v) { st32_b4(off, floatBitsToUint(v)); }
