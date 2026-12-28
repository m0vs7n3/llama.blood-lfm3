uint ld32e(uint off) {
  uint q = off >> 2;
  uint sh = (off & 2u) * 8u;
  uint v = b0.w[q] >> sh;
  if (sh != 0u) v |= b0.w[q + 1u] << 16u;
  return v;
}
