float g_cq = uintBitsToFloat(0x3f22f983u);
float g_c1 = uintBitsToFloat(0xbfc90fd8u);
float g_c2 = uintBitsToFloat(0xb4a8885au);
float g_c3 = uintBitsToFloat(0xa7c234c4u);
float g_cp1 = uintBitsToFloat(0x37cc730bu);
float g_cp2 = uintBitsToFloat(0xbab6036eu);
float g_cp3 = uintBitsToFloat(0x3d2aaa9eu);
float g_cp4 = uintBitsToFloat(0xbf000000u);
float g_cp5 = uintBitsToFloat(0x3f800000u);
float g_sp1 = uintBitsToFloat(0x363e9ddeu);
float g_sp2 = uintBitsToFloat(0xb95035ddu);
float g_sp3 = uintBitsToFloat(0x3c0888cdu);
float g_sp4 = uintBitsToFloat(0xbe2aaaabu);
vec2 np_cos_sin(float x) {
  precise float q = roundEven(x * g_cq);
  precise float r = fma(q, g_c1, x);
  r = fma(q, g_c2, r);
  r = fma(q, g_c3, r);
  precise float r2 = r * r;
  precise float cp = fma(g_cp1, r2, g_cp2);
  cp = fma(cp, r2, g_cp3);
  cp = fma(cp, r2, g_cp4);
  cp = fma(cp, r2, g_cp5);
  precise float sp = fma(g_sp1, r2, g_sp2);
  sp = fma(sp, r2, g_sp3);
  sp = fma(sp, r2, g_sp4);
  sp = sp * r2;
  sp = fma(sp, r, r);
  int iq = int(q), ic = iq + 1;
  float s = (iq & 1) == 0 ? sp : cp;
  float c = (ic & 1) == 0 ? sp : cp;
  if ((iq & 2) == 2) s = -s;
  if ((ic & 2) == 2) c = -c;
  return vec2(c, s);
}
vec2 rot_pair(float a, float b, float f, uint pos) {
  vec2 cs = np_cos_sin(float(pos) * f);
  precise float x = a * cs.x - b * cs.y;
  precise float y = a * cs.y + b * cs.x;
  return vec2(x, y);
}
