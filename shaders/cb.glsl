// Low-bit formats. CB: 0 IQ2_XXS, 1 IQ2_XS, 2 IQ2_S, 3 IQ1_S, 4 IQ3_XXS, 5 IQ3_S, 6 Q3_K, 7 Q2_K, 8 IQ1_M, 9 IQ4_NL, 10 Q8_0 (experts only), 11 NVFP4, 12 Q1_0, 13 Q2_0. Tile layouts "cb0".."cb9", "cb11".."cb13", "k8", see src/tile.hpp. The includer defines WGT (uvec4 array of the
// matrix) and CBB (binding of the code book: 16 bits per entry, 8 weights of 2 bits).
#if CB == 0
const uint CB_D = 256u;
#elif CB == 1
const uint CB_D = 288u;
#elif CB == 2
const uint CB_D = 320u;
#elif CB == 3
const uint CB_D = 192u;
#elif CB == 4
const uint CB_D = 384u;
#elif CB == 5 || CB == 6
const uint CB_D = 432u;
#elif CB == 7
const uint CB_D = 328u;                         // 320 + 16 lines of (d, dmin)
#elif CB == 8
const uint CB_D = 216u;                         // no scale of its own
#elif CB == 9 || CB == 11
const uint CB_D = 568u;
#elif CB == 12
const uint CB_D = 136u;
#elif CB == 13
const uint CB_D = 280u;
#else
const uint CB_D = 1080u;
#endif
const uint CB_LINES = CB_D + 8u;
layout(binding = CBB, std430) readonly buffer GB { uint grid[]; };
uint cb_grid(uint i) { return (grid[i >> 1] >> (16u * (i & 1u))) & 0xffffu; }
// One dword of the finished table: magnitudes of 4 weights as bytes (IQ1: codes 0, 1, 2; IQ4_NL and NVFP4: two signed values)
#if CB <= 3 || CB == 8
#define CB_DW(i) (2u * (i))                                         // 8 weights per entry, two dwords
#if CB == 0
const uint CB_N = 512u;
#elif CB == 1
const uint CB_N = 1024u;
#elif CB == 2
const uint CB_N = 2048u;
#else
const uint CB_N = 4096u;
#endif
uint cb_make(uint k) { const uint e = (cb_grid(k >> 1) >> (8u * (k & 1u))) & 0xffu; uint v = (e | e << 12) & 0x000f000fu; v = (v | v << 6) & 0x03030303u;
#if CB <= 2
    return v * 17u + 0x08080808u + ((v >> 1) & 0x01010101u);        // 8, 25, 43
#else
    return v;
#endif
}
#elif CB == 4 || CB == 5
const uint CB_N = CB == 4 ? 256u : 512u;
uint cb_make(uint k) { const uint e = cb_grid(k), v = (e | e << 8) & 0x00ff00ffu, c = (v | v << 4) & 0x0f0f0f0fu;
#if CB == 4
    return c * 8u + 0x04040404u + ((c & (c >> 1) & (c >> 2)) & 0x01010101u) * 2u;
#else
    return c * 2u + 0x01010101u;
#endif
}
#else
const uint CB_N = 256u;
uint cb_make(uint k) { return cb_grid(k); }
#endif
#ifdef CB_LUT                                                       // the includer calls cb_fill() first, then barrier()
shared uint cb_lut[CB_N];
void cb_fill(uint lane, uint lanes) { for (uint i = lane; i < CB_N; i += lanes) cb_lut[i] = cb_make(i); }
#define CB_GET(k) cb_lut[k]
#else
#define CB_GET(k) cb_make(k)
#endif
uint cb_neg4(uint v, uint s) { const uint m = ((s & 15u) * 0x00204081u) & 0x01010101u; return (v ^ (m * 255u)) + m; }                                     // 4 sign bits, v > 0
#if CB <= 3 || CB == 8
uvec2 cb_codes(uint i) { return uvec2(CB_GET(2u * i), CB_GET(2u * i + 1u)); }
#endif
uvec2 cb_signed(uvec2 v, uint s) { return uvec2(cb_neg4(v.x, s), cb_neg4(v.y, s >> 4)); }
uint cb_parity(uint s) { return s | (uint(bitCount(s)) & 1u) << 7; }
uint cb_2bit(uint c) { const uint v = (c | c << 12) & 0x000f000fu; return (v | v << 6) & 0x03030303u; }                                                     // 8 bits -> 4 codes as bytes
#if CB == 9 || CB == 11
uint cb_pair(uint c) { return CB_GET(c & 255u) | CB_GET(c >> 8) << 16; }                                                                                     // 4 codes -> 4 values
#endif
// 32 weights: block j (0..7) of super-block line o, row. Weight = byte * s.x + m.x (first 16) or byte * s.y + m.y (last 16); m is used by CB 3 and 7 only.
#define CB_BLOCK(o, row, j, w0, w1, s, m) \
    uvec4 w0, w1; vec2 s; vec2 m = vec2(0.0); { const uint cb_dw = WGT[(o) + CB_D + ((row) >> 3)][((row) >> 1) & 3u]; const float cb_d = unpackHalf2x16(cb_dw >> (16u * ((row) & 1u))).x; CB_BODY(o, row, j, w0, w1, s, m) }
#if CB == 0
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; const uint ix = ((j) & 1u) == 0u ? q.x : q.z, sg = ((j) & 1u) == 0u ? q.y : q.w; s = vec2(cb_d * (0.125 + 0.25 * float(sg >> 28))); \
    [[unroll]] for (uint l = 0; l < 4; l++) { const uvec2 v = cb_signed(cb_codes((ix >> (8u * l)) & 255u), cb_parity((sg >> (7u * l)) & 127u)); if (l < 2) { w0[2 * l] = v.x; w0[2 * l + 1] = v.y; } else { w1[2 * l - 4] = v.x; w1[2 * l - 3] = v.y; } }
#elif CB == 1
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)], sq = WGT[(o) + 256u + ((row) >> 1)]; const uint sb = sq[((row) & 1u) * 2u + ((j) >> 2)] >> (8u * ((j) & 3u)); s = cb_d * (0.125 + 0.25 * vec2(float(sb & 15u), float((sb >> 4) & 15u))); \
    [[unroll]] for (uint l = 0; l < 4; l++) { const uint h = (q[((j) & 1u) * 2u + (l >> 1)] >> (16u * (l & 1u))) & 0xffffu; const uvec2 v = cb_signed(cb_codes(h & 511u), cb_parity(h >> 9)); if (l < 2) { w0[2 * l] = v.x; w0[2 * l + 1] = v.y; } else { w1[2 * l - 4] = v.x; w1[2 * l - 3] = v.y; } }
#elif CB == 2
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uint ix = WGT[(o) + ((j) >> 2) * 64u + (row)][(j) & 3u], sg = WGT[(o) + 128u + ((j) >> 2) * 64u + (row)][(j) & 3u]; const uvec4 x = WGT[(o) + 256u + (row)]; \
    const uint qh = (x[(j) >> 2] >> (8u * ((j) & 3u))) & 255u, sb = x[2u + ((j) >> 2)] >> (8u * ((j) & 3u)); s = cb_d * (0.125 + 0.25 * vec2(float(sb & 15u), float((sb >> 4) & 15u))); \
    [[unroll]] for (uint l = 0; l < 4; l++) { const uvec2 v = cb_signed(cb_codes(((ix >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u)), (sg >> (8u * l)) & 255u); if (l < 2) { w0[2 * l] = v.x; w0[2 * l + 1] = v.y; } else { w1[2 * l - 4] = v.x; w1[2 * l - 3] = v.y; } }
#elif CB == 3
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uint ix = WGT[(o) + ((j) >> 2) * 64u + (row)][(j) & 3u], h = (WGT[(o) + 128u + (row)][(j) >> 1] >> (16u * ((j) & 1u))) & 0xffffu; s = vec2(cb_d * float(2u * ((h >> 12) & 7u) + 1u)); m = vec2(s.x * ((h & 0x8000u) != 0u ? -1.125 : -0.875)); \
    [[unroll]] for (uint l = 0; l < 4; l++) { const uvec2 v = cb_codes(((ix >> (8u * l)) & 255u) | ((h >> (3u * l)) & 7u) << 8); if (l < 2) { w0[2 * l] = v.x; w0[2 * l + 1] = v.y; } else { w1[2 * l - 4] = v.x; w1[2 * l - 3] = v.y; } }
#elif CB == 4
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; const uint sg = WGT[(o) + 256u + ((j) >> 2) * 64u + (row)][(j) & 3u]; s = vec2(cb_d * (0.25 + 0.5 * float(sg >> 28))); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = cb_neg4(CB_GET((q[((j) & 1u) * 2u + (l >> 2)] >> (8u * (l & 3u))) & 255u), cb_parity((sg >> (7u * (l >> 1))) & 127u) >> (4u * (l & 1u))); if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 5
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; const uint sg = WGT[(o) + 256u + ((j) >> 2) * 64u + (row)][(j) & 3u], t0 = (row) * 3u + ((j) >> 2), t1 = (row) * 3u + 2u; \
    const uint qh = WGT[(o) + 384u + (t0 >> 2)][t0 & 3u] >> (8u * ((j) & 3u)); s = vec2(cb_d * float(1u + 2u * ((WGT[(o) + 384u + (t1 >> 2)][t1 & 3u] >> (4u * (j))) & 15u))); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = cb_neg4(CB_GET(((q[((j) & 1u) * 2u + (l >> 2)] >> (8u * (l & 3u))) & 255u) | ((qh >> l) & 1u) << 8), sg >> (4u * l)); if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 6
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; const uint hb = WGT[(o) + 256u + ((j) >> 2) * 64u + (row)][(j) & 3u], t0 = (row) * 3u + ((j) >> 2), t1 = (row) * 3u + 2u; \
    const uint sl = WGT[(o) + 384u + (t0 >> 2)][t0 & 3u] >> (8u * ((j) & 3u)), sh = WGT[(o) + 384u + (t1 >> 2)][t1 & 3u] >> (4u * (j)); s = cb_d * (vec2(float((sl & 15u) | (sh & 3u) << 4), float(((sl >> 4) & 15u) | ((sh >> 2) & 3u) << 4)) - 32.0); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = ((cb_2bit((q[((j) & 1u) * 2u + (l >> 2)] >> (8u * (l & 3u))) & 255u) | (((((hb >> (4u * l)) & 15u) * 0x00204081u) & 0x01010101u) << 2)) + 0x7c7c7c7cu) ^ 0x80808080u; if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 7
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; const uint sc = WGT[(o) + 256u + (row)][(j) >> 1] >> (16u * ((j) & 1u)); const vec2 dm = unpackHalf2x16(WGT[(o) + 320u + ((row) >> 2)][(row) & 3u]); \
    s = dm.x * vec2(float(sc & 15u), float((sc >> 8) & 15u)); m = -dm.y * vec2(float((sc >> 4) & 15u), float((sc >> 12) & 15u)); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = cb_2bit((q[((j) & 1u) * 2u + (l >> 2)] >> (8u * (l & 3u))) & 255u); if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 8
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uint ix = WGT[(o) + ((j) >> 2) * 64u + (row)][(j) & 3u], h = WGT[(o) + 128u + (row)][(j) >> 1] >> (16u * ((j) & 1u)); const uvec4 zz = WGT[(o) + 192u + ((row) >> 1)]; const uvec2 z = ((row) & 1u) == 0u ? zz.xy : zz.zw; \
    const uint z3 = z[(j) >> 2] >> (16u * (((j) >> 1) & 1u) + 6u * ((j) & 1u)); const float d1 = unpackHalf2x16(((z.x >> 12) & 0xfu) | ((z.x >> 24) & 0xf0u) | ((z.y >> 4) & 0xf00u) | ((z.y >> 16) & 0xf000u)).x * 0.125; s = d1 * vec2(float(2u * (z3 & 7u) + 1u), float(2u * ((z3 >> 3) & 7u) + 1u)); \
    [[unroll]] for (uint l = 0; l < 4; l++) { const uint hn = (h >> (4u * l)) & 15u; const uvec2 v = (cb_codes(((ix >> (8u * l)) & 255u) | (hn & 7u) << 8) * 8u + ((hn & 8u) != 0u ? 0x77777777u : 0x79797979u)) ^ 0x80808080u; if (l < 2) { w0[2 * l] = v.x; w0[2 * l + 1] = v.y; } else { w1[2 * l - 4] = v.x; w1[2 * l - 3] = v.y; } }
#elif CB == 12
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uint bi = WGT[(o) + ((j) >> 2) * 64u + (row)][(j) & 3u]; s = vec2(unpackHalf2x16(WGT[(o) + 128u + ((row) >> 2)][(row) & 3u])[(j) >> 2]); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = 0xffffffffu ^ (((((bi >> (4u * l)) & 15u) * 0x00204081u) & 0x01010101u) * 0xfeu); if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 13
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + ((j) >> 1) * 64u + (row)]; s = vec2(unpackHalf2x16(WGT[(o) + 256u + ((row) >> 1)][((row) & 1u) * 2u + ((j) >> 2)])[((j) >> 1) & 1u]); \
    [[unroll]] for (uint l = 0; l < 8; l++) { const uint v = (cb_2bit((q[((j) & 1u) * 2u + (l >> 2)] >> (8u * (l & 3u))) & 255u) + 0x7f7f7f7fu) ^ 0x80808080u; if (l < 4) w0[l] = v; else w1[l - 4] = v; }
#elif CB == 11
float cb_e4m3(uint x) { x &= 255u; if (x == 0u || x == 0x7fu) return 0.0; const uint e = (x >> 3) & 15u, f = x & 7u; return 0.5 * (e == 0u ? float(f) / 512.0 : uintBitsToFloat(((e + 120u) << 23) | (f << 20))); }
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + 64u + (j) * 64u + (row)]; const uint sc = WGT[(o) + (row)][(j) >> 1] >> (16u * ((j) & 1u)); s = vec2(cb_e4m3(sc), cb_e4m3(sc >> 8)); \
    [[unroll]] for (uint l = 0; l < 4; l++) { w0[l] = cb_pair((q[l >> 1] >> (16u * (l & 1u))) & 0xffffu); w1[l] = cb_pair((q[2u + (l >> 1)] >> (16u * (l & 1u))) & 0xffffu); }
#elif CB == 9
#define CB_BODY(o, row, j, w0, w1, s, m) \
    const uvec4 q = WGT[(o) + 64u + (j) * 64u + (row)]; s = vec2(unpackHalf2x16(WGT[(o) + (row)][(j) >> 1] >> (16u * ((j) & 1u))).x); \
    [[unroll]] for (uint l = 0; l < 4; l++) { w0[l] = cb_pair((q[l >> 1] >> (16u * (l & 1u))) & 0xffffu); w1[l] = cb_pair((q[2u + (l >> 1)] >> (16u * (l & 1u))) & 0xffffu); }
#else
#define CB_BODY(o, row, j, w0, w1, s, m) \
    w0 = WGT[(o) + 64u + (j) * 128u + (row)]; w1 = WGT[(o) + 128u + (j) * 128u + (row)]; s = vec2(unpackHalf2x16(WGT[(o) + (row)][(j) >> 1] >> (16u * ((j) & 1u))).x);
#endif
