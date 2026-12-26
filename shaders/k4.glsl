// Header access for the K4T64 weight layout (see src/tile.hpp)
uint six(uint v, uint s) { return bitfieldExtract(v, int(s), 6); }
// scale and min of block j (0..7) from the header; cheap for a loop counter as well as for a constant
uvec2 scmn(uvec4 h, uint j) {
    const uint v = j < 4 ? h.y : h.z, t = j < 4 ? h.w & 0xffffu : h.w >> 16, i = j & 3, m = (v >> 24) | (t << 8);   // m: 24 bits, min0..3
    return uvec2(six(v, 6 * i), six(m, 6 * i));
}
