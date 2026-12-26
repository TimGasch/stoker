// 4-bit key/value cache: Walsh-Hadamard rotation of the 256 values of a head, then 16 Lloyd-Max levels of a unit Gaussian per value and one
// scale per 64 values. 34 dwords per head and position: 32 of codes (value d in nibble d % 8 of dword d / 8), 2 of f16 scales.
// The rotation is its own inverse and keeps dot products, so queries are rotated too and only the attention output is rotated back.
const uint KVW = 34;
const float LV[8] = {0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326};
// x holds 4 values per lane of a 64-lane subgroup; any assignment of the 8 index bits to lanes and components gives the same transform
vec4 wht(vec4 x, uint l) {
    [[unroll]] for (uint m = 1; m < 64; m <<= 1) { const vec4 o = subgroupShuffleXor(x, m); x = (l & m) == 0 ? x + o : o - x; }
    const vec4 a = vec4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w); return vec4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w) * 0.0625;
}
