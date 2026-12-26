// Writes 32 activations for the matrix kernels: 16-bit block fixed point (mv_*, see quant_x.comp) or, with F16, half floats in the
// order mm_wg.comp expects (0 2 4 6 1 3 5 7 in each group of 8). Both take 64 bytes. Needs xb[], xs[] declared by the includer.
layout(constant_id = 9) const uint F16 = 0;
void put_block(uint b, float v[32]) {
    if (F16 != 0) {
        [[unroll]] for (uint k = 0; k < 4; k++) { const uint o = b * 16 + 4 * k, i = 8 * k; xb[o] = packHalf2x16(vec2(v[i], v[i + 2])); xb[o + 1] = packHalf2x16(vec2(v[i + 4], v[i + 6])); xb[o + 2] = packHalf2x16(vec2(v[i + 1], v[i + 3])); xb[o + 3] = packHalf2x16(vec2(v[i + 5], v[i + 7])); }
        return;
    }
    float m = 0.0, s = 0.0;
    [[unroll]] for (uint i = 0; i < 32; i++) { m = max(m, abs(v[i])); s += v[i]; }
    const float inv = m > 0.0 ? 32512.0 / m : 0.0;
    [[unroll]] for (uint k = 0; k < 8; k++) {
        const ivec4 q = ivec4(roundEven(vec4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]) * inv)), h = (q + 128) >> 8, l = q - h * 256;
        const uvec4 a = uvec4(h) & 0xffu, c = uvec4(l) & 0xffu;
        xb[b * 16 + k] = a.x | a.y << 8 | a.z << 16 | a.w << 24;
        xb[b * 16 + 8 + k] = c.x | c.y << 8 | c.z << 16 | c.w << 24;
    }
    xs[b] = vec2(m / 32512.0, s);
}
