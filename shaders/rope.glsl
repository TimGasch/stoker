// Rotary embedding of the first `rot` (<= 64) dims, pairs (i, i + rot/2); x = the value of this lane's dim l < 64.
// fr[i] = frequency in revolutions per position as a 32-bit fraction, computed in double precision (write_rope in src/lm.hpp). The integer product
// drops whole revolutions exactly; position * frequency in 32-bit floats is off by up to 0.1 rad at one million positions.
// Needs a buffer with `uint fr[]` and the words img_first, img_n, img_w, img_p0, delta0, delta1,
// h_end, w_end (dwords 3 to 10 of the control block) declared by the includer.
// 3D position (M-RoPE) of cache cell c for frequency i. Text: the cell plus a shift (0 before the first image; negative behind one, since a
// picture of gw x gh tokens advances the position by max(gw, gh) only). Inside the latest picture the frequencies are interleaved between
// time (constant), row and column, as llama.cpp does for this family. Without a picture all the words are 0 and the position is the cell.
uint rope_position(uint c, uint i) {
    if (c < img_first) return c + delta0;
    if (c - img_first >= img_n) return c + delta1;
    if (i % 3u == 1u && i < h_end) return img_p0 + (c - img_first) / img_w;
    if (i % 3u == 2u && i < w_end) return img_p0 + (c - img_first) % img_w;
    return img_p0;
}
float rope(float x, uint l, uint rot, uint cell) {
    const uint h = rot / 2, i = l % h; const float th = float(int(rope_position(cell, i) * fr[i])) * 1.4629180792671596e-9, c = cos(th), s = sin(th), o = subgroupShuffle(x, l < h ? l + h : l < rot ? l - h : l);
    return l < h ? x * c - o * s : l < rot ? x * c + o * s : x;
}
