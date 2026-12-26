// Rotary embedding of the first `rot` (<= 64) dims, pairs (i, i + rot/2); x = the value of this lane's dim l < 64.
// fr[i] = frequency in revolutions per position as a 32-bit fraction, computed in double precision (write_rope in src/lm.hpp). The integer product
// drops whole revolutions exactly; position * frequency in 32-bit floats is off by up to 0.1 rad at one million positions.
// Needs a buffer with `uint fr[]` declared by the includer.
float rope(float x, uint l, uint rot, uint position) {
    const uint h = rot / 2, i = l % h; const float th = float(int(position * fr[i])) * 1.4629180792671596e-9, c = cos(th), s = sin(th), o = subgroupShuffle(x, l < h ? l + h : l < rot ? l - h : l);
    return l < h ? x * c - o * s : l < rot ? x * c + o * s : x;
}
