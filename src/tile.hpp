// Lossless repacking of Q4_K into the engine's own layout "K4T64".
// 64 rows form a tile. Per super-block (256 weights) a row owns 9 uvec4: one header and one per 32 weights. The uvec4 of the 64
// rows lie next to each other, so a 64-wide subgroup reads 1024 contiguous bytes per load. Size is the same as in GGUF (144 bytes).
//   header.x = d (f16) | dmin (f16) << 16
//   header.y, header.z = low 32 bits, header.w = high 16 bits (low half, high half) of two 48-bit strings, one per 4 blocks:
//                        scale0..3 then min0..3, 6 bits each
//   codes: byte k of dword j (j = 0..3) holds weight 8j+k in the low and weight 8j+4+k in the high nibble
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
namespace rx {
constexpr uint32_t TILE = 64;
constexpr size_t k4t64_bytes(uint64_t rows, uint64_t cols) { return size_t((rows + TILE - 1) / TILE * TILE * (cols / 256) * 144); }
void k4t64_pack(const uint8_t* src, uint64_t rows, uint64_t cols, uint32_t* dst);          // src: GGUF Q4_K rows
void k4t64_unpack_row(const uint32_t* tiled, uint64_t row, uint64_t cols, float* dst);     // for tests
// K5T64 (Q5_K): K4T64 plus two lines with the fifth bits: 32 bits per block of 32 weights, bit 8k+g belongs to byte k of group g. 176 bytes, as in GGUF.
// K40T64 (Q4_0): K4T64 whose header line holds eight f16 scales, one per block of 32; weight = scale * (code - 8). 144 bytes, as in GGUF.
// K8T64 (Q8_0): header line with eight f16 scales, then 16 lines of signed bytes in natural order. 272 bytes, as in GGUF.
// KXT64 (IQ4_XS): header line of 64 x 2 dwords: d (f16) and eight 6-bit scales (biased by 32) as one 64-bit string; then 8 lines of codes,
// nibble i of dword j = code of weight 8j+i (index into the fixed 16-value table). 136 bytes, as in GGUF.
// Code book formats, same size as in GGUF. Lines of 64 uvec4; at the end 64 half floats d (8 uvec4).
//   cb0 IQ2_XXS 66 bytes: 4 lines {indices, signs + scale} of two blocks of 32   | cb1 IQ2_XS 74: 4 lines of 8 index + sign words, 32 uvec4 scales
//   cb2 IQ2_S 82: 2 lines indices, 2 lines signs, 1 line {high index bits, scales} | cb3 IQ1_S 50: 2 lines indices, 1 line of high index bits and scales
//   cb4 IQ3_XXS 98: 4 lines indices, 2 lines signs + scale | cb5 IQ3_S 110: 4 lines indices, 2 lines signs, 3 dwords per row {high index bits, scales}
//   cb6 Q3_K 110: 4 lines of 2-bit codes in natural order, 2 lines high bits, 3 dwords per row of 6-bit scales | cb7 Q2_K 84: 4 lines codes, 1 line
//   scales and mins, 1 dword per row {d, dmin} | cb8 IQ1_M 56: 2 lines indices, 1 line {high index bits, shifts}, 2 dwords per row of scales
//   cb9 IQ4_NL 144: 1 line of eight half float scales, 8 lines of codes in natural order; the code book maps two codes to two signed bytes
//   cb11 NVFP4 144: 1 line of 16 scale bytes, 8 lines of codes like cb9
//   cb12 Q1_0 36: 2 lines of bits, 2 half floats per row | cb13 Q2_0 72: 4 lines of 2-bit codes, 4 half floats per row
struct TileFmt { uint32_t type; const char* tag; size_t bytes; };                  // bytes per 256 weights and row
const TileFmt* tile_format(uint32_t gguf_type);                                    // nullptr: not supported
uint32_t split_of(uint32_t gguf_type, uint32_t blocks, uint32_t rows);                // subgroups that share the 256-blocks of a row in mv_* and me_*, as evenly as possible
uint32_t split_big(uint32_t blocks);                                                // the same for mm_moe_*
std::string expert_tag(uint32_t gguf_type);                                        // kernels me_*, mm_moe_* of a format
uint64_t pad_cols(uint64_t cols);                                                  // row length in the tile: next multiple of 256
void tile_pack_wide(uint32_t gguf_type, const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst);   // the same for any row length: zeros behind the end
void tile_pack(uint32_t gguf_type, const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst);   // one tile, rows <= 64
// 8-bit matrix for hc_up8.comp: per tile of 64 rows two lines of codes per 32 columns, then the half float scales row by row. Any multiple of 64 columns, no padding.
constexpr size_t up8_bytes(uint64_t rows, uint64_t cols) { return size_t(rows * cols / 32 * 34); }
void up8_pack(const uint8_t* src, uint64_t rows, uint64_t cols, uint8_t* dst);                 // src: GGUF Q8_0 rows, a multiple of 64
// K6T64: the same idea for Q6_K. Per super-block and tile 13 lines of 64 uvec4 and 64 dwords with d (f16):
//   line 0: 16 signed scales; then per 64 weights: low nibbles of 32, low nibbles of 32, high bit pairs of both (2 dwords each).
//   A code v is stored as v ^ 32 (6-bit two's complement of v - 32). 212 bytes per 256 weights (GGUF: 210).
constexpr size_t k6t64_bytes(uint64_t rows, uint64_t cols) { return size_t((rows + TILE - 1) / TILE * (cols / 256) * (13 * 64 + 16) * 16); }
void k6t64_pack(const uint8_t* src, uint64_t row0, uint64_t rows, uint64_t cols, uint32_t* dst);   // packs one tile row0.. (rows <= 64)
}
