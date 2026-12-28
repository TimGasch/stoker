// Picture files to the input of a Qwen3-VL vision encoder. Decoding by the Windows Imaging Component (PNG, JPEG, BMP, GIF, TIFF, and WebP
// where the codec is installed); size rule and resampling follow llama.cpp / transformers for this family.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
namespace rx {
struct Image { uint32_t w = 0, h = 0; std::vector<uint8_t> rgb; };
Image decode_image(const uint8_t* data, size_t bytes);
// {width, height}: multiples of `factor`, aspect kept, area within [min_pixels, max_pixels].
std::pair<uint32_t, uint32_t> smart_size(uint32_t w, uint32_t h, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels);
Image resize_bicubic(const Image& in, uint32_t w, uint32_t h);   // antialiased, as Pillow does it
}
