// Matrices in tile layout and the kernels that multiply them; shared by the model families.
#pragma once
#include "gguf.hpp"
#include "vk.hpp"
#include <map>
#include <string>
namespace rx {
struct Mat { Buffer b; uint32_t rows = 0, cols = 0, type = 0; };
bool low_bits();
void upload_tiles(Device& d, const Tensor& t, const Buffer& dst, uint64_t tile_bytes);
class Ops {
public:
    explicit Ops(Device& d) : d(d) {}
    ~Ops();
    Mat load(const Tensor& t, uint64_t& bytes);                                       // repacks into VRAM
    Buffer load_f32(const Tensor& t, uint64_t& bytes);
    Buffer load_f16(const Tensor& t, uint64_t& bytes);                                // BF16/F32 -> F16
    // y[t][rows] = m * x[t] for T tokens; x as written by put_block (fixed point for T <= 8, half floats above)
    void mul(const Mat& m, const Buffer& xb, const Buffer& xs, const Buffer& y, uint32_t T, uint32_t rows = 0, uint32_t row_stride_pad = 0);
    void mul_b(const Mat& m, Bind xb, Bind xs, Bind y, uint32_t T, uint32_t rows = 0);                       // mul with offsets, any T
    void mul_at(const Mat& m, Bind xb, Bind xs, Bind y, uint32_t T, uint32_t rows = 0);   // the same with offsets, T <= 8
    const Kernel& get(const std::string& name, const KernelOpts& o);                   // cached by name, constants and wave size
    uint64_t read = 0;                                                                // weight bytes of the recorded work (profiler)
    bool alone = false;                                                               // several columns must give what each gives alone (joint decoding)
    Device& d;
    const Buffer* book(uint32_t type, bool expert = false);                           // code book of a format; nullptr if its kernels take no extra binding. The first call uploads: ask for the formats of experts while loading
private:
    std::map<uint32_t, Buffer> book_;
    std::map<std::string, Kernel> k_;
};
}
