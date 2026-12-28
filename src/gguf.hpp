// Read-only memory-mapped GGUF v3 file.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
namespace rx {
enum GType : uint32_t { G_F32 = 0, G_F16 = 1, G_Q4_0 = 2, G_Q5_0 = 6, G_Q8_0 = 8, G_Q4_K = 12, G_Q5_K = 13, G_Q6_K = 14, G_IQ2_XXS = 16, G_IQ2_XS = 17, G_IQ1_S = 19, G_Q2_K = 10, G_Q3_K = 11, G_IQ3_XXS = 18, G_IQ3_S = 21, G_IQ1_M = 29, G_NVFP4 = 40, G_Q1_0 = 41, G_Q2_0 = 42, G_IQ4_NL = 20, G_IQ2_S = 22, G_IQ4_XS = 23, G_BF16 = 30 };
struct Tensor { std::string name; uint32_t type = 0; std::vector<uint64_t> ne; const uint8_t* data = nullptr; uint64_t bytes = 0, off = 0; };   // off: position in the file
struct Value { uint32_t type = 0; double num = 0; std::string str; std::vector<double> nums; std::vector<std::string> strs; };
class Gguf {
public:
    explicit Gguf(const std::string& path);
    static inline bool headers_only = false;                     // accept files that end behind their tensor list (tools/rxcheck.cpp); the data must not be read
    ~Gguf();
    Gguf(const Gguf&) = delete;
    Gguf& operator=(const Gguf&) = delete;
    const Tensor* find(const std::string& n) const;
    const Tensor& get(const std::string& n) const;
    double num(const std::string& k, double def) const;
    std::string str(const std::string& k, const std::string& def = "") const;
    std::unordered_map<std::string, Value> kv;
    std::vector<Tensor> tensors;
    const std::string& path() const { return path_; }
    void unmap();                                                // gives the file back; names, shapes and positions stay, the data pointers become null
private:
    std::string path_;
    void* file_ = nullptr; void* map_ = nullptr; const uint8_t* base_ = nullptr; uint64_t size_ = 0;
    std::unordered_map<std::string, size_t> idx_;
};
const uint16_t* code_book(uint32_t type, uint32_t& entries);   // code book of the IQ2/IQ1 formats, else nullptr
uint64_t row_bytes(uint32_t type, uint64_t n);   // 0 if the type is unknown
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);
void dequant_row(uint32_t type, const uint8_t* src, float* dst, uint64_t n);   // reference dequantisation
}
