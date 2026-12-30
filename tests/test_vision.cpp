// Writes what the vision encoder computes for one picture, for tests/test_vision.py:
// test_vision mmproj.gguf picture out.bin [max_tokens]   ->   uint32 gw, gh, dim, then gw * gh * dim floats
#include "vision.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
using namespace rx;
int main(int argc, char** argv) {
    if (argc < 4) { std::puts("test_vision MMPROJ PICTURE OUT [MAX_TOKENS] [NEXT_FRAME]   (run by tests/test_vision.py)"); return argc == 1 ? 0 : 2; }
    try {
        std::string dir = argv[0]; dir.resize(dir.find_last_of("\\/"));
        Device d(dir + "/shaders");
        Vision v(d, argv[1], argc > 4 ? uint32_t(std::atoi(argv[4])) : 1280);
        std::ifstream in(argv[2], std::ios::binary); if (!in) throw std::runtime_error("cannot read the picture");
        const std::vector<char> file{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        std::string next;
        if (argc > 5) {
            std::ifstream input(argv[5], std::ios::binary);
            next.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            if (next.empty()) throw std::runtime_error("cannot read second frame");
        }
        const ImageEmbedding e = v.encode(reinterpret_cast<const uint8_t*>(file.data()), file.size(), next);
        const uint32_t head[3] = {e.gw, e.gh, v.dim()};
        std::ofstream out(argv[3], std::ios::binary);
        out.write(reinterpret_cast<const char*>(head), sizeof head);
        out.write(reinterpret_cast<const char*>(e.data->data()), std::streamsize(e.data->size() * 4));
        std::printf("%u x %u tokens of %u values in %.2f s\n", e.gw, e.gh, v.dim(), v.seconds);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 0;
}
