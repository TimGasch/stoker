#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
// CPU test of the third level for experts: reads pieces past the page cache, compares them with the mapped file and measures how long one layer waits.
//   test_disk FILE [THREADS]       FILE: any large file; nothing is written. Reads about 3 GB.
#include "diskread.hpp"
#include "gguf.hpp"
#include "tile.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <random>
using namespace rx;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// The list lives on the stack, as in Experts::fetch, and the stack is overwritten right after the round, as by the next Vulkan call.
__declspec(noinline) static void round(DiskReader& rd, const std::string& path, size_t n, uint64_t at, std::vector<std::atomic<int>>& ran) { std::vector<DiskReader::Job> j(n); for (size_t i = 0; i < n; i++) { j[i].p = {&path, at + i * 4096, 3000}; j[i].done = [&ran, i](const uint8_t*) { ran[i]++; }; } rd.run(j); }
__declspec(noinline) static void scribble() { volatile uint64_t x[512]; for (int k = 0; k < 20; k++) for (size_t i = 0; i < 512; i++) x[i] = 0x7f7f7f7f7f7full * i; }
int main(int argc, char** argv) {
    if (argc < 2) { std::puts("usage: test_disk FILE [THREADS]"); return 2; }
    try {
        const std::string path = argv[1]; const uint32_t th = argc > 2 ? uint32_t(atoi(argv[2])) : 8; HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr); LARGE_INTEGER sz{}; if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &sz)) throw std::runtime_error("cannot open file");
        // Sizes of Qwen3.8 Flash Next: gate and up 640 x 2560 in IQ2_XXS, down 2560 x 640 in Q2_0
        const uint32_t N = 2560, FF = 640; const uint64_t A = uint64_t(FF) * row_bytes(G_IQ2_XXS, N), C = uint64_t(N) * row_bytes(G_Q2_0, FF), raw = 2 * A + C, step = raw; const uint64_t slots = uint64_t(sz.QuadPart) / step - 1; if (slots < 2000) throw std::runtime_error("file too small");
        const size_t tg = tile_format(G_IQ2_XXS)->bytes * 64 * (N / 256) / 4, td = tile_format(G_Q2_0)->bytes * 64 * 3 / 4, words = tg * 20 + td * (N / 64);
        const auto pack = [&](int k, const uint8_t* s, uint32_t* d) { if (k < 2) for (uint32_t r = 0; r < FF / 64; r++) tile_pack(G_IQ2_XXS, s, r * 64, 64, N, d + (10 * size_t(k) + r) * tg); else for (uint32_t r = 0; r < N / 64; r++) tile_pack_wide(G_Q2_0, s, r * 64, 64, FF, d + 20 * tg + r * td); };
        std::mt19937_64 g(7); DiskReader rd(th); int bad = 0; std::printf("one expert: %.3f MB in the file, %.3f MB packed; %u threads\n", double(raw) / 1e6, double(words) * 4e-6, th);
        const auto jobs = [&](size_t n, std::vector<uint64_t>& at) { std::vector<DiskReader::Job> j(3 * n); at.resize(3 * n); for (size_t i = 0; i < 3 * n; i++) { at[i] = g() % slots * step + 34; j[i].p = {&path, at[i], i % 3 < 2 ? A : C}; } return j; };   // the three matrices of an expert lie far apart
        {   // the bytes are those of the file
            HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr); const auto* p = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0)); if (!p) throw std::runtime_error("cannot map file"); std::vector<uint64_t> at; auto j = jobs(24, at); std::atomic<int> diff{0};
            for (size_t i = 0; i < j.size(); i++) j[i].done = [&, i](const uint8_t* s) { diff += std::memcmp(s, p + at[i], j[i].p.bytes) != 0; }; rd.run(j); bad += diff; std::printf("%s 24 experts compared with the mapped file\n", diff ? "FAIL" : "ok  "); UnmapViewOfFile(p); CloseHandle(m); CloseHandle(f);
        }
        {   // many short rounds, as in decoding: every job runs exactly once, and no worker touches the list of a finished round
            uint64_t wrong = 0; for (int r = 0; r < 30000; r++) { const size_t n = 1 + g() % 9; std::vector<std::atomic<int>> ran(n); for (auto& x : ran) x = 0; round(rd, path, n, g() % slots * step + 34, ran); scribble(); for (auto& x : ran) wrong += x != 1; }
            bad += wrong != 0; std::printf("%s 30000 short rounds, %llu jobs not run exactly once\n", wrong ? "FAIL" : "ok  ", (unsigned long long)wrong); std::fflush(stdout); if (argc > 3) return bad;
        }
        std::vector<std::vector<uint32_t>> out(64, std::vector<uint32_t>(words)); { std::vector<uint8_t> s(raw); for (auto& b : s) b = uint8_t(g()); const double t = now(); for (int i = 0; i < 40; i++) for (int k = 0; k < 3; k++) pack(k, s.data(), out[size_t(i)].data()); std::printf("packing alone, one thread: %.3f ms per expert\n", (now() - t) / 40 * 1e3); }
        std::printf("experts per layer   read only: median ms, GB/s   read and pack: median ms, 90 %% below, GB/s\n");
        for (size_t n : {1, 2, 3, 4, 6, 8, 10, 20, 40}) {
            double med[2], hi = 0; for (int k = 0; k < 2; k++) { std::vector<double> v; const int reps = n <= 10 ? 40 : 12; for (int r = 0; r < reps; r++) { std::vector<uint64_t> at; auto j = jobs(n, at); for (size_t i = 0; i < 3 * n; i++) j[i].done = [&, i, k](const uint8_t* s) { if (k) pack(int(i % 3), s, out[i / 3].data()); }; const double t = now(); rd.run(j); v.push_back(now() - t); if (r % 4 == 3) Sleep(5); } std::sort(v.begin(), v.end()); med[k] = v[v.size() / 2]; if (k) hi = v[v.size() * 9 / 10]; }
            std::printf("%17zu   %21.3f %6.2f   %26.3f %14.3f %6.2f\n", n, med[0] * 1e3, double(n * raw) / med[0] / 1e9, med[1] * 1e3, hi * 1e3, double(n * raw) / med[1] / 1e9);
        }
        return bad ? 1 : 0;
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
