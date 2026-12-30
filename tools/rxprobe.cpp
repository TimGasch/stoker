// rxprobe: device facts and raw limits (bandwidth, arithmetic, transfer). Every problem size grows step by step.
#include "vk.hpp"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <string>
using namespace rx;
static const char* ty(uint32_t t) { static const char* n[] = {"f16", "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"}; return t < 11 ? n[t] : t == 1000141000u ? "bf16" : "?"; }
// Repeats a recorded job, growing the repeat count until one submit lasts about `target` seconds. Returns best seconds per repeat.
template <class F> static double measure(Device& d, F rec, double target = 0.02, int reps = 5) {
    uint32_t n = 1; double t = 0;
    for (;;) { d.begin(); uint32_t a = d.stamp(); for (uint32_t i = 0; i < n; i++) rec(i); uint32_t b = d.stamp(); d.submit(); t = d.between(a, b); if (t > target * .5 || n >= 1024) break; n = std::min(1024u, std::max(n * 2, uint32_t(n * target / std::max(t, 1e-7) * .5))); }
    double best = t / n;
    for (int r = 1; r < reps; r++) { d.begin(); uint32_t a = d.stamp(); for (uint32_t i = 0; i < n; i++) rec(i); uint32_t b = d.stamp(); d.submit(); best = std::min(best, d.between(a, b) / n); }
    return best;
}
int main(int argc, char** argv) {
    std::string what = argc > 1 ? argv[1] : "info";
    double max_mb = argc > 2 ? atof(argv[2]) : 256;
    try {
        Device d("build/shaders");
        if (what == "budget") {
            std::printf("{\"default\":%.0f,\"qwen4exp\":%.0f,\"inkling2_loop\":%.0f,\"dense\":%.0f}\n",
                        d.expert_room(11.8, 0), d.expert_room(11.6, 0), d.expert_room(11.2, 0),
                        d.expert_room(12.1, 0));
            return 0;
        }
        std::printf("device %s | %s | vram budget %.2f GB\n", d.name.c_str(), d.driver.c_str(), d.vram_budget() / 1e9);
        if (what == "info") for (auto& c : d.coop_types()) std::printf("coop M%u N%u K%u A=%s B=%s C=%s R=%s scope=%u sat=%d\n", c.m, c.n, c.k, ty(c.a), ty(c.b), ty(c.c), ty(c.r), c.scope, c.sat);
        Buffer r = d.alloc(4096, Mem::Device);
        if (what == "bw") {
            for (uint32_t sg : {32u, 64u}) {
                Kernel k = d.kernel("bw_read", {2, 4, {256}, sg});
                for (double mb = 1; mb <= max_mb; mb *= 2) {
                    Buffer a = d.alloc(VkDeviceSize(mb * 1048576), Mem::Device);
                    d.begin(); d.fill(a, 1); d.submit();
                    uint32_t wg = uint32_t(a.size / (64 * 256 * 16)), base = 0;
                    if (wg) { double t = measure(d, [&](uint32_t) { d.dispatch(k, {{&a}, {&r}}, &base, wg); d.barrier(); }); std::printf("read wave%u %7.0f MiB  %7.1f GB/s  (%.3f ms)\n", sg, mb, a.size / t / 1e9, t * 1e3); }
                    d.free(a);
                }
                d.free(k);
            }
        }
        if (what == "alu") {
            struct { const char* n; double ops; } ks[] = {{"peak_f32", 4 * 4 * 2}, {"peak_f16", 4 * 4 * 2}, {"peak_dot", 4 * 8}};
            struct { float s; uint32_t q; } pc{0.5f, 3};
            for (auto& x : ks) for (uint32_t sg : {32u, 64u}) {
                Kernel k = d.kernel(x.n, {1, 8, {256}, sg}); uint32_t wg = 2048;
                double t = measure(d, [&](uint32_t) { d.dispatch(k, {{&r}}, &pc, wg); d.barrier(); });
                std::printf("%s wave%u  %6.2f Tops/s\n", x.n, sg, x.ops * 16 * 256 * 256 * wg / t / 1e12); d.free(k);
            }
        }
        if (what == "coop") {
            struct { float s; uint32_t q; } pc{0.5f, 3};
            for (auto& c : d.coop_types()) {
                const char* n = c.a == 0 && c.b == 0 && c.r == 0 ? "peak_coop_f16" : c.a == 0 && c.b == 0 && c.r == 1 ? "peak_coop_f16_f32" : c.a == 3 && c.b == 3 && c.r == 5 && !c.sat ? "peak_coop_i8" : nullptr;
                if (!n || c.scope != 3) continue;
                for (uint32_t sg : {32u, 64u}) {
                    try {
                        Kernel k = d.kernel(n, {1, 8, {256, 256, c.m, c.n, c.k}, sg}); uint32_t wg = 2048;
                        double t = measure(d, [&](uint32_t) { d.dispatch(k, {{&r}}, &pc, wg); d.barrier(); });
                        std::printf("%s %ux%ux%u wave%u  %6.2f Tops/s\n", n, c.m, c.n, c.k, sg, 2.0 * c.m * c.n * c.k * 4 * 256 * (256 / sg) * wg / t / 1e12); d.free(k);
                    } catch (std::exception& e) { if (d.lost) throw; std::printf("%s wave%u: %s\n", n, sg, e.what()); }
                }
            }
        }
        if (what == "pcie") {
            Kernel k = d.kernel("bw_read", {2, 4, {256}, 64}); uint32_t base = 0;
            for (double mb = 16; mb <= max_mb; mb *= 2) {
                Buffer v = d.alloc(VkDeviceSize(mb * 1048576), Mem::Device), hw = d.alloc(v.size, Mem::HostWrite), hr = d.alloc(v.size, Mem::HostRead), dm = d.alloc(v.size, Mem::DeviceMapped);
                std::memset(hr.map, 1, v.size); std::memset(hw.map, 1, v.size);
                double up = measure(d, [&](uint32_t) { d.copy(hw, v, v.size); d.barrier(); }), upc = measure(d, [&](uint32_t) { d.copy(hr, v, v.size); d.barrier(); }), down = measure(d, [&](uint32_t) { d.copy(v, hr, v.size); d.barrier(); });
                uint32_t wg = uint32_t(v.size / (64 * 256 * 16));
                double sr = measure(d, [&](uint32_t) { d.dispatch(k, {{&hr}, {&r}}, &base, wg); d.barrier(); }), srw = measure(d, [&](uint32_t) { d.dispatch(k, {{&hw}, {&r}}, &base, wg); d.barrier(); });
                double c = 1e9; for (int i = 0; i < 4; i++) { double t = now(); std::memcpy(dm.map, hr.map, v.size); c = std::min(c, now() - t); }
                std::printf("%5.0f MiB  copy host-wc->vram %5.1f  host-cached->vram %5.1f  vram->host-cached %5.1f  shader reads host-cached %5.1f  shader reads host-wc %5.1f  cpu memcpy->rebar(1 thread) %5.1f GB/s\n", mb, v.size / up / 1e9, v.size / upc / 1e9, v.size / down / 1e9, v.size / sr / 1e9, v.size / srw / 1e9, v.size / c / 1e9);
                d.free(v); d.free(hw); d.free(hr); d.free(dm);
            }
        }
        if (what == "coopmap") {   // elements are printed as row.column
            Kernel k = d.kernel("coop_map", {2, 0, {}, 64}); Buffer in = d.alloc(256 * 6, Mem::DeviceMapped), o = d.alloc(64 * 13 * 4, Mem::HostRead);
            static const uint16_t h[] = {0}; (void)h; auto f16 = [](int v) { if (!v) return uint16_t(0); int e = 0; while ((v >> e) > 1) e++; return uint16_t((e + 15) << 10 | (v - (1 << e)) << (10 - e)); };
            for (int i = 0; i < 256; i++) { static_cast<uint16_t*>(in.map)[i] = f16(i); reinterpret_cast<float*>(static_cast<char*>(in.map) + 512)[i] = float(i); }
            d.begin(); d.dispatch(k, {{&in}, {&o}}, nullptr, 1); d.submit(); auto* u = static_cast<uint32_t*>(o.map);
            for (int l = 0; l < 64; l++) { std::printf("lane %2d len %u/%u/%u |", l, u[l * 13] & 255, u[l * 13] >> 8 & 255, u[l * 13] >> 16); for (int i = 1; i < 13; i++) std::printf(" %2u.%-2u%s", u[l * 13 + i] / 16, u[l * 13 + i] % 16, i % 4 == 0 ? " |" : ""); std::puts(""); }
            d.free(in); d.free(o); d.free(k);
        }
        if (what == "sync") {   // cost of an empty submit and of a small dispatch round trip
            double best = 1, sum = 0; for (int i = 0; i < 200; i++) { d.begin(); double t = d.submit(); best = std::min(best, t); sum += t; }
            std::printf("empty submit+wait: best %.1f us, mean %.1f us\n", best * 1e6, sum / 200 * 1e6);
        }
        d.free(r);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
