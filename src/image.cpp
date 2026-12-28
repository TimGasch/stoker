#include "image.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")
namespace rx {
namespace {
struct Release { void operator()(IUnknown* p) const { if (p) p->Release(); } };
template <class T> using Com = std::unique_ptr<T, Release>;
void check(HRESULT r) { if (FAILED(r)) throw std::runtime_error("the image cannot be read (damaged file or unsupported format)"); }
}
Image decode_image(const uint8_t* data, size_t bytes) {
    if (!bytes || bytes > (64u << 20)) throw std::runtime_error("an image must have 1 byte to 64 MiB");
    // Once per process; a thread that already uses another apartment model keeps it.
    static const HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    (void)init;
    IWICImagingFactory* f = nullptr; check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f))); const Com<IWICImagingFactory> factory(f);
    IWICStream* s = nullptr; check(factory->CreateStream(&s)); const Com<IWICStream> stream(s);
    check(stream->InitializeFromMemory(const_cast<BYTE*>(data), DWORD(bytes)));
    IWICBitmapDecoder* d = nullptr; check(factory->CreateDecoderFromStream(stream.get(), nullptr, WICDecodeMetadataCacheOnDemand, &d)); const Com<IWICBitmapDecoder> decoder(d);
    IWICBitmapFrameDecode* fr = nullptr; check(decoder->GetFrame(0, &fr)); const Com<IWICBitmapFrameDecode> frame(fr);
    IWICFormatConverter* c = nullptr; check(factory->CreateFormatConverter(&c)); const Com<IWICFormatConverter> convert(c);
    check(convert->Initialize(frame.get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom));
    Image im; check(convert->GetSize(&im.w, &im.h));
    if (!im.w || !im.h || uint64_t(im.w) * im.h > 64u << 20) throw std::runtime_error("an image must have at most 64 million pixels");
    std::vector<uint8_t> rgba(size_t(im.w) * im.h * 4);
    check(convert->CopyPixels(nullptr, im.w * 4, UINT(rgba.size()), rgba.data()));
    im.rgb.resize(size_t(im.w) * im.h * 3);
    for (size_t i = 0, n = size_t(im.w) * im.h; i < n; i++) for (size_t k = 0; k < 3; k++) im.rgb[i * 3 + k] = rgba[i * 4 + k];
    return im;
}
std::pair<uint32_t, uint32_t> smart_size(uint32_t w0, uint32_t h0, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels) {
    const double w = w0, h = h0, f = factor;
    if (std::max(w, h) > 200 * std::min(w, h)) throw std::runtime_error("the image is more than 200 times longer than wide");
    double wb = std::nearbyint(w / f) * f, hb = std::nearbyint(h / f) * f;
    if (wb * hb > double(max_pixels)) {
        const double b = std::sqrt(w * h / double(max_pixels)); wb = std::floor(w / b / f) * f; hb = std::floor(h / b / f) * f;
    } else if (wb * hb < double(min_pixels)) {
        const double b = std::sqrt(double(min_pixels) / (w * h)); wb = std::ceil(w * b / f) * f; hb = std::ceil(h * b / f) * f;
    }
    return {uint32_t(std::max(f, wb)), uint32_t(std::max(f, hb))};
}
namespace {
// Weights of one axis: for output i the input cells first[i] .. first[i] + count - 1.
struct Axis { std::vector<uint32_t> first; std::vector<std::vector<double>> w; };
double cubic(double x) {
    constexpr double a = -0.5; x = std::abs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
Axis axis(uint32_t in, uint32_t out) {
    Axis A; const double scale = double(in) / out, fs = std::max(scale, 1.0), support = 2 * fs;
    for (uint32_t i = 0; i < out; i++) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, int(center - support + 0.5)), hi = std::min(int(in), int(center + support + 0.5));
        std::vector<double> w; double sum = 0;
        for (int x = lo; x < hi; x++) { w.push_back(cubic((x + 0.5 - center) / fs)); sum += w.back(); }
        for (auto& v : w) v /= sum;
        A.first.push_back(uint32_t(lo)); A.w.push_back(std::move(w));
    }
    return A;
}
uint8_t pixel(double v) { return uint8_t(std::clamp(int(std::floor(v + 0.5)), 0, 255)); }
}
Image resize_bicubic(const Image& in, uint32_t w, uint32_t h) {
    if (in.w == w && in.h == h) return in;
    Image mid{w, in.h, std::vector<uint8_t>(size_t(w) * in.h * 3)}, out{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
    const Axis X = axis(in.w, w), Y = axis(in.h, h);
    for (uint32_t y = 0; y < in.h; y++) for (uint32_t x = 0; x < w; x++) for (uint32_t c = 0; c < 3; c++) {
        double s = 0; for (size_t k = 0; k < X.w[x].size(); k++) s += X.w[x][k] * in.rgb[(size_t(y) * in.w + X.first[x] + k) * 3 + c];
        mid.rgb[(size_t(y) * w + x) * 3 + c] = pixel(s);
    }
    for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) for (uint32_t c = 0; c < 3; c++) {
        double s = 0; for (size_t k = 0; k < Y.w[y].size(); k++) s += Y.w[y][k] * mid.rgb[((Y.first[y] + k) * w + x) * 3 + c];
        out.rgb[(size_t(y) * w + x) * 3 + c] = pixel(s);
    }
    return out;
}
}
