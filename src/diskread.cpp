#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "diskread.hpp"
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <stdexcept>
namespace rx {
DiskReader::DiskReader(uint32_t n) { for (uint32_t i = 0; i < n; i++) th_.emplace_back([this] { work(); }); }
DiskReader::~DiskReader() { { std::lock_guard<std::mutex> g(m_); stop_ = true; } cv_.notify_all(); for (auto& t : th_) t.join(); }
void DiskReader::work() {
    constexpr uint64_t A = 4096, ROOM = 16u << 20; auto* buf = static_cast<uint8_t*>(VirtualAlloc(nullptr, ROOM, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); std::map<std::string, HANDLE> files; uint64_t seen = 0;
    for (;;) {
        std::vector<Job>* list; { std::unique_lock<std::mutex> g(m_); cv_.wait(g, [&] { return stop_ || round_ != seen; }); if (stop_) break; seen = round_; if (!jobs_) continue; list = jobs_; in_++; }      // woken after the round was over: the list is gone
        for (size_t i; (i = next_++) < list->size();) {
            Job& j = (*list)[i]; const DiskPiece& p = j.p; HANDLE& h = files.try_emplace(*p.path, INVALID_HANDLE_VALUE).first->second; if (h == INVALID_HANDLE_VALUE) h = CreateFileA(p.path->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            const uint64_t a = p.off / A * A, n = (p.off + p.bytes - a + A - 1) / A * A; bool ok = buf && h != INVALID_HANDLE_VALUE && n <= ROOM;
            if (ok) { OVERLAPPED o{}; o.Offset = DWORD(a); o.OffsetHigh = DWORD(a >> 32); DWORD got = 0; ok = ReadFile(h, buf, DWORD(n), &got, &o) && got >= p.off + p.bytes - a; }      // the last sector of the file may be short
            if (ok) j.done(buf + (p.off - a)); else bad_ = true;
            left_--;
        }
        in_--;
    }
    for (auto& f : files) if (f.second != INVALID_HANDLE_VALUE) CloseHandle(f.second); if (buf) VirtualFree(buf, 0, MEM_RELEASE);
}
void DiskReader::run(std::vector<Job>& jobs) {
    if (jobs.empty()) return; const auto t = std::chrono::steady_clock::now();
    { std::lock_guard<std::mutex> g(m_); jobs_ = &jobs; left_ = jobs.size(); bad_ = false; next_ = 0; round_++; } cv_.notify_all();
    while (left_.load() != 0) _mm_pause();
    { std::lock_guard<std::mutex> g(m_); while (in_.load() != 0) _mm_pause(); jobs_ = nullptr; }        // nobody enters any more; those inside find no job left and go. Only then may the caller free the list (JOURNAL E-089)
    for (auto& j : jobs) { count++; bytes += j.p.bytes; } seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); if (bad_) throw std::runtime_error("an expert could not be read from the model file");
}
}
