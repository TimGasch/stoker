#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "experts.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <execution>
#include <array>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
namespace rx {
Experts::~Experts() {
    if (running_) d_.copy_done(ticket_, true);
    if (std::getenv("RX_STATS") && uses) std::fprintf(stderr, "experts: %.2f %% of uses in VRAM (small passes), %llu exchanges\n", 100.0 * double(hits) / double(uses), (unsigned long long)moves);
    if (std::getenv("RX_STATS") && rd_) std::fprintf(stderr, "disk: %llu of %llu uses of experts outside VRAM and RAM were read, %.2f GB in %.2f s, %llu experts moved into RAM\n", (unsigned long long)dread_, (unsigned long long)dneed_, double(rd_->bytes) / 1e9, rd_->seconds, (unsigned long long)lifts_);
    d_.free(ring_); for (auto* v : {&vram_, &host_}) for (auto& b : *v) d_.free(b); for (Buffer* b : {&scratch_, &table, &table2, &use, &usec}) d_.free(*b);
}
void Experts::load(const Spec& s) {
    sp_ = s; size_ = s.size; nl_ = uint32_t(size_.size()); per_ = s.per; areas_ = s.areas; fixed_ = s.fixed; const uint32_t n = nl_ * per_; slot_ = *std::max_element(size_.begin(), size_.end()); static constexpr uint64_t CH = 128ull << 20;
    place_.assign(n, {}); cold_.resize(nl_); ncold_.assign(nl_, 0); seen_.assign(n, 0); score_.assign(n, 0); prior_.assign(n, 0); std::vector<double> u = s.use; double sum = 0; for (auto x : u) sum += x;
    if (u.size() != n || sum <= 0) { u.assign(n, 0); sum = 0; } else for (uint32_t i = 0; i < n; i++) prior_[i] = float(u[i] / (sum / double(n)) * double(s.used) / double(per_) / (1 - DECAY));   // steady-state score at the calibration frequency
    // Hottest per byte first; without counts evenly. Experts of one size share their blocks, so that they can change places.
    std::vector<uint32_t> o(n); std::iota(o.begin(), o.end(), 0u); const auto keep = [&](uint32_t i) { return i / per_ + fixed_ >= nl_; };
    std::stable_sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { if (keep(a) != keep(b)) return keep(a); const double x = u[a] / double(size(a)), y = u[b] / double(size(b)); return x != y ? x > y : a % per_ < b % per_; });
    double share = 0.40; uint64_t most = 0; for (auto z : size_) most = std::max(most, z * per_);       // scratch: the cold experts of the largest layer
    double room = s.room; for (int it = 0; it < 3; it++) { const double v = room - double(areas_) * double(most) * (1 - share); share = std::max(0.0, v / std::accumulate(size_.begin(), size_.end(), 0.0) / double(per_)); }
    room -= double(areas_) * double(most) * (1 - share) * 1.08; vram_.reserve(1024); host_.reserve(1024); std::map<uint64_t, std::pair<std::vector<uint32_t>, std::vector<uint32_t>>> cls;   // per size: VRAM, system RAM
    for (uint32_t i : o) { const bool dev = room >= double(size(i)); if (dev) { room -= double(size(i)); in_vram++; vram_bytes += size(i); } else { ncold_[i / per_]++; if (s.disk && double(host_bytes + size(i)) > s.host_room) { place_[i].disk = true; ndisk_++; continue; } host_bytes += size(i); } auto& c = cls[size(i)]; (dev ? c.first : c.second).push_back(i); }
    // blocks that hold a whole number of experts of one size, the last one cut to what is left
    for (auto& [z, c] : cls) for (int dev = 1; dev >= 0; dev--) { auto& v = dev ? c.first : c.second; if (!dev) std::sort(v.begin(), v.end()); const size_t per = CH / z; for (size_t k = 0; k < v.size(); k++) { auto& L = dev ? vram_ : host_; if (k % per == 0) L.push_back(d_.alloc(std::min(per, v.size() - k) * z, dev ? Mem::Device : Mem::HostRead)); place_[v[k]] = {dev != 0, uint32_t(L.size() - 1), (k % per) * z}; } }
    uint32_t mc = 0; uint64_t need = 0; for (uint32_t l = 0; l < nl_; l++) { need = std::max(need, (ncold_[l] + per_ / 32) * size_[l]); mc = std::max(mc, ncold_[l]); } scap_ = (need + slot_ - 1) / slot_ * slot_; scratch_ = d_.alloc(areas_ * scap_, Mem::Device); dups_.assign(areas_ * scap_ / slot_, -1);
    if (ndisk_) {                                                // slots for experts read from the disk, and two staging areas for prefill
        if (areas_ != 2) throw std::runtime_error("experts on the disk need two scratch areas");
        if (!d_.dry) rd_ = std::make_unique<DiskReader>(8);
        ndl_.assign(nl_, 0); for (uint32_t l = 0; l < nl_; l++) { for (uint32_t e = 0; e < per_; e++) ndl_[l] += place_[l * per_ + e].disk; stcap_ = std::max(stcap_, (ndl_[l] + per_ / 16) * size_[l]); }
        // The prefill copy buffers are idle throughout decoding. Give those
        // bytes to the disk cache until the next large pass starts.
        rslots_ = PERSISTENT_SLOTS + uint32_t(2 * stcap_ / slot_);
        ring_ = d_.alloc(PERSISTENT_SLOTS * slot_ + 2 * stcap_, Mem::HostRead);
        rown_.assign(rslots_, -1);
        rage_.assign(rslots_, 0);
    }
    if (!d_.dry) {
        // Use the Windows worker pool, with at most six packing tasks in flight.
        // Fill host allocations in place and submit several VRAM uploads together.
        constexpr uint32_t G = 24;
        constexpr std::array<uint32_t, 6> lanes{0, 1, 2, 3, 4, 5};
        std::array<uint32_t*, G> dst{};
        std::array<uint64_t, G> offset{};
        std::array<std::exception_ptr, lanes.size()> errors{};
        const uint64_t capacity = std::max<uint64_t>(16u << 20, slot_);
        Buffer staging = d_.alloc(capacity, Mem::HostRead);
        try {
            uint64_t touched = 0;
            for (uint32_t j = 0; j < n;) {
                const uint32_t first = j;
                uint64_t used = 0;
                while (j < n && j - first < G && j / per_ == first / per_) {
                    const Place& p = place_[j];
                    if (p.dev && used + size(j) > capacity) break;
                    if (!p.disk) {
                        auto* base = static_cast<char*>(p.dev ? staging.map : host_[p.buf].map);
                        offset[j - first] = used;
                        dst[j - first] = reinterpret_cast<uint32_t*>(base + (p.dev ? used : p.off));
                        if (p.dev) used += size(j);
                        touched += size(j);
                    }
                    ++j;
                }
                if (s.prefetch) s.prefetch(first / per_, first % per_, j - first);
                std::for_each(std::execution::par, lanes.begin(), lanes.end(), [&](uint32_t w) {
                    try {
                        for (uint32_t i = first + w; i < j; i += uint32_t(lanes.size())) {
                            if (place_[i].disk) continue;
                            auto* to = dst[i - first];
                            std::memset(to, 0, size(i));
                            s.pack(i / per_, i % per_, to);
                        }
                    } catch (...) { errors[w] = std::current_exception(); }
                });
                for (auto& error : errors) if (error) std::rethrow_exception(error);
                if (used) {
                    d_.begin();
                    for (uint32_t i = first; i < j; ++i) {
                        const Place& p = place_[i];
                        if (p.dev) d_.copy(staging, vram_[p.buf], size(i), offset[i - first], p.off);
                    }
                    d_.submit();
                }
                if (touched >= (512ull << 20)) {
                    SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1));
                    touched = 0;
                }
            }
        } catch (...) { d_.free(staging); throw; }
        d_.free(staging);
    }
    table = d_.alloc(uint64_t(n) * 8, Mem::DeviceMapped); table2 = d_.alloc(uint64_t(n) * 8, Mem::DeviceMapped); use = d_.alloc(uint64_t(n) * 4, Mem::Device); usec = d_.alloc(uint64_t(n) * 4, Mem::HostRead); addresses(); reset();
    std::fprintf(stderr, "experts: %u of %u in VRAM (%.2f GB), %.2f GB in system RAM, scratch %.2f GB", in_vram, n, vram_bytes / 1e9, host_bytes / 1e9, double(areas_ * scap_) / 1e9); if (ndisk_) std::fprintf(stderr, ", %u are read from the SSD when needed", ndisk_); std::fputs("\n", stderr);
}
void Experts::reset() { d_.begin(); d_.fill(use, 0); d_.submit(); std::memset(usec.map, 0, usec.size); std::fill(seen_.begin(), seen_.end(), 0u); }
// Reads and packs experts of one layer, several at once.
void Experts::fetch(uint32_t l, const std::vector<std::pair<uint32_t, uint8_t*>>& v) {
    std::vector<DiskReader::Job> jobs(v.size() * 3); for (size_t k = 0; k < v.size(); k++) { DiskPiece p[3]; sp_.disk(l, v[k].first, p); uint8_t* to = v[k].second; for (int q = 0; q < 3; q++) { auto& j = jobs[k * 3 + size_t(q)]; j.p = p[q]; j.done = [this, l, to, q](const uint8_t* src) { sp_.raw(l, q, src, reinterpret_cast<uint32_t*>(to)); }; } } rd_->run(jobs);
}
void Experts::need(uint32_t l, const uint32_t* ids, size_t n) {
    tick_++; std::vector<std::pair<uint32_t, uint8_t*>> v; std::vector<uint32_t> mark;
    for (size_t k = 0; k < n; k++) {
        const uint32_t i = l * per_ + ids[k]; Place& p = place_[i]; if (!p.disk) continue; dneed_++; if (p.ring >= 0) { rage_[size_t(p.ring)] = tick_; continue; }
        size_t s = 0; for (size_t q = 1; q < rslots_; q++) if (rage_[q] < rage_[s]) s = q; if (rage_[s] == tick_) throw std::runtime_error("too few slots for experts from the disk");
        if (rown_[s] >= 0) place_[size_t(rown_[s])].ring = -1; rown_[s] = int32_t(i); rage_[s] = tick_; p.ring = int32_t(s); dread_++; v.push_back({ids[k], static_cast<uint8_t*>(ring_.map) + s * slot_}); mark.push_back(i);
    }
    if (v.empty()) return; fetch(l, v); for (uint32_t i : mark) point(i);
}
void Experts::lift() {
    using C = Candidate;
    auto& cls = by_size_;
    for (auto& entry : cls) { entry.second.first.clear(); entry.second.second.clear(); }
    // Only the disk experts already in the ring can move into host memory.
    bool any = false;
    for (int32_t owner : rown_) if (owner >= 0) {
        const auto i = uint32_t(owner);
        const float v = score_[i] + 0.1f * prior_[i];
        if (v > 1.0f) { cls[size(i)].first.emplace_back(v, i); any = true; }
    }
    if (!any) return;
    for (uint32_t layer = 0; layer < nl_; ++layer) {
        auto& candidates = cls[size_[layer]];
        if (candidates.first.empty()) continue;
        for (uint32_t i = layer * per_; i < (layer + 1) * per_; ++i) {
            const Place& p = place_[i];
            if (!p.disk && !p.dev && p.dup < 0)
                candidates.second.emplace_back(score_[i] + 0.1f * prior_[i], i);
        }
    }
    std::vector<uint32_t> busy; for (auto& m : flight_) { busy.push_back(m.a); if (m.b != ~0u) busy.push_back(m.b); } size_t n = 0;
    const auto less = [&](const C& a, const C& b) { if (a.first != b.first) return a.first < b.first; const uint32_t x = a.second * 2654435761u, y = b.second * 2654435761u; return x < y; };   // equally unused ones: spread over the layers
    for (auto& [z, c] : cls) {
        auto& [a, b] = c; if (a.empty() || b.empty()) continue; std::sort(a.rbegin(), a.rend()); const size_t m = std::min<size_t>(b.size(), 64); std::partial_sort(b.begin(), b.begin() + ptrdiff_t(m), b.end(), less); size_t k = 0;
        for (auto& x : a) {
            const auto full = [&](uint32_t v) { const uint32_t l = v / per_; return l != x.second / per_ && (ndl_[l] + 1) * size_[l] > stcap_; };   // the staging area for prefill must hold all experts of a layer that are on the disk
            while (k < m && (full(b[k].second) || std::find(busy.begin(), busy.end(), b[k].second) != busy.end())) k++; if (n == LIFTS || k == m || x.first <= b[k].first * 1.5f + 1.0f) break;
            Place &p = place_[x.second], &q = place_[b[k].second]; std::memcpy(static_cast<char*>(host_[q.buf].map) + q.off, static_cast<char*>(ring_.map) + uint64_t(p.ring) * slot_, z); rown_[size_t(p.ring)] = -1; rage_[size_t(p.ring)] = 0;
            p = Place{false, q.buf, q.off}; q = Place{}; q.dev = false; q.disk = true; ndl_[x.second / per_]--; ndl_[b[k].second / per_]++; point(x.second); point(b[k].second); stale_ = true; lifts_++; k++; n++;
        }
    }
}
std::vector<Device::CopyOp> Experts::cold(uint32_t l) {
    std::vector<Device::CopyOp> v; if (ndisk_) {                   // half (l & 1) of the staging area: free again when the copies of layer l - 2 are done
        const uint64_t so = PERSISTENT_SLOTS * slot_ + (l & 1) * stcap_, to0 = l % areas_ * scap_; uint64_t at = 0, to = 0; std::vector<std::pair<uint32_t, uint8_t*>> f; if (l > 1) d_.wait_copies(l - 1);
        for (uint32_t e = 0; e < per_; e++) { const Place& p = place_[l * per_ + e]; if (p.dev) continue; if (p.disk) { if (at + size_[l] > stcap_) throw std::runtime_error("experts: staging area too small"); f.push_back({e, static_cast<uint8_t*>(ring_.map) + so + at}); v.push_back({&ring_, &scratch_, size_[l], so + at, to0 + to}); at += size_[l]; } to += size_[l]; }
        fetch(l, f);
    } for (auto& c : cold_[l]) v.push_back({&host_[c.buf], &scratch_, c.n, c.from, c.to}); return v; }
std::string Experts::usage() const { std::ostringstream s; const auto* u = static_cast<const uint32_t*>(usec.map); for (uint32_t l = 0; l < nl_; l++) for (uint32_t e = 0; e < per_; e++) s << u[l * per_ + e] << (e + 1 < per_ ? ' ' : '\n'); return s.str(); }
void Experts::addresses() {
    const uint64_t sa = d_.address(scratch_); std::vector<uint64_t> bv, bh, a(place_.size()), a2(place_.size()); for (auto& b : vram_) bv.push_back(d_.address(b)); for (auto& b : host_) bh.push_back(d_.address(b));
    for (uint32_t l = 0; l < nl_; l++) {
        auto& c = cold_[l]; c.clear(); ncold_[l] = 0; uint64_t to = 0; const uint64_t so = l % areas_ * scap_;
        for (uint32_t e = 0; e < per_; e++) {
            const uint32_t i = l * per_ + e; const Place& p = place_[i]; if (p.disk) { ncold_[l]++; a[i] = d_.address(ring_) + uint64_t(std::max(0, p.ring)) * slot_; a2[i] = sa + so + to; to += size_[l]; continue; } a[i] = a2[i] = (p.dev ? bv : bh)[p.buf] + p.off; if (p.dev) continue; ncold_[l]++;
            if (!c.empty() && c.back().buf == p.buf && c.back().from + c.back().n == p.off && c.back().to + c.back().n == so + to) c.back().n += size_[l];   /* one from the disk may lie between two neighbours (E-089) */ else c.push_back({p.buf, p.off, so + to, size_[l]}); a2[i] = sa + so + to; to += size_[l];
        }
        if (to > scap_) throw std::runtime_error("experts: scratch area too small");
    }
    std::memcpy(table.map, a.data(), a.size() * 8); std::memcpy(table2.map, a2.data(), a2.size() * 8);
}
void Experts::point(uint32_t i) { const Place& p = place_[i]; static_cast<uint64_t*>(table.map)[i] = p.dup >= 0 ? d_.address(scratch_) + uint64_t(p.dup) * slot_ : p.disk ? d_.address(ring_) + uint64_t(std::max(0, p.ring)) * slot_ : d_.address(p.dev ? vram_[p.buf] : host_[p.buf]) + p.off; }
// Steps of an exchange: 0 home -> slot | 1 victim -> home of the promoted | 2 slot -> place of the victim. See Qwen4::land, the same scheme.
void Experts::land(bool wait) {
    if (!running_ || !d_.copy_done(ticket_, wait)) return; running_ = false; std::vector<Move> next;
    for (auto& m : flight_) {
        Place& a = place_[m.a];
        if (m.kind == 0) { a.dup = m.slot; dups_[size_t(m.slot)] = int32_t(m.a); point(m.a); }
        else if (m.kind == 1) { Place& b = place_[m.b]; std::swap(a.dev, b.dev); std::swap(a.buf, b.buf); std::swap(a.off, b.off); point(m.b); next.push_back({2, m.a, m.b, a.dup}); }
        else { dups_[size_t(a.dup)] = -1; a.dup = -1; point(m.a); }
        moves += m.kind != 1;
    }
    flight_ = next; stale_ = true;
}
void Experts::take_off() {
    if (flight_.empty()) return; std::vector<Device::CopyOp> v;
    for (auto& m : flight_) {
        const Place& a = place_[m.a]; const uint64_t n = size(m.a); const bool ok = m.kind == 0 ? !a.dev : m.kind == 1 ? !a.dev && a.dup >= 0 && place_[m.b].dev && size(m.b) == n : a.dev && a.dup >= 0; if (!ok) throw std::runtime_error("expert exchange is inconsistent");
        if (m.kind == 0) v.push_back({&host_[a.buf], &scratch_, n, a.off, uint64_t(m.slot) * slot_}); else if (m.kind == 1) v.push_back({&vram_[place_[m.b].buf], &host_[a.buf], n, place_[m.b].off, a.off}); else v.push_back({&scratch_, &vram_[a.buf], n, uint64_t(a.dup) * slot_, a.off});
    }
    ticket_ = d_.copy_async(v); running_ = true;
}
void Experts::clear() {
    while (!flight_.empty()) { if (!running_) take_off(); land(true); }
    for (auto& d : dups_) if (d >= 0) { place_[size_t(d)].dup = -1; d = -1; stale_ = true; }
    if (stale_) { addresses(); stale_ = false; }
}
void Experts::verify(const char* when) {
    std::vector<uint8_t> want(24 * slot_), have(slot_); size_t bad = 0, dev = 0, host = 0;
    for (uint32_t l = 0; l < nl_; l++) for (uint32_t e = 0; e < per_; e += 24) {
        const uint32_t c = std::min(24u, per_ - e); std::vector<std::pair<uint32_t, uint8_t*>> v; for (uint32_t k = 0; k < c; k++) { std::memset(want.data() + k * slot_, 0, slot_); if (!place_[l * per_ + e + k].disk) v.push_back({e + k, want.data() + k * slot_}); } fetch(l, v);
        for (auto& x : v) { const Place& p = place_[l * per_ + x.first]; const uint8_t* h = have.data(); if (p.dev) { d_.download(vram_[p.buf], have.data(), size_[l], p.off); dev++; } else { h = static_cast<const uint8_t*>(host_[p.buf].map) + p.off; host++; }
            if (std::memcmp(h, x.second, size_[l])) { size_t a = 0; while (h[a] == x.second[a]) a++; if (bad++ < 12) std::fprintf(stderr, "  WRONG: layer %u expert %u in %s, block %u offset %llu, size %llu, first difference at byte %zu\n", l, x.first, p.dev ? "VRAM" : "RAM", p.buf, (unsigned long long)p.off, (unsigned long long)size_[l], a); } }
    }
    std::fprintf(stderr, "check %s: %zu experts in VRAM and %zu in RAM compared with the file, %zu wrong\n", when, dev, host, bad);
}
void Experts::before(uint32_t tokens, bool small) {
    const auto* u = static_cast<const uint32_t*>(usec.map); const float dec = std::pow(DECAY, float(std::max(1u, last_)));
    // The counts of a long pass arrive in one lump. Spread over its tokens they would have decayed on the way; without this factor a prefill pass of 1024
    // tokens weighs seven times too much, and the placement cannot follow the text that comes after it.
    static const bool lump = std::getenv("RX_LUMP") != nullptr; const float w = lump || last_ <= 1 ? 1.0f : (1 - std::pow(DECAY, float(last_))) / ((1 - DECAY) * float(last_));
    for (uint32_t i = 0; i < place_.size(); i++) { const uint32_t n = u[i] - seen_[i]; score_[i] = score_[i] * dec + float(n) * w; if (n) { seen_[i] = u[i]; const bool in = place_[i].dev || place_[i].dup >= 0; if (last_ <= 8) { uses += n; if (in) hits += n; } } }
    last_ = tokens; if (!small) {
        clear();
        // Only the persistent first 256 slots survive staging for prefill.
        for (size_t s = PERSISTENT_SLOTS; s < rown_.size(); ++s) {
            if (rown_[s] >= 0) place_[size_t(rown_[s])].ring = -1;
            rown_[s] = -1;
            rage_[s] = 0;
        }
        static const bool chk = std::getenv("RX_CHECK_EXPERTS") != nullptr; if (chk && ndisk_ && !settle_) verify("before reading"); settle_ = true; return; }
    if (ndisk_) lift();
    size_t n = adapt(0); static const char* e = std::getenv("RX_SETTLE"); const int rounds = e ? std::atoi(e) : settle_rounds; for (int i = 0; settle_ && i < rounds && n; i++) { d_.copy_done(ticket_, true); n = adapt(0); } settle_ = false;
}
size_t Experts::adapt(uint32_t) {
    static const bool off = std::getenv("RX_NO_ADAPT") != nullptr; if (off) return 0; land(false); if (running_) return 0;
    using C = Candidate;
    auto& cls = by_size_;
    auto& in = incoming_;
    auto& du = duplicates_;
    in.clear(); du.clear();
    for (auto& entry : cls) { entry.second.first.clear(); entry.second.second.clear(); }
    for (uint32_t layer = 0; layer + fixed_ < nl_; ++layer) {
        auto& candidates = cls[size_[layer]];
        for (uint32_t i = layer * per_; i < (layer + 1) * per_; ++i) {
            const Place& p = place_[i];
            const float v = score_[i] + 0.1f * prior_[i];
            if (p.dup >= 0) { du.emplace_back(v, i); candidates.first.emplace_back(v, i); }
            else if (p.dev) candidates.second.emplace_back(v, i);
            else if (v > 1.0f && !p.disk) in.emplace_back(v, i);
        }
    }
    std::vector<uint32_t> busy; for (auto& m : flight_) busy.push_back(m.a); const auto free = [&](uint32_t i) { return std::find(busy.begin(), busy.end(), i) == busy.end(); }; const size_t n0 = flight_.size();
    const auto top = [](std::vector<C>& v, size_t n, bool high) { n = std::min(n, v.size()); std::partial_sort(v.begin(), v.begin() + ptrdiff_t(n), v.end(), [&](const C& a, const C& b) { return high ? a.first > b.first : a.first < b.first; }); return n; };
    size_t left = SWAPS; for (auto& [z, c] : cls) { if (c.first.empty() || c.second.empty()) continue; const size_t np = std::min(top(c.first, SWAPS, true), top(c.second, SWAPS, false));
        for (size_t k = 0; k < np && left && c.first[k].first > c.second[k].first * 1.5f + 1.0f; k++) { const uint32_t a = c.first[k].second, b = c.second[k].second, la = a / per_, lb = b / per_; if (!free(a) || (la != lb && (ncold_[lb] + 1) * z > scap_)) continue; ncold_[la]--; ncold_[lb]++; flight_.push_back({1, a, b, -1}); busy.push_back(a); left--; } }
    const size_t ni = top(in, SWAPS, true), nd = top(du, 2 * SWAPS, false); size_t s = 0, w = 0;
    for (size_t k = 0; k < ni; k++) {
        while (s < dups_.size() && dups_[s] != -1) s++; int32_t slot = int32_t(s);
        if (s == dups_.size()) { while (w < nd && !free(du[w].second)) w++; if (w == nd || in[k].first <= du[w].first * 1.5f + 1.0f) break; Place& v = place_[du[w].second]; slot = v.dup; v.dup = -1; point(du[w].second); w++; }
        dups_[size_t(slot)] = -2; flight_.push_back({0, in[k].second, ~0u, slot});
    }
    take_off(); return flight_.size() - n0;
}
}
