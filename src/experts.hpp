// Mixture-of-experts weights that do not fit into VRAM. Every expert has one home, VRAM or pinned system RAM; a table of GPU addresses tells the kernels
// where. Experts may differ in size from layer to layer (another quantisation); an exchange always takes place between two of the same size.
// Small passes use duplicates of popular cold experts in the scratch area, and those that stay popular change places with rarely used ones; all copies
// run on the copy queue beside the model. Prefill copies the cold experts of a layer into the scratch area before it computes them.
#pragma once
#include "diskread.hpp"
#include "vk.hpp"
#include <functional>
#include <memory>
#include <map>
#include <string>
#include <vector>
namespace rx {
class Experts {
public:
    struct Spec { uint32_t per = 0; std::vector<uint64_t> size; std::function<void(uint32_t layer, uint32_t expert, uint32_t* dst)> pack; std::vector<double> use; double room = 0; uint32_t used = 10, areas = 1, fixed = 0;
        // Optional read-ahead for a contiguous batch of experts in a single layer.
        std::function<void(uint32_t layer, uint32_t first, uint32_t count)> prefetch;
        // Third level: experts beyond host_room bytes of system RAM stay in the model file. disk names their three pieces, raw packs one piece into its place. Needs areas = 2.
        double host_room = 1e30; std::function<void(uint32_t layer, uint32_t expert, DiskPiece p[3])> disk; std::function<void(uint32_t layer, int piece, const uint8_t* src, uint32_t* dst)> raw; };   // per layer; bytes; writes one expert; counts or empty; VRAM bytes incl. scratch; experts per token and layer; scratch areas used in turns by the layers; last layers whose experts all stay in VRAM
    explicit Experts(Device& d) : d_(d) {}
    ~Experts();
    void load(const Spec& s);
    void reset();                                                // forgets the counts, keeps the placement
    int settle_rounds = 80;                                      // at most so many rounds of moving experts after a long pass
    void before(uint32_t tokens, bool small);                    // call before every pass, with the counters of the last one read back
    std::vector<Device::CopyOp> cold(uint32_t layer);            // copies that prefill needs before this layer; reads experts from the disk first. Call in the order of the layers
    bool on_disk() const { return ndisk_ > 0; }
    void need(uint32_t layer, const uint32_t* ids, size_t n);    // small passes with a third level: called when the router of a layer has run, brings missing experts into system RAM
    // before() accounts for a pass at the start of the next one. Include the
    // pending pass without mutating placement or charging it to the next client.
    void counts(uint64_t& total, uint64_t& hot) const {
        total = uses; hot = hits;
        if (!last_ || last_ > 8 || !usec.map) return;
        const auto* u = static_cast<const uint32_t*>(usec.map);
        for (size_t i = 0; i < place_.size(); ++i) {
            const uint32_t n = u[i] - seen_[i];
            total += n;
            if (place_[i].dev || place_[i].dup >= 0) hot += n;
        }
    }
    std::string usage() const;
    Buffer table, table2, use, usec;                             // addresses for small passes and for prefill, counters on the GPU and their copy
    uint64_t vram_bytes = 0, host_bytes = 0, uses = 0, hits = 0, moves = 0; uint32_t in_vram = 0;
private:
    using Candidate = std::pair<float, uint32_t>;
    using Candidates = std::vector<Candidate>;
    // Both placement passes run serially. Reuse their storage across generated tokens.
    std::map<uint64_t, std::pair<Candidates, Candidates>> by_size_;
    Candidates incoming_, duplicates_;
    struct Place { bool dev; uint32_t buf; uint64_t off; int32_t dup = -1; bool disk = false; int32_t ring = -1; }; struct Move { uint32_t kind, a, b; int32_t slot; }; struct Copy { uint32_t buf; uint64_t from, to, n; };
    void addresses(); void point(uint32_t i); void land(bool wait); void take_off(); void clear(); size_t adapt(uint32_t tokens);
    uint64_t size(uint32_t i) const { return size_[i / per_]; }
    Device& d_; uint32_t nl_ = 0, per_ = 0; std::vector<uint64_t> size_; uint64_t slot_ = 0, scap_ = 0; uint32_t last_ = 0, areas_ = 1, fixed_ = 0;   /* tokens of the last pass */ std::vector<Buffer> vram_, host_; Buffer scratch_;
    std::vector<Place> place_; std::vector<std::vector<Copy>> cold_; std::vector<uint32_t> seen_, ncold_; std::vector<float> score_, prior_; std::vector<int32_t> dups_; std::vector<Move> flight_; uint64_t ticket_ = 0; bool running_ = false, stale_ = false, settle_ = false;
    void verify(const char* when);                               // RX_CHECK_EXPERTS=1: compares every expert in VRAM and system RAM with the model file
    void lift();                                                 // popular experts from the disk take the places of rarely used ones in system RAM
    void fetch(uint32_t layer, const std::vector<std::pair<uint32_t, uint8_t*>>& v); Spec sp_; std::unique_ptr<DiskReader> rd_; uint32_t ndisk_ = 0, rslots_ = 0; std::vector<uint32_t> ndl_;   /* experts on the disk per layer */ Buffer ring_; uint64_t stcap_ = 0, tick_ = 0; std::vector<int32_t> rown_; std::vector<uint64_t> rage_; uint64_t dneed_ = 0, dread_ = 0, lifts_ = 0;
    static constexpr uint32_t PERSISTENT_SLOTS = 256;
    static constexpr float DECAY = 0.993f; static constexpr uint32_t SWAPS = 16, LIFTS = 24;
};
}
