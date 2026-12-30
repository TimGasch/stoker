#include "session.hpp"
#include "json.hpp"
#include <algorithm>
#include <array>
#include <unordered_map>
#include <cstdio>
#include <fstream>
#include <stdexcept>
namespace rx {
static size_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin()); }
void Session::clear() {
    model.reset();
    hist_.clear();
    latest_ = -1;
    for (auto& s : saved_) s = {};
}
// Preserve the same prefill boundary as an uninterrupted conversation. The
// decoded tail can change when the client renders the next chat template.
bool Session::checkpoint() {
    if (latest_ < 0) return false;
    model.restore(uint32_t(latest_));
    hist_ = saved_[latest_].tokens;
    return true;
}
void Session::adopt() {
    hist_ = model.tokens();
    model.save(0);
    saved_[0] = {hist_, ++clock_};
    latest_ = 0;
}
void Session::keep_in(const std::string& path) {
    file_ = path; if (!std::ifstream(path)) return;
    try { const double t = now(); model.load(path); adopt(); stored_ = hist_.size(); std::fprintf(stderr, "state with %zu tokens read from %s in %.1f s\n", stored_, path.c_str(), now() - t); }
    catch (std::exception& e) { clear(); std::fprintf(stderr, "state file not used: %s\n", e.what()); }
}
// In the history a picture is known by its hash, not by the placeholder ids, so that another picture is never taken for the same start.
static std::vector<int32_t> known_tokens(const std::vector<int32_t>& p, const std::vector<ImageSpan>& images) {
    std::vector<int32_t> known = p;
    for (const auto& im : images) for (size_t k = 0; k < size_t(im.gw) * im.gh && im.at + k < known.size(); k++) known[im.at + k] = -1 - int32_t(im.hash % 0x7ffffff0ull);
    return known;
}
// The longest snapshot that is a true prefix of the prompt and whose attention entries are still in place, or the state itself.
Session::Reuse Session::reuse_of(const std::vector<int32_t>& known, const GenOpts& o) const {
    Reuse r; if (!o.reuse) return r;
    const size_t valid = common(hist_, known);
    for (uint32_t i = 0; i < LM::SLOTS; i++) { const auto& s = saved_[i].tokens; if (s.size() > r.tokens && s.size() < known.size() && s.size() <= valid && common(s, known) == s.size()) { r.slot = int(i); r.tokens = s.size(); } }
    r.live = o.live && model.pos > r.tokens && model.pos < known.size() && hist_.size() == model.pos && valid >= model.pos;
    if (r.live) r.tokens = model.pos;
    return r;
}
size_t Session::reusable(const std::vector<int32_t>& prompt, const GenOpts& o) const { return reuse_of(known_tokens(prompt, o.images), o).tokens; }
Session::Start Session::start_turn(const std::vector<int32_t>& p, const GenOpts& o, Sampler& sm, size_t stable) {
    if (p.empty()) throw std::runtime_error("empty prompt"); if (p.size() + 16 > model.ctx) throw std::runtime_error("prompt does not fit into the context");
    std::vector<int32_t> known = known_tokens(p, o.images);
    const Reuse r = reuse_of(known, o); const int best = r.slot; const size_t n = r.tokens;
    if (r.live) {}   // the state still holds the conversation with its last answer: go on from there
    else if (best >= 0) { model.restore(uint32_t(best)); saved_[best].used = ++clock_; } else model.reset();
    latest_ = best;
    hist_ = known;
    for (const auto& im : o.images) if (im.at >= n) model.add_image(im);   // earlier ones came back with the snapshot
    // The last token is always evaluated after the snapshot, so an identical prompt can start from it.
    const size_t cut = stable && stable < p.size() ? stable : p.size() - 1;
    if (cut > n) {
        model.prefix(p.data() + n, uint32_t(cut - n));
        uint32_t s = 0; for (uint32_t i = 1; i < LM::SLOTS; i++) if (saved_[i].used < saved_[s].used) s = i;
        model.save(s); latest_ = int(s); saved_[s].tokens.assign(known.begin(), known.begin() + ptrdiff_t(cut)); saved_[s].used = ++clock_;
        if (!named_ && !file_.empty() && cut >= stored_ + 16384 && model.state_storable()) try { const double w = now(); model.store(file_); stored_ = cut; std::fprintf(stderr, "state with %zu tokens stored in %.1f s\n", cut, now() - w); } catch (std::exception& e) { std::fprintf(stderr, "state not stored: %s\n", e.what()); file_.clear(); }
    }
    const bool lg = sm.needs_logits();
    if (const size_t from = std::max(cut, n); p.size() - 1 > from) model.prefix(p.data() + from, uint32_t(p.size() - 1 - from));
    model.eval(&p.back(), 1, lg);
    return {lg ? sm.pick(model.logits(), model.vocab) : int32_t(model.argmax()[0]), n, cut, std::move(known)};
}
void Session::finish_turn(const std::vector<int32_t>& out) { hist_.insert(hist_.end(), out.begin(), out.end()); hist_.resize(std::min<size_t>(hist_.size(), model.pos)); }
GenStats Session::generate(const std::vector<int32_t>& p, const GenOpts& o, const std::function<bool(std::string_view)>& emit, size_t stable) {
    GenStats st; st.prompt = uint32_t(p.size());
    double t = now(); Sampler sm(o.sample); const bool lg = sm.needs_logits(); const LM::Pick pick = [&](const float* l) { return sm.pick(l, model.vocab); };
    const Start start = start_turn(p, o, sm, stable); const size_t n = start.reused, cut = start.cut; const std::vector<int32_t>& known = start.known; st.reused = uint32_t(n);
    std::vector<int32_t> out{start.first};
    st.prefill_s = now() - t; t = now();
    std::string text; size_t sent = 0, i = 0; size_t hold = 0; for (auto& s : o.stop) hold = std::max(hold, s.size());
    const int32_t ie = tok.find("<|im_end|>"), end = ie >= 0 ? ie : tok.find("<|tool_response>"); bool run = true;   // second end mark: Qwen; Gemma waits for a tool there
    const uint32_t lookup = o.lookup && !lg ? model.lookup_min_batch() : 0;
    std::unordered_map<uint64_t, size_t> prior, pairs;
    const bool short_matches = lookup == 2;
    size_t indexed = 2;
    const auto token = [&](size_t i) { return i < p.size() ? p[i] : out[i - p.size()]; };
    const auto key = [&](size_t i) {
        return (uint64_t(token(i - 2)) << 42) ^ (uint64_t(token(i - 1)) << 21) ^ uint64_t(token(i));
    };
    std::array<int32_t, 8> proposed{};
    size_t resume = 0;    // with drafts: where the source of a copy goes on after one differing token (a renamed word)
    while (run) {
        for (; i < out.size() && run; i++) {
            if (!o.ignore_eos && (out[i] == tok.eos() || out[i] == end)) { st.finish = "stop"; run = false; break; }
            text += tok.bytes(out[i]); st.generated++;
            for (auto& s : o.stop) { const size_t f = s.empty() ? std::string::npos : text.find(s, sent > s.size() ? sent - s.size() : 0); if (f != std::string::npos) { text.resize(std::max(f, sent)); st.finish = "stop"; run = false; } }
            if (st.generated >= o.max_tokens) run = false;
        }
        const size_t e = run ? sent + utf8_complete(std::string_view(text).substr(sent, text.size() > sent + hold ? text.size() - sent - hold : 0)) : text.size();
        if (e > sent) { if (!emit(std::string_view(text).substr(sent, e - sent))) { st.finish = "cancel"; run = false; } sent = e; }
        if (!run) break;
        // Only the first token has been sampled. A different stream may have
        // used the model, leaving this stream's stable checkpoint restored.
        if (st.generated == 1 && sent && o.yield_first && cut && n == cut && o.images.empty()) {
            const double pause = now();
            if (o.yield_first()) {
                t += now() - pause;
                if (hist_.size() != cut || common(hist_, known) != cut)
                    throw std::runtime_error("session checkpoint changed during yield");
                hist_ = known;
                if (cut < p.size() - 1) model.prefix(p.data() + cut, uint32_t(p.size() - 1 - cut));
                model.eval(&p.back(), 1, lg);
            }
        }
        const uint32_t nd = model.has_mtp() ? o.drafts : 0; if (model.pos + nd + 2 > model.ctx) break;
        const int32_t next = out.back(); st.steps++;
        if (lookup && o.max_tokens - st.generated >= 4 && model.ctx - model.pos >= 4) {
            const size_t last = p.size() + out.size() - 1;
            constexpr uint64_t pair_mask = (1ull << 42) - 1;
            for (; indexed < last; ++indexed) {
                const auto k = key(indexed);
                prior[k] = indexed;
                if (short_matches) pairs[k & pair_mask] = indexed;
            }
            const auto match = last >= 2 ? prior.find(key(last)) : prior.end();
            const bool room = o.max_tokens - st.generated >= 8 && model.ctx - model.pos >= 8;
            // With a draft block a step without a match still brings about two tokens: a pass of 4 does not pay then, so only
            // long matches are verified, and after one differing token the same source is read on.
            const bool strong = match != prior.end() && match->second >= 4 && token(match->second-3) == token(last-3) && token(match->second-4) == token(last-4);
            if (nd && room && resume && resume + 8 < last && match == prior.end()) {
                const size_t from = resume, before = out.size(); resume = 0;
                proposed[0] = next;
                for (uint32_t j = 1; j < 8; ++j) proposed[j] = token(from + j);
                model.verify_lookup(proposed.data(), 8, out);
                const size_t a = out.size() - before;
                if (a >= 2 && a < 8 && out.back() != proposed[a]) resume = from + a;
                continue;
            }
            if (match != prior.end() && (!nd || strong)) {
                const size_t prev = match->second, before = out.size();
                // Require a longer match before using the most expensive batch.
                const uint32_t count = strong && room ? 8 : 4;
                for (uint32_t j = 0; j < count; ++j) proposed[j] = token(prev + j % (last - prev));
                model.verify_lookup(proposed.data(), count, out);
                const size_t a = out.size() - before;
                resume = a >= 2 && a < count && out.back() != proposed[a] && last - prev > count ? prev + a : 0;
                continue;
            } else if (short_matches && last >= 2) {
                const auto pair = pairs.find(key(last) & pair_mask);
                if (pair != pairs.end()) {
                    proposed[0] = next;
                    proposed[1] = token(pair->second + 1);
                    model.verify_lookup(proposed.data(), 2, out);
                    continue;
                }
            }
        }
        if (nd) model.speculate(next, nd, out, lg ? pick : LM::Pick{}); else { model.eval(&next, 1, lg); out.push_back(lg ? pick(model.logits()) : int32_t(model.argmax()[0])); }
    }
    finish_turn(out); st.decode_s = now() - t;
    return st;
}
}
