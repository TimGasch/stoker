#include "session.hpp"
#include "json.hpp"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
namespace rx {
static size_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return size_t(std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin()); }
void Session::keep_in(const std::string& path) {
    file_ = path; if (!std::ifstream(path)) return;
    try { const double t = now(); model.load(path); hist_ = model.tokens(); stored_ = hist_.size(); model.save(0); saved_[0].tokens = hist_; saved_[0].used = ++clock_; std::fprintf(stderr, "state with %zu tokens read from %s in %.1f s\n", stored_, path.c_str(), now() - t); }
    catch (std::exception& e) { model.reset(); hist_.clear(); std::fprintf(stderr, "state file not used: %s\n", e.what()); }
}
GenStats Session::generate(const std::vector<int32_t>& p, const GenOpts& o, const std::function<bool(std::string_view)>& emit, size_t stable) {
    GenStats st; st.prompt = uint32_t(p.size()); if (p.empty()) throw std::runtime_error("empty prompt"); if (p.size() + 16 > model.ctx) throw std::runtime_error("prompt does not fit into the context");
    // The longest snapshot that is a true prefix of the prompt and whose attention entries are still in place.
    double t = now(); const size_t valid = common(hist_, p); int best = -1; size_t n = 0;
    if (o.reuse) for (uint32_t i = 0; i < LM::SLOTS; i++) { const auto& s = saved_[i].tokens; if (s.size() > n && s.size() < p.size() && s.size() <= valid && common(s, p) == s.size()) { best = int(i); n = s.size(); } }
    if (best >= 0) { model.restore(uint32_t(best)); saved_[best].used = ++clock_; } else model.reset();
    hist_ = p; st.reused = uint32_t(n);
    // The last token is always evaluated after the snapshot, so an identical prompt can start from it.
    const size_t cut = stable && stable < p.size() ? stable : p.size() - 1;
    if (cut > n) {
        model.prefill(p.data() + n, uint32_t(cut - n));
        uint32_t s = 0; for (uint32_t i = 1; i < LM::SLOTS; i++) if (saved_[i].used < saved_[s].used) s = i;
        model.save(s); saved_[s].tokens.assign(p.begin(), p.begin() + ptrdiff_t(cut)); saved_[s].used = ++clock_;
        if (!file_.empty() && cut >= stored_ + 16384) try { const double w = now(); model.store(file_); stored_ = cut; std::fprintf(stderr, "state with %zu tokens stored in %.1f s\n", cut, now() - w); } catch (std::exception& e) { std::fprintf(stderr, "state not stored: %s\n", e.what()); file_.clear(); }
    }
    Sampler sm(o.sample); const bool lg = sm.needs_logits(); const LM::Pick pick = [&](const float* l) { return sm.pick(l, model.vocab); };
    if (const size_t from = std::max(cut, n); p.size() - 1 > from) model.prefill(p.data() + from, uint32_t(p.size() - 1 - from));
    model.eval(&p.back(), 1, lg); std::vector<int32_t> out{lg ? pick(model.logits()) : int32_t(model.argmax()[0])};
    st.prefill_s = now() - t; t = now();
    std::string text; size_t sent = 0, i = 0; size_t hold = 0; for (auto& s : o.stop) hold = std::max(hold, s.size());
    const int32_t ie = tok.find("<|im_end|>"), end = ie >= 0 ? ie : tok.find("<|tool_response>"); bool run = true;   // second end mark: Qwen; Gemma waits for a tool there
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
        const uint32_t nd = model.has_mtp() ? o.drafts : 0; if (model.pos + nd + 2 > model.ctx) break;
        const int32_t next = out.back(); st.steps++;
        if (nd) model.speculate(next, nd, out, lg ? pick : LM::Pick{}); else { model.eval(&next, 1, lg); out.push_back(lg ? pick(model.logits()) : int32_t(model.argmax()[0])); }
    }
    hist_.insert(hist_.end(), out.begin(), out.end()); hist_.resize(std::min<size_t>(hist_.size(), model.pos)); st.decode_s = now() - t;
    return st;
}
}
