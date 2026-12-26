#include "tokenizer.hpp"
#include <algorithm>
#include <stdexcept>
namespace rx {
namespace {
struct Range { uint32_t a, b; uint8_t k; };
const Range R[] = {
#include "unicode_tables.inc"
};
enum { O = 0, L = 1, M = 2, N = 3, S = 4, LU = 5, LL = 6 };
int cls(uint32_t c) { auto i = std::upper_bound(std::begin(R), std::end(R), c, [](uint32_t v, const Range& r) { return v < r.a; }); return i != std::begin(R) && c <= (i - 1)->b ? (i - 1)->k : O; }
// Decodes one code point; invalid bytes count as one unit of class "other".
uint32_t next(std::string_view s, size_t i, size_t& n) {
    const auto b = [&](size_t k) { return k < s.size() ? uint8_t(s[k]) : 0u; }; const uint32_t c = b(i); n = 1;
    if (c < 0x80) return c;
    const size_t k = c >= 0xf0 && c < 0xf8 ? 4 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xc2 && c < 0xe0 ? 2 : 0; if (!k) return 0xfffd;
    uint32_t v = c & (0xffu >> (k + 1)); for (size_t j = 1; j < k; j++) { if ((b(i + j) & 0xc0) != 0x80) return 0xfffd; v = v << 6 | (b(i + j) & 0x3f); }
    n = k; return v;
}
std::string utf8(uint32_t c) { std::string s; if (c < 0x80) s += char(c); else if (c < 0x800) { s += char(0xc0 | c >> 6); s += char(0x80 | (c & 63)); } else { s += char(0xe0 | c >> 12); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); } return s; }
}
// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> split_words(std::string_view s, Split how) {
    const bool marks = how != Split::Qwen2, tek = how == Split::Tekken || how == Split::O200k, o200 = how == Split::O200k;   // Tekken: words also end where lower case is followed by upper case, digits in groups of 3 from the right, no contractions, '/' like line ends after symbols
    struct C { uint32_t c; size_t at; int k; }; std::vector<C> v; for (size_t i = 0, n; i < s.size(); i += n) { const uint32_t c = next(s, i, n); int k = cls(c); if (!tek && k >= LU) k = L; if (k == M && !marks) k = O; v.push_back({c, i, k}); }
    const size_t E = v.size(); v.push_back({0, s.size(), -1}); std::vector<std::string_view> out;
    const auto nl = [&](size_t i) { return i < E && (v[i].c == '\r' || v[i].c == '\n'); }; const auto word = [&](size_t i) { return i < E && (v[i].k == L || v[i].k == M); }; const auto sym = [&](size_t i) { return i < E && (v[i].k == O || (tek && v[i].k == M)); };
    const auto up = [&](size_t i) { return i < E && (v[i].k == LU || v[i].k == L || v[i].k == M); }; const auto down = [&](size_t i) { return i < E && (v[i].k == LL || v[i].k == L || v[i].k == M); };
    const auto low = [&](size_t i) { const uint32_t c = i < E ? v[i].c : 0; return c >= 'A' && c <= 'Z' ? c + 32 : c == 0x17f ? uint32_t('s') : c; };
    for (size_t i = 0; i < E;) {
        size_t e = i;
        if (tek) {
            const bool letter = up(i) || down(i); const size_t b = letter ? i : i + 1;
            if (letter || (!nl(i) && v[i].k != N && (up(b) || down(b)))) {   // [prefix] U* L+ | [prefix] U+ L*, U and L share letters without case
                size_t u = b; while (up(u)) u++; e = u; while (down(e)) e++;
                if (e == u && u > b) { size_t j = u; while (j > b && !down(j - 1)) j--; if (j > b) e = j; }       // U* gives back characters until L+ has one
            }
            if (o200 && e > i && e < E && v[e].c == '\'') { const uint32_t a = low(e + 1), b = low(e + 2); if (a == 's' || a == 't' || a == 'm' || a == 'd') e += 2; else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e += 3; }   // the word takes its contraction along
            if (e == i && v[i].k == N) { size_t j = i; while (j < E && v[j].k == N) j++; e = o200 ? i + std::min<size_t>(3, j - i) : i + ((j - i) % 3 ? (j - i) % 3 : 3); }
            if (e == i) { size_t j = i + (v[i].c == ' ' ? 1 : 0); if (sym(j)) { while (sym(j)) j++; while (nl(j) || (j < E && v[j].c == '/')) j++; e = j; } }
        } else if (v[i].c == '\'') { const uint32_t a = low(i + 1), b = low(i + 2); if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2; else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3; }
        if (!tek && e == i && (word(i) || (!nl(i) && v[i].k != N && word(i + 1)))) { e = i + (word(i) ? 0 : 1); while (word(e)) e++; }
        if (!tek && e == i && v[i].k == N) e = i + 1;
        if (!tek && e == i) { size_t j = i + (v[i].c == ' ' ? 1 : 0); if (sym(j)) { while (sym(j)) j++; while (nl(j)) j++; e = j; } }
        if (e == i) {   // white space
            size_t j = i, last = 0; while (j < E && v[j].k == S) { if (nl(j)) last = j + 1; j++; }
            e = last ? last : j == E || j == i + 1 ? j : j - 1;   // \s+(?!\S) leaves one blank for the next word
        }
        if (e == i) e = i + 1;
        out.push_back(s.substr(v[i].at, v[e].at - v[i].at)); i = e;
    }
    return out;
}
Tokenizer::Tokenizer(const Gguf& f) {
    const bool gem = f.str("tokenizer.ggml.model") == "gemma4"; const std::string pre = gem ? "gemma4" : f.str("tokenizer.ggml.pre");
    if (!gem) if (f.str("tokenizer.ggml.model") != "gpt2" || (pre != "qwen2" && pre != "qwen35" && pre != "qwen4" && pre != "tekken" && pre != "tekken-num3" && pre != "inkling2")) throw std::runtime_error("tokenizer '" + pre + "' is not supported yet");
    if (pre == "tekken") throw std::runtime_error("tokenizer 'tekken' without digit groups is not supported yet");
    how_ = gem ? Split::Gemma : pre == "qwen2" ? Split::Qwen2 : pre == "tekken-num3" ? Split::Tekken : pre == "inkling2" ? Split::O200k : Split::Marks; whole_ = pre == "qwen4" || how_ == Split::Tekken || how_ == Split::O200k; bos_ = f.num("tokenizer.ggml.add_bos_token", 0) != 0 ? int32_t(f.num("tokenizer.ggml.bos_token_id", -1)) : -1; eos_ = int32_t(f.num("tokenizer.ggml.eos_token_id", -1));
    const auto& tok = f.kv.at("tokenizer.ggml.tokens").strs; const auto& ty = f.kv.at("tokenizer.ggml.token_type").nums; const auto& mg = f.kv.at("tokenizer.ggml.merges").strs;
    std::unordered_map<uint32_t, uint8_t> back; std::string uni[256]; uint32_t x = 256;     // GPT-2 byte alphabet
    for (uint32_t b = 0; b < 256; b++) { const bool p = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174); const uint32_t c = p ? b : x++; uni[b] = utf8(c); back[c] = uint8_t(b); }
    std::unordered_map<std::string_view, int32_t> id; id.reserve(tok.size() * 2); text_.resize(tok.size()); type_.resize(tok.size());
    for (size_t i = 0; i < tok.size(); i++) {
        type_[i] = uint8_t(ty.at(i)); id.emplace(tok[i], int32_t(i));
        if (type_[i] == 3 || type_[i] == 4) { text_[i] = tok[i]; special_[tok[i]] = int32_t(i); by_len_.push_back({tok[i], int32_t(i)}); if (!tok[i].empty()) lead_[uint8_t(tok[i][0])] = true; continue; }
        if (gem) {
            if (type_[i] == 6) { const int v = std::stoi(tok[i].substr(3, 2), nullptr, 16); text_[i] = std::string(1, char(v)); byte_[v] = int32_t(i); continue; }
            words_.emplace(tok[i], int32_t(i)); for (size_t j = 0; j < tok[i].size();) if (tok[i].compare(j, 3, "\xe2\x96\x81") == 0) { text_[i] += ' '; j += 3; } else text_[i] += tok[i][j++]; continue;
        }
        for (size_t j = 0, n; j < tok[i].size(); j += n) { auto e = back.find(next(tok[i], j, n)); if (e != back.end()) text_[i] += char(e->second); }
        if (whole_) words_.emplace(text_[i], int32_t(i));
    }
    std::sort(by_len_.begin(), by_len_.end(), [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    if (!gem) for (int b = 0; b < 256; b++) { auto i = id.find(uni[b]); byte_[b] = i == id.end() ? -1 : i->second; }
    merge_.reserve(mg.size() * 2);
    for (size_t r = 0; r < mg.size(); r++) {
        const size_t p = mg[r].find(' ', 1); if (p == std::string::npos) continue; const std::string a = mg[r].substr(0, p), b = mg[r].substr(p + 1), c = a + b;
        auto i = id.find(a), j = id.find(b), k = id.find(c); if (i != id.end() && j != id.end() && k != id.end()) merge_.emplace(uint64_t(uint32_t(i->second)) << 32 | uint32_t(j->second), std::pair<uint32_t, int32_t>{uint32_t(r), k->second});
    }
}
void Tokenizer::line(std::string_view raw, std::vector<int32_t>& out) const {
    std::string p; for (char c : raw) { if (c == ' ') p += "\xe2\x96\x81"; else p += c; }
    if (p.find_first_not_of('\n') == std::string::npos) if (auto i = words_.find(p); i != words_.end()) { out.push_back(i->second); return; }
    struct Sym { int32_t id; int prev, next; size_t at, n; }; std::vector<Sym> y; std::string one;
    for (size_t i = 0, n; i < p.size(); i += n) { next(p, i, n); one.assign(p, i, n); auto w = words_.find(one); const int k = int(y.size()); y.push_back({w == words_.end() ? -1 : w->second, k - 1, k + 1, i, n}); }
    if (y.empty()) return; y.back().next = -1; struct Big { uint32_t rank; int l; int32_t a, b, to; }; const auto later = [](const Big& x, const Big& z) { return x.rank != z.rank ? x.rank > z.rank : x.l > z.l; }; std::vector<Big> h;
    const auto add = [&](int l) { if (l < 0 || y[size_t(l)].next < 0) return; const int32_t a = y[size_t(l)].id, b = y[size_t(y[size_t(l)].next)].id; if (a < 0 || b < 0) return; auto m = merge_.find(uint64_t(uint32_t(a)) << 32 | uint32_t(b)); if (m == merge_.end()) return; h.push_back({m->second.first, l, a, b, m->second.second}); std::push_heap(h.begin(), h.end(), later); };
    for (size_t i = 0; i + 1 < y.size(); i++) add(int(i));
    while (!h.empty()) {
        std::pop_heap(h.begin(), h.end(), later); const Big b = h.back(); h.pop_back(); Sym& l = y[size_t(b.l)]; if (l.n == 0 || l.id != b.a || l.next < 0 || y[size_t(l.next)].id != b.b) continue;
        Sym& r = y[size_t(l.next)]; l.id = b.to; l.n += r.n; r.n = 0; r.id = -2; l.next = r.next; if (r.next >= 0) y[size_t(r.next)].prev = b.l; add(l.prev); add(b.l);
    }
    for (int i = 0; i >= 0; i = y[size_t(i)].next) { const Sym& q = y[size_t(i)]; if (q.id >= 0) out.push_back(q.id); else for (size_t k = 0; k < q.n; k++) { const int32_t b = byte_[uint8_t(p[q.at + k])]; if (b < 0) throw std::runtime_error("byte without token"); out.push_back(b); } }
}
int32_t Tokenizer::find(const std::string& t) const { auto i = special_.find(t); return i == special_.end() ? -1 : i->second; }
void Tokenizer::piece(std::string_view p, std::vector<int32_t>& out) const {
    if (whole_) if (auto i = words_.find(std::string(p)); i != words_.end()) { out.push_back(i->second); return; }
    std::vector<int32_t> t; for (char c : p) { const int32_t b = byte_[uint8_t(c)]; if (b < 0) throw std::runtime_error("byte without token"); t.push_back(b); }
    while (t.size() > 1) {   // words are short; quadratic search is fine
        uint32_t best = ~0u; size_t at = 0; int32_t to = 0;
        for (size_t i = 0; i + 1 < t.size(); i++) { auto m = merge_.find(uint64_t(uint32_t(t[i])) << 32 | uint32_t(t[i + 1])); if (m != merge_.end() && m->second.first < best) { best = m->second.first; at = i; to = m->second.second; } }
        if (best == ~0u) break;
        t[at] = to; t.erase(t.begin() + ptrdiff_t(at) + 1);
    }
    out.insert(out.end(), t.begin(), t.end());
}
std::vector<int32_t> Tokenizer::encode(std::string_view s, bool special, const std::vector<std::pair<size_t, size_t>>& foreign) const {
    std::vector<int32_t> out; size_t from = 0; const auto plain = [&](size_t a, size_t b) { if (how_ == Split::Gemma) { for (size_t i = a; i < b;) { const bool nl = s[i] == '\n'; size_t e = i; while (e < b && (s[e] == '\n') == nl) e++; line(s.substr(i, e - i), out); i = e; } return; } for (auto w : split_words(s.substr(a, b - a), how_)) piece(w, out); };
    size_t f = 0; if (special) for (size_t i = 0; i < s.size();) {
        while (f < foreign.size() && foreign[f].second <= i) f++;
        if (f < foreign.size() && i >= foreign[f].first) { i = foreign[f].second; continue; }
        size_t n = 0; if (lead_[uint8_t(s[i])]) for (auto& e : by_len_) if (s.compare(i, e.first.size(), e.first) == 0) { plain(from, i); out.push_back(e.second); n = e.first.size(); break; }
        if (n) { i += n; from = i; } else i++;
    }
    plain(from, s.size()); return out;
}
}
