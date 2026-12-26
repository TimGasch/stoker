#include "json.hpp"
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
namespace rx {
namespace {
struct P {
    std::string_view t; size_t i = 0;
    [[noreturn]] void bad(const char* w) { throw std::runtime_error(std::string("invalid JSON: ") + w); }
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) i++; }
    char at() { if (i >= t.size()) bad("unexpected end"); return t[i]; }
    void lit(std::string_view w) { if (t.substr(i, w.size()) != w) bad("literal"); i += w.size(); }
    uint32_t hex() { if (i + 4 > t.size()) bad("escape"); uint32_t v = 0; auto r = std::from_chars(t.data() + i, t.data() + i + 4, v, 16); if (r.ptr != t.data() + i + 4) bad("escape"); i += 4; return v; }
    std::string str() {
        std::string s; i++;
        for (;;) {
            char c = at(); i++; if (c == '"') return s; if (uint8_t(c) < 32) bad("control character"); if (c != '\\') { s += c; continue; }
            c = at(); i++;
            switch (c) {
                case 'n': s += '\n'; break; case 't': s += '\t'; break; case 'r': s += '\r'; break; case 'b': s += '\b'; break; case 'f': s += '\f'; break; case '"': case '\\': case '/': s += c; break;
                case 'u': { uint32_t v = hex(); if (v >= 0xd800 && v < 0xdc00 && t.substr(i, 2) == "\\u") { i += 2; const uint32_t w = hex(); if (w < 0xdc00 || w > 0xdfff) bad("surrogate"); v = 0x10000 + ((v - 0xd800) << 10) + (w - 0xdc00); }
                    if (v < 0x80) s += char(v); else if (v < 0x800) { s += char(0xc0 | v >> 6); s += char(0x80 | (v & 63)); } else if (v < 0x10000) { s += char(0xe0 | v >> 12); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); } else { s += char(0xf0 | v >> 18); s += char(0x80 | (v >> 12 & 63)); s += char(0x80 | (v >> 6 & 63)); s += char(0x80 | (v & 63)); } break; }
                default: bad("escape");
            }
        }
    }
    Json val(int depth) {
        if (depth > 64) bad("too deep"); ws(); Json j; const char c = at();
        if (c == '{') { j.kind = Json::Obj; i++; ws(); if (at() == '}') { i++; return j; } for (;;) { ws(); if (at() != '"') bad("key"); std::string k = str(); ws(); if (at() != ':') bad("colon"); i++; j.set(k, val(depth + 1)); ws(); if (at() == ',') { i++; continue; } if (at() == '}') { i++; return j; } bad("object"); } }
        if (c == '[') { j.kind = Json::Arr; i++; ws(); if (at() == ']') { i++; return j; } for (;;) { j.a.push_back(val(depth + 1)); ws(); if (at() == ',') { i++; continue; } if (at() == ']') { i++; return j; } bad("array"); } }
        if (c == '"') { j.kind = Json::Str; j.s = str(); return j; }
        if (c == 't') { lit("true"); j.kind = Json::Bool; j.b = true; return j; } if (c == 'f') { lit("false"); j.kind = Json::Bool; return j; } if (c == 'n') { lit("null"); return j; }
        auto r = std::from_chars(t.data() + i, t.data() + t.size(), j.n); if (r.ec != std::errc()) bad("number"); j.s = std::string(t.substr(i, size_t(r.ptr - t.data()) - i)); i = size_t(r.ptr - t.data()); j.kind = Json::Num; return j;
    }
};
size_t len(std::string_view s, size_t i) { const uint8_t c = uint8_t(s[i]); const size_t n = c < 0x80 ? 1 : c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0; for (size_t j = 1; j < n && i + j < s.size(); j++) if ((uint8_t(s[i + j]) & 0xc0) != 0x80) return 0; return n; }
}
Json Json::parse(std::string_view t) { P p{t}; Json j = p.val(0); p.ws(); if (p.i != t.size()) p.bad("trailing characters"); return j; }
std::string Json::dump() const {
    std::string r; bool first = true;
    switch (kind) {
        case Null: return "null"; case Bool: return b ? "true" : "false"; case Num: return s; case Str: return quote(s);
        case Arr: for (auto& e : a) { r += first ? "" : ", "; first = false; r += e.dump(); } return "[" + r + "]";
        default: for (auto& k : keys) { r += first ? "" : ", "; first = false; r += quote(k) + ": " + o.at(k).dump(); } return "{" + r + "}";
    }
}
size_t utf8_complete(std::string_view s) { for (size_t k = 1; k <= 3 && k <= s.size(); k++) { const uint8_t c = uint8_t(s[s.size() - k]); if (c < 0x80) break; if (c >= 0xc0) { const size_t n = len(s, s.size() - k); return n > k ? s.size() - k : s.size(); } } return s.size(); }
std::string quote(std::string_view s) {
    std::string o = "\""; char b[8];
    for (size_t i = 0; i < s.size();) {
        const char c = s[i]; const size_t n = len(s, i);
        if (!n || i + n > s.size()) { o += "\\ufffd"; i++; continue; }
        if (n > 1) { o.append(s, i, n); i += n; continue; }
        if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += "\\n"; else if (c == '\t') o += "\\t"; else if (c == '\r') o += "\\r"; else if (uint8_t(c) < 32) { std::snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += c;
        i++;
    }
    return o + "\"";
}
}
