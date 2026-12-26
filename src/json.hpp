// Minimal JSON: parser with depth limit, string escaping. Enough for the HTTP API.
#pragma once
#include <map>
#include <string>
#include <string_view>
#include <vector>
namespace rx {
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false; double n = 0; std::string s; std::vector<Json> a; std::map<std::string, Json> o; std::vector<std::string> keys;   // Num: s holds the original spelling; keys: order of the members
    void set(const std::string& k, Json v) { if (!o.count(k)) keys.push_back(k); o[k] = std::move(v); }
    static Json string(std::string v) { Json j; j.kind = Str; j.s = std::move(v); return j; }
    std::string dump() const;                   // like Python's json.dumps(ensure_ascii=False)
    const Json* get(const std::string& k) const { auto i = o.find(k); return i == o.end() ? nullptr : &i->second; }
    double num(const std::string& k, double d) const { auto v = get(k); return v && v->kind == Num ? v->n : d; }
    bool flag(const std::string& k, bool d) const { auto v = get(k); return v && v->kind == Bool ? v->b : d; }
    std::string str(const std::string& k, const std::string& d = "") const { auto v = get(k); return v && v->kind == Str ? v->s : d; }
    static Json parse(std::string_view t);      // throws std::runtime_error
};
std::string quote(std::string_view s);          // JSON string literal; invalid UTF-8 becomes U+FFFD
size_t utf8_complete(std::string_view s);       // length of the prefix that does not end inside a character
}
