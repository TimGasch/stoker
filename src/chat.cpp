#include "chat.hpp"
#include <algorithm>
#include <random>
#include <stdexcept>
namespace rx {
namespace {
std::string trim(const std::string& s) { const char* w = " \t\r\n\f\v"; const size_t a = s.find_first_not_of(w); return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(w) - a + 1); }
// Payload of a data URL "data:image/...;base64,...". Nothing is ever fetched from the network or the disk.
std::string data_url(const std::string& url) {
    const size_t comma = url.find(','); if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos) throw std::runtime_error("image_url must be a base64 data URL");
    std::string out; out.reserve((url.size() - comma) / 4 * 3); uint32_t acc = 0; int bits = 0;
    for (size_t i = comma + 1; i < url.size(); i++) {
        const char c = url[i]; if (c == '=') break; if (c == '\r' || c == '\n') continue;
        const int v = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1;
        if (v < 0) throw std::runtime_error("image_url holds invalid base64");
        acc = acc << 6 | uint32_t(v); bits += 6; if (bits >= 8) { bits -= 8; out += char(acc >> bits & 255); }
    }
    if (out.empty()) throw std::runtime_error("image_url is empty");
    return out;
}
std::string content(const Json* c, ChatRequest& request) {
    auto& images = request.images;
    const auto plain = [](std::string s) { s.erase(std::remove(s.begin(), s.end(), '\3'), s.end()); return s; };
    if (!c || c->kind == Json::Null) return ""; if (c->kind == Json::Str) return plain(c->s); if (c->kind != Json::Arr) throw std::runtime_error("content must be a string or a list of parts");
    std::string t; for (auto& p : c->a) {
        if (p.kind == Json::Str) { t += plain(p.s); continue; }
        if (p.str("type") == "text") { t += plain(p.str("text")); continue; }
        if (p.str("type") == "video_pair") {
            if (images.size() >= 32) throw std::runtime_error("at most 32 visual inputs per conversation");
            const auto* frames = p.get("frames");
            if (!frames || frames->kind != Json::Arr || frames->a.size() != 2)
                throw std::runtime_error("video_pair needs two base64 image URLs");
            images.push_back(data_url(frames->a[0].s));
            request.next_frames.resize(images.size());
            request.next_frames.back() = data_url(frames->a[1].s);
            t += '\3';
            continue;
        }
        if (p.str("type") != "image_url") throw std::runtime_error("expected text, image_url or video_pair");
        const Json* u = p.get("image_url"); if (!u) throw std::runtime_error("image_url is missing");
        images.push_back(data_url(u->kind == Json::Str ? u->s : u->str("url"))); t += '\3';
        const auto pairs = std::count_if(request.next_frames.begin(), request.next_frames.end(), [](const auto& frame) { return !frame.empty(); });
        if (images.size() - size_t(pairs) > 8) throw std::runtime_error("at most 8 images in a conversation");
        if (images.size() > 32) throw std::runtime_error("at most 32 visual inputs per conversation");
    }
    return t;
}
// Marks text of the request between the bytes 1 and 2 (removed from the text itself) until render() has turned the marks into ranges.
std::string foreign(std::string s) { s.erase(std::remove_if(s.begin(), s.end(), [](char c) { return c == 1 || c == 2 || c == 3; }), s.end()); return '\1' + s + '\2'; }
std::string value(const Json& v) { return foreign(v.kind == Json::Str ? v.s : v.dump()); }
std::string calls_text(const std::vector<ToolCall>& calls, const char* between) {
    std::string s; bool first = true;
    for (auto& c : calls) { if (!first) s += between; first = false; s += "<tool_call>\n<function=" + foreign(c.name) + ">\n"; for (auto& k : c.args.keys) s += "<parameter=" + foreign(k) + ">\n" + value(*c.args.get(k)) + "\n</parameter>\n"; s += "</function>\n</tool_call>"; }
    return s;
}
std::string new_id() { static std::mt19937_64 r{std::random_device{}()}; static const char* h = "0123456789abcdef"; std::string s = "call_"; for (int i = 0; i < 24; i++) s += h[r() & 15]; return s; }
const Json& function_of(const Json& t) { const Json* f = t.get("function"); return f && f->kind == Json::Obj ? *f : t; }
}
ChatRequest chat_request(const Json& j, bool think) {
    ChatRequest r; const Json* m = j.get("messages"); if (!m || m->a.empty()) throw std::runtime_error("messages missing");
    if (auto k = j.get("chat_template_kwargs")) think = k->flag("enable_thinking", think); think = j.flag("enable_thinking", think);
    if (auto e = j.get("reasoning_effort"); e && e->kind == Json::Str) { if (e->s == "none" || e->s == "off") think = false; else r.effort = e->s == "low" || e->s == "minimal" ? "low" : e->s == "xhigh" || e->s == "max" ? "xhigh" : "high"; }
    if (auto t = j.get("tools")) for (auto& e : t->a) { const Json& f = function_of(e); if (f.str("name").empty()) throw std::runtime_error("only tools of type 'function' with a name are supported"); Json w = e; if (!e.get("function")) { w = Json{}; w.kind = Json::Obj; w.set("type", Json::string("function")); w.set("function", e); } r.tools.push_back(w); }
    if (auto c = j.get("tool_choice")) {
        if (c->kind == Json::Str) { if (c->s == "none") r.tools.clear(); else if (c->s == "required") r.forced = "*"; else if (c->s != "auto") throw std::runtime_error("unknown tool_choice"); }
        else if (c->kind == Json::Obj) { r.forced = function_of(*c).str("name"); if (std::none_of(r.tools.begin(), r.tools.end(), [&](const Json& t) { return function_of(t).str("name") == r.forced; })) throw std::runtime_error("tool_choice names an unknown tool"); }
        if (!r.forced.empty() && r.tools.empty()) throw std::runtime_error("tool_choice without tools");
    }
    if (!think || !r.forced.empty()) r.effort = "off";            // a forced call starts at once
    for (auto& e : m->a) {
        ChatMessage x; x.role = e.str("role"); if (x.role == "developer") x.role = "system"; if (x.role != "system" && x.role != "user" && x.role != "assistant" && x.role != "tool") throw std::runtime_error("role '" + x.role + "' is not supported");
        x.text = content(e.get("content"), r); if (auto c = e.get("content"); c && c->kind == Json::Arr) for (auto& q : c->a) x.parts.push_back(q.kind == Json::Str ? q.s : q.str("text")); x.call_id = e.str("tool_call_id"); for (const char* k : {"reasoning", "reasoning_content"}) if (auto q = e.get(k); q && q->kind == Json::Str) { x.reasoning = q->s; x.has_reasoning = true; }
        if (auto c = e.get("tool_calls")) for (auto& t : c->a) {
            const Json& f = function_of(t); ToolCall k; k.id = t.str("id"); k.name = f.str("name"); k.args.kind = Json::Obj;
            if (auto a = f.get("arguments")) { if (a->kind == Json::Obj) k.args = *a; else if (a->kind == Json::Str && !trim(a->s).empty()) { k.raw = a->s; k.args = Json::parse(a->s); if (k.args.kind != Json::Obj) throw std::runtime_error("tool call arguments must be a JSON object"); } }
            x.calls.push_back(std::move(k));
        }
        r.messages.push_back(std::move(x));
    }
    return r;
}
// Like foreign(), but the places of pictures (byte 3, set by content() only) stay, outside the request's text.
static std::string shown(const std::string& text) {
    std::string s; size_t from = 0;
    for (size_t at; (at = text.find('\3', from)) != std::string::npos; from = at + 1) s += foreign(text.substr(from, at - from)) + '\3';
    return s + foreign(text.substr(from));
}
static ChatPrompt render4(const ChatRequest& r) {
    std::string s = "<|im_start|>system\nReasoning effort is set to " + r.effort + ".";
    if (!r.tools.empty()) {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"; for (auto& t : r.tools) s += foreign(t.dump()) + "\n";
        s += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    s += "<|im_end|>\n"; std::vector<std::string> ids;
    for (size_t i = 0; i < r.messages.size(); i++) {
        const auto& m = r.messages[i];
        if (m.role == "tool") {                                   // results in the order of the calls, if all of them can be matched
            size_t e = i; while (e < r.messages.size() && r.messages[e].role == "tool") e++; std::vector<std::pair<size_t, size_t>> o; bool all = true;
            for (size_t k = i; k < e; k++) { const auto& c = r.messages[k].call_id; const size_t p = size_t(std::find(ids.begin(), ids.end(), c) - ids.begin()); all &= !c.empty() && p < ids.size(); o.push_back({p, k}); }
            if (all) std::stable_sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first < b.first; }); for (auto& p : o) s += "<|im_start|>tool\n" + shown(r.messages[p.second].text) + "\n<|im_end|>\n"; i = e - 1; continue;
        }
        if (m.role != "assistant") { s += "<|im_start|>" + m.role + "\n" + shown(m.text) + "<|im_end|>\n"; continue; }
        ids.clear(); for (auto& c : m.calls) if (!c.id.empty()) ids.push_back(c.id);
        s += "<|im_start|>assistant\n<think>" + foreign(trim(m.reasoning)) + "</think>" + foreign(trim(m.text)) + calls_text(m.calls, "") + "<|im_end|>\n";
    }
    return {s, std::string("<|im_start|>assistant\n<think>") + (r.effort == "off" ? "</think>" : "")};
}
static ChatPrompt render35(const ChatRequest& r, bool v38) {        // v38 (Qwen 3.8): effort as a sentence, several system messages, reasoning kept in the whole history
    std::string s; const bool sys = r.messages[0].role == "system"; std::string st = sys ? trim(r.messages[0].text) : ""; size_t nsys = sys; const std::string how = !v38 || r.effort == "off" || r.effort == "medium" ? "" : r.effort == "low" ? "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration." : "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    if (v38) for (; nsys && nsys < r.messages.size() && r.messages[nsys].role == "system"; nsys++) { const std::string t = trim(r.messages[nsys].text); if (!t.empty()) st += (st.empty() ? "" : "\n") + t; }
    if (!r.tools.empty()) {
        s = "<|im_start|>system\n" + (how.empty() ? "" : how + "\n\n") + "# Tools\n\nYou have access to the following functions:\n\n<tools>"; for (auto& t : r.tools) s += "\n" + foreign(t.dump());
        s += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
        if (!st.empty()) s += "\n\n" + foreign(st); s += "<|im_end|>\n";
    } else if (v38 ? !st.empty() || !how.empty() : sys) s = "<|im_start|>system\n" + how + (how.empty() || st.empty() ? "" : "\n\n") + foreign(st) + "<|im_end|>\n";
    size_t query = r.messages.size(); for (size_t i = r.messages.size(); i-- > 0;) if (r.messages[i].role == "user") { const std::string t = trim(r.messages[i].text); if (!(t.rfind("<tool_response>", 0) == 0 && t.size() >= 16 && t.substr(t.size() - 16) == "</tool_response>")) { query = i; break; } }
    if (query == r.messages.size()) throw std::runtime_error("no user message found");
    for (size_t i = 0; i < r.messages.size(); i++) {
        const auto& m = r.messages[i]; std::string t = trim(m.text);
        if (m.role == "system") { if (i >= std::max<size_t>(nsys, 1)) throw std::runtime_error("the system message must come first for this model"); continue; }
        if (m.role == "user") { s += "<|im_start|>user\n" + shown(t) + "<|im_end|>\n"; continue; }
        if (m.role == "tool") { if (i && r.messages[i - 1].role != "tool") s += "<|im_start|>user"; s += "\n<tool_response>\n" + shown(t) + "\n</tool_response>"; if (i + 1 == r.messages.size() || r.messages[i + 1].role != "tool") s += "<|im_end|>\n"; continue; }
        std::string why = trim(m.reasoning); if (!m.has_reasoning) if (const size_t e = t.rfind("</think>"); e != std::string::npos) { std::string h = t.substr(0, t.find("</think>")); if (const size_t b = h.rfind("<think>"); b != std::string::npos) h = h.substr(b + 7); why = trim(h); t = t.substr(e + 8); t.erase(0, std::min(t.find_first_not_of('\n'), t.size())); }
        s += "<|im_start|>assistant\n"; if (i > query || v38) s += "<think>\n" + foreign(why) + "\n</think>\n\n"; s += foreign(t); if (!m.calls.empty()) s += (trim(t).empty() ? "" : "\n\n") + calls_text(m.calls, "\n"); s += "<|im_end|>\n";
    }
    return {s, std::string("<|im_start|>assistant\n") + (r.effort == "off" ? "<think>\n\n</think>\n\n" : "<think>\n")};
}
// Mistral: runs of messages with the same role form one turn; tools and settings stand before the first user turn.
static ChatPrompt render_mistral(const ChatRequest& r) {
    std::string s = "<s>"; bool user = true, text = false; std::vector<ToolCall> calls; const auto& M = r.messages; const auto add = [&](const std::string& t) { if (t.empty()) return; s += (text ? "\n\n" : "") + foreign(t); text = true; };
    for (size_t i = 0; i < M.size(); i++) {
        const auto& m = M[i]; const bool first = i == 0 || M[i - 1].role != m.role, last = i + 1 == M.size() || M[i + 1].role != m.role; if (first || m.role == "system") text = false;
        if (m.role == "system") { s += "[SYSTEM_PROMPT]"; add(m.text); s += "[/SYSTEM_PROMPT]"; continue; }
        if (m.role == "user") {
            if (user) {
                user = false;
                if (!r.tools.empty()) { s += "[AVAILABLE_TOOLS]["; bool f = true; for (auto& t : r.tools) { const Json& q = function_of(t); s += f ? "" : ", "; f = false; const Json* p = q.get("parameters"); const Json* d = q.get("description"); s += "{\"type\": \"function\", \"function\": {\"name\": " + foreign(quote(q.str("name"))) + ", \"description\": " + foreign(d && d->kind == Json::Str ? quote(d->s) : "\"\"") + ", \"parameters\": " + foreign(p && p->kind == Json::Obj && !p->keys.empty() ? p->dump() : "{}") + "}}"; } s += "][/AVAILABLE_TOOLS]"; }
                s += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + std::string(r.effort == "low" || r.effort == "off" ? "low" : r.effort == "xhigh" ? "max" : "high") + "\"}[/MODEL_SETTINGS]";   // the model knows no "off"
            }
            if (first) s += "[INST]"; add(m.text); if (last) s += "[/INST]"; continue;
        }
        if (m.role == "assistant") {
            size_t strip = M.size(); if (first) { calls.clear(); } bool think = false; for (size_t a = i; a < M.size() && M[a].role == "assistant"; a++) think |= !M[a].reasoning.empty(); for (size_t a = i; a-- > 0 && M[a].role == "assistant";) think |= !M[a].reasoning.empty();
            if (!think) { size_t e = i; while (e + 1 < M.size() && M[e + 1].role == "assistant") e++; for (size_t a = e + 1; a-- > 0 && M[a].role == "assistant";) if (!M[a].text.empty()) { strip = a; break; } }
            if (!m.reasoning.empty()) { s += "[THINK]" + foreign(m.reasoning) + "[/THINK]"; text = false; }
            std::string t = m.text; if (i == strip) t.erase(t.find_last_not_of(' ') + 1); add(t); calls.insert(calls.end(), m.calls.begin(), m.calls.end());
            if (last) { for (auto& c : calls) s += "[TOOL_CALLS]" + foreign(c.name) + "[ARGS]" + foreign(c.raw.empty() ? c.args.dump() : c.raw); s += "</s>"; }
            continue;
        }
        if (!last) continue; size_t a = i; while (a > 0 && M[a - 1].role == "tool") a--; std::vector<bool> done(i + 1 - a, false); const auto put = [&](size_t k) { s += "[TOOL_RESULTS]" + (M[k].text.empty() ? "" : foreign(M[k].text)) + "[/TOOL_RESULTS]"; };
        for (auto& c : calls) if (!c.id.empty()) for (size_t k = a; k <= i; k++) if (M[k].call_id == c.id) { put(k); done[k - a] = true; }
        for (size_t k = a; k <= i; k++) if (!done[k - a]) put(k); calls.clear();
    }
    return {s, r.forced.empty() ? "" : "[TOOL_CALLS]" + (r.forced == "*" ? "" : r.forced + "[ARGS]"), {}};
}
// Gemma 4: turns with <|turn>role ... <turn|>, declarations and arguments in a notation of their own: keys bare, strings between <|"|> marks, keys sorted.
static std::vector<std::string> sorted(const Json& o) { std::vector<std::string> k = o.keys; const auto low = [](std::string t) { for (char& c : t) if (c >= 'A' && c <= 'Z') c += 32; return t; }; std::stable_sort(k.begin(), k.end(), [&](const std::string& a, const std::string& b) { return low(a) < low(b); }); return k; }
static std::string upper(std::string t) { for (char& c : t) if (c >= 'a' && c <= 'z') c -= 32; return t; }
static const std::string Q = "<|\"|>";
static std::string gem_arg(const Json& v, bool esc) {
    if (v.kind == Json::Null) return "null"; if (v.kind == Json::Str) return Q + foreign(v.s) + Q; if (v.kind == Json::Bool) return v.b ? "true" : "false"; if (v.kind == Json::Num) return v.dump(); std::string s; bool f = true;
    if (v.kind == Json::Arr) { for (auto& e : v.a) { s += (f ? "" : ",") + gem_arg(e, esc); f = false; } return "[" + s + "]"; }
    for (auto& k : sorted(v)) { s += (f ? "" : ",") + (esc ? Q + foreign(k) + Q : foreign(k)) + ":" + gem_arg(*v.get(k), esc); f = false; } return "{" + s + "}";
}
static std::string gem_list(const Json* r) { std::string s; if (r) for (auto& e : r->a) s += (s.empty() ? "" : ",") + Q + foreign(e.s) + Q; return "[" + s + "]"; }
static bool some(const Json* v) { return v && (v->kind == Json::Str ? !v->s.empty() : v->kind == Json::Arr ? !v->a.empty() : v->kind == Json::Obj ? !v->keys.empty() : v->kind == Json::Bool ? v->b : v->kind == Json::Num && v->n != 0); }
static std::string gem_params(const Json& props, bool filter = false) {
    std::string s; bool first = true; static const Json none;
    for (auto& key : sorted(props)) {
        if (filter && (key == "description" || key == "type" || key == "properties" || key == "required" || key == "nullable")) continue; const Json& v = *props.get(key); s += std::string(first ? "" : ",") + foreign(key) + ":{"; first = false; bool c = false; const auto sep = [&] { if (c) s += ","; c = true; }; const std::string ty = upper(v.str("type"));
        if (some(v.get("description"))) { s += "description:" + Q + foreign(v.str("description")) + Q; c = true; }
        if (ty == "STRING") { if (some(v.get("enum"))) { sep(); s += "enum:" + gem_arg(*v.get("enum"), true); } }
        else if (ty == "ARRAY") if (const Json* it = v.get("items"); it && it->kind == Json::Obj && !it->keys.empty()) {
            sep(); s += "items:{"; bool g = true;
            for (auto& k : sorted(*it)) { const Json& w = *it->get(k); if (w.kind == Json::Null) continue; if (!g) s += ","; g = false;
                if (k == "properties") s += "properties:{" + (w.kind == Json::Obj ? gem_params(w) : "") + "}"; else if (k == "required") s += "required:" + gem_list(&w);
                else if (k == "type") { Json t = w; if (t.kind == Json::Str) t.s = upper(t.s); else for (auto& e : t.a) e.s = upper(e.s); s += "type:" + gem_arg(t, true); } else s += foreign(k) + ":" + gem_arg(w, true); }
            s += "}";
        }
        if (some(v.get("nullable"))) { sep(); s += "nullable:true"; }
        if (ty == "OBJECT") { sep(); const Json* p = v.get("properties"); s += "properties:{" + (p && p->kind == Json::Obj ? gem_params(*p) : gem_params(v, true)) + "}"; if (some(v.get("required"))) { sep(); s += "required:" + gem_list(v.get("required")); } }
        sep(); s += "type:" + Q + foreign(ty) + Q + "}";
    }
    return s;
}
static ChatPrompt render_gemma(const ChatRequest& r) {
    const bool think = r.effort != "off"; std::string s = "<bos>"; std::vector<ChatMessage> M = r.messages; for (auto& m : M) if (m.role != "tool" && !m.parts.empty()) { m.text.clear(); for (auto& q : m.parts) m.text += trim(q); } const bool sys = M[0].role == "system"; enum { None, Tool_, Call_, Resp } prev = None;
    if (think || sys || !r.tools.empty()) {
        s += "<|turn>system\n"; if (think) s += "<|think|>\n"; if (sys) { s += foreign(trim(M[0].text)); M.erase(M.begin()); }
        for (auto& t : r.tools) {
            const Json& f = function_of(t); s += "<|tool>declaration:" + foreign(f.str("name")) + "{description:" + Q + foreign(f.str("description")) + Q;
            if (const Json* p = f.get("parameters"); some(p)) { s += ",parameters:{"; if (some(p->get("properties"))) s += "properties:{" + gem_params(*p->get("properties")) + "},"; if (some(p->get("required"))) s += "required:" + gem_list(p->get("required")) + ","; if (some(p->get("type"))) s += "type:" + Q + foreign(upper(p->str("type"))) + Q + "}"; }
            s += "}<tool|>"; prev = Tool_;
        }
        s += "<turn|>\n";
    }
    size_t user = 0; bool any = false; for (size_t i = 0; i < M.size(); i++) if (M[i].role == "user") { user = i; any = true; } std::string before;
    for (size_t i = 0; i < M.size(); i++) {
        const auto& m = M[i]; if (m.role == "tool") continue; prev = None; const bool model = m.role == "assistant"; if (!(model && before == "assistant")) s += "<|turn>" + std::string(model ? "model" : m.role) + "\n";
        if (!m.reasoning.empty() && (!any || i > user)) s += "<|channel>thought\n" + foreign(m.reasoning) + "\n<channel|>"; bool resp = false;
        for (auto& c : m.calls) { s += "<|tool_call>call:" + foreign(c.name) + "{"; bool f = true; for (auto& k : sorted(c.args)) { s += (f ? "" : ",") + foreign(k) + ":" + gem_arg(*c.args.get(k), false); f = false; } s += "}<tool_call|>"; prev = Call_; }
        if (!m.calls.empty()) for (size_t k = i + 1; k < M.size() && M[k].role == "tool"; k++) { std::string n = "unknown"; for (auto& c : m.calls) if (c.id == M[k].call_id) n = c.name; s += "<|tool_response>response:" + foreign(n) + "{value:" + Q + foreign(M[k].text) + Q + "}<tool_response|>"; resp = true; prev = Resp; }
        std::string t = m.text; if (model) { std::string o; for (size_t a = 0; a <= t.size();) { size_t e = t.find("<channel|>", a); const std::string p = t.substr(a, e == std::string::npos ? e : e - a); o += p.substr(0, p.find("<|channel>")); if (e == std::string::npos) break; a = e + 10; } t = o; } t = trim(t); if (!t.empty()) s += foreign(t);
        std::string next; for (size_t j = i + 1; j < M.size(); j++) if (M[j].role != "tool") { next = M[j].role; break; }
        if (prev == Call_ && !resp) s += "<|tool_response>"; else if (model && next == "assistant" && (m.calls.empty() || resp)) {} else if (!(resp && t.empty() && next.empty())) s += "<turn|>\n"; before = m.role;
    }
    std::string tail; if (prev != Resp && prev != Call_) tail = std::string("<|turn>model\n") + (think ? "" : "<|channel>thought\n<channel|>"); else if (prev == Resp && think) tail = "<|channel>thought\n";
    return {s, tail + (r.forced.empty() ? "" : "<|tool_call>call:" + (r.forced == "*" ? "" : r.forced + "{")), {}};
}
// Inkling 2: every part is a message of its own, <|message_ROLE|>name<|content_KIND|>body<|end_message|>. The template has no answer header: the model writes it.
static std::string compact(const Json& v, bool sort) {              // JSON without blanks
    if (v.kind == Json::Arr) { std::string s; for (auto& e : v.a) s += (s.empty() ? "" : ",") + compact(e, sort); return "[" + s + "]"; } if (v.kind != Json::Obj) return v.dump();
    std::vector<std::string> k = v.keys; if (sort) std::sort(k.begin(), k.end()); std::string s; for (auto& e : k) s += (s.empty() ? "" : ",") + quote(e) + ":" + compact(*v.get(e), sort); return "{" + s + "}";
}
static ChatPrompt render_inkling(const ChatRequest& r) {
    std::string s; const std::string end = "<|end_message|>"; bool told = false; const auto effort = [&] { s += "<|message_system|><|content_text|>Thinking effort level: " + std::string(r.effort == "off" ? "0" : r.effort == "low" ? "0.2" : r.effort == "xhigh" ? "0.99" : "0.9") + end; told = true; };
    if (!r.tools.empty()) { std::string t; for (auto& x : r.tools) { const Json& f = function_of(x); const Json* p = f.get("parameters"); t += (t.empty() ? "" : ",") + std::string("{\"description\":") + quote(f.str("description")) + ",\"name\":" + quote(f.str("name")) + ",\"parameters\":" + (p && p->kind == Json::Obj ? compact(*p, true) : "{}") + ",\"type\":" + quote(x.str("type", "function")) + "}"; } s += "<|message_system|>tool_declare<|content_xml|>" + foreign("[" + t + "]") + end; }
    for (auto& m : r.messages) {
        if (!told && m.role != "system") effort(); const bool model = m.role == "assistant"; std::string head = model ? "<|message_model|>" : "<|message_" + m.role + "|>"; if (m.role == "tool") for (auto& p : r.messages) for (auto& c : p.calls) if (!c.id.empty() && c.id == m.call_id) head += foreign(c.name);
        if (model && !m.reasoning.empty()) s += head + "<|content_thinking|>" + foreign(m.reasoning) + end;
        if (!m.parts.empty()) for (auto& q : m.parts) s += head + "<|content_text|>" + foreign(q) + end; else if (!m.text.empty() || !(model && (!m.calls.empty() || !m.reasoning.empty()))) s += head + "<|content_text|>" + foreign(m.text) + end;
        for (auto& c : m.calls) { std::vector<std::string> k = c.args.keys; std::sort(k.begin(), k.end()); std::string a; for (auto& e : k) a += (a.empty() ? "" : ",") + quote(e) + ":" + compact(*c.args.get(e), false); s += "<|message_model|>" + foreign(c.name) + "<|content_invoke_tool_json|>" + foreign("{\"name\":" + quote(c.name) + ",\"args\":{" + a + "}}") + end; }
        if (model) s += "<|content_model_end_sampling|>";
    }
    if (!told) effort(); return {s, r.forced.empty() || r.forced == "*" ? "" : "<|message_model|>" + r.forced + "<|content_invoke_tool_json|>", {}};
}
Family chat_family(const std::string& a, const std::string& tpl) { if (a.rfind("inkling2", 0) == 0) return Family::Inkling; if (a == "gemma4") return Family::Gemma; const bool own4 = a.rfind("qwen4", 0) == 0 && tpl.find("ONLY reply in the following format") == std::string::npos;   // Qwen3.8 Flash Next has the architecture of Qwen 4 and the chat format of Qwen 3.8
    if (!own4 && (a.rfind("qwen35", 0) == 0 || a.rfind("qwen4", 0) == 0) && tpl.find("Reasoning effort is set to") != std::string::npos) return Family::Qwen38; return a == "nemochonk" ? Family::Mistral : a.rfind("qwen4", 0) == 0 ? Family::Qwen4 : Family::Qwen35; }
ChatPrompt render(const ChatRequest& r, Family f) {
    size_t visual = 0;
    ChatPrompt p = f == Family::Inkling ? render_inkling(r) : f == Family::Gemma ? render_gemma(r) : f == Family::Mistral ? render_mistral(r) : f == Family::Qwen4 ? render4(r) : render35(r, f == Family::Qwen38); std::string t; for (char c : p.text) {
        if (c == 1) p.foreign.push_back({t.size(), t.size()});
        else if (c == 2) p.foreign.back().second = t.size();
        else if (c == 3) {
            const bool pair = visual < r.next_frames.size() && !r.next_frames[visual].empty();
            t += pair ? "<|vision_start|><|video_pad|><|vision_end|>" : "<|vision_start|><|image_pad|><|vision_end|>";
            ++visual;
        }
        else t += c;
    } p.text = std::move(t);
    if (!r.forced.empty() && f != Family::Mistral && f != Family::Gemma && f != Family::Inkling) p.tail += "<tool_call>\n" + (r.forced == "*" ? "" : "<function=" + r.forced + ">\n"); return p; }

bool AnswerParser::out(Kind k, std::string t) {
    if (lead_) { const size_t a = t.find_first_not_of("\r\n \t"); if (a == std::string::npos) return true; t.erase(0, a); lead_ = false; }    // white space at the start of a part belongs to the format
    return t.empty() || sink_(k, t, nullptr);
}
// [THINK] ... [/THINK] text [TOOL_CALLS] name [ARGS] json, the last part repeated for several calls and ended by the next mark or the end.
bool AnswerParser::tool_mistral(const std::string& b) {
    const size_t a = b.find("[ARGS]"); ToolCall c; c.args.kind = Json::Obj; c.name = trim(b.substr(0, a)); if (a == std::string::npos || c.name.empty()) return sink_(Text, "[TOOL_CALLS]" + b, nullptr);
    try { c.args = Json::parse(trim(b.substr(a + 6))); } catch (std::exception&) { return sink_(Text, "[TOOL_CALLS]" + b, nullptr); } c.id = new_id(); calls++; return sink_(Call, "", &c);
}
// Gemma's argument notation -> JSON. at moves behind the value.
static Json gem_value(const std::string& t, size_t& at, int depth) {
    if (depth > 60) throw std::runtime_error("too deep"); const auto is = [&](const std::string& m) { return t.compare(at, m.size(), m) == 0; }; const auto skip = [&] { while (at < t.size() && (t[at] == ' ' || t[at] == '\n')) at++; }; Json v; skip();
    const auto text = [&] { at += Q.size(); const size_t e = t.find(Q, at); if (e == std::string::npos) throw std::runtime_error("open string"); std::string x = t.substr(at, e - at); at = e + Q.size(); return x; };
    if (is(Q)) return Json::string(text());
    if (is("[")) { v.kind = Json::Arr; at++; for (skip(); !is("]"); skip()) { v.a.push_back(gem_value(t, at, depth + 1)); skip(); if (is(",")) at++; else if (!is("]")) throw std::runtime_error("bad list"); } at++; return v; }
    if (is("{")) { v.kind = Json::Obj; at++; for (skip(); !is("}"); skip()) { std::string k; if (is(Q)) k = text(); else { const size_t e = t.find(':', at); if (e == std::string::npos) throw std::runtime_error("bad key"); k = trim(t.substr(at, e - at)); at = e; } skip(); if (!is(":")) throw std::runtime_error("bad object"); at++; v.set(k, gem_value(t, at, depth + 1)); skip(); if (is(",")) at++; else if (!is("}")) throw std::runtime_error("bad object"); } at++; return v; }
    const size_t e = t.find_first_of(",}]", at); const std::string w = trim(t.substr(at, e == std::string::npos ? e : e - at)); at = e == std::string::npos ? t.size() : e; return Json::parse(w);
}
bool AnswerParser::tool_gemma(const std::string& b) {
    try {
        const size_t c = b.find("call:"), o = b.find('{'); if (c == std::string::npos || o == std::string::npos || o < c + 5) throw std::runtime_error("no call"); ToolCall t; t.name = trim(b.substr(c + 5, o - c - 5)); size_t at = o; t.args = gem_value(b, at, 0); if (t.name.empty() || !trim(b.substr(at)).empty()) throw std::runtime_error("bad call"); t.id = new_id(); calls++; return sink_(Call, "", &t);
    } catch (std::exception&) { return sink_(Text, "<|tool_call>" + b, nullptr); }
}
bool AnswerParser::feed_gemma(bool end) {
    static const std::string TH = "<|channel>thought\n", TE = "<channel|>", CO = "<|tool_call>", CE = "<tool_call|>";
    for (;;) {
        const std::string &a = state_ == Think ? TE : state_ == Tool ? CE : CO, &b = state_ == Plain ? TH : a; const size_t fa = state_ == Plain && req_.tools.empty() ? std::string::npos : buf_.find(a), fb = state_ == Plain ? buf_.find(b) : fa, f = std::min(fa, fb);
        if (f == std::string::npos) {
            if (state_ == Tool) { if (!end) return true; std::string t; t.swap(buf_); return trim(t).empty() || tool_gemma(t); }
            size_t keep = 0; if (!end) for (const std::string* m : {&a, &b}) for (size_t n = std::min(m->size() - 1, buf_.size()); n > keep; n--) if (buf_.compare(buf_.size() - n, n, *m, 0, n) == 0) { keep = n; break; }
            if (!end) while (keep < buf_.size() && std::string_view(" \t\r\n").find(buf_[buf_.size() - keep - 1]) != std::string_view::npos) keep++;
            std::string t = buf_.substr(0, buf_.size() - keep); buf_.erase(0, t.size()); return t.empty() || out(state_ == Think ? Reasoning : Text, t);
        }
        std::string t = buf_.substr(0, f); const bool think = state_ == Plain && fb < fa; buf_.erase(0, f + (think ? b : a).size());
        if (state_ == Tool) { if (!tool_gemma(t)) return false; state_ = Plain; lead_ = true; continue; }
        while (!t.empty() && std::string_view("\r\n \t").find(t.back()) != std::string_view::npos) t.pop_back(); if (!t.empty() && !out(state_ == Think ? Reasoning : Text, t)) return false;
        state_ = state_ == Think ? Plain : think ? Think : Tool; lead_ = true;
    }
}
// Inkling: Plain here means "between two messages"; the kind of the open message decides where its body goes.
bool AnswerParser::feed_inkling(bool end) {
    static const std::string E = "<|end_message|>", C = "<|content_", H = "<|message_model|>";
    for (;;) {
        if (state_ == Plain) {
            const size_t c = buf_.find(C), e = c == std::string::npos ? c : buf_.find("|>", c); if (e != std::string::npos) { kind_ = buf_.substr(c + C.size(), e - c - C.size()); if (kind_ == "model_end_sampling") { buf_.erase(0, e + 2); continue; } buf_.erase(0, e + 2); state_ = kind_ == "thinking" ? Think : Tool; lead_ = true; continue; }
            if (!end) return true; std::string t; t.swap(buf_); return trim(t).empty() || t.compare(0, H.size(), H) == 0 || out(Text, t);     // an answer without any mark is text
        }
        const size_t f = buf_.find(E); const bool call = state_ == Tool && kind_ == "invoke_tool_json";
        if (f == std::string::npos) {
            if (call) { if (!end) return true; std::string t; t.swap(buf_); return trim(t).empty() || tool_inkling(t); }
            size_t keep = 0; if (!end) for (size_t n = std::min(E.size() - 1, buf_.size()); n > 0; n--) if (buf_.compare(buf_.size() - n, n, E, 0, n) == 0) { keep = n; break; }
            if (!end) while (keep < buf_.size() && std::string_view(" \t\r\n").find(buf_[buf_.size() - keep - 1]) != std::string_view::npos) keep++;
            std::string t = buf_.substr(0, buf_.size() - keep); buf_.erase(0, t.size()); return t.empty() || out(state_ == Think ? Reasoning : Text, t);
        }
        std::string t = buf_.substr(0, f); buf_.erase(0, f + E.size()); const State was = state_; state_ = Plain; if (call) { if (!tool_inkling(t)) return false; continue; }
        while (!t.empty() && std::string_view("\r\n \t").find(t.back()) != std::string_view::npos) t.pop_back(); if (!t.empty() && !out(was == Think ? Reasoning : Text, t)) return false;
    }
}
bool AnswerParser::tool_inkling(const std::string& b) {
    try { const Json j = Json::parse(trim(b)); ToolCall c; c.name = j.str("name"); const Json* a = j.get("args"); if (c.name.empty() || !a || a->kind != Json::Obj) throw std::runtime_error("no call"); c.args = *a; c.id = new_id(); calls++; return sink_(Call, "", &c); } catch (std::exception&) { return sink_(Text, b, nullptr); }
}
bool AnswerParser::feed_mistral(bool end) {
    for (;;) {
        const std::string a = state_ == Think ? "[/THINK]" : "[TOOL_CALLS]", b = state_ == Plain ? "[THINK]" : a; const bool marks = state_ != Tool || true; (void)marks; const size_t fa = state_ == Plain && req_.tools.empty() ? std::string::npos : buf_.find(a), fb = state_ == Plain ? buf_.find(b) : fa, f = std::min(fa, fb);
        if (f == std::string::npos) {
            if (state_ == Tool) { if (!end) return true; std::string t; t.swap(buf_); return trim(t).empty() || tool_mistral(t); }
            size_t keep = 0; if (!end) for (const std::string* m : {&a, &b}) for (size_t n = std::min(m->size() - 1, buf_.size()); n > keep; n--) if (buf_.compare(buf_.size() - n, n, *m, 0, n) == 0) { keep = n; break; }
            if (!end) while (keep < buf_.size() && std::string_view(" \t\r\n").find(buf_[buf_.size() - keep - 1]) != std::string_view::npos) keep++;
            std::string t = buf_.substr(0, buf_.size() - keep); buf_.erase(0, t.size()); return t.empty() || out(state_ == Think ? Reasoning : Text, t);
        }
        std::string t = buf_.substr(0, f); const bool think = state_ == Plain && fb < fa; buf_.erase(0, f + (think ? b : a).size());
        if (state_ == Tool) { if (!tool_mistral(t)) return false; continue; }
        while (!t.empty() && std::string_view("\r\n \t").find(t.back()) != std::string_view::npos) t.pop_back(); if (!t.empty() && !out(state_ == Think ? Reasoning : Text, t)) return false;
        state_ = state_ == Think ? Plain : think ? Think : Tool; lead_ = true;
    }
}
bool AnswerParser::feed(std::string_view piece) {
    buf_ += piece; if (inkling_) return feed_inkling(false); if (gemma_) return feed_gemma(false); if (mistral_) return feed_mistral(false);
    for (;;) {
        const std::string mark = state_ == Think ? "</think>" : state_ == Plain ? "<tool_call>" : "</tool_call>"; const size_t f = state_ == Plain && req_.tools.empty() ? std::string::npos : buf_.find(mark);
        if (f == std::string::npos) {
            if (state_ == Tool) return true; size_t keep = 0; if (state_ == Think || !req_.tools.empty()) for (size_t n = std::min(mark.size() - 1, buf_.size()); n; n--) if (buf_.compare(buf_.size() - n, n, mark, 0, n) == 0) { keep = n; break; }
            // white space before a mark is held back too, it belongs to the format
            if (state_ == Think || !req_.tools.empty()) while (keep < buf_.size() && std::string_view(" \t\r\n").find(buf_[buf_.size() - keep - 1]) != std::string_view::npos) keep++;
            std::string t = buf_.substr(0, buf_.size() - keep); buf_.erase(0, t.size()); return t.empty() || out(state_ == Think ? Reasoning : Text, t);
        }
        std::string t = buf_.substr(0, f); buf_.erase(0, f + mark.size());
        if (state_ == Think) { while (!t.empty() && std::string_view("\r\n \t").find(t.back()) != std::string_view::npos) t.pop_back(); if (!out(Reasoning, t)) return false; state_ = Plain; lead_ = true; }
        else if (state_ == Plain) { while (!t.empty() && std::string_view("\r\n \t").find(t.back()) != std::string_view::npos) t.pop_back(); if (!out(Text, t)) return false; state_ = Tool; }
        else { state_ = Plain; lead_ = true; if (!tool(t)) return false; }
    }
}
bool AnswerParser::finish() { if (inkling_) return feed_inkling(true); if (gemma_) return feed_gemma(true); if (mistral_) return feed_mistral(true); if (state_ == Tool && !trim(buf_).empty()) { lead_ = false; const std::string t = "<tool_call>" + buf_; buf_.clear(); return sink_(Text, t, nullptr); } std::string t; t.swap(buf_); return out(state_ == Think ? Reasoning : Text, t); }
bool AnswerParser::tool(const std::string& b) {
    ToolCall c; c.args.kind = Json::Obj; size_t i = b.find("<function="); const size_t e = i == std::string::npos ? i : b.find('>', i); if (e == std::string::npos) return sink_(Text, "<tool_call>" + b + "</tool_call>", nullptr);
    c.name = trim(b.substr(i + 10, e - i - 10)); const Json* props = nullptr; for (auto& t : req_.tools) if (const Json& f = function_of(t); f.str("name") == c.name) if (auto p = f.get("parameters")) props = p->get("properties");
    i = e + 1;
    for (;;) {
        const size_t a = b.find("<parameter=", i); if (a == std::string::npos) break; const size_t n = b.find('>', a); if (n == std::string::npos) break; const std::string key = trim(b.substr(a + 11, n - a - 11));
        size_t z = b.find("\n</parameter>", n); size_t skip = 13; if (z == std::string::npos) { z = b.find("</parameter>", n); skip = 12; } if (z == std::string::npos) { z = b.size(); skip = 0; }
        std::string v = z > n + 1 ? b.substr(n + 1, z - n - 1) : ""; if (!v.empty() && v[0] == '\n') v.erase(0, 1);
        // The declared type decides; without one, only text that is not valid JSON stays a string.
        const Json* p = props ? props->get(key) : nullptr; const std::string type = p ? p->str("type") : ""; Json x = Json::string(v); if (type != "string") try { x = Json::parse(v); } catch (std::exception&) { if (v == "True" || v == "False") { x = Json{}; x.kind = Json::Bool; x.b = v == "True"; } }
        c.args.set(key, x); i = z + skip;
    }
    c.id = new_id(); calls++; return sink_(Call, "", &c);
}
}
