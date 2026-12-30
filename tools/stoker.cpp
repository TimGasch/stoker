#define _CRT_SECURE_NO_WARNINGS
// stoker: command line and OpenAI-compatible server.
//   Qwen 4: --ngram FILE if the table is not part 2 beside the model
//   stoker run   -m MODEL [-c CTX] [-n MAX] [-t TEMP] [--drafts N] [--no-think] [--raw] PROMPT...
//   stoker serve -m MODEL [--mtp FILE] [-c CTX] [--port 8080] [--drafts N]          listens on 127.0.0.1 only
//   stoker tokenize -m MODEL < text
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include "json.hpp"
#include "chat.hpp"
#include "qwen4.hpp"
#include "sessions.hpp"
#include "version.hpp"
#include "vision.hpp"
#include <fstream>
#include <charconv>
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <io.h>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
using namespace rx;
static std::string setting(const char* key, const std::string& fallback) {
    const char* v = std::getenv(key);
    return v && *v ? v : fallback;
}
struct Args {
    std::string session_dir = setting("STOKER_SESSION_DIR", setting("LOCALAPPDATA", ".") + "\\Stoker\\sessions");
    uint64_t session_vram = 0;
    std::string session_mb = setting("STOKER_SESSION_MB", "2048");
    double vram = 0; bool kvram = false; uint32_t kv = 16, pass = 0; std::string model, mtp, prompt, usage, state, ngram; uint32_t ctx = 8192, n = 512, drafts = 3, port = 8080; float temp = 0; bool think = true, raw = false, lookup = false; std::string mmproj; std::vector<std::string> images; uint32_t image_max = 1280, batch = 1; };
static std::unique_ptr<Vision> vision;
// Gives the k-th <|image_pad|> of the prompt as many cells as the k-th picture has tokens.
static std::vector<ImageSpan> place_images(std::vector<int32_t>& prompt, const Tokenizer& tok, const std::vector<std::string>& files, const std::vector<std::string>& next = {}) {
    std::vector<ImageSpan> spans; if (files.empty()) return spans;
    if (!vision) throw std::runtime_error("images need the projector of the model: start with --mmproj FILE");
    const int32_t pad = tok.find("<|image_pad|>"); if (pad < 0) throw std::runtime_error("this model has no image token");
    const int32_t video = tok.find("<|video_pad|>");
    if (!next.empty() && video < 0) throw std::runtime_error("model has no video token");
    std::vector<int32_t> out; out.reserve(prompt.size()); size_t k = 0;
    for (const int32_t t : prompt) {
        if (t != pad && (next.empty() || t != video)) { out.push_back(t); continue; }
        if (k == files.size()) throw std::runtime_error("more image places than images");
        const bool pair = k < next.size() && !next[k].empty();
        if (pair != (t == video)) throw std::runtime_error("visual input token mismatch");
        const auto* data = reinterpret_cast<const uint8_t*>(files[k].data());
        const ImageEmbedding e = pair ? vision->encode(data, files[k].size(), next[k]) : vision->encode(data, files[k].size());
        k++;
        if (vision->seconds > 0) std::fprintf(stderr, "image: %u x %u tokens, encoded in %.2f s\n", e.gw, e.gh, vision->seconds);
        spans.push_back({uint32_t(out.size()), e.gw, e.gh, e.hash, e.data});
        out.insert(out.end(), size_t(e.gw) * e.gh, t);
    }
    if (k != files.size()) throw std::runtime_error("an image has no place in the prompt");
    prompt = std::move(out); return spans;
}
static bool send_all(SOCKET s, std::string_view d) { while (!d.empty()) { const int n = send(s, d.data(), int(std::min<size_t>(d.size(), 1 << 20)), 0); if (n <= 0) return false; d.remove_prefix(size_t(n)); } return true; }
static bool reply(SOCKET s, int code, const std::string& body) { return send_all(s, "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : code == 404 ? " Not Found" : code == 400 ? " Bad Request" : " Error") + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body); }
static std::string error(const std::string& m, const char* type) { return "{\"error\":{\"message\":" + quote(m) + ",\"type\":\"" + type + "\"}}"; }
static Family family(Session& S) { return chat_family(S.model.file().str("general.architecture"), S.model.file().str("tokenizer.chat_template")); }
static bool ready(SOCKET s) {
    fd_set readers{};
    FD_SET(s, &readers);
    timeval zero{};
    return select(0, &readers, nullptr, nullptr, &zero) > 0;
}
struct Request {
    SOCKET s = INVALID_SOCKET;
    std::string q;
    size_t head = std::string::npos, len = 0;
    void close() {
        if (s != INVALID_SOCKET) { shutdown(s, SD_BOTH); closesocket(s); s = INVALID_SOCKET; }
    }
    ~Request() { close(); }
    bool read(bool blocking) {
        char buf[16384];
        while (head == std::string::npos || q.size() < head + 4 + len) {
            if (!blocking && (!ready(s) || q.size() >= (1u << 20))) return false;
            const int n = recv(s, buf, sizeof buf, 0); if (n <= 0) { close(); return false; } q.append(buf, size_t(n)); if (q.size() > (64u << 20)) { close(); return false; }
            if (head == std::string::npos && (head = q.find("\r\n\r\n")) != std::string::npos) { std::string h = q.substr(0, head); for (auto& c : h) c = char(tolower(uint8_t(c))); const size_t k = h.find("content-length:"); if (k != std::string::npos) len = strtoull(h.c_str() + k + 15, nullptr, 10); if (h.find("\r\norigin:") != std::string::npos && h.find("origin: http://127.0.0.1") == std::string::npos && h.find("origin: http://localhost") == std::string::npos) { reply(s, 403, error("cross-origin requests are refused", "forbidden")); close(); return false; } }
            else if (head == std::string::npos && q.size() > 65536) { close(); return false; }
        }
        return true;
    }
};
// Keep at most one partially received request. Never block a running stream
// on an idle connection, and never skip over a queued incompatible request.
struct Queue {
    SOCKET listener;
    std::unique_ptr<Request> pending;
    std::vector<std::string> active;
    bool receive(bool blocking) {
        if (!pending) {
            if (!blocking && !ready(listener)) return false;
            const SOCKET c = accept(listener, nullptr, nullptr);
            if (c == INVALID_SOCKET) return false;
            pending = std::make_unique<Request>();
            pending->s = c;
            const DWORD to = 30000, one = 1;
            setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&to), sizeof to);
            setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&to), sizeof to);
        }
        if (pending->read(blocking)) return true;
        if (blocking || pending->s == INVALID_SOCKET) pending.reset();
        return false;
    }
};
static void handle(Queue& queue, Session& S, Sessions& sessions, const Args& A, const std::string& name) {
    auto request = std::move(queue.pending);
    const auto s = request->s;
    const auto& q = request->q;
    const auto head = request->head, len = request->len;
    const std::string line = q.substr(0, q.find("\r\n")); const auto is = [&](const char* w) { return line.rfind(w, 0) == 0; };
    if (!queue.active.empty() && !is("POST /v1/chat/completions ")) {
        queue.pending = std::move(request);
        return;
    }
    if (is("GET /health ")) { reply(s, 200, "{\"status\":\"ok\"}"); return; }
    if (is("GET /v1/models ")) { reply(s, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + quote(name) + ",\"object\":\"model\",\"owned_by\":\"local\",\"context_length\":" + std::to_string(S.model.ctx) + "}]}"); return; }
    const bool save = is("POST /v1/sessions/save "), load = is("POST /v1/sessions/load ");
    const bool chat = is("POST /v1/chat/completions "); if (!save && !load && !chat && !is("POST /v1/completions ")) { reply(s, 404, error("unknown path", "not_found")); return; }
    bool started = false;
    try {
        const Json j = Json::parse(std::string_view(q).substr(head + 4, len));
        if (save || load) {
            const auto warning = sessions.manual(j.str("session"), save);
            reply(s, 200, "{\"warning\":" + quote(warning) + "}");
            return;
        }
        if (j.get("session") && (!chat || j.str("session").empty()))
            throw std::runtime_error("session must be a non-empty string on chat completions");
        int32_t raw_bos = -1; std::string text, tail; Ranges foreign; ChatRequest req;
        if (j.num("n", 1) != 1) throw std::runtime_error("n must be 1");
        if (chat) {
            req = chat_request(j, A.think); const ChatPrompt p = render(req, family(S)); text = p.text; tail = p.tail; foreign = p.foreign;
        } else { const Json* p = j.get("prompt"); if (!p || p->kind != Json::Str) throw std::runtime_error("prompt must be a string"); text = p->s; raw_bos = S.tok.bos(); }
        GenOpts o; o.lookup = A.lookup; o.drafts = A.drafts; o.max_tokens = uint32_t(std::clamp(j.num("max_completion_tokens", j.num("max_tokens", 2048)), 1.0, 1e6)); o.sample.temperature = float(std::clamp(j.num("temperature", 1.0), 0.0, 5.0)); o.sample.top_p = float(std::clamp(j.num("top_p", 0.95), 0.0, 1.0)); o.sample.min_p = float(std::clamp(j.num("min_p", 0), 0.0, 1.0));
        o.sample.top_k = uint32_t(std::clamp(j.num("top_k", 20), 0.0, 1024.0)); o.sample.presence = float(std::clamp(j.num("presence_penalty", 0), 0.0, 2.0)); o.sample.seed = j.get("seed") ? uint64_t(j.num("seed", 0)) : std::random_device{}(); o.ignore_eos = j.flag("ignore_eos", false); o.reuse = j.flag("cache_prompt", true);
        if (auto k = j.get("stop")) { if (k->kind == Json::Str) o.stop = {k->s}; else for (auto& e : k->a) o.stop.push_back(e.s); }
        std::string key = j.str("session");
        for (auto& c : key) if (c >= 'A' && c <= 'Z') c = char(c + 32);
        const bool eligible = chat && j.flag("yield_first", false) && j.flag("stream", false) &&
            !key.empty() && req.images.empty() && o.reuse && o.max_tokens <= 256 &&
            std::find(queue.active.begin(), queue.active.end(), key) == queue.active.end();
        if (!queue.active.empty() && !eligible) { queue.pending = std::move(request); return; }
        auto prompt = S.tok.encode(text, true, foreign); if (raw_bos >= 0 && (prompt.empty() || prompt[0] != raw_bos)) prompt.insert(prompt.begin(), raw_bos); if (chat && !req.images.empty() && !S.model.supports_images()) throw std::runtime_error("this model cannot read images itself"); if (chat) o.images = place_images(prompt, S.tok, req.images, req.next_frames); const size_t stable = chat ? prompt.size() : 0; for (auto x : S.tok.encode(tail)) prompt.push_back(x); if (prompt.size() + 16 > S.model.ctx) throw std::runtime_error("prompt has " + std::to_string(prompt.size()) + " tokens, context is " + std::to_string(S.model.ctx));
        if (!queue.active.empty() && !S.model.parked_gpu(key, prompt, stable)) {
            queue.pending = std::move(request);
            return;
        }
        const bool measure = j.flag("cache_metrics", false);
        const double switch_start = measure ? now() : 0;
        const auto warning = sessions.select(j.str("session"));
        const double switch_ms = measure ? (now() - switch_start) * 1000 : 0;
        auto before = measure ? S.model.expert_counts() : LM::ExpertCounts{};
        const bool stream = j.flag("stream", false); const std::string id = "rx-" + std::to_string(std::random_device{}()), base = "{\"id\":\"" + id + "\",\"object\":\"" + (chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion") + "\",\"created\":" + std::to_string(time(nullptr)) + ",\"model\":" + quote(name)
            + (warning.empty() ? "" : ",\"session_warning\":" + quote(warning));
        std::string all; const auto chunk = [&](const std::string& d, const std::string& fin) { return "data: " + base + ",\"choices\":[{\"index\":0," + (chat ? "\"delta\":{" + d + "}" : d.empty() ? "\"text\":\"\"" : d) + ",\"finish_reason\":" + fin + "}]}\n\n"; };

        const auto put = [&](const std::string& d) {
            if (!started) { started = true; if (!send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")) return false; }
            return send_all(s, chunk(d, "null"));
        };
        std::string why, calls; size_t index = 0; AnswerParser parser(req, [&](AnswerParser::Kind k, const std::string& t, const ToolCall* c) {
            if (k == AnswerParser::Call) { const std::string f = "\"id\":" + quote(c->id) + ",\"type\":\"function\",\"function\":{\"name\":" + quote(c->name) + ",\"arguments\":" + quote(c->args.dump()) + "}}"; if (!stream) { calls += (calls.empty() ? "{" : ",{") + f; return true; } return put("\"tool_calls\":[{\"index\":" + std::to_string(index++) + "," + f + "]"); }
            if (!stream) { (k == AnswerParser::Text ? all : why) += t; return true; } return put((k == AnswerParser::Text ? "\"content\":" : "\"reasoning_content\":") + quote(t));
        }, family(S));
        bool yielded = false;
        if (eligible && queue.active.size() < 3) o.yield_first = [&]() {
            if (!started || !queue.receive(false)) return false;
            const auto prior = measure ? S.model.expert_counts() : LM::ExpertCounts{};
            queue.active.push_back(key);
            handle(queue, S, sessions, A, name);
            queue.active.pop_back();
            if (queue.pending) return false;
            if (measure) {
                const auto current = S.model.expert_counts();
                before.uses += current.uses - prior.uses;
                before.hits += current.hits - prior.hits;
            }
            if (!sessions.select(key).empty()) throw std::runtime_error("unable to resume session");
            yielded = true;
            return true;
        };
        GenStats st = S.generate(prompt, o, [&](std::string_view t) { if (chat) return parser.feed(t); if (!stream) { all += t; return true; } return put("\"text\":" + quote(t)); }, stable);
        if (chat) { parser.finish(); if (parser.calls && std::string(st.finish) == "stop") st.finish = "tool_calls"; }
        std::string extra;
        if (measure) {
            const auto after = S.model.expert_counts();
            const auto uses = after.uses - before.uses, hits = after.hits - before.hits;
            extra = ",\"cache_metrics\":{\"session_select_ms\":" + std::to_string(switch_ms);
            if (eligible) extra += ",\"yielded\":" + std::to_string(int(yielded));
            if (uses) extra += ",\"small_pass_uses\":" + std::to_string(uses)
                             + ",\"small_pass_misses\":" + std::to_string(uses - hits);
            extra += "}";
        }
        const std::string usage = extra + ",\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt) + ",\"completion_tokens\":" + std::to_string(st.generated) + ",\"total_tokens\":" + std::to_string(st.prompt + st.generated) + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(st.reused) + "}}";
        char tm[200]; std::snprintf(tm, sizeof tm, ",\"timings\":{\"ttft_ms\":%.2f,\"decode_tps\":%.2f,\"steps\":%u}}", st.prefill_s * 1e3, st.generated > 1 ? (st.generated - 1) / std::max(st.decode_s, 1e-9) : 0.0, st.steps);
        if (stream) { if (!started) send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"); send_all(s, chunk("", quote(st.finish)) + "data: " + base + ",\"choices\":[]" + usage + tm + "\n\ndata: [DONE]\n\n"); }
        else reply(s, 200, base + ",\"choices\":[{\"index\":0," + (chat ? "\"message\":{\"role\":\"assistant\",\"content\":" + (all.empty() && !calls.empty() ? "null" : quote(all)) + (why.empty() ? "" : ",\"reasoning_content\":" + quote(why)) + (calls.empty() ? "" : ",\"tool_calls\":[" + calls + "]") + "}" : "\"text\":" + quote(all)) + ",\"finish_reason\":" + quote(st.finish) + "}]" + usage + tm);
        std::fprintf(stderr, "prompt %u (%u reused) in %.0f ms, %u tokens at %.1f t/s, %s\n", st.prompt, st.reused, st.prefill_s * 1e3, st.generated, st.generated > 1 ? (st.generated - 1) / st.decode_s : 0.0, st.finish);
    } catch (std::exception& e) { if (!started) reply(s, 400, error(e.what(), "invalid_request_error")); std::fprintf(stderr, "request failed: %s\n", e.what()); if (std::string(e.what()).find("failed: -4") != std::string::npos) throw; }
}
#include "serve_batch.hpp"
static int serve(Session& S, const Args& A) {
    size_t mb = 0;
    const auto end = A.session_mb.data() + A.session_mb.size();
    auto parsed = std::from_chars(A.session_mb.data(), end, mb);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mb > (SIZE_MAX >> 20))
        throw std::runtime_error("--session-mb expects a nonnegative integer");
    Sessions sessions(S, A.session_dir, mb << 20);
    WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return 1; const SOCKET l = socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(A.port)); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(l, reinterpret_cast<sockaddr*>(&a), sizeof a) || listen(l, 16)) { std::fprintf(stderr, "port %u is not available\n", A.port); return 1; }
    const std::string name = S.model.file().str("general.name", "local"); std::fprintf(stderr, "listening on http://127.0.0.1:%u (one request at a time)\n", A.port);
    Queue queue{l};
    for (;;) {
        if (!queue.receive(true)) continue;
        try { handle(queue, S, sessions, A, name); }
        catch (...) { return 2; }
    }
}
static std::string single(const std::string& text, bool think, Family q4, size_t images = 0) { ChatRequest r; r.messages.push_back({"user", std::string(images, '\3') + text}); if (!think) r.effort = "off"; const ChatPrompt p = render(r, q4); return p.text + p.tail; }
int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8); Args A; const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "--version" || cmd == "-v" || cmd == "--v" || cmd == "version") { std::puts("stoker " STOKER_VERSION); return 0; }
    for (int i = 2; i < argc; i++) { const std::string a = argv[i]; const auto v = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--session-dir") A.session_dir = v();
        else if (a == "--mmproj") A.mmproj = v();
        else if (a == "--image") A.images.push_back(v());
        else if (a == "--image-max-tokens") A.image_max = uint32_t(std::clamp(atoi(v()), 16, 4096));
        else if (a == "--session-mb") A.session_mb = v();
        else if (a == "--batch") A.batch = uint32_t(std::clamp(atoi(v()), 1, 4));
        else if (a == "--session-vram-mb") {
            const std::string value = v();
            const auto end = value.data() + value.size();
            uint32_t mib = 0;
            const auto parsed = std::from_chars(value.data(), end, mib);
            if (parsed.ec != std::errc{} || parsed.ptr != end || mib > 1536 || mib % 2) {
                std::fprintf(stderr, "--session-vram-mb expects an even number of MiB from 0 to 1536\n");
                return 2;
            }
            A.session_vram = uint64_t(mib) << 20;
        }
        else if (a == "-m") A.model = v(); else if (a == "--mtp") A.mtp = v(); else if (a == "--expert-vram") A.vram = atof(v()); else if (a == "--expert-usage") A.usage = v(); else if (a == "--ngram") A.ngram = v(); else if (a == "--kv-bits") A.kv = uint32_t(atoi(v())); else if (a == "--kv-ram") A.kvram = true; else if (a == "--state") A.state = v(); else if (a == "--pass") A.pass = uint32_t(atoi(v())); else if (a == "-c") A.ctx = uint32_t(atoi(v())); else if (a == "-n") A.n = uint32_t(atoi(v())); else if (a == "-t") A.temp = float(atof(v())); else if (a == "--drafts") A.drafts = uint32_t(atoi(v())); else if (a == "--port") A.port = uint32_t(atoi(v())); else if (a == "--no-think") A.think = false; else if (a == "--lookup") A.lookup = true; else if (a == "--raw") A.raw = true; else A.prompt += (A.prompt.empty() ? "" : " ") + a; }
    if (A.model.empty() || (cmd != "run" && cmd != "serve" && cmd != "tokenize" && cmd != "render") || (A.drafts && LM::batch(A.drafts + 1) != A.drafts + 1)) { std::puts("stoker " STOKER_VERSION "\nstoker run|serve|tokenize -m MODEL [-c CTX] [-n MAX] [-t TEMP] [--drafts 0|1|2|3|5|7] [--mmproj FILE] [--image FILE] [--lookup] [--port P] [--session-dir DIR] [--session-mb MiB] [--session-vram-mb MiB] [--batch 1..4] [--no-think] [--raw] PROMPT"); return 2; }
    try {
        if (cmd == "tokenize") { _setmode(_fileno(stdin), _O_BINARY); const std::string t{std::istreambuf_iterator<char>(std::cin), {}}; Gguf f(A.model); Tokenizer k(f); if (A.raw) { const ChatPrompt p = render(chat_request(Json::parse(t), A.think), chat_family(f.str("general.architecture"), f.str("tokenizer.chat_template"))); for (auto x : k.encode(p.text, true, p.foreign)) std::printf("%d ", x); std::puts(""); return 0; }   // --raw: stdin is a chat request, for tests
            for (auto x : k.encode(t)) std::printf("%d ", x); std::puts(""); return 0; }
        if (cmd == "render") { _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); const std::string t{std::istreambuf_iterator<char>(std::cin), {}}; const ChatPrompt p = render(chat_request(Json::parse(t), A.think), A.model == "qwen38" ? Family::Qwen38 : chat_family(A.model, "")); std::fwrite((p.text + p.tail).data(), 1, p.text.size() + p.tail.size(), stdout); return 0; }   // for tests/test_chat.py: -m qwen4 or -m qwen35
        wchar_t exe[MAX_PATH]; GetModuleFileNameW(nullptr, exe, MAX_PATH); std::string dir; for (wchar_t* p = exe; *p; p++) dir += char(*p); dir.resize(dir.find_last_of('\\'));
        Device d(dir + "\\shaders"); struct Drop { ~Drop() { vision.reset(); } } drop;   // the projector goes before the device
        if (!A.mmproj.empty()) {                  // before the model: its experts take what video memory is left
            vision = std::make_unique<Vision>(d, A.mmproj, A.image_max);
            std::fprintf(stderr, "image projector: %.2f GB on the GPU\n", double(vision->weight_bytes) / 1e9);
        }
        auto S = std::make_unique<Session>(d, ModelOpts{A.model, A.mtp, A.ctx, A.vram, A.usage, A.kv, A.kvram, A.pass, A.ngram, A.session_vram, cmd == "serve" ? A.batch : 1u}); std::fprintf(stderr, "%s, loaded in %.1f s, %.2f GB on the GPU\n", d.name.c_str(), S->model.stats.load_s, d.allocated() / 1e9);
        if (cmd == "serve" && A.batch > 1) A.drafts = 0; S->model.warmup(A.drafts); if (!A.state.empty()) S->keep_in(A.state); if (cmd == "serve") return A.batch > 1 ? serve_batch(d, *S, A) : serve(*S, A);
        GenOpts o; o.lookup = A.lookup; o.max_tokens = A.n; o.drafts = A.drafts; o.sample.temperature = A.temp; o.sample.top_p = 0.95f; o.sample.seed = std::random_device{}();
        std::vector<std::string> files;
        for (const auto& f : A.images) {
            std::ifstream in(f, std::ios::binary); if (!in) throw std::runtime_error("cannot read " + f);
            files.emplace_back(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (!A.mmproj.empty() && !S->model.supports_images()) throw std::runtime_error("this model cannot read images itself (Qwen 4 35B, Qwen 3.8 Flash Next and dense Qwen 3.5 can)");
        if (!files.empty() && (A.raw || !S->model.supports_images())) throw std::runtime_error("--image needs a model that reads images and no --raw");
        std::vector<int32_t> prompt = S->tok.encode(A.raw ? A.prompt : single(A.prompt, A.think, family(*S), files.size()));
        o.images = place_images(prompt, S->tok, files);
        const GenStats st = S->generate(prompt, o, [](std::string_view t) { fwrite(t.data(), 1, t.size(), stdout); fflush(stdout); return true; });
        std::fprintf(stderr, "\n[%u prompt tokens in %.0f ms, %u tokens at %.1f t/s]\n", st.prompt, st.prefill_s * 1e3, st.generated, st.generated > 1 ? (st.generated - 1) / st.decode_s : 0.0);
    } catch (std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
}
