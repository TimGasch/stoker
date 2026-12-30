// stoker serve --batch N (Qwen 4 35B): up to N conversations decode together, one token each per pass. They are told apart by "session",
// or without it by their history.
// A new request is read in alone (the others wait that long), then joins. No drafts, no first-token scheduling, no saved sessions.
// Included by stoker.cpp, which has the request queue and the helpers.
struct Turn {
    std::unique_ptr<Request> conn; uint32_t seq = 0; ChatRequest req; std::unique_ptr<AnswerParser> parser; std::unique_ptr<Sampler> sm; GenOpts o; GenStats st;
    std::vector<int32_t> out; std::string text, all, why, calls, base; size_t done = 0, sent = 0, hold = 0, index = 0; int32_t end = -1; bool run = true, stream = false, started = false, chat = true; double t0 = 0;
    std::string chunk(const std::string& d, const std::string& fin) const { return "data: " + base + ",\"choices\":[{\"index\":0,\"delta\":{" + d + "},\"finish_reason\":" + fin + "}]}\n\n"; }
    bool put(const std::string& d) {
        if (!started) { started = true; if (!send_all(conn->s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")) return false; }
        return send_all(conn->s, chunk(d, "null"));
    }
    // Takes the tokens that are new in out: end marks, stop strings, whole pieces of UTF-8 (as in Session::generate).
    void take(const Tokenizer& tok) {
        for (; done < out.size() && run; done++) {
            if (!o.ignore_eos && (out[done] == tok.eos() || out[done] == end)) { st.finish = "stop"; run = false; break; }
            text += tok.bytes(out[done]); st.generated++;
            for (auto& s : o.stop) { const size_t f = s.empty() ? std::string::npos : text.find(s, sent > s.size() ? sent - s.size() : 0); if (f != std::string::npos) { text.resize(std::max(f, sent)); st.finish = "stop"; run = false; } }
            if (st.generated >= o.max_tokens) run = false;
        }
        const size_t e = run ? sent + utf8_complete(std::string_view(text).substr(sent, text.size() > sent + hold ? text.size() - sent - hold : 0)) : text.size();
        if (e > sent) { if (!parser->feed(std::string_view(text).substr(sent, e - sent))) { st.finish = "cancel"; run = false; } sent = e; }
    }
};
static int serve_batch(Device& d, Session& first, const Args& A) {
    auto* q = dynamic_cast<Qwen4*>(&first.model);
    if (!q || q->sequences() < A.batch) throw std::runtime_error("--batch needs Qwen 4 35B");
    std::vector<std::unique_ptr<Session>> more; std::vector<Session*> S{&first};
    for (uint32_t i = 1; i < A.batch; i++) { more.push_back(std::make_unique<Session>(first.model)); S.push_back(more.back().get()); }
    {   // compile the joint kernels before the first request
        uint32_t seq[4] = {0, 1, 2, 3}; const int32_t zero[4] = {0, 0, 0, 0};
        for (uint32_t n = 1; n <= A.batch; n++) q->eval_batch(seq, zero, n);
        for (uint32_t i = 0; i < A.batch; i++) { q->use(i); q->reset(); }
        q->use(0);
    }
    std::vector<std::string> names(A.batch); std::vector<uint64_t> used(A.batch, 0); std::vector<char> busy(A.batch, 0); uint64_t clock = 0;
    WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return 1; const SOCKET l = socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(A.port)); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(l, reinterpret_cast<sockaddr*>(&a), sizeof a) || listen(l, 16)) { std::fprintf(stderr, "port %u is not available\n", A.port); return 1; }
    const std::string name = first.model.file().str("general.name", "local"); std::fprintf(stderr, "listening on http://127.0.0.1:%u (%u conversations decode together)\n", A.port, A.batch);
    Queue queue{l}; std::vector<std::unique_ptr<Turn>> live;
    const auto finish = [&](Turn& t) {
        q->use(t.seq); S[t.seq]->finish_turn(t.out); busy[t.seq] = 0;
        t.parser->finish(); if (t.parser->calls && std::string(t.st.finish) == "stop") t.st.finish = "tool_calls";
        t.st.decode_s = now() - t.t0;
        const double tps = t.st.generated > 1 ? (t.st.generated - 1) / std::max(t.st.decode_s, 1e-9) : 0.0;
        const std::string usage = ",\"usage\":{\"prompt_tokens\":" + std::to_string(t.st.prompt) + ",\"completion_tokens\":" + std::to_string(t.st.generated) + ",\"total_tokens\":" + std::to_string(t.st.prompt + t.st.generated) + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(t.st.reused) + "}}";
        char tm[200]; std::snprintf(tm, sizeof tm, ",\"timings\":{\"ttft_ms\":%.2f,\"decode_tps\":%.2f,\"steps\":%u}}", t.st.prefill_s * 1e3, tps, t.st.generated);
        const SOCKET s = t.conn->s;
        if (t.stream) { if (!t.started) send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"); send_all(s, t.chunk("", quote(t.st.finish)) + "data: " + t.base + ",\"choices\":[]" + usage + tm + "\n\ndata: [DONE]\n\n"); }
        else reply(s, 200, t.base + ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + (t.all.empty() && !t.calls.empty() ? "null" : quote(t.all)) + (t.why.empty() ? "" : ",\"reasoning_content\":" + quote(t.why)) + (t.calls.empty() ? "" : ",\"tool_calls\":[" + t.calls + "]") + "},\"finish_reason\":" + quote(t.st.finish) + "}]" + usage + tm);
        t.conn->close();
        std::fprintf(stderr, "conversation %u: prompt %u (%u reused) in %.0f ms, %u tokens at %.1f t/s, %s\n", t.seq, t.st.prompt, t.st.reused, t.st.prefill_s * 1e3, t.st.generated, tps, t.st.finish);
    };
    // false: the request has to wait for a free conversation and stays in the queue
    const auto admit = [&]() -> bool {
        const std::string& text_in = queue.pending->q; const auto head = queue.pending->head, len = queue.pending->len;
        const std::string line = text_in.substr(0, text_in.find("\r\n")); const auto is = [&](const char* w) { return line.rfind(w, 0) == 0; };
        const SOCKET s = queue.pending->s;
        if (is("GET /health ")) { reply(s, 200, "{\"status\":\"ok\"}"); queue.pending.reset(); return true; }
        if (is("GET /v1/models ")) { reply(s, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + quote(name) + ",\"object\":\"model\",\"owned_by\":\"local\",\"context_length\":" + std::to_string(q->ctx) + "}]}"); queue.pending.reset(); return true; }
        if (!is("POST /v1/chat/completions ")) { reply(s, 404, error("unknown path", "not_found")); queue.pending.reset(); return true; }
        auto t = std::make_unique<Turn>();
        try {
            const Json j = Json::parse(std::string_view(text_in).substr(head + 4, len));
            std::string key = j.str("session"); for (auto& c : key) if (c >= 'A' && c <= 'Z') c = char(c + 32);
            int seq = -1;
            for (uint32_t i = 0; i < A.batch; i++) if (!key.empty() && names[i] == key) { if (busy[i]) return false; seq = int(i); }
            if (j.num("n", 1) != 1) throw std::runtime_error("n must be 1");
            t->req = chat_request(j, A.think); const ChatPrompt p = render(t->req, family(first));
            GenOpts& o = t->o; o.drafts = 0; o.live = !std::getenv("RX_NO_LIVE"); o.max_tokens = uint32_t(std::clamp(j.num("max_completion_tokens", j.num("max_tokens", 2048)), 1.0, 1e6)); o.sample.temperature = float(std::clamp(j.num("temperature", 1.0), 0.0, 5.0)); o.sample.top_p = float(std::clamp(j.num("top_p", 0.95), 0.0, 1.0)); o.sample.min_p = float(std::clamp(j.num("min_p", 0), 0.0, 1.0));
            o.sample.top_k = uint32_t(std::clamp(j.num("top_k", 20), 0.0, 1024.0)); o.sample.presence = float(std::clamp(j.num("presence_penalty", 0), 0.0, 2.0)); o.sample.seed = j.get("seed") ? uint64_t(j.num("seed", 0)) : std::random_device{}(); o.ignore_eos = j.flag("ignore_eos", false); o.reuse = j.flag("cache_prompt", true);
            if (auto k = j.get("stop")) { if (k->kind == Json::Str) o.stop = {k->s}; else for (auto& e : k->a) o.stop.push_back(e.s); }
            auto prompt = first.tok.encode(p.text, true, p.foreign); o.images = place_images(prompt, first.tok, t->req.images, t->req.next_frames);
            const size_t stable = prompt.size(); for (auto x : first.tok.encode(p.tail)) prompt.push_back(x);
            if (prompt.size() + 16 > q->ctx) throw std::runtime_error("prompt has " + std::to_string(prompt.size()) + " tokens, context is " + std::to_string(q->ctx));
            if (seq < 0 && key.empty()) {   // without a name: the free conversation this prompt goes on from, if there is one
                size_t longest = 0;
                for (uint32_t i = 0; i < A.batch; i++) if (!busy[i]) { q->use(i); const size_t n = S[i]->reusable(prompt, o); if (n > longest) { longest = n; seq = int(i); } }
            }
            if (seq < 0) for (uint32_t i = 0; i < A.batch; i++) if (!busy[i] && (seq < 0 || used[i] < used[size_t(seq)])) seq = int(i);   // else an empty or the longest unused one
            if (seq < 0) return false;
            t->seq = uint32_t(seq); Session& se = *S[t->seq];
            t->stream = j.flag("stream", false); const std::string id = "rx-" + std::to_string(std::random_device{}());
            t->base = "{\"id\":\"" + id + "\",\"object\":\"" + (t->stream ? "chat.completion.chunk" : "chat.completion") + "\",\"created\":" + std::to_string(time(nullptr)) + ",\"model\":" + quote(name);
            Turn* tp = t.get();
            t->parser = std::make_unique<AnswerParser>(t->req, [tp](AnswerParser::Kind k, const std::string& x, const ToolCall* c) {
                if (k == AnswerParser::Call) { const std::string f = "\"id\":" + quote(c->id) + ",\"type\":\"function\",\"function\":{\"name\":" + quote(c->name) + ",\"arguments\":" + quote(c->args.dump()) + "}}"; if (!tp->stream) { tp->calls += (tp->calls.empty() ? "{" : ",{") + f; return true; } return tp->put("\"tool_calls\":[{\"index\":" + std::to_string(tp->index++) + "," + f + "]"); }
                if (!tp->stream) { (k == AnswerParser::Text ? tp->all : tp->why) += x; return true; } return tp->put((k == AnswerParser::Text ? "\"content\":" : "\"reasoning_content\":") + quote(x));
            }, family(se));
            t->conn = std::move(queue.pending);
            t->sm = std::make_unique<Sampler>(o.sample);
            for (auto& s2 : o.stop) t->hold = std::max(t->hold, s2.size());
            const int32_t ie = se.tok.find("<|im_end|>"); t->end = ie >= 0 ? ie : se.tok.find("<|tool_response>");
            q->use(t->seq); names[t->seq] = key; used[t->seq] = ++clock;
            const double start = now();
            const Session::Start b = se.start_turn(prompt, o, *t->sm, stable);
            t->st.prompt = uint32_t(prompt.size()); t->st.reused = uint32_t(b.reused); t->st.prefill_s = now() - start; t->t0 = now();
            busy[t->seq] = 1; t->out = {b.first}; t->take(se.tok);
            if (t->run) live.push_back(std::move(t)); else finish(*t);
        } catch (std::exception& e) {
            if (!t->started) reply(t->conn ? t->conn->s : s, 400, error(e.what(), "invalid_request_error"));
            std::fprintf(stderr, "request failed: %s\n", e.what()); queue.pending.reset();
            if (std::string(e.what()).find("failed: -4") != std::string::npos) throw;
        }
        return true;
    };
    for (;;) {
        while (live.size() < A.batch && (queue.pending ? queue.receive(false) : queue.receive(live.empty()))) if (!admit()) break;
        if (live.empty()) continue;
        uint32_t seq[4]; int32_t next[4]; bool want = false; const uint32_t n = uint32_t(live.size());
        for (uint32_t i = 0; i < n; i++) { seq[i] = live[i]->seq; next[i] = live[i]->out.back(); want = want || live[i]->sm->needs_logits(); }
        q->eval_batch(seq, next, n, want);
        for (uint32_t i = 0; i < n; i++) {
            Turn& t = *live[i];
            t.out.push_back(t.sm->needs_logits() ? t.sm->pick(q->logits() + size_t(i) * q->vocab, q->vocab) : int32_t(q->argmax()[i]));
            t.take(S[t.seq]->tok);
        }
        for (size_t i = live.size(); i-- > 0;) {
            Turn& t = *live[i]; q->use(t.seq);
            if (t.run && q->pos + 2 > q->ctx) t.run = false;
            if (!t.run) { finish(t); live.erase(live.begin() + ptrdiff_t(i)); }
        }
    }
}
