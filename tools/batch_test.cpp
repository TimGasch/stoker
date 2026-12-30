// Joint decoding of four conversations against decoding each alone: tokens and logits must be the same; then the speed of both.
//   batch_test SHADERS MODEL STEPS DOC_A DOC_B DOC_C DOC_D
#include "chat.hpp"
#include "json.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
using namespace rx;

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p);
    return {std::istreambuf_iterator<char>(f), {}};
}
static std::vector<int32_t> prompt(const Tokenizer& tok, const std::string& doc, const std::string& question) {
    const std::string user = doc.substr(0, 170000) + "\n\n@@SPLIT@@" + question;
    const ChatRequest r = chat_request(Json::parse("{\"messages\":[{\"role\":\"user\",\"content\":" + quote(user) + "}]}"), false);
    const ChatPrompt p = render(r, Family::Qwen4);
    const std::string all = p.text + p.tail;
    const size_t cut = all.find("@@SPLIT@@");
    Ranges f;
    for (auto [a, b] : p.foreign) if (a < cut) f.push_back({a, std::min(b, cut)});
    auto out = tok.encode(all.substr(0, cut), true, f);
    const char* cap = std::getenv("BT_TOKENS"); const size_t most = cap ? size_t(std::atoi(cap)) : 32000;
    if (out.size() > most) out.resize(most);
    for (auto x : tok.encode(all.substr(cut + 9), true)) out.push_back(x);
    return out;
}

int main(int argc, char** argv) {
    if (argc != 8) { std::puts("batch_test SHADERS MODEL STEPS DOC_A DOC_B DOC_C DOC_D"); return 2; }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        Device d(argv[1]);
        ModelOpts o;
        o.path = argv[2]; o.ctx = 34816; o.kv_bits = 4; o.seqs = 4;
        const uint32_t steps = uint32_t(std::atoi(argv[3])), extra = 48;
        auto m = load_model(d, o);
        auto& q = dynamic_cast<Qwen4&>(*m);
        std::printf("loaded: %.2f GB allocated, %.2f GB of it experts and weights\n", d.allocated() / 1e9, q.stats.weight_bytes / 1e9);
        const Tokenizer tok(q.file());
        q.warmup(1);
        const char* questions[4] = {
            "Explain how the placement of experts works in this code and suggest one improvement.",
            "Summarize the most important findings of this log and list the open problems.",
            "Write a short story inspired by the themes of this text.",
            "Write Python unit tests for the model registry functions shown above."};
        std::vector<int32_t> pr[4], solo[4], first(4);
        std::vector<std::vector<float>> logit[4];
        const uint32_t V = q.vocab;
        for (uint32_t c = 0; c < 4; c++) {
            pr[c] = prompt(tok, slurp(argv[4 + c]), questions[c]);
            double t = now();
            q.use(c); q.reset(); q.prefill(pr[c].data(), uint32_t(pr[c].size() - 1)); q.save(0);
            std::printf("conversation %c: %zu tokens read in %.1f s\n", 'A' + c, pr[c].size(), now() - t);
        }
        // Each conversation alone, one token per pass: the reference for tokens and logits.
        for (uint32_t c = 0; c < 4; c++) {
            q.use(c); q.restore(0); q.eval(&pr[c].back(), 1, true);
            int32_t next = int32_t(q.argmax()[0]); first[c] = next;
            for (uint32_t i = 0; i < steps + extra; i++) {
                q.eval(&next, 1, true);
                next = int32_t(q.argmax()[0]); solo[c].push_back(next);
                logit[c].emplace_back(q.logits(), q.logits() + V);
            }
            std::string text = tok.bytes(first[c]);
            for (uint32_t i = 0; i < 24 && i < solo[c].size(); i++) text += tok.bytes(solo[c][i]);
            for (auto& ch : text) if (ch == '\n') ch = ' ';
            std::printf("conversation %c alone starts: %s\n", 'A' + c, text.c_str());
        }
        uint32_t wrong = 0, compared = 0; double maxdiff = 0, topdiff = 0, margin = 1e9; uint64_t values = 0, unequal = 0;
        int32_t next[4]; uint32_t at[4];
        const auto rewind = [&] { for (uint32_t c = 0; c < 4; c++) { q.use(c); q.restore(0); q.eval(&pr[c].back(), 1, true); next[c] = int32_t(q.argmax()[0]); at[c] = 0; wrong += next[c] != first[c]; } };
        const auto check = [&](uint32_t c, uint32_t row) {
            const int32_t got = int32_t(q.argmax()[row]);
            compared++; wrong += got != solo[c][at[c]];
            const float* l = q.logits() + size_t(row) * V; const auto& r = logit[c][at[c]];
            float best = -1e30f, second = -1e30f; for (uint32_t v = 0; v < V; v++) { if (r[v] > best) { second = best; best = r[v]; } else if (r[v] > second) second = r[v]; }
            for (uint32_t v = 0; v < V; v++) if (r[v] > best - 8) topdiff = std::max(topdiff, double(std::fabs(l[v] - r[v])));
            if (got != solo[c][at[c]]) margin = std::min(margin, double(best - second));
            for (uint32_t v = 0; v < V; v++) { values++; if (std::memcmp(&l[v], &r[v], 4)) { unequal++; maxdiff = std::max(maxdiff, double(std::fabs(l[v] - r[v]))); } }
            next[c] = solo[c][at[c]];      // go on with the reference, so that one miss does not spoil the rest
            at[c]++;
        };
        const auto joint = [&](std::initializer_list<uint32_t> who) {
            std::vector<uint32_t> s(who); std::vector<int32_t> t; for (auto c : s) t.push_back(next[c]);
            q.eval_batch(s.data(), t.data(), uint32_t(s.size()), true);
            for (uint32_t r = 0; r < s.size(); r++) check(s[r], r);
        };
        const auto report = [&](const char* name) {
            std::printf("%-44s %u tokens compared, %u differ; logits: %llu of %llu values differ, largest difference %.3g, within 8 of the best %.3g; smallest top-2 margin of a differing token %.3g\n",
                        name, compared, wrong, (unsigned long long)unequal, (unsigned long long)values, maxdiff, topdiff, wrong ? margin : 0.0);
            wrong = compared = 0; values = unequal = 0; maxdiff = 0; topdiff = 0; margin = 1e9;
        };
        // Controls. A: the joint path with one conversation runs the same kernels as eval(): must be exact.
        // B: how much the engine itself differs between 4 tokens in one pass and one at a time, on one conversation.
        rewind();
        for (uint32_t i = 0; i < steps; i++) joint({i % 4});
        report("A: joint path, one conversation per pass:");
        rewind();
        for (uint32_t i = 0; i + 4 <= steps; i += 4) {
            q.use(0); int32_t four[4] = {next[0], solo[0][i], solo[0][i + 1], solo[0][i + 2]};
            q.eval(four, 4, true);
            for (uint32_t r = 0; r < 4; r++) check(0, r);
        }
        report("B: one conversation, 4 tokens per eval():");
        rewind();
        for (uint32_t i = 0; i < steps; i++) joint({0, 1, 2, 3});
        report("four together:");
        rewind();
        for (uint32_t i = 0; i < 6; i++) {
            joint({2, 0}); joint({3, 1, 2}); joint({1, 3}); joint({3, 2, 1, 0});
            q.use(1); q.eval(&next[1], 1, true); check(1, 0);        // back to one at a time in between
            q.use(3); q.eval(&next[3], 1, true); check(3, 0);
            joint({0, 3});
        }
        report("changing groups, single steps in between:");

        // Speed: no logits are read back.
        const uint32_t n = 96;
        q.use(0); q.restore(0); q.eval(&pr[0].back(), 1); int32_t x = int32_t(q.argmax()[0]);
        double t = 0;
        for (uint32_t i = 0; i < n + 16; i++) { if (i == 16) t = now(); q.eval(&x, 1); x = int32_t(q.argmax()[0]); }
        const double one = (now() - t) / n;
        std::printf("\none conversation, 1 token per pass:   %.2f ms per pass, %.1f t/s\n", one * 1e3, 1 / one);
        q.restore(0); q.eval(&pr[0].back(), 1); std::vector<int32_t> out{int32_t(q.argmax()[0])};
        for (int i = 0; i < 8; i++) q.speculate(out.back(), 1, out);
        size_t before = out.size(); t = now();
        while (out.size() < before + n) q.speculate(out.back(), 1, out);
        std::printf("one conversation, with 1 draft:        %.1f t/s\n", double(out.size() - before) / (now() - t));
        const uint32_t all[4] = {0, 1, 2, 3};
        for (uint32_t group : {2u, 4u}) {
            rewind();
            std::vector<double> ms;
            for (uint32_t i = 0; i < n + 32; i++) {
                const double s = now();
                q.eval_batch(all, next, group);
                if (i >= 32) ms.push_back((now() - s) * 1e3);
                for (uint32_t c = 0; c < group; c++) next[c] = int32_t(q.argmax()[c]);
            }
            double sum = 0; for (double v : ms) sum += v;
            std::sort(ms.begin(), ms.end());
            std::printf("%u conversations together:              %.2f ms per pass (median %.2f, p90 %.2f), %.1f t/s in total\n", group, sum / ms.size(), ms[ms.size() / 2], ms[ms.size() * 9 / 10], 1e3 * group * ms.size() / sum);
        }
        rewind();
        q.profile = true; q.prof.clear();
        for (uint32_t i = 0; i < 16; i++) { q.eval_batch(all, next, 4); for (uint32_t c = 0; c < 4; c++) next[c] = int32_t(q.argmax()[c]); }
        double total = 0;
        std::printf("\nGPU time per joint pass of 4, by stage:\n");
        for (auto& [name, v] : q.prof) { std::printf("  %-18s %7.2f ms\n", name.c_str(), v.first * 1e3 / 16); total += v.first * 1e3 / 16; }
        std::printf("  %-18s %7.2f ms\n", "total", total);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
