// The answer parser must report the same events however the stream is cut.
#include "chat.hpp"
#include <cstdio>
#include <random>
using namespace rx;
using Cb = AnswerParser::Sink;
static std::string run(const ChatRequest& r, const std::string& s, uint32_t seed, Family fam) {
    std::string e, last; std::mt19937 g(seed); AnswerParser p(r, Cb([&](AnswerParser::Kind k, const std::string& t, const ToolCall* c) { const std::string n = k == AnswerParser::Call ? "CALL" : k == AnswerParser::Text ? "TEXT" : "WHY"; if (c) { e += "[CALL " + c->name + " " + c->args.dump() + "]"; last = ""; } else { if (last != n) e += "[" + n + "]"; last = n; e += t; } return true; }), fam);
    for (size_t i = 0; i < s.size();) { const size_t n = seed == 0 ? s.size() : 1 + g() % (seed % 9 + 1); p.feed(std::string_view(s).substr(i, n)); i += n; } p.finish(); return e;
}
int main() {
    const char* tools = R"(,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"o":{"type":"object"}}}}}])";
    const auto req = [&](bool t, const char* extra = "") { return chat_request(Json::parse(std::string(R"({"messages":[{"role":"user","content":"x"}])") + (t ? tools : "") + extra + "}"), true); };
    const std::string call = "<tool_call>\n<function=f>\n<parameter=s>\n12\n</parameter>\n<parameter=n>\n34\n</parameter>\n<parameter=o>\n{\"a\": [1, 2.50]}\n</parameter>\n<parameter=u>\nline 1\n  line 2 </param\n</parameter>\n</function>\n</tool_call>";
    const std::string ev = "[CALL f {\"s\": \"12\", \"n\": 34, \"o\": {\"a\": [1, 2.50]}, \"u\": \"line 1\\n  line 2 </param\"}]";
    struct { const char* name; ChatRequest r; std::string in, want; Family f = Family::Qwen35; } T[] = {
        {"thinking then text", req(false), "\nI think </th no\n</think>\n\nHello <b>\n", "[WHY]I think </th no[TEXT]Hello <b>\n"},
        {"one call", req(true), "why</think>\n\nLet me look.\n\n" + call, "[WHY]why[TEXT]Let me look." + ev},
        {"two calls", req(true), "why</think>" + call + "\n" + call, "[WHY]why" + ev + ev},
        {"mark in text without tools", req(false), "a</think>use <tool_call> here", "[WHY]a[TEXT]use <tool_call> here"},
        {"unfinished call", req(true), "a</think><tool_call>\n<function=f>\n<para", "[WHY]a[TEXT]<tool_call>\n<function=f>\n<para"},
        {"forced call", req(true, R"(,"tool_choice":{"type":"function","function":{"name":"f"}})"), "<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>", "[CALL f {\"n\": 5}]"},
        {"cut off while thinking", req(true), "still thinking <", "[WHY]still thinking <"},
        {"mistral", req(true), "[THINK]why[/THINK]I look.[TOOL_CALLS]f[ARGS]{\"s\": \"a[ARGS]\", \"n\": 3}[TOOL_CALLS]f[ARGS]{}", "[WHY]why[TEXT]I look.[CALL f {\"s\": \"a[ARGS]\", \"n\": 3}][CALL f {}]", Family::Mistral},
        {"gemma: thinking, text", req(false), "<|channel>thought\na < b\n<channel|>Hello <|tool\n", "[WHY]a < b[TEXT]Hello <|tool\n", Family::Gemma},
        {"gemma: calls", req(true), "<|channel>thought\nw<channel|>Look.<|tool_call>call:f{n:5,o:{a:[1,2.50,true,null],b:<|\"|>x}, y:{<|\"|>},s:<|\"|>line 1\nline 2<|\"|>}<tool_call|><|tool_call>call:f{}<tool_call|>", "[WHY]w[TEXT]Look.[CALL f {\"n\": 5, \"o\": {\"a\": [1, 2.50, true, null], \"b\": \"x}, y:{\"}, \"s\": \"line 1\\nline 2\"}][CALL f {}]", Family::Gemma},
        {"gemma: broken call", req(true), "<|tool_call>call:f{n:<|\"|>5}<tool_call|>x", "[TEXT]<|tool_call>call:f{n:<|\"|>5}x", Family::Gemma},
        {"gemma: forced call", req(true, R"(,"tool_choice":{"type":"function","function":{"name":"f"}})"), "n:5}<tool_call|>", "[CALL f {\"n\": 5}]", Family::Gemma},
        {"inkling", req(true), "<|message_model|><|content_thinking|>why <|end\n<|end_message|><|message_model|><|content_text|>Look.<|end_message|><|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"n\":5}}<|end_message|>", "[WHY]why <|end[TEXT]Look.[CALL f {\"n\": 5}]", Family::Inkling},
        {"inkling: no marks", req(false), "plain text", "[TEXT]plain text", Family::Inkling},
        {"inkling: forced call", req(true, R"(,"tool_choice":{"type":"function","function":{"name":"f"}})"), "{\"name\":\"f\",\"args\":{}}<|end_message|>", "[CALL f {}]", Family::Inkling}};
    int bad = 0; for (auto& t : T) { int f = 0; std::string got; for (uint32_t s = 0; s < 300; s++) if (const std::string g = run(t.r, t.in, s, t.f); g != t.want) { f++; got = g; } std::printf("%s %s\n", f ? "FAIL" : "ok  ", t.name); if (f) std::printf("  want %s\n  got  %s\n", t.want.c_str(), got.c_str()); bad += f != 0; }
    std::printf("failed: %d\n", bad); return bad != 0;
}
