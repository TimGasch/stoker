// Chat formats of the Qwen 3.5, Qwen 3.8, Qwen 4, Mistral (NemoChonk), Gemma 4 and Inkling 2 families with tools, and the parser that splits an answer into reasoning, text and tool calls.
// Written after the templates inside the GGUF files; tests/test_chat.py compares with llama.cpp's rendering of those templates.
#pragma once
#include "json.hpp"
#include <functional>
#include <string>
#include <vector>
namespace rx {
enum class Family { Qwen35, Qwen38, Qwen4, Mistral, Gemma, Inkling };
struct ToolCall { std::string id, name; Json args; std::string raw; };   // raw: arguments as sent, if they came as a string
//             // args: object
struct ChatMessage { std::string role, text, reasoning, call_id; bool has_reasoning = false; std::vector<ToolCall> calls; std::vector<std::string> parts; };   // parts: text parts, if the content came as a list
struct ChatRequest { std::vector<ChatMessage> messages; std::vector<Json> tools; std::string effort = "high"; std::string forced; std::vector<std::string> images, next_frames; };   // images: file bytes, in order; their places in the text are byte 3   // effort "off" = no thinking; forced: "" free, "*" any tool, else the tool's name
using Ranges = std::vector<std::pair<size_t, size_t>>;
struct ChatPrompt { std::string text, tail; Ranges foreign; };    // foreign: parts of text that came with the request; control tokens written there are ordinary text
                                                               //                    // tail = answer header, not part of later turns
ChatRequest chat_request(const Json& body, bool think);          // from an OpenAI request; throws std::runtime_error with a readable message
ChatPrompt render(const ChatRequest& r, Family f);
Family chat_family(const std::string& architecture, const std::string& chat_template);
// Feed pieces, get events. Tool calls are reported complete.
class AnswerParser {
public:
    enum Kind { Reasoning, Text, Call };
    using Sink = std::function<bool(Kind, const std::string& text, const ToolCall* call)>;
    AnswerParser(const ChatRequest& r, Sink s, Family f = Family::Qwen35) : req_(r), sink_(std::move(s)), mistral_(f == Family::Mistral), gemma_(f == Family::Gemma), inkling_(f == Family::Inkling), state_(f == Family::Inkling ? (r.forced.empty() || r.forced == "*" ? Plain : Tool) : !r.forced.empty() ? Tool : r.effort == "off" || f == Family::Mistral || (f == Family::Gemma && r.messages.back().role != "tool") ? Plain : Think) { if (f == Family::Inkling) kind_ = "invoke_tool_json"; else if (!r.forced.empty()) buf_ = f == Family::Gemma ? "call:" + (r.forced == "*" ? "" : r.forced + "{") : r.forced == "*" ? "" : f == Family::Mistral ? r.forced + "[ARGS]" : "<function=" + r.forced + ">\n"; }
    bool feed(std::string_view piece);
    bool finish();                                                // flushes what is held back; an unfinished tool call becomes text
    size_t calls = 0;
private:
    enum State { Think, Plain, Tool };
    bool tool(const std::string& body); bool out(Kind k, std::string t);
    bool feed_inkling(bool end); bool tool_inkling(const std::string& body);
    bool feed_gemma(bool end); bool tool_gemma(const std::string& body);
    bool feed_mistral(bool end); bool tool_mistral(const std::string& body);
    const ChatRequest& req_; Sink sink_; bool mistral_ = false, gemma_ = false, inkling_ = false; State state_; std::string buf_, kind_; bool lead_ = true;
};
}
