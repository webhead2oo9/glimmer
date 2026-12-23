#pragma once

#include "json.h"

#include <string>
#include <string_view>
#include <vector>

namespace glimmer {

struct ChatRequest {
    const Json* messages         = nullptr; // JSON array of OpenAI messages
    const Json* tools            = nullptr; // optional JSON array of OpenAI tools
    const Json* response_format  = nullptr; // optional response_format object
    std::string reasoning_effort = "medium"; // "off", "low", "medium", "high", "xhigh"
    bool        enable_thinking  = true;     // false => prefill " to=user<|message|>"
    bool        add_generation_prompt = true;
    std::string current_date;                // YYYY-MM-DD (auto-populated if empty)
    std::string cutoff_date = "2026-02-28";
};

// Renders the exact Muse-Glimmer-1.5 Jinja chat template.
// Returns the full prompt string (including <|begin_of_text|> and special tokens).
std::string render_muse_chat(const ChatRequest& req);

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct MuseDelta {
    std::string                 reasoning;
    std::string                 content;
    std::vector<ParsedToolCall> tool_calls;
};

// Incremental parser for Muse assistant turns:
//   <|start|>assistant to=self<|message|>...<|eom|>
//   <|start|>assistant to=commentary<|message|>...<|eom|>
//   <|start|>assistant to=<func><|message|><atem:function_calls>...</atem:function_calls><|eom|>
//   <|start|>assistant to=user<|message|>...<|eot|>
//
// When prefilled with " to=user<|message|>" (thinking disabled), pass initial_user_channel = true.
class MuseStreamParser {
public:
    explicit MuseStreamParser(bool initial_user_channel = false, bool extract_reasoning = true);

    // Feed decoded bytes for one token (including control token text like "<|start|>", "<|message|>", "<|eom|>", "<|eot|>").
    MuseDelta feed(std::string_view piece, bool is_special);

    // Flush any remaining buffered content at end of generation.
    MuseDelta finish();

    const std::string&                 full_reasoning() const { return full_reasoning_; }
    const std::string&                 full_content() const { return full_content_; }
    const std::vector<ParsedToolCall>& tool_calls() const { return tool_calls_; }

private:
    enum class State { Header, BodySelf, BodyContent, BodyTool, WaitStart };

    void flush_tool_body(MuseDelta& out);

    State                       state_             = State::Header;
    bool                        extract_reasoning_ = true;
    std::string                 header_buf_;
    std::string                 tool_name_;
    std::string                 tool_buf_;
    std::string                 full_reasoning_;
    std::string                 full_content_;
    std::vector<ParsedToolCall> tool_calls_;
    int                         tool_seq_ = 0;
};

} // namespace glimmer
