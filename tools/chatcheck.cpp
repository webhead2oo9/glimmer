#include "chat.h"
#include "json.h"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

// Reads a JSON chat request object on stdin and prints the rendered Muse prompt to stdout.
int main() {
    try {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        const glimmer::Json  body = glimmer::Json::parse(ss.str());
        glimmer::ChatRequest req;
        auto                 get = [&](const char* k) -> const glimmer::Json* {
            for (const auto& [key, v] : body.obj) {
                if (key == k) return &v;
            }
            return nullptr;
        };
        req.messages        = get("messages");
        req.tools           = get("tools");
        req.response_format = get("response_format");
        if (const auto* e = get("reasoning_effort"); e && e->is_string()) req.reasoning_effort = e->sval;
        if (const auto* t = get("enable_thinking"); t && t->is_bool()) req.enable_thinking = t->bval;
        if (const auto* d = get("current_date"); d && d->is_string()) req.current_date = d->sval;
        if (const auto* a = get("add_generation_prompt"); a && a->is_bool()) req.add_generation_prompt = a->bval;
        const std::string out = glimmer::render_muse_chat(req);
        std::fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "chatcheck error: %s\n", e.what());
        return 1;
    }
}
