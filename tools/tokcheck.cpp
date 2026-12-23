#include "gguf.h"
#include "tokenizer.h"

#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <iostream>
#include <sstream>
#include <string>

// Reads stdin (or --text) and prints space-separated token IDs for parity checking against llama-tokenize.
int main(int argc, char** argv) {
    _setmode(_fileno(stdin), _O_BINARY);
    try {
        if (argc < 2) {
            std::fprintf(stderr, "usage: tokcheck MODEL.gguf [--no-special] [--text STR]\n");
            return 2;
        }
        const std::string model_path    = argv[1];
        bool              parse_special = true;
        bool              has_text      = false;
        std::string       text;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--no-special") parse_special = false;
            else if (a == "--text" && i + 1 < argc) {
                has_text = true;
                text     = argv[++i];
            }
        }
        if (!has_text) {
            std::ostringstream ss;
            ss << std::cin.rdbuf();
            text = ss.str();
        }
        glimmer::GgufFile  f(model_path);
        glimmer::Tokenizer tok(f);
        const auto         ids = tok.encode(text, parse_special);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::putchar(' ');
            std::printf("%d", ids[i]);
        }
        std::putchar('\n');
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tokcheck error: %s\n", e.what());
        return 1;
    }
}
