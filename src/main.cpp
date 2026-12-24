#include "chat.h"
#include "common.h"
#include "config.h"
#include "dumper.h"
#include "engine.h"
#include "gguf.h"
#include "json.h"
#include "npy.h"
#include "sample.h"
#include "server.h"
#include "tokenizer.h"
#include "vision.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using clock_t_ = std::chrono::steady_clock;

double secs_since(clock_t_::time_point t0) {
    return std::chrono::duration<double>(clock_t_::now() - t0).count();
}

std::vector<int32_t> parse_token_list(const std::string& s) {
    std::vector<int32_t> out;
    const char*          p = s.c_str();
    while (*p) {
        while (*p && (*p == ' ' || *p == ',' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        if (!*p) break;
        char* end = nullptr;
        long  v   = std::strtol(p, &end, 10);
        if (end == p) throw std::runtime_error("invalid integer in token list");
        out.push_back(static_cast<int32_t>(v));
        p = end;
    }
    return out;
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    size_t           pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        out.push_back(std::atoi(s.substr(pos, comma - pos).c_str()));
        pos = comma + 1;
    }
    return out;
}

void print_usage() {
    std::fprintf(stderr,
                 "glimmer — standalone C++20/CUDA inference engine for Meta Muse-Glimmer-1.5-30B (+ DFlash-2)\n"
                 "Usage:\n"
                 "  glimmer serve -m MODEL.gguf [options]\n"
                 "  glimmer -m MODEL.gguf --prompt TEXT [options]\n"
                 "  glimmer -m MODEL.gguf --bench [options]\n"
                 "\n"
                 "Options:\n"
                 "  -m PATH                  Path to GGUF file\n"
                 "  -md / --draft-model PATH Optional DFlash-2 speculative drafter GGUF\n"
                 "  --draft-max N            Max DFlash-2 draft tokens per block (default: 15)\n"
                 "  --mmproj PATH            Optional Muse-Glimmer vision projector GGUF (defaults to GPU 1 when free)\n"
                 "  --vision-dev auto|N      CUDA device for vision encoder (default: auto -> GPU 1 if >= 4.5 GiB free)\n"
                 "  --image-max-tokens N     Max visual tokens per image (default: 4096)\n"
                 "  --image PATH|URL         Attach an image to CLI --prompt (repeatable)\n"
                 "  --ctx N                  Max context length (default: 262144)\n"
                 "  --chunk N                Prefill chunk size (default: 512)\n"
                 "  --kv fp16|q8             KV cache precision (default: fp16)\n"
                 "  --split auto|0|N         Early layers on GPU 1 (default: auto; 0 = single-GPU)\n"
                 "  --no-gpu1                Alias for --split 0\n"
                 "  --vram-reserve MB        Headroom left on GPU 0 for auto split (default: 1400)\n"
                 "  --ram-cache-gb F         Host-RAM multi-session KV cache pool in GiB (default: 16 in serve, 0 in CLI)\n"
                 "  --cache-ram-fp8          8-bit host-RAM KV snapshot compression (100%% FP16 VRAM KV; ~1.9x faster resume, 2x capacity)\n"
                 "  --no-graphs              Disable CUDA Graph capture\n"
                 "  --io-threads N           Unbuffered I/O threads (default: 8)\n"
                 "  --host ADDR              Server bind address (default: 0.0.0.0)\n"
                 "  --port N                 Server port (default: 4860)\n"
                 "  --alias NAME             Model ID reported by /v1/models\n"
                 "  --lazy                   Start server at 0 MiB VRAM; hot-load on first request\n"
                 "  --idle-unload SEC        Unload GPU weights & reset CUDA after SEC idle seconds (0 = never)\n"
                 "  --auto-ctx               Auto-switch 256K FP16 <-> 512K Q8_0 by requested model ID\n"
                 "  --effort LEVEL           Default reasoning_effort: off|low|medium|high|xhigh (default: medium)\n"
                 "  --prompt TEXT            Generate from prompt (chat-formatted unless --raw)\n"
                 "  --raw                    Treat --prompt as raw text (no chat template)\n"
                 "  --tokens CSV             Comma/space-separated token IDs\n"
                 "  --token-file PATH        File containing token IDs\n"
                 "  -n / --max-tokens N      Max tokens to generate (default: 128)\n"
                 "  --temp F                 Temperature (0 = greedy, default: 0 for CLI, 1.0 for serve)\n"
                 "  --top-k N                Top-k (default: 64)\n"
                 "  --top-p F                Top-p (default: 0.95)\n"
                 "  --min-p F                Min-p (default: 0.0)\n"
                 "  --dump-dir DIR           Dump named tensors + logits.npy for parity\n"
                 "  --dump-filter REGEX      Regex of tensors to dump (repeatable)\n"
                 "  --all-logits             Dump logits for every prompt token (parity mode)\n"
                 "  --bench                  Run pp/tg benchmark at --depths\n"
                 "  --depths CSV             Benchmark context depths (default: 0,32768,131072,204800)\n"
                 "  --bench-pp N             Benchmark prompt chunk size (default: 512)\n"
                 "  --bench-tg N             Benchmark decode tokens (default: 64)\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool                      serve_mode = false;
        std::string               model_path;
        std::string               mmproj_path;
        glimmer::VisionEncoder::Options vopt;
        std::vector<std::string>  cli_images;
        glimmer::Engine::Options  eopt;
        glimmer::ServerConfig     scfg;
        std::string               prompt;
        std::string               tokens_str;
        std::string               token_file;
        std::string               dump_dir;
        std::vector<std::string>  dump_filters;
        bool                      raw_mode    = false;
        bool                      all_logits  = false;
        bool                      bench_mode  = false;
        std::string               depths_str  = "0,32768,131072,204800";
        int                       bench_pp    = 512;
        int                       bench_tg    = 64;
        int                       max_tokens  = 128;
        bool                      temp_set    = false;
        float                     cli_temp    = 0.0f;
        bool                      ram_set     = false;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "serve") {
                serve_mode = true;
            } else if (a == "-h" || a == "--help") {
                print_usage();
                return 0;
            } else if (a == "-m" || a == "--model") {
                model_path = need();
            } else if (a == "-md" || a == "--draft-model") {
                eopt.dflash_path = need();
            } else if (a == "--draft-max") {
                eopt.dflash_n_draft = std::atoi(need().c_str());
            } else if (a == "--mmproj") {
                mmproj_path = need();
            } else if (a == "--vision-dev") {
                const std::string v = need();
                vopt.device         = (v == "auto") ? -1 : std::atoi(v.c_str());
            } else if (a == "--image-max-tokens") {
                vopt.max_tokens = std::atoi(need().c_str());
            } else if (a == "--image") {
                cli_images.push_back(need());
            } else if (a == "--ctx") {
                eopt.max_ctx = std::atoi(need().c_str());
            } else if (a == "--chunk") {
                eopt.chunk = std::atoi(need().c_str());
            } else if (a == "--kv") {
                const std::string v = need();
                if (v == "q8" || v == "q8_0") eopt.kv_q8 = true;
                else if (v == "fp16" || v == "f16") eopt.kv_q8 = false;
                else throw std::runtime_error("unknown --kv " + v);
            } else if (a == "--split") {
                const std::string v = need();
                eopt.split          = (v == "auto") ? -1 : std::atoi(v.c_str());
            } else if (a == "--no-gpu1") {
                eopt.split = 0;
            } else if (a == "--vram-reserve") {
                eopt.vram_reserve_mb = std::atoi(need().c_str());
            } else if (a == "--ram-cache-gb") {
                eopt.ram_cache_gb = std::strtod(need().c_str(), nullptr);
                ram_set           = true;
            } else if (a == "--cache-ram-fp8" || a == "--ram-cache-fp8") {
                eopt.ram_cache_fp8 = true;
            } else if (a == "--no-graphs") {
                eopt.use_graphs = false;
            } else if (a == "--io-threads") {
                eopt.io_threads = std::atoi(need().c_str());
            } else if (a == "--host") {
                scfg.host = need();
            } else if (a == "--port") {
                scfg.port = static_cast<uint16_t>(std::atoi(need().c_str()));
            } else if (a == "--alias") {
                scfg.alias = need();
            } else if (a == "--lazy") {
                scfg.lazy = true;
            } else if (a == "--idle-unload") {
                scfg.idle_unload_sec = std::max(0, std::atoi(need().c_str()));
            } else if (a == "--auto-ctx") {
                scfg.auto_switch_ctx = true;
            } else if (a == "--effort") {
                scfg.default_reasoning_effort = need();
            } else if (a == "--prompt") {
                prompt = need();
            } else if (a == "--raw") {
                raw_mode = true;
            } else if (a == "--tokens") {
                tokens_str = need();
            } else if (a == "--token-file") {
                token_file = need();
            } else if (a == "-n" || a == "--max-tokens") {
                max_tokens = std::atoi(need().c_str());
            } else if (a == "--temp") {
                cli_temp                 = std::strtof(need().c_str(), nullptr);
                scfg.default_temperature = cli_temp;
                temp_set                 = true;
            } else if (a == "--top-k") {
                scfg.default_top_k = std::atoi(need().c_str());
            } else if (a == "--top-p") {
                scfg.default_top_p = std::strtof(need().c_str(), nullptr);
            } else if (a == "--min-p") {
                scfg.default_min_p = std::strtof(need().c_str(), nullptr);
            } else if (a == "--dump-dir") {
                dump_dir = need();
            } else if (a == "--dump-filter") {
                dump_filters.push_back(need());
            } else if (a == "--all-logits") {
                all_logits = true;
            } else if (a == "--bench") {
                bench_mode = true;
            } else if (a == "--depths") {
                depths_str = need();
            } else if (a == "--bench-pp") {
                bench_pp = std::atoi(need().c_str());
            } else if (a == "--bench-tg") {
                bench_tg = std::atoi(need().c_str());
            } else {
                throw std::runtime_error("unknown argument: " + a);
            }
        }

        if (model_path.empty()) {
            print_usage();
            return 2;
        }

        if (!ram_set) {
            eopt.ram_cache_gb = serve_mode ? 16.0 : 0.0;
        }
        if (bench_mode) {
            eopt.ram_cache_gb = 0.0;
        }

        const auto         t_load = clock_t_::now();
        glimmer::GgufFile  gguf(model_path);
        const auto         cfg = glimmer::load_config(gguf);
        glimmer::Tokenizer tok(gguf);

        if (serve_mode) {
            return glimmer::run_server(gguf, cfg, tok, eopt, mmproj_path, vopt, scfg);
        }

        glimmer::Engine engine(gguf, cfg, eopt);

        std::fprintf(stderr,
                     "Loaded %s (%u layers: %u SWA + %u Global, H=%u, FF=%u, V=%u) in %.2f s\n"
                     "  Placement: split=%u (%s), ctx=%d, kv=%s, swa_ring=%d, host_embd=%.2f GiB\n"
                     "  GPU 0: weights=%.2f GiB, kv=%.2f GiB | GPU 1: weights=%.2f GiB, kv=%.2f GiB\n",
                     cfg.name.empty() ? model_path.c_str() : cfg.name.c_str(), cfg.n_layer, cfg.n_swa_layers(),
                     cfg.n_global_layers(), cfg.n_embd, cfg.n_ff, cfg.n_vocab, secs_since(t_load),
                     engine.split_layer(), engine.is_dual_gpu() ? "GPU1(early)->GPU0(late+head)" : "GPU0-only",
                     engine.max_ctx(), engine.kv_q8() ? "q8_0" : "fp16", engine.swa_ring(),
                     engine.host_embd_bytes() / glimmer::kGiB, engine.weight_bytes(0) / glimmer::kGiB,
                     engine.kv_bytes(0) / glimmer::kGiB, engine.weight_bytes(1) / glimmer::kGiB,
                     engine.kv_bytes(1) / glimmer::kGiB);
        if (engine.has_dflash()) {
            std::fprintf(stderr, "  DFlash-2: weights=%.2f GiB, kv=%.2f GiB, n_draft=%d\n",
                         engine.dflash_weight_bytes() / glimmer::kGiB, engine.dflash_kv_bytes() / glimmer::kGiB,
                         engine.dflash_n_draft());
        }
        if (engine.ram_cache_cap_bytes() > 0) {
            std::fprintf(stderr, "  RAM KV pool: %.1f GiB max (double-buffered 32 MiB pinned DMA)\n",
                         engine.ram_cache_cap_bytes() / glimmer::kGiB);
        }

        std::unique_ptr<glimmer::VisionEncoder> vision;
        if (!mmproj_path.empty()) {
            vision = std::make_unique<glimmer::VisionEncoder>(mmproj_path, vopt);
            std::fprintf(stderr, "  Vision: GPU %d, weights=%.2f GiB, %d layers, max_tokens=%d (loaded in %.2f s)\n",
                         vision->device(), vision->vram_bytes() / glimmer::kGiB, vision->n_layers(),
                         vision->max_tokens(), vision->load_seconds());
        }

        if (bench_mode) {
            const auto depths = parse_int_list(depths_str);
            std::printf("| context | pp%d (tok/s) | tg%d (tok/s) | kv_used |\n", bench_pp, bench_tg);
            std::printf("|--------:|--------------:|--------------:|--------:|\n");
            glimmer::SampleParams greedy_p;
            greedy_p.temperature = 0.0f;

            // Warmup graphs once
            {
                std::vector<int32_t> w = {cfg.bos_token_id, 100, 200, 300};
                engine.reset();
                engine.prefill(w);
                int32_t t = engine.sample_current(greedy_p, true);
                engine.step_and_sample(t, greedy_p, true);
            }

            // Fill context progressively across ascending depths!
            std::vector<int32_t> seq;
            seq.reserve(static_cast<size_t>(engine.max_ctx()));
            engine.reset();

            for (int depth : depths) {
                if (depth + bench_pp + bench_tg > engine.max_ctx()) {
                    std::fprintf(stderr, "skipping depth %d (exceeds max_ctx %d)\n", depth, engine.max_ctx());
                    continue;
                }
                // Build deterministic filler tokens up to `depth`
                while (static_cast<int>(seq.size()) < depth) {
                    const int32_t idx = static_cast<int32_t>(seq.size());
                    seq.push_back(idx == 0 ? cfg.bos_token_id : (1000 + (idx * 2654435761u) % 50000));
                }
                if (depth > engine.kv_len()) {
                    const auto t_fill = clock_t_::now();
                    engine.prefill(seq);
                    std::fprintf(stderr, "  [filled to %d in %.2f s]\n", depth, secs_since(t_fill));
                } else if (depth == 0) {
                    engine.reset();
                    seq.clear();
                }

                // Append bench_pp tokens and time prefill
                std::vector<int32_t> pp_seq = seq;
                for (int i = 0; i < bench_pp; ++i) {
                    const int32_t idx = static_cast<int32_t>(pp_seq.size());
                    pp_seq.push_back(idx == 0 ? cfg.bos_token_id : (2000 + (idx * 1103515245u) % 50000));
                }
                const auto t_pp0 = clock_t_::now();
                engine.prefill(pp_seq);
                const double pp_s   = secs_since(t_pp0);
                const double pp_tps = bench_pp / pp_s;

                // Time bench_tg decode tokens
                int32_t    tok_id = engine.sample_current(greedy_p, true);
                const auto t_tg0  = clock_t_::now();
                for (int i = 0; i < bench_tg; ++i) {
                    tok_id = engine.step_and_sample(tok_id, greedy_p, true);
                }
                const double tg_s   = secs_since(t_tg0);
                const double tg_tps = bench_tg / tg_s;

                std::printf("| %7d | %13.2f | %13.2f | %7d |\n", depth, pp_tps, tg_tps, engine.kv_len());
                std::fflush(stdout);

                // Keep pp_seq as base for next depth (rewind away the tg tokens on next prefill; since bench_tg <= 2048, SWA prefix stays intact!)
                seq = std::move(pp_seq);
            }
            return 0;
        }

        // Token-based or prompt-based single run / parity dump
        std::vector<int32_t>             input_ids;
        std::vector<float>               mm_embd_buf;
        std::vector<int32_t>             mm_idx_buf;
        glimmer::Engine::MultimodalInput mm_input;
        bool                             has_mm = false;

        if (!token_file.empty()) {
            std::ifstream     in(token_file);
            std::stringstream ss;
            ss << in.rdbuf();
            input_ids = parse_token_list(ss.str());
        } else if (!tokens_str.empty()) {
            input_ids = parse_token_list(tokens_str);
        } else if (!prompt.empty()) {
            if (raw_mode) {
                input_ids.push_back(cfg.bos_token_id);
                tok.encode_append(prompt, true, input_ids);
            } else {
                glimmer::Json msg = glimmer::Json::object();
                msg.set("role", "user");
                if (cli_images.empty()) {
                    msg.set("content", prompt);
                } else {
                    if (!vision) throw std::runtime_error("--image requires --mmproj");
                    glimmer::Json parts = glimmer::Json::array();
                    for (const std::string& img_url : cli_images) {
                        glimmer::Json p = glimmer::Json::object();
                        p.set("type", "image_url");
                        p.set("image_url", img_url);
                        parts.push(std::move(p));
                    }
                    glimmer::Json tp = glimmer::Json::object();
                    tp.set("type", "text");
                    tp.set("text", prompt);
                    parts.push(std::move(tp));
                    msg.set("content", std::move(parts));
                }
                glimmer::Json arr = glimmer::Json::array();
                arr.push(std::move(msg));
                glimmer::ChatRequest creq;
                creq.messages         = &arr;
                creq.reasoning_effort = scfg.default_reasoning_effort;
                const std::string rendered = glimmer::render_muse_chat(creq);
                const auto        raw_ids  = tok.encode(rendered, true);
                if (cli_images.empty()) {
                    input_ids = raw_ids;
                } else {
                    std::vector<glimmer::EncodedImage> encoded;
                    for (const std::string& img_url : cli_images) {
                        encoded.push_back(vision->encode_url(img_url, true));
                    }
                    const int32_t img_start_id = tok.special_id("<|image_start|>");
                    const int32_t patch_id     = tok.special_id("<|patch|>");
                    const int32_t img_end_id   = tok.special_id("<|image_end|>");
                    const int     E            = static_cast<int>(cfg.n_embd);
                    size_t        img_cursor   = 0;
                    for (int32_t tid : raw_ids) {
                        if (tid == patch_id && img_cursor < encoded.size()) {
                            const auto& im       = encoded[img_cursor++];
                            if (img_start_id >= 0) {
                                input_ids.push_back(img_start_id);
                                mm_idx_buf.push_back(-1);
                            }
                            const int start    = static_cast<int>(input_ids.size());
                            const int n_vis    = im.n_tokens();
                            const int base_row = static_cast<int>(mm_embd_buf.size() / static_cast<size_t>(E));
                            mm_embd_buf.insert(mm_embd_buf.end(), im.embd.begin(), im.embd.end());
                            for (int k = 0; k < n_vis; ++k) {
                                input_ids.push_back(patch_id);
                                mm_idx_buf.push_back(base_row + k);
                            }
                            mm_input.spans.push_back({start, n_vis, im.hash});
                            if (img_end_id >= 0) {
                                input_ids.push_back(img_end_id);
                                mm_idx_buf.push_back(-1);
                            }
                        } else {
                            input_ids.push_back(tid);
                            mm_idx_buf.push_back(-1);
                        }
                    }
                    mm_input.img_embd = mm_embd_buf;
                    mm_input.img_idx  = mm_idx_buf;
                    has_mm            = true;
                }
            }
        } else {
            print_usage();
            return 2;
        }

        std::unique_ptr<glimmer::Dumper> dumper;
        if (!dump_dir.empty()) {
            dumper = std::make_unique<glimmer::Dumper>(dump_dir, dump_filters);
        }

        std::vector<float> all_lgt;
        const auto         t_pre = clock_t_::now();
        engine.prefill(input_ids, dumper.get(), all_logits, all_logits ? &all_lgt : nullptr,
                       has_mm ? &mm_input : nullptr);
        const double pre_s = secs_since(t_pre);

        if (dumper) {
            dumper->write();
            if (all_logits) {
                glimmer::write_npy_f32(std::filesystem::path(dump_dir) / "logits.npy", all_lgt.data(),
                                       {static_cast<int64_t>(input_ids.size()), static_cast<int64_t>(cfg.n_vocab)});
            } else {
                std::vector<float> lgt;
                engine.copy_logits(lgt);
                glimmer::write_npy_f32(std::filesystem::path(dump_dir) / "logits.npy", lgt.data(),
                                       {1, static_cast<int64_t>(cfg.n_vocab)});
            }
            std::fprintf(stderr, "Dumped parity tensors/logits (%zu tokens) to %s in %.2f s\n", input_ids.size(),
                         dump_dir.c_str(), pre_s);
            if (max_tokens == 0) return 0;
        }

        glimmer::SampleParams sp;
        sp.temperature = temp_set ? cli_temp : 0.0f;
        sp.top_k       = scfg.default_top_k;
        sp.top_p       = scfg.default_top_p;
        sp.min_p       = scfg.default_min_p;
        const bool greedy = sp.temperature <= 0.0f;

        int32_t              next_tok = engine.sample_current(sp, greedy);
        const auto           t_dec    = clock_t_::now();
        int                  n_gen    = 0;
        std::vector<int32_t> batch_toks;
        engine.reset_dflash_stats();
        while (n_gen < max_tokens) {
            if (next_tok == cfg.eos_token_id || next_tok == cfg.eot_token_id) break;
            ++n_gen;
            const std::string& piece = tok.token_bytes(next_tok);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            if (n_gen >= max_tokens) break;
            if (engine.has_dflash()) {
                engine.step_dflash(next_tok, sp, greedy, batch_toks);
                bool stopped = false;
                for (size_t i = 0; i + 1 < batch_toks.size() && n_gen < max_tokens; ++i) {
                    const int32_t bt = batch_toks[i];
                    if (bt == cfg.eos_token_id || bt == cfg.eot_token_id) {
                        stopped = true;
                        break;
                    }
                    ++n_gen;
                    const std::string& bp = tok.token_bytes(bt);
                    std::fwrite(bp.data(), 1, bp.size(), stdout);
                }
                std::fflush(stdout);
                if (stopped || n_gen >= max_tokens) break;
                next_tok = batch_toks.back();
            } else {
                next_tok = engine.step_and_sample(next_tok, sp, greedy);
            }
        }
        const double dec_s = secs_since(t_dec);
        if (engine.has_dflash() && engine.dflash_steps() > 0) {
            const double avg_tok =
                static_cast<double>(engine.dflash_accepted() + engine.dflash_steps()) / engine.dflash_steps();
            std::fprintf(stderr,
                         "\n[perf] prefill %zu tok in %.2f s (%.1f t/s) | decode %d tok in %.2f s (%.2f t/s) "
                         "| dflash: %llu steps, avg %.2f tok/step (accept %.1f%%)\n",
                         input_ids.size(), pre_s, input_ids.size() / std::max(pre_s, 1e-9), n_gen, dec_s,
                         n_gen / std::max(dec_s, 1e-9), static_cast<unsigned long long>(engine.dflash_steps()),
                         avg_tok,
                         engine.dflash_drafted() > 0
                             ? 100.0 * static_cast<double>(engine.dflash_accepted()) / engine.dflash_drafted()
                             : 0.0);
        } else {
            std::fprintf(stderr, "\n[perf] prefill %zu tok in %.2f s (%.1f t/s) | decode %d tok in %.2f s (%.2f t/s)\n",
                         input_ids.size(), pre_s, input_ids.size() / std::max(pre_s, 1e-9), n_gen, dec_s,
                         n_gen / std::max(dec_s, 1e-9));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
