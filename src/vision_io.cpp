#include "vision.h"

#include "common.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include <windows.h>
#include <wincodec.h>
#include <winhttp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer {

uint64_t hash_bytes64(std::span<const uint8_t> bytes) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : bytes) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<uint8_t> base64_decode(std::string_view b64) {
    static constexpr int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    uint32_t acc  = 0;
    int      bits = 0;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        const int8_t v = kTable[c];
        if (v < 0) throw std::runtime_error("invalid base64 character in image data URI");
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

namespace {

bool decode_wic(std::span<const uint8_t> bytes, RgbImage& out) {
    const HRESULT hr_co  = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool    uninit = (hr_co == S_OK || hr_co == S_FALSE);
    struct CoGuard {
        bool u;
        ~CoGuard() {
            if (u) CoUninitialize();
        }
    } cg{uninit};

    IWICImagingFactory* factory = nullptr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)))) {
        return false;
    }
    IWICStream*            stream  = nullptr;
    IWICBitmapDecoder*     decoder = nullptr;
    IWICBitmapFrameDecode* frame   = nullptr;
    IWICFormatConverter*   conv    = nullptr;
    bool                   ok      = false;
    do {
        if (FAILED(factory->CreateStream(&stream))) break;
        if (FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()), static_cast<DWORD>(bytes.size()))))
            break;
        if (FAILED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder))) break;
        if (FAILED(decoder->GetFrame(0, &frame))) break;
        UINT w = 0, h = 0;
        if (FAILED(frame->GetSize(&w, &h)) || w == 0 || h == 0) break;
        if (FAILED(factory->CreateFormatConverter(&conv))) break;
        if (FAILED(conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0,
                                    WICBitmapPaletteTypeCustom)))
            break;
        out.width  = static_cast<int>(w);
        out.height = static_cast<int>(h);
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        if (FAILED(conv->CopyPixels(nullptr, w * 3, static_cast<UINT>(out.rgb.size()), out.rgb.data()))) break;
        ok = true;
    } while (false);

    if (conv) conv->Release();
    if (frame) frame->Release();
    if (decoder) decoder->Release();
    if (stream) stream->Release();
    if (factory) factory->Release();
    return ok;
}

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) throw std::runtime_error("invalid UTF-8 in image URL");
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::vector<uint8_t> http_get(std::string_view url) {
    constexpr size_t   kMaxImageBytes = 64 * 1024 * 1024;
    const std::wstring wurl           = utf8_to_wide(url);
    URL_COMPONENTS     uc{};
    uc.dwStructSize      = sizeof(uc);
    uc.dwSchemeLength    = static_cast<DWORD>(-1);
    uc.dwHostNameLength  = static_cast<DWORD>(-1);
    uc.dwUrlPathLength   = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        throw std::runtime_error("invalid image URL");
    }
    const bool is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    if (!is_https && uc.nScheme != INTERNET_SCHEME_HTTP) {
        throw std::runtime_error("image URL must be data:, http://, or https://");
    }
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring       path(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (path.empty()) path = L"/";

    HINTERNET hSession = WinHttpOpen(L"glimmer/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                     WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) throw std::runtime_error("WinHttpOpen failed");
    struct HGuard {
        HINTERNET h;
        ~HGuard() {
            if (h) WinHttpCloseHandle(h);
        }
    } g1{hSession};
    WinHttpSetTimeouts(hSession, 10000, 10000, 15000, 30000);
    HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), uc.nPort, 0);
    if (!hConnect) throw std::runtime_error("failed to connect to image host");
    HGuard    g2{hConnect};
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES, is_https ? WINHTTP_FLAG_SECURE : 0);
    if (!hReq) throw std::runtime_error("WinHttpOpenRequest failed");
    HGuard g3{hReq};
    if (!WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hReq, nullptr)) {
        throw std::runtime_error("failed to fetch image URL");
    }
    DWORD status = 0, status_sz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                        &status, &status_sz, WINHTTP_NO_HEADER_INDEX);
    if (status < 200 || status >= 300) {
        throw std::runtime_error(strfmt("image URL returned HTTP %lu", static_cast<unsigned long>(status)));
    }
    std::vector<uint8_t> out;
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hReq, &avail)) throw std::runtime_error("WinHttpQueryDataAvailable failed");
        if (avail == 0) break;
        if (out.size() + avail > kMaxImageBytes) throw std::runtime_error("image download exceeds 64 MB limit");
        const size_t off = out.size();
        out.resize(off + avail);
        DWORD read = 0;
        if (!WinHttpReadData(hReq, out.data() + off, avail, &read)) {
            throw std::runtime_error("WinHttpReadData failed");
        }
        out.resize(off + read);
    }
    if (out.empty()) throw std::runtime_error("image URL returned empty body");
    return out;
}

// Pillow-compatible separable Lanczos-3 resampling (bit-identical to llama.cpp RESIZE_ALGO_LANCZOS).
RgbImage resize_pillow_lanczos(const RgbImage& src, int target_w, int target_h) {
    if (src.width == target_w && src.height == target_h) return src;
    constexpr int    kPrecBits = 22;
    constexpr double kPi       = 3.141592653589793238462643383279502884;
    auto             sinc      = [](double v) -> double {
        if (v == 0.0) return 1.0;
        const double pv = v * kPi;
        return std::sin(pv) / pv;
    };
    auto lanczos = [&](double x) -> double {
        if (-3.0 <= x && x < 3.0) return sinc(x) * sinc(x / 3.0);
        return 0.0;
    };
    auto clip8 = [](int v) -> uint8_t { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); };

    auto precompute = [&](int in_sz, int out_sz, std::vector<int>& bounds, std::vector<int32_t>& weights) -> int {
        const double        scale       = static_cast<double>(in_sz) / out_sz;
        const double        filterscale = scale < 1.0 ? 1.0 : scale;
        const double        support     = 3.0 * filterscale;
        const int           ksize       = static_cast<int>(std::ceil(support)) * 2 + 1;
        std::vector<double> pre(static_cast<size_t>(out_sz) * ksize, 0.0);
        bounds.resize(static_cast<size_t>(out_sz) * 2);
        for (int xx = 0; xx < out_sz; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double ss     = 1.0 / filterscale;
            const int    xmin   = std::max(0, static_cast<int>(center - support + 0.5));
            const int    xmax   = std::min(in_sz, static_cast<int>(center + support + 0.5));
            const int    xcnt   = xmax - xmin;
            double       ww     = 0.0;
            for (int x = 0; x < xcnt; ++x) {
                const double w = lanczos((x + xmin - center + 0.5) * ss);
                pre[static_cast<size_t>(xx) * ksize + x] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xcnt; ++x) pre[static_cast<size_t>(xx) * ksize + x] /= ww;
            }
            bounds[xx * 2 + 0] = xmin;
            bounds[xx * 2 + 1] = xcnt;
        }
        weights.resize(static_cast<size_t>(out_sz) * ksize);
        const double fxp_scale = std::ldexp(1.0, kPrecBits);
        for (size_t i = 0; i < pre.size(); ++i) {
            weights[i] = static_cast<int32_t>(pre[i] * fxp_scale + (pre[i] < 0.0 ? -0.5 : 0.5));
        }
        return ksize;
    };

    std::vector<uint8_t> horiz;
    const uint8_t*       mid_ptr = src.rgb.data();
    const int            mid_w   = target_w;
    if (src.width != target_w) {
        std::vector<int>     hb;
        std::vector<int32_t> hw;
        const int            hk = precompute(src.width, target_w, hb, hw);
        horiz.resize(static_cast<size_t>(target_w) * src.height * 3);
        for (int yy = 0; yy < src.height; ++yy) {
            const uint8_t* srow = src.rgb.data() + static_cast<size_t>(yy) * src.width * 3;
            uint8_t*       drow = horiz.data() + static_cast<size_t>(yy) * target_w * 3;
            for (int xx = 0; xx < target_w; ++xx) {
                const int      xmin = hb[xx * 2 + 0], xcnt = hb[xx * 2 + 1];
                const int32_t* k    = hw.data() + static_cast<size_t>(xx) * hk;
                const uint8_t* p    = srow + static_cast<size_t>(xmin) * 3;
                int32_t        s0 = 1 << (kPrecBits - 1), s1 = s0, s2 = s0;
                for (int x = 0; x < xcnt; ++x) {
                    const int32_t w = k[x];
                    s0 += p[x * 3 + 0] * w;
                    s1 += p[x * 3 + 1] * w;
                    s2 += p[x * 3 + 2] * w;
                }
                drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
                drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
                drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
            }
        }
        mid_ptr = horiz.data();
    }

    RgbImage dst;
    dst.width  = target_w;
    dst.height = target_h;
    if (src.height == target_h) {
        dst.rgb = std::move(horiz);
        return dst;
    }
    std::vector<int>     vb;
    std::vector<int32_t> vw;
    const int            vk = precompute(src.height, target_h, vb, vw);
    dst.rgb.resize(static_cast<size_t>(target_w) * target_h * 3);
    for (int yy = 0; yy < target_h; ++yy) {
        const int      ymin = vb[yy * 2 + 0], ycnt = vb[yy * 2 + 1];
        const int32_t* k    = vw.data() + static_cast<size_t>(yy) * vk;
        uint8_t*       drow = dst.rgb.data() + static_cast<size_t>(yy) * target_w * 3;
        for (int xx = 0; xx < target_w; ++xx) {
            int32_t s0 = 1 << (kPrecBits - 1), s1 = s0, s2 = s0;
            for (int y = 0; y < ycnt; ++y) {
                const int32_t  w = k[y];
                const uint8_t* p = mid_ptr + (static_cast<size_t>(ymin + y) * mid_w + xx) * 3;
                s0 += p[0] * w;
                s1 += p[1] * w;
                s2 += p[2] * w;
            }
            drow[xx * 3 + 0] = clip8(s0 >> kPrecBits);
            drow[xx * 3 + 1] = clip8(s1 >> kPrecBits);
            drow[xx * 3 + 2] = clip8(s2 >> kPrecBits);
        }
    }
    return dst;
}

} // namespace

RgbImage decode_image_bytes(std::span<const uint8_t> bytes) {
    if (bytes.empty()) throw std::runtime_error("empty image payload");
    int      w = 0, h = 0, comp = 0;
    uint8_t* data = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 3);
    if (data != nullptr) {
        RgbImage img;
        img.width  = w;
        img.height = h;
        img.rgb.assign(data, data + static_cast<size_t>(w) * h * 3);
        stbi_image_free(data);
        return img;
    }
    RgbImage img;
    if (decode_wic(bytes, img)) return img;
    const char* reason = stbi_failure_reason();
    throw std::runtime_error(strfmt("failed to decode image (%s)", reason ? reason : "unsupported format"));
}

std::vector<uint8_t> fetch_image_url(std::string_view url, bool allow_file) {
    if (url.empty()) throw std::runtime_error("empty image URL");
    if (url.starts_with("data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos) throw std::runtime_error("malformed data: URI (missing comma)");
        const std::string_view meta = url.substr(0, comma);
        const std::string_view body = url.substr(comma + 1);
        if (meta.find(";base64") != std::string_view::npos) return base64_decode(body);
        return std::vector<uint8_t>(body.begin(), body.end());
    }
    if (url.starts_with("http://") || url.starts_with("https://")) return http_get(url);
    if (allow_file) {
        std::string path(url);
        if (path.starts_with("file:///")) path = path.substr(8);
        else if (path.starts_with("file://")) path = path.substr(7);
        std::ifstream f(std::filesystem::path(utf8_to_wide(path)), std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open image file: " + path);
        const std::streamsize sz = f.tellg();
        if (sz <= 0) throw std::runtime_error("empty image file: " + path);
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            throw std::runtime_error("failed reading image file: " + path);
        }
        return buf;
    }
    throw std::runtime_error("unsupported image URL scheme (expected data:..., http://, or https://)");
}

// Replicates transformers' get_aspect_ratio_preserving_size / llama.cpp muse_glimmer_grid_size exactly
RgbImage VisionEncoder::resize_for_glimmer(const RgbImage& src, int& out_grid_w, int& out_grid_h) const {
    if (src.width <= 0 || src.height <= 0) throw std::runtime_error("invalid image dimensions");
    const int    patch_hw = patch_size_ * merge_size_; // 28
    double       i_nph    = static_cast<double>(src.height) / patch_hw;
    double       i_npw    = static_cast<double>(src.width) / patch_hw;
    const double ratio    = i_nph > 0.0 ? (i_npw / i_nph) : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens_)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens_) / ratio);
        i_npw = i_nph * ratio;
    }
    const int    hs[2]     = {static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph))};
    const int    ws[2]     = {static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw))};
    const double target_ar = static_cast<double>(src.height) / static_cast<double>(src.width);
    int          best_nph  = -1;
    int          best_npw  = -1;
    double       best_d    = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens_) continue;
            const double d             = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int    n_tokens      = nph * npw;
            const int    best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d   = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }
    out_grid_w = best_npw * merge_size_;
    out_grid_h = best_nph * merge_size_;
    return resize_pillow_lanczos(src, best_npw * patch_hw, best_nph * patch_hw);
}

} // namespace glimmer
