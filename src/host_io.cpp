#include "host_io.h"

#include "common.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

namespace glimmer {

std::string win32_error_string(unsigned long code) {
    char*       buf = nullptr;
    const DWORD n   = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg = n ? std::string(buf, n) : std::string("unknown error");
    if (buf) {
        LocalFree(buf);
    }
    while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r' || msg.back() == ' ' || msg.back() == '.')) {
        msg.pop_back();
    }
    return strfmt("%s (%lu)", msg.c_str(), code);
}

HostAllocation::HostAllocation(size_t bytes) : size_(bytes) {
    if (bytes == 0) {
        return;
    }
    ptr_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!ptr_) {
        throw std::runtime_error(strfmt("VirtualAlloc of %.2f GiB failed: %s", bytes / kGiB,
                                        win32_error_string(GetLastError()).c_str()));
    }
}

HostAllocation::~HostAllocation() {
    if (ptr_) {
        VirtualFree(ptr_, 0, MEM_RELEASE);
    }
}

HostAllocation::HostAllocation(HostAllocation&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_  = nullptr;
    o.size_ = 0;
}

HostAllocation& HostAllocation::operator=(HostAllocation&& o) noexcept {
    if (this != &o) {
        if (ptr_) {
            VirtualFree(ptr_, 0, MEM_RELEASE);
        }
        ptr_    = o.ptr_;
        size_   = o.size_;
        o.ptr_  = nullptr;
        o.size_ = 0;
    }
    return *this;
}

namespace {
constexpr uint64_t kAlign = 4096; // a multiple of every NVMe/SATA logical sector size
}

AlignedFileRange align_file_range(uint64_t offset, uint64_t size) {
    AlignedFileRange r;
    r.begin    = offset & ~(kAlign - 1);
    r.end      = (offset + size + kAlign - 1) & ~(kAlign - 1);
    r.want_end = offset + size;
    r.lead     = static_cast<size_t>(offset - r.begin);
    return r;
}

double read_unbuffered(const std::filesystem::path& path, const AlignedFileRange& r, uint8_t* dst, int threads,
                       uint64_t chunk_bytes) {
    const uint64_t file_size = std::filesystem::file_size(path);
    if (r.begin % kAlign != 0 || r.end % kAlign != 0 || r.want_end <= r.begin || r.want_end > r.end ||
        r.want_end > file_size || reinterpret_cast<uintptr_t>(dst) % kAlign != 0) {
        throw std::runtime_error(strfmt("read_unbuffered: bad range [%llu, %llu) of %s (%llu bytes)",
                                        static_cast<unsigned long long>(r.begin),
                                        static_cast<unsigned long long>(r.want_end), path.string().c_str(),
                                        static_cast<unsigned long long>(file_size)));
    }

    const uint64_t chunk     = std::clamp<uint64_t>(chunk_bytes & ~(kAlign - 1), kAlign, 1ull << 30);
    const uint64_t n_chunks  = (r.bytes() + chunk - 1) / chunk;
    const int      n_threads = static_cast<int>(std::clamp<uint64_t>(static_cast<uint64_t>(std::max(threads, 1)), 1, n_chunks));

    std::atomic<uint64_t> next{0};
    std::atomic<bool>     failed{false};
    std::mutex            error_mutex;
    std::string           error;
    auto fail = [&](std::string msg) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!failed.exchange(true)) {
            error = std::move(msg);
        }
    };

    // one handle per thread: the I/O manager serializes requests on a synchronous handle
    auto worker = [&]() {
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            fail(strfmt("cannot open %s: %s", path.string().c_str(), win32_error_string(GetLastError()).c_str()));
            return;
        }
        while (!failed.load(std::memory_order_relaxed)) {
            const uint64_t k = next.fetch_add(1, std::memory_order_relaxed);
            if (k >= n_chunks) {
                break;
            }
            const uint64_t pos  = r.begin + k * chunk; // < want_end <= file_size
            const uint64_t len  = std::min(chunk, r.end - pos);
            const uint64_t need = std::min(len, r.want_end - pos);
            OVERLAPPED     ov{};
            ov.Offset     = static_cast<DWORD>(pos);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            DWORD got     = 0;
            if (!ReadFile(h, dst + (pos - r.begin), static_cast<DWORD>(len), &got, &ov)) {
                fail(strfmt("read of %s at %llu failed: %s", path.string().c_str(),
                            static_cast<unsigned long long>(pos), win32_error_string(GetLastError()).c_str()));
                break;
            }
            if (got < need) {
                fail(strfmt("short read of %s at %llu: %lu of %llu bytes", path.string().c_str(),
                            static_cast<unsigned long long>(pos), static_cast<unsigned long>(got),
                            static_cast<unsigned long long>(need)));
                break;
            }
        }
        CloseHandle(h);
    };

    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads));
        for (int i = 0; i < n_threads; ++i) {
            pool.emplace_back(worker);
        }
        for (auto& t : pool) {
            t.join();
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (failed) {
        throw std::runtime_error(error);
    }
    return seconds;
}

FileRange::FileRange(const std::filesystem::path& path, uint64_t offset, uint64_t size, int threads) {
    const AlignedFileRange r = align_file_range(offset, size);
    alloc_   = HostAllocation(static_cast<size_t>(r.bytes()));
    lead_    = r.lead;
    size_    = size;
    seconds_ = read_unbuffered(path, r, alloc_.data(), threads);
}

} // namespace glimmer
