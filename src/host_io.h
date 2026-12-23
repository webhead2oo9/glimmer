#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace glimmer {

// Page-aligned, committed host memory (VirtualAlloc); movable, not copyable.
class HostAllocation {
public:
    HostAllocation() = default;
    explicit HostAllocation(size_t bytes);
    ~HostAllocation();
    HostAllocation(HostAllocation&& o) noexcept;
    HostAllocation& operator=(HostAllocation&& o) noexcept;
    HostAllocation(const HostAllocation&)            = delete;
    HostAllocation& operator=(const HostAllocation&) = delete;

    uint8_t* data() const { return ptr_; }
    size_t   size() const { return size_; }

private:
    uint8_t* ptr_  = nullptr;
    size_t   size_ = 0;
};

// Unbuffered file reads (FILE_FLAG_NO_BUFFERING) bypass the OS file cache, so a multi-GiB load
// neither duplicates the bytes in the standby list nor evicts other cached files. They need
// sector-aligned file offsets, sizes and buffer addresses: AlignedFileRange is the 4 KiB-aligned
// range enclosing the wanted bytes, which start `lead` bytes into it.
struct AlignedFileRange {
    uint64_t begin    = 0; // 4 KiB-aligned
    uint64_t end      = 0; // 4 KiB-aligned; may pass EOF by < 4 KiB
    uint64_t want_end = 0; // offset + size
    size_t   lead     = 0; // offset - begin

    uint64_t bytes() const { return end - begin; }
};

AlignedFileRange align_file_range(uint64_t offset, uint64_t size);

// Reads r into dst (4 KiB-aligned, at least r.bytes() long) with `threads` concurrent handles,
// `chunk_bytes` per request; returns the seconds taken. Throws if r is not inside the file.
double read_unbuffered(const std::filesystem::path& path, const AlignedFileRange& r, uint8_t* dst, int threads,
                       uint64_t chunk_bytes = 64ull << 20);

// Bytes [offset, offset + size) of a file, read with unbuffered I/O into page-aligned host memory.
class FileRange {
public:
    FileRange() = default;
    FileRange(const std::filesystem::path& path, uint64_t offset, uint64_t size, int threads);

    const uint8_t* data() const { return alloc_.data() + lead_; }
    uint64_t       size() const { return size_; }
    double         load_seconds() const { return seconds_; }

private:
    HostAllocation alloc_;
    size_t         lead_    = 0;
    uint64_t       size_    = 0;
    double         seconds_ = 0.0;
};

// Win32 error code -> message
std::string win32_error_string(unsigned long code);

} // namespace glimmer
