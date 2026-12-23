#include "dumper.h"

#include "common.h"
#include "cuda_util.h"
#include "npy.h"

namespace glimmer {

Dumper::Dumper(std::filesystem::path dir, const std::vector<std::string>& filters) : dir_(std::move(dir)) {
    for (const std::string& f : filters) {
        filters_.emplace_back(f, std::regex::optimize);
    }
    std::filesystem::create_directories(dir_);
}

bool Dumper::wants(const std::string& name) const {
    for (const auto& re : filters_) {
        if (std::regex_search(name, re)) {
            return true;
        }
    }
    return false;
}

void Dumper::add(const std::string& name, const float* dev, const std::vector<int64_t>& row_shape, cudaStream_t stream,
                 int64_t n_rows) {
    if (!wants(name)) {
        return;
    }
    Entry& e = entries_[name];
    if (e.rows == 0) {
        e.row_shape = row_shape;
        e.row_elems = 1;
        for (int64_t d : row_shape) e.row_elems *= d;
    } else if (e.row_shape != row_shape) {
        throw std::runtime_error("dump " + name + " changed shape between tokens");
    }
    const size_t off = e.data.size();
    const size_t n   = static_cast<size_t>(e.row_elems * n_rows);
    e.data.resize(off + n);
    CUDA_CHECK(cudaMemcpyAsync(e.data.data() + off, dev, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    e.rows += n_rows;
}

void Dumper::write() const {
    for (const auto& [name, e] : entries_) {
        std::vector<int64_t> shape = {e.rows};
        shape.insert(shape.end(), e.row_shape.begin(), e.row_shape.end());
        write_npy_f32(dir_ / (name + ".npy"), e.data.data(), shape);
    }
}

} // namespace glimmer
