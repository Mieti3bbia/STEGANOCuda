#include "stegano/compute/cpu_serial_backend.hpp"

#include <stdexcept>

namespace stegano::compute {

#ifdef STEGANO_CUDA
std::unique_ptr<IComputeBackend> make_cuda_backend(const execution::ExecutionConfig& config);
#endif

std::unique_ptr<IComputeBackend> make_backend(std::string_view name) {
    execution::ExecutionConfig config;
    config.backend = name;
    return make_backend(config);
}

std::unique_ptr<IComputeBackend> make_backend(const execution::ExecutionConfig& config) {
    if (config.backend == "cpu" || config.backend == "cpu-serial") {
        return std::make_unique<CpuSerialBackend>();
    }
    if (config.backend == "cuda-naive") {
#ifdef STEGANO_CUDA
        return make_cuda_backend(config);
#else
        throw std::invalid_argument("cuda-naive unavailable in this CPU-only build. "
                                    "Configure with STEGANO_ENABLE_CUDA=ON");
#endif
    }
    throw std::invalid_argument("unknown backend: " + config.backend);
}

} // namespace stegano::compute
