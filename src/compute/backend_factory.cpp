#include "stegano/compute/cpu_serial_backend.hpp"

#include <stdexcept>

namespace stegano::compute {

std::unique_ptr<IComputeBackend> make_threaded_backend(execution::CpuConfig config);

#ifdef STEGANO_CUDA
std::unique_ptr<IComputeBackend> make_cuda_backend(const execution::ExecutionConfig& config);
#else
std::vector<execution::DeviceIdentity> visible_devices() {
    throw std::invalid_argument("CUDA batch unavailable in this CPU-only build. Configure with STEGANO_ENABLE_CUDA=ON");
}
#endif

std::unique_ptr<IComputeBackend> make_backend(std::string_view name) {
    return make_backend(execution::parse_config({{"--backend", std::string(name)}},
                                                execution::Operation::analyze));
}

std::unique_ptr<IComputeBackend> make_backend(const execution::ExecutionConfig& config) {
    // Each request owns a backend through the same interface. The serial CPU also serves as the
    // independent reference for counts. The threaded implementation receives only CPU options.
    if (config.backend == "cpu" || config.backend == "cpu-serial") {
        return std::make_unique<CpuSerialBackend>();
    }
    if (config.backend == "cpu-threaded") return make_threaded_backend(config.cpu);
    if (config.backend == "cuda-naive" || config.backend == "cuda-optimized") {
        // Both CUDA implementations share device selection and resource checks. The backend name
        // selects the kernels. Report an explicit CUDA request as an error if this is a CPU-only
        // build.
#ifdef STEGANO_CUDA
        return make_cuda_backend(config);
#else
        throw std::invalid_argument(config.backend + " unavailable in this CPU-only build. "
                                    "Configure with STEGANO_ENABLE_CUDA=ON");
#endif
    }
    throw std::invalid_argument("unknown backend: " + config.backend);
}

} // namespace stegano::compute
