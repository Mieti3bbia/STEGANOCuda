#include "stegano/compute/cpu_serial_backend.hpp"

#include <stdexcept>

namespace stegano::compute {

std::unique_ptr<IComputeBackend> make_backend(std::string_view name) {
    if (name == "cpu" || name == "cpu-serial") {
        return std::make_unique<CpuSerialBackend>();
    }
    throw std::invalid_argument("analysis backend unavailable, select cpu or cpu-serial");
}

} // namespace stegano::compute
