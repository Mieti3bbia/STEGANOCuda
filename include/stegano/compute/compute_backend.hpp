#pragma once

#include "stegano/domain/analysis.hpp"
#include "stegano/domain/image.hpp"

#include <memory>
#include <string_view>

namespace stegano::compute {

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual std::string_view name() const noexcept = 0;
    // Synchronous boundary. Counts are complete and available on the host.
    virtual domain::RawAnalysis analyze_raw(const domain::Image& image) = 0;
};

std::unique_ptr<IComputeBackend> make_backend(std::string_view name);

} // namespace stegano::compute
