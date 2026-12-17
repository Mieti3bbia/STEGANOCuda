#include "stegano/execution/config.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace stegano::execution {

std::uint64_t checked_product(std::uint64_t a, std::uint64_t b, const char* field) {
    if (b && a > UINT64_MAX / b) {
        throw std::overflow_error(std::string(field) + " product exceeds 64 bits");
    }
    return a * b;
}

std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b, const char* field) {
    if (a > UINT64_MAX - b) {
        throw std::overflow_error(std::string(field) + " sum exceeds 64 bits");
    }
    return a + b;
}

namespace {

std::uint64_t ceil_div(std::uint64_t n, std::uint64_t d) {
    return n / d + (n % d != 0);
}

void bound(std::uint64_t value, std::uint64_t max, const char* field) {
    if (!value || value > max) {
        throw std::invalid_argument(std::string(field) + " requested " + std::to_string(value) +
                                    ", expected 1.." + std::to_string(max));
    }
}

bool shared_fits(Launch& p, const DeviceLimits& d, std::uint64_t threads, bool fixed) {
    const auto& t = p.tuning;
    std::uint64_t slots{};
    if (t.aggregation == Aggregation::block || t.aggregation == Aggregation::partial) {
        slots = checked_product(256ULL + t.padding, t.replicas, "shared histogram slots");
    } else if (t.reduction == Reduction::shared) {
        slots = checked_product(threads, p.kernel == Kernel::rs ? 12 : 5, "reduction slots");
    }
    p.required_bytes = checked_product(slots, 8, "shared bytes");
    p.dynamic_bytes = t.requested_bytes ? t.requested_bytes : p.required_bytes;
    const auto budget = t.requested_bytes ? std::max(d.shared_bytes, d.optin_shared_bytes) : d.shared_bytes;
    const auto max = std::min(p.limits.max_dynamic_bytes, budget - p.limits.static_shared_bytes);
    if (p.dynamic_bytes >= p.required_bytes && p.dynamic_bytes <= max) return true;
    if (!fixed && t.reduction == Reduction::shared && t.requested_bytes <= max) return false;
    throw std::invalid_argument("dynamic shared bytes " + std::to_string(p.dynamic_bytes) +
        ", required " + std::to_string(p.required_bytes) + ", supported up to " + std::to_string(max));
}

void resolve_block(Launch& plan, const std::optional<BlockChoice>& request,
                   const DeviceLimits& device, const DynamicResidency& resident_blocks) {
    plan.automatic_block = !request;
    const auto max = std::min(device.threads_per_block, plan.limits.threads_per_block);
    auto& block = plan.block;
    if (request) {
        block = request->dimensions;
        if (request->warps) {
            const auto threads = checked_product(request->warps, device.warp_size, "warp request");
            bound(threads, max, "threads from --warps-per-block");
            block = {static_cast<std::uint32_t>(threads)};
        }
    } else {
        block = plan.spatial ? Shape{16, 16} : Shape{256};
        block.x = std::min(block.x, device.block.x);
        block.y = std::min(block.y, device.block.y);
    }
    bound(block.x, device.block.x, "blockDim.x");
    bound(block.y, plan.spatial ? device.block.y : 1, "blockDim.y");
    bound(block.z, 1, "blockDim.z");
    for (;;) {
        const auto size = checked_product(block.x, block.y, "threads per block");
        if (size <= max && shared_fits(plan, device, size, request || size == 1)) {
            const auto active = resident_blocks(static_cast<unsigned>(size), plan.dynamic_bytes);
            if (active) {
                plan.threads_per_block = size;
                plan.active_blocks_per_sm = active;
                break;
            }
        }
        if (request || size == 1) {
            bound(size, max, "threads per block (device/kernel limit)");
            throw std::invalid_argument("zero resident blocks for " + std::to_string(size) +
                                        " threads, reduce the block size");
        }
        auto& axis = block.x > block.y ? block.x : block.y;
        axis = (axis + 1U) / 2U;
    }
}

void resolve_grid(Launch& p, const GridChoice& choice, const DeviceLimits& device) {
    p.mode = choice.mode;
    const bool automatic = choice.mode == GridMode::automatic;
    const bool capped = choice.limit != 0;
    const auto& dims = choice.dimensions;
    if (choice.mode == GridMode::hybrid) {
        if (capped == p.spatial || (!capped && ((dims.x == 0) == (dims.y == 0)))) {
            throw std::invalid_argument("hybrid needs --grid-limit in 1d or one auto axis in 2d");
        }
    }
    bound(dims.z, 1, "gridDim.z");
    if (choice.mode == GridMode::manual) {
        bound(dims.x, device.grid.x, "gridDim.x");
        bound(dims.y, p.spatial ? device.grid.y : 1, "gridDim.y");
    }
    if (!p.spatial && dims.y != 1) {
        throw std::invalid_argument("gridDim.y must be 1 for 1d traversal");
    }

    const auto axis = [&](std::uint64_t extent, std::uint64_t block, unsigned requested,
                          unsigned limit, const char* field) {
        if (!automatic && !capped && requested) {
            bound(requested, limit, field);
            return requested;
        }
        if (!p.work_items) return 0U;
        const auto count = ceil_div(extent, block);
        p.limited_grid |= count > limit;
        return static_cast<unsigned>(std::min<std::uint64_t>(count, limit));
    };
    const auto max_x = capped ? std::min(device.grid.x, choice.limit) : device.grid.x;
    const auto& t = p.tuning;
    const auto span_x = t.tile_width ? t.tile_width : checked_product(p.block.x, t.elements, "block coverage");
    const auto span_y = t.tile_height ? t.tile_height : p.block.y;
    p.grid.x = axis(p.spatial ? p.columns : p.work_items, span_x, dims.x, max_x, "gridDim.x");
    p.grid.y = axis(p.spatial ? p.rows : 1, span_y, dims.y, device.grid.y, "gridDim.y");
    if (!p.work_items) {
        p.grid = {0, 0, 0};
        p.active_blocks_per_sm = 0;
        return;
    }
    p.blocks = checked_product(p.grid.x, p.grid.y, "blocks");
    p.threads = checked_product(p.blocks, p.threads_per_block, "launched threads");
    if (t.aggregation == Aggregation::partial) {
        p.partial_bytes = checked_product(p.blocks, 256 * 8, "partial histogram bytes");
    }
}

} // namespace

Launch resolve(const ExecutionConfig& config, Kernel kernel, std::uint64_t width,
               std::uint64_t height, const DeviceLimits& device, KernelLimits limits,
               const DynamicResidency& resident_blocks) try {
    if (!width || !height) throw std::invalid_argument("empty image");
    if (!device.warp_size || !device.grid.x || !device.grid.y ||
        device.threads_per_sm < device.warp_size || !resident_blocks) {
        throw std::invalid_argument("invalid device limits or missing residency query");
    }
    if (limits.static_shared_bytes > device.shared_bytes) {
        bound(limits.static_shared_bytes, device.shared_bytes, "static shared bytes");
    }
    const auto& local = config.overrides.at(static_cast<std::size_t>(kernel));
    // A dense merge has its own 1D domain, independent of the image grid.
    const KernelConfig merge_defaults;
    const auto& base = kernel == Kernel::merge ? merge_defaults : config.defaults;
    Launch p;
    p.kernel = kernel;
    p.limits = limits;
    p.spatial = local.spatial.value_or(base.spatial.value_or(false));
    if (config.backend == "cuda-optimized") {
        p.tuning = config.tuning.at(static_cast<std::size_t>(kernel));
        auto& t = p.tuning;
        if (kernel == Kernel::histogram && t.aggregation == Aggregation::none) t.aggregation = Aggregation::block;
        if ((kernel == Kernel::rs || kernel == Kernel::fidelity) && t.reduction == Reduction::none) {
            t.reduction = Reduction::shuffle;
        }
        if ((t.aggregation == Aggregation::warp || t.reduction == Reduction::shuffle) &&
            (device.warp_size != 32 || t.subgroup < 2 || t.subgroup > 32 || (t.subgroup & (t.subgroup - 1)))) {
            throw std::invalid_argument("warp operations require 32 lanes and power-of-two subgroups");
        }
        if (!t.elements || !t.replicas || (t.tile_width == 0) != (t.tile_height == 0) ||
            (t.tile_width && (!p.spatial || t.elements != 1)) || (kernel == Kernel::merge && p.spatial)) {
            throw std::invalid_argument("invalid tile, replication or traversal settings");
        }
    }
    p.columns = kernel == Kernel::rs ? width / 4 : width;
    p.rows = height;
    p.work_items = checked_product(p.columns, p.rows, "work items");
    resolve_block(p, local.block ? local.block : base.block, device, resident_blocks);
    p.reduced_block = p.automatic_block &&
                      (p.spatial ? (p.block.x != 16 || p.block.y != 16) : p.block.x != 256);
    resolve_grid(p, local.grid.value_or(base.grid.value_or(GridChoice{})), device);
    p.max_warps_per_sm = device.threads_per_sm / device.warp_size;
    p.warps_per_block = ceil_div(p.threads_per_block, device.warp_size);
    p.warps = checked_product(p.blocks, p.warps_per_block, "launched warps");
    p.lane_fill = static_cast<double>(p.threads_per_block) /
                  static_cast<double>(p.warps_per_block * device.warp_size);
    const auto active = checked_product(p.active_blocks_per_sm, p.warps_per_block, "active warps");
    if (active > p.max_warps_per_sm) throw std::invalid_argument("inconsistent occupancy query");
    p.active_warps_per_sm = static_cast<unsigned>(active);
    p.theoretical_occupancy = static_cast<double>(active) / p.max_warps_per_sm;
    return p;
} catch (const std::exception& e) {
    throw InvalidLaunch("device " + std::to_string(config.device) + ", kernel " +
                        name(kernel) + ": " + e.what());
}

Launch resolve(const ExecutionConfig& config, Kernel kernel, std::uint64_t width,
               std::uint64_t height, const DeviceLimits& device, KernelLimits limits,
               const Residency& resident_blocks) {
    if (!resident_blocks) throw InvalidLaunch("missing residency query");
    return resolve(config, kernel, width, height, device, limits,
        [&](unsigned threads, std::uint64_t) { return resident_blocks(threads); });
}

} // namespace stegano::execution
