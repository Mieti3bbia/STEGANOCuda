#include "stegano/execution/config.hpp"

#include <algorithm>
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

void bound(std::uint64_t value, std::uint64_t max, const char* field) {
    if (!value || value > max) {
        throw std::invalid_argument(std::string(field) + " requested " + std::to_string(value) +
                                    ", expected 1.." + std::to_string(max));
    }
}

// Dynamic shared memory belongs to one block. A replicated histogram
// scales with the number of bins, a shared reduction with the thread count.
// Only the latter can fit a smaller budget by reducing an automatic block.
bool shared_fits(Launch& p, const DeviceLimits& d, std::uint64_t threads, bool fixed) {
    const auto& t = p.tuning;
    std::uint64_t slots{};
    if (t.shared_histogram()) {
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

// Decide blockDim before gridDim. An explicit block must fit as supplied.
// For an automatic block, halve the longer axis until at least one block
// can reside on an SM with this kernel's actual shared memory reservation.
void resolve_block(Launch& plan, const std::optional<BlockChoice>& request,
                   const DeviceLimits& device, const DynamicResidency& resident_blocks) {
    plan.automatic_block = !request;
    const Shape preferred = plan.spatial ? Shape{16, 16} : Shape{256};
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
        block = preferred;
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
                plan.reduced_block = plan.automatic_block &&
                                     (block.x != preferred.x || block.y != preferred.y);
                return;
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

// This is the single definition of the region covered by one block visit.
// A 16 x 16 block normally visits 16 x 16 items, or 32 x 16 when E = 2.
// Explicit tiles have their own dimensions, independent of the block.
Mapping make_mapping(const Launch& plan) {
    const auto& tuning = plan.tuning;
    const auto width = tuning.tile_width ? tuning.tile_width :
        checked_product(plan.block.x, tuning.elements, "block coverage");
    const auto height = tuning.tile_height ? tuning.tile_height : plan.block.y;
    return {plan.spatial ? plan.columns : plan.work_items, plan.spatial ? plan.rows : 1,
            width, height};
}

void validate_grid(const GridChoice& choice, bool spatial, const DeviceLimits& device) {
    const bool capped = choice.limit != 0;
    const auto& dims = choice.dimensions;
    if (choice.mode == GridMode::hybrid) {
        const bool one_auto_axis = (dims.x == 0) != (dims.y == 0);
        const bool valid = spatial ? (!capped && one_auto_axis) : capped;
        if (!valid) {
            throw std::invalid_argument("hybrid needs --grid-limit in 1d or one auto axis in 2d");
        }
    }
    bound(dims.z, 1, "gridDim.z");
    if (choice.mode == GridMode::manual) {
        bound(dims.x, device.grid.x, "gridDim.x");
        bound(dims.y, spatial ? device.grid.y : 1, "gridDim.y");
    }
    if (!spatial && dims.y != 1) {
        throw std::invalid_argument("gridDim.y must be 1 for 1d traversal");
    }
}

// An automatic axis normally launches one block per tile. A manual axis
// keeps its requested count. Mapping::visit handles any remaining tiles.
void resolve_grid(Launch& p, const GridChoice& choice, const DeviceLimits& device) {
    validate_grid(choice, p.spatial, device);
    p.mode = choice.mode;
    p.mapping = make_mapping(p);
    const auto axis = [&](std::uint64_t tiles, unsigned requested, unsigned limit, const char* field) {
        if (choice.mode != GridMode::automatic && !choice.limit && requested) {
            bound(requested, limit, field);
            return requested;
        }
        if (!p.work_items) return 0U;
        p.limited_grid |= tiles > limit;
        return static_cast<unsigned>(std::min<std::uint64_t>(tiles, limit));
    };
    const auto max_x = choice.limit ? std::min(device.grid.x, choice.limit) : device.grid.x;
    p.grid.x = axis(p.mapping.tiles_x(), choice.dimensions.x, max_x, "gridDim.x");
    p.grid.y = axis(p.mapping.tiles_y(), choice.dimensions.y, device.grid.y, "gridDim.y");
    // Images narrower than four pixels have no complete RS group. Keep a
    // report entry but never submit a kernel with a zero-sized grid.
    if (!p.work_items) {
        p.grid = {0, 0, 0};
        p.active_blocks_per_sm = 0;
        return;
    }
    p.blocks = checked_product(p.grid.x, p.grid.y, "blocks");
    if (p.tuning.schedule != TileSchedule::legacy) {
        if (p.tuning.schedule == TileSchedule::per_tile && p.blocks != p.mapping.tiles())
            throw InvalidLaunch("per-tile grid exceeds the device limit");
        if (p.blocks > UINT32_MAX || p.mapping.tiles() > UINT64_MAX - p.blocks)
            throw InvalidLaunch("tile queue or flattened block ID would overflow");
        if (p.tuning.trace_assignments && (p.mapping.tiles() > 1048576 || p.blocks > 1048576))
            throw InvalidLaunch("trace exceeds 1048576 tiles or blocks per kernel");
    }
    p.threads = checked_product(p.blocks, p.threads_per_block, "launched threads");
    if (p.tuning.aggregation == Aggregation::partial) {
        p.partial_bytes = checked_product(p.blocks, 256 * 8, "partial histogram bytes");
    }
}

void resolve_tuning(Launch& p, const ExecutionConfig& config, const DeviceLimits& device) {
    const auto kernel = p.kernel;
    p.tuning = config.tuning.at(static_cast<std::size_t>(kernel));
    auto& t = p.tuning;
    if (kernel == Kernel::histogram && t.aggregation == Aggregation::none) t.aggregation = Aggregation::block;
    if ((kernel == Kernel::rs || kernel == Kernel::fidelity) && t.reduction == Reduction::none) {
        t.reduction = Reduction::shuffle;
    }
    if (t.uses_subgroups() && (device.warp_size != 32 || !t.valid_subgroup())) {
        throw std::invalid_argument("warp operations require 32 lanes and power-of-two subgroups");
    }
    if (!t.elements || !t.replicas || (t.tile_width == 0) != (t.tile_height == 0) ||
        (t.tile_width && (!p.spatial || t.elements != 1)) || (kernel == Kernel::merge && p.spatial)) {
        throw std::invalid_argument("invalid tile, replication or traversal settings");
    }
}

// Theoretical residence on a single SM. A partial warp still occupies a
// full slot. The launch size alone cannot tell us measured occupancy.
void record_occupancy(Launch& p, const DeviceLimits& device) {
    p.max_warps_per_sm = device.threads_per_sm / device.warp_size;
    p.warps_per_block = p.threads_per_block / device.warp_size +
                        (p.threads_per_block % device.warp_size != 0);
    p.warps = checked_product(p.blocks, p.warps_per_block, "launched warps");
    p.lane_fill = static_cast<double>(p.threads_per_block) /
                  static_cast<double>(p.warps_per_block * device.warp_size);
    const auto active = checked_product(p.active_blocks_per_sm, p.warps_per_block, "active warps");
    if (active > p.max_warps_per_sm) throw std::invalid_argument("inconsistent occupancy query");
    p.active_warps_per_sm = static_cast<unsigned>(active);
    p.theoretical_occupancy = static_cast<double>(active) / p.max_warps_per_sm;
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
    if (config.backend == "cuda-optimized") resolve_tuning(p, config, device);

    // Per row, skip the last 0..3 pixels that cannot form a full RS group.
    // Dividing after flattening would incorrectly join two adjacent rows.
    p.columns = kernel == Kernel::rs ? width / 4 : width;
    p.rows = height;
    p.work_items = checked_product(p.columns, p.rows, "work items");

    // Order matters. Resource limits may change the block size, which in
    // turn changes tile coverage and therefore the automatic grid.
    resolve_block(p, local.block ? local.block : base.block, device, resident_blocks);
    resolve_grid(p, local.grid.value_or(base.grid.value_or(GridChoice{})), device);
    record_occupancy(p, device);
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
