#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace stegano::execution {

enum class Kernel { histogram, rs, fixture, fidelity };
enum class Operation { analyze, generate, verify };
enum class GridMode { automatic, manual, hybrid };
using Options = std::map<std::string, std::string>;

struct InvalidLaunch : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

const char* name(Kernel kernel);
const char* name(GridMode mode);

struct Shape {
    std::uint32_t x{1}, y{1}, z{1};
};

struct BlockChoice {
    Shape dimensions;
    std::uint32_t warps{}; // Nonzero selects the full-warp shorthand.
};

struct GridChoice {
    GridMode mode{GridMode::automatic};
    Shape dimensions; // A zero marks an automatic axis in a mixed tuple only.
    std::uint32_t limit{};
};

struct KernelConfig {
    std::optional<bool> spatial;
    std::optional<BlockChoice> block;
    std::optional<GridChoice> grid;
};

struct ExecutionConfig {
    std::string backend{"cpu"};
    int device{};
    KernelConfig defaults;
    std::array<KernelConfig, 4> overrides{};
};

ExecutionConfig parse_config(const Options& options, Operation operation);
std::uint64_t unsigned_value(std::string_view text, std::string_view option, std::uint64_t max,
                             bool zero_allowed = false);
std::uint64_t checked_product(std::uint64_t a, std::uint64_t b, const char* field);
std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b, const char* field);

struct DeviceLimits {
    Shape block, grid;
    unsigned threads_per_block{}, threads_per_sm{}, warp_size{};
    std::uint64_t shared_bytes{};
};

struct KernelLimits {
    unsigned threads_per_block{}, registers_per_thread{};
    std::uint64_t static_shared_bytes{}, max_dynamic_bytes{};
};

struct Launch {
    Kernel kernel{};
    bool spatial{}, automatic_block{}, reduced_block{}, limited_grid{};
    GridMode mode{};
    KernelLimits limits{};
    std::uint64_t columns{}, rows{}, work_items{};
    Shape block{}, grid{};
    std::uint64_t threads_per_block{}, blocks{}, threads{}, warps_per_block{}, warps{};
    unsigned max_warps_per_sm{}, active_blocks_per_sm{}, active_warps_per_sm{};
    double lane_fill{}, theoretical_occupancy{};
};

// Device queries stay in the CUDA target. Tests can supply explicit limits
// without linking the runtime or reporting a simulated hardware result.
using Residency = std::function<unsigned(unsigned)>;
Launch resolve(const ExecutionConfig& config, Kernel kernel, std::uint64_t width,
               std::uint64_t height, const DeviceLimits& device, KernelLimits limits,
               const Residency& resident_blocks);

struct DeviceRun {
    int ordinal{}, visible_devices{}, major{}, minor{}, sm_count{}, driver{}, runtime{}, toolkit{};
    std::string model, uuid;
    DeviceLimits limits;
    std::uint64_t total_memory{}, free_memory{}, allocation_bytes{};
    std::vector<Launch> launches;
};

} // namespace stegano::execution
