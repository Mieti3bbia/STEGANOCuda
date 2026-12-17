#include "check.hpp"
#include "stegano/execution/config.hpp"
#include "stegano/execution/traversal.hpp"

#include <iostream>

using namespace stegano::execution;
using test::check;
using test::expect_error;

namespace {

// Explicit test inputs for host validation only.
constexpr DeviceLimits device{{1024, 1024, 64}, {2147483647, 65535, 65535}, 1024, 2048, 32, 49152};
constexpr KernelLimits limits{1024, 16, 0, 49152};

ExecutionConfig request(Options flags) {
    flags["--backend"] = "cuda-naive";
    return parse_config(flags, Operation::analyze);
}

Launch plan(Options flags, Kernel k = Kernel::histogram, std::uint64_t w = 37,
            std::uint64_t h = 11, KernelLimits kernel = limits) {
    return resolve(request(flags), k, w, h, device, kernel, [](unsigned) { return 1U; });
}

void check_shapes() {
    const Options spatial{{"--geometry", "2d"}, {"--block-dim", "8,4,1"}};
    const auto hist = plan(spatial);
    const auto rs = plan(spatial, Kernel::rs);
    check(hist.grid.x == 5 && hist.grid.y == 3 && hist.threads == 480 && hist.work_items == 407,
          "automatic histogram");
    check(rs.grid.x == 2 && rs.grid.y == 3 && rs.threads == 192 && rs.work_items == 99,
          "automatic RS uses groups");
    auto mixed = spatial;
    mixed["--grid-dim"] = "2,auto";
    mixed["--rs-grid-dim"] = "auto,7";
    mixed["--rs-block-dim"] = "4,2";
    const auto x = plan(mixed);
    const auto y = plan(mixed, Kernel::rs);
    check(x.grid.x == 2 && x.grid.y == 3 && y.grid.x == 3 && y.grid.y == 7 &&
          y.mode == GridMode::hybrid && y.block.y == 2, "independent axes and overrides");
    const auto override = plan({{"--geometry","2d"}, {"--grid-mode","manual"},
                                {"--grid-dim","7,9"}, {"--rs-grid-mode","auto"},
                                {"--rs-geometry","1d"}, {"--rs-threads-per-block","3"}}, Kernel::rs);
    check(!override.spatial && override.blocks == 33, "whole grid override");
    const auto empty = plan(spatial, Kernel::rs, 3, 5);
    check(empty.blocks == 0 && !empty.threads && !empty.warps && !empty.work_items, "empty RS");
    const auto partial = plan({{"--num-blocks","3"}, {"--threads-per-block","33"}});
    check(partial.blocks == 3 && partial.threads == 99 && partial.warps == 6 &&
          partial.warps_per_block == 2 && partial.lane_fill == 33.0 / 64 &&
          partial.active_warps_per_sm == 2 && partial.theoretical_occupancy == 2.0 / 64,
          "round warps inside each block");
    for (unsigned count : {1U, 4U, 8U, 16U}) {
        const auto p = plan({{"--warps-per-block",std::to_string(count)}});
        check(p.threads_per_block == count * 32 && p.warps_per_block == count, "warp shorthand");
    }
    const auto hybrid = plan({{"--grid-mode","hybrid"}, {"--grid-limit","2"},
                              {"--threads-per-block","32"}});
    check(hybrid.blocks == 2 && hybrid.limited_grid, "capped automatic grid");
    const auto fallback = resolve(request({}), Kernel::histogram, 8, 2, device, limits,
                                  [](unsigned n) { return n <= 64 ? 1U : 0U; });
    check(fallback.automatic_block && fallback.block.x == 64, "automatic resource limit");
    auto variable = device;
    variable.warp_size = 16;
    variable.grid.x = 2;
    const auto derived = resolve(request({{"--warps-per-block","2"}}), Kernel::histogram, 99, 1,
                                 variable, limits, [](unsigned) { return 3U; });
    check(derived.block.x == 32 && derived.blocks == 2 && derived.active_warps_per_sm == 6,
          "use supplied limits");
}

void check_rejections() {
    const std::vector<Options> bad{
        {{"--grid-dim","0"}}, {{"--grid-dim","1,"}}, {{"--block-dim","1,0"}},
        {{"--block-dim","1,2,1,1"}}, {{"--grid-dim","1,1,2"}}, {{"--geometry","3d"}},
        {{"--grid-dim","auto,auto"}}, {{"--grid-dim","auto"}}, {{"--grid-mode","hybrid"}},
        {{"--geometry","2d"},{"--grid-limit","3"}}, {{"--grid-mode","manual"}},
        {{"--num-blocks","1"},{"--grid-mode","auto"}}, {{"--num-blocks","-1"}},
        {{"--num-blocks","1"},{"--grid-dim","1"}}, {{"--num-blocks","4294967296"}},
        {{"--warps-per-block","33"}}, {{"--threads-per-block","128"},{"--block-dim","128"}},
        {{"--block-dim","32,2"}}, {{"--grid-dim","2,2"}}, {{"--geometry","2d"},{"--block-dim","33,32"}},
        {{"--block-dim","1025"}}, {{"--geometry","2d"},{"--grid-dim","2,65536"}},
        {{"--device","-1"}}, {{"--device","2147483648"}}, {{"--memory-strategy","shared"}},
        {{"--fidelity-grid-mode","auto"}}, {{"--rs-unsupported","1"}}, {{"--block-dim","01.0"}}
    };
    for (const auto& args : bad) {
        expect_error<std::invalid_argument>(args.begin()->first, [&] { plan(args); });
    }
    check(plan({{"--threads-per-block","1024"}}).block.x == 1024, "legal thread limit");
    check(plan({{"--geometry","2d"},{"--grid-dim","1,65535"}}).blocks == 65535, "legal grid");
    expect_error<std::invalid_argument>("CPU launch flags", [] {
        parse_config({{"--device","0"}}, Operation::analyze);
    });
    expect_error<std::invalid_argument>("kernel threads", [] {
        plan({{"--threads-per-block","129"}}, Kernel::histogram, 5, 6, {128, 0, 0, 0});
    });
    expect_error<std::invalid_argument>("shared", [] {
        plan({}, Kernel::histogram, 5, 6, {512, 0, 49153, 0});
    });
    expect_error<std::invalid_argument>("zero residency", [] {
        resolve(request({{"--block-dim","16"}}), Kernel::histogram, 2, 1, device, limits,
                [](unsigned) { return 0U; });
    });
    expect_error<std::invalid_argument>("launch overflow", [] {
        auto huge = device;
        huge.grid = {UINT32_MAX, UINT32_MAX, 1};
        resolve(request({{"--geometry","2d"},{"--grid-dim","4294967295,4294967295"}}),
                Kernel::histogram, 1, 1, huge, limits, [](unsigned) { return 1U; });
    });
    expect_error<std::invalid_argument>("work overflow", [] {
        plan({}, Kernel::histogram, UINT64_MAX, 2);
    });
    expect_error<std::overflow_error>("byte budget", [] { checked_sum(UINT64_MAX, 1, "allocation"); });
    expect_error<std::overflow_error>("product", [] { checked_product(UINT64_MAX, 2, "allocation"); });
}

void enumerate(const Launch& p) {
    std::vector<unsigned> visits(static_cast<std::size_t>(p.work_items));
    const auto sx = std::uint64_t{p.grid.x} * p.block.x;
    const auto sy = std::uint64_t{p.grid.y} * p.block.y;
    for (std::uint64_t y = 0; y < sy; ++y) {
        for (std::uint64_t x = 0; x < sx; ++x) {
            WorkCursor item{p.spatial ? p.columns : p.work_items, p.spatial ? p.rows : 1,
                            x, x, y, sx, sy};
            for (; item.valid(); item.advance()) {
                check(++visits.at(static_cast<std::size_t>(item.index())) == 1, "duplicate item");
            }
        }
    }
    for (auto v : visits) check(v == 1, "unvisited item");
}

void coverage() {
    for (unsigned w = 1; w <= 41; ++w) {
        for (unsigned h : {1U, 2U, 7U, 11U}) {
            for (auto kernel : {Kernel::histogram, Kernel::rs, Kernel::fixture, Kernel::fidelity}) {
                enumerate(plan({{"--block-dim","3"},{"--num-blocks","2"}}, kernel, w, h));
                enumerate(plan({{"--geometry","2d"},{"--block-dim","3,2"},
                                {"--grid-dim","2,1"}}, kernel, w, h));
                enumerate(plan({{"--geometry","2d"}}, kernel, w, h));
            }
        }
    }
    WorkCursor edge{UINT64_MAX, 1, UINT64_MAX-2, UINT64_MAX-2, 0, 4, 1};
    edge.advance();
    check(!edge.valid(), "final stride overflow");
}

} // namespace

int main() try {
    check_shapes();
    check_rejections();
    coverage();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
