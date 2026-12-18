#include "check.hpp"
#include "stegano/execution/config.hpp"
#include "stegano/execution/performance.hpp"
#include "stegano/execution/traversal.hpp"

#include <algorithm>
#include <iostream>
#include <numeric>

using namespace stegano::execution;
using test::check;
using test::expect_error;

namespace {

constexpr DeviceLimits device{{1024,1024,64},{2147483647,65535,65535},1024,2048,32,49152,2};
constexpr KernelLimits kernel{1024,16,0,49152};

ExecutionConfig request(Options flags, Operation operation = Operation::analyze) {
    flags["--backend"] = "cuda-optimized";
    return parse_config(flags, operation);
}

Launch plan(const ExecutionConfig& config, Kernel k, unsigned w = 37, unsigned h = 11) {
    return resolve(config, k, w, h, device, kernel, [](unsigned, std::uint64_t) { return 1U; });
}

void policies() {
    const auto config = request({{"--aggregation-strategy","partial"},{"--partial-histograms","3"},
        {"--padding","1"},{"--histogram-shared-memory-bytes","8192"},{"--geometry","2d"},
        {"--block-dim","8,4"},{"--elements-per-thread","2"},{"--rs-elements-per-thread","3"},
        {"--rs-reduction-strategy","shared"},{"--merge-threads-per-block","33"}});
    const auto hist = plan(config, Kernel::histogram);
    const auto rs = plan(config, Kernel::rs);
    const auto merge = plan(config, Kernel::merge, 256, 1);
    check(hist.grid.x == 3 && hist.grid.y == 3 && hist.required_bytes == 6168 &&
          hist.dynamic_bytes == 8192 && hist.partial_bytes == 9*256*8, "shared histogram and dense output");
    check(rs.grid.x == 1 && rs.grid.y == 3 && rs.dynamic_bytes == 32*12*8, "RS stripe and scratch");
    check(!merge.spatial && merge.grid.x == 8 && merge.threads_per_block == 33, "independent merge");
    const auto tiled = request({{"--traversal","tiled"},{"--tile-width","5"},{"--tile-height","4"},
                                {"--rs-traversal","stride"},{"--rs-elements-per-thread","2"}});
    const auto t = plan(tiled, Kernel::histogram);
    check(t.spatial && t.grid.x == 8 && t.grid.y == 3, "auto tiles");
    check(plan(tiled, Kernel::rs).tuning.elements == 2, "independent mapping");
    const auto tiny = plan(config, Kernel::rs, 3, 5);
    check(!tiny.work_items && !tiny.threads, "no RS group");
    const auto verify = request({{"--reduction-strategy","shared"},{"--block-dim","17"}},Operation::verify);
    check(plan(verify, Kernel::fidelity).required_bytes == 680, "five fidelity fields");
    const auto adapt = request({{"--reduction-strategy","shared"},{"--rs-shared-memory-bytes","6144"}});
    check(plan(adapt, Kernel::rs).threads_per_block == 64, "automatic resource reduction");
    const auto active = resolve(config, Kernel::histogram, 37, 11, device, kernel,
        [](unsigned threads, std::uint64_t bytes) {
            check(bytes == 8192 && threads == 32, "actual occupancy arguments");
            return 3U;
        });
    check(active.active_blocks_per_sm == 3, "occupancy result");
    auto extended = device;
    extended.optin_shared_bytes = 65536;
    const auto optin = request({{"--histogram-shared-memory-bytes","65536"}});
    check(resolve(optin, Kernel::histogram, 37, 11, extended, {1024,16,0,65536},
                  [](unsigned, std::uint64_t) { return 1U; }).dynamic_bytes == 65536, "opt-in limit");
    expect_error<InvalidLaunch>("static plus dynamic above opt-in", [&] {
        resolve(optin, Kernel::histogram, 37, 11, extended, {1024,16,8,65536},
                [](unsigned, std::uint64_t) { return 1U; });
    });
    const auto warp = request({{"--aggregation-strategy","warp"},{"--subgroup-size","8"},
                               {"--rs-subgroup-size","2"}});
    check(plan(warp, Kernel::histogram).tuning.subgroup == 8 &&
          plan(warp, Kernel::rs).tuning.subgroup == 2, "subgroups");
}

// Simulate the CUDA indices on the host. Exercise the exact map passed to
// the kernel, with a separate counter for each logical work item.
void check_coverage(const Launch& p) {
    std::vector<unsigned> seen(static_cast<std::size_t>(p.work_items));
    std::uint64_t useful{}, peak{};
    for (unsigned by = 0; by < p.grid.y; ++by) {
        for (unsigned bx = 0; bx < p.grid.x; ++bx) {
            for (unsigned ty = 0; ty < p.block.y; ++ty) {
                for (unsigned tx = 0; tx < p.block.x; ++tx) {
                    std::uint64_t assigned{};
                    p.mapping.visit(bx, by, p.grid.x, p.grid.y, tx, ty, p.block.x, p.block.y,
                                    [&](std::size_t i) { ++seen.at(i); ++assigned; });
                    if (assigned) ++useful;
                    peak = std::max(peak, assigned);
                }
            }
        }
    }
    for (auto visits : seen) check(visits == 1, "unique coverage");
    const auto work = work_distribution(p);
    check(work.threads_with_work == useful && useful <= p.threads, "threads assigned any item");
    check(work.max_items_per_thread == peak, "busiest thread agrees with actual traversal");
    if (peak) {
        const auto threads = static_cast<double>(p.threads);
        check(work.thread_efficiency == static_cast<double>(useful) / threads, "thread efficiency");
        check(work.load_balance_efficiency == static_cast<double>(p.work_items) / threads /
              static_cast<double>(peak), "load balance");
    } else {
        check(!work.thread_efficiency && !work.load_balance_efficiency, "no work, no ratio");
    }
}

// Reproduce the 570 x 428 example without requiring its JPEG or a GPU.
// Each automatic tile has one owner. A 32 x 8 manual grid forces revisits
// by some blocks and leaves other blocks idle in the narrower RS domain.
void image_example() {
    Options flags{{"--geometry", "2d"}, {"--block-dim", "16,16"}};
    for (bool manual : {false, true}) {
        if (manual) flags["--grid-dim"] = "32,8";
        const auto config = request(flags);
        const auto histogram = plan(config, Kernel::histogram, 570, 428);
        const auto groups = plan(config, Kernel::rs, 570, 428);
        check(histogram.work_items == 243960 && histogram.dynamic_bytes == 2048, "pixel count and shared histogram bytes");
        check(groups.columns == 142 && groups.work_items == 60776, "full RS groups per row");
        check(histogram.grid.x == (manual ? 32U : 36U) && histogram.grid.y == (manual ? 8U : 27U),
              "histogram grid");
        check(groups.grid.x == (manual ? 32U : 9U) && groups.grid.y == (manual ? 8U : 27U),
              "RS grid");
        check(work_distribution(histogram).threads_with_work == (manual ? 65536U : 243960U), "histogram threads");
        check(work_distribution(groups).threads_with_work == (manual ? 18176U : 60776U), "RS threads");
        check_coverage(histogram);
        check_coverage(groups);

        // Thread (3,4) of block (2,1) starts at (35,20). In manual mode
        // its next tile starts 32 blocks farther right (512 pixels).
        std::vector<std::size_t> indices;
        histogram.mapping.visit(2, 1, histogram.grid.x, histogram.grid.y, 3, 4, 16, 16,
                                [&](std::size_t i) { indices.push_back(i); });
        check(indices.size() == (manual ? 8U : 1U) && indices.front() == 20 * 570 + 35,
              "first pixel and visit count");
        if (manual) check(indices[1] == 20 * 570 + 547, "next horizontal tile");
    }
}

void ownership() {
    for (unsigned w : {1U,3U,4U,5U,10U,37U,48U}) {
        for (unsigned h : {1U,2U,11U,16U}) {
            for (const Options& flags : std::vector<Options>{
                     {{"--threads-per-block","3"},{"--num-blocks","1"},{"--elements-per-thread","5"}},
                     {{"--geometry","2d"},{"--block-dim","7,3"},{"--grid-dim","auto,1"},{"--elements-per-thread","2"}},
                     {{"--traversal","tiled"},{"--tile-width","3"},{"--tile-height","2"},{"--block-dim","8,4"}},
                     {{"--traversal","tiled"},{"--tile-width","11"},{"--tile-height","5"},
                      {"--grid-dim","1,2"},{"--block-dim","2,3"}},
                     {{"--traversal","tiled"},{"--tile-width","4294967295"},{"--tile-height","4294967295"}}}) {
                for (auto k : {Kernel::histogram,Kernel::rs,Kernel::fixture,Kernel::fidelity}) {
                    const auto c = request(flags, k == Kernel::fixture ? Operation::generate :
                                                  k == Kernel::fidelity ? Operation::verify : Operation::analyze);
                    const auto p = plan(c,k,w,h);
                    check_coverage(p);
                }
            }
        }
    }
}

void reductions() {
    for (unsigned lanes = 1; lanes <= 32; ++lanes) {
        for (unsigned group : {2U,4U,8U,16U,32U}) {
            std::vector<unsigned> owners(lanes);
            for (unsigned lane = 0; lane < lanes; ++lane) owners[lane] = 1U << lane;
            for (unsigned step = group/2; step; step /= 2) {
                const auto prior = owners;
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    const unsigned src = shuffle_source(lane, lanes, group, step);
                    check(src < lanes && lane/group == src/group, "inactive or foreign shuffle source");
                    if (src != lane) {
                        check(!(prior[lane] & prior[src]), "shuffle counted a lane twice");
                        owners[lane] |= prior[src];
                    }
                }
            }
            unsigned all = 0;
            for (unsigned lane = 0; lane < lanes; lane += group) all |= owners[lane];
            check(all == (UINT32_MAX >> (32 - lanes)), "incomplete subgroup");
        }
    }
    for (unsigned n = 1; n <= 1024; ++n) {
        std::vector<unsigned> values(n);
        std::iota(values.begin(),values.end(),1U);
        for (auto live = n; live > 1; live = next_width(live)) {
            for (unsigned i = 0; i < live / 2; ++i) values[i] += values.at(i + next_width(live));
        }
        check(values[0] == n*(n+1)/2, "odd block reduction");
    }
}

void bands() {
    const auto m = request({{"--streams","3"},{"--host-memory","pinned"},{"--transfer-strategy","async"},
                            {"--buffer-reuse","on"},{"--overlap","on"}}).memory;
    check(m.reuse && m.overlap, "resource policy");
    for (unsigned h = 3; h < 70; ++h) {
        for (unsigned r = 0; r <= (h-1)/2; ++r) {
            auto policy = m;
            policy.chunk_rows = r;
            const auto parts = partition(h,policy,1);
            std::uint64_t total = 0;
            for (std::uint64_t i = 0; i < parts.count; ++i) {
                const auto rows = parts.height(i);
                check(rows && rows <= parts.rows && (!r || rows <= r), "row chunk bound");
                total += rows;
            }
            check(total == h && parts.count >= 3, "partition covers all rows");
        }
    }
    expect_error<InvalidLaunch>("no copy engine",[&] { partition(5,m,0); });
    expect_error<InvalidLaunch>("not enough rows",[&] { partition(2,m,1); });
    auto large = m;
    large.chunk_rows = 3;
    expect_error<InvalidLaunch>("not enough chunks",[&] { partition(5,large,1); });
}

void rejections() {
    const std::vector<Options> bad{
        {{"--elements-per-thread","0"}}, {{"--geometry","1d"},{"--traversal","tiled"}},
        {{"--traversal","tiled"},{"--tile-width","2"}}, {{"--tile-width","32"}},
        {{"--traversal","tiled"},{"--tile-width","3"},{"--tile-height","5"},{"--elements-per-thread","2"}},
        {{"--aggregation-strategy","warp"},{"--padding","1"}}, {{"--padding","1"}},
        {{"--aggregation-strategy","global"},{"--memory-strategy","shared"}},
        {{"--reduction-strategy","thread"},{"--subgroup-size","4"}}, {{"--subgroup-size","3"}},
        {{"--streams","2"}}, {{"--streams","33"}}, {{"--transfer-strategy","async"}},
        {{"--overlap","on"}}, {{"--buffer-reuse","false"}}, {{"--chunk-rows","0"}},
        {{"--rs-aggregation-strategy","block"}}, {{"--merge-num-blocks","1"}},
        {{"--aggregation-strategy","partial"},{"--merge-geometry","2d"}},
        {{"--memory-strategy","other"}}, {{"--reduction-strategy","other"}},
        {{"--partial-histograms","0"}}, {{"--shared-memory-bytes","0"}}
    };
    for (const auto& args : bad) {
        expect_error<std::invalid_argument>(args.begin()->first,[&] { request(args); });
    }
    for (const auto& args : std::vector<Options>{
            {{"--shared-memory-bytes","2047"}}, {{"--shared-memory-bytes","49153"}},
            {{"--partial-histograms","4294967295"},{"--padding","4294967295"}},
            {{"--shared-memory-bytes","18446744073709551615"}}}) {
        expect_error<InvalidLaunch>("shared storage",[&] { plan(request(args), Kernel::histogram); });
    }
    expect_error<InvalidLaunch>("dense partial size overflow",[] {
        auto huge = device;
        huge.grid = {UINT32_MAX, UINT32_MAX, 1};
        const auto config = request({{"--aggregation-strategy","partial"},{"--geometry","2d"},
                                     {"--grid-dim","4294967295,4294967295"},{"--block-dim","1,1"}});
        resolve(config,Kernel::histogram,1,1,huge,kernel,[](unsigned, std::uint64_t) { return 1U; });
    });
    expect_error<InvalidLaunch>("manual shared reduction",[&] {
        plan(request({{"--reduction-strategy","shared"},{"--threads-per-block","513"}}),Kernel::rs);
    });
    expect_error<InvalidLaunch>("kernel dynamic limit",[] {
        resolve(request({}),Kernel::histogram,37,11,device,{1024,16,0,2047},
                [](unsigned, std::uint64_t) { return 1U; });
    });
}

} // namespace

int main() try {
    policies();
    ownership();
    image_example();
    reductions();
    bands();
    rejections();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
