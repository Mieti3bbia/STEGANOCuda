#include "check.hpp"
#include "stegano/execution/config.hpp"
#include "stegano/execution/performance.hpp"
#include "stegano/domain/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

using namespace stegano::execution;
using test::check;
using test::expect_error;

namespace {
constexpr DeviceLimits device{{1024,1024,64},{2147483647,65535,65535},1024,2048,32,49152,2};
constexpr KernelLimits kernel{1024,32,8,49152};
const Options base{{"--backend","cuda-optimized"},{"--traversal","tiled"},{"--tile-width","7"},
                   {"--tile-height","5"},{"--block-dim","3,2"},{"--trace-assignments","on"}};

Launch resolve_case(Options options, Kernel id, unsigned w, unsigned h) {
    options.insert(base.begin(), base.end());
    return resolve(parse_config(options, Operation::analyze), id, w, h, device, kernel,
                   [](unsigned, std::uint64_t) { return 1U; });
}

void cover(TileSchedule mode, unsigned blocks, unsigned chunk, Kernel id, unsigned w, unsigned h) {
    Options opts{{"--tile-schedule",name(mode)}};
    if (mode != TileSchedule::per_tile) opts["--num-blocks"] = std::to_string(blocks);
    const bool dynamic = mode == TileSchedule::dynamic;
    if (dynamic) opts["--tiles-per-claim"] = std::to_string(chunk);
    const auto p = resolve_case(opts, id, w, h);
    const auto m = p.mapping;
    const auto n = m.tiles();
    check(p.columns == (id == Kernel::rs ? w / 4 : w) && p.rows == h, "domain");
    check(p.blocks == (!n ? 0 : mode == TileSchedule::per_tile ? n : blocks), "grid");
    check(!work_distribution(p).thread_efficiency, "no invented thread efficiency");
    std::vector<unsigned> owners(n,UINT32_MAX), pixels(w*h);
    std::vector<std::uint64_t> attempts(p.blocks);
    auto visit = [&](TileRange range, unsigned b) {
        for (auto tile = range.first; tile < range.end; tile += range.stride) {
            check(owners.at(tile) == UINT32_MAX, "duplicate tile");
            owners[tile] = b;
            for (unsigned ty = 0; ty < 2; ++ty) for (unsigned tx = 0; tx < 3; ++tx) {
                m.visit_tile(tile % m.tiles_x(), tile / m.tiles_x(), tx, ty, 3, 2, [&](auto index) {
                    const auto length = id == Kernel::rs ? 4U : 1U;
                    const auto start = index / p.columns * w + index % p.columns * length;
                    for (unsigned i = 0; i < length; ++i) ++pixels.at(start+i);
                });
            }
        }
    };
    std::uint64_t tickets = 0;
    if (dynamic && n) {
        // Legal adversarial order: one block obtains all the useful claims.
        while (true) {
            const auto part = TileRange::claim(n, chunk, tickets);
            if (part.first == n) break;
            ++attempts.back();
            ++tickets;
            visit(part, blocks-1);
        }
        for (auto& a : attempts) ++a;
        tickets += p.blocks;
    } else {
        for (unsigned i = 0; i < p.blocks; ++i) visit(TileRange::fixed(mode,n,p.blocks,i),i);
    }
    const auto t = verify_tiles(p,owners,attempts,tickets);
    for (unsigned i = 0; i < w*h; ++i) {
        const bool included = id == Kernel::histogram || i%w < (w/4)*4;
        check(pixels[i] == unsigned(included), "pixel/group coverage");
    }
    check(t.successful == (dynamic ? n/chunk + (n%chunk != 0) : 0), "successful claims");
    check(t.exhausted == (dynamic ? p.blocks : 0), "terminal claims");
    if (!n) {
        check(!t.balance && !t.imbalance && !t.cv && !p.blocks,"empty RS");
        return;
    }
    if (dynamic) {
        check(t.idle == blocks-1 && std::abs(*t.balance-1./blocks)<1e-12 &&
              std::abs(*t.imbalance-(blocks-1))<1e-12 &&
              std::abs(*t.cv-std::sqrt(blocks-1.))<1e-12, "block statistics include idle blocks");
        expect_error<std::runtime_error>("wrong ticket total", [&] { verify_tiles(p,owners,attempts,tickets+1); });
    } else {
        check(t.idle == (p.blocks>n ? p.blocks-n : 0), "idle blocks");
        if (p.blocks>1) {
            auto bad = owners;
            bad.front() = 1;
            expect_error<std::runtime_error>("wrong owner", [&] { verify_tiles(p,bad,attempts,tickets); });
        }
    }
    owners.front() = UINT32_MAX;
    expect_error<std::runtime_error>("hole", [&] { verify_tiles(p,owners,attempts,tickets); });
}
} // namespace

int main() try {
    for (auto id : {Kernel::histogram,Kernel::rs}) for (auto w : {1U,3U,4U,7U,28U,37U,113U}) {
        cover(TileSchedule::per_tile,0,1,id,w,13);
        for (auto b : {1U,3U,57U}) {
            cover(TileSchedule::cyclic,b,1,id,w,13);
            cover(TileSchedule::contiguous,b,1,id,w,13);
            for (auto n : {1U,3U,7U,UINT32_MAX}) cover(TileSchedule::dynamic,b,n,id,w,13);
        }
    }
    for (auto bad : std::vector<Options>{
        {{"--tile-schedule","unknown"}}, {{"--tile-schedule","dynamic"}},
        {{"--tile-schedule","per-tile"},{"--num-blocks","3"}},
        {{"--tile-schedule","per-tile"},{"--chunk-rows","1"}},
        {{"--tile-schedule","cyclic"},{"--num-blocks","3"},{"--tiles-per-claim","2"}},
        {{"--tile-schedule","dynamic"},{"--num-blocks","2"},{"--tiles-per-claim","0"}},
        {{"--tile-schedule","per-tile"},{"--aggregation-strategy","global"}},
        {{"--tile-schedule","per-tile"},{"--trace-assignments","yes"}}}) {
        expect_error<std::invalid_argument>("invalid policy", [&] {resolve_case(bad,Kernel::histogram,11,3);});
    }
    expect_error<InvalidLaunch>("trace cap", [] {
        resolve_case({{"--tile-schedule","dynamic"},{"--num-blocks","1048577"}},Kernel::histogram,13,5);
    });
    using stegano::domain::synthetic_matrix;
    auto random = synthetic_matrix({"uniform",103,51,42,{}}).pixels();
    auto mixed = synthetic_matrix({"mixed",103,51,42,{}}).pixels();
    check(mixed != random && mixed == synthetic_matrix({"mixed",103,51,42,{}}).pixels(),"mixed layout");
    std::sort(mixed.begin(), mixed.end());
    std::sort(random.begin(), random.end());
    check(mixed == random, "identical global histogram");
    std::cout << "Host tile coverage, claim boundaries, trace validation and mixed distribution passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
