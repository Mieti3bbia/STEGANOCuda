#include "check.hpp"
#include "stegano/application/analysis_service.hpp"
#include "stegano/domain/matrix.hpp"
#include "stegano/statistics/result_comparator.hpp"

#include <cuda_runtime.h>
#include <iostream>

using namespace stegano;
using namespace stegano::execution;
using test::check;

int main() try {
    int devices{};
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !devices)) {
        std::cout << "SKIPPED: CUDA device unavailable\n";
        return 77;
    }
    check(status == cudaSuccess, cudaGetErrorString(status));
    const auto image = domain::synthetic_matrix({"mixed",103,17,42,{}});
    const auto tiny = domain::synthetic_matrix({"constant",3,2,{},113});
    const auto ref = compute::make_backend("cpu")->analyze_raw(image);
    for (const std::string mode : {"per-tile","contiguous","cyclic","dynamic"}) {
        for (auto chunk : {1U,3U,999U}) {
            if (mode != "dynamic" && chunk != 1) continue;
            Options opts{{"--backend","cuda-optimized"},{"--tile-schedule",mode},{"--traversal","tiled"},
                         {"--tile-width","11"},{"--tile-height","5"},{"--block-dim","11,3"},
                         {"--trace-assignments","on"},{"--buffer-reuse","on"},
                         {"--reduction-strategy", chunk == 3 ? "shared" : "shuffle"}};
            if (mode != "per-tile") opts["--grid-dim"]="7,3";
            if (mode == "dynamic") opts["--tiles-per-claim"]=std::to_string(chunk);
            auto gpu = compute::make_backend(parse_config(opts,Operation::analyze));
            Performance perf;
            perf.capture_device_times = true;
            const auto answer = application::AnalysisService::analyze(image,*gpu,&perf);
            statistics::require_agreement(ref,answer.raw);
            const auto& run = *gpu->device_run();
            check(run.tile_reference_checked && run.tile_traces.size()==2 && run.reused_slots==1,"trace and reuse");
            check(perf.device_times.size()==perf.repetitions,"diagnostics excluded from timing");
            for (const auto& t : perf.device_times)
                check(t.histogram_ms && t.rs_ms, "both tiled kernel intervals recorded");
            for (std::size_t j=0;j<2;++j) {
                const auto& t=run.tile_traces.at(j);
                const auto n=j==0 ? 40U : 12U;
                check(t.owners.size()==n && t.control_ms.size()==perf.repetitions,"tile and control counts");
                check(t.exhausted==(mode=="dynamic" ? 21U : 0U),"termination");
                check(t.successful==(mode=="dynamic" ? (n+chunk-1)/chunk : 0U),"ticket count");
                if (mode!="per-tile" && j==1) check(t.idle>=9,"idle RS blocks");
            }
            application::AnalysisService::analyze(tiny,*gpu);
            check(run.tile_traces[1].owners.empty() && !run.tile_traces[1].balance &&
                  run.tile_traces[1].control_ms.empty() && !run.launches[1].blocks && !run.timings.rs_ms,
                  "empty RS queue");
            opts["--trace-assignments"]="off";
            auto clean=compute::make_backend(parse_config(opts,Operation::analyze));
            statistics::require_agreement(ref,application::AnalysisService::analyze(image,*clean).raw);
            check(clean->device_run()->tile_traces.empty(),"unexpected trace");
        }
    }
    std::cout << "M08B: CPU and naive agreement, assignments, reuse and separate controls verified\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
