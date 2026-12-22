#pragma once

#include "workspace.cuh"

#include <algorithm>
#include <climits>

namespace stegano::compute::gpu {

using namespace execution;

// Connect the selected CUDA function to the C++ launch planner. Preview and execution use the
// same function and kernel.
inline dim3 dimensions(Shape s) { return dim3(s.x, s.y, s.z); }

template<class Function>
Launch plan(const ExecutionConfig& config, DeviceRun& run, Kernel id, Function fn,
            std::uint64_t width, std::uint64_t rows, std::uint64_t instances) {
    // Step 1. Two kernels compiled for the same GPU may use different numbers of registers and
    // amounts of static shared memory.
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, fn), name(id));
    const auto requested = config.tuning_for(id).requested_bytes;
    // Step 2. Dynamic shared memory is reserved per block. If the request exceeds the default,
    // check the combined static and dynamic limit before asking the runtime for a larger
    // allowance.
    if (requested > static_cast<unsigned>(attrs.maxDynamicSharedSizeBytes)) {
        const auto cap = std::max(run.limits.shared_bytes, run.limits.optin_shared_bytes);
        if (requested > INT_MAX || requested > cap || attrs.sharedSizeBytes > cap - requested) {
            throw InvalidLaunch(std::string(name(id)) + " shared memory request exceeds device limit " +
                                std::to_string(cap) + " bytes including static storage");
        }
        const auto status = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(requested));
        if (status != cudaSuccess) {
            throw InvalidLaunch(std::string(name(id)) + " shared memory opt-in: " + cudaGetErrorString(status));
        }
        check(cudaFuncGetAttributes(&attrs, fn), "verify shared memory opt-in");
    }
    const KernelLimits limits{unsigned(attrs.maxThreadsPerBlock), unsigned(attrs.numRegs),
                              attrs.sharedSizeBytes, unsigned(attrs.maxDynamicSharedSizeBytes)};
    // Step 3. resolve() in src/execution/launch.cpp determines the logical domain, blockDim,
    // tile dimensions and gridDim. The callback queries CUDA for each candidate size to estimate
    // theoretical capacity per SM.
    auto p = resolve(config, id, width, rows, run.limits, limits,
        [fn](unsigned threads, std::uint64_t dynamic) {
            int active{};
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, int(threads),
                  static_cast<std::size_t>(dynamic)), "query resident blocks");
            return static_cast<unsigned>(active);
        });
    // One report entry can describe several bands of the same height. Each instance uses this
    // geometry.
    p.instances = instances;
    run.launches.push_back(p);
    return p;
}

} // namespace stegano::compute::gpu
