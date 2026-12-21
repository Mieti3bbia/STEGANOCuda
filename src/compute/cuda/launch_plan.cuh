#pragma once

#include "workspace.cuh"

#include <algorithm>
#include <climits>

namespace stegano::compute::gpu {

using namespace execution;

// Ponte tra la scelta della funzione CUDA e il pianificatore C++.
// Anteprima e calcolo passano dalla stessa funzione con lo stesso kernel.
inline dim3 dimensions(Shape s) { return dim3(s.x, s.y, s.z); }

template<class Function>
Launch plan(const ExecutionConfig& config, DeviceRun& run, Kernel id, Function fn,
            std::uint64_t width, std::uint64_t rows, std::uint64_t instances) {
    // 1. Anche sulla stessa GPU, due kernel compilati possono consumare
    //    quantità diverse di registri e memoria condivisa statica.
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, fn), name(id));
    const auto requested = config.tuning_for(id).requested_bytes;
    // 2. La memoria condivisa dinamica è una prenotazione per blocco.
    //    Se supera il valore predefinito chiediamo al runtime l'estensione
    //    solo dopo aver verificato il limite complessivo (statica + dinamica).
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
    // 3. resolve() in src/execution/launch.cpp stabilisce dominio logico,
    //    blockDim, tile e gridDim. La callback interroga CUDA per ogni
    //    dimensione candidata. Il risultato è una capacità teorica per SM.
    auto p = resolve(config, id, width, rows, run.limits, limits,
        [fn](unsigned threads, std::uint64_t dynamic) {
            int active{};
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, int(threads),
                  static_cast<std::size_t>(dynamic)), "query resident blocks");
            return static_cast<unsigned>(active);
        });
    // Una sola voce nel report può descrivere più fasce della stessa
    // altezza. Ogni esecuzione della fascia usa questa geometria.
    p.instances = instances;
    run.launches.push_back(p);
    return p;
}

} // namespace stegano::compute::gpu
