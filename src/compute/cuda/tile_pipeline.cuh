#pragma once

#include "optimized_pipeline.cuh"
#include "kernels/scheduled.cuh"

namespace stegano::compute::gpu::tiles {

// M08B · Dopo i contatori di istogramma e RS riserviamo due contatori a 64 bit. Ognuno
// rappresenta la prossima prenotazione di un kernel. Questo separa la coda dei pixel dalla coda
// dei gruppi RS.
constexpr auto header = sizeof(AnalysisCounters) + 2 * sizeof(Count);

inline std::uint64_t scratch_bytes(const Launch& p) {
    // La diagnosi richiede un contatore per blocco, un proprietario per tile e un flag di
    // collisione. Il controllo riutilizza la prima regione.
    return checked_sum(checked_product(p.blocks, sizeof(Count), "attempt counters"),
                       checked_product(p.mapping.tiles() + 1, sizeof(unsigned), "tile owners"), "trace");
}

// Il planner interroga CUDA sulle funzioni effettivamente impiegate da M08B. La diagnosi esegue
// un kernel per volta e può riusare la stessa area ausiliaria per entrambi.
inline std::uint64_t prepare(const ExecutionConfig& config, DeviceRun& run,
                             std::size_t width, std::size_t height, bool diagnostics) {
    run.memory = config.memory;
    run.chunks = 1;
    plan(config, run, Kernel::histogram, scheduled::histogram, width, height, 1);
    plan(config, run, Kernel::rs, scheduled::rs, width, height, 1);
    auto bytes = checked_sum(header, checked_product(width, height, "image"), "scheduled analysis");
    if (diagnostics && run.launches[0].tuning.trace_assignments) {
        bytes = checked_sum(bytes, std::max(scratch_bytes(run.launches[0]), scratch_bytes(run.launches[1])),
                            "scheduled analysis with diagnostics");
    }
    return bytes;
}

inline void launch(const Launch& p, scheduled::Queue queue, Pixel* pixels, Count* output, std::size_t width) {
    const auto& t = p.tuning;
    const auto grid = dimensions(p.grid), block = dimensions(p.block);
    if (p.kernel == Kernel::histogram) {
        scheduled::histogram<<<grid, block, p.dynamic_bytes>>>(p.mapping, queue, pixels, output,
                                                               t.replicas, histogram_bins + t.padding);
    } else {
        scheduled::rs<<<grid, block, p.dynamic_bytes>>>(p.mapping, queue, pixels, width,
                                                        output + histogram_bins, method(t.reduction), t.subgroup);
    }
    check(cudaGetLastError(), name(p.kernel));
}

// Percorso cronometrato. Copiamo l'immagine una sola volta e lanciamo istogramma e RS in
// sequenza. Nessuna tabella dei proprietari nel percorso misurato.
inline AnalysisCounters execute(const domain::Image& image, const ExecutionConfig& config,
                                DeviceRun& run, Workspace& workspace) try {
    const auto bytes = prepare(config, run, image.width(), image.height(), false);
    workspace.prepare(run, bytes, 0);
    auto& slot = workspace[0];
    const bool has_rs = run.launches[1].work_items != 0;
    if (has_rs) slot.events.split_kernels();
    auto* out = reinterpret_cast<Count*>(slot.device);
    auto* pixels = slot.device + header;
    slot.events.mark(upload_begin);
    check(cudaMemcpy(pixels, image.pixels().data(), image.pixels().size(), cudaMemcpyHostToDevice), "upload tiles");
    slot.events.mark(upload_end);
    // Azzeriamo contatori e code a ogni ripetizione, anche se la memoria è stata riutilizzata.
    check(cudaMemset(slot.device, 0, header), "reset tile counters");
    slot.events.mark(kernels_begin);
    for (const auto& p : run.launches) {
        if (!p.work_items) continue;
        scheduled::Queue q{p.tuning.schedule, p.tuning.tiles_per_claim, out + histogram_bins + rs_fields +
                           (p.kernel == Kernel::rs)};
        launch(p, q, pixels, out, image.width());
        if (has_rs && p.kernel == Kernel::histogram) slot.events.mark(histogram_end);
    }
    slot.events.mark(kernels_end);
    slot.events.mark(download_begin);
    check(cudaMemcpy(slot.counters.data(), out, sizeof(AnalysisCounters), cudaMemcpyDeviceToHost), "download tiles");
    slot.events.mark(download_end);
    slot.events.collect_tiles(run.timings, has_rs);
    const auto result = slot.counters;
    if (!config.memory.reuse) workspace.release();
    return result;
} catch (...) {
    workspace.discard();
    throw;
}

template<class T>
inline void download(T* dst, const T* src, std::size_t n) {
    check(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost), "download tile diagnostics");
}

// Controllo M08B senza letture dei pixel. Riusa la memoria dei tentativi
// ormai copiata su host. Il cronometro include solo il lancio di controllo.
// Il checksum 1 + ... + n si verifica fuori dall'intervallo, anche nel warmup.
inline void measure_control(const Launch& p, Count* ticket, Count* attempts, std::vector<Count>& calls,
                            Events& events, unsigned warmup, unsigned repeats, TileTrace& trace) {
    const auto n = p.mapping.tiles();
    scheduled::Queue control{p.tuning.schedule, p.tuning.tiles_per_claim, ticket};
    cudaFuncAttributes attrs{};
    check(cudaFuncGetAttributes(&attrs, scheduled::control), "control limits");
    if (p.dynamic_bytes > static_cast<unsigned>(attrs.maxDynamicSharedSizeBytes)) {
        check(cudaFuncSetAttribute(scheduled::control, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(p.dynamic_bytes)), "control shared memory opt-in");
    }
    for (unsigned i = 0; i < warmup + repeats; ++i) {
        check(cudaMemset(ticket, 0, sizeof(Count)), "reset control queue");
        events.mark(kernels_begin);
        scheduled::control<<<dimensions(p.grid), dimensions(p.block), p.dynamic_bytes>>>(p.mapping, control, attempts);
        check(cudaGetLastError(), "tile control");
        events.mark(kernels_end);
        const auto ms = events.kernel_duration();
        if (i >= warmup) trace.control_ms.push_back(ms);
        download(calls.data(), attempts, calls.size());
        Count sum = 0;
        for (auto value : calls) sum += value;
        if (sum != n * (n + 1) / 2) throw std::runtime_error("tile control checksum mismatch");
    }
}

// Dopo l'ultima misura ripetiamo l'analisi registrando la proprietà delle tile. Con lo
// scheduling dinamico blocchi diversi possono vincere le prenotazioni. La mappa descrive quindi
// esclusivamente questa ripetizione, di cui controlliamo anche i risultati.
inline AnalysisCounters diagnose(const domain::Image& image, DeviceRun& run, unsigned warmup, unsigned repeats) {
    Slot slot;
    const auto scratch = std::max(scratch_bytes(run.launches[0]), scratch_bytes(run.launches[1]));
    slot.allocate(header + scratch + image.pixels().size(), 0, false);
    auto* out = reinterpret_cast<Count*>(slot.device);
    auto* ticket = out + histogram_bins + rs_fields;
    auto* attempts = reinterpret_cast<Count*>(slot.device + header);
    auto* pixels = slot.device + header + scratch;
    check(cudaMemcpy(pixels, image.pixels().data(), image.pixels().size(), cudaMemcpyHostToDevice), "trace upload");
    check(cudaMemset(out, 0, header), "reset trace outputs");
    for (const auto& p : run.launches) {
        if (!p.work_items) {
            run.tile_traces.push_back(verify_tiles(p, {}, {}, 0));
            continue;
        }
        check(cudaMemset(attempts, 0, scratch), "reset trace ownership");
        check(cudaMemset(ticket, 0, sizeof(Count)), "reset trace queue");
        const auto n = p.mapping.tiles();
        auto* owners = reinterpret_cast<unsigned*>(attempts + p.blocks);
        scheduled::Queue q{p.tuning.schedule, p.tuning.tiles_per_claim, ticket, owners, owners + n, attempts};
        launch(p, q, pixels, out, image.width());
        std::vector<unsigned> ids(n);
        std::vector<Count> calls(p.blocks);
        unsigned collision{};
        Count tickets{};
        download(&collision, q.duplicate, 1);
        download(&tickets, ticket, 1);
        download(ids.data(), owners, ids.size());
        download(calls.data(), attempts, calls.size());
        // La collisione rileva le visite multiple. Uno zero residuo indica una tile saltata.
        // Convertiamo infine gli ID salvati in GPU nella numerazione dei blocchi a partire da
        // zero.
        if (collision) throw std::runtime_error("duplicate CUDA tile visit");
        for (auto& owner : ids) {
            if (!owner) throw std::runtime_error("missing CUDA tile visit");
            --owner;
        }
        auto trace = verify_tiles(p, std::move(ids), {calls.begin(), calls.end()}, tickets);
        measure_control(p, ticket, attempts, calls, slot.events, warmup, repeats, trace);
        run.tile_traces.push_back(std::move(trace));
    }
    download(slot.counters.data(), out, slot.counters.size());
    slot.release();
    return slot.counters;
}

} // namespace stegano::compute::gpu::tiles
