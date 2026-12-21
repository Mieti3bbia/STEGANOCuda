#pragma once

#include "kernels/optimized.cuh"
#include "launch_plan.cuh"

#include <algorithm>
#include <cstring>

namespace stegano::compute::gpu {

using namespace execution;

// M05 · Vista dei dati host. L'operazione seleziona i piani da trasferire. Dimensioni e
// puntatori restano validi fino al completamento dell'ultima copia di ritorno.
struct Job {
    Operation op;
    std::size_t width, height;
    const Pixel* cover;
    Pixel* decisions{}; // generate riusa la fascia di decisioni già letta per il risultato.
    const Pixel* test{};
};

// Dividiamo l'immagine in fasce di righe intere, così nessun gruppo RS viene tagliato a metà.
// Ci sono al massimo due altezze diverse. Pianifichiamo entrambe prima di allocare o lanciare i
// kernel.
struct BandPlan {
    std::size_t pixels{};
    std::size_t inputs{}, output{}, partial{}; // Dimensioni in byte sulla GPU.
    std::vector<Launch> stages;
};

inline BandPlan prepare_band(const Job& job, const ExecutionConfig& config, DeviceRun& run,
                             std::uint64_t rows, std::uint64_t instances) {
    BandPlan b;
    if (!instances) return b;
    const auto add = [&](Kernel k, auto fn) {
        b.stages.push_back(plan(config, run, k, fn, job.width, rows, instances));
    };
    const auto n = checked_product(rows, job.width, "chunk pixels");
    b.pixels = static_cast<std::size_t>(n);
    // Ogni piano occupa un byte per pixel. analyze richiede l'immagine, generate aggiunge le
    // decisioni, verify anche l'immagine di prova.
    const auto planes = job.op == Operation::analyze ? 1U : job.op == Operation::generate ? 2U : 3U;
    const auto inputs = checked_product(n, planes, "chunk inputs");
    if (inputs > SIZE_MAX) throw InvalidLaunch("chunk inputs exceed size_t");
    b.inputs = static_cast<std::size_t>(inputs);
    if (job.op == Operation::analyze) {
        b.output = sizeof(AnalysisCounters);
        const auto strategy = config.tuning_for(Kernel::histogram).aggregation;
        if (strategy == Aggregation::global) add(Kernel::histogram, optimized::global_histogram);
        else if (strategy == Aggregation::warp) add(Kernel::histogram, optimized::warp_histogram);
        else add(Kernel::histogram, optimized::shared_histogram);
        // La strategia partial produce una riga di 256 contatori per blocco. Lo stadio merge
        // combina tutte le righe nello stesso stream prima di restituire l'istogramma all'host.
        if (strategy == Aggregation::partial) {
            if (b.stages.front().partial_bytes > SIZE_MAX) throw InvalidLaunch("histogram partials exceed size_t");
            b.partial = static_cast<std::size_t>(b.stages.front().partial_bytes);
            b.stages.push_back(plan(config, run, Kernel::merge, optimized::merge, histogram_bins, 1, instances));
        }
        add(Kernel::rs, optimized::rs);
    } else if (job.op == Operation::generate) {
        b.output = b.pixels;
        add(Kernel::fixture, optimized::fixture);
    } else {
        b.output = fidelity_fields * sizeof(Count);
        add(Kernel::fidelity, optimized::fidelity);
    }
    return b;
}

inline optimized::Method method(Reduction reduction) {
    if (reduction == Reduction::shared) return optimized::Method::shared;
    if (reduction == Reduction::shuffle) return optimized::Method::shuffle;
    return optimized::Method::thread;
}

// Una fascia associa il piano logico a uno slot fisico. Layout GPU in ordine di indirizzo
// crescente: uscita, eventuali istogrammi parziali, piani di ingresso. I contatori a 64 bit
// precedono i pixel per mantenere l'allineamento. Solo generate restituisce un piano di pixel.
struct Chunk {
    const Job& job;
    const BandPlan& band;
    Slot& slot;
    std::size_t offset; // Indice del primo pixel della fascia in ogni immagine host.

    Pixel* input() const { return slot.device + band.output + band.partial; }
    void* destination() const {
        return job.op == Operation::generate ? static_cast<void*>(job.decisions + offset) :
                                               static_cast<void*>(slot.counters.data());
    }

    // Con memoria pinned raccogliamo prima i piani in un'area host contigua. L'evento
    // upload_begin esclude queste copie CPU. Lo stream esplicito abilita la copia asincrona.
    // Con memoria ordinaria ciascun piano viene invece trasferito separatamente.
    void upload() const {
        const Pixel* sources[]{job.cover, job.decisions, job.test};
        const auto n = band.pixels;
        if (slot.pinned) {
            for (std::size_t i = 0; i < band.inputs; i += n) {
                std::memcpy(slot.pinned + band.output + i, sources[i / n] + offset, n);
            }
        }
        slot.events.mark(upload_begin, slot.stream);
        if (slot.stream) {
            check(cudaMemcpyAsync(input(), slot.pinned + band.output, band.inputs,
                                  cudaMemcpyHostToDevice, slot.stream), "async upload");
        } else if (slot.pinned) {
            check(cudaMemcpy(input(), slot.pinned + band.output, band.inputs,
                             cudaMemcpyHostToDevice), "pinned upload");
        } else {
            for (std::size_t i = 0; i < band.inputs; i += n) {
                check(cudaMemcpy(input() + i, sources[i / n] + offset, n,
                                 cudaMemcpyHostToDevice), "pageable upload");
            }
        }
        slot.events.mark(upload_end, slot.stream);
    }

    // Punto di lancio M05. La sintassi <<<grid, block, bytes, stream>>> specifica numero di
    // blocchi per asse, thread per blocco, byte di memoria condivisa dinamica per blocco e coda
    // CUDA. Il parametro work descrive invece gli indici logici da visitare. Lo stesso piano
    // serve per una fascia singola e per un'immagine nel batch.
    void launch(const Launch& p, Pixel* output, Pixel* pixels, Count* partials) const {
        const auto stream = slot.stream;
        auto* counts = reinterpret_cast<Count*>(output);
        const auto n = band.pixels;
        const auto grid = dimensions(p.grid);
        const auto block = dimensions(p.block);
        const auto bytes = static_cast<std::size_t>(p.dynamic_bytes);
        const auto& t = p.tuning;
        const auto& work = p.mapping;
        switch (p.kernel) {
        case Kernel::histogram:
            if (t.aggregation == Aggregation::global) {
                optimized::global_histogram<<<grid, block, 0, stream>>>(work, pixels, counts);
            } else if (t.aggregation == Aggregation::warp) {
                optimized::warp_histogram<<<grid, block, 0, stream>>>(work, pixels, counts, t.subgroup);
            } else {
                optimized::shared_histogram<<<grid, block, bytes, stream>>>(
                    work, pixels, counts, partials, t.replicas, histogram_bins + t.padding);
            }
            break;
        case Kernel::merge:
            optimized::merge<<<grid, block, 0, stream>>>(partials, band.stages.front().blocks, counts);
            break;
        case Kernel::rs:
            optimized::rs<<<grid, block, bytes, stream>>>(work, pixels, job.width, counts + histogram_bins,
                                                        method(t.reduction), t.subgroup);
            break;
        case Kernel::fixture:
            optimized::fixture<<<grid, block, 0, stream>>>(work, pixels, pixels + n, output);
            break;
        case Kernel::fidelity:
            optimized::fidelity<<<grid, block, bytes, stream>>>(work, pixels, pixels + n, pixels + 2*n,
                                                               counts, method(t.reduction), t.subgroup);
            break;
        }
        check(cudaGetLastError(), name(p.kernel));
    }

    // Una sola sequenza di stadi per le fasce e per le immagini del batch.
    // Se la larghezza è inferiore a quattro, RS ha zero gruppi completi.
    // Il piano resta nel report ma il kernel non viene lanciato.
    void dispatch(Pixel* output, Pixel* pixels, Count* partials) const {
        for (const auto& stage : band.stages) {
            if (stage.work_items) launch(stage, output, pixels, partials);
        }
    }

    void compute() const {
        const auto stream = slot.stream;
        // Le atomiche e le riduzioni partono da zero, anche quando si riusa la memoria.
        // generate riscrive ogni byte in uscita e può saltare l'azzeramento.
        if (job.op != Operation::generate) {
            check(cudaMemsetAsync(slot.device, 0, band.output, stream), "clear band counters");
        }
        slot.events.mark(kernels_begin, stream);
        auto* partials = band.partial ? reinterpret_cast<Count*>(slot.device + band.output) : nullptr;
        dispatch(slot.device, input(), partials);
        slot.events.mark(kernels_end, stream);
    }

    void download() const {
        slot.events.mark(download_begin, slot.stream);
        if (slot.stream) {
            check(cudaMemcpyAsync(slot.pinned, slot.device, band.output, cudaMemcpyDeviceToHost,
                                  slot.stream), "async download");
        } else {
            check(cudaMemcpy(slot.pinned ? slot.pinned : destination(), slot.device, band.output,
                             cudaMemcpyDeviceToHost), "download");
        }
        slot.events.mark(download_end, slot.stream);
    }

    // collect attende la copia verso l'host prima di accedere alla memoria pinned. Per
    // ricomporre le fasce sommiamo i contatori, salvo il quinto campo di verify che conserva lo
    // scarto massimo. generate ha già scritto nella posizione corretta dell'immagine.
    void finish(AnalysisCounters& total, Timings& timings) const {
        slot.events.collect(timings);
        if (slot.pinned) std::memcpy(destination(), slot.pinned, band.output);
        if (job.op == Operation::generate) return;
        for (std::size_t i = 0; i < band.output / sizeof(Count); ++i) {
            const auto v = slot.counters[i];
            if (job.op == Operation::verify && i == 4) total[i] = std::max(total[i], v);
            else total[i] = checked_sum(total[i], v, "row band counters");
        }
    }
};

// Ogni gruppo in volo usa al massimo una fascia per stream. Dentro uno stream l'ordine è sempre
// copia in ingresso → kernel → copia in uscita. Senza overlap aspettiamo tutti gli stream a
// ogni passaggio di fase. Con overlap lasciamo che stream diversi avanzino a velocità diverse,
// nei limiti del dispositivo.
inline void process_wave(const std::vector<Chunk>& wave, bool overlap,
                         AnalysisCounters& total, Timings& timings) {
    const bool wait_between_phases = !overlap && wave.size() > 1;
    for (const auto& chunk : wave) chunk.upload();
    if (wait_between_phases) {
        for (const auto& chunk : wave) chunk.slot.events.wait(upload_end);
    }
    for (const auto& chunk : wave) chunk.compute();
    if (wait_between_phases) {
        for (const auto& chunk : wave) chunk.slot.events.wait(kernels_end);
    }
    for (const auto& chunk : wave) chunk.download();
    for (const auto& chunk : wave) chunk.finish(total, timings);
}

// L'anteprima del benchmark e l'esecuzione usano le stesse fasce, gli stessi controlli sui
// lanci e la stessa stima di memoria per stream.
struct PipelinePlan {
    Bands bands;
    BandPlan full, tail;
    std::uint64_t device_bytes{}, pinned_bytes{};
};

inline PipelinePlan prepare_pipeline(const Job& job, const ExecutionConfig& config, DeviceRun& run) {
    const auto& m = config.memory;
    run.memory = m;
    const auto bands = partition(job.height, m, run.limits.copy_engines);
    run.chunks = bands.count;
    auto full = prepare_band(job, config, run, bands.rows, bands.long_count);
    auto tail = prepare_band(job, config, run, bands.short_rows, bands.count - bands.long_count);
    // La fascia più alta determina la capacità necessaria per ogni slot. I parziali restano
    // sulla GPU, quindi non occupano spazio nella memoria host pinned.
    const auto data_bytes = checked_sum(full.inputs, full.output, "staging bytes");
    const auto bytes = checked_sum(data_bytes, full.partial, "device slab");
    return {bands, std::move(full), std::move(tail), bytes, m.pinned ? data_bytes : 0};
}

inline AnalysisCounters execute(const Job& job, const ExecutionConfig& config,
                                DeviceRun& run, Workspace& workspace) try {
    const auto& m = config.memory;
    const auto pipeline = prepare_pipeline(job, config, run);
    const auto& bands = pipeline.bands;
    const auto& full = pipeline.full;
    const auto& tail = pipeline.tail;
    workspace.prepare(run, pipeline.device_bytes, pipeline.pinned_bytes);

    AnalysisCounters total{};
    std::vector<Chunk> wave;
    wave.reserve(m.streams);
    std::size_t offset = 0;
    // process_wave raccoglie tutti i risultati prima del riuso degli slot. L'offset avanza di
    // un numero intero di righe anche quando l'ultima fascia è più corta.
    for (std::uint64_t i = 0; i < bands.count;) {
        wave.clear();
        while (i < bands.count && wave.size() < m.streams) {
            const auto& band = i < bands.long_count ? full : tail;
            wave.push_back({job, band, workspace[wave.size()], offset});
            offset += band.pixels;
            ++i;
        }
        process_wave(wave, m.overlap, total, run.timings);
    }
    if (!m.reuse) workspace.release();
    return total;
} catch (...) {
    workspace.discard();
    throw;
}

// M06 · Un solo trasferimento in ciascuna direzione per il gruppo di immagini, anche di
// dimensioni diverse. Conserviamo contatori distinti e concateniamo i pixel. I kernel delle
// singole immagini vengono eseguiti in sequenza sullo stesso stream, quindi l'area dei parziali
// è riutilizzabile e basta dimensionarla sul massimo.
inline std::vector<AnalysisCounters> execute_packed(const std::vector<Job>& jobs,
        const ExecutionConfig& config, DeviceRun& run, Workspace& workspace) try {
    run.memory = config.memory;
    run.chunks = jobs.size();
    std::vector<BandPlan> plans;
    std::uint64_t inputs{}, scratch{};
    for (const auto& job : jobs) {
        plans.push_back(prepare_band(job, config, run, job.height, 1));
        inputs = checked_sum(inputs, plans.back().pixels, "packed inputs");
        scratch = std::max<std::uint64_t>(scratch, plans.back().partial);
    }
    const auto outputs = checked_product(jobs.size(), sizeof(AnalysisCounters), "packed counters");
    const auto staging = checked_sum(outputs, inputs, "packed staging");
    workspace.prepare(run, checked_sum(staging, scratch, "packed allocation"),
                      run.memory.pinned ? staging : 0);
    auto& slot = workspace[0];
    std::vector<Pixel> pageable;
    if (!slot.pinned) pageable.resize(static_cast<std::size_t>(inputs));
    auto* host = slot.pinned ? slot.pinned + outputs : pageable.data();
    auto* pixels = slot.device + outputs + scratch;
    auto* partials = scratch ? reinterpret_cast<Count*>(slot.device + outputs) : nullptr;
    std::vector<AnalysisCounters> counters(jobs.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        std::memcpy(host + offset, jobs[i].cover, plans[i].pixels);
        offset += plans[i].pixels;
    }
    slot.events.mark(upload_begin);
    check(cudaMemcpy(pixels, host, static_cast<std::size_t>(inputs), cudaMemcpyHostToDevice), "packed upload");
    slot.events.mark(upload_end);
    check(cudaMemset(slot.device, 0, static_cast<std::size_t>(outputs)), "clear packed counters");
    slot.events.mark(kernels_begin);
    offset = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Chunk chunk{jobs[i], plans[i], slot, 0};
        chunk.dispatch(slot.device + i * sizeof(AnalysisCounters), pixels + offset, partials);
        offset += plans[i].pixels;
    }
    slot.events.mark(kernels_end);
    slot.events.mark(download_begin);
    void* destination = slot.pinned ? static_cast<void*>(slot.pinned) : static_cast<void*>(counters.data());
    check(cudaMemcpy(destination, slot.device, static_cast<std::size_t>(outputs), cudaMemcpyDeviceToHost),
          "packed download");
    slot.events.mark(download_end);
    slot.events.collect(run.timings);
    if (slot.pinned) std::memcpy(counters.data(), slot.pinned, static_cast<std::size_t>(outputs));
    if (!run.memory.reuse) workspace.release();
    return counters;
} catch (...) {
    workspace.discard();
    throw;
}

} // namespace stegano::compute::gpu
