#pragma once

#include "kernels/naive.cuh"
#include "launch_plan.cuh"
#include "stegano/domain/fixture.hpp"

#include <limits>

namespace stegano::compute::gpu::naive_pipeline {

using domain::Image;
using namespace execution;

// M04 · Il percorso sincrono possiede buffer temporanei per una sola
// immagine. Le dimensioni passate al costruttore sono numeri di elementi.
// release() segnala gli errori normali. Il distruttore libera le risorse
// ancora attive se una copia o un lancio solleva un'eccezione.
template<class T>
class Buffer {
public:
    explicit Buffer(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("invalid CUDA allocation size");
        }
        bytes_ = count * sizeof(T);
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes_), "cudaMalloc");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr_) cudaFree(ptr_); }

    T* get() const { return ptr_; }
    void clear() { check(cudaMemset(ptr_, 0, bytes_), "clear device counters"); }
    void upload(const T* src) {
        check(cudaMemcpy(ptr_, src, bytes_, cudaMemcpyHostToDevice), "copy host to device");
    }
    void download(T* dst) const {
        check(cudaMemcpy(dst, ptr_, bytes_, cudaMemcpyDeviceToHost), "copy device to host");
    }
    void release() {
        check(cudaFree(std::exchange(ptr_, nullptr)), "cudaFree");
    }

private:
    T* ptr_{};
    std::size_t bytes_;
};

inline naive::Domain work(const Launch& plan) { return {plan.columns, plan.rows, plan.spatial}; }

// Il primo controllo intercetta errori di lancio. La sincronizzazione
// attende il lavoro già inviato e rende visibili gli errori di esecuzione.
// M04 mantiene questa attesa dopo ciascun kernel, anche tra istogramma e RS.
inline void completed(Kernel kernel) {
    check(cudaGetLastError(), execution::name(kernel));
    check(cudaDeviceSynchronize(), execution::name(kernel));
}

// L'ordine di run.launches è anche l'ordine di esecuzione. La stima in
// byte serve sia all'anteprima del benchmark sia al controllo prima delle
// allocazioni. In analyze le due letture condividono la stessa immagine.
inline std::uint64_t prepare(Operation op, const ExecutionConfig& config, DeviceRun& run,
                             std::size_t width, std::size_t height, std::size_t pixels) {
    if (op == Operation::analyze) {
        plan(config, run, Kernel::histogram, naive::histogram, width, height, 1);
        plan(config, run, Kernel::rs, naive::rs, width, height, 1);
        return checked_sum(pixels, sizeof(AnalysisCounters), "analysis allocation");
    }
    if (op == Operation::generate) {
        plan(config, run, Kernel::fixture, naive::fixture, width, height, 1);
        return checked_product(pixels, 3, "trial allocation");
    }
    plan(config, run, Kernel::fidelity, naive::fidelity, width, height, 1);
    return checked_sum(checked_product(pixels, 3, "verification inputs"), sizeof(naive::Fidelity),
                       "verification allocation");
}

// Gli eventi delimitano solo il trasferimento verso la CPU. La raccolta
// legge anche i tempi di upload e dei kernel, registrati sullo stesso stream.
template<class T>
inline void download(Events& events, Timings& timings, const Buffer<T>& buffer, T* destination) {
    events.mark(download_begin);
    buffer.download(destination);
    events.mark(download_end);
    events.collect(timings);
}

inline void analyze(const Image& image, DeviceRun& run, AnalysisCounters& values) {
    const auto& hist = run.launches.front();
    const auto& groups = run.launches.back();
    const auto n = image.pixels().size();
    Events events;
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> pixels(n);
    Buffer<Count> counters(values.size());
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    pixels.upload(image.pixels().data());
    events.mark(upload_end);
    // I due kernel scrivono in regioni disgiunte. L'azzeramento dei 268
    // contatori precede l'evento di inizio comune e avviene a ogni chiamata.
    counters.clear();
    events.mark(kernels_begin);
    naive::histogram<<<dimensions(hist.grid), dimensions(hist.block)>>>(
        work(hist), pixels.get(), counters.get());
    // Se l'immagine è più stretta di 4 pixel, l'istogramma chiude da
    // solo l'intervallo. In caso contrario lo chiude il kernel RS.
    if (!groups.work_items) events.mark(kernels_end);
    completed(hist.kernel);
    if (groups.work_items) {
        naive::rs<<<dimensions(groups.grid), dimensions(groups.block)>>>(
            work(groups), pixels.get(), image.width(), counters.get() + histogram_bins);
        events.mark(kernels_end);
        completed(groups.kernel);
    }
    download(events, run.timings, counters, values.data());
    counters.release();
    pixels.release();
}

// Le decisioni sono state generate dalla CPU prima dell'upload. Dopo il
// kernel lo stesso vettore host può contenere l'immagine prodotta.
inline void generate(const Image& cover, Image::Pixels& bits, DeviceRun& run, Events& events) {
    const auto& launch = run.launches.front();
    const auto n = cover.pixels().size();
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> input(n), decisions(n), output(n);
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    events.mark(upload_end);
    events.mark(kernels_begin);
    naive::fixture<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), output.get());
    events.mark(kernels_end);
    completed(launch.kernel);
    download(events, run.timings, output, bits.data());
    output.release();
    decisions.release();
    input.release();
}

// Tre piani di ingresso, un unico record di uscita. Il kernel confronta
// l'immagine osservata sia con l'originale sia con i bit previsti.
inline domain::RawFidelity verify(const Image& cover, const Image& test,
                                  const Image::Pixels& bits, DeviceRun& run, Events& events) {
    const auto& launch = run.launches.front();
    const auto n = cover.pixels().size();
    events.create();
    const auto allocated = Clock::now();
    Buffer<Pixel> input(n), decisions(n), observed(n);
    Buffer<naive::Fidelity> counts(1);
    run.timings.allocation_ms = elapsed(allocated);
    events.mark(upload_begin);
    input.upload(cover.pixels().data());
    decisions.upload(bits.data());
    observed.upload(test.pixels().data());
    events.mark(upload_end);
    counts.clear();
    events.mark(kernels_begin);
    naive::fidelity<<<dimensions(launch.grid), dimensions(launch.block)>>>(
        work(launch), input.get(), decisions.get(), observed.get(), counts.get());
    events.mark(kernels_end);
    completed(launch.kernel);
    naive::Fidelity raw{};
    download(events, run.timings, counts, &raw);
    counts.release();
    observed.release();
    decisions.release();
    input.release();
    return {raw.bit_errors, raw.unexpected, raw.changed, raw.squared_error, raw.maximum};
}

} // namespace stegano::compute::gpu::naive_pipeline
