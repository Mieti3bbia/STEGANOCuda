#pragma once

#include "pixel_ops.cuh"
#include "stegano/execution/traversal.hpp"

// M04 · Versione di riferimento su GPU. In naive_pipeline.cuh la CPU
// trasferisce un'immagine intera e azzera i contatori una sola volta.
// Qui le funzioni __global__ sono i punti di ingresso eseguiti dai thread.
// Le funzioni __device__ sono richiamate direttamente da quei thread.
namespace stegano::compute::naive {

using gpu::Count;
using gpu::Pixel;

// Il dominio è espresso nell'unità del kernel. Per l'istogramma le colonne
// sono pixel, per RS sono gruppi orizzontali completi di quattro pixel.
struct Domain {
    Count columns, rows;
    bool spatial;
};

struct Fidelity {
    Count bit_errors, unexpected, changed, squared_error;
    unsigned maximum;
};

__device__ inline execution::WorkCursor cursor(Domain work) {
    // 1. Dal thread locale alla coordinata globale lungo ciascun asse.
    //    La conversione a Count precede la moltiplicazione per evitare
    //    overflow a 32 bit nelle griglie di grandi dimensioni.
    const Count x = Count(blockIdx.x) * blockDim.x + threadIdx.x;
    const Count y = Count(blockIdx.y) * blockDim.y + threadIdx.y;
    // 2. In modalità 1D si appiattisce tutto su una riga. In 2D si conserva
    //    la geometria. WorkCursor::advance salta l'intera griglia a ogni passo.
    //    Esempio 1D con 3 blocchi di 32 thread. Il thread 5 del blocco 1
    //    visita 37, 133, 229... finché l'indice resta nel dominio.
    return {work.spatial ? work.columns : work.columns * work.rows,
            work.spatial ? work.rows : 1ULL, x, x, y,
            Count(gridDim.x) * blockDim.x, Count(gridDim.y) * blockDim.y};
}

// Un aggiornamento atomico in memoria globale per pixel. Se due thread
// leggono la stessa intensità, atomicAdd preserva entrambi i contributi.
// Su un'immagine costante tutti competono per lo stesso indirizzo.
// M05 studia come ridurre questa contesa aggregando i contributi.
__global__ void histogram(Domain work, const Pixel* data, Count* bins) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        atomicAdd(bins + data[item.index()], 1ULL);
    }
}

// Il buffer counts punta già oltre i 256 bin. Ogni gruppo produce quattro
// aggiornamenti globali, uno per ciascuna coppia immagine/maschera.
// Il lancio viene omesso se width < 4 (nessun gruppo completo).
__global__ void rs(Domain groups, const Pixel* data, Count width, Count* counts) {
    for (auto item = cursor(groups); item.valid(); item.advance()) {
        gpu::observe_group(counts, data, width, groups.columns, item.index(),
            [](Count* triple, unsigned before, unsigned after) {
                // Se la variazione aumenta il gruppo è regolare (0).
                // Se diminuisce è singolare (1), altrimenti è invariato (2).
                const auto category = after > before ? 0 : after < before ? 1 : 2;
                atomicAdd(triple + category, 1ULL);
            });
    }
}

// Ogni indice ha un solo proprietario. La scrittura di output[i] è quindi
// indipendente dalle altre e può avvenire senza atomiche o barriere.
__global__ void fixture(Domain work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        output[i] = gpu::expected(cover[i], decisions[i]);
    }
}

// Verifica due proprietà distinte. bit_errors conta gli LSB errati solo
// sui pixel selezionati. unexpected confronta l'intero campione atteso su
// tutta l'immagine, rilevando anche variazioni nei sette bit superiori.
__global__ void fidelity(Domain work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Fidelity* counts) {
    for (auto item = cursor(work); item.valid(); item.advance()) {
        const auto i = item.index();
        const auto value = test[i];
        if (decisions[i] != 2 && (value & 1U) != decisions[i]) {
            atomicAdd(&counts->bit_errors, 1ULL);
        }
        if (value != gpu::expected(cover[i], decisions[i])) {
            atomicAdd(&counts->unexpected, 1ULL);
        }
        // Le altre tre statistiche confrontano il test con l'originale.
        // Un delta nullo lascia invariati somma, massimo e pixel modificati.
        const unsigned delta = gpu::distance(value, cover[i]);
        if (delta) {
            atomicAdd(&counts->changed, 1ULL);
            atomicAdd(&counts->squared_error, Count(delta) * delta);
            atomicMax(&counts->maximum, delta);
        }
    }
}

} // namespace stegano::compute::naive
