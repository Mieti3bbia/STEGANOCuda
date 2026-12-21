#pragma once

#include "pixel_ops.cuh"
#include "stegano/execution/traversal.hpp"

namespace stegano::compute::optimized {

using gpu::Count;
using gpu::Pixel;
using execution::Mapping;

// M05 · Un blocco può essere 2D. Per organizzare il lavoro cooperativo numeriamo i thread con x
// che varia più rapidamente. In un blocco 8 × 4 il thread (3, 1) ha rango 11. Tutti i 32 thread
// appartengono allo stesso warp. Questo rango è locale al blocco.
__device__ inline unsigned rank() { return threadIdx.y * blockDim.x + threadIdx.x; }
__device__ inline unsigned size() { return blockDim.x * blockDim.y; }

template<class Visit>
__device__ inline void traverse(Mapping work, Visit fn) {
    // Mapping::visit in traversal.hpp esegue due cicli. Il primo assegna tile al blocco con
    // passo gridDim. Il secondo assegna elementi della tile al thread con passo blockDim. Con
    // una tile 16 × 4 e un blocco 8 × 4, (3, 1) visita (3, 1) e (11, 1) se entrambe le colonne
    // esistono. La funzione fn riceve l'indice assoluto nel dominio del kernel.
    work.visit(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y,
               threadIdx.x, threadIdx.y, blockDim.x, blockDim.y, fn);
}

// 1. Strategia global. A differenza della singola atomicAdd per pixel del kernel naive, qui
// ogni thread comprime i valori consecutivi nel proprio ordine di visita. Per 7, 7, 3 pubblica
// due incrementi (+2 nel bin 7 e +1 nel bin 3). L'ultimo gruppo è ancora in sospeso all'uscita
// dal ciclo.
__global__ void global_histogram(Mapping work, const Pixel* data, Count* bins) {
    Count pending = 0;
    unsigned last = 0;
    traverse(work, [&](Count i) {
        const unsigned bin = data[i];
        if (pending && bin != last) {
            atomicAdd(bins + last, pending);
            pending = 0;
        }
        last = bin;
        ++pending;
    });
    if (pending) atomicAdd(bins + last, pending);
}

// 2. Strategia warp. I thread che in questo passo hanno lo stesso valore nello stesso
// sottogruppo eleggono un solo scrittore. La chiave codifica il numero di sottogruppo e gli 8
// bit del pixel. Due sottogruppi possono quindi aggiornare lo stesso bin in modo indipendente.
__global__ void warp_histogram(Mapping work, const Pixel* data, Count* bins, unsigned subgroup) {
    const unsigned lane = rank() % 32;
    traverse(work, [&](Count i) {
        const unsigned bin = data[i];
        const unsigned key = (lane / subgroup) * 256 + bin;
        // Sul bordo alcune lane del warp possono essere inattive. Partecipano solo quelle
        // presenti in mask a questa istruzione. Un eventuale gruppo diviso produce più
        // atomiche, conservando esattamente un contributo per pixel.
        const unsigned mask = __activemask();
#if __CUDA_ARCH__ >= 700
        const unsigned peers = __match_any_sync(mask, key);
#else
        // Sui dispositivi precedenti a Volta si trasmette a turno una chiave e si raccolgono
        // con ballot le lane che la possiedono. Ogni giro elimina dalla ricerca almeno la lane
        // selezionata.
        unsigned remaining = mask, peers = 0;
        while (remaining) {
            const unsigned selected = __shfl_sync(mask, key, __ffs(remaining) - 1);
            const unsigned same = __ballot_sync(mask, selected == key);
            if (selected == key) peers = same;
            remaining &= ~same;
        }
#endif
        // __ffs numera i bit da 1. Sottraendo 1 si ottiene la lane capofila, che aggiunge al
        // contatore globale il numero di bit a 1 in peers.
        if (lane == unsigned(__ffs(peers) - 1)) atomicAdd(bins + bin, Count(__popc(peers)));
    });
}

// 3 e 4. Le strategie block e partial usano contatori in memoria condivisa, privati del blocco.
// Si inizializzano una volta per tutte le tile del blocco. Le repliche distribuiscono gli
// aggiornamenti concorrenti dello stesso bin fra più indirizzi.
__device__ inline Count* clear_histogram(Count* hist, unsigned replicas, unsigned pitch) {
    const unsigned tid = rank();
    // Tutti collaborano ad azzerare le repliche. Anche i thread senza pixel validi raggiungono
    // la barriera, così nessun incremento può precedere l'ultimo azzeramento.
    for (unsigned i = tid; i < replicas * pitch; i += size()) hist[i] = 0;
    __syncthreads();
    // pitch = 256 + padding. Il padding separa le righe in memoria e non introduce nuovi
    // livelli di grigio. Ogni thread riceve la base della propria replica.
    return hist + (tid % replicas) * pitch;
}

// La barriera attende gli ultimi incrementi nella memoria condivisa. Ora è sicuro leggere anche
// i contatori aggiornati dagli altri warp del blocco.
__device__ inline void flush_histogram(const Count* hist, Count* bins, Count* partials,
                                       unsigned replicas, unsigned pitch) {
    __syncthreads();
    const unsigned tid = rank();

    // Un solo thread per blocco somma tutte le repliche di ciascun bin. Con block aggiorna il
    // totale globale se diverso da zero. Con partial scrive tutti i 256 valori, zeri inclusi,
    // nella riga esclusiva del blocco. La riga non richiede atomiche globali.
    const Count block = Count(blockIdx.y) * gridDim.x + blockIdx.x;
    for (unsigned bin = tid; bin < 256; bin += size()) {
        Count total = 0;
        for (unsigned r = 0; r < replicas; ++r) total += hist[r * pitch + bin];
        if (partials) partials[block * 256 + bin] = total;
        else if (total) atomicAdd(bins + bin, total);
    }
}

// Il terzo argomento del lancio CUDA riserva i byte di hist. L'atomicAdd locale resta
// necessaria perché thread diversi possono scegliere la stessa replica e lo stesso bin.
__global__ void shared_histogram(Mapping work, const Pixel* data, Count* bins, Count* partials,
                                 unsigned replicas, unsigned pitch) {
    extern __shared__ Count hist[];
    auto* local = clear_histogram(hist, replicas, pitch);
    traverse(work, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    flush_histogram(hist, bins, partials, replicas, pitch);
}

// Solo per partial. Il kernel precedente ha completato tutte le righe nello stesso stream. Un
// thread per colonna somma i contributi dei blocchi. Le lane adiacenti leggono contatori
// contigui di ogni riga. Il passo di griglia copre i 256 bin anche con pochi thread.
__global__ void merge(const Count* partials, Count blocks, Count* bins) {
    const Count stride = Count(gridDim.x) * blockDim.x;
    for (Count bin = Count(blockIdx.x) * blockDim.x + threadIdx.x; bin < 256; bin += stride) {
        Count total = 0;
        for (Count b = 0; b < blocks; ++b) total += partials[b * 256 + bin];
        bins[bin] = total;
    }
}

// generate applica le decisioni già calcolate sulla CPU. L'assegnazione esclusiva degli indici
// permette scritture indipendenti e rende il risultato riproducibile anche cambiando tile.
__global__ void fixture(Mapping work, const Pixel* cover, const Pixel* decisions, Pixel* output) {
    traverse(work, [&](Count i) { output[i] = gpu::expected(cover[i], decisions[i]); });
}

// La riduzione RS somma 12 contatori (4 prove × 3 esiti). Per verify si sommano i primi quattro
// campi e si conserva il massimo errore assoluto nel quinto. Lo zero iniziale è neutro in
// entrambi i casi.
template<int N>
__device__ inline Count combine(int field, Count a, Count b) {
    return N == gpu::fidelity_fields && field == 4 ? (a > b ? a : b) : a + b;
}

enum class Method { thread, shuffle, shared };

// Riduzione dei risultati privati. Il metodo thread lascia a ciascun thread il compito di
// pubblicare i propri valori. shared sceglie un capofila per blocco, shuffle uno per
// sottogruppo. La combinazione finale tra blocchi usa sempre atomiche globali.
template<int N>
__device__ inline void reduce(Count (&values)[N], Count* output, Method method, unsigned subgroup) {
    extern __shared__ Count scratch[];
    const unsigned tid = rank();
    const unsigned threads = size();
    bool leader = true;
    // In memoria condivisa scratch è una matrice [campo][thread]. A parità di campo i thread
    // consecutivi accedono a celle contigue.
    if (method == Method::shared) {
#pragma unroll
        for (int j = 0; j < N; ++j) scratch[j * threads + tid] = values[j];
        // Con cinque contributi si combinano (0, 3) e (1, 4), mentre il 2 resta valido. Il giro
        // successivo parte con tre elementi. La barriera a ogni giro include i thread ormai
        // senza coppia.
        __syncthreads();
        for (unsigned live = threads; live > 1; live = execution::next_width(live)) {
            if (tid < live / 2) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const unsigned idx = j * threads + tid;
                    scratch[idx] = combine<N>(j, scratch[idx], scratch[idx + execution::next_width(live)]);
                }
            }
            __syncthreads();
        }
        leader = tid == 0;
        if (leader) {
#pragma unroll
            for (int j = 0; j < N; ++j) values[j] = scratch[j * threads];
        }
    } else if (method == Method::shuffle) {
        // I thread scambiano valori nei registri con __shfl_sync. La maschera include tutti i
        // thread esistenti del warp, anche quelli con contributo nullo. Con 35 thread l'ultimo
        // warp usa solo i tre bit meno significativi.
        const unsigned lane = tid % 32;
        const unsigned available = threads - (tid - lane);
        const unsigned mask = available >= 32 ? ~0U : (1U << available) - 1;
        const unsigned local = lane % subgroup;
        for (unsigned step = subgroup / 2; step; step /= 2) {
            // Se manca il partner si legge la propria lane e si salta combine. Anche in quel
            // caso la lane partecipa alla stessa istruzione collettiva delle altre.
            const auto src = execution::shuffle_source(lane, available, subgroup, step);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const Count other = __shfl_sync(mask, values[j], int(src));
                if (src != lane) values[j] = combine<N>(j, values[j], other);
            }
        }
        leader = local == 0;
    }
    if (leader) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            // Uno zero non modifica né la somma né il massimo di valori non negativi. Saltarlo
            // evita aggiornamenti globali inutili.
            if (!values[j]) continue;
            if (N == gpu::fidelity_fields && j == 4) atomicMax(output + j, values[j]);
            else atomicAdd(output + j, values[j]);
        }
    }
}

// Stessi quattro test di M04. Ogni thread accumula in privato le terne
// di tutti i gruppi che visita. Fin qui nessun altro thread scrive in values.
__device__ inline void observe_group(Count* values, const Pixel* data, Count width, Count i) {
    gpu::observe_group(values, data, width, width / domain::RsCounts::group_width, i,
        [](Count* triple, unsigned before, unsigned after) {
            triple[0] += after > before;
            triple[1] += after < before;
            triple[2] += after == before;
        });
}

__global__ void rs(Mapping work, const Pixel* data, Count width, Count* counts,
                   Method method, unsigned subgroup) {
    Count values[gpu::rs_fields]{};
    traverse(work, [&](Count i) { observe_group(values, data, width, i); });
    // Ogni thread ha visitato zero o più gruppi orizzontali completi di quattro pixel. La
    // riduzione avviene una sola volta, dopo tutte le visite. Vi partecipano anche i thread
    // rimasti a zero.
    reduce(values, counts, method, subgroup);
}

// verify separa gli errori sui bit selezionati (2 indica pixel escluso) dagli scostamenti
// rispetto all'immagine attesa. Rispetto alla cover misura inoltre pixel cambiati, somma dei
// quadrati e scarto massimo. Il calcolo di BER, MSE e PSNR avviene sull'host.
__global__ void fidelity(Mapping work, const Pixel* cover, const Pixel* decisions,
                         const Pixel* test, Count* counts, Method method, unsigned subgroup) {
    Count values[gpu::fidelity_fields]{};
    traverse(work, [&](Count i) {
        const auto pixel = test[i];
        const Count delta = gpu::distance(pixel, cover[i]);
        values[0] += decisions[i] != 2 && (pixel & 1U) != decisions[i];
        values[1] += pixel != gpu::expected(cover[i], decisions[i]);
        values[2] += delta != 0;
        values[3] += delta * delta;
        values[4] = delta > values[4] ? delta : values[4];
    });
    reduce(values, counts, method, subgroup);
}

} // namespace stegano::compute::optimized
