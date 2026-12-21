#pragma once

#include "optimized.cuh"

namespace stegano::compute::scheduled {

using gpu::Count;
using gpu::Pixel;
using execution::Mapping;
using execution::TileSchedule;
using execution::TileRange;

// M08B · Istogramma e RS hanno domini diversi e code indipendenti. next conta i lotti assegnati
// ai blocchi. I puntatori opzionali raccolgono informazioni solo nei passaggi diagnostici,
// fuori dalle misure dei kernel di analisi.
struct Queue {
    TileSchedule policy;
    unsigned chunk;
    Count* next;
    unsigned* owner{};
    unsigned* duplicate{};
    Count* attempts{};
};

__device__ inline Count block_id() { return Count(blockIdx.y) * gridDim.x + blockIdx.x; }

// Un task corrisponde a una tile. Tutti i thread di un blocco visitano la stessa sequenza di
// tile. Il lavoro interno alla tile dipende da threadIdx e resta uguale per le quattro
// politiche, così il confronto isola l'assegnazione ai blocchi.
template<class Visit>
__device__ inline void tasks(Mapping m, Queue q, Visit visit) {
    __shared__ Count ticket;
    const auto b = block_id();
    const auto count = m.tiles();
    const auto blocks = Count(gridDim.x) * gridDim.y;
    const bool leader = optimized::rank() == 0;
    for (;;) {
        TileRange range;
        if (q.policy == TileSchedule::dynamic) {
            // Solo il thread 0 prenota un lotto con un'atomica globale. Il valore precedente
            // del contatore identifica il lotto. Con chunk=3 il ticket 2 assegna le tile 6, 7 e
            // 8, se esistono. attempts include la richiesta finale a coda esaurita.
            if (leader) {
                ticket = atomicAdd(q.next, 1ULL);
                if (q.attempts) ++q.attempts[b];
            }
            __syncthreads();
            // La barriera rende visibile il ticket in memoria condivisa. Tutto il blocco decide
            // insieme se terminare, evitando di lasciare altri thread in attesa.
            range = TileRange::claim(count, q.chunk, ticket);
            if (range.first == count) break;
        } else {
            // Nelle politiche statiche la formula in traversal.hpp assegna al blocco una tile,
            // un intervallo contiguo oppure una successione ciclica. Nessun accesso al
            // contatore globale.
            range = TileRange::fixed(q.policy, count, blocks, b);
        }
        for (auto id = range.first; id < range.end; id += range.stride) {
            // La diagnosi registra blocco + 1 perché 0 significa tile mai visitata. atomicCAS
            // conserva il primo proprietario e segnala qualunque seconda visita, anche da parte
            // dello stesso blocco.
            if (leader && q.owner && atomicCAS(q.owner + id, 0U, unsigned(b + 1)) != 0)
                atomicExch(q.duplicate, 1U);
            visit(id);
        }
        if (q.policy != TileSchedule::dynamic) break;
        // Anche un warp veloce deve attendere che gli altri abbiano finito di usare il ticket
        // prima della prenotazione successiva. Partecipano anche i thread senza elementi nel
        // bordo della tile.
        __syncthreads();
    }
}

template<class Visit>
__device__ inline void traverse(Mapping m, Queue q, Visit visit) {
    tasks(m, q, [&](Count id) {
        // L'identificativo lineare diventa (colonna, riga) nella griglia delle tile. Da qui in
        // poi il mapping è lo stesso del percorso ottimizzato M05.
        m.visit_tile(id % m.tiles_x(), id / m.tiles_x(), threadIdx.x, threadIdx.y,
                     blockDim.x, blockDim.y, visit);
    });
}

// I contatori condivisi sopravvivono ai cambi di tile. Si pubblicano una volta sola per blocco,
// anche se il numero di ticket acquisiti varia fra blocchi.
__global__ void histogram(Mapping m, Queue q, const Pixel* data, Count* bins,
                          unsigned replicas, unsigned pitch) {
    extern __shared__ Count hist[];
    auto* local = optimized::clear_histogram(hist, replicas, pitch);
    traverse(m, q, [&](Count i) { atomicAdd(local + data[i], 1ULL); });
    optimized::flush_histogram(hist, bins, nullptr, replicas, pitch);
}

// Ogni thread conserva i propri 12 contatori per tutte le tile assegnate al blocco. La
// riduzione segue esattamente quella del percorso ottimizzato.
__global__ void rs(Mapping m, Queue q, const Pixel* data, Count width, Count* result,
                   optimized::Method method, unsigned subgroup) {
    Count sums[gpu::rs_fields]{};
    traverse(m, q, [&](Count i) { optimized::observe_group(sums, data, width, i); });
    optimized::reduce(sums, result, method, subgroup);
}

// Controllo separato con la stessa politica, griglia, forma del blocco e prenotazione di
// memoria condivisa. La somma degli ID + 1 rende osservabili le visite senza caricare pixel. È
// un confronto del costo di scheduling, non un tempo da sottrarre automaticamente all'analisi.
__global__ void control(Mapping m, Queue q, Count* sums) {
    Count value = 0;
    tasks(m, q, [&](Count id) { value += id + 1; });
    if (optimized::rank() == 0) sums[block_id()] = value;
}

} // namespace stegano::compute::scheduled
