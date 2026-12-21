#pragma once

#include <cuda_runtime.h>
#include "stegano/domain/analysis.hpp"

// Operazioni elementari condivise da M04, M05 e M08B. Una volta scelto
// l'indice, ogni variante deve leggere gli stessi pixel e classificare lo
// stesso gruppo. Il kernel chiamante decide dove accumulare i contributi.
namespace stegano::compute::gpu {

using Count = unsigned long long;  // Contatori a 64 bit compatibili con atomicAdd.
using Pixel = unsigned char;       // PGM a 8 bit, intensità da 0 a 255.
inline constexpr unsigned histogram_bins = 256;
inline constexpr unsigned rs_fields = 4 * 3;
inline constexpr unsigned fidelity_fields = 5;

__device__ inline unsigned distance(int a, int b) {
    return static_cast<unsigned>(a > b ? a - b : b - a);
}

// La funzione di discriminazione RS misura la variazione tra vicini.
// Per [10, 12, 12, 11] si ottiene |10-12| + |12-12| + |12-11| = 3.
__device__ inline unsigned variation(int a, int b, int c, int d) {
    return distance(a, b) + distance(b, c) + distance(c, d);
}

// Il callback riceve l'inizio di una terna e due variazioni. M04 aggiorna
// contatori globali atomici, M05 e M08B contatori privati del thread.
// Il compilatore conosce il tipo del callback per ciascun kernel.
template<class Tally>
__device__ inline void observe_group(Count* counts, const Pixel* data, Count width,
                                     Count groups_per_row, Count i, Tally tally) {
    constexpr auto stride = domain::RsCounts::group_width;
    static_assert(stride == 4, "RS mask [0,1,1,0] requires four samples");

    // i è un indice di gruppo. Con una riga di 5 pixel esiste un solo gruppo
    // completo. Il gruppo 1 comincia al pixel 5, lasciando il pixel 4 alla
    // sola analisi dell'istogramma. Il chiamante esclude i domini vuoti.
    const auto* v = data + (i / groups_per_row) * width + (i % groups_per_row) * stride;

    const auto observe = [&](Count* out, int a, int b, int c, int d) {
        // La maschera M = [0,1,1,0] cambia solo i campioni centrali.
        // +M inverte il bit meno significativo. -M usa lo spostamento opposto.
        // Si lavora in int perché con -M si possono ottenere -1 e 256.
        const int db = (b & 1) ? -1 : 1;
        const int dc = (c & 1) ? -1 : 1;
        const auto base = variation(a, b, c, d);
        tally(out,     base, variation(a, b + db, c + dc, d));
        tally(out + 3, base, variation(a, b - db, c - dc, d));
    };

    // Quattro terne (regolari, singolari, invariati), sempre nello stesso
    // ordine. La seconda coppia ripete il test invertendo tutti e quattro
    // gli LSB in registri locali. L'immagine in memoria resta intatta.
    observe(counts,     v[0],     v[1],     v[2],     v[3]);
    observe(counts + 6, v[0] ^ 1, v[1] ^ 1, v[2] ^ 1, v[3] ^ 1);
}

// La CPU prepara una decisione per pixel con un seme riproducibile.
// 2 conserva il campione. 0 o 1 sostituisce unicamente il bit meno significativo.
__device__ inline Pixel expected(Pixel original, Pixel decision) {
    return decision == 2 ? original : static_cast<Pixel>((original & 0xfeU) | decision);
}

} // namespace stegano::compute::gpu
