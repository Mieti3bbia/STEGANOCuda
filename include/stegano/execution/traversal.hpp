#pragma once

// Le funzioni di indicizzazione sono le stesse nei kernel CUDA e nei test di copertura su CPU.
// In 1D rappresentiamo il dominio come (numero di elementi, 1).
#if defined(__CUDACC__) || defined(__CUDA__)
#define STEGANO_HD __host__ __device__
#else
#define STEGANO_HD
#endif

namespace stegano::execution {

// Il cursore percorre prima le colonne. x0 ricorda da dove ripartire su ogni riga assegnata.
// Nel kernel naive si attraversa direttamente il dominio dei pixel o dei gruppi RS. Nel
// percorso ottimizzato si usa un cursore per le tile e uno per gli elementi di ogni tile.
struct WorkCursor {
    using Index = unsigned long long;
    Index columns, rows, x0, x, y, stride_x, stride_y;

    STEGANO_HD bool valid() const { return x < columns && y < rows; }
    STEGANO_HD Index index() const { return y * columns + x; }

    // Si parte sempre da un elemento valido. Confrontare il passo con lo spazio residuo prima
    // di sommare evita overflow. La riga rows indica fine del dominio.
    STEGANO_HD void advance() {
        if (stride_x < columns - x) {
            x += stride_x;
        } else {
            x = x0;
            y = stride_y < rows - y ? y + stride_y : rows;
        }
    }
};

// Una tile è un rettangolo di lavoro. Un blocco CUDA è un insieme di thread. Le due dimensioni
// possono differire. Il numero di blocchi nella griglia può inoltre essere minore o maggiore
// del numero di tile.
struct Mapping {
    using Index = WorkCursor::Index;
    Index columns, rows, tile_width, tile_height;

    // Divisione arrotondata per eccesso senza rischiare overflow nella somma. Host e
    // dispositivo ottengono lo stesso numero di tile, comprese quelle parziali sul bordo.
    STEGANO_HD Index tiles_x() const { return columns / tile_width + (columns % tile_width != 0); }
    STEGANO_HD Index tiles_y() const { return rows / tile_height + (rows % tile_height != 0); }
    STEGANO_HD Index tiles() const { return tiles_x() * tiles_y(); }

    // 2. Dentro la tile, il thread (tx, ty) visita gli elementi a passo (dx, dy). Prima
    // ritagliamo la tile alla dimensione residua, poi trasformiamo ogni coordinata locale in un
    // indice lineare. Con 37 colonne e tile larghe 16 l'ultima tile contiene solo le colonne
    // 32..36. Anche lo scheduler M08B passa per questo ciclo.
    template<class Visit>
    STEGANO_HD void visit_tile(Index column, Index row, unsigned tx, unsigned ty,
                               unsigned dx, unsigned dy, Visit fn) const {
        const auto left = column * tile_width;
        const auto top = row * tile_height;
        const auto width = columns - left < tile_width ? columns - left : tile_width;
        const auto height = rows - top < tile_height ? rows - top : tile_height;
        WorkCursor item{width, height, tx, tx, ty, dx, dy};
        for (; item.valid(); item.advance()) {
            fn((top + item.y) * columns + left + item.x);
        }
    }

    template<class Visit>
    STEGANO_HD void visit(unsigned bx, unsigned by, unsigned gx, unsigned gy,
                          unsigned tx, unsigned ty, unsigned dx, unsigned dy, Visit fn) const {
        // 1. Il blocco (bx, by) visita le tile (bx + i·gx, by + j·gy). Con 3 tile in
        // orizzontale e una griglia di 2 blocchi, il blocco 0 visita le tile 0 e 2, il blocco 1
        // visita la tile 1.
        WorkCursor tile{tiles_x(), tiles_y(), bx, bx, by, gx, gy};
        for (; tile.valid(); tile.advance()) {
            visit_tile(tile.x, tile.y, tx, ty, dx, dy, fn);
        }
    }
};

enum class TileSchedule { legacy, per_tile, contiguous, cyclic, dynamic };

// M08B identifica le tile per riga, da sinistra a destra. Ogni intervallo è semiaperto [first,
// end). Per 7 tile e 3 blocchi, contiguous assegna {0,1,2}, {3,4}, {5,6}. I primi r blocchi
// assorbono il resto della divisione.
struct TileRange {
    using Index = WorkCursor::Index;
    Index first, end, stride;

    STEGANO_HD static TileRange fixed(TileSchedule policy, Index tiles, Index blocks, Index block) {
        if (policy == TileSchedule::contiguous) {
            const auto q = tiles / blocks, r = tiles % blocks;
            const auto start = block * q + (block < r ? block : r);
            return {start, start + q + (block < r), 1};
        }
        // cyclic assegna {0,3,6}, {1,4}, {2,5}. Con per_tile il piano prevede esattamente un
        // blocco per tile e questo ciclo esegue un solo passo.
        return {block, tiles, blocks};
    }

    // dynamic usa un numero progressivo per ciascuna richiesta di chunk tile. Verifichiamo il
    // limite prima di moltiplicare. Con 7 tile e chunk=3 il terzo lotto contiene solo la tile
    // 6. Le richieste successive restituiscono l'intervallo vuoto.
    STEGANO_HD static TileRange claim(Index tiles, unsigned chunk, Index ticket) {
        if (!tiles || ticket > (tiles - 1) / chunk) return {tiles, tiles, 1};
        const auto start = ticket * chunk;
        return {start, tiles - start < chunk ? tiles : start + chunk, 1};
    }
};

// Ogni lane deve indicare a __shfl_sync una sorgente presente nel warp. Una lane priva di
// partner, ad esempio in un ultimo sottogruppo incompleto, indica se stessa e salta la
// combinazione.
STEGANO_HD inline unsigned shuffle_source(unsigned lane, unsigned available,
                                         unsigned subgroup, unsigned step) {
    return lane % subgroup < step && lane + step < available ? lane + step : lane;
}

STEGANO_HD inline unsigned next_width(unsigned live) {
    return live / 2 + live % 2;
}

} // namespace stegano::execution

#undef STEGANO_HD
