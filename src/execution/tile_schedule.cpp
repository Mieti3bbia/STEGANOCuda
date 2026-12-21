#include "stegano/execution/config.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace stegano::execution {

const char* name(TileSchedule policy) {
    switch (policy) {
        case TileSchedule::legacy: return "legacy";
        case TileSchedule::per_tile: return "per-tile";
        case TileSchedule::contiguous: return "contiguous";
        case TileSchedule::cyclic: return "cyclic";
        case TileSchedule::dynamic: return "dynamic";
    }
    throw std::logic_error("unknown tile schedule");
}

// M08B · Controllo host dopo la prova diagnostica. owners[id] è il numero del blocco che ha
// elaborato la tile id. Per lo scheduling dinamico la sequenza dipende dall'ordine di arrivo
// alla coda. Verifichiamo le proprietà che devono valere in ogni esecuzione.
TileTrace verify_tiles(const Launch& plan, std::vector<unsigned> owners,
                       std::vector<std::uint64_t> attempts, std::uint64_t tickets) {
    const auto& m = plan.mapping;
    const auto n = m.tiles();
    const auto blocks = plan.blocks;
    const auto mode = plan.tuning.schedule;
    const auto chunk = plan.tuning.tiles_per_claim;
    auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("invalid CUDA tile assignment or queue trace");
    };
    require(mode != TileSchedule::legacy && chunk && owners.size() == n && attempts.size() == blocks);
    require((n == 0) == (blocks == 0) && (mode != TileSchedule::per_tile || blocks == n));
    TileTrace result;
    result.owners = std::move(owners);
    result.attempts = std::move(attempts);
    result.items.resize(blocks);
    result.tiles.resize(blocks);
    std::vector<std::uint64_t> successful(blocks);
    std::uint64_t total = 0;
    for (std::size_t id = 0; id < n; ++id) {
        const auto block = result.owners[id];
        require(block < blocks);
        if (mode == TileSchedule::dynamic) {
            // Ogni lotto inizia a un multiplo di chunk. Le tile successive dello stesso lotto
            // devono avere tutte lo stesso proprietario, compreso l'ultimo lotto incompleto.
            if (id % chunk == 0) ++successful[block];
            else require(block == result.owners[id-1]);
        } else {
            // Nelle tre politiche statiche intervallo e passo permettono di risalire al
            // proprietario atteso senza usare i tempi né l'ordine di completamento.
            const auto range = TileRange::fixed(mode, n, blocks, block);
            require(id >= range.first && id < range.end && (id - range.first) % range.stride == 0);
        }
        // Le tile sul bordo possono avere meno elementi. Contiamo pixel per l'istogramma e
        // gruppi di quattro pixel per RS, ritagliando ogni rettangolo alle dimensioni del
        // dominio.
        const auto x = (id % m.tiles_x()) * m.tile_width;
        const auto y = (id / m.tiles_x()) * m.tile_height;
        const auto items = std::min(m.tile_width, m.columns - x) * std::min(m.tile_height, m.rows - y);
        ++result.tiles[block];
        result.items[block] += items;
        total = checked_sum(total, items, "traced work");
    }
    require(total == plan.work_items);
    const auto mean = blocks ? static_cast<double>(total) / static_cast<double>(blocks) : 0.;
    double squares = 0.;
    for (std::size_t i = 0; i < blocks; ++i) {
        // Ogni blocco dinamico incontra la coda vuota una sola volta, anche se non ha mai
        // ottenuto un lotto utile. Le politiche statiche non effettuano prenotazioni.
        require(result.attempts[i] == successful[i] + (mode == TileSchedule::dynamic));
        result.successful += successful[i];
        result.exhausted += result.attempts[i] - successful[i];
        if (!result.items[i]) ++result.idle;
        const auto delta = static_cast<double>(result.items[i]) - mean;
        squares += delta * delta;
    }
    require(tickets == result.successful + result.exhausted);
    if (total) {
        // Il bilanciamento è il lavoro medio per blocco diviso per il massimo. Tiene conto dei
        // blocchi inattivi. L'efficienza parallela basata sui tempi è una misura distinta.
        const auto peak = static_cast<double>(*std::max_element(result.items.begin(), result.items.end()));
        result.balance = mean / peak;
        result.imbalance = peak / mean - 1.;
        result.cv = std::sqrt(squares / static_cast<double>(blocks)) / mean;
    }
    return result;
}

} // namespace stegano::execution
