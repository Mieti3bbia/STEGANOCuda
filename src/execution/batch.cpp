#include "stegano/execution/batch.hpp"

#include <algorithm>
#include <climits>
#include <numeric>
#include <set>
#include <utility>

namespace stegano::execution {

void validate_batch_shapes(Options options);

namespace {

std::string pop(Options& flags, const std::string& key, const std::string& fallback = {}) {
    auto entry = flags.extract(key);
    return entry.empty() ? fallback : std::move(entry.mapped());
}

std::vector<std::size_t> list(std::string_view text, const char* key) {
    std::vector<std::size_t> values;
    for (;;) {
        const auto comma = text.find(',');
        values.push_back(static_cast<std::size_t>(unsigned_value(text.substr(0, comma), key, INT_MAX, true)));
        if (comma == text.npos) return values;
        text.remove_prefix(comma + 1);
    }
}

std::vector<std::size_t> select_devices(Options& flags, const std::vector<DeviceIdentity>& visible) {
    const auto single = pop(flags, "--device");
    const auto ids = pop(flags, "--devices");
    const auto count = pop(flags, "--gpu-count");
    if (!single.empty() && (!ids.empty() || !count.empty())) {
        throw std::invalid_argument("use --device alone or --devices with an optional matching --gpu-count");
    }
    std::vector<std::size_t> selected;
    if (!single.empty()) {
        selected.push_back(static_cast<std::size_t>(unsigned_value(single, "--device", INT_MAX, true)));
    } else if (!ids.empty()) {
        selected = list(ids, "--devices");
    }
    const auto n = count.empty() ? std::max<std::size_t>(1, selected.size()) :
        static_cast<std::size_t>(unsigned_value(count, "--gpu-count", INT_MAX));
    if (!selected.empty() && selected.size() != n) {
        throw std::invalid_argument("--gpu-count disagrees with --devices");
    }
    if (std::set<std::size_t>(selected.begin(), selected.end()).size() != selected.size()) {
        throw std::invalid_argument("duplicate CUDA device ID in --devices");
    }
    if (n > visible.size()) {
        throw std::invalid_argument("requested " + std::to_string(n) + " CUDA devices, visible count " +
                                    std::to_string(visible.size()) + ". Reduce --gpu-count or select --devices");
    }
    if (selected.empty()) {
        selected.resize(n);
        std::iota(selected.begin(), selected.end(), std::size_t{0});
    }
    std::set<std::string> uuids, buses;
    for (auto id : selected) {
        if (id >= visible.size() || !visible[id].available) {
            throw std::invalid_argument("unavailable CUDA device " + std::to_string(id));
        }
        // Two logical partitions may have different UUIDs on the same PCI device.
        const auto& d = visible[id];
        if (d.uuid.find_first_not_of('0') == std::string::npos || d.pci_bus_id.empty() ||
            !uuids.insert(d.uuid).second || !buses.insert(d.pci_bus_id).second) {
            throw std::invalid_argument("ambiguous physical CUDA identity for device " +
                                        std::to_string(id) + ". Select distinct GPU UUIDs and PCI addresses");
        }
    }
    return selected;
}

// Device-specific shapes replace the full inherited choice (aliases included).
// A device-wide geometry also supersedes earlier per-kernel geometry. The
// independently configured one-dimensional merge never inherits common shapes.
std::string choice(std::string key) {
    if (key == "threads-per-block" || key == "warps-per-block") return "block-dim";
    if (key == "num-blocks" || key == "grid-mode" || key == "grid-limit") return "grid-dim";
    return key;
}

Options overlay(Options common, const Options& local) {
    for (auto it = common.begin(); it != common.end();) {
        auto key = it->first.substr(2);
        std::string scope;
        for (const std::string prefix : {"histogram-", "rs-", "merge-"}) {
            if (key.rfind(prefix, 0) == 0) {
                scope = prefix;
                key.erase(0, prefix.size());
                break;
            }
        }
        const auto replaced = std::any_of(local.begin(), local.end(), [&](const auto& entry) {
            const auto field = entry.first.substr(2);
            if (scope != "merge-" && choice(field) == choice(key)) return true;
            return field.rfind(scope, 0) == 0 && choice(field.substr(scope.size())) == choice(key);
        });
        if (replaced) it = common.erase(it);
        else ++it;
    }
    common.insert(local.begin(), local.end());
    return common;
}

// M06 · Un worker host per GPU selezionata. Estraiamo prima i parametri --device-ID-... e poi
// applichiamo a ciascuna GPU le opzioni comuni con le sue sostituzioni. Ogni worker avrà il
// proprio backend, la propria memoria e i propri lanci.
void configure_cuda(BatchPlan& plan, Options flags, const std::vector<DeviceIdentity>& visible) {
    const auto ids = select_devices(flags, visible);
    std::map<std::size_t, Options> local;
    for (auto it = flags.begin(); it != flags.end();) {
        constexpr std::string_view prefix = "--device-";
        const std::string_view key = it->first;
        if (key.substr(0, prefix.size()) != prefix) { ++it; continue; }
        const auto split = key.find('-', prefix.size());
        if (split == key.npos) throw std::invalid_argument("expected --device-ID-option");
        const auto id = static_cast<std::size_t>(unsigned_value(key.substr(prefix.size(), split - prefix.size()),
                                                                 key, INT_MAX, true));
        const auto field = "--" + std::string(key.substr(split + 1));
        if (std::find(ids.begin(), ids.end(), id) == ids.end() || field == "--backend" ||
            field == "--device" || !local[id].emplace(field, it->second).second) {
            throw std::invalid_argument("invalid, duplicate or unselected device override " + it->first);
        }
        it = flags.erase(it);
    }
    if (!local.empty()) validate_batch_shapes(flags);
    for (auto id : ids) {
        WorkerPlan worker;
        worker.device = visible[id];
        worker.settings = overlay(flags, local[id]);
        worker.settings["--device"] = std::to_string(id);
        auto settings = worker.settings;
        const auto transfer = settings.find("--transfer-strategy");
        if (transfer != settings.end() && transfer->second == "batched") {
            worker.batched = true;
            transfer->second = "sync"; // Packed transfer uses one synchronous workspace.
        }
        try {
            worker.config = parse_config(settings, Operation::analyze);
            if (worker.config.uses_tile_schedule())
                throw std::invalid_argument("--tile-schedule is only available for single-image analyze");
            if (worker.batched && worker.config.memory.chunk_rows) {
                throw std::invalid_argument("batched transfers require whole images, remove --chunk-rows");
            }
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("device " + std::to_string(id) + ": " + e.what());
        }
        plan.workers.push_back(std::move(worker));
    }
}

// L'unità assegnata alla GPU è un'immagine intera. Con sette immagini e due dispositivi,
// round-robin assegna {0,2,4,6} e {1,3,5}. La modalità contigua assegna intervalli disgiunti
// del manifest e permette quote diverse. Le tile M08B appartengono invece a una singola
// immagine.
void assign(BatchPlan& plan, const std::string& quotas) {
    const auto n = plan.image_count, workers = plan.workers.size();
    if (plan.schedule == "round-robin") {
        if (!quotas.empty()) throw std::invalid_argument("--images-per-device requires contiguous scheduling");
        for (std::size_t i = 0; i < n; ++i) plan.workers[i % workers].jobs.push_back(i);
        return;
    }
    if (plan.schedule != "contiguous") throw std::invalid_argument("--schedule expects contiguous or round-robin");
    // Le quote esplicite devono coprire esattamente il batch. L'offset avanza nell'ordine delle
    // GPU richieste, così l'ID di un'immagine resta indipendente dall'ordine di arrivo dei
    // risultati.
    const auto counts = quotas.empty() ? std::vector<std::size_t>{} : list(quotas, "--images-per-device");
    if (!counts.empty() && counts.size() != workers) {
        throw std::invalid_argument("supply one --images-per-device quota per selected device");
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < workers; ++i) {
        const auto count = counts.empty() ? n / workers + (i < n % workers) : counts[i];
        if (count > n - offset) throw std::invalid_argument("image quotas exceed the workload");
        auto& jobs = plan.workers[i].jobs;
        jobs.resize(count);
        std::iota(jobs.begin(), jobs.end(), offset);
        offset += count;
    }
    if (offset != n) throw std::invalid_argument("image quotas do not cover the workload");
}

} // namespace

BatchPlan plan_batch(Options flags, std::size_t image_count, const std::vector<DeviceIdentity>& visible) {
    if (!image_count) throw std::invalid_argument("batch needs a nonempty collection");
    for (const auto& entry : flags) {
        if (entry.first.rfind("--", 0) != 0 || entry.second.empty()) {
            throw std::invalid_argument("invalid batch setting " + entry.first);
        }
    }
    BatchPlan plan;
    plan.image_count = image_count;
    plan.batch_size = static_cast<std::size_t>(unsigned_value(pop(flags, "--batch-size", "8"),
                                                             "--batch-size", SIZE_MAX));
    if (flags.count("--backend") && flags.at("--backend") == "cpu-threaded") {
        // Within a batch a chunk counts whole images. Keep the existing
        // capacity limit independent from the number of images in a claim.
        if (flags.count("--schedule") && flags.at("--schedule") == "contiguous")
            flags["--schedule"] = "static";
        flags.emplace("--chunk-size", "1");
        const auto config = parse_config(flags, Operation::analyze);
        const auto& cpu = config.cpu;
        plan.schedule = cpu.schedule();
        plan.workers.resize(cpu.threads);
        for (std::size_t w = 0; w < plan.workers.size(); ++w) {
            auto& worker = plan.workers[w];
            worker.config = config;
            worker.settings = flags;
            if (cpu.dynamic) continue; // Ownership is known only after a claim.
            const auto [first, end] = cpu.range(image_count, w);
            worker.jobs.resize(end - first);
            std::iota(worker.jobs.begin(), worker.jobs.end(), first);
        }
        return plan;
    }
    plan.schedule = pop(flags, "--schedule", "contiguous");
    if (plan.schedule == "static") plan.schedule = "contiguous";
    const auto quotas = pop(flags, "--images-per-device");
    const auto backend = flags.count("--backend") ? flags.at("--backend") : "cpu";
    if (backend == "cuda-naive" || backend == "cuda-optimized") {
        configure_cuda(plan, std::move(flags), visible);
    } else {
        if (!quotas.empty()) throw std::invalid_argument("--images-per-device requires CUDA");
        WorkerPlan worker;
        worker.settings = flags;
        worker.config = parse_config(flags, Operation::analyze);
        plan.workers.push_back(std::move(worker));
    }
    assign(plan, quotas);
    return plan;
}

} // namespace stegano::execution
