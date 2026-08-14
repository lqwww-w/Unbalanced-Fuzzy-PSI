#include "fpsi/protocol.hpp"

#include "fpsi/plain_poly.hpp"

#include <seal/seal.h>

#include <chrono>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

namespace fpsi {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct QueryCiphertext {
    seal::Ciphertext ciphertext;
    std::size_t byte_count = 0;
};

std::size_t serialized_size(const seal::Ciphertext& ct) {
    std::ostringstream out;
    ct.save(out);
    return out.str().size();
}

QueryCiphertext encrypt_query_plaintext(
    const seal::Plaintext& plain,
    const ExperimentConfig& cfg,
    seal::Encryptor& encryptor,
    const seal::SEALContext& context) {
    QueryCiphertext result;
    if (cfg.query_encryption_mode == "symmetric") {
        auto serializable = encryptor.encrypt_symmetric(plain);
        std::stringstream stream;
        serializable.save(stream);
        result.byte_count = stream.str().size();
        stream.seekg(0);
        result.ciphertext.load(context, stream);
    } else {
        encryptor.encrypt(plain, result.ciphertext);
        result.byte_count = serialized_size(result.ciphertext);
    }
    return result;
}

std::size_t serialized_size(const seal::RelinKeys& keys) {
    std::ostringstream out;
    keys.save(out);
    return out.str().size();
}

std::size_t serialized_size(const seal::GaloisKeys& keys) {
    std::ostringstream out;
    keys.save(out);
    return out.str().size();
}

struct BatchLayout {
    std::size_t slot_count = 0;
    std::size_t row_size = 0;
    std::size_t client_block_size = 0;
    std::size_t replicas_per_row = 0;
    std::size_t server_batch_size = 0;

    std::size_t slot(std::size_t row, std::size_t replica, std::size_t client, std::size_t dim, std::size_t dim_count) const {
        return row * row_size + replica * client_block_size + client * dim_count + dim;
    }

    std::size_t server_offset(std::size_t row, std::size_t replica) const {
        return row * replicas_per_row + replica;
    }
};

struct RoutingContext {
    std::size_t slot_count = 0;
    std::size_t row_size = 0;
    std::size_t categories_per_row = 0;
    std::size_t category_count = 0;
    std::size_t logical_bin_count = 0;
    std::size_t replica_count = 1;
    std::uint64_t bucket_width = 0;
    std::vector<std::size_t> position_table;
    std::vector<std::size_t> client_positions;
    std::string backend;
    std::size_t hash_count = 0;
    std::size_t cuckoo_seed_trial = 0;

    std::size_t slot(std::size_t position, std::size_t dim, std::size_t dim_count) const {
        const auto row = position / categories_per_row;
        const auto category = position % categories_per_row;
        return row * row_size + category * dim_count + dim;
    }

    std::size_t physical_position(std::size_t logical_position, std::size_t replica) const {
        return replica * logical_bin_count + logical_position;
    }
};

struct RoutingPlacement {
    std::size_t server_index = 0;
    std::size_t position = 0;
    std::size_t probe_index = 0;
};

struct LogicalRoutingPlacement {
    std::size_t server_index = 0;
    std::size_t logical_position = 0;
    std::size_t probe_index = 0;
};

struct EncryptedQuery {
    std::unordered_map<std::uint32_t, seal::Ciphertext> range_powers;
    std::unordered_map<std::size_t, std::unordered_map<std::uint32_t, seal::Ciphertext>> high_powers;
    seal::RelinKeys relin_keys;
    seal::GaloisKeys galois_keys;
    std::size_t ciphertext_count = 0;
    std::size_t byte_count = 0;
};

enum class PolyEvalStrategy {
    AllPowers,
    PatersonStockmeyer
};

struct PowerTableEstimate {
    bool feasible = false;
    std::size_t multiply_count = 0;
};

struct StrategyChoice {
    PolyEvalStrategy strategy = PolyEvalStrategy::AllPowers;
    std::size_t range_eval_batches = 0;
    std::size_t all_powers_ctct_estimate = 0;
    std::size_t ps_ctct_estimate = 0;
    std::size_t ps_block_ctct_per_batch = 0;
    std::uint32_t effective_all_powers_max_depth = 0;
    std::uint32_t effective_ps_power_max_depth = 0;
};

std::uint32_t range_power_degree(const ExperimentConfig& cfg);
std::uint32_t high_power_degree();
std::vector<std::size_t> high_prefix_levels(const ExperimentConfig& cfg);

void merge_server_stats(RunStats& target, const RunStats& source) {
    target.ct_ct_multiply_count += source.ct_ct_multiply_count;
    target.relinearize_count += source.relinearize_count;
    target.mod_switch_count += source.mod_switch_count;
    target.ps_block_eval_count += source.ps_block_eval_count;
    target.rotation_count += source.rotation_count;
    target.server_coeff_ms += source.server_coeff_ms;
    target.server_poly_eval_ms += source.server_poly_eval_ms;
    target.server_rotation_ms += source.server_rotation_ms;
    target.server_mask_ms += source.server_mask_ms;
    target.server_serialize_ms += source.server_serialize_ms;
    target.server_buffer_reset_ms += source.server_buffer_reset_ms;
    target.server_layer_build_ms += source.server_layer_build_ms;
    target.server_intermediate_ciphertexts += source.server_intermediate_ciphertexts;
}

void merge_power_derivation_stats(RunStats& target, const RunStats& source) {
    target.ct_ct_multiply_count += source.ct_ct_multiply_count;
    target.relinearize_count += source.relinearize_count;
    target.mod_switch_count += source.mod_switch_count;
}

std::size_t hardware_threads() {
    const auto detected = std::thread::hardware_concurrency();
    return detected == 0 ? 1 : static_cast<std::size_t>(detected);
}

std::size_t resolve_effective_thread_count(
    std::size_t configured,
    std::size_t batch_work_items,
    std::size_t dim,
    bool rotation_parallelism_enabled) {
    const auto requested = configured == 0 ? hardware_threads() : configured;
    const auto rotation_work = rotation_parallelism_enabled && dim > 1 ? dim : 0;
    const auto available_work = std::max<std::size_t>(1, batch_work_items + rotation_work);
    return std::max<std::size_t>(1, std::min(requested, available_work));
}

template <typename Fn>
void parallel_for(std::size_t item_count, std::size_t thread_count, Fn fn) {
    if (item_count == 0) {
        return;
    }
    if (thread_count <= 1 || item_count == 1) {
        for (std::size_t index = 0; index < item_count; ++index) {
            fn(index);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::exception_ptr first_error;
    std::mutex error_mutex;
    std::vector<std::thread> workers;
    const auto worker_count = std::min(thread_count, item_count);
    workers.reserve(worker_count);
    for (std::size_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([&]() {
            try {
                while (true) {
                    const auto index = next.fetch_add(1);
                    if (index >= item_count) {
                        break;
                    }
                    fn(index);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (first_error == nullptr) {
                    first_error = std::current_exception();
                }
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    if (first_error != nullptr) {
        std::rethrow_exception(first_error);
    }
}

std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

std::uint64_t deterministic_mask(
    const ExperimentConfig& cfg,
    std::uint64_t plain_modulus,
    std::size_t batch_start,
    std::size_t offset,
    std::size_t row,
    std::size_t replica,
    std::size_t client_index) {
    std::uint64_t value = cfg.seed ^ 0x9e3779b97f4a7c15ULL;
    value ^= splitmix64(static_cast<std::uint64_t>(batch_start) + 0x100000001b3ULL);
    value ^= splitmix64(static_cast<std::uint64_t>(offset) + 0x9ddfea08eb382d69ULL);
    value ^= splitmix64(static_cast<std::uint64_t>(row) + 0xc2b2ae3d27d4eb4fULL);
    value ^= splitmix64(static_cast<std::uint64_t>(replica) + 0x165667b19e3779f9ULL);
    value ^= splitmix64(static_cast<std::uint64_t>(client_index) + 0x85ebca77c2b2ae63ULL);
    return 1 + splitmix64(value) % (plain_modulus - 1);
}

bool routing_enabled(const ExperimentConfig& cfg) {
    return cfg.routing_mode == "bucket_position_table" || cfg.routing_mode == "cuckoo_hash";
}

bool routing_uses_cuckoo_hash(const ExperimentConfig& cfg) {
    return cfg.routing_mode == "cuckoo_hash";
}

cpp_int floor_div(const cpp_int& value, const cpp_int& divisor) {
    cpp_int q = value / divisor;
    const cpp_int r = value % divisor;
    if (value < 0 && r != 0) {
        --q;
    }
    return q;
}

std::size_t positive_mod_cpp(const cpp_int& value, std::size_t mod) {
    cpp_int r = value % mod;
    if (r < 0) {
        r += mod;
    }
    return static_cast<std::size_t>(r);
}

cpp_int routing_bucket_id(const Coord& value, const RoutingContext& routing) {
    return floor_div(value, cpp_int(routing.bucket_width));
}

std::size_t routing_residue(const Coord& value, const RoutingContext& routing) {
    return positive_mod_cpp(routing_bucket_id(value, routing), routing.category_count);
}

std::size_t choose_logical_bin_count(
    const ExperimentConfig& cfg,
    std::size_t available_category_count,
    std::size_t client_count) {
    if (!routing_uses_cuckoo_hash(cfg) || cfg.routing_cuckoo_bin_count_policy == "slots") {
        return available_category_count;
    }
    const auto required = static_cast<std::size_t>(
        std::ceil(cfg.routing_cuckoo_load_factor * static_cast<double>(client_count)));
    const auto min_logical_bin_count = std::max<std::size_t>(
        {required, client_count, cfg.routing_hash_count});
    if (min_logical_bin_count > available_category_count) {
        throw std::runtime_error("routing load_factor policy requires more logical bins than available BFV categories");
    }
    for (std::size_t candidate = min_logical_bin_count; candidate <= available_category_count; ++candidate) {
        if (available_category_count % candidate == 0) {
            return candidate;
        }
    }
    throw std::runtime_error("routing load_factor policy found no logical bin count divisor");
}

std::size_t deterministic_position(const ExperimentConfig& cfg, std::size_t residue, std::size_t category_count) {
    auto value = cfg.seed ^ 0x6a09e667f3bcc909ULL;
    value ^= splitmix64(static_cast<std::uint64_t>(residue) + 0xbb67ae8584caa73bULL);
    return static_cast<std::size_t>(splitmix64(value) % category_count);
}

std::uint64_t bucket_limb32(const cpp_int& bucket, std::size_t limb_index) {
    cpp_int shifted = bucket >> (32 * limb_index);
    cpp_int limb = shifted & cpp_int(0xffffffffULL);
    return static_cast<std::uint64_t>(limb);
}

std::size_t routing_candidate_position(
    const ExperimentConfig& cfg,
    const cpp_int& bucket,
    std::size_t hash_index,
    std::size_t seed_trial,
    std::size_t category_count) {
    std::uint64_t value = cfg.seed ^ 0x3c6ef372fe94f82bULL;
    value ^= splitmix64(bucket_limb32(bucket, 0) + 0xa54ff53a5f1d36f1ULL);
    value ^= splitmix64(bucket_limb32(bucket, 1) + 0x8c3d37a6b95f6a53ULL);
    value ^= splitmix64(bucket_limb32(bucket, 2) + 0xd1310ba698dfb5acULL);
    value ^= splitmix64(bucket_limb32(bucket, 3) + 0x2ffd72dbd01adfb7ULL);
    value ^= splitmix64(static_cast<std::uint64_t>(hash_index) + 0x510e527fade682d1ULL);
    value ^= splitmix64(static_cast<std::uint64_t>(seed_trial) + 0x9b05688c2b3e6c1fULL);
    return static_cast<std::size_t>(splitmix64(value) % category_count);
}

std::vector<std::size_t> routing_candidate_positions(
    const ExperimentConfig& cfg,
    const cpp_int& bucket,
    std::size_t seed_trial,
    std::size_t category_count) {
    if (cfg.routing_hash_count > category_count) {
        throw std::runtime_error("routing_hash_count exceeds routing category_count");
    }
    std::vector<std::size_t> candidates;
    candidates.reserve(cfg.routing_hash_count);
    for (std::size_t hash_index = 0; hash_index < cfg.routing_hash_count; ++hash_index) {
        auto position = routing_candidate_position(cfg, bucket, hash_index, seed_trial, category_count);
        while (std::find(candidates.begin(), candidates.end(), position) != candidates.end()) {
            position = (position + 1) % category_count;
        }
        candidates.push_back(position);
    }
    return candidates;
}

bool cuckoo_insert_clients(
    const ExperimentConfig& cfg,
    const std::vector<cpp_int>& buckets,
    std::size_t category_count,
    std::size_t seed_trial,
    std::vector<std::size_t>& client_positions) {
    const auto empty = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> occupant(category_count, empty);
    client_positions.assign(buckets.size(), empty);
    for (std::size_t item = 0; item < buckets.size(); ++item) {
        auto current = item;
        auto candidates = routing_candidate_positions(cfg, buckets[current], seed_trial, category_count);
        auto choice = splitmix64(cfg.seed ^ splitmix64(static_cast<std::uint64_t>(seed_trial + 1)) ^
                                 splitmix64(static_cast<std::uint64_t>(item + 1))) % candidates.size();
        for (std::size_t step = 0; step < cfg.routing_cuckoo_max_relocations; ++step) {
            const auto position = candidates[choice];
            if (occupant[position] == empty) {
                occupant[position] = current;
                client_positions[current] = position;
                current = empty;
                break;
            }

            const auto evicted = occupant[position];
            occupant[position] = current;
            client_positions[current] = position;
            current = evicted;
            candidates = routing_candidate_positions(cfg, buckets[current], seed_trial, category_count);
            const auto previous = std::find(candidates.begin(), candidates.end(), position);
            const std::size_t previous_index = previous == candidates.end()
                ? candidates.size()
                : static_cast<std::size_t>(previous - candidates.begin());
            choice = splitmix64(cfg.seed ^
                                splitmix64(static_cast<std::uint64_t>(seed_trial + 1)) ^
                                splitmix64(static_cast<std::uint64_t>(current + 1)) ^
                                splitmix64(static_cast<std::uint64_t>(step + 1))) % candidates.size();
            if (candidates.size() > 1 && choice == previous_index) {
                choice = (choice + 1) % candidates.size();
            }
        }
        if (current != empty) {
            return false;
        }
    }
    return true;
}

RoutingContext make_routing_context(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    std::size_t slot_count) {
    RoutingContext routing;
    routing.slot_count = slot_count;
    routing.row_size = slot_count / 2;
    routing.categories_per_row = routing.row_size / cfg.dim;
    const auto available_category_count = 2 * routing.categories_per_row;
    routing.logical_bin_count = choose_logical_bin_count(cfg, available_category_count, dataset.clients.size());
    routing.replica_count = available_category_count / routing.logical_bin_count;
    routing.category_count = routing.logical_bin_count * routing.replica_count;
    routing.bucket_width = 2 * cfg.delta;
    routing.backend = routing_uses_cuckoo_hash(cfg) ? "cuckoo_hash" : "dense_position_table_debug";
    routing.hash_count = routing_uses_cuckoo_hash(cfg) ? cfg.routing_hash_count : 0;
    if (routing.categories_per_row == 0 || routing.category_count == 0 || routing.logical_bin_count == 0) {
        throw std::runtime_error("routing has no available BFV categories");
    }
    if (routing_uses_cuckoo_hash(cfg) && routing.replica_count == 0) {
        throw std::runtime_error("cuckoo_hash routing has no available replicas");
    }
    if (dataset.clients.size() > (routing_uses_cuckoo_hash(cfg) ? routing.logical_bin_count : routing.category_count)) {
        throw std::runtime_error("routing requires client_n <= slot_count / dim");
    }

    if (!routing_uses_cuckoo_hash(cfg)) {
        routing.position_table.resize(routing.category_count);
        for (std::size_t residue = 0; residue < routing.category_count; ++residue) {
            routing.position_table[residue] = deterministic_position(cfg, residue, routing.category_count);
        }
    }

    std::vector<std::size_t> positions(routing.category_count);
    for (std::size_t i = 0; i < routing.category_count; ++i) {
        positions[i] = i;
    }
    std::sort(positions.begin(), positions.end(), [&](std::size_t a, std::size_t b) {
        return splitmix64(cfg.seed ^ static_cast<std::uint64_t>(a + 1)) <
            splitmix64(cfg.seed ^ static_cast<std::uint64_t>(b + 1));
    });

    routing.client_positions.resize(dataset.clients.size());
    std::vector<int> residue_owner(routing.category_count, -1);
    std::set<cpp_int> bucket_owner;
    std::vector<cpp_int> client_buckets;
    client_buckets.reserve(dataset.clients.size());
    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        const auto bucket = routing_bucket_id(dataset.clients[i].coords[0], routing);
        const auto residue = positive_mod_cpp(bucket, routing.category_count);
        if (routing_uses_cuckoo_hash(cfg)) {
            if (!bucket_owner.insert(bucket).second) {
                throw std::runtime_error("cuckoo_hash routing client bucket collision");
            }
        } else {
            if (residue_owner[residue] >= 0) {
                throw std::runtime_error("routing client bucket residue collision");
            }
            residue_owner[residue] = static_cast<int>(i);
        }
        client_buckets.push_back(bucket);
        if (!routing_uses_cuckoo_hash(cfg)) {
            routing.client_positions[i] = positions[i];
        }
        if (!routing_uses_cuckoo_hash(cfg)) {
            routing.position_table[residue] = routing.client_positions[i];
        }
    }
    if (routing_uses_cuckoo_hash(cfg)) {
        bool inserted = false;
        for (std::size_t seed_trial = 0; seed_trial < cfg.routing_cuckoo_seed_trials; ++seed_trial) {
            std::vector<std::size_t> candidate_positions;
            if (cuckoo_insert_clients(cfg, client_buckets, routing.logical_bin_count, seed_trial, candidate_positions)) {
                routing.client_positions = std::move(candidate_positions);
                routing.cuckoo_seed_trial = seed_trial;
                inserted = true;
                break;
            }
        }
        if (!inserted) {
            throw std::runtime_error("cuckoo_hash routing failed to place client residues");
        }
    }
    return routing;
}

std::size_t routing_decode_position(
    const RoutingContext& routing,
    std::size_t residue) {
    return routing.position_table.at(residue);
}

std::size_t routing_theory_bucket_load_cap(
    std::size_t placement_count,
    std::size_t category_count,
    double scale) {
    if (placement_count == 0 || category_count == 0) {
        return 0;
    }
    const double d = static_cast<double>(placement_count);
    const double m = static_cast<double>(category_count);
    const double mean = d / m;
    const double slack = scale * std::sqrt(d * std::log(m) / m);
    return static_cast<std::size_t>(std::ceil(mean + slack));
}

std::size_t routing_target_layer_count(
    const ExperimentConfig& cfg,
    std::size_t actual_max_load,
    std::size_t placement_count,
    std::size_t category_count) {
    if (!routing_uses_cuckoo_hash(cfg)) {
        return actual_max_load;
    }
    if (cfg.routing_max_bucket_load_policy == "cap") {
        return cfg.routing_max_bucket_load_cap;
    }
    if (cfg.routing_max_bucket_load_policy == "theory") {
        return routing_theory_bucket_load_cap(
            placement_count,
            category_count,
            cfg.routing_theory_cap_scale);
    }
    return actual_max_load;
}

bool routing_uses_replica_spreading(const ExperimentConfig& cfg, const RoutingContext& routing) {
    return routing_uses_cuckoo_hash(cfg) &&
        cfg.routing_cuckoo_bin_count_policy == "load_factor" &&
        routing.replica_count > 1;
}

std::size_t estimate_server_poly_cache_bytes(
    const ExperimentConfig& cfg,
    bool high_required) {
    const auto range_coeff_count = static_cast<std::size_t>(range_power_degree(cfg)) + 1;
    const auto high_coeff_count = high_required
        ? (static_cast<std::size_t>(high_power_degree()) + 1) * high_prefix_levels(cfg).size()
        : 0;
    const auto per_dim_values = range_coeff_count + high_coeff_count;
    if (cfg.server_n != 0 &&
        cfg.dim > std::numeric_limits<std::size_t>::max() / cfg.server_n) {
        return std::numeric_limits<std::size_t>::max();
    }
    const auto server_dims = cfg.server_n * cfg.dim;
    if (per_dim_values != 0 &&
        server_dims > std::numeric_limits<std::size_t>::max() / per_dim_values) {
        return std::numeric_limits<std::size_t>::max();
    }
    const auto values = server_dims * per_dim_values;
    if (values > std::numeric_limits<std::size_t>::max() / sizeof(std::uint64_t)) {
        return std::numeric_limits<std::size_t>::max();
    }
    return values * sizeof(std::uint64_t);
}

bool should_enable_server_poly_cache(
    const ExperimentConfig& cfg,
    bool high_required) {
    if (cfg.server_poly_cache_mode == "off") {
        return false;
    }
    if (cfg.server_poly_cache_mode == "force") {
        return true;
    }
    const auto estimated_bytes = estimate_server_poly_cache_bytes(cfg, high_required);
    const auto cap_mb = cfg.server_poly_cache_max_mb;
    if (cap_mb > std::numeric_limits<std::size_t>::max() / (1024 * 1024)) {
        return true;
    }
    return estimated_bytes <= cap_mb * 1024 * 1024;
}

std::vector<std::vector<RoutingPlacement>> routing_layers(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const RoutingContext& routing,
    RunStats* stats) {
    const std::size_t placement_count = dataset.servers.size() * 2 *
        (routing_uses_cuckoo_hash(cfg) ? cfg.routing_hash_count : std::size_t{1});
    const bool spread_replicas = routing_uses_replica_spreading(cfg, routing);
    std::size_t max_load = 0;
    std::size_t target_layers = 0;
    std::vector<std::vector<RoutingPlacement>> layers;

    if (spread_replicas) {
        std::vector<std::vector<LogicalRoutingPlacement>> by_logical_position(routing.logical_bin_count);
        std::vector<std::size_t> logical_positions(placement_count);
        const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
        const auto worker_count = std::max<std::size_t>(
            1,
            std::min<std::size_t>(requested_threads, dataset.servers.size()));
        parallel_for(worker_count, worker_count, [&](std::size_t worker) {
            const auto begin = worker * dataset.servers.size() / worker_count;
            const auto end = (worker + 1) * dataset.servers.size() / worker_count;
            for (std::size_t server_index = begin; server_index < end; ++server_index) {
                for (std::size_t probe = 0; probe < 2; ++probe) {
                    Coord endpoint = dataset.servers[server_index].coords[0];
                    if (probe == 0) {
                        endpoint -= cfg.delta;
                    } else {
                        endpoint += cfg.delta;
                    }
                    const auto bucket = routing_bucket_id(endpoint, routing);
                    const auto candidates = routing_candidate_positions(
                        cfg,
                        bucket,
                        routing.cuckoo_seed_trial,
                        routing.logical_bin_count);
                    for (std::size_t hash_index = 0; hash_index < candidates.size(); ++hash_index) {
                        const auto index = (2 * server_index + probe) * cfg.routing_hash_count + hash_index;
                        logical_positions[index] = candidates[hash_index];
                    }
                }
            }
        });
        for (std::size_t server_index = 0; server_index < dataset.servers.size(); ++server_index) {
            for (std::size_t probe = 0; probe < 2; ++probe) {
                for (std::size_t hash_index = 0; hash_index < cfg.routing_hash_count; ++hash_index) {
                    const auto index = (2 * server_index + probe) * cfg.routing_hash_count + hash_index;
                    const auto logical_position = logical_positions[index];
                    by_logical_position[logical_position].push_back(
                        LogicalRoutingPlacement{server_index, logical_position, probe * cfg.routing_hash_count + hash_index});
                }
            }
        }
        for (const auto& bucket : by_logical_position) {
            max_load = std::max(max_load, bucket.size());
        }
        const auto logical_target_layers = routing_target_layer_count(
            cfg,
            max_load,
            placement_count,
            routing.logical_bin_count);
        const auto physical_target_layers = std::max<std::size_t>(
            1,
            (logical_target_layers + routing.replica_count - 1) / routing.replica_count);
        const bool manual_actual_cap =
            cfg.routing_max_bucket_load_policy == "actual" &&
            cfg.routing_max_bucket_load_cap > 0 &&
            physical_target_layers > cfg.routing_max_bucket_load_cap;
        if (max_load > logical_target_layers || manual_actual_cap) {
            const auto effective_cap = manual_actual_cap ? cfg.routing_max_bucket_load_cap : logical_target_layers;
            std::ostringstream message;
            message << "routing logical max bucket load " << max_load
                    << " exceeds configured cap " << effective_cap
                    << " (policy=" << cfg.routing_max_bucket_load_policy
                    << ", theory_scale=" << cfg.routing_theory_cap_scale
                    << ", logical_bin_count=" << routing.logical_bin_count
                    << ", replica_count=" << routing.replica_count
                    << ", physical_category_count=" << routing.category_count
                    << ", placement_count=" << placement_count << ")";
            throw std::runtime_error(message.str());
        }
        layers.resize(physical_target_layers);
        for (const auto& bucket : by_logical_position) {
            for (std::size_t ordinal = 0; ordinal < bucket.size(); ++ordinal) {
                const auto replica = ordinal / physical_target_layers;
                if (replica >= routing.replica_count) {
                    throw std::runtime_error("routing replica spreading exceeded available replicas");
                }
                const auto layer = ordinal % physical_target_layers;
                const auto physical_position = routing.physical_position(bucket[ordinal].logical_position, replica);
                layers[layer].push_back(
                    RoutingPlacement{bucket[ordinal].server_index, physical_position, bucket[ordinal].probe_index});
            }
        }
        target_layers = physical_target_layers;
    } else {
        std::vector<std::vector<RoutingPlacement>> by_position(routing.category_count);
        std::vector<std::size_t> positions(placement_count);

        if (routing_uses_cuckoo_hash(cfg)) {
            const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
            const auto worker_count = std::max<std::size_t>(
                1,
                std::min<std::size_t>(requested_threads, dataset.servers.size()));
            parallel_for(worker_count, worker_count, [&](std::size_t worker) {
                const auto begin = worker * dataset.servers.size() / worker_count;
                const auto end = (worker + 1) * dataset.servers.size() / worker_count;
                for (std::size_t server_index = begin; server_index < end; ++server_index) {
                    for (std::size_t probe = 0; probe < 2; ++probe) {
                        Coord endpoint = dataset.servers[server_index].coords[0];
                        if (probe == 0) {
                            endpoint -= cfg.delta;
                        } else {
                            endpoint += cfg.delta;
                        }
                        const auto bucket = routing_bucket_id(endpoint, routing);
                        const auto candidates = routing_candidate_positions(
                            cfg,
                            bucket,
                            routing.cuckoo_seed_trial,
                            routing.category_count);
                        for (std::size_t hash_index = 0; hash_index < candidates.size(); ++hash_index) {
                            const auto index = (2 * server_index + probe) * cfg.routing_hash_count + hash_index;
                            positions[index] = candidates[hash_index];
                        }
                    }
                }
            });
        }

        for (std::size_t server_index = 0; server_index < dataset.servers.size(); ++server_index) {
            for (std::size_t probe = 0; probe < 2; ++probe) {
                if (routing_uses_cuckoo_hash(cfg)) {
                    for (std::size_t hash_index = 0; hash_index < cfg.routing_hash_count; ++hash_index) {
                        const auto index = (2 * server_index + probe) * cfg.routing_hash_count + hash_index;
                        const auto position = positions[index];
                        by_position[position].push_back(
                            RoutingPlacement{server_index, position, probe * cfg.routing_hash_count + hash_index});
                    }
                    continue;
                }
                Coord endpoint = dataset.servers[server_index].coords[0];
                if (probe == 0) {
                    endpoint -= cfg.delta;
                } else {
                    endpoint += cfg.delta;
                }
                const auto residue = routing_residue(endpoint, routing);
                positions[2 * server_index + probe] = routing_decode_position(routing, residue);
                const auto position = positions[2 * server_index + probe];
                by_position[position].push_back(RoutingPlacement{server_index, position, probe});
            }
        }

        for (const auto& bucket : by_position) {
            max_load = std::max(max_load, bucket.size());
        }
        target_layers = routing_target_layer_count(
            cfg,
            max_load,
            placement_count,
            routing.category_count);
        const bool manual_actual_cap =
            routing_uses_cuckoo_hash(cfg) &&
            cfg.routing_max_bucket_load_policy == "actual" &&
            cfg.routing_max_bucket_load_cap > 0 &&
            max_load > cfg.routing_max_bucket_load_cap;
        if ((routing_uses_cuckoo_hash(cfg) && max_load > target_layers) || manual_actual_cap) {
            const auto effective_cap = manual_actual_cap ? cfg.routing_max_bucket_load_cap : target_layers;
            std::ostringstream message;
            message << "routing max bucket load " << max_load
                    << " exceeds configured cap " << effective_cap
                    << " (policy=" << cfg.routing_max_bucket_load_policy
                    << ", theory_scale=" << cfg.routing_theory_cap_scale
                    << ", category_count=" << routing.category_count
                    << ", placement_count=" << placement_count << ")";
            throw std::runtime_error(message.str());
        }
        layers.resize(target_layers);
        for (const auto& bucket : by_position) {
            for (std::size_t layer = 0; layer < bucket.size(); ++layer) {
                layers[layer].push_back(bucket[layer]);
            }
        }
    }
    std::size_t max_layer_placements = 0;
    for (const auto& layer : layers) {
        max_layer_placements = std::max(max_layer_placements, layer.size());
    }
    if (stats != nullptr) {
        stats->routing_category_count = routing.category_count;
        stats->routing_logical_bin_count = routing.logical_bin_count;
        stats->routing_replica_count = routing.replica_count;
        stats->routing_cuckoo_bin_count_policy = routing_uses_cuckoo_hash(cfg)
            ? cfg.routing_cuckoo_bin_count_policy
            : "none";
        stats->routing_cuckoo_load_factor = routing_uses_cuckoo_hash(cfg)
            ? cfg.routing_cuckoo_load_factor
            : 0.0;
        stats->routing_slot_utilization = routing.slot_count == 0
            ? 0.0
            : static_cast<double>(routing.category_count * cfg.dim) / static_cast<double>(routing.slot_count);
        stats->routing_bucket_width = routing.bucket_width;
        stats->routing_placement_count = placement_count;
        stats->routing_max_bucket_load = max_load;
        stats->routing_max_bucket_load_cap = cfg.routing_max_bucket_load_cap;
        stats->routing_max_bucket_load_policy = cfg.routing_max_bucket_load_policy;
        stats->routing_theory_cap_scale = cfg.routing_theory_cap_scale;
        stats->routing_effective_bucket_load_cap = target_layers;
        stats->routing_hash_count = routing_uses_cuckoo_hash(cfg) ? cfg.routing_hash_count : 0;
        stats->routing_cuckoo_seed_trial = routing_uses_cuckoo_hash(cfg) ? routing.cuckoo_seed_trial : 0;
        stats->routing_cuckoo_max_relocations = routing_uses_cuckoo_hash(cfg) ? cfg.routing_cuckoo_max_relocations : 0;
        stats->routing_cuckoo_seed_trials = routing_uses_cuckoo_hash(cfg) ? cfg.routing_cuckoo_seed_trials : 0;
        stats->routing_response_layers = layers.size();
        stats->routing_avg_placements_per_layer = layers.empty()
            ? 0.0
            : static_cast<double>(placement_count) / static_cast<double>(layers.size());
        stats->routing_max_placements_per_layer = max_layer_placements;
        stats->routing_layer_task_count = layers.size();
        stats->routing_backend = routing.backend;
    }
    return layers;
}

std::string join_power_basis(const std::vector<std::uint32_t>& basis) {
    std::ostringstream out;
    for (std::size_t i = 0; i < basis.size(); ++i) {
        if (i != 0) {
            out << '|';
        }
        out << basis[i];
    }
    return out.str();
}

std::uint32_t power_degree(const ExperimentConfig& cfg) {
    const auto range_degree = 2 * cfg.delta + 1;
    if (range_degree > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("delta is too large for power degree accounting");
    }
    return std::max<std::uint32_t>(static_cast<std::uint32_t>(range_degree), 3);
}

std::uint32_t range_power_degree(const ExperimentConfig& cfg) {
    const auto degree = 2 * cfg.delta + 1;
    if (degree > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("delta is too large for range power degree accounting");
    }
    return static_cast<std::uint32_t>(degree);
}

std::uint32_t high_power_degree() {
    return 3;
}

std::set<std::uint32_t> high_transmitted_degrees() {
    return {1};
}

std::set<std::uint32_t> high_required_power_degrees() {
    return {1, 2, high_power_degree()};
}

std::uint32_t ps_block_stride(std::uint32_t low_degree) {
    return low_degree + 1;
}

std::size_t ps_block_count(std::uint32_t degree, std::uint32_t low_degree) {
    const auto stride = ps_block_stride(low_degree);
    return (static_cast<std::size_t>(degree) + 1 + stride - 1) / stride;
}

std::string strategy_name(PolyEvalStrategy strategy) {
    return strategy == PolyEvalStrategy::AllPowers ? "all_powers" : "paterson_stockmeyer";
}

bool uses_high_check(const ExperimentConfig& cfg) {
    return limb_count(cfg.bitlen, cfg.base_bits) > 1;
}

std::vector<std::size_t> high_prefix_levels(const ExperimentConfig& cfg) {
    std::vector<std::size_t> levels;
    const auto limbs = limb_count(cfg.bitlen, cfg.base_bits);
    levels.reserve(limbs > 0 ? limbs - 1 : 0);
    for (std::size_t level = 1; level < limbs; ++level) {
        levels.push_back(level);
    }
    return levels;
}

std::size_t response_slot_pack_factor(const ExperimentConfig& cfg) {
    return cfg.result_granularity == "client_hits" &&
        cfg.response_slot_packing
        ? cfg.dim
        : 1;
}

int chain_index(const seal::SEALContext& context, const seal::Ciphertext& ct) {
    const auto data = context.get_context_data(ct.parms_id());
    if (data == nullptr) {
        throw std::runtime_error("ciphertext has invalid parms_id");
    }
    return static_cast<int>(data->chain_index());
}

seal::parms_id_type parms_id_for_chain_index(const seal::SEALContext& context, int target_chain_index) {
    auto data = context.first_context_data();
    while (data != nullptr) {
        if (static_cast<int>(data->chain_index()) == target_chain_index) {
            return data->parms_id();
        }
        data = data->next_context_data();
    }
    throw std::runtime_error("requested chain index is not available");
}

void switch_to_parms(
    const seal::parms_id_type& target,
    seal::Ciphertext& ct,
    seal::Evaluator& evaluator,
    RunStats& stats) {
    if (ct.parms_id() != target) {
        evaluator.mod_switch_to_inplace(ct, target);
        ++stats.mod_switch_count;
    }
}

seal::Ciphertext copy_switched_to(
    const seal::Ciphertext& source,
    const seal::parms_id_type& target,
    seal::Evaluator& evaluator,
    RunStats& stats) {
    seal::Ciphertext copy = source;
    switch_to_parms(target, copy, evaluator, stats);
    return copy;
}

seal::parms_id_type lowest_parms_id(
    const seal::SEALContext& context,
    const std::vector<const seal::Ciphertext*>& ciphertexts) {
    if (ciphertexts.empty()) {
        throw std::runtime_error("cannot find lowest parms_id of empty ciphertext list");
    }
    const seal::Ciphertext* lowest = ciphertexts.front();
    int lowest_index = chain_index(context, *lowest);
    for (const auto* ct : ciphertexts) {
        const int idx = chain_index(context, *ct);
        if (idx < lowest_index) {
            lowest = ct;
            lowest_index = idx;
        }
    }
    return lowest->parms_id();
}

std::uint64_t pow_mod_u64(std::uint64_t base, std::uint32_t exponent, std::uint64_t mod) {
    std::uint64_t result = 1 % mod;
    base %= mod;
    while (exponent > 0) {
        if ((exponent & 1U) != 0U) {
            result = mod_mul(result, base, mod);
        }
        base = mod_mul(base, base, mod);
        exponent >>= 1U;
    }
    return result;
}

std::set<std::uint32_t> all_power_degrees(std::uint32_t max_degree) {
    std::set<std::uint32_t> degrees;
    for (std::uint32_t degree = 1; degree <= max_degree; ++degree) {
        degrees.insert(degree);
    }
    return degrees;
}

std::set<std::uint32_t> ps_giant_degrees(std::uint32_t degree, std::uint32_t low_degree) {
    std::set<std::uint32_t> degrees;
    const auto stride = ps_block_stride(low_degree);
    const auto blocks = ps_block_count(degree, low_degree);
    for (std::size_t block = 1; block < blocks; ++block) {
        const auto giant_degree = static_cast<std::uint32_t>(block * stride);
        if (giant_degree <= degree) {
            degrees.insert(giant_degree);
        }
    }
    return degrees;
}

bool power_basis_covers_required_degrees(
    const std::vector<std::uint32_t>& basis,
    const std::set<std::uint32_t>& required,
    std::uint32_t max_depth) {
    if (required.empty()) {
        return true;
    }

    std::unordered_map<std::uint32_t, std::uint32_t> depths;
    for (const auto degree : basis) {
        if (degree != 0 && required.find(degree) != required.end()) {
            depths.emplace(degree, 0);
        }
    }
    if (required.find(1) != required.end() && depths.find(1) == depths.end()) {
        return false;
    }

    const auto max_required = *required.rbegin();
    for (std::uint32_t layer = 1; layer <= max_depth; ++layer) {
        std::vector<std::uint32_t> known;
        for (const auto& entry : depths) {
            if (entry.second < layer) {
                known.push_back(entry.first);
            }
        }
        std::sort(known.begin(), known.end());
        for (const auto a : known) {
            for (const auto b : known) {
                const auto degree = a + b;
                if (degree > max_required || required.find(degree) == required.end()) {
                    continue;
                }
                if (depths.find(degree) != depths.end()) {
                    continue;
                }
                if (std::max(depths[a], depths[b]) + 1 == layer) {
                    depths.emplace(degree, layer);
                }
            }
        }
    }

    return std::all_of(required.begin(), required.end(), [&](std::uint32_t degree) {
        return depths.find(degree) != depths.end();
    });
}

std::set<std::uint32_t> ps_baby_degrees(std::uint32_t degree, std::uint32_t low_degree) {
    std::set<std::uint32_t> degrees;
    const auto baby_max = std::min(degree, low_degree);
    for (std::uint32_t d = 1; d <= baby_max; ++d) {
        degrees.insert(d);
    }
    return degrees;
}

std::set<std::uint32_t> ps_power_degrees(std::uint32_t degree, std::uint32_t low_degree) {
    auto degrees = ps_baby_degrees(degree, low_degree);
    const auto giants = ps_giant_degrees(degree, low_degree);
    degrees.insert(giants.begin(), giants.end());
    return degrees;
}

PowerTableEstimate estimate_power_table_multiply_count(
    const std::vector<std::uint32_t>& basis,
    const std::set<std::uint32_t>& required,
    std::uint32_t max_depth) {
    if (required.empty()) {
        return PowerTableEstimate{true, 0};
    }

    std::unordered_map<std::uint32_t, std::uint32_t> depths;
    for (const auto degree : basis) {
        if (degree != 0 && required.find(degree) != required.end()) {
            depths.emplace(degree, 0);
        }
    }
    if (required.find(1) != required.end() && depths.find(1) == depths.end()) {
        return PowerTableEstimate{false, 0};
    }

    std::size_t multiply_count = 0;
    const auto max_required = *required.rbegin();
    for (std::uint32_t layer = 1; layer <= max_depth; ++layer) {
        std::vector<std::uint32_t> known;
        known.reserve(depths.size());
        for (const auto& entry : depths) {
            if (entry.second < layer) {
                known.push_back(entry.first);
            }
        }
        std::sort(known.begin(), known.end());

        std::set<std::uint32_t> planned_degrees;
        for (const auto a : known) {
            for (const auto b : known) {
                const auto degree_sum = a + b;
                if (degree_sum > max_required ||
                    required.find(degree_sum) == required.end() ||
                    depths.find(degree_sum) != depths.end() ||
                    planned_degrees.find(degree_sum) != planned_degrees.end()) {
                    continue;
                }
                if (std::max(depths[a], depths[b]) + 1 == layer) {
                    planned_degrees.insert(degree_sum);
                }
            }
        }

        for (const auto degree : planned_degrees) {
            depths.emplace(degree, layer);
            ++multiply_count;
        }
    }

    const bool feasible = std::all_of(required.begin(), required.end(), [&](std::uint32_t degree) {
        return depths.find(degree) != depths.end();
    });
    return PowerTableEstimate{feasible, multiply_count};
}

BatchLayout make_layout(const ExperimentConfig& cfg, std::size_t slot_count) {
    BatchLayout layout;
    layout.slot_count = slot_count;
    layout.row_size = slot_count / 2;
    layout.client_block_size = cfg.client_n * cfg.dim;
    if (layout.client_block_size == 0 || layout.client_block_size > layout.row_size) {
        throw std::runtime_error("client_n * dim must fit in one BFV batching row");
    }
    layout.replicas_per_row = layout.row_size / layout.client_block_size;
    if (layout.replicas_per_row == 0) {
        throw std::runtime_error("no batching replicas available for client block");
    }
    layout.server_batch_size = 2 * layout.replicas_per_row;
    return layout;
}

std::size_t range_eval_batches(const ExperimentConfig& cfg, const BatchLayout& layout) {
    return (cfg.server_n + layout.server_batch_size - 1) / layout.server_batch_size;
}

std::size_t ps_block_ctct_per_batch(std::uint32_t degree, std::uint32_t low_degree) {
    const auto stride = ps_block_stride(low_degree);
    if (degree == 0) {
        return 0;
    }
    return (static_cast<std::size_t>(degree) - 1) / stride;
}

std::uint32_t effective_all_powers_max_depth(const ExperimentConfig& cfg) {
    return cfg.all_powers_max_depth == 0 ? cfg.power_max_depth : cfg.all_powers_max_depth;
}

std::uint32_t effective_ps_power_max_depth(const ExperimentConfig& cfg) {
    return cfg.ps_power_max_depth == 0 ? cfg.power_max_depth : cfg.ps_power_max_depth;
}

StrategyChoice choose_poly_eval_strategy(
    const ExperimentConfig& cfg,
    const BatchLayout& layout) {
    const auto degree = range_power_degree(cfg);
    const auto all_required = all_power_degrees(degree);
    const auto ps_required = ps_power_degrees(degree, cfg.ps_low_degree);
    const auto all_depth = effective_all_powers_max_depth(cfg);
    const auto ps_depth = effective_ps_power_max_depth(cfg);
    const auto all_estimate = estimate_power_table_multiply_count(
        cfg.power_basis,
        all_required,
        all_depth);
    const auto ps_power_estimate = estimate_power_table_multiply_count(
        cfg.power_basis,
        ps_required,
        ps_depth);
    const bool ps_feasible = ps_power_estimate.feasible;

    StrategyChoice choice;
    choice.effective_all_powers_max_depth = all_depth;
    choice.effective_ps_power_max_depth = ps_depth;
    choice.range_eval_batches = range_eval_batches(cfg, layout);
    choice.ps_block_ctct_per_batch = ps_block_ctct_per_batch(degree, cfg.ps_low_degree);
    choice.all_powers_ctct_estimate = all_estimate.multiply_count;
    choice.ps_ctct_estimate = ps_power_estimate.multiply_count +
        choice.range_eval_batches * choice.ps_block_ctct_per_batch;

    if (cfg.poly_eval_strategy == "all_powers") {
        if (!all_estimate.feasible) {
            throw std::runtime_error("power_basis does not cover required range powers within power_max_depth");
        }
        choice.strategy = PolyEvalStrategy::AllPowers;
        return choice;
    }
    if (cfg.poly_eval_strategy == "paterson_stockmeyer") {
        if (!ps_feasible) {
            throw std::runtime_error("power_basis does not cover required Paterson-Stockmeyer powers");
        }
        choice.strategy = PolyEvalStrategy::PatersonStockmeyer;
        return choice;
    }

    if (all_estimate.feasible && ps_feasible) {
        choice.strategy = choice.ps_ctct_estimate < choice.all_powers_ctct_estimate
            ? PolyEvalStrategy::PatersonStockmeyer
            : PolyEvalStrategy::AllPowers;
        return choice;
    }
    if (all_estimate.feasible) {
        choice.strategy = PolyEvalStrategy::AllPowers;
        return choice;
    }
    if (ps_feasible) {
        choice.strategy = PolyEvalStrategy::PatersonStockmeyer;
        return choice;
    }
    throw std::runtime_error("power_basis covers neither all-powers nor Paterson-Stockmeyer requirements");
}

seal::Plaintext encode_vector(seal::BatchEncoder& encoder, const std::vector<std::uint64_t>& values) {
    seal::Plaintext plain;
    encoder.encode(values, plain);
    return plain;
}

bool all_zero(const std::vector<std::uint64_t>& values) {
    return std::all_of(values.begin(), values.end(), [](std::uint64_t value) {
        return value == 0;
    });
}

seal::EncryptionParameters make_params(const ExperimentConfig& cfg) {
    seal::EncryptionParameters parms(seal::scheme_type::bfv);
    parms.set_poly_modulus_degree(cfg.poly_modulus_degree);
    if (cfg.coeff_modulus_bits.empty()) {
        parms.set_coeff_modulus(seal::CoeffModulus::BFVDefault(cfg.poly_modulus_degree));
    } else {
        parms.set_coeff_modulus(seal::CoeffModulus::Create(cfg.poly_modulus_degree, cfg.coeff_modulus_bits));
    }
    if (cfg.plain_modulus != 0) {
        parms.set_plain_modulus(seal::Modulus(cfg.plain_modulus));
    } else {
        parms.set_plain_modulus(seal::PlainModulus::Batching(
            cfg.poly_modulus_degree,
            static_cast<int>(cfg.plain_modulus_bits)));
    }
    return parms;
}

std::string join_coeff_modulus_bits(const std::vector<seal::Modulus>& coeff_modulus) {
    std::ostringstream out;
    for (std::size_t i = 0; i < coeff_modulus.size(); ++i) {
        if (i != 0) {
            out << '|';
        }
        out << coeff_modulus[i].bit_count();
    }
    return out.str();
}

std::size_t coeff_modulus_total_bits(const std::vector<seal::Modulus>& coeff_modulus) {
    std::size_t total = 0;
    for (const auto& prime : coeff_modulus) {
        total += prime.bit_count();
    }
    return total;
}

EncryptedQuery encrypt_query(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    std::uint64_t plain_modulus,
    const std::set<std::uint32_t>& range_required_degrees,
    const std::set<std::uint32_t>& high_required_degrees,
    const BatchLayout& layout,
    seal::BatchEncoder& encoder,
    seal::Encryptor& encryptor,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    const seal::RelinKeys& relin_keys,
    const seal::GaloisKeys& galois_keys,
    const RoutingContext* routing_context,
    RunStats& stats) {
    EncryptedQuery query;
    query.relin_keys = relin_keys;
    query.galois_keys = galois_keys;
    if (cfg.serialize) {
        stats.relin_keys_bytes = serialized_size(query.relin_keys);
        stats.galois_keys_bytes = serialized_size(query.galois_keys);
    }
    const bool use_routing = routing_enabled(cfg);
    if (use_routing && routing_context == nullptr) {
        throw std::runtime_error("routing query requires a routing context");
    }

    auto pack_range_power = [&](std::uint32_t degree) {
        std::vector<std::uint64_t> slots(layout.slot_count, 0);
        if (use_routing) {
            for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                const auto logical_position = routing_context->client_positions[i];
                for (std::size_t j = 0; j < cfg.dim; ++j) {
                    const auto value = cpp_int_mod_u64(dataset.clients[i].coords[j], plain_modulus);
                    const auto packed_value = pow_mod_u64(value, degree, plain_modulus);
                    for (std::size_t replica = 0; replica < routing_context->replica_count; ++replica) {
                        const auto position = routing_context->physical_position(logical_position, replica);
                        slots[routing_context->slot(position, j, cfg.dim)] = packed_value;
                    }
                }
            }
        } else {
            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                        for (std::size_t j = 0; j < cfg.dim; ++j) {
                            const auto value = cpp_int_mod_u64(dataset.clients[i].coords[j], plain_modulus);
                            slots[layout.slot(row, replica, i, j, cfg.dim)] = pow_mod_u64(value, degree, plain_modulus);
                        }
                    }
                }
            }
        }
        auto encrypted_query = encrypt_query_plaintext(
            encode_vector(encoder, slots),
            cfg,
            encryptor,
            context);
        if (cfg.serialize) {
            query.byte_count += encrypted_query.byte_count;
        }
        ++query.ciphertext_count;
        ++stats.transmitted_power_ciphertexts;
        ++stats.packed_query_ciphertexts;
        query.range_powers.emplace(degree, std::move(encrypted_query.ciphertext));
    };

    auto pack_high_power = [&](std::size_t prefix_level, std::uint32_t degree) {
        std::vector<std::uint64_t> slots(layout.slot_count, 0);
        if (use_routing) {
            for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                const auto logical_position = routing_context->client_positions[i];
                for (std::size_t j = 0; j < cfg.dim; ++j) {
                    const auto value = prefix_mod(dataset.clients[i].coords[j], cfg.base_bits, prefix_level, plain_modulus);
                    const auto packed_value = pow_mod_u64(value, degree, plain_modulus);
                    for (std::size_t replica = 0; replica < routing_context->replica_count; ++replica) {
                        const auto position = routing_context->physical_position(logical_position, replica);
                        slots[routing_context->slot(position, j, cfg.dim)] = packed_value;
                    }
                }
            }
        } else {
            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                        for (std::size_t j = 0; j < cfg.dim; ++j) {
                            const auto value = prefix_mod(dataset.clients[i].coords[j], cfg.base_bits, prefix_level, plain_modulus);
                            slots[layout.slot(row, replica, i, j, cfg.dim)] = pow_mod_u64(value, degree, plain_modulus);
                        }
                    }
                }
            }
        }
        auto encrypted_query = encrypt_query_plaintext(
            encode_vector(encoder, slots),
            cfg,
            encryptor,
            context);
        auto& encrypted = encrypted_query.ciphertext;
        const int high_initial_chain_index = chain_index(context, encrypted);
        if (stats.high_query_initial_chain_index < 0) {
            stats.high_query_initial_chain_index = high_initial_chain_index;
        }
        bool high_mod_switched = false;
        stats.high_query_final_chain_index = chain_index(context, encrypted);
        if (cfg.serialize) {
            query.byte_count += high_mod_switched
                ? serialized_size(encrypted)
                : encrypted_query.byte_count;
        }
        ++query.ciphertext_count;
        ++stats.transmitted_power_ciphertexts;
        ++stats.packed_query_ciphertexts;
        ++stats.high_query_ciphertexts;
        query.high_powers[prefix_level].emplace(degree, std::move(encrypted));
    };

    for (const auto degree : cfg.power_basis) {
        if (range_required_degrees.find(degree) != range_required_degrees.end()) {
            pack_range_power(degree);
        }
    }

    if (uses_high_check(cfg)) {
        for (const auto prefix_level : high_prefix_levels(cfg)) {
            for (const auto degree : high_transmitted_degrees()) {
                if (high_required_degrees.find(degree) == high_required_degrees.end()) {
                    throw std::runtime_error("high transmitted degree is not required by high check");
                }
                pack_high_power(prefix_level, degree);
            }
        }
    }
    return query;
}

std::unordered_map<std::uint32_t, seal::Ciphertext> build_power_table(
    const std::unordered_map<std::uint32_t, seal::Ciphertext>& transmitted,
    const std::set<std::uint32_t>& required_degrees,
    const ExperimentConfig& cfg,
    std::uint32_t max_depth,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    const seal::RelinKeys& relin_keys,
    RunStats& stats) {
    std::unordered_map<std::uint32_t, seal::Ciphertext> powers;
    std::unordered_map<std::uint32_t, std::uint32_t> depths;
    for (const auto& entry : transmitted) {
        if (required_degrees.find(entry.first) != required_degrees.end()) {
            powers.emplace(entry.first, entry.second);
            depths.emplace(entry.first, 0);
        }
    }
    if (required_degrees.find(1) != required_degrees.end() && powers.find(1) == powers.end()) {
        throw std::runtime_error("power basis must provide encrypted degree 1");
    }
    if (required_degrees.empty()) {
        return powers;
    }
    const auto max_degree = *required_degrees.rbegin();

    for (std::uint32_t layer = 1; layer <= max_depth; ++layer) {
        struct PowerTask {
            std::uint32_t degree = 0;
            std::uint32_t left_degree = 0;
            std::uint32_t right_degree = 0;
            seal::Ciphertext left;
            seal::Ciphertext right;
        };

        std::vector<std::uint32_t> known;
        known.reserve(powers.size());
        for (const auto& entry : depths) {
            if (entry.second < layer) {
                known.push_back(entry.first);
            }
        }
        std::sort(known.begin(), known.end());

        std::vector<PowerTask> tasks;
        std::set<std::uint32_t> planned_degrees;
        for (const auto a : known) {
            for (const auto b : known) {
                const auto degree = a + b;
                if (degree > max_degree ||
                    required_degrees.find(degree) == required_degrees.end() ||
                    powers.find(degree) != powers.end() ||
                    planned_degrees.find(degree) != planned_degrees.end()) {
                    continue;
                }
                if (std::max(depths[a], depths[b]) + 1 != layer) {
                    continue;
                }
                planned_degrees.insert(degree);
                PowerTask task;
                task.degree = degree;
                task.left_degree = a;
                task.right_degree = b;
                task.left = powers.at(a);
                task.right = powers.at(b);
                tasks.push_back(std::move(task));
            }
        }

        struct PowerTaskResult {
            std::uint32_t degree = 0;
            seal::Ciphertext ciphertext;
            RunStats stats;
        };
        std::vector<PowerTaskResult> new_powers(tasks.size());
        const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
        const auto power_threads = std::max<std::size_t>(1, std::min<std::size_t>(requested_threads, tasks.size()));
        parallel_for(tasks.size(), power_threads, [&](std::size_t index) {
            seal::Evaluator local_evaluator(context);
            RunStats local_stats;
            auto& task = tasks[index];
            const auto& left_source = task.left;
            const auto& right_source = task.right;
            const auto target = lowest_parms_id(context, {&left_source, &right_source});
            auto left = copy_switched_to(left_source, target, local_evaluator, local_stats);
            auto right = copy_switched_to(right_source, target, local_evaluator, local_stats);
            local_evaluator.multiply_inplace(left, right);
            ++local_stats.ct_ct_multiply_count;
            local_evaluator.relinearize_inplace(left, relin_keys);
            ++local_stats.relinearize_count;
            if (cfg.mod_switch_policy == "after_multiply_layer" && chain_index(context, left) > 0) {
                local_evaluator.mod_switch_to_next_inplace(left);
                ++local_stats.mod_switch_count;
            }
            new_powers[index] = PowerTaskResult{task.degree, std::move(left), local_stats};
        });

        for (auto& entry : new_powers) {
            merge_power_derivation_stats(stats, entry.stats);
            depths.emplace(entry.degree, layer);
            powers.emplace(entry.degree, std::move(entry.ciphertext));
            ++stats.derived_power_ciphertexts;
        }
    }

    for (const auto degree : required_degrees) {
        if (powers.find(degree) == powers.end()) {
            throw std::runtime_error("power basis does not cover all required degrees");
        }
    }
    return powers;
}

seal::Ciphertext eval_plain_poly_on_encrypted_powers(
    const std::vector<std::vector<std::uint64_t>>& coeffs,
    const std::unordered_map<std::uint32_t, seal::Ciphertext>& powers,
    seal::BatchEncoder& encoder,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    RunStats& stats) {
    std::vector<const seal::Ciphertext*> terms;
    for (std::size_t degree = 1; degree < coeffs.size(); ++degree) {
        if (!all_zero(coeffs[degree])) {
            terms.push_back(&powers.at(static_cast<std::uint32_t>(degree)));
        }
    }
    if (terms.empty()) {
        throw std::runtime_error("polynomial has no encrypted term");
    }
    const auto target = lowest_parms_id(context, terms);

    bool has_acc = false;
    seal::Ciphertext acc;
    for (std::size_t degree = 1; degree < coeffs.size(); ++degree) {
        if (all_zero(coeffs[degree])) {
            continue;
        }
        auto term = copy_switched_to(powers.at(static_cast<std::uint32_t>(degree)), target, evaluator, stats);
        evaluator.multiply_plain_inplace(term, encode_vector(encoder, coeffs[degree]));
        if (!has_acc) {
            acc = std::move(term);
            has_acc = true;
        } else {
            evaluator.add_inplace(acc, term);
        }
    }
    if (!has_acc) {
        throw std::runtime_error("polynomial has no encrypted term");
    }

    if (!coeffs.empty() && !all_zero(coeffs[0])) {
        evaluator.add_plain_inplace(acc, encode_vector(encoder, coeffs[0]));
    }
    return acc;
}

void add_aligned_inplace(
    seal::Ciphertext& target,
    seal::Ciphertext& addend,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    RunStats& stats);

bool all_zero(const std::vector<std::vector<std::uint64_t>>& coeffs) {
    return std::all_of(coeffs.begin(), coeffs.end(), [](const std::vector<std::uint64_t>& values) {
        return all_zero(values);
    });
}

seal::Ciphertext eval_paterson_stockmeyer_poly(
    const std::vector<std::vector<std::uint64_t>>& coeffs,
    const std::unordered_map<std::uint32_t, seal::Ciphertext>& powers,
    std::uint32_t low_degree,
    const ExperimentConfig& cfg,
    const seal::RelinKeys& relin_keys,
    seal::BatchEncoder& encoder,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    RunStats& stats) {
    const auto degree = coeffs.empty() ? 0U : static_cast<std::uint32_t>(coeffs.size() - 1);
    const auto stride = ps_block_stride(low_degree);
    const auto blocks = ps_block_count(degree, low_degree);
    bool has_acc = false;
    seal::Ciphertext acc;

    for (std::size_t block = 0; block < blocks; ++block) {
        const auto start = block * stride;
        const auto end = std::min<std::size_t>(start + stride, coeffs.size());
        std::vector<std::vector<std::uint64_t>> block_coeffs;
        block_coeffs.reserve(low_degree);
        for (std::size_t idx = start; idx < end; ++idx) {
            block_coeffs.push_back(coeffs[idx]);
        }
        if (all_zero(block_coeffs)) {
            continue;
        }

        bool has_local_encrypted_term = false;
        for (std::size_t idx = 1; idx < block_coeffs.size(); ++idx) {
            if (!all_zero(block_coeffs[idx])) {
                has_local_encrypted_term = true;
                break;
            }
        }

        seal::Ciphertext block_value;
        if (has_local_encrypted_term) {
            block_value = eval_plain_poly_on_encrypted_powers(
                block_coeffs,
                powers,
                encoder,
                context,
                evaluator,
                stats);
        } else if (block != 0 && !block_coeffs.empty() && !all_zero(block_coeffs[0])) {
            const auto giant_degree = static_cast<std::uint32_t>(block * stride);
            block_value = powers.at(giant_degree);
            evaluator.multiply_plain_inplace(block_value, encode_vector(encoder, block_coeffs[0]));
        } else {
            throw std::runtime_error("polynomial has no encrypted term");
        }
        ++stats.ps_block_eval_count;

        if (block != 0 && has_local_encrypted_term) {
            const auto giant_degree = static_cast<std::uint32_t>(block * stride);
            const auto target = lowest_parms_id(context, {&block_value, &powers.at(giant_degree)});
            switch_to_parms(target, block_value, evaluator, stats);
            auto giant = copy_switched_to(powers.at(giant_degree), target, evaluator, stats);
            evaluator.multiply_inplace(block_value, giant);
            ++stats.ct_ct_multiply_count;
            evaluator.relinearize_inplace(block_value, relin_keys);
            ++stats.relinearize_count;
            if (cfg.mod_switch_policy == "after_multiply_layer" && chain_index(context, block_value) > 0) {
                evaluator.mod_switch_to_next_inplace(block_value);
                ++stats.mod_switch_count;
            }
        }

        if (!has_acc) {
            acc = std::move(block_value);
            has_acc = true;
        } else {
            add_aligned_inplace(acc, block_value, context, evaluator, stats);
        }
    }

    if (!has_acc) {
        throw std::runtime_error("polynomial has no encrypted term");
    }
    return acc;
}

void add_aligned_inplace(
    seal::Ciphertext& target,
    seal::Ciphertext& addend,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    RunStats& stats) {
    const auto parms = lowest_parms_id(context, {&target, &addend});
    switch_to_parms(parms, target, evaluator, stats);
    switch_to_parms(parms, addend, evaluator, stats);
    evaluator.add_inplace(target, addend);
}

std::vector<seal::Ciphertext> server_evaluate(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const EncryptedQuery& query,
    std::uint64_t plain_modulus,
    const BatchLayout& layout,
    PolyEvalStrategy strategy,
    std::uint32_t range_power_max_depth,
    seal::BatchEncoder& encoder,
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    const RoutingContext* routing_context,
    const std::vector<std::vector<RoutingPlacement>>* routing_layer_plan,
    RunStats& stats) {
    std::vector<seal::Ciphertext> response;
    const bool client_hits = cfg.result_granularity == "client_hits";
    const std::size_t slot_pack_factor = response_slot_pack_factor(cfg);
    const bool multiply_compression = client_hits &&
        (cfg.response_multiply_compression == "enabled" ||
         (cfg.response_multiply_compression == "auto" && cfg.poly_modulus_degree >= 16384));
    const auto range_required_degrees = strategy == PolyEvalStrategy::PatersonStockmeyer
        ? ps_power_degrees(range_power_degree(cfg), cfg.ps_low_degree)
        : all_power_degrees(range_power_degree(cfg));
    auto range_power_table = build_power_table(
        query.range_powers,
        range_required_degrees,
        cfg,
        range_power_max_depth,
        context,
        evaluator,
        query.relin_keys,
        stats);
    std::unordered_map<std::size_t, std::unordered_map<std::uint32_t, seal::Ciphertext>> high_power_tables;
    if (uses_high_check(cfg)) {
        for (const auto prefix_level : high_prefix_levels(cfg)) {
            const auto found = query.high_powers.find(prefix_level);
            if (found == query.high_powers.end()) {
                throw std::runtime_error("missing high prefix query ciphertext");
            }
            high_power_tables.emplace(
                prefix_level,
                build_power_table(
                    found->second,
                    high_required_power_degrees(),
                    cfg,
                    cfg.power_max_depth,
                    context,
                    evaluator,
                    query.relin_keys,
                    stats));
        }
    }

    if (routing_enabled(cfg)) {
        if (routing_context == nullptr || routing_layer_plan == nullptr) {
            throw std::runtime_error("routing server evaluation requires a routing context and layer plan");
        }
        const auto& routing = *routing_context;
        const auto& layers = *routing_layer_plan;
        stats.range_eval_batches = layers.size();
        const auto output_pack_factor = cfg.response_slot_packing ? cfg.dim : 1;
        const bool layer_parallel_mode = cfg.routing_server_parallel_mode == "layer";
        const auto routing_group_count =
            layer_parallel_mode
                ? layers.size()
                : (layers.size() + output_pack_factor - 1) / output_pack_factor;
        const auto compute_pack_factor = layer_parallel_mode ? std::size_t{1} : output_pack_factor;
        stats.response_slot_pack_factor = output_pack_factor;
        stats.response_slot_packing = output_pack_factor > 1;
        const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
        const bool rotation_parallelism_enabled =
            !layer_parallel_mode && requested_threads > 1 && cfg.dim >= 4 && routing_group_count < requested_threads;
        const bool layer_fill_parallelism_enabled =
            !layer_parallel_mode && requested_threads > 1 && cfg.dim >= 4 && routing_group_count < requested_threads;
        const auto effective_thread_count = resolve_effective_thread_count(
            cfg.thread_count,
            routing_group_count,
            cfg.dim,
            rotation_parallelism_enabled);
        stats.thread_count = cfg.thread_count;
        stats.effective_thread_count = effective_thread_count;
        stats.rotation_parallelism_enabled = rotation_parallelism_enabled;
        stats.routing_layer_task_count = routing_group_count;
        stats.routing_effective_worker_count = effective_thread_count;
        stats.routing_rotation_parallelism_enabled = rotation_parallelism_enabled;
        stats.routing_server_parallel_mode = cfg.routing_server_parallel_mode;
        stats.server_poly_cache_mode = cfg.server_poly_cache_mode;
        stats.server_poly_cache_max_mb = cfg.server_poly_cache_max_mb;

        const auto range_coeff_count = static_cast<std::size_t>(range_power_degree(cfg)) + 1;
        const auto high_levels = uses_high_check(cfg) ? high_prefix_levels(cfg) : std::vector<std::size_t>{};
        const auto high_coeff_count = uses_high_check(cfg) ? static_cast<std::size_t>(high_power_degree()) + 1 : 0;
        const auto server_dim_count = dataset.servers.size() * cfg.dim;
        const bool server_poly_cache_enabled = should_enable_server_poly_cache(cfg, uses_high_check(cfg));
        stats.server_poly_cache_enabled = server_poly_cache_enabled;
        std::vector<std::uint64_t> server_low_mods(server_dim_count, 0);
        std::vector<std::uint64_t> server_high_mods(uses_high_check(cfg) ? server_dim_count * high_levels.size() : 0, 0);
        std::vector<std::uint64_t> range_coeff_cache;
        std::vector<std::uint64_t> high_coeff_cache;
        if (server_poly_cache_enabled) {
            range_coeff_cache.resize(server_dim_count * range_coeff_count);
            if (uses_high_check(cfg)) {
                high_coeff_cache.resize(server_dim_count * high_levels.size() * high_coeff_count);
            }
        }
        const auto coeff_cache_start = Clock::now();
        parallel_for(server_dim_count, effective_thread_count, [&](std::size_t index) {
            const auto server_index = index / cfg.dim;
            const auto dim_index = index % cfg.dim;
            const auto& coord = dataset.servers[server_index].coords[dim_index];
            const auto low_mod = cpp_int_mod_u64(coord, plain_modulus);
            server_low_mods[index] = low_mod;
            if (uses_high_check(cfg)) {
                for (std::size_t level_index = 0; level_index < high_levels.size(); ++level_index) {
                    const auto high_mod = prefix_mod(coord, cfg.base_bits, high_levels[level_index], plain_modulus);
                    const auto high_mod_index = index * high_levels.size() + level_index;
                    server_high_mods[high_mod_index] = high_mod;
                    if (server_poly_cache_enabled) {
                        const auto h_coeff = centered_interval_root_polynomial(high_mod, 1, plain_modulus);
                        const auto coeff_offset = high_mod_index * high_coeff_count;
                        std::copy(
                            h_coeff.begin(),
                            h_coeff.end(),
                            high_coeff_cache.begin() + static_cast<std::ptrdiff_t>(coeff_offset));
                    }
                }
            }
            if (server_poly_cache_enabled) {
                const auto r_coeff = centered_interval_root_polynomial(low_mod, cfg.delta, plain_modulus);
                std::copy(
                    r_coeff.begin(),
                    r_coeff.end(),
                    range_coeff_cache.begin() + static_cast<std::ptrdiff_t>(index * range_coeff_count));
            }
        });
        stats.server_coeff_ms += ms_since(coeff_cache_start, Clock::now());

        struct PackedGroupResult {
            seal::Ciphertext ciphertext;
            RunStats stats;
            bool present = false;
        };

        auto build_group = [&](std::size_t group_index) {
            seal::BatchEncoder local_encoder(context);
            seal::Evaluator local_evaluator(context);
            RunStats group_stats;
            std::vector<std::vector<std::uint64_t>> range_coeffs(
                range_power_degree(cfg) + 1,
                std::vector<std::uint64_t>(layout.slot_count, 0));
            std::vector<std::vector<std::vector<std::uint64_t>>> high_coeffs_by_level;
            if (uses_high_check(cfg)) {
                high_coeffs_by_level.assign(
                    high_levels.size(),
                    std::vector<std::vector<std::uint64_t>>(
                        high_power_degree() + 1,
                        std::vector<std::uint64_t>(layout.slot_count, 0)));
            }
            std::vector<std::uint64_t> masks(layout.slot_count, 0);
            std::vector<std::uint64_t> identity(layout.slot_count, 0);
            std::vector<std::uint8_t> occupied(routing.category_count, 0);
            std::vector<seal::Ciphertext> rotation_terms;
            rotation_terms.reserve(cfg.dim);
            std::vector<RunStats> rotation_stats(cfg.dim);
            const auto layer_fill_threads = layer_fill_parallelism_enabled
                ? std::max<std::size_t>(1, requested_threads / std::max<std::size_t>(1, routing_group_count))
                : std::size_t{1};

            struct LayerResult {
                seal::Ciphertext ciphertext;
                RunStats stats;
                bool present = false;
            };

            auto reset_common_buffers = [&](RunStats& local_stats) {
                const auto reset_start = Clock::now();
                std::fill(masks.begin(), masks.end(), 0);
                std::fill(identity.begin(), identity.end(), 0);
                std::fill(occupied.begin(), occupied.end(), 0);
                const auto elapsed = ms_since(reset_start, Clock::now());
                local_stats.server_buffer_reset_ms += elapsed;
                local_stats.server_layer_build_ms += elapsed;
            };

            auto reset_coeff_buffers = [&](RunStats& local_stats) {
                const auto reset_start = Clock::now();
                for (auto& coeff : range_coeffs) {
                    std::fill(coeff.begin(), coeff.end(), 0);
                }
                for (auto& high_coeffs : high_coeffs_by_level) {
                    for (auto& coeff : high_coeffs) {
                        std::fill(coeff.begin(), coeff.end(), 0);
                    }
                }
                const auto elapsed = ms_since(reset_start, Clock::now());
                local_stats.server_buffer_reset_ms += elapsed;
                local_stats.server_layer_build_ms += elapsed;
            };

            auto build_layer = [&](std::size_t layer_index, std::size_t target_offset) {
                RunStats local_stats;
                reset_common_buffers(local_stats);
                const bool empty_layer = layers[layer_index].empty();

                if (empty_layer) {
                    const auto mask_start = Clock::now();
                    seal::Ciphertext padding = range_power_table.at(1);
                    for (std::size_t position = 0; position < routing.category_count; ++position) {
                        const auto slot = routing.slot(position, target_offset, cfg.dim);
                        identity[slot] = 1;
                        masks[slot] = 1;
                    }
                    local_evaluator.add_plain_inplace(padding, encode_vector(local_encoder, identity));
                    local_evaluator.multiply_plain_inplace(padding, encode_vector(local_encoder, masks));
                    const auto elapsed = ms_since(mask_start, Clock::now());
                    local_stats.server_mask_ms += elapsed;
                    local_stats.server_layer_build_ms += elapsed;
                    return LayerResult{std::move(padding), local_stats, true};
                }

                reset_coeff_buffers(local_stats);

                const auto coeff_start = Clock::now();
                auto fill_placement_range = [&](std::size_t begin, std::size_t end) {
                    for (std::size_t placement_index = begin; placement_index < end; ++placement_index) {
                        const auto& placement = layers[layer_index][placement_index];
                        for (std::size_t j = 0; j < cfg.dim; ++j) {
                            const auto server_dim_index = placement.server_index * cfg.dim + j;
                            const auto slot = routing.slot(placement.position, j, cfg.dim);
                            if (server_poly_cache_enabled) {
                                const auto coeff_offset = server_dim_index * range_coeff_count;
                                for (std::size_t d = 0; d < range_coeff_count; ++d) {
                                    range_coeffs[d][slot] = range_coeff_cache[coeff_offset + d];
                                }
                            } else {
                                const auto r_coeff = centered_interval_root_polynomial(
                                    server_low_mods[server_dim_index],
                                    cfg.delta,
                                    plain_modulus);
                                for (std::size_t d = 0; d < r_coeff.size(); ++d) {
                                    range_coeffs[d][slot] = r_coeff[d];
                                }
                            }
                            if (uses_high_check(cfg)) {
                                for (std::size_t level_index = 0; level_index < high_levels.size(); ++level_index) {
                                    const auto high_mod_index = server_dim_index * high_levels.size() + level_index;
                                    if (server_poly_cache_enabled) {
                                        const auto coeff_offset = high_mod_index * high_coeff_count;
                                        for (std::size_t d = 0; d < high_coeff_count; ++d) {
                                            high_coeffs_by_level[level_index][d][slot] =
                                                high_coeff_cache[coeff_offset + d];
                                        }
                                    } else {
                                        const auto h_coeff = centered_interval_root_polynomial(
                                            server_high_mods[high_mod_index],
                                            1,
                                            plain_modulus);
                                        for (std::size_t d = 0; d < h_coeff.size(); ++d) {
                                            high_coeffs_by_level[level_index][d][slot] = h_coeff[d];
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
                const auto placement_count_in_layer = layers[layer_index].size();
                if (layer_fill_threads > 1 && placement_count_in_layer >= layer_fill_threads * 8) {
                    const auto worker_count = std::min(layer_fill_threads, placement_count_in_layer);
                    parallel_for(worker_count, worker_count, [&](std::size_t worker) {
                        const auto begin = worker * placement_count_in_layer / worker_count;
                        const auto end = (worker + 1) * placement_count_in_layer / worker_count;
                        fill_placement_range(begin, end);
                    });
                } else {
                    fill_placement_range(0, placement_count_in_layer);
                }
                const auto coeff_elapsed = ms_since(coeff_start, Clock::now());
                local_stats.server_coeff_ms += coeff_elapsed;
                local_stats.server_layer_build_ms += coeff_elapsed;

                const auto poly_eval_start = Clock::now();
                seal::Ciphertext range_residual;
                if (strategy == PolyEvalStrategy::PatersonStockmeyer) {
                    range_residual = eval_paterson_stockmeyer_poly(
                        range_coeffs,
                        range_power_table,
                        cfg.ps_low_degree,
                        cfg,
                        query.relin_keys,
                        local_encoder,
                        context,
                        local_evaluator,
                        local_stats);
                } else {
                    range_residual = eval_plain_poly_on_encrypted_powers(
                        range_coeffs,
                        range_power_table,
                        local_encoder,
                        context,
                        local_evaluator,
                        local_stats);
                }
                if (uses_high_check(cfg)) {
                    for (std::size_t level_index = 0; level_index < high_levels.size(); ++level_index) {
                        const auto prefix_level = high_levels[level_index];
                        auto high_residual = eval_plain_poly_on_encrypted_powers(
                            high_coeffs_by_level[level_index],
                            high_power_tables.at(prefix_level),
                            local_encoder,
                            context,
                            local_evaluator,
                            local_stats);
                        add_aligned_inplace(range_residual, high_residual, context, local_evaluator, local_stats);
                    }
                }
                local_stats.server_poly_eval_ms += ms_since(poly_eval_start, Clock::now());

                const auto rotation_start = Clock::now();
                seal::Ciphertext aggregate;
                bool has_aggregate = false;
                if (rotation_parallelism_enabled && cfg.dim > 1) {
                    std::fill(rotation_stats.begin(), rotation_stats.end(), RunStats{});
                    const auto rotation_threads = std::min(effective_thread_count, cfg.dim);
                    rotation_terms.clear();
                    for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                        rotation_terms.emplace_back(range_residual);
                    }
                    parallel_for(cfg.dim, rotation_threads, [&](std::size_t offset) {
                        seal::Evaluator rotation_evaluator(context);
                        if (offset != target_offset) {
                            rotation_evaluator.rotate_rows_inplace(
                                rotation_terms[offset],
                                static_cast<int>(offset) - static_cast<int>(target_offset),
                                query.galois_keys);
                            ++rotation_stats[offset].rotation_count;
                        }
                    });
                    for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                        merge_server_stats(local_stats, rotation_stats[offset]);
                        if (!has_aggregate) {
                            aggregate = std::move(rotation_terms[offset]);
                            has_aggregate = true;
                        } else {
                            add_aligned_inplace(aggregate, rotation_terms[offset], context, local_evaluator, local_stats);
                        }
                    }
                } else {
                    for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                        auto term = range_residual;
                        if (offset != target_offset) {
                            local_evaluator.rotate_rows_inplace(
                                term,
                                static_cast<int>(offset) - static_cast<int>(target_offset),
                                query.galois_keys);
                            ++local_stats.rotation_count;
                        }
                        if (!has_aggregate) {
                            aggregate = std::move(term);
                            has_aggregate = true;
                        } else {
                            add_aligned_inplace(aggregate, term, context, local_evaluator, local_stats);
                        }
                    }
                }
                if (!has_aggregate) {
                    throw std::runtime_error("routing dimension aggregation produced no ciphertext");
                }
                local_stats.server_rotation_ms += ms_since(rotation_start, Clock::now());

                const auto mask_start = Clock::now();
                for (const auto& placement : layers[layer_index]) {
                    occupied[placement.position] = 1;
                    const auto slot = routing.slot(placement.position, target_offset, cfg.dim);
                    masks[slot] = deterministic_mask(
                        cfg,
                        plain_modulus,
                        layer_index,
                        placement.position,
                        target_offset,
                        placement.probe_index,
                        placement.server_index);
                }
                for (std::size_t position = 0; position < routing.category_count; ++position) {
                    if (occupied[position] != 0) {
                        continue;
                    }
                    const auto slot = routing.slot(position, target_offset, cfg.dim);
                    identity[slot] = 1;
                    masks[slot] = 1;
                }
                local_evaluator.add_plain_inplace(aggregate, encode_vector(local_encoder, identity));
                local_evaluator.multiply_plain_inplace(aggregate, encode_vector(local_encoder, masks));
                const auto mask_elapsed = ms_since(mask_start, Clock::now());
                local_stats.server_mask_ms += mask_elapsed;
                local_stats.server_layer_build_ms += mask_elapsed;
                return LayerResult{std::move(aggregate), local_stats, true};
            };

            const auto group_start = layer_parallel_mode ? group_index : group_index * output_pack_factor;
            bool has_group = false;
            seal::Ciphertext packed_group;
            for (std::size_t offset = 0; offset < compute_pack_factor; ++offset) {
                const auto layer_index = group_start + offset;
                if (layer_index >= layers.size()) {
                    continue;
                }
                const auto target_offset = layer_parallel_mode
                    ? (layer_index % output_pack_factor)
                    : offset;
                auto layer = build_layer(layer_index, target_offset);
                merge_server_stats(group_stats, layer.stats);
                if (!layer.present) {
                    continue;
                }
                if (!has_group) {
                    packed_group = std::move(layer.ciphertext);
                    has_group = true;
                } else {
                    add_aligned_inplace(packed_group, layer.ciphertext, context, local_evaluator, group_stats);
                }
            }
            if (!has_group) {
                return PackedGroupResult{};
            }
            if (layer_parallel_mode) {
                group_stats.server_intermediate_ciphertexts = 1;
                return PackedGroupResult{std::move(packed_group), group_stats, true};
            }
            const auto serialize_start = Clock::now();
            const auto level0_parms = parms_id_for_chain_index(context, 0);
            if (packed_group.parms_id() != level0_parms) {
                switch_to_parms(level0_parms, packed_group, local_evaluator, group_stats);
                ++group_stats.response_level0_switch_count;
            }
            if (cfg.serialize) {
                group_stats.response_bytes += serialized_size(packed_group);
            }
            group_stats.server_serialize_ms += ms_since(serialize_start, Clock::now());
            ++group_stats.response_ciphertexts;
            ++group_stats.packed_response_ciphertexts;
            group_stats.final_chain_index = chain_index(context, packed_group);
            group_stats.server_intermediate_ciphertexts = 1;
            return PackedGroupResult{std::move(packed_group), group_stats, true};
        };

        std::vector<PackedGroupResult> group_results(routing_group_count);
        parallel_for(routing_group_count, effective_thread_count, [&](std::size_t index) {
            group_results[index] = build_group(index);
        });

        if (layer_parallel_mode) {
            const auto packed_group_count = (layers.size() + output_pack_factor - 1) / output_pack_factor;
            response.reserve(packed_group_count);
            seal::Evaluator pack_evaluator(context);
            for (std::size_t output_group = 0; output_group < packed_group_count; ++output_group) {
                const auto group_start = output_group * output_pack_factor;
                bool has_group = false;
                seal::Ciphertext packed_group;
                RunStats pack_stats;
                for (std::size_t offset = 0; offset < output_pack_factor; ++offset) {
                    const auto layer_index = group_start + offset;
                    if (layer_index >= group_results.size()) {
                        continue;
                    }
                    auto& result = group_results[layer_index];
                    if (!result.present) {
                        continue;
                    }
                    merge_server_stats(stats, result.stats);
                    if (!has_group) {
                        packed_group = std::move(result.ciphertext);
                        has_group = true;
                    } else {
                        add_aligned_inplace(packed_group, result.ciphertext, context, pack_evaluator, pack_stats);
                    }
                }
                if (!has_group) {
                    continue;
                }
                const auto serialize_start = Clock::now();
                const auto level0_parms = parms_id_for_chain_index(context, 0);
                if (packed_group.parms_id() != level0_parms) {
                    switch_to_parms(level0_parms, packed_group, pack_evaluator, pack_stats);
                    ++pack_stats.response_level0_switch_count;
                }
                if (cfg.serialize) {
                    pack_stats.response_bytes += serialized_size(packed_group);
                }
                pack_stats.server_serialize_ms += ms_since(serialize_start, Clock::now());
                ++pack_stats.response_ciphertexts;
                ++pack_stats.packed_response_ciphertexts;
                pack_stats.final_chain_index = chain_index(context, packed_group);
                pack_stats.server_intermediate_ciphertexts = 1;
                merge_server_stats(stats, pack_stats);
                stats.response_bytes += pack_stats.response_bytes;
                stats.response_ciphertexts += pack_stats.response_ciphertexts;
                stats.packed_response_ciphertexts += pack_stats.packed_response_ciphertexts;
                stats.response_level0_switch_count += pack_stats.response_level0_switch_count;
                stats.final_chain_index = pack_stats.final_chain_index;
                response.push_back(std::move(packed_group));
            }
            return response;
        }

        response.reserve(routing_group_count);
        for (auto& result : group_results) {
            if (!result.present) {
                continue;
            }
            merge_server_stats(stats, result.stats);
            stats.response_bytes += result.stats.response_bytes;
            stats.response_ciphertexts += result.stats.response_ciphertexts;
            stats.packed_response_ciphertexts += result.stats.packed_response_ciphertexts;
            stats.response_level0_switch_count += result.stats.response_level0_switch_count;
            stats.final_chain_index = result.stats.final_chain_index;
            response.push_back(std::move(result.ciphertext));
        }
        return response;
    }

    struct BatchWorkItem {
        std::size_t group_index = 0;
        std::size_t offset = 0;
        std::size_t batch_start = 0;
        std::size_t target_offset = 0;
    };
    struct BatchAggregateResult {
        seal::Ciphertext aggregate;
        RunStats stats;
        bool present = false;
    };

    std::vector<std::vector<std::size_t>> group_items;
    std::vector<BatchWorkItem> work_items;
    for (std::size_t group_start = 0; group_start < dataset.servers.size(); group_start += layout.server_batch_size * slot_pack_factor) {
        group_items.emplace_back();
        const auto group_index = group_items.size() - 1;
        for (std::size_t offset = 0; offset < slot_pack_factor; ++offset) {
            const auto batch_start = group_start + offset * layout.server_batch_size;
            if (batch_start >= dataset.servers.size()) {
                continue;
            }
            group_items.back().push_back(work_items.size());
            work_items.push_back(BatchWorkItem{
                group_index,
                offset,
                batch_start,
                multiply_compression ? 0 : offset});
        }
    }

    const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
    const bool rotation_parallelism_enabled =
        requested_threads > 1 && cfg.dim >= 4 && work_items.size() < requested_threads;
    const auto effective_thread_count = resolve_effective_thread_count(
        cfg.thread_count,
        work_items.size(),
        cfg.dim,
        rotation_parallelism_enabled);
    stats.thread_count = cfg.thread_count;
    stats.effective_thread_count = effective_thread_count;
    stats.rotation_parallelism_enabled = rotation_parallelism_enabled;

    auto build_batch_aggregate = [&](const BatchWorkItem& item) {
        seal::BatchEncoder local_encoder(context);
        seal::Evaluator local_evaluator(context);
        RunStats local_stats;
        std::vector<std::vector<std::uint64_t>> range_coeffs(range_power_degree(cfg) + 1, std::vector<std::uint64_t>(layout.slot_count, 0));
        const auto high_levels = uses_high_check(cfg) ? high_prefix_levels(cfg) : std::vector<std::size_t>{};
        std::vector<std::vector<std::vector<std::uint64_t>>> high_coeffs_by_level;
        if (uses_high_check(cfg)) {
            high_coeffs_by_level.assign(
                high_levels.size(),
                std::vector<std::vector<std::uint64_t>>(
                    high_power_degree() + 1,
                    std::vector<std::uint64_t>(layout.slot_count, 0)));
        }

        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                const auto server_index = item.batch_start + layout.server_offset(row, replica);
                if (server_index >= dataset.servers.size()) {
                    continue;
                }
                const auto& server = dataset.servers[server_index];
                for (std::size_t j = 0; j < cfg.dim; ++j) {
                    const auto r_coeff = centered_interval_root_polynomial(
                        cpp_int_mod_u64(server.coords[j], plain_modulus),
                        cfg.delta,
                        plain_modulus);
                    std::vector<std::uint64_t> h_coeff;
                    std::vector<std::vector<std::uint64_t>> h_coeffs;
                    if (uses_high_check(cfg)) {
                        h_coeffs.reserve(high_levels.size());
                        for (const auto prefix_level : high_levels) {
                            h_coeffs.push_back(centered_interval_root_polynomial(
                                prefix_mod(server.coords[j], cfg.base_bits, prefix_level, plain_modulus),
                                1,
                                plain_modulus));
                        }
                    }
                    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                        const auto slot = layout.slot(row, replica, i, j, cfg.dim);
                        for (std::size_t d = 0; d < r_coeff.size(); ++d) {
                            range_coeffs[d][slot] = r_coeff[d];
                        }
                        if (uses_high_check(cfg)) {
                            for (std::size_t level_index = 0; level_index < high_levels.size(); ++level_index) {
                                for (std::size_t d = 0; d < h_coeffs[level_index].size(); ++d) {
                                    high_coeffs_by_level[level_index][d][slot] = h_coeffs[level_index][d];
                                }
                            }
                        }
                    }
                }
            }
        }

        seal::Ciphertext range_residual;
        if (strategy == PolyEvalStrategy::PatersonStockmeyer) {
            range_residual = eval_paterson_stockmeyer_poly(
                range_coeffs,
                range_power_table,
                cfg.ps_low_degree,
                cfg,
                query.relin_keys,
                local_encoder,
                context,
                local_evaluator,
                local_stats);
        } else {
            range_residual = eval_plain_poly_on_encrypted_powers(
                range_coeffs,
                range_power_table,
                local_encoder,
                context,
                local_evaluator,
                local_stats);
        }
        if (uses_high_check(cfg)) {
            for (std::size_t level_index = 0; level_index < high_levels.size(); ++level_index) {
                const auto prefix_level = high_levels[level_index];
                auto high_residual = eval_plain_poly_on_encrypted_powers(
                    high_coeffs_by_level[level_index],
                    high_power_tables.at(prefix_level),
                    local_encoder,
                    context,
                    local_evaluator,
                    local_stats);
                add_aligned_inplace(range_residual, high_residual, context, local_evaluator, local_stats);
            }
        }

        seal::Ciphertext aggregate;
        bool has_aggregate = false;
        if (rotation_parallelism_enabled && cfg.dim > 1) {
            std::vector<seal::Ciphertext> terms;
            terms.reserve(cfg.dim);
            std::vector<RunStats> rotation_stats(cfg.dim);
            const auto rotation_threads = std::min(effective_thread_count, cfg.dim);
            for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                terms.emplace_back(range_residual);
            }
            parallel_for(cfg.dim, rotation_threads, [&](std::size_t offset) {
                seal::Evaluator rotation_evaluator(context);
                if (offset != item.target_offset) {
                    rotation_evaluator.rotate_rows_inplace(
                        terms[offset],
                        static_cast<int>(offset) - static_cast<int>(item.target_offset),
                        query.galois_keys);
                    ++rotation_stats[offset].rotation_count;
                }
            });
            for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                merge_server_stats(local_stats, rotation_stats[offset]);
                if (!has_aggregate) {
                    aggregate = std::move(terms[offset]);
                    has_aggregate = true;
                    continue;
                }
                add_aligned_inplace(aggregate, terms[offset], context, local_evaluator, local_stats);
            }
        } else {
            for (std::size_t offset = 0; offset < cfg.dim; ++offset) {
                auto term = range_residual;
                if (offset != item.target_offset) {
                    local_evaluator.rotate_rows_inplace(
                        term,
                        static_cast<int>(offset) - static_cast<int>(item.target_offset),
                        query.galois_keys);
                    ++local_stats.rotation_count;
                }
                if (!has_aggregate) {
                    aggregate = std::move(term);
                    has_aggregate = true;
                    continue;
                }
                add_aligned_inplace(aggregate, term, context, local_evaluator, local_stats);
            }
        }
        if (!has_aggregate) {
            throw std::runtime_error("dimension aggregation produced no ciphertext");
        }
        return BatchAggregateResult{std::move(aggregate), local_stats, true};
    };

    std::vector<BatchAggregateResult> batch_results(work_items.size());
    parallel_for(work_items.size(), effective_thread_count, [&](std::size_t index) {
        batch_results[index] = build_batch_aggregate(work_items[index]);
    });
    for (const auto& result : batch_results) {
        merge_server_stats(stats, result.stats);
    }

    auto add_level0_response = [&](seal::Ciphertext aggregate) {
        const auto level0_parms = parms_id_for_chain_index(context, 0);
        if (aggregate.parms_id() != level0_parms) {
            switch_to_parms(level0_parms, aggregate, evaluator, stats);
            ++stats.response_level0_switch_count;
        }
        if (cfg.serialize) {
            stats.response_bytes += serialized_size(aggregate);
        }
        ++stats.response_ciphertexts;
        ++stats.packed_response_ciphertexts;
        stats.final_chain_index = chain_index(context, aggregate);
        response.push_back(std::move(aggregate));
    };

    auto fill_mask_slots = [&](std::size_t batch_start, std::size_t offset, std::vector<std::uint64_t>& masks, std::vector<bool>* valid) {
        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                const auto server_index = batch_start + layout.server_offset(row, replica);
                if (server_index >= dataset.servers.size()) {
                    continue;
                }
                for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                    const auto slot = layout.slot(row, replica, i, offset, cfg.dim);
                    masks[slot] = deterministic_mask(cfg, plain_modulus, batch_start, offset, row, replica, i);
                    if (valid != nullptr) {
                        (*valid)[slot] = true;
                    }
                }
            }
        }
    };

    auto selector_for_offset = [&](std::size_t batch_start, std::size_t offset) {
        std::vector<std::uint64_t> selector(layout.slot_count, 0);
        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                const auto server_index = batch_start + layout.server_offset(row, replica);
                if (server_index >= dataset.servers.size()) {
                    continue;
                }
                for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                    selector[layout.slot(row, replica, i, offset, cfg.dim)] = 1;
                }
            }
        }
        return selector;
    };

    std::vector<seal::Ciphertext> multiply_inputs;
    std::vector<bool> multiply_valid(layout.slot_count, false);

    for (const auto& item_indices : group_items) {
        bool has_group = false;
        seal::Ciphertext packed_group;
        std::vector<std::uint64_t> masks(layout.slot_count, 0);
        std::vector<bool> group_valid(layout.slot_count, false);

        for (const auto item_index : item_indices) {
            const auto& item = work_items[item_index];
            if (!batch_results[item_index].present) {
                continue;
            }
            auto aggregate = std::move(batch_results[item_index].aggregate);
            if (slot_pack_factor > 1 && multiply_compression) {
                evaluator.multiply_plain_inplace(aggregate, encode_vector(encoder, selector_for_offset(item.batch_start, 0)));
            }
            if (item.offset != 0 && multiply_compression) {
                evaluator.rotate_rows_inplace(aggregate, -static_cast<int>(item.offset), query.galois_keys);
                ++stats.rotation_count;
            }
            if (!multiply_compression && slot_pack_factor > 1) {
                std::vector<std::uint64_t> offset_masks(layout.slot_count, 0);
                fill_mask_slots(item.batch_start, item.offset, offset_masks, nullptr);
                evaluator.multiply_plain_inplace(aggregate, encode_vector(encoder, offset_masks));
            } else {
                fill_mask_slots(item.batch_start, item.offset, masks, &group_valid);
            }
            if (!has_group) {
                packed_group = std::move(aggregate);
                has_group = true;
            } else {
                add_aligned_inplace(packed_group, aggregate, context, evaluator, stats);
            }
        }

        if (!has_group) {
            continue;
        }

        if (multiply_compression) {
            std::vector<std::uint64_t> identity(layout.slot_count, 0);
            for (std::size_t slot = 0; slot < layout.slot_count; ++slot) {
                if (!group_valid[slot]) {
                    identity[slot] = 1;
                } else {
                    multiply_valid[slot] = true;
                }
            }
            evaluator.add_plain_inplace(packed_group, encode_vector(encoder, identity));
            multiply_inputs.push_back(std::move(packed_group));
        } else {
            if (slot_pack_factor == 1) {
                evaluator.multiply_plain_inplace(packed_group, encode_vector(encoder, masks));
            }
            add_level0_response(std::move(packed_group));
        }
    }

    if (multiply_compression && !multiply_inputs.empty()) {
        seal::Ciphertext compressed = std::move(multiply_inputs.front());
        for (std::size_t i = 1; i < multiply_inputs.size(); ++i) {
            const auto target = lowest_parms_id(context, {&compressed, &multiply_inputs[i]});
            switch_to_parms(target, compressed, evaluator, stats);
            switch_to_parms(target, multiply_inputs[i], evaluator, stats);
            evaluator.multiply_inplace(compressed, multiply_inputs[i]);
            ++stats.ct_ct_multiply_count;
            ++stats.response_multiply_count;
            evaluator.relinearize_inplace(compressed, query.relin_keys);
            ++stats.relinearize_count;
            if (cfg.mod_switch_policy == "after_multiply_layer" && chain_index(context, compressed) > 0) {
                evaluator.mod_switch_to_next_inplace(compressed);
                ++stats.mod_switch_count;
            }
        }
        std::vector<std::uint64_t> masks(layout.slot_count, 0);
        for (std::size_t slot = 0; slot < layout.slot_count; ++slot) {
            if (multiply_valid[slot]) {
                masks[slot] = deterministic_mask(cfg, plain_modulus, 0, slot, 0, 0, 0);
            }
        }
        evaluator.multiply_plain_inplace(compressed, encode_vector(encoder, masks));
        add_level0_response(std::move(compressed));
    }

    return response;
}

std::vector<MatchRecord> decrypt_response(
    const Dataset& dataset,
    const std::vector<seal::Ciphertext>& response,
    const BatchLayout& layout,
    seal::BatchEncoder& encoder,
    seal::Decryptor& decryptor,
    RunStats& stats) {
    std::vector<MatchRecord> records;
    records.reserve(dataset.clients.size() * dataset.servers.size());

    for (std::size_t batch = 0; batch < response.size(); ++batch) {
        const int noise_budget = decryptor.invariant_noise_budget(response[batch]);
        if (stats.min_noise_budget < 0 || noise_budget < stats.min_noise_budget) {
            stats.min_noise_budget = noise_budget;
        }
        if (stats.max_noise_budget < 0 || noise_budget > stats.max_noise_budget) {
            stats.max_noise_budget = noise_budget;
        }
        stats.final_noise_budget = noise_budget;

        seal::Plaintext plain;
        decryptor.decrypt(response[batch], plain);
        std::vector<std::uint64_t> slots;
        encoder.decode(plain, slots);
        const auto batch_start = batch * layout.server_batch_size;
        for (std::size_t row = 0; row < 2; ++row) {
            for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                const auto server_index = batch_start + layout.server_offset(row, replica);
                if (server_index >= dataset.servers.size()) {
                    continue;
                }
                for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                    const auto slot = layout.slot(row, replica, i, 0, dataset.clients[i].coords.size());
                    const bool match = slots[slot] == 0;
                    const bool truth = dataset.ground_truth[i][server_index];
                    if (match && truth) {
                        ++stats.true_positive;
                    } else if (match && !truth) {
                        ++stats.false_positive;
                    } else if (!match && truth) {
                        ++stats.false_negative;
                    } else {
                        ++stats.true_negative;
                    }
                    records.push_back(MatchRecord{
                        dataset.clients[i].id,
                        dataset.servers[server_index].id,
                        match,
                        truth});
                }
            }
        }
    }

    return records;
}

std::vector<ClientHitRecord> decrypt_client_hits_response(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const std::vector<seal::Ciphertext>& response,
    const BatchLayout& layout,
    seal::BatchEncoder& encoder,
    seal::Decryptor& decryptor,
    RunStats& stats) {
    std::vector<bool> decrypted_hits(dataset.clients.size(), false);
    std::vector<bool> truth_hits(dataset.clients.size(), false);
    const std::size_t slot_pack_factor = response_slot_pack_factor(cfg);
    const bool multiply_compression =
        cfg.response_multiply_compression == "enabled" ||
        (cfg.response_multiply_compression == "auto" && cfg.poly_modulus_degree >= 16384);

    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        truth_hits[i] = std::any_of(dataset.ground_truth[i].begin(), dataset.ground_truth[i].end(), [](bool value) {
            return value;
        });
    }

    for (std::size_t response_index = 0; response_index < response.size(); ++response_index) {
        const int noise_budget = decryptor.invariant_noise_budget(response[response_index]);
        if (stats.min_noise_budget < 0 || noise_budget < stats.min_noise_budget) {
            stats.min_noise_budget = noise_budget;
        }
        if (stats.max_noise_budget < 0 || noise_budget > stats.max_noise_budget) {
            stats.max_noise_budget = noise_budget;
        }
        stats.final_noise_budget = noise_budget;

        seal::Plaintext plain;
        decryptor.decrypt(response[response_index], plain);
        std::vector<std::uint64_t> slots;
        encoder.decode(plain, slots);

        for (std::size_t offset = 0; offset < slot_pack_factor; ++offset) {
            for (std::size_t row = 0; row < 2; ++row) {
                for (std::size_t replica = 0; replica < layout.replicas_per_row; ++replica) {
                    const auto first_group_server = offset * layout.server_batch_size + layout.server_offset(row, replica);
                    if (!multiply_compression) {
                        const auto server_index = response_index * layout.server_batch_size * slot_pack_factor + first_group_server;
                        if (server_index >= dataset.servers.size()) {
                            continue;
                        }
                    } else if (first_group_server >= dataset.servers.size()) {
                        continue;
                    }
                    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                        const auto slot = layout.slot(row, replica, i, offset, cfg.dim);
                        decrypted_hits[i] = decrypted_hits[i] || slots[slot] == 0;
                    }
                }
            }
        }
    }

    std::vector<ClientHitRecord> records;
    records.reserve(dataset.clients.size());
    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        if (decrypted_hits[i] && truth_hits[i]) {
            ++stats.client_true_positive;
        } else if (decrypted_hits[i] && !truth_hits[i]) {
            ++stats.client_false_positive;
        } else if (!decrypted_hits[i] && truth_hits[i]) {
            ++stats.client_false_negative;
        } else {
            ++stats.client_true_negative;
        }
        records.push_back(ClientHitRecord{dataset.clients[i].id, decrypted_hits[i], truth_hits[i]});
    }
    return records;
}

std::vector<ClientHitRecord> decrypt_routing_client_hits_response(
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const std::vector<seal::Ciphertext>& response,
    const RoutingContext& routing,
    seal::BatchEncoder& encoder,
    seal::Decryptor& decryptor,
    RunStats& stats) {
    std::vector<bool> decrypted_hits(dataset.clients.size(), false);
    std::vector<bool> truth_hits(dataset.clients.size(), false);
    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        truth_hits[i] = std::any_of(dataset.ground_truth[i].begin(), dataset.ground_truth[i].end(), [](bool value) {
            return value;
        });
    }

    const auto routing_pack_factor = cfg.response_slot_packing ? cfg.dim : 1;
    const auto routing_layer_count = stats.routing_response_layers;
    for (std::size_t response_index = 0; response_index < response.size(); ++response_index) {
        const auto& ciphertext = response[response_index];
        const int noise_budget = decryptor.invariant_noise_budget(ciphertext);
        if (stats.min_noise_budget < 0 || noise_budget < stats.min_noise_budget) {
            stats.min_noise_budget = noise_budget;
        }
        if (stats.max_noise_budget < 0 || noise_budget > stats.max_noise_budget) {
            stats.max_noise_budget = noise_budget;
        }
        stats.final_noise_budget = noise_budget;

        seal::Plaintext plain;
        decryptor.decrypt(ciphertext, plain);
        std::vector<std::uint64_t> slots;
        encoder.decode(plain, slots);
        for (std::size_t offset = 0; offset < routing_pack_factor; ++offset) {
            const auto layer_index = response_index * routing_pack_factor + offset;
            if (layer_index >= routing_layer_count) {
                continue;
            }
            for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
                const auto logical_position = routing.client_positions[i];
                for (std::size_t replica = 0; replica < routing.replica_count; ++replica) {
                    const auto position = routing.physical_position(logical_position, replica);
                    const auto slot = routing.slot(position, offset, cfg.dim);
                    decrypted_hits[i] = decrypted_hits[i] || slots[slot] == 0;
                }
            }
        }
    }

    std::vector<ClientHitRecord> records;
    records.reserve(dataset.clients.size());
    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        if (decrypted_hits[i] && truth_hits[i]) {
            ++stats.client_true_positive;
        } else if (decrypted_hits[i] && !truth_hits[i]) {
            ++stats.client_false_positive;
        } else if (!decrypted_hits[i] && truth_hits[i]) {
            ++stats.client_false_negative;
        } else {
            ++stats.client_true_negative;
        }
        records.push_back(ClientHitRecord{dataset.clients[i].id, decrypted_hits[i], truth_hits[i]});
    }
    return records;
}

} // namespace

ProtocolResult run_bfv_fuzzy_psi_single_plain_modulus(const ExperimentConfig& cfg, const Dataset& dataset) {
    validate_config(cfg);
    ExperimentConfig effective_cfg = cfg;

    auto parms = make_params(cfg);
    seal::SEALContext context(parms, true, seal::sec_level_type::tc128);
    if (!context.parameters_set()) {
        throw std::runtime_error("invalid SEAL parameters");
    }
    const auto plain_modulus = context.first_context_data()->parms().plain_modulus().value();
    if (cpp_int(plain_modulus) <= (2 * cpp_int(cfg.delta) + 3)) {
        throw std::runtime_error("actual BFV plain modulus is too small for centered range/high checks");
    }
    std::size_t enum_count = 0;
    effective_cfg.base_bits = resolve_base_bits(
        cfg.base_bits,
        cfg.bitlen,
        cfg.delta,
        plain_modulus,
        cfg.max_limb_enum,
        &enum_count);
    const bool high_safe = true;
    const auto required_power_degree = power_degree(effective_cfg);
    seal::BatchEncoder batch_encoder(context);
    BatchLayout layout;
    RoutingContext routing;
    std::vector<std::vector<RoutingPlacement>> routing_layer_plan;
    RunStats routing_plan_stats;
    if (routing_enabled(effective_cfg)) {
        layout.slot_count = batch_encoder.slot_count();
        layout.row_size = layout.slot_count / 2;
        layout.client_block_size = effective_cfg.client_n * effective_cfg.dim;
        routing = make_routing_context(effective_cfg, dataset, batch_encoder.slot_count());
        routing_layer_plan = routing_layers(effective_cfg, dataset, routing, &routing_plan_stats);
        layout.replicas_per_row = 0;
        layout.server_batch_size = routing_layer_plan.empty()
            ? effective_cfg.server_n
            : (effective_cfg.server_n + routing_layer_plan.size() - 1) / routing_layer_plan.size();
        layout.server_batch_size = std::max<std::size_t>(1, layout.server_batch_size);
    } else {
        layout = make_layout(effective_cfg, batch_encoder.slot_count());
    }
    auto strategy_choice = choose_poly_eval_strategy(effective_cfg, layout);
    if (routing_enabled(effective_cfg)) {
        const auto all_estimate = estimate_power_table_multiply_count(
            effective_cfg.power_basis,
            all_power_degrees(range_power_degree(effective_cfg)),
            strategy_choice.effective_all_powers_max_depth);
        const auto ps_power_estimate = estimate_power_table_multiply_count(
            effective_cfg.power_basis,
            ps_power_degrees(range_power_degree(effective_cfg), effective_cfg.ps_low_degree),
            strategy_choice.effective_ps_power_max_depth);
        strategy_choice.range_eval_batches = routing_layer_plan.size();
        strategy_choice.all_powers_ctct_estimate = all_estimate.multiply_count;
        strategy_choice.ps_ctct_estimate =
            ps_power_estimate.multiply_count +
            strategy_choice.range_eval_batches * strategy_choice.ps_block_ctct_per_batch;
        if (effective_cfg.poly_eval_strategy == "auto") {
            if (all_estimate.feasible && ps_power_estimate.feasible) {
                strategy_choice.strategy = strategy_choice.ps_ctct_estimate < strategy_choice.all_powers_ctct_estimate
                    ? PolyEvalStrategy::PatersonStockmeyer
                    : PolyEvalStrategy::AllPowers;
            } else if (all_estimate.feasible) {
                strategy_choice.strategy = PolyEvalStrategy::AllPowers;
            } else if (ps_power_estimate.feasible) {
                strategy_choice.strategy = PolyEvalStrategy::PatersonStockmeyer;
            } else {
                throw std::runtime_error("power_basis covers neither all-powers nor Paterson-Stockmeyer requirements");
            }
        }
    }
    const auto strategy = strategy_choice.strategy;
    const auto range_power_max_depth = strategy == PolyEvalStrategy::PatersonStockmeyer
        ? strategy_choice.effective_ps_power_max_depth
        : strategy_choice.effective_all_powers_max_depth;
    const auto range_required_degrees = strategy == PolyEvalStrategy::PatersonStockmeyer
        ? ps_power_degrees(range_power_degree(effective_cfg), effective_cfg.ps_low_degree)
        : all_power_degrees(range_power_degree(effective_cfg));
    const auto high_required = uses_high_check(effective_cfg);
    if (high_required && effective_cfg.power_max_depth < 2) {
        throw std::runtime_error("high check requires power_max_depth >= 2 to derive powers 2 and 3 from Enc(h)");
    }
    const auto high_required_degrees = high_required
        ? high_required_power_degrees()
        : std::set<std::uint32_t>{};
    if (!high_required_degrees.empty() &&
        !power_basis_covers_required_degrees(
            effective_cfg.power_basis,
            high_required_degrees,
            effective_cfg.power_max_depth)) {
        throw std::runtime_error("power_basis does not cover required high powers within power_max_depth");
    }

    const auto keygen_start = Clock::now();
    seal::KeyGenerator keygen(context);
    const seal::SecretKey secret_key = keygen.secret_key();
    seal::RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);
    seal::GaloisKeys galois_keys;
    keygen.create_galois_keys(galois_keys);
    std::unique_ptr<seal::Encryptor> encryptor;
    if (effective_cfg.query_encryption_mode == "public") {
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);
        encryptor = std::make_unique<seal::Encryptor>(context, public_key);
    } else {
        encryptor = std::make_unique<seal::Encryptor>(context, secret_key);
    }
    seal::Evaluator evaluator(context);
    seal::Decryptor decryptor(context, secret_key);
    const auto keygen_end = Clock::now();

    RunStats stats;
    stats.base_bits = effective_cfg.base_bits;
    stats.limb_count = limb_count(cfg.bitlen, effective_cfg.base_bits);
    stats.enum_count = enum_count;
    stats.actual_plain_modulus = plain_modulus;
    stats.rns_plain_modulus_bits = 0;
    stats.rns_plain_modulus_count = 1;
    stats.rns_plain_moduli = std::to_string(plain_modulus);
    stats.rns_effective_plain_modulus_bits =
        context.first_context_data()->parms().plain_modulus().bit_count();
    const auto& first_coeff_modulus = context.first_context_data()->parms().coeff_modulus();
    const auto& key_coeff_modulus = context.key_context_data()->parms().coeff_modulus();
    stats.coeff_modulus_bits = join_coeff_modulus_bits(first_coeff_modulus);
    stats.coeff_modulus_total_bits = coeff_modulus_total_bits(first_coeff_modulus);
    stats.coeff_modulus_prime_count = first_coeff_modulus.size();
    stats.key_coeff_modulus_bits = join_coeff_modulus_bits(key_coeff_modulus);
    stats.key_coeff_modulus_total_bits = coeff_modulus_total_bits(key_coeff_modulus);
    stats.key_coeff_modulus_prime_count = key_coeff_modulus.size();
    stats.high_sum_safe = high_safe;
    stats.power_basis = join_power_basis(effective_cfg.power_basis);
    stats.power_max_depth = effective_cfg.power_max_depth;
    stats.all_powers_max_depth = effective_cfg.all_powers_max_depth;
    stats.ps_power_max_depth = effective_cfg.ps_power_max_depth;
    stats.effective_all_powers_max_depth = strategy_choice.effective_all_powers_max_depth;
    stats.effective_ps_power_max_depth = strategy_choice.effective_ps_power_max_depth;
    stats.power_degree = required_power_degree;
    stats.poly_eval_strategy = strategy_name(strategy);
    stats.range_eval_batches = strategy_choice.range_eval_batches;
    stats.auto_all_powers_ctct_estimate = strategy_choice.all_powers_ctct_estimate;
    stats.auto_ps_ctct_estimate = strategy_choice.ps_ctct_estimate;
    stats.ps_block_ctct_per_batch = strategy_choice.ps_block_ctct_per_batch;
    stats.result_granularity = effective_cfg.result_granularity;
    stats.routing_mode = effective_cfg.routing_mode;
    stats.routing_backend = routing_enabled(effective_cfg)
        ? (routing_uses_cuckoo_hash(effective_cfg) ? "cuckoo_hash" : "dense_position_table_debug")
        : "none";
    stats.routing_max_bucket_load_cap = effective_cfg.routing_max_bucket_load_cap;
    stats.routing_max_bucket_load_policy = effective_cfg.routing_max_bucket_load_policy;
    stats.routing_theory_cap_scale = effective_cfg.routing_theory_cap_scale;
    stats.routing_server_parallel_mode = effective_cfg.routing_server_parallel_mode;
    stats.routing_effective_bucket_load_cap = 0;
    stats.routing_cuckoo_bin_count_policy = routing_uses_cuckoo_hash(effective_cfg)
        ? effective_cfg.routing_cuckoo_bin_count_policy
        : "none";
    stats.routing_cuckoo_load_factor = routing_uses_cuckoo_hash(effective_cfg)
        ? effective_cfg.routing_cuckoo_load_factor
        : 0.0;
    stats.routing_hash_count = routing_uses_cuckoo_hash(effective_cfg) ? effective_cfg.routing_hash_count : 0;
    stats.routing_cuckoo_max_relocations = routing_uses_cuckoo_hash(effective_cfg)
        ? effective_cfg.routing_cuckoo_max_relocations
        : 0;
    stats.routing_cuckoo_seed_trials = routing_uses_cuckoo_hash(effective_cfg)
        ? effective_cfg.routing_cuckoo_seed_trials
        : 0;
    stats.server_poly_cache_mode = effective_cfg.server_poly_cache_mode;
    stats.server_poly_cache_max_mb = effective_cfg.server_poly_cache_max_mb;
    stats.server_poly_cache_enabled = false;
    if (routing_enabled(effective_cfg)) {
        stats.routing_category_count = routing_plan_stats.routing_category_count;
        stats.routing_logical_bin_count = routing_plan_stats.routing_logical_bin_count;
        stats.routing_replica_count = routing_plan_stats.routing_replica_count;
        stats.routing_cuckoo_bin_count_policy = routing_plan_stats.routing_cuckoo_bin_count_policy;
        stats.routing_cuckoo_load_factor = routing_plan_stats.routing_cuckoo_load_factor;
        stats.routing_slot_utilization = routing_plan_stats.routing_slot_utilization;
        stats.routing_bucket_width = routing_plan_stats.routing_bucket_width;
        stats.routing_placement_count = routing_plan_stats.routing_placement_count;
        stats.routing_max_bucket_load = routing_plan_stats.routing_max_bucket_load;
        stats.routing_max_bucket_load_cap = routing_plan_stats.routing_max_bucket_load_cap;
        stats.routing_max_bucket_load_policy = routing_plan_stats.routing_max_bucket_load_policy;
        stats.routing_theory_cap_scale = routing_plan_stats.routing_theory_cap_scale;
        stats.routing_effective_bucket_load_cap = routing_plan_stats.routing_effective_bucket_load_cap;
        stats.routing_hash_count = routing_plan_stats.routing_hash_count;
        stats.routing_cuckoo_seed_trial = routing_plan_stats.routing_cuckoo_seed_trial;
        stats.routing_cuckoo_max_relocations = routing_plan_stats.routing_cuckoo_max_relocations;
        stats.routing_cuckoo_seed_trials = routing_plan_stats.routing_cuckoo_seed_trials;
        stats.routing_response_layers = routing_plan_stats.routing_response_layers;
        stats.routing_avg_placements_per_layer = routing_plan_stats.routing_avg_placements_per_layer;
        stats.routing_max_placements_per_layer = routing_plan_stats.routing_max_placements_per_layer;
        stats.routing_layer_task_count = routing_plan_stats.routing_layer_task_count;
        stats.routing_backend = routing_plan_stats.routing_backend;
        stats.routing_server_parallel_mode = effective_cfg.routing_server_parallel_mode;
    }
    stats.rns_component_parallelism = effective_cfg.rns_component_parallelism;
    stats.rns_component_thread_count = effective_cfg.thread_count == 0 ? hardware_threads() : effective_cfg.thread_count;
    stats.query_encryption_mode = effective_cfg.query_encryption_mode;
    stats.seeded_query_serialization = effective_cfg.query_encryption_mode == "symmetric";
    stats.response_slot_pack_factor = routing_enabled(effective_cfg) && effective_cfg.response_slot_packing
        ? effective_cfg.dim
        : response_slot_pack_factor(effective_cfg);
    stats.response_slot_packing = stats.response_slot_pack_factor > 1;
    const bool response_multiply_enabled = effective_cfg.result_granularity == "client_hits" &&
        (effective_cfg.response_multiply_compression == "enabled" ||
         (effective_cfg.response_multiply_compression == "auto" && effective_cfg.poly_modulus_degree >= 16384));
    stats.response_multiply_compression = response_multiply_enabled ? "enabled" : "disabled";
    stats.ps_low_degree = effective_cfg.ps_low_degree;
    if (strategy == PolyEvalStrategy::PatersonStockmeyer) {
        stats.ps_block_count = ps_block_count(range_power_degree(effective_cfg), effective_cfg.ps_low_degree);
        stats.ps_baby_power_count = std::count_if(range_required_degrees.begin(), range_required_degrees.end(), [&](std::uint32_t degree) {
            return degree <= effective_cfg.ps_low_degree;
        });
        stats.ps_giant_power_count = std::count_if(range_required_degrees.begin(), range_required_degrees.end(), [&](std::uint32_t degree) {
            const auto stride = ps_block_stride(effective_cfg.ps_low_degree);
            return degree > effective_cfg.ps_low_degree && degree % stride == 0;
        });
    }
    stats.initial_chain_index = static_cast<int>(context.first_context_data()->chain_index());
    stats.final_chain_index = stats.initial_chain_index;
    stats.batch_slot_count = layout.slot_count;
    stats.batch_row_size = layout.row_size;
    stats.client_block_size = layout.client_block_size;
    stats.replicas_per_row = layout.replicas_per_row;
    stats.server_batch_size = layout.server_batch_size;
    stats.timing.keygen_ms = ms_since(keygen_start, keygen_end);
    stats.setup_ms = stats.timing.keygen_ms;

    const auto query_start = Clock::now();
    auto query = encrypt_query(
        effective_cfg,
        dataset,
        plain_modulus,
        range_required_degrees,
        high_required_degrees,
        layout,
        batch_encoder,
        *encryptor,
        context,
        evaluator,
        relin_keys,
        galois_keys,
        routing_enabled(effective_cfg) ? &routing : nullptr,
        stats);
    const auto query_end = Clock::now();
    stats.query_ciphertexts = query.ciphertext_count;
    stats.query_bytes = query.byte_count +
        (routing_uses_cuckoo_hash(effective_cfg) ? sizeof(std::uint64_t) : 0);
    stats.timing.query_ms = ms_since(query_start, query_end);

    const auto server_start = Clock::now();
    auto response = server_evaluate(
        effective_cfg,
        dataset,
        query,
        plain_modulus,
        layout,
        strategy,
        range_power_max_depth,
        batch_encoder,
        context,
        evaluator,
        routing_enabled(effective_cfg) ? &routing : nullptr,
        routing_enabled(effective_cfg) ? &routing_layer_plan : nullptr,
        stats);
    const auto server_end = Clock::now();
    stats.timing.server_ms = ms_since(server_start, server_end);

    const auto decrypt_start = Clock::now();
    std::vector<MatchRecord> records;
    std::vector<ClientHitRecord> client_hits;
    if (routing_enabled(effective_cfg)) {
        client_hits = decrypt_routing_client_hits_response(
            effective_cfg,
            dataset,
            response,
            routing,
            batch_encoder,
            decryptor,
            stats);
    } else if (effective_cfg.result_granularity == "client_hits") {
        client_hits = decrypt_client_hits_response(
            effective_cfg,
            dataset,
            response,
            layout,
            batch_encoder,
            decryptor,
            stats);
    } else {
        records = decrypt_response(dataset, response, layout, batch_encoder, decryptor, stats);
    }
    const auto decrypt_end = Clock::now();
    stats.timing.decrypt_ms = ms_since(decrypt_start, decrypt_end);
    stats.compute_ms = stats.timing.query_ms + stats.timing.server_ms + stats.timing.decrypt_ms;
    stats.setup_bytes = stats.relin_keys_bytes + stats.galois_keys_bytes;
    stats.timing.total_ms = stats.compute_ms;

    return ProtocolResult{std::move(records), std::move(client_hits), stats};
}

std::string join_plain_moduli(const std::vector<seal::Modulus>& moduli) {
    std::ostringstream out;
    for (std::size_t i = 0; i < moduli.size(); ++i) {
        if (i != 0) {
            out << '|';
        }
        out << moduli[i].value();
    }
    return out.str();
}

std::size_t plain_moduli_total_bits(const std::vector<seal::Modulus>& moduli) {
    std::size_t total = 0;
    for (const auto& modulus : moduli) {
        total += modulus.bit_count();
    }
    return total;
}

void add_rns_component_stats(RunStats& target, const RunStats& source) {
    target.query_ciphertexts += source.query_ciphertexts;
    target.response_ciphertexts += source.response_ciphertexts;
    target.query_bytes += source.query_bytes;
    target.response_bytes += source.response_bytes;
    target.compute_ms += source.compute_ms;
    target.query_transfer_ms += source.query_transfer_ms;
    target.response_transfer_ms += source.response_transfer_ms;
    target.network_ms += source.network_ms;
    target.setup_ms += source.setup_ms;
    target.setup_bytes += source.setup_bytes;
    target.transmitted_power_ciphertexts += source.transmitted_power_ciphertexts;
    target.derived_power_ciphertexts += source.derived_power_ciphertexts;
    target.ct_ct_multiply_count += source.ct_ct_multiply_count;
    target.relinearize_count += source.relinearize_count;
    target.mod_switch_count += source.mod_switch_count;
    target.high_query_ciphertexts += source.high_query_ciphertexts;
    target.high_query_mod_switch_count += source.high_query_mod_switch_count;
    target.response_level0_switch_count += source.response_level0_switch_count;
    target.response_multiply_count += source.response_multiply_count;
    target.ps_block_eval_count += source.ps_block_eval_count;
    target.range_eval_batches += source.range_eval_batches;
    target.server_coeff_ms += source.server_coeff_ms;
    target.server_poly_eval_ms += source.server_poly_eval_ms;
    target.server_rotation_ms += source.server_rotation_ms;
    target.server_mask_ms += source.server_mask_ms;
    target.server_serialize_ms += source.server_serialize_ms;
    target.server_buffer_reset_ms += source.server_buffer_reset_ms;
    target.server_layer_build_ms += source.server_layer_build_ms;
    target.server_intermediate_ciphertexts += source.server_intermediate_ciphertexts;
    target.relin_keys_bytes += source.relin_keys_bytes;
    target.galois_keys_bytes += source.galois_keys_bytes;
    target.packed_query_ciphertexts += source.packed_query_ciphertexts;
    target.packed_response_ciphertexts += source.packed_response_ciphertexts;
    target.rotation_count += source.rotation_count;
    target.timing.keygen_ms += source.timing.keygen_ms;
    target.timing.query_ms += source.timing.query_ms;
    target.timing.server_ms += source.timing.server_ms;
    target.timing.decrypt_ms += source.timing.decrypt_ms;
    target.timing.total_ms += source.timing.total_ms;
    if (source.min_noise_budget >= 0 &&
        (target.min_noise_budget < 0 || source.min_noise_budget < target.min_noise_budget)) {
        target.min_noise_budget = source.min_noise_budget;
    }
    if (source.max_noise_budget >= 0 &&
        (target.max_noise_budget < 0 || source.max_noise_budget > target.max_noise_budget)) {
        target.max_noise_budget = source.max_noise_budget;
    }
    if (source.final_noise_budget >= 0 &&
        (target.final_noise_budget < 0 || source.final_noise_budget < target.final_noise_budget)) {
        target.final_noise_budget = source.final_noise_budget;
    }
}

void reset_correctness_stats(RunStats& stats) {
    stats.true_positive = 0;
    stats.false_positive = 0;
    stats.true_negative = 0;
    stats.false_negative = 0;
    stats.client_true_positive = 0;
    stats.client_false_positive = 0;
    stats.client_true_negative = 0;
    stats.client_false_negative = 0;
}

std::vector<MatchRecord> combine_rns_matches(
    const Dataset& dataset,
    const std::vector<ProtocolResult>& components,
    RunStats& stats) {
    if (components.empty()) {
        return {};
    }
    std::vector<MatchRecord> records = components.front().matches;
    for (std::size_t i = 0; i < records.size(); ++i) {
        bool combined = true;
        for (const auto& component : components) {
            combined = combined && component.matches.at(i).decrypted_match;
        }
        records[i].decrypted_match = combined;
        if (combined && records[i].ground_truth) {
            ++stats.true_positive;
        } else if (combined && !records[i].ground_truth) {
            ++stats.false_positive;
        } else if (!combined && records[i].ground_truth) {
            ++stats.false_negative;
        } else {
            ++stats.true_negative;
        }
    }
    (void)dataset;
    return records;
}

std::vector<ClientHitRecord> combine_rns_client_hits(
    const Dataset& dataset,
    const std::vector<ProtocolResult>& components,
    RunStats& stats) {
    if (components.empty()) {
        return {};
    }
    std::vector<ClientHitRecord> records = components.front().client_hits;
    for (std::size_t i = 0; i < records.size(); ++i) {
        bool combined = true;
        for (const auto& component : components) {
            combined = combined && component.client_hits.at(i).decrypted_hit;
        }
        records[i].decrypted_hit = combined;
        if (combined && records[i].ground_truth_hit) {
            ++stats.client_true_positive;
        } else if (combined && !records[i].ground_truth_hit) {
            ++stats.client_false_positive;
        } else if (!combined && records[i].ground_truth_hit) {
            ++stats.client_false_negative;
        } else {
            ++stats.client_true_negative;
        }
    }
    (void)dataset;
    return records;
}

ProtocolResult run_bfv_fuzzy_psi_rns(const ExperimentConfig& cfg, const Dataset& dataset) {
    const auto component_count = cfg.rns_plain_modulus_bits / cfg.plain_modulus_bits;
    std::vector<int> bit_sizes(component_count, static_cast<int>(cfg.plain_modulus_bits));
    const auto plain_moduli = seal::PlainModulus::Batching(cfg.poly_modulus_degree, bit_sizes);
    if (plain_moduli.size() != component_count) {
        throw std::runtime_error("failed to generate requested RNS plain moduli");
    }
    std::uint64_t min_plain_modulus = plain_moduli.front().value();
    for (const auto& modulus : plain_moduli) {
        min_plain_modulus = std::min<std::uint64_t>(min_plain_modulus, modulus.value());
    }
    std::size_t shared_enum_count = 0;
    const auto shared_base_bits = resolve_base_bits(
        cfg.base_bits,
        cfg.bitlen,
        cfg.delta,
        min_plain_modulus,
        cfg.max_limb_enum,
        &shared_enum_count);

    std::vector<ProtocolResult> components(component_count);
    const bool parallel_components =
        cfg.rns_component_parallelism == "parallel" && component_count > 1;
    const auto requested_threads = cfg.thread_count == 0 ? hardware_threads() : cfg.thread_count;
    const auto component_thread_count = parallel_components
        ? std::max<std::size_t>(1, requested_threads / component_count)
        : requested_threads;
    auto make_component_config = [&](std::size_t index) {
        ExperimentConfig component_cfg = cfg;
        component_cfg.rns_plain_modulus_bits = 0;
        component_cfg.plain_modulus = plain_moduli[index].value();
        component_cfg.base_bits = shared_base_bits;
        if (parallel_components) {
            component_cfg.thread_count = component_thread_count;
        }
        return component_cfg;
    };
    if (parallel_components) {
        std::vector<std::thread> workers;
        std::vector<std::exception_ptr> errors(component_count);
        workers.reserve(component_count);
        for (std::size_t index = 0; index < component_count; ++index) {
            workers.emplace_back([&, index]() {
                try {
                    components[index] = run_bfv_fuzzy_psi_single_plain_modulus(
                        make_component_config(index),
                        dataset);
                } catch (...) {
                    errors[index] = std::current_exception();
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        for (const auto& error : errors) {
            if (error) {
                std::rethrow_exception(error);
            }
        }
    } else {
        for (std::size_t index = 0; index < component_count; ++index) {
            components[index] = run_bfv_fuzzy_psi_single_plain_modulus(
                make_component_config(index),
                dataset);
        }
    }

    RunStats aggregate = components.front().stats;
    const auto first_actual_plain_modulus = aggregate.actual_plain_modulus;
    aggregate.query_ciphertexts = 0;
    aggregate.response_ciphertexts = 0;
    aggregate.query_bytes = 0;
    aggregate.response_bytes = 0;
    aggregate.compute_ms = 0.0;
    aggregate.query_transfer_ms = 0.0;
    aggregate.response_transfer_ms = 0.0;
    aggregate.network_ms = 0.0;
    aggregate.setup_ms = 0.0;
    aggregate.setup_bytes = 0;
    aggregate.transmitted_power_ciphertexts = 0;
    aggregate.derived_power_ciphertexts = 0;
    aggregate.ct_ct_multiply_count = 0;
    aggregate.relinearize_count = 0;
    aggregate.mod_switch_count = 0;
    aggregate.high_query_ciphertexts = 0;
    aggregate.high_query_mod_switch_count = 0;
    aggregate.response_level0_switch_count = 0;
    aggregate.response_multiply_count = 0;
    aggregate.ps_block_eval_count = 0;
    aggregate.range_eval_batches = 0;
    aggregate.server_coeff_ms = 0.0;
    aggregate.server_poly_eval_ms = 0.0;
    aggregate.server_rotation_ms = 0.0;
    aggregate.server_mask_ms = 0.0;
    aggregate.server_serialize_ms = 0.0;
    aggregate.server_buffer_reset_ms = 0.0;
    aggregate.server_layer_build_ms = 0.0;
    aggregate.server_intermediate_ciphertexts = 0;
    aggregate.relin_keys_bytes = 0;
    aggregate.galois_keys_bytes = 0;
    aggregate.packed_query_ciphertexts = 0;
    aggregate.packed_response_ciphertexts = 0;
    aggregate.rotation_count = 0;
    aggregate.timing = TimingBreakdown{};
    aggregate.min_noise_budget = -1;
    aggregate.max_noise_budget = -1;
    aggregate.final_noise_budget = -1;
    reset_correctness_stats(aggregate);
    for (const auto& component : components) {
        add_rns_component_stats(aggregate, component.stats);
    }
    aggregate.actual_plain_modulus = first_actual_plain_modulus;
    aggregate.base_bits = shared_base_bits;
    aggregate.enum_count = shared_enum_count;
    aggregate.limb_count = limb_count(cfg.bitlen, shared_base_bits);
    aggregate.rns_plain_modulus_bits = cfg.rns_plain_modulus_bits;
    aggregate.rns_plain_modulus_count = component_count;
    aggregate.rns_plain_moduli = join_plain_moduli(plain_moduli);
    aggregate.rns_effective_plain_modulus_bits = plain_moduli_total_bits(plain_moduli);
    aggregate.compute_ms = aggregate.timing.query_ms + aggregate.timing.server_ms + aggregate.timing.decrypt_ms;
    aggregate.timing.total_ms = aggregate.compute_ms;
    aggregate.rns_component_parallelism = cfg.rns_component_parallelism;
    aggregate.rns_component_thread_count = component_thread_count;
    if (parallel_components) {
        aggregate.timing.keygen_ms = 0.0;
        aggregate.timing.query_ms = 0.0;
        aggregate.timing.server_ms = 0.0;
        aggregate.timing.decrypt_ms = 0.0;
        for (const auto& component : components) {
            aggregate.timing.keygen_ms = std::max(aggregate.timing.keygen_ms, component.stats.timing.keygen_ms);
            aggregate.timing.query_ms = std::max(aggregate.timing.query_ms, component.stats.timing.query_ms);
            aggregate.timing.server_ms = std::max(aggregate.timing.server_ms, component.stats.timing.server_ms);
            aggregate.timing.decrypt_ms = std::max(aggregate.timing.decrypt_ms, component.stats.timing.decrypt_ms);
        }
        aggregate.setup_ms = aggregate.timing.keygen_ms;
        aggregate.compute_ms = aggregate.timing.query_ms + aggregate.timing.server_ms + aggregate.timing.decrypt_ms;
        aggregate.timing.total_ms = aggregate.compute_ms;
    }

    std::vector<MatchRecord> records;
    std::vector<ClientHitRecord> client_hits;
    if (cfg.result_granularity == "client_hits") {
        client_hits = combine_rns_client_hits(dataset, components, aggregate);
    } else {
        records = combine_rns_matches(dataset, components, aggregate);
    }
    return ProtocolResult{std::move(records), std::move(client_hits), aggregate};
}

ProtocolResult run_bfv_fuzzy_psi(const ExperimentConfig& cfg, const Dataset& dataset) {
    validate_config(cfg);
    if (cfg.rns_plain_modulus_bits == 0) {
        return run_bfv_fuzzy_psi_single_plain_modulus(cfg, dataset);
    }
    return run_bfv_fuzzy_psi_rns(cfg, dataset);
}

} // namespace fpsi
