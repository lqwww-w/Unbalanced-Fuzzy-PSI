#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fpsi {

struct ExperimentConfig {
    std::string name = "default";
    std::size_t client_n = 8;
    std::size_t server_n = 256;
    std::size_t dim = 2;
    std::uint32_t bitlen = 12;
    std::uint64_t delta = 2;
    std::uint32_t base_bits = 0;
    std::size_t max_limb_enum = 16;
    double hit_rate = 0.5;
    std::uint64_t seed = 7;
    std::size_t poly_modulus_degree = 4096;
    std::vector<int> coeff_modulus_bits;
    std::uint32_t plain_modulus_bits = 20;
    std::uint64_t plain_modulus = 0;
    std::uint32_t rns_plain_modulus_bits = 0;
    std::vector<std::uint32_t> power_basis{1, 5, 8};
    std::uint32_t power_max_depth = 2;
    std::uint32_t all_powers_max_depth = 0;
    std::uint32_t ps_power_max_depth = 0;
    std::string mod_switch_policy = "after_multiply_layer";
    std::string poly_eval_strategy = "auto";
    std::uint32_t ps_low_degree = 26;
    std::string result_granularity = "pairwise";
    std::string routing_mode = "disabled";
    std::size_t routing_hash_count = 3;
    std::string routing_cuckoo_bin_count_policy = "slots";
    double routing_cuckoo_load_factor = 1.48;
    std::size_t routing_cuckoo_max_relocations = 500;
    std::size_t routing_cuckoo_seed_trials = 32;
    std::size_t routing_max_bucket_load_cap = 0;
    std::string routing_max_bucket_load_policy = "actual";
    double routing_theory_cap_scale = 2.0;
    std::string routing_server_parallel_mode = "group";
    bool response_slot_packing = true;
    std::string response_multiply_compression = "auto";
    std::string query_encryption_mode = "symmetric";
    std::string server_poly_cache_mode = "auto";
    std::size_t server_poly_cache_max_mb = 8192;
    std::size_t thread_count = 0;
    std::string rns_component_parallelism = "serial";
    std::string rns_component_thread_split = "even";
    std::vector<double> network_bandwidth_mbps;
    double network_rtt_ms = 0.02;
    std::size_t repetitions = 1;
    bool serialize = true;
    std::string output_dir = "out";
};

std::vector<ExperimentConfig> load_config_file(const std::string& path);
void validate_config(const ExperimentConfig& cfg);

} // namespace fpsi
