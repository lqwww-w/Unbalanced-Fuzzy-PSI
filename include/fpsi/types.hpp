#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

namespace fpsi {

using Coord = boost::multiprecision::cpp_int;

struct Point {
    std::size_t id = 0;
    std::vector<Coord> coords;
};

struct MatchRecord {
    std::size_t client_id = 0;
    std::size_t server_id = 0;
    bool decrypted_match = false;
    bool ground_truth = false;
};

struct ClientHitRecord {
    std::size_t client_id = 0;
    bool decrypted_hit = false;
    bool ground_truth_hit = false;
};

struct TimingBreakdown {
    double keygen_ms = 0.0;
    double query_ms = 0.0;
    double server_ms = 0.0;
    double decrypt_ms = 0.0;
    double total_ms = 0.0;
};

struct RunStats {
    std::size_t true_positive = 0;
    std::size_t false_positive = 0;
    std::size_t true_negative = 0;
    std::size_t false_negative = 0;
    std::size_t client_true_positive = 0;
    std::size_t client_false_positive = 0;
    std::size_t client_true_negative = 0;
    std::size_t client_false_negative = 0;
    std::size_t query_ciphertexts = 0;
    std::size_t response_ciphertexts = 0;
    std::size_t query_bytes = 0;
    std::size_t response_bytes = 0;
    double compute_ms = 0.0;
    double query_transfer_ms = 0.0;
    double response_transfer_ms = 0.0;
    double network_ms = 0.0;
    double setup_ms = 0.0;
    std::size_t setup_bytes = 0;
    std::string query_encryption_mode;
    bool seeded_query_serialization = false;
    std::uint32_t base_bits = 0;
    std::size_t limb_count = 0;
    std::size_t enum_count = 0;
    std::uint64_t actual_plain_modulus = 0;
    std::uint32_t rns_plain_modulus_bits = 0;
    std::size_t rns_plain_modulus_count = 1;
    std::string rns_plain_moduli;
    std::size_t rns_effective_plain_modulus_bits = 0;
    std::string coeff_modulus_bits;
    std::size_t coeff_modulus_total_bits = 0;
    std::size_t coeff_modulus_prime_count = 0;
    std::string key_coeff_modulus_bits;
    std::size_t key_coeff_modulus_total_bits = 0;
    std::size_t key_coeff_modulus_prime_count = 0;
    bool high_sum_safe = false;
    std::string power_basis;
    std::uint32_t power_max_depth = 0;
    std::uint32_t all_powers_max_depth = 0;
    std::uint32_t ps_power_max_depth = 0;
    std::uint32_t effective_all_powers_max_depth = 0;
    std::uint32_t effective_ps_power_max_depth = 0;
    std::uint32_t power_degree = 0;
    std::string poly_eval_strategy;
    std::string result_granularity;
    std::string routing_mode = "disabled";
    std::string routing_backend;
    std::size_t routing_category_count = 0;
    std::size_t routing_logical_bin_count = 0;
    std::size_t routing_replica_count = 1;
    double routing_cuckoo_load_factor = 1.48;
    std::string routing_cuckoo_bin_count_policy = "slots";
    double routing_slot_utilization = 0.0;
    std::uint64_t routing_bucket_width = 0;
    std::size_t routing_placement_count = 0;
    std::size_t routing_max_bucket_load = 0;
    std::size_t routing_max_bucket_load_cap = 0;
    std::string routing_max_bucket_load_policy = "actual";
    double routing_theory_cap_scale = 2.0;
    std::size_t routing_effective_bucket_load_cap = 0;
    std::size_t routing_hash_count = 0;
    std::size_t routing_cuckoo_seed_trial = 0;
    std::size_t routing_cuckoo_max_relocations = 0;
    std::size_t routing_cuckoo_seed_trials = 0;
    std::size_t routing_response_layers = 0;
    double routing_avg_placements_per_layer = 0.0;
    std::size_t routing_max_placements_per_layer = 0;
    std::size_t routing_layer_task_count = 0;
    std::size_t routing_effective_worker_count = 0;
    bool routing_rotation_parallelism_enabled = false;
    std::string routing_server_parallel_mode = "group";
    std::uint32_t ps_low_degree = 0;
    std::size_t ps_block_count = 0;
    std::size_t ps_baby_power_count = 0;
    std::size_t ps_giant_power_count = 0;
    std::size_t ps_block_eval_count = 0;
    std::size_t range_eval_batches = 0;
    std::size_t auto_all_powers_ctct_estimate = 0;
    std::size_t auto_ps_ctct_estimate = 0;
    std::size_t ps_block_ctct_per_batch = 0;
    std::size_t transmitted_power_ciphertexts = 0;
    std::size_t derived_power_ciphertexts = 0;
    std::size_t ct_ct_multiply_count = 0;
    std::size_t relinearize_count = 0;
    std::size_t mod_switch_count = 0;
    std::size_t high_query_ciphertexts = 0;
    int initial_chain_index = -1;
    int final_chain_index = -1;
    std::size_t high_query_mod_switch_count = 0;
    int high_query_initial_chain_index = -1;
    int high_query_final_chain_index = -1;
    std::size_t response_level0_switch_count = 0;
    bool response_slot_packing = false;
    std::size_t response_slot_pack_factor = 1;
    std::string response_multiply_compression;
    std::size_t response_multiply_count = 0;
    std::string server_poly_cache_mode = "auto";
    std::size_t server_poly_cache_max_mb = 0;
    bool server_poly_cache_enabled = false;
    double server_coeff_ms = 0.0;
    double server_poly_eval_ms = 0.0;
    double server_rotation_ms = 0.0;
    double server_mask_ms = 0.0;
    double server_serialize_ms = 0.0;
    double server_buffer_reset_ms = 0.0;
    double server_layer_build_ms = 0.0;
    std::size_t server_intermediate_ciphertexts = 0;
    std::size_t thread_count = 0;
    std::size_t effective_thread_count = 1;
    bool rotation_parallelism_enabled = false;
    std::string rns_component_parallelism = "serial";
    std::size_t rns_component_thread_count = 0;
    int min_noise_budget = -1;
    int max_noise_budget = -1;
    int final_noise_budget = -1;
    std::size_t relin_keys_bytes = 0;
    std::size_t galois_keys_bytes = 0;
    std::size_t batch_slot_count = 0;
    std::size_t batch_row_size = 0;
    std::size_t client_block_size = 0;
    std::size_t replicas_per_row = 0;
    std::size_t server_batch_size = 0;
    std::size_t packed_query_ciphertexts = 0;
    std::size_t packed_response_ciphertexts = 0;
    std::size_t rotation_count = 0;
    TimingBreakdown timing;
};

} // namespace fpsi
