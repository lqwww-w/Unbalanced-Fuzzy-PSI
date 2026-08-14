#include "fpsi/csv.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace fpsi {

void ensure_directory(const std::string& path) {
    std::filesystem::create_directories(path);
}

void write_matches_csv(const std::string& path, const std::vector<MatchRecord>& records) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to write " + path);
    }
    out << "client_id,server_id,decrypted_match,ground_truth\n";
    for (const auto& r : records) {
        out << r.client_id << ',' << r.server_id << ','
            << (r.decrypted_match ? 1 : 0) << ','
            << (r.ground_truth ? 1 : 0) << '\n';
    }
}

void write_client_hits_csv(const std::string& path, const std::vector<ClientHitRecord>& records) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to write " + path);
    }
    out << "client_id,decrypted_hit,ground_truth_hit\n";
    for (const auto& r : records) {
        out << r.client_id << ','
            << (r.decrypted_hit ? 1 : 0) << ','
            << (r.ground_truth_hit ? 1 : 0) << '\n';
    }
}

void write_ground_truth_csv(const std::string& path, const Dataset& dataset) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to write " + path);
    }
    out << "client_id,server_id,ground_truth\n";
    for (std::size_t i = 0; i < dataset.clients.size(); ++i) {
        for (std::size_t k = 0; k < dataset.servers.size(); ++k) {
            if (dataset.ground_truth[i][k]) {
                out << dataset.clients[i].id << ',' << dataset.servers[k].id << ",1\n";
            }
        }
    }
}

void write_summary_csv(
    const std::string& path,
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const RunStats& stats) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to write " + path);
    }
    const double precision_den = static_cast<double>(stats.true_positive + stats.false_positive);
    const double recall_den = static_cast<double>(stats.true_positive + stats.false_negative);
    const double precision = precision_den == 0.0 ? 1.0 : static_cast<double>(stats.true_positive) / precision_den;
    const double recall = recall_den == 0.0 ? 1.0 : static_cast<double>(stats.true_positive) / recall_den;

    out << "name,client_n,server_n,dim,bitlen,delta,hit_rate,injected_hits,"
           "base_bits,limb_count,max_limb_enum,enum_count,high_sum_safe,"
           "power_basis,power_max_depth,all_powers_max_depth,ps_power_max_depth,"
           "effective_all_powers_max_depth,effective_ps_power_max_depth,power_degree,"
           "poly_eval_strategy,result_granularity,routing_mode,routing_backend,routing_category_count,routing_bucket_width,"
           "routing_logical_bin_count,routing_replica_count,routing_cuckoo_bin_count_policy,"
           "routing_cuckoo_load_factor,routing_slot_utilization,"
           "routing_placement_count,routing_max_bucket_load,routing_max_bucket_load_cap,"
           "routing_max_bucket_load_policy,routing_theory_cap_scale,routing_effective_bucket_load_cap,"
           "routing_response_layers,"
           "routing_avg_placements_per_layer,routing_max_placements_per_layer,"
           "routing_layer_task_count,routing_effective_worker_count,routing_rotation_parallelism_enabled,"
           "routing_server_parallel_mode,"
           "routing_hash_count,routing_cuckoo_seed_trial,routing_cuckoo_max_relocations,routing_cuckoo_seed_trials,"
           "ps_low_degree,ps_block_count,ps_baby_power_count,"
           "ps_giant_power_count,ps_block_eval_count,range_eval_batches,"
           "auto_all_powers_ctct_estimate,auto_ps_ctct_estimate,ps_block_ctct_per_batch,"
           "transmitted_power_ciphertexts,derived_power_ciphertexts,"
           "ct_ct_multiply_count,relinearize_count,mod_switch_count,high_query_ciphertexts,"
           "initial_chain_index,final_chain_index,high_query_mod_switch_count,"
           "high_query_initial_chain_index,high_query_final_chain_index,"
           "response_level0_switch_count,min_noise_budget,max_noise_budget,final_noise_budget,"
           "response_slot_packing,response_slot_pack_factor,response_multiply_compression,response_multiply_count,"
           "server_poly_cache_mode,server_poly_cache_max_mb,server_poly_cache_enabled,"
           "server_coeff_ms,server_poly_eval_ms,server_rotation_ms,server_mask_ms,server_serialize_ms,"
           "server_buffer_reset_ms,server_layer_build_ms,server_intermediate_ciphertexts,"
           "thread_count,effective_thread_count,rotation_parallelism_enabled,"
           "rns_component_parallelism,rns_component_thread_count,"
           "relin_keys_bytes,galois_keys_bytes,"
           "batch_slot_count,batch_row_size,client_block_size,replicas_per_row,server_batch_size,"
           "packed_query_ciphertexts,packed_response_ciphertexts,rotation_count,"
           "poly_modulus_degree,plain_modulus_bits,plain_modulus,"
           "rns_plain_modulus_bits,rns_plain_modulus_count,rns_plain_moduli,rns_effective_plain_modulus_bits,"
           "coeff_modulus_bits,coeff_modulus_total_bits,coeff_modulus_prime_count,"
           "key_coeff_modulus_bits,key_coeff_modulus_total_bits,key_coeff_modulus_prime_count,"
           "tp,fp,tn,fn,client_tp,client_fp,client_tn,client_fn,precision,recall,"
           "query_encryption_mode,seeded_query_serialization,"
           "query_ciphertexts,response_ciphertexts,query_bytes,response_bytes,"
           "network_bandwidth_mbps,network_rtt_ms,query_transfer_ms,response_transfer_ms,"
           "network_ms,compute_ms,setup_ms,setup_bytes,"
           "keygen_ms,query_ms,server_ms,decrypt_ms,total_ms\n";

    std::vector<double> bandwidths = cfg.network_bandwidth_mbps;
    if (bandwidths.empty()) {
        bandwidths.push_back(0.0);
    }

    for (const auto bandwidth_mbps : bandwidths) {
        const double rtt_ms = bandwidth_mbps > 0.0 ? cfg.network_rtt_ms : 0.0;
        const double query_transfer_ms = bandwidth_mbps > 0.0
            ? static_cast<double>(stats.query_bytes) * 8.0 / (bandwidth_mbps * 1000000.0) * 1000.0
            : 0.0;
        const double response_transfer_ms = bandwidth_mbps > 0.0
            ? static_cast<double>(stats.response_bytes) * 8.0 / (bandwidth_mbps * 1000000.0) * 1000.0
            : 0.0;
        const double network_ms = query_transfer_ms + response_transfer_ms + rtt_ms;
        const double compute_ms = stats.compute_ms;
        const double total_ms = compute_ms + network_ms;

        out << cfg.name << ',' << cfg.client_n << ',' << cfg.server_n << ',' << cfg.dim << ','
            << cfg.bitlen << ',' << cfg.delta << ',' << cfg.hit_rate << ','
            << dataset.injected_hits << ',' << stats.base_bits << ','
            << stats.limb_count << ',' << cfg.max_limb_enum << ','
            << stats.enum_count << ',' << (stats.high_sum_safe ? 1 : 0) << ','
            << stats.power_basis << ',' << stats.power_max_depth << ','
            << stats.all_powers_max_depth << ',' << stats.ps_power_max_depth << ','
            << stats.effective_all_powers_max_depth << ',' << stats.effective_ps_power_max_depth << ','
            << stats.power_degree << ',' << stats.poly_eval_strategy << ','
            << stats.result_granularity << ',' << stats.routing_mode << ',' << stats.routing_backend << ','
            << stats.routing_category_count << ',' << stats.routing_bucket_width << ','
            << stats.routing_logical_bin_count << ',' << stats.routing_replica_count << ','
            << stats.routing_cuckoo_bin_count_policy << ','
            << std::setprecision(8) << stats.routing_cuckoo_load_factor << ','
            << stats.routing_slot_utilization << ','
            << stats.routing_placement_count << ',' << stats.routing_max_bucket_load << ','
            << stats.routing_max_bucket_load_cap << ',' << stats.routing_max_bucket_load_policy << ','
            << std::setprecision(8) << stats.routing_theory_cap_scale << ','
            << stats.routing_effective_bucket_load_cap << ',' << stats.routing_response_layers << ','
            << std::setprecision(8) << stats.routing_avg_placements_per_layer << ','
            << stats.routing_max_placements_per_layer << ','
            << stats.routing_layer_task_count << ',' << stats.routing_effective_worker_count << ','
            << (stats.routing_rotation_parallelism_enabled ? 1 : 0) << ','
            << stats.routing_server_parallel_mode << ','
            << stats.routing_hash_count << ',' << stats.routing_cuckoo_seed_trial << ','
            << stats.routing_cuckoo_max_relocations << ',' << stats.routing_cuckoo_seed_trials << ','
            << stats.ps_low_degree << ',' << stats.ps_block_count << ','
            << stats.ps_baby_power_count << ',' << stats.ps_giant_power_count << ','
            << stats.ps_block_eval_count << ',' << stats.range_eval_batches << ','
            << stats.auto_all_powers_ctct_estimate << ',' << stats.auto_ps_ctct_estimate << ','
            << stats.ps_block_ctct_per_batch << ',' << stats.transmitted_power_ciphertexts << ','
            << stats.derived_power_ciphertexts << ',' << stats.ct_ct_multiply_count << ','
            << stats.relinearize_count << ',' << stats.mod_switch_count << ','
            << stats.high_query_ciphertexts << ','
            << stats.initial_chain_index << ',' << stats.final_chain_index << ','
            << stats.high_query_mod_switch_count << ',' << stats.high_query_initial_chain_index << ','
            << stats.high_query_final_chain_index << ',' << stats.response_level0_switch_count << ','
            << stats.min_noise_budget << ',' << stats.max_noise_budget << ','
            << stats.final_noise_budget << ',' << (stats.response_slot_packing ? 1 : 0) << ','
            << stats.response_slot_pack_factor << ',' << stats.response_multiply_compression << ','
            << stats.response_multiply_count << ',' << stats.server_poly_cache_mode << ','
            << stats.server_poly_cache_max_mb << ',' << (stats.server_poly_cache_enabled ? 1 : 0) << ','
            << std::setprecision(8) << stats.server_coeff_ms << ',' << stats.server_poly_eval_ms << ','
            << stats.server_rotation_ms << ',' << stats.server_mask_ms << ',' << stats.server_serialize_ms << ','
            << stats.server_buffer_reset_ms << ',' << stats.server_layer_build_ms << ','
            << stats.server_intermediate_ciphertexts << ','
            << stats.thread_count << ','
            << stats.effective_thread_count << ',' << (stats.rotation_parallelism_enabled ? 1 : 0) << ','
            << stats.rns_component_parallelism << ',' << stats.rns_component_thread_count << ','
            << stats.relin_keys_bytes << ',' << stats.galois_keys_bytes << ','
            << stats.batch_slot_count << ',' << stats.batch_row_size << ','
            << stats.client_block_size << ',' << stats.replicas_per_row << ','
            << stats.server_batch_size << ',' << stats.packed_query_ciphertexts << ','
            << stats.packed_response_ciphertexts << ',' << stats.rotation_count << ','
            << cfg.poly_modulus_degree << ','
            << cfg.plain_modulus_bits << ',' << stats.actual_plain_modulus << ','
            << stats.rns_plain_modulus_bits << ',' << stats.rns_plain_modulus_count << ','
            << stats.rns_plain_moduli << ',' << stats.rns_effective_plain_modulus_bits << ','
            << stats.coeff_modulus_bits << ',' << stats.coeff_modulus_total_bits << ','
            << stats.coeff_modulus_prime_count << ',' << stats.key_coeff_modulus_bits << ','
            << stats.key_coeff_modulus_total_bits << ',' << stats.key_coeff_modulus_prime_count << ','
            << stats.true_positive << ',' << stats.false_positive << ','
            << stats.true_negative << ',' << stats.false_negative << ','
            << stats.client_true_positive << ',' << stats.client_false_positive << ','
            << stats.client_true_negative << ',' << stats.client_false_negative << ','
            << std::setprecision(8) << precision << ',' << recall << ','
            << stats.query_encryption_mode << ',' << (stats.seeded_query_serialization ? 1 : 0) << ','
            << stats.query_ciphertexts << ',' << stats.response_ciphertexts << ','
            << stats.query_bytes << ',' << stats.response_bytes << ','
            << std::setprecision(8) << bandwidth_mbps << ',' << rtt_ms << ','
            << query_transfer_ms << ',' << response_transfer_ms << ','
            << network_ms << ',' << compute_ms << ',' << stats.setup_ms << ',' << stats.setup_bytes << ','
            << stats.timing.keygen_ms << ',' << stats.timing.query_ms << ','
            << stats.timing.server_ms << ',' << stats.timing.decrypt_ms << ','
            << total_ms << '\n';
    }
}

} // namespace fpsi
