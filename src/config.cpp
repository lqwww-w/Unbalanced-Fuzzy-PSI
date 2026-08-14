#include "fpsi/config.hpp"

#include "fpsi/plain_poly.hpp"

#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fpsi {

namespace {

std::string read_all(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open config file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string unquote(std::string value) {
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        return value.substr(1, value.size() - 2);
    }
    return value;
}

bool find_value(const std::string& object, const std::string& key, std::string& out) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*(\"[^\"]*\"|true|false|-?[0-9]+(?:\\.[0-9]+)?)");
    std::smatch match;
    if (std::regex_search(object, match, pattern)) {
        out = match[1].str();
        return true;
    }
    return false;
}

template <typename T>
void read_unsigned(const std::string& object, const std::string& key, T& target) {
    std::string value;
    if (find_value(object, key, value)) {
        const auto parsed = std::stoull(value);
        target = static_cast<T>(parsed);
    }
}

void read_double(const std::string& object, const std::string& key, double& target) {
    std::string value;
    if (find_value(object, key, value)) {
        target = std::stod(value);
    }
}

void read_bool(const std::string& object, const std::string& key, bool& target) {
    std::string value;
    if (find_value(object, key, value)) {
        target = value == "true";
    }
}

void read_string(const std::string& object, const std::string& key, std::string& target) {
    std::string value;
    if (find_value(object, key, value)) {
        target = unquote(value);
    }
}

void read_uint_array(const std::string& object, const std::string& key, std::vector<std::uint32_t>& target) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
    std::smatch match;
    if (!std::regex_search(object, match, pattern)) {
        return;
    }

    std::vector<std::uint32_t> values;
    std::stringstream ss(match[1].str());
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::regex number_pattern("\\s*([0-9]+)\\s*");
        std::smatch number_match;
        if (!std::regex_match(item, number_match, number_pattern)) {
            throw std::invalid_argument("invalid unsigned integer in " + key);
        }
        values.push_back(static_cast<std::uint32_t>(std::stoul(number_match[1].str())));
    }
    target = std::move(values);
}

void read_double_array(const std::string& object, const std::string& key, std::vector<double>& target) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
    std::smatch match;
    if (!std::regex_search(object, match, pattern)) {
        return;
    }

    std::vector<double> values;
    const auto body = match[1].str();
    if (std::regex_match(body, std::regex("\\s*"))) {
        target = std::move(values);
        return;
    }
    std::stringstream ss(body);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::regex number_pattern("\\s*(-?[0-9]+(?:\\.[0-9]+)?)\\s*");
        std::smatch number_match;
        if (!std::regex_match(item, number_match, number_pattern)) {
            throw std::invalid_argument("invalid floating point number in " + key);
        }
        values.push_back(std::stod(number_match[1].str()));
    }
    target = std::move(values);
}

void read_int_array(const std::string& object, const std::string& key, std::vector<int>& target) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
    std::smatch match;
    if (!std::regex_search(object, match, pattern)) {
        return;
    }

    std::vector<int> values;
    std::stringstream ss(match[1].str());
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::regex number_pattern("\\s*([0-9]+)\\s*");
        std::smatch number_match;
        if (!std::regex_match(item, number_match, number_pattern)) {
            throw std::invalid_argument("invalid integer in " + key);
        }
        values.push_back(std::stoi(number_match[1].str()));
    }
    target = std::move(values);
}

ExperimentConfig parse_experiment_object(const std::string& object) {
    ExperimentConfig cfg;
    read_string(object, "name", cfg.name);
    read_unsigned(object, "client_n", cfg.client_n);
    read_unsigned(object, "server_n", cfg.server_n);
    read_unsigned(object, "dim", cfg.dim);
    read_unsigned(object, "bitlen", cfg.bitlen);
    read_unsigned(object, "delta", cfg.delta);
    read_unsigned(object, "base_bits", cfg.base_bits);
    read_unsigned(object, "max_limb_enum", cfg.max_limb_enum);
    read_double(object, "hit_rate", cfg.hit_rate);
    read_unsigned(object, "seed", cfg.seed);
    read_unsigned(object, "poly_modulus_degree", cfg.poly_modulus_degree);
    read_int_array(object, "coeff_modulus_bits", cfg.coeff_modulus_bits);
    read_unsigned(object, "plain_modulus_bits", cfg.plain_modulus_bits);
    read_unsigned(object, "plain_modulus", cfg.plain_modulus);
    read_uint_array(object, "power_basis", cfg.power_basis);
    read_unsigned(object, "power_max_depth", cfg.power_max_depth);
    read_unsigned(object, "all_powers_max_depth", cfg.all_powers_max_depth);
    read_unsigned(object, "ps_power_max_depth", cfg.ps_power_max_depth);
    read_string(object, "mod_switch_policy", cfg.mod_switch_policy);
    read_string(object, "poly_eval_strategy", cfg.poly_eval_strategy);
    read_unsigned(object, "ps_low_degree", cfg.ps_low_degree);
    read_string(object, "result_granularity", cfg.result_granularity);
    read_string(object, "routing_mode", cfg.routing_mode);
    read_unsigned(object, "routing_hash_count", cfg.routing_hash_count);
    read_string(object, "routing_cuckoo_bin_count_policy", cfg.routing_cuckoo_bin_count_policy);
    read_double(object, "routing_cuckoo_load_factor", cfg.routing_cuckoo_load_factor);
    read_unsigned(object, "routing_cuckoo_max_relocations", cfg.routing_cuckoo_max_relocations);
    read_unsigned(object, "routing_cuckoo_seed_trials", cfg.routing_cuckoo_seed_trials);
    read_unsigned(object, "routing_max_bucket_load_cap", cfg.routing_max_bucket_load_cap);
    read_string(object, "routing_max_bucket_load_policy", cfg.routing_max_bucket_load_policy);
    read_double(object, "routing_theory_cap_scale", cfg.routing_theory_cap_scale);
    read_string(object, "routing_server_parallel_mode", cfg.routing_server_parallel_mode);
    read_bool(object, "response_slot_packing", cfg.response_slot_packing);
    read_string(object, "response_multiply_compression", cfg.response_multiply_compression);
    read_string(object, "query_encryption_mode", cfg.query_encryption_mode);
    read_string(object, "server_poly_cache_mode", cfg.server_poly_cache_mode);
    read_unsigned(object, "server_poly_cache_max_mb", cfg.server_poly_cache_max_mb);
    read_unsigned(object, "thread_count", cfg.thread_count);
    read_double_array(object, "network_bandwidth_mbps", cfg.network_bandwidth_mbps);
    read_double(object, "network_rtt_ms", cfg.network_rtt_ms);
    read_unsigned(object, "repetitions", cfg.repetitions);
    read_bool(object, "serialize", cfg.serialize);
    read_string(object, "output_dir", cfg.output_dir);
    validate_config(cfg);
    return cfg;
}

std::vector<std::string> experiment_objects(const std::string& json) {
    const auto experiments_pos = json.find("\"experiments\"");
    if (experiments_pos == std::string::npos) {
        return {json};
    }

    const auto array_start = json.find('[', experiments_pos);
    if (array_start == std::string::npos) {
        throw std::runtime_error("config has experiments key but no array");
    }

    std::vector<std::string> objects;
    int depth = 0;
    std::size_t object_start = std::string::npos;
    for (std::size_t i = array_start; i < json.size(); ++i) {
        if (json[i] == '{') {
            if (depth == 0) {
                object_start = i;
            }
            ++depth;
        } else if (json[i] == '}') {
            --depth;
            if (depth == 0 && object_start != std::string::npos) {
                objects.push_back(json.substr(object_start, i - object_start + 1));
                object_start = std::string::npos;
            }
        } else if (json[i] == ']' && depth == 0) {
            break;
        }
    }
    if (objects.empty()) {
        throw std::runtime_error("experiments array is empty");
    }
    return objects;
}

} // namespace

std::vector<ExperimentConfig> load_config_file(const std::string& path) {
    const auto json = read_all(path);
    std::vector<ExperimentConfig> configs;
    for (const auto& object : experiment_objects(json)) {
        configs.push_back(parse_experiment_object(object));
    }
    return configs;
}

void validate_config(const ExperimentConfig& cfg) {
    if (cfg.client_n == 0 || cfg.server_n == 0) {
        throw std::invalid_argument("client_n and server_n must be positive");
    }
    if (cfg.dim == 0) {
        throw std::invalid_argument("dim must be positive");
    }
    if (cfg.bitlen == 0) {
        throw std::invalid_argument("bitlen must be positive");
    }
    if (cfg.base_bits >= 63) {
        throw std::invalid_argument("base_bits must be 0 for auto-select or in [1, 62]");
    }
    if (cfg.max_limb_enum == 0) {
        throw std::invalid_argument("max_limb_enum must be positive");
    }
    if (cfg.hit_rate < 0.0 || cfg.hit_rate > 1.0 || std::isnan(cfg.hit_rate)) {
        throw std::invalid_argument("hit_rate must be in [0, 1]");
    }
    if (cfg.repetitions == 0) {
        throw std::invalid_argument("repetitions must be positive");
    }
    for (const auto bits : cfg.coeff_modulus_bits) {
        if (bits <= 0) {
            throw std::invalid_argument("coeff_modulus_bits entries must be positive");
        }
    }
    if (cfg.power_basis.empty()) {
        throw std::invalid_argument("power_basis must not be empty");
    }
    std::unordered_set<std::uint32_t> basis_seen;
    bool has_one = false;
    for (const auto degree : cfg.power_basis) {
        if (degree == 0) {
            throw std::invalid_argument("power_basis entries must be positive");
        }
        has_one = has_one || degree == 1;
        if (!basis_seen.insert(degree).second) {
            throw std::invalid_argument("power_basis entries must be unique");
        }
    }
    if (!has_one) {
        throw std::invalid_argument("power_basis must include degree 1");
    }
    if (cfg.power_max_depth == 0) {
        throw std::invalid_argument("power_max_depth must be positive");
    }
    if (cfg.mod_switch_policy != "after_multiply_layer" && cfg.mod_switch_policy != "none") {
        throw std::invalid_argument("mod_switch_policy must be after_multiply_layer or none");
    }
    if (cfg.poly_eval_strategy != "auto" &&
        cfg.poly_eval_strategy != "all_powers" &&
        cfg.poly_eval_strategy != "paterson_stockmeyer") {
        throw std::invalid_argument("poly_eval_strategy must be auto, all_powers, or paterson_stockmeyer");
    }
    if (cfg.ps_low_degree <= 1) {
        throw std::invalid_argument("ps_low_degree must be greater than 1");
    }
    if (cfg.result_granularity != "pairwise" && cfg.result_granularity != "client_hits") {
        throw std::invalid_argument("result_granularity must be pairwise or client_hits");
    }
    if (cfg.routing_mode != "disabled" &&
        cfg.routing_mode != "bucket_position_table" &&
        cfg.routing_mode != "cuckoo_hash") {
        throw std::invalid_argument("routing_mode must be disabled, bucket_position_table, or cuckoo_hash");
    }
    if (cfg.routing_mode != "disabled" && cfg.result_granularity != "client_hits") {
        throw std::invalid_argument("routing currently requires client_hits result granularity");
    }
    if (cfg.routing_mode != "disabled" && cfg.delta == 0) {
        throw std::invalid_argument("routing requires delta > 0");
    }
    if (cfg.routing_mode == "cuckoo_hash") {
        if (cfg.routing_hash_count == 0) {
            throw std::invalid_argument("routing_hash_count must be positive for cuckoo_hash");
        }
        if (cfg.routing_cuckoo_bin_count_policy != "slots" &&
            cfg.routing_cuckoo_bin_count_policy != "load_factor") {
            throw std::invalid_argument("routing_cuckoo_bin_count_policy must be slots or load_factor");
        }
        if (cfg.routing_cuckoo_load_factor <= 1.0 || std::isnan(cfg.routing_cuckoo_load_factor)) {
            throw std::invalid_argument("routing_cuckoo_load_factor must be greater than 1.0 for cuckoo_hash");
        }
        if (cfg.routing_cuckoo_max_relocations == 0) {
            throw std::invalid_argument("routing_cuckoo_max_relocations must be positive for cuckoo_hash");
        }
        if (cfg.routing_cuckoo_seed_trials == 0) {
            throw std::invalid_argument("routing_cuckoo_seed_trials must be positive for cuckoo_hash");
        }
    }
    if (cfg.routing_max_bucket_load_policy != "actual" &&
        cfg.routing_max_bucket_load_policy != "cap" &&
        cfg.routing_max_bucket_load_policy != "theory") {
        throw std::invalid_argument("routing_max_bucket_load_policy must be actual, cap, or theory");
    }
    if (cfg.routing_max_bucket_load_policy == "cap" && cfg.routing_max_bucket_load_cap == 0) {
        throw std::invalid_argument("routing_max_bucket_load_cap must be positive when routing_max_bucket_load_policy is cap");
    }
    if (cfg.routing_max_bucket_load_policy == "theory" &&
        (cfg.routing_theory_cap_scale <= 0.0 || std::isnan(cfg.routing_theory_cap_scale))) {
        throw std::invalid_argument("routing_theory_cap_scale must be positive when routing_max_bucket_load_policy is theory");
    }
    if (cfg.routing_server_parallel_mode != "group" && cfg.routing_server_parallel_mode != "layer") {
        throw std::invalid_argument("routing_server_parallel_mode must be group or layer");
    }
    if (cfg.response_multiply_compression != "auto" &&
        cfg.response_multiply_compression != "enabled" &&
        cfg.response_multiply_compression != "disabled") {
        throw std::invalid_argument("response_multiply_compression must be auto, enabled, or disabled");
    }
    if (cfg.query_encryption_mode != "symmetric" && cfg.query_encryption_mode != "public") {
        throw std::invalid_argument("query_encryption_mode must be symmetric or public");
    }
    if (cfg.server_poly_cache_mode != "off" &&
        cfg.server_poly_cache_mode != "auto" &&
        cfg.server_poly_cache_mode != "force") {
        throw std::invalid_argument("server_poly_cache_mode must be off, auto, or force");
    }
    for (const auto bandwidth : cfg.network_bandwidth_mbps) {
        if (bandwidth <= 0.0 || std::isnan(bandwidth)) {
            throw std::invalid_argument("network_bandwidth_mbps entries must be positive");
        }
    }
    if (cfg.network_rtt_ms < 0.0 || std::isnan(cfg.network_rtt_ms)) {
        throw std::invalid_argument("network_rtt_ms must be non-negative");
    }
    if (cfg.base_bits != 0 && cpp_int(cfg.delta) >= base_value(cfg.base_bits)) {
        throw std::invalid_argument("delta must be smaller than B=2^base_bits");
    }
    if (cfg.base_bits != 0 && limb_count(cfg.bitlen, cfg.base_bits) > cfg.max_limb_enum) {
        throw std::invalid_argument("limb_count exceeds max_limb_enum");
    }
}

} // namespace fpsi



