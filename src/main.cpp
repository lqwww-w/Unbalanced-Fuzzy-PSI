#include "fpsi/config.hpp"
#include "fpsi/csv.hpp"
#include "fpsi/dataset.hpp"
#include "fpsi/protocol.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

std::string rep_dir(const fpsi::ExperimentConfig& cfg, std::size_t rep) {
    std::filesystem::path path(cfg.output_dir);
    path /= cfg.name + "_rep" + std::to_string(rep);
    return path.string();
}

double simulated_total_ms(const fpsi::ExperimentConfig& cfg, const fpsi::RunStats& stats, double bandwidth_mbps) {
    if (bandwidth_mbps <= 0.0) {
        return stats.compute_ms;
    }
    const double query_transfer_ms = static_cast<double>(stats.query_bytes) * 8.0 / (bandwidth_mbps * 1000000.0) * 1000.0;
    const double response_transfer_ms = static_cast<double>(stats.response_bytes) * 8.0 / (bandwidth_mbps * 1000000.0) * 1000.0;
    return stats.compute_ms + query_transfer_ms + response_transfer_ms + cfg.network_rtt_ms;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: fpsi_bench <config.json>\n";
        return 2;
    }

    try {
        auto configs = fpsi::load_config_file(argv[1]);
        for (auto cfg : configs) {
            const auto base_seed = cfg.seed;
            for (std::size_t rep = 0; rep < cfg.repetitions; ++rep) {
                cfg.seed = base_seed + rep;
                const auto out_dir = rep_dir(cfg, rep);
                fpsi::ensure_directory(out_dir);

                std::cout << "running " << cfg.name << " repetition " << rep
                          << " (client_n=" << cfg.client_n
                          << ", server_n=" << cfg.server_n
                          << ", dim=" << cfg.dim
                          << ", delta=" << cfg.delta << ")\n";

                auto dataset = fpsi::generate_dataset(cfg);
                auto result = fpsi::run_bfv_fuzzy_psi(cfg, dataset);

                if (cfg.result_granularity == "client_hits") {
                    fpsi::write_client_hits_csv((std::filesystem::path(out_dir) / "client_hits.csv").string(), result.client_hits);
                } else {
                    fpsi::write_matches_csv((std::filesystem::path(out_dir) / "matches.csv").string(), result.matches);
                }
                fpsi::write_ground_truth_csv((std::filesystem::path(out_dir) / "ground_truth.csv").string(), dataset);
                fpsi::write_summary_csv((std::filesystem::path(out_dir) / "summary.csv").string(), cfg, dataset, result.stats);

                const auto fp = cfg.result_granularity == "client_hits"
                    ? result.stats.client_false_positive
                    : result.stats.false_positive;
                const auto fn = cfg.result_granularity == "client_hits"
                    ? result.stats.client_false_negative
                    : result.stats.false_negative;
                const auto tp = cfg.result_granularity == "client_hits"
                    ? result.stats.client_true_positive
                    : result.stats.true_positive;
                if (cfg.network_bandwidth_mbps.empty()) {
                    std::cout << "  tp=" << tp
                              << " fp=" << fp
                              << " fn=" << fn
                              << " total_ms=" << result.stats.timing.total_ms
                              << " network=compute_only"
                              << " output=" << out_dir << '\n';
                } else {
                    for (const auto bandwidth_mbps : cfg.network_bandwidth_mbps) {
                        std::cout << "  tp=" << tp
                                  << " fp=" << fp
                                  << " fn=" << fn
                                  << " total_ms=" << simulated_total_ms(cfg, result.stats, bandwidth_mbps)
                                  << " bandwidth_mbps=" << bandwidth_mbps
                                  << " rtt_ms=" << cfg.network_rtt_ms
                                  << " output=" << out_dir << '\n';
                    }
                }

                if (fp != 0 || fn != 0) {
                    std::cerr << "correctness failure: fp=" << fp
                              << " fn=" << fn
                              << " for " << cfg.name << '\n';
                    return 3;
                }
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
