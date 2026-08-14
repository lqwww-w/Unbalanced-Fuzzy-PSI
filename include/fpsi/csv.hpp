#pragma once

#include "fpsi/config.hpp"
#include "fpsi/dataset.hpp"
#include "fpsi/protocol.hpp"

#include <string>

namespace fpsi {

void ensure_directory(const std::string& path);
void write_matches_csv(const std::string& path, const std::vector<MatchRecord>& records);
void write_client_hits_csv(const std::string& path, const std::vector<ClientHitRecord>& records);
void write_ground_truth_csv(const std::string& path, const Dataset& dataset);
void write_summary_csv(
    const std::string& path,
    const ExperimentConfig& cfg,
    const Dataset& dataset,
    const RunStats& stats);

} // namespace fpsi
