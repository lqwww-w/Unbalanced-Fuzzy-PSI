#pragma once

#include "fpsi/config.hpp"
#include "fpsi/dataset.hpp"
#include "fpsi/types.hpp"

#include <vector>

namespace fpsi {

struct ProtocolResult {
    std::vector<MatchRecord> matches;
    std::vector<ClientHitRecord> client_hits;
    RunStats stats;
};

ProtocolResult run_bfv_fuzzy_psi(const ExperimentConfig& cfg, const Dataset& dataset);

} // namespace fpsi
