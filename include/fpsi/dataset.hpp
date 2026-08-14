#pragma once

#include "fpsi/config.hpp"
#include "fpsi/types.hpp"

#include <vector>

namespace fpsi {

struct Dataset {
    std::vector<Point> clients;
    std::vector<Point> servers;
    std::vector<std::vector<bool>> ground_truth;
    std::size_t injected_hits = 0;
};

Dataset generate_dataset(const ExperimentConfig& cfg);
bool linf_match(const Point& client, const Point& server, std::uint64_t delta);

} // namespace fpsi
