#include "fpsi/dataset.hpp"

#include "fpsi/plain_poly.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace fpsi {

namespace {

cpp_int coord_bound(std::uint32_t bitlen) {
    if (bitlen == 0) {
        throw std::invalid_argument("bitlen must be positive");
    }
    return cpp_int(1) << bitlen;
}

cpp_int random_below(const cpp_int& bound, std::uint32_t bitlen, std::mt19937_64& rng) {
    if (bound <= 0) {
        throw std::invalid_argument("bound must be positive");
    }
    const std::size_t chunks = (static_cast<std::size_t>(bitlen) + 63) / 64;
    while (true) {
        cpp_int value = 0;
        for (std::size_t i = 0; i < chunks; ++i) {
            value <<= 64;
            value += rng();
        }
        const std::size_t extra_bits = chunks * 64 - bitlen;
        if (extra_bits > 0) {
            value &= (cpp_int(1) << bitlen) - 1;
        }
        if (value < bound) {
            return value;
        }
    }
}

Point random_point(std::size_t id, std::size_t dim, const cpp_int& bound, std::uint32_t bitlen, std::mt19937_64& rng) {
    Point p;
    p.id = id;
    p.coords.resize(dim);
    for (auto& coord : p.coords) {
        coord = random_below(bound, bitlen, rng);
    }
    return p;
}

Point point_inside_ball(std::size_t id, const Point& center, std::uint64_t delta, const cpp_int& bound, std::mt19937_64& rng) {
    Point p;
    p.id = id;
    p.coords.resize(center.coords.size());
    std::uniform_int_distribution<std::uint64_t> magnitude_dist(0, delta);
    std::bernoulli_distribution sign_dist(0.5);
    for (std::size_t j = 0; j < center.coords.size(); ++j) {
        const cpp_int magnitude = magnitude_dist(rng);
        const cpp_int signed_offset = sign_dist(rng) ? magnitude : -magnitude;
        cpp_int value = center.coords[j] + signed_offset;
        if (value < 0) {
            value = 0;
        }
        if (value >= bound) {
            value = bound - 1;
        }
        p.coords[j] = value;
    }
    return p;
}

} // namespace

bool linf_match(const Point& client, const Point& server, std::uint64_t delta) {
    if (client.coords.size() != server.coords.size()) {
        return false;
    }
    for (std::size_t j = 0; j < client.coords.size(); ++j) {
        const Coord diff = client.coords[j] > server.coords[j]
            ? client.coords[j] - server.coords[j]
            : server.coords[j] - client.coords[j];
        if (diff > delta) {
            return false;
        }
    }
    return true;
}

Dataset generate_dataset(const ExperimentConfig& cfg) {
    validate_config(cfg);
    const cpp_int bound = coord_bound(cfg.bitlen);
    const cpp_int spacing = 2 * cpp_int(cfg.delta) + 1;
    if (cfg.client_n > 1 && (cpp_int(cfg.client_n - 1) * spacing) >= bound) {
        throw std::invalid_argument("bitlen/domain too small to place client first coordinates with distance > 2*delta");
    }

    std::mt19937_64 rng(cfg.seed);
    Dataset data;
    data.clients.reserve(cfg.client_n);
    data.servers.reserve(cfg.server_n);

    for (std::size_t i = 0; i < cfg.client_n; ++i) {
        Point p = random_point(i, cfg.dim, bound, cfg.bitlen, rng);
        p.coords[0] = cpp_int(i) * spacing;
        data.clients.push_back(std::move(p));
    }

    for (std::size_t i = 0; i < cfg.server_n; ++i) {
        data.servers.push_back(random_point(i, cfg.dim, bound, cfg.bitlen, rng));
    }

    const std::size_t requested_hits = static_cast<std::size_t>(std::floor(cfg.hit_rate * static_cast<double>(cfg.client_n)));
    const std::size_t max_partial_hits = cfg.client_n > 1 ? cfg.client_n - 1 : 0;
    const std::size_t injected = std::min({requested_hits, max_partial_hits, cfg.server_n});
    for (std::size_t i = 0; i < injected; ++i) {
        data.servers[i] = point_inside_ball(i, data.clients[i], cfg.delta, bound, rng);
        ++data.injected_hits;
    }

    data.ground_truth.assign(cfg.client_n, std::vector<bool>(cfg.server_n, false));
    for (std::size_t i = 0; i < cfg.client_n; ++i) {
        for (std::size_t k = 0; k < cfg.server_n; ++k) {
            data.ground_truth[i][k] = linf_match(data.clients[i], data.servers[k], cfg.delta);
        }
    }

    return data;
}

} // namespace fpsi
