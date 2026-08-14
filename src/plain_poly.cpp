#include "fpsi/plain_poly.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace fpsi {

std::size_t limb_count(std::uint32_t bitlen, std::uint32_t base_bits) {
    if (bitlen == 0) {
        throw std::invalid_argument("bitlen must be positive");
    }
    if (base_bits == 0) {
        throw std::invalid_argument("base_bits must be positive");
    }
    return (static_cast<std::size_t>(bitlen) + base_bits - 1) / base_bits;
}

cpp_int base_value(std::uint32_t base_bits) {
    if (base_bits == 0) {
        throw std::invalid_argument("base_bits must be positive");
    }
    return cpp_int(1) << base_bits;
}

std::uint64_t cpp_int_mod_u64(const cpp_int& value, std::uint64_t mod) {
    if (mod == 0) {
        throw std::invalid_argument("mod must be positive");
    }
    cpp_int reduced = value % mod;
    if (reduced < 0) {
        reduced += mod;
    }
    return reduced.convert_to<std::uint64_t>();
}

std::uint64_t high_prefix_mod(const cpp_int& value, std::uint32_t base_bits, std::uint64_t mod) {
    return cpp_int_mod_u64(value >> base_bits, mod);
}

std::uint64_t prefix_mod(
    const cpp_int& value,
    std::uint32_t base_bits,
    std::size_t prefix_level,
    std::uint64_t mod) {
    if (base_bits == 0) {
        throw std::invalid_argument("base_bits must be positive");
    }
    if (prefix_level == 0) {
        return cpp_int_mod_u64(value, mod);
    }
    const auto shift = static_cast<std::size_t>(base_bits) * prefix_level;
    return cpp_int_mod_u64(value >> shift, mod);
}

std::size_t high_sum_enum_count(std::size_t limbs) {
    if (limbs == 0) {
        return 0;
    }
    std::size_t count = 1;
    for (std::size_t i = 1; i < limbs; ++i) {
        if (count > std::numeric_limits<std::size_t>::max() / 3) {
            throw std::overflow_error("high sum enum count overflows size_t");
        }
        count *= 3;
    }
    return count;
}

bool base_bits_fits_modulus(std::uint32_t base_bits, std::uint64_t plain_modulus) {
    if (base_bits == 0) {
        throw std::invalid_argument("base_bits must be positive");
    }
    if (plain_modulus < 2) {
        throw std::invalid_argument("plain_modulus must be at least 2");
    }
    return 3 * base_value(base_bits) < cpp_int(plain_modulus);
}

bool high_sum_is_safe(
    std::uint32_t bitlen,
    std::uint32_t base_bits,
    std::uint64_t plain_modulus,
    std::size_t max_limb_enum,
    std::size_t* enum_count) {
    const auto limbs = limb_count(bitlen, base_bits);
    if (limbs > max_limb_enum) {
        throw std::invalid_argument("limb_count exceeds max_limb_enum");
    }
    const auto combinations = high_sum_enum_count(limbs);
    if (enum_count != nullptr) {
        *enum_count = combinations;
    }
    if (limbs <= 1) {
        return true;
    }

    std::vector<std::uint64_t> weights(limbs, 1);
    const std::uint64_t base_mod = cpp_int_mod_u64(base_value(base_bits), plain_modulus);
    for (std::size_t i = 1; i < limbs; ++i) {
        weights[i] = mod_mul(weights[i - 1], base_mod, plain_modulus);
    }

    for (std::size_t index = 1; index < combinations; ++index) {
        std::size_t n = index;
        std::uint64_t sum = 0;
        for (std::size_t limb = 1; limb < limbs; ++limb) {
            const auto digit = n % 3;
            n /= 3;
            if (digit == 1) {
                sum = mod_add(sum, weights[limb], plain_modulus);
            } else if (digit == 2) {
                const auto neg = (plain_modulus - weights[limb]) % plain_modulus;
                sum = mod_add(sum, neg, plain_modulus);
            }
        }
        if (sum == 0 || sum == 1 || sum == plain_modulus - 1) {
            return false;
        }
    }
    return true;
}

std::uint32_t resolve_base_bits(
    std::uint32_t requested_base_bits,
    std::uint32_t bitlen,
    std::uint64_t delta,
    std::uint64_t plain_modulus,
    std::size_t max_limb_enum,
    std::size_t* enum_count) {
    auto candidate_is_valid = [&](std::uint32_t candidate, std::size_t* candidate_enum_count) {
        if (candidate == 0 || candidate >= 63) {
            return false;
        }
        if (cpp_int(delta) >= base_value(candidate)) {
            return false;
        }
        if (!base_bits_fits_modulus(candidate, plain_modulus)) {
            return false;
        }
        const auto limbs = limb_count(bitlen, candidate);
        if (limbs > max_limb_enum) {
            return false;
        }
        if (candidate_enum_count != nullptr) {
            *candidate_enum_count = limbs > 1 ? limbs - 1 : 0;
        }
        return true;
    };

    if (requested_base_bits != 0) {
        if (!candidate_is_valid(requested_base_bits, enum_count)) {
            throw std::invalid_argument("requested base_bits does not satisfy delta/limb/modulus safety constraints");
        }
        return requested_base_bits;
    }

    for (std::uint32_t candidate = 62; candidate > 0; --candidate) {
        std::size_t candidate_enum_count = 0;
        if (candidate_is_valid(candidate, &candidate_enum_count)) {
            if (enum_count != nullptr) {
                *enum_count = candidate_enum_count;
            }
            return candidate;
        }
    }

    throw std::invalid_argument("no base_bits value satisfies delta/limb/modulus safety constraints");
}

std::uint64_t mod_add(std::uint64_t a, std::uint64_t b, std::uint64_t mod) {
    return (a + b) % mod;
}

std::uint64_t mod_mul(std::uint64_t a, std::uint64_t b, std::uint64_t mod) {
#if defined(__SIZEOF_INT128__)
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
#else
    std::uint64_t result = 0;
    a %= mod;
    while (b > 0) {
        if ((b & 1U) != 0U) {
            result = (result + a) % mod;
        }
        a = (2 * a) % mod;
        b >>= 1U;
    }
    return result;
#endif
}

std::vector<std::uint64_t> interval_root_polynomial(
    std::uint64_t center,
    std::uint64_t delta,
    std::uint64_t max_coord,
    std::uint64_t plain_modulus) {
    if (plain_modulus < 2) {
        throw std::invalid_argument("plain_modulus must be at least 2");
    }

    const std::uint64_t lo = center > delta ? center - delta : 0;
    const std::uint64_t hi = std::min(max_coord, center + delta);
    std::vector<std::uint64_t> coeffs{1};

    for (std::uint64_t root = lo; root <= hi; ++root) {
        std::vector<std::uint64_t> next(coeffs.size() + 1, 0);
        const std::uint64_t neg_root = (plain_modulus - (root % plain_modulus)) % plain_modulus;
        for (std::size_t i = 0; i < coeffs.size(); ++i) {
            next[i] = mod_add(next[i], mod_mul(coeffs[i], neg_root, plain_modulus), plain_modulus);
            next[i + 1] = mod_add(next[i + 1], coeffs[i], plain_modulus);
        }
        coeffs = std::move(next);
        if (root == UINT64_MAX) {
            break;
        }
    }

    return coeffs;
}

std::vector<std::uint64_t> centered_interval_root_polynomial(
    std::uint64_t center_mod,
    std::uint64_t radius,
    std::uint64_t plain_modulus) {
    if (plain_modulus < 2) {
        throw std::invalid_argument("plain_modulus must be at least 2");
    }
    std::vector<std::uint64_t> coeffs{1};
    for (std::uint64_t offset = 0; offset <= 2 * radius; ++offset) {
        const cpp_int signed_offset = cpp_int(offset) - radius;
        const std::uint64_t root = cpp_int_mod_u64(cpp_int(center_mod) + signed_offset, plain_modulus);
        std::vector<std::uint64_t> next(coeffs.size() + 1, 0);
        const std::uint64_t neg_root = (plain_modulus - root) % plain_modulus;
        for (std::size_t i = 0; i < coeffs.size(); ++i) {
            next[i] = mod_add(next[i], mod_mul(coeffs[i], neg_root, plain_modulus), plain_modulus);
            next[i + 1] = mod_add(next[i + 1], coeffs[i], plain_modulus);
        }
        coeffs = std::move(next);
        if (offset == UINT64_MAX) {
            break;
        }
    }
    return coeffs;
}

bool power_basis_covers_degrees(
    const std::vector<std::uint32_t>& basis,
    std::uint32_t max_degree,
    std::uint32_t max_depth) {
    if (max_degree == 0) {
        return true;
    }
    if (basis.empty()) {
        return false;
    }

    std::unordered_map<std::uint32_t, std::uint32_t> depths;
    for (const auto degree : basis) {
        if (degree == 0) {
            return false;
        }
        if (degree <= max_degree) {
            depths.emplace(degree, 0);
        }
    }
    if (depths.find(1) == depths.end()) {
        return false;
    }

    for (std::uint32_t layer = 1; layer <= max_depth; ++layer) {
        std::vector<std::uint32_t> known;
        known.reserve(depths.size());
        for (const auto& entry : depths) {
            if (entry.second < layer) {
                known.push_back(entry.first);
            }
        }

        for (const auto a : known) {
            for (const auto b : known) {
                const auto sum = a + b;
                if (sum > max_degree) {
                    continue;
                }
                if (std::max(depths[a], depths[b]) + 1 != layer) {
                    continue;
                }
                depths.emplace(sum, layer);
            }
        }
    }

    for (std::uint32_t degree = 1; degree <= max_degree; ++degree) {
        if (depths.find(degree) == depths.end()) {
            return false;
        }
    }
    return true;
}

std::uint64_t eval_poly_mod(
    const std::vector<std::uint64_t>& coeffs,
    std::uint64_t y,
    std::uint64_t plain_modulus) {
    if (coeffs.empty()) {
        return 0;
    }
    std::uint64_t acc = 0;
    const std::uint64_t yy = y % plain_modulus;
    for (auto it = coeffs.rbegin(); it != coeffs.rend(); ++it) {
        acc = mod_add(mod_mul(acc, yy, plain_modulus), *it % plain_modulus, plain_modulus);
    }
    return acc;
}

} // namespace fpsi
