#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

namespace fpsi {

using boost::multiprecision::cpp_int;

std::size_t limb_count(std::uint32_t bitlen, std::uint32_t base_bits);
cpp_int base_value(std::uint32_t base_bits);
std::uint64_t cpp_int_mod_u64(const cpp_int& value, std::uint64_t mod);
std::uint64_t high_prefix_mod(const cpp_int& value, std::uint32_t base_bits, std::uint64_t mod);
std::uint64_t prefix_mod(
    const cpp_int& value,
    std::uint32_t base_bits,
    std::size_t prefix_level,
    std::uint64_t mod);
std::size_t high_sum_enum_count(std::size_t limbs);
bool base_bits_fits_modulus(std::uint32_t base_bits, std::uint64_t plain_modulus);
bool high_sum_is_safe(
    std::uint32_t bitlen,
    std::uint32_t base_bits,
    std::uint64_t plain_modulus,
    std::size_t max_limb_enum,
    std::size_t* enum_count = nullptr);
std::uint32_t resolve_base_bits(
    std::uint32_t requested_base_bits,
    std::uint32_t bitlen,
    std::uint64_t delta,
    std::uint64_t plain_modulus,
    std::size_t max_limb_enum,
    std::size_t* enum_count = nullptr);
std::uint64_t mod_add(std::uint64_t a, std::uint64_t b, std::uint64_t mod);
std::uint64_t mod_mul(std::uint64_t a, std::uint64_t b, std::uint64_t mod);
std::vector<std::uint64_t> interval_root_polynomial(
    std::uint64_t center,
    std::uint64_t delta,
    std::uint64_t max_coord,
    std::uint64_t plain_modulus);
std::vector<std::uint64_t> centered_interval_root_polynomial(
    std::uint64_t center_mod,
    std::uint64_t radius,
    std::uint64_t plain_modulus);
bool power_basis_covers_degrees(
    const std::vector<std::uint32_t>& basis,
    std::uint32_t max_degree,
    std::uint32_t max_depth);
std::uint64_t eval_poly_mod(
    const std::vector<std::uint64_t>& coeffs,
    std::uint64_t y,
    std::uint64_t plain_modulus);

} // namespace fpsi
