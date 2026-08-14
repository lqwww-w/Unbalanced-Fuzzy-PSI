# Unbalanced Fuzzy PSI Prototype

This repository contains a C++ research prototype for asymmetric fuzzy private set intersection over integer vectors. The receiver owns a small set, the sender owns a larger set, and a sender point `y` matches a receiver point `x` when every coordinate satisfies `|x_j - y_j| <= delta`.

The implementation uses Microsoft SEAL BFV batching. It supports long integer coordinates, cuckoo-routing for `client_hits`, and configurable network simulation based on serialized query and response sizes.

## Features

- BFV fuzzy PSI for `pairwise` and `client_hits` output modes.
- Arbitrary-precision coordinates via `boost::multiprecision::cpp_int`.
- Low-limb range check plus recursive high-prefix checks for long items.
- Polynomial evaluation strategies: `all_powers`, `paterson_stockmeyer`, and `auto`.
- Cuckoo-hash routing for asymmetric `client_hits` experiments.
- Sender-side multithreaded homomorphic evaluation.
- CSV summaries for correctness, timing, communication, and routing statistics.

## Requirements

- CMake 3.20+
- A C++17 compiler
- Microsoft SEAL 4.1+ with CMake package files discoverable by `find_package(SEAL)`
- Boost headers with Multiprecision support

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If SEAL is installed in a custom prefix:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/seal
```

## Run A Single Experiment

```bash
./build/fpsi_bench configs/example.json
```

Each run writes CSV artifacts under the configured `output_dir`, including:

- `summary.csv`: configuration, timing, communication, noise, routing, and correctness statistics.
- `matches.csv`: decrypted and ground-truth pair labels when pairwise output is enabled.
- `ground_truth.csv`: plaintext ground truth.


## Selected Config Fields

- `client_n`, `server_n`: receiver and sender set sizes.
- `dim`: point dimension.
- `bitlen`: coordinate domain is `[0, 2^bitlen)`.
- `delta`: L-infinity radius.
- `base_bits`: limb base `B=2^base_bits`; `0` enables automatic selection.
- `poly_modulus_degree`, `coeff_modulus_bits`, `plain_modulus_bits`: BFV parameters.
- `power_basis`, `power_max_depth`, `all_powers_max_depth`, `ps_power_max_depth`: encrypted power derivation controls.
- `poly_eval_strategy`: `auto`, `all_powers`, or `paterson_stockmeyer`.
- `routing_mode`: `disabled`, `bucket_position_table`, or `cuckoo_hash`.
- `routing_cuckoo_bin_count_policy`: `slots` or `load_factor`.
- `routing_max_bucket_load_policy`: `actual`, `cap`, or `theory`.
- `thread_count`: sender-side worker count; `0` selects automatically.
- `network_bandwidth_mbps`, `network_rtt_ms`: optional simulated network profile.

## Notes

This is a research prototype intended for reproducible experiments in the semi-honest setting. It excludes generated benchmark results and third-party comparison implementations from the main repository. Review parameters before using the code outside experimental settings.



