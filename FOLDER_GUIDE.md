# Project Folder Guide

A short map of what each folder contains and what to say about it.

## Top-level files

| File | Purpose |
|---|---|
| `CMakeLists.txt` | Builds the CPU library, CLI, tests, and optionally the CUDA target. OpenMP and CUDA are optional. |
| `README.md` | Build and run instructions, CLI options, CSV format, and design notes. |
| `FOLDER_GUIDE.md` | This file. |

## `include/` — shared code used by every implementation

| File | What it implements |
|---|---|
| `config.hpp` | `Config` struct (keyspace, chain length, tables, batch, seed, etc.), default constants, and the keyspace mask. |
| `toy_cipher.hpp` | The exact toy cipher: `rotl32`, `mix32`, `toy_encrypt`. Annotated `__host__ __device__` for CUDA. |
| `reduction.hpp` | Position/table-dependent reduction seed and `reduce_ciphertext`. |
| `rainbow_common.hpp` | `ChainRecord`, `Table`, `TaskResult`, `BatchResult`, chain-step/generation helpers, and shared function declarations. |
| `table.hpp` | Endpoint lookup using `std::lower_bound` / `std::upper_bound`, including duplicate endpoints. |
| `benchmark.hpp` | Interface for the benchmark runner and hardware detection. |

**Explain it as:** "This folder holds the single mathematical definition of the cipher, reduction, chain and table types, so CPU and CUDA cannot drift apart."

## `src/` — CPU implementations and driver

| File | What it implements |
|---|---|
| `key_generation.cpp` | Deterministic splitmix64 + Fisher-Yates unique starting keys; save/load key datasets; random, guaranteed-hit and mixed targets. |
| `sequential.cpp` | Sequential table generation and sorting by `(endpoint, start_key)`. |
| `openmp.cpp` | OpenMP generation over chains and lookup over `(target, table, position)` tasks, with static scheduling. Falls back to serial code if OpenMP is not enabled. |
| `lookup.cpp` | Candidate endpoint construction, prefix verification, per-task lookup, result aggregation, and the sequential lookup loop. |
| `benchmark.cpp` | Runs the benchmark matrix, warm-ups, repetitions, timing, CSV writing, recovery checks, and CUDA dispatch when built. |
| `main.cpp` | Command-line parsing and validation (`--mode`, `--operation`, `--threads`, `--block-size`, etc.). |

**Explain it as:** "The CLI and benchmark orchestrate the CPU reference, OpenMP version and result files; all three paths call the same lookup and chain helpers."

## `cuda/` — GPU implementation

| File | What it implements |
|---|---|
| `rainbow_cuda.hpp` | CUDA-facing API: availability, device name, generation, table upload, lookup, free. |
| `rainbow_cuda.cu` | `generate_kernel` (one thread per chain), `lookup_kernel` (one thread per target/table/position), device-side binary search and verification, host/device transfers, CUDA-event timing, and one-time table upload. |

**Explain it as:** "CUDA parallelizes across chains and candidate tasks, but each chain and candidate suffix stays sequential inside its own GPU thread."

## `tests/` — correctness and equivalence checks

| File | What it checks |
|---|---|
| `test_cipher.cpp` | Known-answer vectors for the toy cipher. |
| `test_reduction.cpp` | Reduction determinism, 20-bit bounds, distinct table/position seeds. |
| `test_generation.cpp` | Unique starting keys, key bounds, reproducible tables, sorted order, duplicate-endpoint retention. |
| `test_lookup.cpp` | Guaranteed-hit recovery, random-target recovery, verification of every returned key, rejection of wrong candidates, duplicate endpoint handling. |
| `test_equivalence.cpp` | Sequential vs OpenMP tables; also CUDA tables and lookup when CUDA is built. |
| `test_common.hpp`, `test_main.cpp` | Small check harness and test runner. |

**Explain it as:** "The tests prove that sequential, OpenMP and CUDA produce the same tables and recovery results, and that no unverified key is reported."

## `scripts/` — benchmarks and plotting

| File | What it does |
|---|---|
| `run_cpu_benchmarks.sh` | Runs the Intel CPU/OpenMP matrix: all thread counts, hit and random targets, table-count scaling, batch-size scaling, then plots. |
| `run_cuda_benchmarks.sh` | Runs the same-host CPU + CUDA matrix on an NVIDIA machine, including block sizes and batch sizes, then plots. |
| `plot_results.py` | Reads all CSVs in a `raw/` directory and writes the standard report graphs. |
| `plot_summary_figures.py` | Creates the extra compact figures used by the short summary report. |

**Explain it as:** "The scripts automate the experiments and turn raw CSV rows into the graphs in the report."

## `inputs/` — starting-key datasets

Binary files (`start_keys.bin`, `start_keys_L1.bin`, `start_keys_L2.bin`, `start_keys_L4.bin`) containing the deterministic unique starting keys. The same file is reused by sequential, OpenMP and CUDA so comparisons are fair.

## `results/` — Intel CPU/OpenMP outputs

- `results/raw/` — per-repetition CSV files from the Intel laptop.
- `results/plots/` — generated graphs for the Intel CPU/OpenMP experiments.

These are outputs, not source code.

## `results_nvidia/` — NVIDIA GPU outputs

- `results_nvidia/raw/` — all CSVs collected on the NVIDIA host.
- `results_nvidia/curated/raw/` — the latest complete run plus the dedicated CUDA batch runs; this subset is used by the summary report.
- `results_nvidia/curated/plots/` — graphs generated from the curated subset.
- `results_nvidia/plots/` — plots generated from all NVIDIA CSVs.

**Explain it as:** "The curated folder keeps the GPU comparison clean and avoids mixing different thermal/load states from repeated runs."

## `report/` — documentation

| File | Purpose |
|---|---|
| `technical_report.md` | Full 10-section technical report with detailed measurements and discussion. |
| `parallel_rainbow_tables_summary.md` / `.pdf` | Concise 6-page report for presentation use. |
| `presentation_outline.md` | Three-minute presentation outline. |
| `figures/` | Extra summary figures: CUDA batch scaling, bottleneck breakdown, and sequential/OpenMP/CUDA time comparison. |

## Generated build folders

- `build/` — CPU build produced by CMake.
- `build-cuda/` — CUDA build produced on an NVIDIA machine.

Neither is source; they can be deleted and regenerated.

## One-minute explanation

1. `include/` defines the exact cipher, reduction, chain and table format once.
2. `src/sequential.cpp` is the reference; `src/openmp.cpp` parallelizes chains and lookup tasks.
3. `cuda/` uses one GPU thread per chain or candidate task.
4. `tests/` proves all implementations agree and every recovery is verified.
5. `scripts/` run the experiments and produce CSV/plots; `report/` explains the measured performance.
