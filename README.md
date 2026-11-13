# Rainbow Tables: Sequential, OpenMP and CUDA

Parallel implementation and performance analysis of Rainbow Tables for a known-plaintext
key-recovery toy model. The project provides:

1. A sequential C++17 reference implementation.
2. An OpenMP implementation for multicore CPUs.
3. A CUDA implementation for NVIDIA GPUs (built only when a CUDA toolkit is available).

All three implementations use exactly the same toy cipher, reduction functions, starting-key
dataset and lookup/verification rules. Only the execution strategy differs.

The project is for performance experimentation, not cryptography. The cipher is a deterministic
non-linear mixing function, the key space is 20 bits, and no real password data is used.

Measured results are kept in `results/` (Intel Core Ultra 5 125H laptop) and `results_nvidia/`
(NVIDIA GeForce RTX 4050 Laptop + Intel Core i7-13700H). The full write-up is in
`report/technical_report.md`.

## Default configuration

| Parameter | Default |
|---|---|
| Key space | `N = 2^20` |
| Chain length | `T = 256` |
| Chains per table | `M = 4096` |
| Tables | `L = 4` |
| Total chains | 16384 |
| Total chain steps | 4,194,304 |
| Plaintext | `0x12345678` |
| Master/reduction seed | `0xC0FFEE12` |
| Lookup targets | 256 |

Starting keys are unique across all tables, generated deterministically with splitmix64 + a
Fisher-Yates shuffle. Natural chain merging is allowed and is measured.

## Build

CPU build (works without CUDA):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_OPENMP=ON \
  -DENABLE_CUDA=OFF
cmake --build build -j
```

CUDA build (on a machine with the CUDA toolkit and a compatible GPU):

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON
cmake --build build-cuda -j
```

The GPU architecture is deliberately not hardcoded. If the compiler default is not appropriate,
configure it explicitly, for example:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native
```

`native` requires a sufficiently recent CMake/CUDA combination. A concrete value such as `75`,
`80` or `86` also works.

The CPU targets build and run without OpenMP or CUDA. OpenMP is enabled automatically when the
compiler supports it.

## Run

Sequential reference:

```bash
./build/rainbow --mode sequential --operation all --repetitions 5 \
  --start-keys inputs/start_keys.bin
```

OpenMP:

```bash
./build/rainbow --mode openmp --operation all --threads 1,2,4,8 \
  --start-keys inputs/start_keys.bin
```

CUDA:

```bash
./build-cuda/rainbow --mode cuda --operation all --block-size 128,256,512 \
  --start-keys inputs/start_keys.bin
```

Full benchmark matrix (sequential + OpenMP, all experiments, CSV + plots):

```bash
./scripts/run_cpu_benchmarks.sh build/rainbow results
```

CUDA benchmark matrix (same-host CPU and GPU; run on an NVIDIA machine):

```bash
./scripts/run_cuda_benchmarks.sh build-cuda/rainbow results
```

Run the tests:

```bash
ctest --test-dir build --output-on-failure
# or
./build/rainbow_tests
```

### Important options

```text
--mode sequential|openmp|cuda|benchmark   (default benchmark)
--operation generate|lookup|all           (default all)
--keyspace-bits N                         (default 20)
--chain-length T                          (default 256)
--chains-per-table M                      (default 4096)
--tables L                                (default 4)
--batch-size B                            (default 256)
--threads 1,2,4,8                         (OpenMP thread-count list)
--block-size 256,128,512                  (CUDA block-size list)
--seed 0xC0FFEE12
--target-mode random|hit|mixed            (default random)
--repetitions R                           (default 5)
--output DIR                              (default results)
--start-keys FILE                         (load if it exists, else generate and save)
--hardware-label TEXT
```

`--mode benchmark` runs sequential and OpenMP (and CUDA if built) over the requested thread/block
lists. `--mode openmp` and `--mode cuda` run the same per-configuration logic but only for the
selected backend.

`--target-mode hit` creates targets from real chain positions (guaranteed coverage).
`--target-mode random` creates targets from independently sampled keys and is used to estimate the
empirical recovery rate. `mixed` alternates both.

## Output

Every invocation writes one CSV file under `results/raw/`. Each measured repetition is a separate
row. Generation and lookup are separate rows so that the `operation` column is unambiguous.

Columns:

```text
timestamp, hardware, mode, operation, target_mode,
keyspace_size, chain_length, chains_per_table, table_count, batch_size,
thread_count, block_size, repetition,
generation_time_ms, sort_time_ms, upload_time_ms,
lookup_time_ms, kernel_time_ms, end_to_end_time_ms, transfer_time_ms,
successful_recoveries, total_targets, success_rate,
endpoint_matches, false_alarms, original_key_matches
```

Cells that were not measured are left empty; no value is invented. For CUDA rows,
`lookup_time_ms` is the end-to-end time and `kernel_time_ms` / `end_to_end_time_ms` are reported
separately. `upload_time_ms` is the one-time sorted-table upload and is only recorded once per
configuration.

`scripts/plot_results.py` reads all CSV files in `results/raw/` and writes the report figures to
`results/plots/`:

- `generation_time.png`
- `lookup_time.png`
- `openmp_speedup.png`
- `openmp_efficiency.png`
- `cuda_kernel_vs_e2e.png`
- `success_vs_tables.png`

## Correctness

`rainbow_tests` checks:

- known-answer vectors for the toy cipher and reduction functions (from an independent Python
  implementation of the specification),
- 20-bit key-space bounds,
- global uniqueness of starting keys,
- deterministic reduction and generation,
- distinct reduction seeds for every table/position pair,
- sequential/OpenMP table equivalence,
- CUDA table and lookup equivalence when CUDA is built,
- duplicate-endpoint retention,
- success on guaranteed-hit targets,
- verification of every reported key with `E_K(P) = C`,
- rejection of wrong candidate start keys,
- duplicate-endpoint handling in the endpoint index.

Benchmarks also re-verify every reported key before writing a row.

## Design notes

- `toy_encrypt`, `mix32`, `rotl32`, `reduction_seed`, `reduce_ciphertext` and `generate_chain` are
  shared header functions annotated `__host__ __device__` under CUDA.
- The reduction seed is `mix32(master_seed ^ (((table+1)<<16) | (position+1)))`. This gives a
  distinct seed to every configured table/position pair (verified by the tests).
- The table stores only `(start_key, endpoint)` (8 bytes per record). Endpoint duplicates are
  retained.
- Lookup evaluates every `(target, table, position)` task. It does not early-exit, so sequential,
  OpenMP and CUDA perform the same candidate work and can be compared fairly.
- Every endpoint match is verified by regenerating the chain prefix and checking
  `E_{K_j}(P) == C`. Endpoint matches alone are never reported as recoveries.
- With the default toy parameters, the composition of 256 reduction/encryption steps has a
  strongly collapsed image: one table's 4096 chains reach only about 2700 distinct endpoints.
  This causes many endpoint false alarms and is discussed in the report.
- MPI is discussed in the report only; it is not implemented.

## Directory layout

```text
include/    shared headers (cipher, reduction, tables, config, benchmark)
src/        CPU implementation, key generation, lookup, benchmark driver, CLI
cuda/       CUDA kernels and host wrappers
tests/      correctness and equivalence tests
scripts/    benchmark and plotting scripts
inputs/     exported starting-key datasets
results/    raw CSV data and generated plots
report/     technical report and presentation outline
```
