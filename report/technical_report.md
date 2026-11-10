# Parallel Implementation and Performance Analysis of Rainbow Tables

## 1. Introduction

Rainbow tables are a time-memory trade-off: instead of testing every key during recovery, a large
amount of work is precomputed and only a compact summary is stored. For a key space of `N` keys,
a chain of `T` key transformations is computed, but only its first and last key are kept. Recovery
then regenerates only the suffix and prefix of promising chains.

This project implements the same rainbow-table algorithm three times:

- sequential C++17 (reference),
- OpenMP on a multicore CPU,
- CUDA on an NVIDIA GPU.

Both phases are studied: table generation and target lookup. The goal is not cryptographic
security. The cipher, key space and reduction functions are deliberately small toys so that the
complete experiment is reproducible and the parallel behaviour is easy to reason about.

Two questions drive the analysis:

1. Where does the parallelism come from, and how well does it scale?
2. Is each phase compute-bound or memory-bound for this configuration?

The study reports measured results for the CPU configurations available on the development
machine. No CUDA timing is reported because the machine has no NVIDIA GPU and no CUDA toolkit.
The CUDA source and build instructions are complete and portable, and the report clearly separates
measured facts from expectations.

## 2. Problem formulation

We use a known-plaintext model. A fixed plaintext `P = 0x12345678` is known. A secret 20-bit key
`K` produces the observed ciphertext `C = E_K(P)`. The attacker knows `P` and `C` and wants a key
`K'` with `E_{K'}(P) = C`. Because the ciphertext is 32 bits while the key is 20 bits, more than one
key could in principle produce the same ciphertext; any verified key is accepted.

The toy cipher (`include/toy_cipher.hpp`) is a four-round non-linear mixing function built from
rotations, XOR-shifts, multiplications and a final `mix32` avalanche step. It is deterministic,
inexpensive and identical on CPU and GPU. It is not cryptographically secure.

The reduction function (`include/reduction.hpp`) maps a 32-bit ciphertext back into the 20-bit key
space. It uses a position- and table-dependent seed:

```text
seed(l, i)      = mix32(master_seed XOR (((l + 1) << 16) | (i + 1)))
R_{l,i}(C)      = mix32(C XOR seed(l, i)) AND (2^20 - 1)
```

The master seed is `0xC0FFEE12`. Distinct `(table, position)` pairs give distinct seeds; the tests
verify this for all `4 x 256` pairs.

## 3. Rainbow table algorithm

A chain for table `l` starting at key `k_0` is:

```text
k_{i+1} = R_{l,i}(E_{k_i}(P)),   i = 0 .. T-1
```

The table stores only `(start_key, endpoint)` where `endpoint = k_T`. A record is 8 bytes. With
`L = 4` tables of `M = 4096` chains there are 16,384 records and 4,194,304 chain transformations.

Each table is sorted by `(endpoint, start_key)`. Duplicate endpoints are retained. Lookup uses
binary search (`std::lower_bound` / `std::upper_bound`) on the sorted endpoint array.

### Lookup and verification

Given a target ciphertext `C`, for every table `l` and every assumed position `j`:

1. Candidate endpoint: `x = R_{l,j}(C)`, then continue `x = R_{l,i}(E_x(P))` for
   `i = j+1 .. T-1`.
2. Find all records of table `l` whose endpoint equals `x`.
3. For every matching record, regenerate the chain from its start key to position `j` and check
   `E_{k_j}(P) == C`. Only a successful check is reported as a recovery.

An endpoint match alone is never accepted. The parallel implementations evaluate every
`(target, table, position)` task rather than exiting early, so sequential, OpenMP and CUDA perform
the same candidate work.

The lookup task count for a batch of `B` targets is `B x L x T` (262,144 for the default batch of
256).

## 4. Computational model

**Sequential.** One thread executes every chain in turn and every lookup task in turn. This is the
reference for correctness and speedup.

**OpenMP.** Chains are independent, so generation parallelizes over the 16,384 chains with static
scheduling. Lookup parallelizes over the 262,144 independent `(target, table, position)` tasks.
Transformations inside one chain and the regeneration/verification of one candidate remain
sequential because each step depends on the previous one.

**CUDA.** Generation uses one GPU thread per chain: 16,384 threads each run a serial 256-step
chain. Lookup uses one GPU thread per `(target, table, position)` task. Each thread performs a
serial suffix computation, a device-side binary search over its table, and verification of every
matching record. Device tables are sorted once on the host after generation and uploaded, so the
sorted endpoint arrays reside on the GPU during lookup.

**MPI (discussion only, not implemented).** MPI targets distributed memory. Independent chains
could be partitioned across processes or nodes, with starting keys distributed and
`(start_key, endpoint)` records collected. The main additional costs are input distribution,
result collection and synchronization. MPI is a different execution model, not inherently slower
or faster than OpenMP or CUDA; it is the natural extension for multiple machines, whereas OpenMP
fits one shared-memory node and CUDA fits one GPU. This project does not implement MPI.

## 5. Parallelization strategy

Generation:

```text
global chain index = table_id * M + chain_index
each worker writes exactly one preallocated output record
no shared containers or locks inside the loop
static scheduling (chains are uniform in cost)
```

Lookup:

```text
task index = ((target * L) + table_id) * T + position
each worker writes one TaskResult slot
results are aggregated per target afterwards
```

The per-task result struct is a plain-old-data type (`TaskResult`) shared with the CUDA kernel. Each
task owns its output slot, so there are no data races. Aggregation is done once, outside the
parallel region.

Static scheduling is appropriate because every chain has exactly `T` transformations and every
lookup task has a suffix of similar average length. The default total work divides evenly by the
tested thread counts (16,384 chains and 262,144 tasks are divisible by 1, 2, 4 and 8).

## 6. Experimental setup

### Environment A: Intel laptop (measured)

| Item | Value |
|---|---|
| CPU | Intel Core Ultra 5 125H, 14 cores (4 P + 8 E + 2 LP-E), 18 logical CPUs |
| L3 cache | 18 MiB |
| OS | Linux 7.2.14 (Arch), x86-64 |
| Compiler | GCC 16.2.1 |
| Build | CMake 4.4.5, `-O3` via Release |
| OpenMP | 5.2 (`-fopenmp`) |
| CUDA | Not installed; no NVIDIA GPU |

### Environment B: NVIDIA host (not available)

The development machine has no NVIDIA GPU (`nvidia-smi` absent) and no `nvcc`. The CUDA
implementation is therefore provided but not benchmarked here. The build and run scripts are
ready for an NVIDIA host:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
cmake --build build-cuda -j
./scripts/run_cuda_benchmarks.sh build-cuda/rainbow results
```

The same CPU code is compiled on that host by the same script, which satisfies the same-machine
comparison rule. No CUDA number appears in this report.

### Configuration

`N = 2^20`, `T = 256`, `M = 4096`, `L = 4`, batch `B = 256`, seed `0xC0FFEE12`,
target mode `random` unless stated. Each configuration was run 5 times after one warm-up run;
generation and lookup were timed separately. Lookup timings exclude table construction in the
`--operation lookup` experiments and include the complete candidate generation, endpoint search,
and verification in every measured run. CPU timings use `std::chrono::steady_clock`.

Starting keys were generated once per table count and exported to `inputs/start_keys.bin`
(and `inputs/start_keys_L{1,2,4}.bin` for the table-count experiment). The same dataset is reused
by sequential, OpenMP and (if run) CUDA.

## 7. Results

All times in milliseconds. Tables 7.1 and 7.2 come from the main 5-repetition matrix; the
table-count experiment in 7.3 uses 3 repetitions. Values are median and mean with population
standard deviation.

### 7.1 Table generation (4 tables, 4,194,304 chain steps)

| Mode | Threads | Mean | Median | Std |
|---|---:|---:|---:|---:|
| Sequential | 1 | 62.66 | 61.24 | 2.25 |
| OpenMP | 1 | 61.67 | 60.80 | 1.87 |
| OpenMP | 2 | 31.78 | 31.65 | 0.31 |
| OpenMP | 4 | 19.16 | 18.32 | 1.71 |
| OpenMP | 8 | 12.13 | 12.26 | 0.57 |

Sorting/index construction (serial) was 0.73–0.89 ms, i.e. about 1% of the sequential generation
time. The sorted arrays are 32 KiB per table (128 KiB total).

Speedup and parallel efficiency based on medians:

| Threads | Speedup | Efficiency |
|---:|---:|---:|
| 1 | 1.01 | 1.01 |
| 2 | 1.94 | 0.97 |
| 4 | 3.34 | 0.84 |
| 8 | 5.00 | 0.62 |

![Generation time](../results/plots/generation_time.png)

### 7.2 Lookup (256 random targets, 4 tables, 262,144 candidate tasks)

| Mode | Threads | Mean | Median | Std | Success |
|---|---:|---:|---:|---:|---:|
| Sequential | 1 | 674.65 | 675.07 | 3.04 | 96.09% |
| OpenMP | 1 | 681.42 | 677.25 | 10.47 | 96.09% |
| OpenMP | 2 | 355.37 | 357.31 | 5.31 | 96.09% |
| OpenMP | 4 | 202.43 | 203.10 | 4.20 | 96.09% |
| OpenMP | 8 | 129.35 | 130.03 | 2.52 | 96.09% |

Speedup and efficiency:

| Threads | Speedup | Efficiency |
|---:|---:|---:|
| 1 | 1.00 | 1.00 |
| 2 | 1.89 | 0.95 |
| 4 | 3.32 | 0.83 |
| 8 | 5.19 | 0.65 |

The one-thread OpenMP run is statistically indistinguishable from the sequential run, which is a
useful sanity check that the parallel code performs the same work.

Guaranteed-hit targets (taken from real chain positions) recovered 256/256 targets at
672.3 ms sequential and 129.6 ms with 8 OpenMP threads, and every returned key was verified with
`E_K(P) = C`. Random targets recovered 246/256; for all 246, the recovered key was exactly the
original key used to build the target.

![Lookup time](../results/plots/lookup_time.png)
![OpenMP speedup](../results/plots/openmp_speedup.png)
![OpenMP efficiency](../results/plots/openmp_efficiency.png)

### 7.3 Recovery rate versus number of tables

| Tables | Recovered | Measured rate | Theoretical approximation | Median lookup |
|---:|---:|---:|---:|---:|
| 1 | 141/256 | 55.08% | 55.64% | 176.3 ms |
| 2 | 202/256 | 78.91% | 80.32% | 338.1 ms |
| 4 | 246/256 | 96.09% | 96.13% | 677.5 ms |

The theoretical value is computed from the recurrence
`m_1 = M`, `m_{i+1} = N(1 - e^{-m_i/N})`, per-table coverage
`P_table = 1 - prod_i (1 - m_i/N)`, and the independent-table approximation
`P_combined = 1 - (1 - P_table)^L`. It is an approximation; the measured values are the primary
evidence. Agreement is within 1.5 percentage points.

The comparisons are nested. The key generator shuffles the full key space and then takes a prefix,
so the 1-table and 2-table datasets are exactly the first 4096 and first 8192 keys of the 4-table
dataset. The additional tables are therefore precisely the next tables of the 4-table
configuration, not independent resamples.

![Recovery success](../results/plots/success_vs_tables.png)

### 7.4 Lookup batch-size scaling (4 tables, random targets)

| Batch | Sequential median | OpenMP 8 median | Speedup |
|---:|---:|---:|---:|
| 64 | 169.5 ms | 32.9 ms | 5.15 |
| 256 | 675.1 ms | 130.0 ms | 5.19 |
| 1024 | 2787.3 ms | 526.0 ms | 5.30 |

Lookup cost is linear in batch size for both implementations (about 2.64 ms per target
sequentially), so the fixed per-batch overhead is negligible on the CPU. The small increase in
speedup at larger batches is consistent with slightly better amortization of loop overhead.

### 7.5 CUDA

Not measured. The CUDA implementation consists of:

- `generate_kernel`: one thread per chain, 16,384 threads at the default configuration.
- `lookup_kernel`: one thread per `(target, table, position)` task, 262,144 threads at the default
  batch.
- device-side binary search with explicit lower/upper bounds so duplicate endpoints are handled,
- verification inside the kernel, writing one `TaskResult` per task to a preallocated array,
- CUDA events for kernel-only time and for end-to-end time including transfers,
- host-side sorting and a measured one-time upload of the sorted tables to the GPU.

`scripts/run_cuda_benchmarks.sh` runs block sizes 128, 256 and 512 and several batch sizes on an
NVIDIA host. The plotting script writes `results/plots/cuda_kernel_vs_e2e.png`; on this machine
that figure is a placeholder stating that CUDA was not measured.

## 8. Performance analysis

### 8.1 Generation

The sequential implementation performs about 4.19 million chain steps in 61 ms, i.e. roughly
68.5 million steps/s or 14.6 ns per step. Each step is a four-round mixing function plus a
reduction. The phase is compute-bound: it performs almost no memory traffic compared with the
arithmetic work, and the entire table (128 KiB) is written only once.

OpenMP generation scales well up to 4 threads (3.34x, 84% efficiency) and still reaches 5.0x at 8
threads. The machine is hybrid: it has 4 performance cores, 8 efficiency cores and 2 low-power
efficiency cores, with 18 logical CPUs. Beyond the performance cores the added throughput per
thread is smaller, and some logical CPUs are SMT siblings. The measured flattening is therefore a
hardware topology effect, not a scheduling defect. Static scheduling is a good fit because every
chain has exactly 256 steps.

The serial sort is negligible here: about 0.7 ms, roughly 1% of generation. For much larger tables
a parallel sort would matter, but it is not justified at this size.

### 8.2 Lookup

Lookup is the more expensive phase. With 256 targets, the 262,144 tasks perform about 33.4 million
suffix transformations. In addition, endpoint matches trigger verification; the measured run had
132,835 endpoint matches, 132,835 verifications and 131,874 false alarms. Verification regenerates
a prefix, adding about 16.9 million transformations. In total the run performs roughly 50 million
chain steps in 675 ms, i.e. about 13.4 ns per step, almost the same per-step cost as generation.

This means that for this configuration lookup is also compute-bound, not memory-bound. The sorted
endpoint arrays are only 32 KiB per table and the binary search touches a small, cache-resident
region. The 262,144 searches at about 12 comparisons each are cheap relative to the chain math.
The dominant cost is the serial suffix/prefix computation in each task. The naive hypothesis that
"lookup must be memory-bound because it searches" is not supported by these measurements; it
would become more relevant with a much larger `M` or `L`, more tables, or a table too large for
cache.

Lookup scaling is similar to generation: 1.89x at 2 threads, 3.32x at 4 and 5.19x at 8. Slightly
better than generation at 8 threads, probably because the lookup workload has more independent
tasks and a longer total runtime, so startup and scheduling overhead matter less.

### 8.3 The dominant lookup inefficiency: endpoint-space collapse

With the default toy parameters, one table's 4096 chains reach only 2689–2743 distinct endpoints
rather than 4096. The measured adjacent duplicate-endpoint count over all four tables was 5537.
This is a natural consequence of the parameter choice, not a bug:

- Each chain applies the same sequence of 256 random-like functions to different start keys.
- Composing many non-injective functions shrinks the image. The recurrence above predicts about
  2730 distinct keys at the final column, matching the measured 2689–2743.
- Consequently, roughly half of all lookup tasks (132,835 / 262,144 = 50.7%) produce an endpoint
  match, and almost all of them are false alarms after verification.

The verification step is therefore essential for correctness and is also a significant part of the
lookup cost: roughly one extra chain regeneration per two tasks. This is the main reason lookup is
much more expensive than the raw suffix work alone. Larger `N/T` ratios would reduce this effect;
the experiment intentionally keeps the specified toy configuration.

### 8.4 OpenMP scaling and efficiency

The speedup is close to linear up to 4 threads and remains substantial at 8. Efficiency falls to
about 0.62–0.65 at 8 threads. Facts:

- 1 thread: efficiency ~1.0 (equivalence check),
- 2 threads: ~0.95–0.97,
- 4 threads: ~0.83–0.84,
- 8 threads: ~0.62–0.65.

The likely contributors are the hybrid P/E core topology, SMT sharing, and the fact that the
benchmark is short enough for frequency and scheduling transients to matter. These are hypotheses
about the hardware, supported by the consistent pattern in both phases; they were not isolated with
hardware counters.

### 8.5 CUDA expectation (hypothesis, not measured)

No GPU result is claimed. Qualitatively, the design exposes enough parallelism: 16,384 chains for
generation and 262,144 tasks for a single 256-target lookup. Each thread still executes a serial
chain or suffix, so the GPU is exploited through throughput rather than latency. Two effects are
expected to matter:

- The lookup kernel writes 262,144 `TaskResult` values (16 bytes each, 4 MiB) back to the host.
  That transfer and the host-side aggregation can dominate a short kernel, so kernel time and
  end-to-end time must be reported separately.
- For small batches the fixed launch and transfer overheads will be visible, and the gap between
  kernel time and end-to-end time should shrink as the batch grows.

These are expectations to be tested on an NVIDIA host, not measured facts.

## 9. Limitations

- The cipher is a toy mixing function, not a secure cipher; the key space is only 20 bits.
- The 20-bit key into a 32-bit ciphertext means key collisions are possible in principle. In the
  measured random-target runs every recovered key happened to equal the original key, but the
  implementation correctly accepts any verified key.
- The small `N` and `T` cause strong endpoint-image collapse and a high false-alarm rate. This is a
  property of the specified toy parameters and an interesting result, but it is not representative
  of large cryptographic rainbow tables.
- CUDA was not executed because the development machine has no NVIDIA GPU or CUDA toolkit. All
  GPU timings are unmeasured and no GPU speedup is claimed.
- CPU results come from one hybrid laptop CPU. The OpenMP scaling is specific to that topology.
- The sequential and OpenMP table sort is serial. At this size it is about 1% of generation; at
  larger sizes it would need attention.
- No MPI implementation is included; the distributed-memory extension is only discussed.
- Benchmarks are short (tens to hundreds of milliseconds). Standard deviations are small for the
  reported medians, but frequency scaling and background load can still affect absolute numbers.

## 10. Conclusion

All three implementations use identical mathematics and identical input data. The sequential and
OpenMP implementations were measured on an Intel Core Ultra 5 125H laptop; sequential and OpenMP
tables match exactly, every reported key is verified, and the two implementations agree on
recovery counts.

Measured facts:

- Generation: 61.2 ms sequential, 12.3 ms with 8 OpenMP threads (5.0x, 62% efficiency).
- Lookup: 675.1 ms sequential, 130.0 ms with 8 threads (5.2x, 65% efficiency), 246/256 random
  targets recovered.
- Recovery rises from 55.1% with one table to 96.1% with four tables, closely matching the
  theoretical approximation (55.6% and 96.1%).
- Both phases are compute-bound at this size; endpoint binary search is cheap because the index is
  cache-resident. Endpoint false alarms caused by image collapse add substantial verification work.

The CUDA implementation is complete and portable but was not benchmarked. The main lesson is that
independent chains and independent `(target, table, position)` tasks parallelize well, while the
transformations inside a single chain remain inherently sequential. On the CPU, OpenMP delivers
useful speedup but is limited by hybrid-core topology and SMT. A fair GPU comparison requires
running the sequential CPU code and the CUDA code on the same NVIDIA host, which remains future
work.
