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

The study reports measured results for an Intel laptop (sequential and OpenMP) and for an NVIDIA
GeForce RTX 4050 Laptop GPU with its Intel Core i7-13700H host CPU (sequential, OpenMP and CUDA).
CPU-to-GPU comparisons use only measurements made on the same NVIDIA host. CPU timings on that
host were unusually variable, so a clean CPU-only baseline and the same-invocation baseline are
both reported. CUDA toolkit and driver versions were not captured by the benchmark and are not
invented here.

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
| CUDA | Not used on this laptop (no NVIDIA GPU) |

### Environment B: NVIDIA host (measured)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, compute capability 8.9) |
| CPU | Intel Core i7-13700H |
| Build | Release, `ENABLE_CUDA=ON`; GPU architecture not hardcoded |
| CUDA toolkit / driver | Not recorded by the benchmark (read from `nvcc --version` / `nvidia-smi` if required) |

The CUDA build used the same CMake project and the same CPU source; only `ENABLE_CUDA=ON` differs:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON
cmake --build build-cuda -j
./scripts/run_cuda_benchmarks.sh build-cuda/rainbow results_nvidia
```

The same CPU implementation is compiled and run on the NVIDIA host, which satisfies the
same-machine comparison rule. Raw CSVs and figures are in `results_nvidia/`. The report uses the
latest complete matrix run (`benchmark_4t_1794323920.csv`) plus the dedicated CUDA batch runs
(`cuda_4t_1794323966.csv`, `cuda_4t_1794323967.csv`, `cuda_4t_1794323967_1.csv`), collected in
`results_nvidia/curated/`. An earlier CPU-only invocation on the same laptop
(`benchmark_4t_1794323231.csv`) provides a second, cleaner CPU baseline. CPU timing on this host
was highly variable; this is discussed in Section 7.5.

The NVIDIA figures can be regenerated from the curated subset with:

```bash
python3 scripts/plot_results.py \
  --input results_nvidia/curated/raw \
  --output results_nvidia/curated/plots
```

### Configuration

`N = 2^20`, `T = 256`, `M = 4096`, `L = 4`, batch `B = 256`, seed `0xC0FFEE12`,
target mode `random` unless stated. The main matrix was run 5 times after one warm-up run; the
dedicated NVIDIA batch-size runs used 3 repetitions. Generation and lookup were timed separately.
Lookup timings exclude table construction in the `--operation lookup` experiments and include the
complete candidate generation, endpoint search, and verification in every measured run. CPU timings
use `std::chrono::steady_clock`, GPU kernel timings use CUDA events, and GPU end-to-end timings
include the host/device transfers.

Starting keys were generated once per table count and exported to `inputs/start_keys.bin`
(and `inputs/start_keys_L{1,2,4}.bin` for the table-count experiment). The same dataset is reused
by sequential, OpenMP and CUDA.

## 7. Results

All times in milliseconds. Tables 7.1 and 7.2 come from the main 5-repetition matrix on the Intel
laptop; the table-count experiment in 7.3 uses 3 repetitions. Section 7.5 reports the NVIDIA host
separately and does not mix its timings with the Intel results. Values are median and mean with
population standard deviation.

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

### 7.5 CUDA (NVIDIA GeForce RTX 4050 Laptop GPU)

Measured on the NVIDIA host with the same dataset and configuration. The CUDA lookup produced
exactly the same aggregate counts as the CPU implementation: 132,835 endpoint matches, 131,874
false alarms, 246 successful recoveries out of 256 targets, and 246 recovered keys equal to the
original key. This is direct evidence that the GPU tables and lookup agree with the reference.

**Generation and lookup by block size (batch 256):**

| Block | Gen kernel | Gen end-to-end | Host sort | Table upload | Lookup kernel | Lookup end-to-end | Lookup transfer |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.110 | 0.327 | 4.058 | 0.329 | 2.583 | 3.725 | 1.135 |
| 256 | 0.127 | 0.390 | 4.171 | 0.263 | 2.585 | 3.770 | 1.186 |
| 512 | 0.125 | 0.393 | 4.069 | 0.328 | 2.569 | 3.819 | 1.230 |

All values are medians in milliseconds. Lookup rows combine 8 samples (the complete matrix run plus
the dedicated batch run); generation rows are 5 samples; the one-time upload is a single measured
value. Block size has no measurable effect: differences are below 3% and within run-to-run noise.
The GPU kernel is extremely fast (0.11–0.13 ms for 4.19 million chain steps, roughly
33 billion steps/s at block 256), but the serial host sort (~4.1 ms) is about 86% of the complete
table-build cost on the GPU path.

**Lookup batch-size scaling (block 256):**

| Batch | Kernel | End-to-end | Transfer | Success |
|---:|---:|---:|---:|---:|
| 64 | 0.713 | 1.051 | 0.338 | 62/64 (96.88%) |
| 256 | 2.585 | 3.770 | 1.186 | 246/256 (96.09%) |
| 1024 | 9.825 | 12.570 | 2.744 | 991/1024 (96.78%) |

Kernel time scales almost linearly with batch size (4x the batch gives about 3.8x the kernel
time), which is consistent with the same compute-bound suffix-and-verification work seen on the
CPU. The end-to-end overhead above the kernel grows from 0.34 ms to 2.74 ms because the result
array is written back to the host: it is `B x L x T` `TaskResult` values of 16 bytes each, i.e.
1 MiB at `B = 64`, 4 MiB at `B = 256` and 16 MiB at `B = 1024`. The relative overhead falls from
about 32% to 22%, but the absolute transfer cost grows with the batch.

**CPU versus CUDA on the same NVIDIA host:**

Two CPU baselines were measured on that host. The clean CPU-only invocation was run without any
GPU work and is the conservative baseline; its CSV carries the placeholder hardware label
`NVIDIA <GPU> + <CPU>` but sits in the same `results_nvidia/` directory and used the same dataset
and parameters. The same-invocation baseline comes from the complete matrix run that also contains
the CUDA rows. CPU timings on this laptop were highly variable: over
the two runs, sequential generation ranged from 135.5 to 289.7 ms and sequential lookup from 1678
to 2672 ms, whereas CUDA kernel times varied by less than 2%. The cause was not isolated (thermal
throttling, background load or power state are plausible). The CUDA numbers are unaffected by this
variability.

| Metric | CPU-only seq. | Same-run seq. | Same-run OpenMP 8 | CUDA block 256 |
|---|---:|---:|---:|---:|
| Generation (chain only) | 118.71 | 285.26 | 24.50 | 0.390 (e2e) / 0.127 (kernel) |
| Complete table build (gen + sort + upload) | 120.15 | 288.79 | 26.86 | 4.82 |
| Lookup, batch 256 | 1311.53 | 2380.47 | 338.12 | 3.77 (e2e) / 2.585 (kernel) |

Corresponding speedups (all same-host; no cross-machine claim):

| Comparison | vs CPU-only seq. | vs same-run seq. | vs same-run OpenMP 8 |
|---|---:|---:|---:|
| Generation kernel only | 935x | 2246x | 193x |
| Generation end-to-end | 304x | 731x | 63x |
| Complete table build (gen + sort + upload) | 24.9x | 59.9x | 5.6x |
| Lookup kernel only | 507x | 921x | 131x |
| Lookup end-to-end | 348x | 631x | 90x |

The kernel-only generation speedup is not the complete table-build speedup: the host sort and the
upload reduce the complete-build gain to about 25x against sequential and about 5.6x against the
8-thread CPU. For lookup, the end-to-end gain is about 348x against the conservative sequential
baseline and about 90x against the 8-thread CPU. The GPU kernel alone is about 507x and 131x faster
respectively.

![CUDA lookup: kernel versus end-to-end](../results_nvidia/curated/plots/cuda_kernel_vs_e2e.png)
![NVIDIA host: lookup time](../results_nvidia/curated/plots/lookup_time.png)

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

### 8.5 CUDA analysis

The measured GPU results support the same compute-bound interpretation as the CPU results. The
generation kernel performs 4.19 million chain steps in 0.11–0.13 ms, about 33 billion steps/s. The
lookup kernel cost scales linearly with batch size: 0.713 ms at 64 targets, 2.585 ms at 256 and
9.825 ms at 1024, i.e. roughly 10 microseconds per target with only small deviations. Each GPU
thread still executes a serial chain or suffix, so the GPU gains throughput from many independent
threads, not from making an individual chain parallel.

Two measured effects explain the gap between kernel and end-to-end time:

- The lookup kernel writes one 16-byte `TaskResult` per task back to the host. At batch 256 this is
  262,144 values (4 MiB); at batch 1024 it is 16 MiB. The measured transfer overhead grows from
  0.34 ms (1 MiB) to 1.19 ms (4 MiB) to 2.74 ms (16 MiB), an effective writeback rate of roughly
  3–6 GB/s. This makes end-to-end lookup about 1.2–1.5x the kernel time.
- The relative cost of the transfer falls as the batch grows (about 32% at batch 64, 31% at 256,
  22% at 1024), because the kernel grows faster than the fixed launch overhead. The absolute
  transfer cost still grows with the output size.

Block size (128, 256, 512) has no measurable effect: all differences are below 3% and within noise.
Each thread performs a long serial 256-step suffix, so the kernel is not occupancy-limited at this
workload; it is limited by arithmetic throughput and by the number of independent tasks.

The largest CUDA-path inefficiency is not the kernel: the host-side sort takes about 4.1 ms and is
86% of the complete table-build time (4.82 ms including the 0.39 ms generation transfer and 0.26 ms
upload). A device-side sort, or sorting the flat record array with Thrust while it is still on the
GPU, would remove most of that cost. This is the main reason the complete table-build speedup is
about 25x rather than the roughly 900x seen for the generation kernel alone.

The CUDA lookup's aggregate counts are identical to the CPU lookup (132,835 endpoint matches,
131,874 false alarms, 246 recoveries, 246 original-key matches), so the GPU implementation is
functionally consistent with the reference, including duplicate-endpoint handling and
verification.

## 9. Limitations

- The cipher is a toy mixing function, not a secure cipher; the key space is only 20 bits.
- The 20-bit key into a 32-bit ciphertext means key collisions are possible in principle. In the
  measured random-target runs every recovered key happened to equal the original key, but the
  implementation correctly accepts any verified key.
- The small `N` and `T` cause strong endpoint-image collapse and a high false-alarm rate. This is a
  property of the specified toy parameters and an interesting result, but it is not representative
  of large cryptographic rainbow tables.
- CUDA was measured on one laptop GPU (NVIDIA GeForce RTX 4050 Laptop). The exact CUDA toolkit,
  driver and `CMAKE_CUDA_ARCHITECTURES` value were not captured in the CSV, so the GPU result is
  not a portable performance claim.
- The Intel OpenMP results are specific to the hybrid 14-core laptop CPU; the efficiency drop at
  8 threads reflects the P/E core mix and SMT.
- CPU timings on the NVIDIA host were highly variable: sequential generation ranged from 135.5 to
  289.7 ms and sequential lookup from 1678 to 2672 ms across two invocations. Speedups are therefore
  reported against both a clean CPU-only baseline and the same-invocation baseline, as a range.
- The NVIDIA experiments cover only `L = 4`; the 1/2/4-table success experiment was measured on the
  Intel laptop.
- The CUDA lookup writes a 16-byte result per task, so device-to-host transfer is a visible part of
  end-to-end time (4 MiB at batch 256). A compacted result format would reduce it.
- The sequential and OpenMP table sort is serial. On the Intel CPU it is about 1% of generation; on
  the CUDA path the host sort is the dominant table-build cost (about 4.1 ms versus 0.39 ms of GPU
  generation end-to-end).
- No MPI implementation is included; the distributed-memory extension is only discussed.
- Benchmarks are short (tens to hundreds of milliseconds). The Intel medians are stable; the NVIDIA
  CPU timings are not, while the NVIDIA GPU kernel timings are stable to within about 2%.

## 10. Conclusion

All three implementations use identical mathematics and identical input data. Sequential and
OpenMP were measured on an Intel Core Ultra 5 125H laptop; sequential, OpenMP and CUDA were
measured on an NVIDIA GeForce RTX 4050 Laptop with an Intel Core i7-13700H. Sequential and OpenMP
tables match exactly in the tests, the CUDA run produced the same recovery, endpoint-match and
false-alarm counts as the CPU reference, and every reported key is verified.

Measured facts, Intel laptop:

- Generation: 61.2 ms sequential, 12.3 ms with 8 OpenMP threads (5.0x, 62% efficiency).
- Lookup: 675.1 ms sequential, 130.0 ms with 8 threads (5.2x, 65% efficiency), 246/256 random
  targets recovered.
- Recovery rises from 55.1% with one table to 96.1% with four tables, closely matching the
  theoretical approximation (55.6% and 96.1%).

Measured facts, NVIDIA host (same-host comparison only):

- Generation kernel: 0.127 ms; generation end-to-end 0.390 ms. Complete table build including the
  serial host sort and upload: 4.82 ms.
- Lookup kernel: 2.585 ms; lookup end-to-end: 3.77 ms for 256 targets.
- Complete table build is about 25x faster than the clean sequential CPU baseline and about 5.6x
  faster than the 8-thread CPU baseline. The host sort, not the kernel, is the limiting factor.
- Lookup end-to-end is about 348x faster than the clean sequential CPU baseline and about 90x
  faster than the 8-thread CPU baseline. Kernel-only speedups are about 507x and 131x.
- CUDA kernel time is stable and scales linearly with batch size; the end-to-end gap is dominated
  by writing the per-task result array back to the host.

Both phases are compute-bound at this size; endpoint binary search is cheap because the index is
cache-resident. Endpoint false alarms caused by image collapse add substantial verification work.
The main lesson is that independent chains and independent `(target, table, position)` tasks
parallelize well, while the transformations inside a single chain remain inherently sequential. On
the CPU, OpenMP delivers useful speedup but is limited by hybrid-core topology and SMT. On the GPU,
the chain work is dramatically faster, but host sorting and result writeback reduce the end-to-end
gains. No cross-machine performance claim is made: the Intel and NVIDIA numbers are reported
separately.
