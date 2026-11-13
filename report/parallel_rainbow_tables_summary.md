---
title: "Parallel Rainbow Tables"
subtitle: "Sequential, OpenMP and CUDA --- concise project report"
date: "November 2026"
header-includes:
  - \usepackage{float}
  - \usepackage{graphicx}
---

<!-- Build: pandoc parallel_rainbow_tables_summary.md -o parallel_rainbow_tables_summary.pdf --pdf-engine=xelatex -V geometry:margin=2.0cm -V fontsize=10pt -->

# 1. Application: known-plaintext key recovery

Rainbow tables trade memory for precomputation. For a fixed plaintext $P$, a key $K$ produces the
ciphertext $C = E_K(P)$. During recovery we know $P$ and $C$ and want a key $K'$ with
$E_{K'}(P) = C$. Instead of testing every key during recovery, the table stores short summaries of
many chains:
$$
k_{i+1} = R_{\ell,i}\!\left(E_{k_i}(P)\right), \qquad i = 0,\dots,T-1 .
$$
Only the first and last key of each chain are stored, 8 bytes per chain. With $L=4$ tables of
$M=4096$ chains, the table holds $L M = 16{,}384$ pairs (128 KiB) instead of
$LMT = 4{,}194{,}304$ keys (16 MiB). This is the time--memory trade-off: more chains or tables
improve coverage, at the cost of storage and lookup work.

The workflow is:

1. Generate $L M$ chains from globally unique starting keys.
2. Store each chain as a `(start_key, endpoint)` record.
3. Sort each table by endpoint.
4. Given a target ciphertext, compute candidate endpoints for every table and assumed position.
5. Find endpoint matches by binary search, regenerate the candidate prefix, and verify
   $E_K(P) = C$. Only verified keys are reported.

**Monte Carlo clarification.** For a fixed seed and dataset the algorithm is deterministic. The
*recovery-rate experiment* is Monte Carlo-style: it samples random target keys, performs the full
lookup, and counts verified recoveries. Repeated trials estimate the probability that a random key
is covered by the precomputed tables; the Rainbow Table algorithm itself is not a Monte Carlo
algorithm.

| Parameter | Value |
|---|---:|
| Keyspace | $N = 2^{20} = 1{,}048{,}576$ |
| Chain length | $T = 256$ |
| Chains per table | $M = 4096$ |
| Tables | $L = 4$ |
| Total chains | $LM = 16{,}384$ |
| Total transformations | $LMT = 4{,}194{,}304$ |
| Plaintext | `0x12345678` |
| Master seed | `0xC0FFEE12` |
| Lookup batch | 256 random targets |

# 2. Parallelism: what is parallelized

## Generation

Every chain is independent, but the 256 transformations inside one chain are sequential: each key
depends on the previous key. OpenMP distributes the 16,384 chains over the CPU threads with
`parallel for` and static scheduling. Each thread completes a chain, writes exactly one output
record, and takes the next assigned chain. CUDA uses one GPU thread per chain; each GPU thread runs
its own 256 steps sequentially. Parallelism is across chains, never inside a chain.

## Lookup

Each target has $L \times T = 4 \times 256 = 1024$ independent candidate tasks, one for each
table and assumed chain position. For a benchmark batch of 256 targets this gives
$$
256 \times 4 \times 256 = 262{,}144
$$
independent tasks. OpenMP distributes these tasks across CPU threads; CUDA assigns them to GPU
threads. Every task performs its suffix computation sequentially, searches the sorted endpoints,
and verifies any matching records. The batch of 256 is a benchmark choice to expose enough GPU
parallelism, not a requirement of the algorithm.

## Communication and synchronization

Generation workers need their chain indices, shared read-only parameters, and a private output
record; no chain talks to another chain. Lookup workers need read-only tables and target
ciphertexts and write their own task result. OpenMP uses shared memory, so there is no explicit
message passing. CUDA needs host-to-device input/table transfers before the kernel and
device-to-host result transfers afterwards, with synchronization before results are consumed. The
workload is largely embarrassingly parallel; synchronization is only needed at phase boundaries.

# 3. Computational models

The **sequential C++** implementation is the correctness reference. **OpenMP** is a natural fit for
a shared-memory multicore CPU: chains and lookup tasks are independent and can be distributed with
little overhead. **CUDA** exploits the same independence at a much larger scale: thousands of GPU
threads run separate chains or candidate tasks, while each individual chain remains serial. MPI is
a possible distributed-memory extension: chains, tables, or lookup tasks would be partitioned
across processes and the required inputs and results communicated. It was not implemented and is
not claimed to be slower; it targets multiple nodes rather than one node.

CPU and CUDA timings must be compared on the same host. The NVIDIA rows below come from an
RTX 4050 Laptop GPU with an Intel i7-13700H CPU. A clean CPU-only invocation and the
same-invocation CPU baseline are both shown because CPU timings on that laptop were variable.

\begin{table}[H]
\centering
\small
\begin{tabular}{lrrrr}
\hline
Metric (same NVIDIA host) & CPU-only seq. & Same-run seq. & OpenMP 8 & CUDA block 256 \\
\hline
Generation, chain only (ms) & 118.71 & 285.26 & 24.50 & 0.390 e2e / 0.127 kernel \\
Complete table build (ms) & 120.15 & 288.79 & 26.86 & 4.82 \\
Lookup, batch 256 (ms) & 1311.53 & 2380.47 & 338.12 & 3.77 e2e / 2.585 kernel \\
\hline
\end{tabular}
\caption{Measured CPU and CUDA times on the same NVIDIA host. CUDA values separate end-to-end (e2e) and kernel-only time.}
\end{table}

The GPU kernel alone is extremely fast, but the complete generation pipeline is limited by CPU-side
sorting, and the complete lookup pipeline includes device-to-host result transfer. End-to-end
lookup is about 348--631$\times$ faster than the clean/same-run sequential CPU baselines and about
$90\times$ faster than the 8-thread CPU baseline. The complete table build is about $25\times$
faster than the clean sequential baseline and about $5.6\times$ faster than the 8-thread CPU.

\begin{figure}[H]
\centering
\includegraphics[width=0.74\textwidth]{figures/time_comparison.png}
\caption{Measured phase time on the same NVIDIA host for sequential, 8-thread OpenMP and CUDA (end-to-end). CUDA kernel-only times are 0.127 ms for generation and 2.585 ms for lookup. The logarithmic axis keeps all three implementations visible.}
\end{figure}

# 4. Performance analysis

## CPU and OpenMP

On the Intel Core Ultra 5 125H laptop, generation falls from 61.2 ms sequential to 12.3 ms with
8 OpenMP threads (5.0$\times$), and lookup from 675.1 ms to 130.0 ms (5.2$\times$). Efficiency is
close to 1 up to 2 threads and falls to about 0.62 (generation) and 0.65 (lookup) at 8 threads.
The CPU is hybrid (4 performance, 8 efficiency, 2 low-power efficiency cores, with SMT), so the
last threads add less throughput; short benchmark runs and frequency changes also contribute.

\begin{figure}[H]
\centering
\includegraphics[width=0.56\textwidth]{../results/plots/openmp_speedup.png}
\caption{OpenMP speedup versus thread count.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.56\textwidth]{../results/plots/openmp_efficiency.png}
\caption{OpenMP parallel efficiency versus thread count.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.56\textwidth]{../results/plots/success_vs_tables.png}
\caption{Measured recovery rate versus the number of tables for 256 random targets. The dashed line is the theoretical approximation $1-(1-P_{\mathrm{table}})^L$.}
\end{figure}

On the Intel laptop, recovery rises from 55.1% with one table to 78.9% with two and 96.1% with four, close to the
theoretical approximation (55.6%, 80.3%, 96.1%). This is the Monte Carlo estimate of coverage.
More tables improve recovery probability, but each additional table also adds $T$ candidate tasks
per target and therefore lookup work.

## CUDA generation

The generation kernel takes 0.11--0.13 ms for all 4.19 million transformations (about
33 billion steps/s), but the complete table build takes 4.82 ms. The measured breakdown is:
GPU kernel 0.127 ms, host/device transfer 0.263 ms, CPU sort 4.171 ms, and table upload 0.263 ms.
The serial host sort is 86.5% of the complete build, so the generation pipeline is CPU-side
processing-bound rather than GPU-compute-bound. Sorting the records on the device (for example with
Thrust) could remove most of this cost, but it is not implemented here.

**Estimated improvement: device-side sorting.** The 4.171 ms host sort is the largest component.
If the generated records stayed on the GPU, were sorted there (for example with Thrust), and the
sorted records were kept on the device for lookup, the device-to-host record copy and the table
upload would disappear. A conservative projection is:

\begin{table}[H]
\centering
\small
\begin{tabular}{lrr}
\hline
Step & Current (measured) & GPU-sorted (estimated) \\
\hline
Generation kernel & 0.127 ms & 0.127 ms \\
Host/device transfer & 0.263 ms & $\approx$0.13 ms (H2D starts only) \\
Sort & 4.171 ms (CPU) & $\approx$0.15 ms (device sort) \\
Table upload & 0.263 ms & 0 ms (records stay on GPU) \\
\hline
Complete table build & 4.824 ms & $\approx$0.41 ms \\
\hline
\end{tabular}
\caption{Estimated effect of replacing the host sort with a device-side sort. Current values are measured; the GPU-sorted column is a projection and was not implemented or benchmarked.}
\end{table}
This would reduce the complete table build by roughly $12\times$ (to about 0.4 ms), but the estimate
excludes one-time Thrust/library setup and assumes the sorted records remain on the GPU. It must be
validated by an actual implementation.

\begin{figure}[H]
\centering
\includegraphics[width=0.72\textwidth]{figures/bottleneck_breakdown.png}
\caption{Measured CUDA time breakdown at block 256. The host sort dominates the table build; the lookup bar is dominated by the kernel, with a visible result-transfer component.}
\end{figure}

## CUDA lookup

Lookup kernel time scales almost linearly with batch size: 0.713 ms at 64 targets, 2.585 ms at 256,
and 9.825 ms at 1024. End-to-end time is 1.051, 3.770 and 12.570 ms respectively. The extra time
comes mainly from writing one 16-byte result per task back to the host: 1 MiB at batch 64, 4 MiB at
256 and 16 MiB at 1024. Kernel time is compute-bound; end-to-end time has a growing
data-transfer component.

\begin{figure}[H]
\centering
\includegraphics[width=0.68\textwidth]{figures/cuda_batch_scaling.png}
\caption{CUDA lookup kernel and end-to-end time versus batch size at block 256.}
\end{figure}

Block sizes of 128, 256 and 512 give almost the same result. At block 256 the lookup kernel is
2.585 ms and end-to-end is 3.770 ms; the block-size differences are below 3% and within noise. Each
thread executes a long serial suffix and there are many independent tasks, so the kernel is not
limited by block size or occupancy at this workload.

## Recovery accuracy

CUDA and CPU lookup produced identical aggregate results for the 256-target batch: 132,835
endpoint matches, 131,874 false alarms, 246 successful recoveries, and all 246 recovered keys
matched the original keys. The high false-alarm count follows from the toy parameters: with
$M=4096$ chains the final column contains only about 2700 distinct endpoints, so endpoint matches
are common and verification is essential. The agreement between CPU and CUDA supports the
correctness of the GPU implementation.

# 5. Roofline and bottleneck classification

A quantitative Roofline plot is not justified with the available data. It would require verified
peak FP32/INT throughput and memory bandwidth for the exact GPU, plus per-kernel operation counts
and DRAM/L2 traffic from a profiler (for example Nsight Compute). Those measurements were not
collected, and inventing hardware limits or operation counts would make the plot meaningless.

\begin{table}[H]
\centering
\small
\begin{tabular}{p{3.4cm}p{7.4cm}p{4.2cm}}
\hline
Phase & Measured evidence & Classification \\
\hline
CPU generation & 4.19M steps in 61.2 ms (68.5M steps/s); little memory traffic & compute-bound \\
CPU lookup & $5.2\times$ at 8 threads; 128 KiB endpoint index is cache-resident; suffix and verification dominate & compute-bound \\
CUDA gen. kernel & 0.127 ms for 4.19M steps; block size has no measurable effect & compute/throughput-bound \\
CUDA table build & 4.171 ms host sort out of 4.82 ms total & CPU-side processing \\
CUDA lookup e2e & 1.186 ms transfer out of 3.77 ms; transfer grows with batch & partly transfer-bound \\
\hline
\end{tabular}
\caption{Evidence-based bottleneck classification.}
\end{table}

CPU sorting and host/device transfers are pipeline overheads that a conventional GPU Roofline
plot does not capture. A proper analysis would add profiler counters for achieved occupancy,
instruction mix, and DRAM/L2 bytes, then place the kernel-only generation and lookup points on the
Roofline separately from the host-side stages.

# 6. Limitations and conclusion

**Limitations.** The cipher is a toy mixing function and the key space is only 20 bits. The small
$N$ and $T$ cause strong endpoint-image collapse and many false alarms, so the results are not
representative of large cryptographic tables. CUDA was measured on one laptop GPU; the exact CUDA
toolkit, driver and build architecture were not recorded, so the GPU result is not a portable
performance claim. CPU timings on the NVIDIA laptop varied substantially between runs; speedups are
therefore reported as ranges against two baselines. The $L=1,2,4$ success experiment was measured
on the Intel laptop, not on the GPU host.

**Which model fits best?** OpenMP is the simplest and most predictable choice for a shared-memory
CPU: it scales well up to the available performance cores, with nearly linear speedup to 4 threads
and about $5\times$ at 8 threads. CUDA is the better fit for raw chain and lookup throughput: the
GPU generation kernel and lookup kernel are hundreds of times faster than sequential CPU code on
the same host. For the *complete* pipeline, however, CUDA's advantage is reduced by CPU-side
sorting in table construction and by device-to-host result transfer in lookup. The best end-to-end
result therefore requires keeping more of the pipeline on the GPU, not only parallelizing the
chain arithmetic.
