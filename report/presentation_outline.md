# Three-minute presentation outline

## Slide 1 — Title and question (0:00–0:15)

**Parallel Rainbow Tables: sequential vs OpenMP vs CUDA**

One sentence: precompute chains of key transformations, store only start/endpoint, recover keys
from a known plaintext. Question: where does parallelism help, and what limits it?

## Slide 2 — Algorithm in one picture (0:15–0:45)

- Chain: `k_{i+1} = R_{l,i}(E_{k_i}(P))`, `T = 256` steps.
- Store only `(start_key, endpoint)`, 8 bytes.
- 4 tables x 4096 chains = 16,384 chains; 4.19M transformations.
- Lookup: for each target, table and assumed position, compute a candidate endpoint, binary
  search, then **verify** by regenerating the prefix and checking `E_K(P) = C`.
- Key space 20 bits, toy mixing cipher, seed `0xC0FFEE12`.

## Slide 3 — Parallelization (0:45–1:15)

- Generation: chains are independent -> one thread per chain.
- Lookup: `(target, table, position)` tasks are independent -> one thread per task.
- Inside one chain or one candidate suffix, steps are sequential.
- OpenMP: static scheduling. CUDA: one GPU thread per chain / task.
- Every implementation does the same work; no early exit; every result verified.

## Slide 4 — Measured generation (1:15–1:50)

Table: sequential 61.2 ms; OpenMP 2 threads 31.6 ms; 4 threads 18.3 ms; 8 threads 12.3 ms.

- Speedup 3.34x at 4 threads (83% efficiency), 5.0x at 8 threads (62%).
- Compute-bound: 4.19M steps, about 14.6 ns per step.
- Sort ~0.7 ms, about 1%.
- Hybrid CPU (4 P + 8 E cores, SMT) explains the efficiency drop.

## Slide 5 — Measured lookup (1:50–2:15)

Table: sequential 675 ms; OpenMP 8 threads 130 ms (5.2x, 65% efficient).

- 246/256 random targets recovered (96.1%).
- 100% on targets taken from real chain positions.
- 132,835 endpoint matches, almost all false alarms; verification is required.
- Lookup is also compute-bound here: the endpoint index is only 32 KiB per table and fits in
  cache. The chain suffix and verification dominate.

## Slide 6 — Coverage and merging (2:15–2:35)

- One table recovers 55.1%, two 78.9%, four 96.1%.
- Theory (chain-merging recurrence) predicts 55.6%, 80.3%, 96.1% — close agreement.
- 4096 chains reach only ~2700 distinct endpoints: the composed reduction/encryption function has
  a collapsed image, so duplicates and false alarms are common. This is a property of the toy
  parameters, not a bug.
- `M x T = N` does not imply full coverage.

## Slide 7 — CUDA, limitations and takeaway (2:35–3:00)

- CUDA source is complete and portable: one thread per chain, one per lookup task, device binary
  search, verification, kernel and end-to-end timing, measured table upload.
- **Not benchmarked**: this machine has no NVIDIA GPU and no CUDA toolkit. No GPU number is claimed.
  Run `scripts/run_cuda_benchmarks.sh` on an NVIDIA host, with the CPU code compiled there for a
  fair comparison.
- Takeaway: independent chains and tasks parallelize almost linearly on CPU, while each chain's
  internal dependency and the endpoint false alarms limit the achievable gain.

## Speaker notes

- Keep the algorithm slide short; the audience needs only the chain, the stored pair and the
  verification rule.
- Emphasize that sequential and OpenMP tables match exactly (tests) and that no recovered key is
  reported without verifying `E_K(P) = C`.
- State clearly which numbers are measured and that CUDA is unmeasured.
- If asked about MPI: independent chains fit distributed execution, but input distribution and
  result collection add communication cost; it targets multiple nodes, not a faster single node.
