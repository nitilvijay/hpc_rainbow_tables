#!/usr/bin/env python3
"""Build the required report figures from raw benchmark CSV files."""
import argparse
import csv
import glob
import math
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_rows(directory):
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        with open(path, newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def number(row, key):
    value = row.get(key, "")
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def median(rows, key):
    values = [number(row, key) for row in rows]
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def select(rows, **filters):
    result = []
    for row in rows:
        ok = True
        for key, wanted in filters.items():
            if str(row.get(key, "")) != str(wanted):
                ok = False
                break
        if ok:
            result.append(row)
    return result


def pick_max_threads(rows):
    threads = [int(row["thread_count"]) for row in rows
               if row.get("thread_count") not in ("", None)]
    return max(threads) if threads else None


def pick_block(rows):
    blocks = [int(row["block_size"]) for row in rows
              if row.get("block_size") not in ("", None)]
    if not blocks:
        return None
    return 256 if 256 in blocks else blocks[0]


def missing_figure(path, title, message):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_time(rows, path, title, value_key, ylabel):
    generate_rows = [row for row in rows if row["operation"] == "generate"]
    lookup_rows = [row for row in rows if row["operation"] == "lookup"]
    pool = generate_rows if value_key == "generation_time_ms" else lookup_rows
    pool = [row for row in pool if row["table_count"] == "4" and row["batch_size"] == "256"]
    if value_key != "generation_time_ms":
        pool = [row for row in pool if row["target_mode"] == "random"]

    labels, values, colors = [], [], []
    seq = median([row for row in pool if row["mode"] == "sequential"], value_key)
    if seq is not None:
        labels.append("Sequential CPU")
        values.append(seq)
        colors.append("#4C72B0")

    omp_pool = [row for row in pool if row["mode"] == "openmp"]
    threads = pick_max_threads(omp_pool)
    if threads is not None:
        omp = median([row for row in omp_pool if int(row["thread_count"]) == threads], value_key)
        if omp is not None:
            labels.append("OpenMP ({} threads)".format(threads))
            values.append(omp)
            colors.append("#DD8452")

    cuda_pool = [row for row in pool if row["mode"] == "cuda"]
    block = pick_block(cuda_pool)
    if block is not None:
        gpu = median([row for row in cuda_pool if int(row["block_size"]) == block], value_key)
        if gpu is not None:
            labels.append("CUDA (block {})".format(block))
            values.append(gpu)
            colors.append("#55A868")

    if not values:
        missing_figure(path, title, "No measurements for this configuration.")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, "{:.2f}".format(value),
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def openmp_scaling(rows, path_speedup, path_efficiency):
    gen_rows = [row for row in rows if row["mode"] == "openmp"
                and row["operation"] == "generate" and row["table_count"] == "4"
                and row["batch_size"] == "256"]
    lookup_rows = [row for row in rows if row["mode"] == "openmp"
                   and row["operation"] == "lookup" and row["table_count"] == "4"
                   and row["batch_size"] == "256" and row["target_mode"] == "random"]
    seq_gen = median([row for row in rows if row["mode"] == "sequential"
                      and row["operation"] == "generate" and row["table_count"] == "4"
                      and row["batch_size"] == "256"], "generation_time_ms")
    seq_lookup = median([row for row in rows if row["mode"] == "sequential"
                         and row["operation"] == "lookup" and row["table_count"] == "4"
                         and row["batch_size"] == "256"
                         and row["target_mode"] == "random"], "lookup_time_ms")
    if not gen_rows or seq_gen is None:
        missing_figure(path_speedup, "OpenMP speedup", "No OpenMP generation measurements.")
        missing_figure(path_efficiency, "OpenMP efficiency", "No OpenMP generation measurements.")
        return

    threads = sorted({int(row["thread_count"]) for row in gen_rows + lookup_rows})
    gen_speedup, lookup_speedup = [], []
    for thread in threads:
        omp_gen = median([row for row in gen_rows if int(row["thread_count"]) == thread],
                         "generation_time_ms")
        gen_speedup.append(seq_gen / omp_gen if omp_gen else None)
        omp_lookup = median([row for row in lookup_rows if int(row["thread_count"]) == thread],
                            "lookup_time_ms")
        lookup_speedup.append(seq_lookup / omp_lookup
                              if (seq_lookup is not None and omp_lookup) else None)

    gen_points = [(thread, value) for thread, value in zip(threads, gen_speedup)
                  if value is not None]
    lookup_points = [(thread, value) for thread, value in zip(threads, lookup_speedup)
                     if value is not None]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p[0] for p in gen_points], [p[1] for p in gen_points], "o-", label="Generation")
    if lookup_points:
        ax.plot([p[0] for p in lookup_points], [p[1] for p in lookup_points], "s-",
                label="Lookup")
    ax.plot(threads, threads, "k--", alpha=0.5, label="Linear reference")
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Speedup S = T_sequential / T_parallel")
    ax.set_title("OpenMP speedup versus thread count")
    ax.set_xticks(threads)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_speedup, dpi=150)
    plt.close(fig)

    gen_eff = [(thread, value / thread) for thread, value in gen_points]
    lookup_eff = [(thread, value / thread) for thread, value in lookup_points]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p[0] for p in gen_eff], [p[1] for p in gen_eff], "o-", label="Generation")
    if lookup_eff:
        ax.plot([p[0] for p in lookup_eff], [p[1] for p in lookup_eff], "s-", label="Lookup")
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Efficiency E = S / P")
    ax.set_title("OpenMP parallel efficiency versus thread count")
    ax.set_xticks(threads)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_efficiency, dpi=150)
    plt.close(fig)


def cuda_kernel_vs_e2e(rows, path):
    cuda_rows = [row for row in rows if row["mode"] == "cuda"
                 and row["operation"] == "lookup" and row["table_count"] == "4"]
    blocks = sorted({int(row["block_size"]) for row in cuda_rows
                     if row.get("block_size") not in ("", None)})
    if not blocks:
        missing_figure(path, "CUDA kernel time versus end-to-end time",
                       "CUDA was not built or no GPU was available.\n"
                       "Run scripts/run_cuda_benchmarks.sh on an NVIDIA host.")
        return

    kernel = [median([row for row in cuda_rows if int(row["block_size"]) == block],
                     "kernel_time_ms") for block in blocks]
    end_to_end = [median([row for row in cuda_rows if int(row["block_size"]) == block],
                         "end_to_end_time_ms") for block in blocks]
    if any(value is None for value in kernel + end_to_end):
        missing_figure(path, "CUDA kernel time versus end-to-end time",
                       "CUDA rows are missing kernel or end-to-end timings.")
        return
    x = range(len(blocks))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([value - width / 2 for value in x], kernel, width, label="Kernel", color="#55A868")
    ax.bar([value + width / 2 for value in x], end_to_end, width, label="End-to-end",
           color="#C44E52")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["block {}".format(block) for block in blocks])
    ax.set_ylabel("Time (ms)")
    ax.set_title("CUDA lookup: kernel time versus end-to-end time")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def theoretical_coverage(keyspace, chains_per_table, chain_length):
    m = float(chains_per_table)
    product = 1.0
    for _ in range(chain_length):
        product *= (1.0 - m / keyspace)
        m = keyspace * (1.0 - math.exp(-m / keyspace))
    return 1.0 - product


def success_vs_tables(rows, path):
    lookup_rows = [row for row in rows if row["mode"] == "sequential"
                   and row["operation"] == "lookup" and row["target_mode"] == "random"
                   and row["batch_size"] == "256"]
    grouped = defaultdict(list)
    for row in lookup_rows:
        grouped[int(row["table_count"])].append(float(row["success_rate"]))
    if not grouped:
        missing_figure(path, "Recovery success versus number of tables",
                       "No random-target lookup measurements.")
        return

    tables = sorted(grouped)
    measured = [statistics.median(grouped[table]) * 100.0 for table in tables]

    key_row = lookup_rows[0]
    keyspace = float(key_row["keyspace_size"])
    chains = float(key_row["chains_per_table"])
    chain_length = int(key_row["chain_length"])
    per_table = theoretical_coverage(keyspace, chains, chain_length)
    all_tables = sorted({int(row["table_count"]) for row in rows})
    theoretical = [100.0 * (1.0 - (1.0 - per_table) ** table) for table in all_tables]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tables, measured, "o-", label="Measured (sequential, median)")
    ax.plot(all_tables, theoretical, "k--", alpha=0.6,
            label="Approximation 1-(1-P_table)^L")
    ax.set_xlabel("Number of rainbow tables L")
    ax.set_ylabel("Recovery success rate (%)")
    ax.set_title("Recovery success rate versus number of tables (256 random targets)")
    ax.set_xticks(all_tables)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_summary(rows):
    print("\nMedian times (ms)")
    print("{:<9} {:<8} {:<7} {:>2} {:>5} {:>5} {:>6} {:>5} {:>12} {:>12} {:>10}".format(
        "mode", "operation", "target", "L", "batch", "thr", "block", "success",
        "generation", "lookup", "kernel"))
    groups = defaultdict(list)
    for row in rows:
        key = (row["mode"], row["operation"], row["target_mode"], row["table_count"],
               row["batch_size"], row.get("thread_count", ""), row.get("block_size", ""))
        groups[key].append(row)
    for key in sorted(groups):
        mode, operation, target_mode, tables, batch, thread, block = key
        gen = median(groups[key], "generation_time_ms")
        lookup = median(groups[key], "lookup_time_ms")
        kernel = median(groups[key], "kernel_time_ms")
        success = median(groups[key], "success_rate")

        def fmt(value, digits=2):
            return "-" if value is None else ("{:.2f}".format(value) if digits else
                                              "{:.0f}".format(value))

        print("{:<9} {:<8} {:<7} {:>2} {:>5} {:>5} {:>5} {:>6} {:>12} {:>12} {:>10}".format(
            mode, operation, target_mode, tables, batch, thread, block,
            "-" if success is None else "{:.2f}%".format(100.0 * success),
            fmt(gen), fmt(lookup), fmt(kernel)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/raw")
    parser.add_argument("--output", default="results/plots")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    rows = load_rows(args.input)
    if not rows:
        raise SystemExit("no CSV files found in " + args.input)

    bar_time(rows, os.path.join(args.output, "generation_time.png"),
             "Table generation time (4 tables, 4096 chains/table, T=256)",
             "generation_time_ms", "Time (ms)")
    bar_time(rows, os.path.join(args.output, "lookup_time.png"),
             "Lookup time (256 random targets, 4 tables)",
             "lookup_time_ms", "Time (ms)")
    openmp_scaling(rows,
                   os.path.join(args.output, "openmp_speedup.png"),
                   os.path.join(args.output, "openmp_efficiency.png"))
    cuda_kernel_vs_e2e(rows, os.path.join(args.output, "cuda_kernel_vs_e2e.png"))
    success_vs_tables(rows, os.path.join(args.output, "success_vs_tables.png"))
    print_summary(rows)
    print("\nFigures written to " + args.output)


if __name__ == "__main__":
    main()
