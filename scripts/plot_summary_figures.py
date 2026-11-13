#!/usr/bin/env python3
"""Figures used only by the short summary report.

They are derived from the same curated CSV files as the technical report; no
new measurements are introduced.
"""
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results_nvidia", "curated", "raw")
OUT = os.path.join(ROOT, "report", "figures")


def load(name):
    with open(os.path.join(RAW, name), newline="") as handle:
        return list(csv.DictReader(handle))


def median(rows, key, **filters):
    values = []
    for row in rows:
        if all(str(row.get(k, "")) == str(v) for k, v in filters.items()):
            value = row.get(key, "")
            if value not in ("", None):
                values.append(float(value))
    return statistics.median(values)


def batch_row(rows, batch):
    return [row for row in rows if row["batch_size"] == str(batch)
            and row["block_size"] == "256" and row["operation"] == "lookup"]


def cuda_batch_scaling():
    full = load("benchmark_4t_1794323920.csv")
    b64 = load("cuda_4t_1794323966.csv")
    b256 = load("cuda_4t_1794323967.csv") + full
    b1024 = load("cuda_4t_1794323967_1.csv")

    batches = [64, 256, 1024]
    sources = [b64, b256, b1024]
    kernel = [median(batch_row(rows, batch), "kernel_time_ms") for rows, batch in zip(sources, batches)]
    end_to_end = [median(batch_row(rows, batch), "end_to_end_time_ms")
                  for rows, batch in zip(sources, batches)]

    positions = list(range(len(batches)))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(positions, kernel, "o-", label="Kernel only", color="#2E7D32", linewidth=2)
    ax.plot(positions, end_to_end, "s-", label="End-to-end", color="#C62828", linewidth=2)
    for index, (x, y) in enumerate(zip(positions, kernel)):
        offset = (14, -4) if index == 0 else (0, -16)
        align = "left" if index == 0 else "center"
        ax.annotate("{:.3f}".format(y), (x, y), textcoords="offset points",
                    xytext=offset, ha=align, fontsize=9)
    for x, y in zip(positions, end_to_end):
        ax.annotate("{:.3f}".format(y), (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_ylim(0, max(end_to_end) * 1.16)
    ax.set_xlim(-0.35, len(batches) - 0.65)
    ax.set_xlabel("Targets per lookup batch")
    ax.set_ylabel("Time (ms)")
    ax.set_title("CUDA lookup time versus batch size (block 256)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cuda_batch_scaling.png"), dpi=170)
    plt.close(fig)


def bottleneck_breakdown():
    full = load("benchmark_4t_1794323920.csv")
    b256 = load("cuda_4t_1794323967.csv") + full

    gen_kernel = median(full, "kernel_time_ms", mode="cuda", operation="generate",
                        block_size="256")
    gen_e2e = median(full, "end_to_end_time_ms", mode="cuda", operation="generate",
                     block_size="256")
    sort_ms = median(full, "sort_time_ms", mode="cuda", operation="generate",
                     block_size="256")
    upload_ms = median(full, "upload_time_ms", mode="cuda", operation="generate",
                       block_size="256")
    gen_transfer = gen_e2e - gen_kernel

    lookup_kernel = median(b256, "kernel_time_ms", mode="cuda", operation="lookup",
                           block_size="256", batch_size="256")
    lookup_e2e = median(b256, "end_to_end_time_ms", mode="cuda", operation="lookup",
                        block_size="256", batch_size="256")
    lookup_transfer = lookup_e2e - lookup_kernel

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    rows = ["Lookup\n(256 targets)", "Table build\n(generation)"]
    kernel = [lookup_kernel, gen_kernel]
    transfer = [lookup_transfer, gen_transfer]
    sort = [0.0, sort_ms]
    upload = [0.0, upload_ms]

    ax.barh(rows, kernel, color="#2E7D32", label="GPU kernel")
    ax.barh(rows, transfer, left=kernel, color="#1565C0", label="Host/device transfer")
    ax.barh(rows, sort, left=[k + t for k, t in zip(kernel, transfer)],
            color="#EF6C00", label="CPU sort")
    ax.barh(rows, upload, left=[k + t + s for k, t, s in zip(kernel, transfer, sort)],
            color="#6A1B9A", label="Table upload")

    ax.text(sort_ms * 0.5 + kernel[1] + transfer[1], 1,
            "4.171 ms\n86.5%", ha="center", va="center", color="white",
            fontsize=10, fontweight="bold")
    ax.text(kernel[0] * 0.5, 0, "2.585", ha="center", va="center", color="white",
            fontsize=9)
    ax.text(kernel[0] + transfer[0] * 0.5, 0, "1.186", ha="center", va="center",
            color="white", fontsize=9)

    ax.set_xlabel("Time (ms)")
    ax.set_title("Measured time breakdown on the NVIDIA host (block 256)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4,
              fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "bottleneck_breakdown.png"), dpi=170)
    plt.close(fig)


def time_comparison():
    full = load("benchmark_4t_1794323920.csv")
    b256 = load("cuda_4t_1794323967.csv") + full

    labels = ["Sequential", "OpenMP 8", "CUDA e2e"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    gen = [
        median(full, "generation_time_ms", mode="sequential", operation="generate"),
        median(full, "generation_time_ms", mode="openmp", operation="generate", thread_count="8"),
        median(full, "end_to_end_time_ms", mode="cuda", operation="generate", block_size="256"),
    ]
    lookup = [
        median(full, "lookup_time_ms", mode="sequential", operation="lookup"),
        median(full, "lookup_time_ms", mode="openmp", operation="lookup", thread_count="8"),
        median(b256, "end_to_end_time_ms", mode="cuda", operation="lookup", block_size="256",
               batch_size="256"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True)
    base = 0.05
    for ax, values, title in zip(axes, [gen, lookup],
                                 ["Generation (chain only)", "Lookup (batch 256)"]):
        bars = ax.bar(labels, [v - base for v in values], bottom=base, color=colors)
        ax.set_yscale("log")
        ax.set_ylim(base, max(values) * 4.0)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9)
        for bar, value in zip(bars, values):
            label = "{:.0f}".format(value) if value >= 100 else (
                "{:.1f}".format(value) if value >= 10 else "{:.2f}".format(value))
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, value),
                        textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    axes[0].set_ylabel("Time (ms, log scale)")
    fig.suptitle("Measured time on the same NVIDIA host (RTX 4050 Laptop)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, "time_comparison.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cuda_batch_scaling()
    bottleneck_breakdown()
    time_comparison()
    print("Wrote figures to " + OUT)
