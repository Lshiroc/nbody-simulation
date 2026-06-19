"""
Generates three figures from benchmark results:
  Fig 1 — avg step time vs N for all implementations (log-log)
  Fig 2 — bh-gpu per-step breakdown by component (stacked bar, avg per N)
  Fig 3 — speedup of every impl relative to brute-force CPU baseline

Run from the project root:
    python3 plot_results.py
Saves PNGs into results/.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import os

RESULTS = "results"
os.makedirs(RESULTS, exist_ok=True)

LABEL = {
    "cpu":       "CPU Brute-force O(n²)",
    "bh-cpu":    "CPU Barnes-Hut O(n log n)",
    "gpu-naive": "GPU Naive O(n²)",
    "gpu-tiled": "GPU Tiled O(n²)",
    "bh-gpu":    "GPU Barnes-Hut",
}
COLOR = {
    "cpu":       "#555555",
    "bh-cpu":    "#2196F3",
    "gpu-naive": "#FF5722",
    "gpu-tiled": "#FF9800",
    "bh-gpu":    "#4CAF50",
}

# load summary
summary = pd.read_csv(f"{RESULTS}/summary.csv")
summary["n"] = summary["n"].astype(int)

# Figure 1: time vs N (log-log)
fig1, ax1 = plt.subplots(figsize=(8, 5))

order = ["cpu", "bh-cpu", "gpu-naive", "gpu-tiled", "bh-gpu"]
for impl in order:
    df = summary[summary["impl"] == impl].sort_values("n")
    ax1.plot(df["n"], df["avg_step_ms"],
             marker="o", label=LABEL[impl], color=COLOR[impl])

ax1.set_xscale("log", base=2)
ax1.set_yscale("log")
ax1.set_xlabel("Number of Particles (N)")
ax1.set_ylabel("Avg Step Time (ms)")
ax1.set_title("N-Body: Step Time vs N (all implementations)")
ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax1.legend()
ax1.grid(True, which="both", linestyle="--", alpha=0.4)
fig1.tight_layout()
fig1.savefig(f"{RESULTS}/fig1_time_vs_n.png", dpi=150)
print("Saved fig1_time_vs_n.png")

# Figure 2: bh-gpu breakdown (stacked bar per N)
bh = pd.read_csv(f"{RESULTS}/bh-gpu.csv")
bh["n"] = bh["n"].astype(int)
components = ["tree_build_ms", "h2d_ms", "force_ms", "motion_ms", "d2h_ms"]
comp_labels = ["Tree Build (CPU)", "H2D Copy", "Force Kernel", "Motion Kernel", "D2H Copy"]
comp_colors = ["#9E9E9E", "#FF9800", "#4CAF50", "#2196F3", "#9C27B0"]

avg_breakdown = bh.groupby("n")[components].mean().reset_index().sort_values("n")

fig2, ax2 = plt.subplots(figsize=(8, 5))
x = np.arange(len(avg_breakdown))
bottoms = np.zeros(len(avg_breakdown))

for col, label, color in zip(components, comp_labels, comp_colors):
    vals = avg_breakdown[col].values
    ax2.bar(x, vals, bottom=bottoms, label=label, color=color)
    bottoms += vals

ax2.set_xticks(x)
ax2.set_xticklabels([f"{n:,}" for n in avg_breakdown["n"]])
ax2.set_xlabel("Number of Particles (N)")
ax2.set_ylabel("Avg Time per Step (ms)")
ax2.set_title("GPU Barnes-Hut: Step Time Breakdown by Component")
ax2.legend()
ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
fig2.tight_layout()
fig2.savefig(f"{RESULTS}/fig2_bh_gpu_breakdown.png", dpi=150)
print("Saved fig2_bh_gpu_breakdown.png")

# Figure 3: speedup vs CPU brute-force baseline
cpu_base = summary[summary["impl"] == "cpu"][["n", "avg_step_ms"]].rename(
    columns={"avg_step_ms": "base_ms"}
)

fig3, ax3 = plt.subplots(figsize=(8, 5))
impls_no_cpu = ["bh-cpu", "gpu-naive", "gpu-tiled", "bh-gpu"]

for impl in impls_no_cpu:
    df = summary[summary["impl"] == impl].sort_values("n")
    merged = df.merge(cpu_base, on="n", how="inner")
    merged["speedup"] = merged["base_ms"] / merged["avg_step_ms"]
    ax3.plot(merged["n"], merged["speedup"],
             marker="o", label=LABEL[impl], color=COLOR[impl])

ax3.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="CPU baseline (1×)")
ax3.set_xscale("log", base=2)
ax3.set_xlabel("Number of Particles (N)")
ax3.set_ylabel("Speedup vs CPU Brute-force")
ax3.set_title("Speedup Relative to CPU Brute-force Baseline")
ax3.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax3.legend()
ax3.grid(True, which="both", linestyle="--", alpha=0.4)
fig3.tight_layout()
fig3.savefig(f"{RESULTS}/fig3_speedup.png", dpi=150)
print("Saved fig3_speedup.png")

plt.show()
