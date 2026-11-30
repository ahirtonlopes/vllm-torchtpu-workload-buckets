#!/usr/bin/env python3
"""Process diagrams for the article. Needs matplotlib and pandas (reads results/*.csv)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "src"))
import buckets as B

out = root / "docs" / "img"; out.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
TINT = {BLUE: "#e6effb", ORANGE: "#fcebe3", AQUA: "#e1f5ed", GRAY: "#efeeea"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def canvas(w, h, title=None):
    fig, ax = plt.subplots(figsize=(7.4, 7.4 * h / w), dpi=150, facecolor=BG)
    ax.set_facecolor(BG); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    if title: ax.text(1, h - 2.2, title, fontsize=12, color=INK, va="top")
    return fig, ax


def box(ax, x, y, w, h, text, color=BLUE, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1.6, edgecolor=color, facecolor=TINT[color]))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color=MUTED, linewidth=1.5, shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(out / name, facecolor=BG, bbox_inches="tight", pad_inches=0.15); plt.close(fig); print("wrote", name)


# 1. the process
fig, ax = canvas(100, 44, "The four steps of the experiment")
steps = [("1  Measure", "time of one step\nper bucket\n(16 to 2048)", BLUE, "bucket_times_v5e1.csv"),
         ("2  Sample", "prompt lengths of\nchat, RAG and\ndocuments", BLUE, "src/buckets.py"),
         ("3  Optimize", "dynamic programming\npicks 8 buckets\nwith lowest cost", ORANGE, "optimize()"),
         ("4  Serve + compare", "restart with\ncompile_sizes,\nwarm up, replay x3", AQUA, "buckets_results_v5e1.csv")]
for i, (h, d, c, f) in enumerate(steps):
    x = 1 + i * 25
    box(ax, x, 12, 21, 22, f"{h}\n\n{d}", c, fs=7.6, bold=False)
    ax.text(x + 10.5, 8.2, f, fontsize=6.6, ha="center", color=MUTED)
    if i < 3: arrow(ax, x + 21, 23, x + 25, 23)
ax.text(1, 2.5, "Each configuration restarts the server (4 to 6 minutes). Medians of 3 warm repetitions.", fontsize=8.5, color=MUTED)
save(fig, "p2_process.png")

# 2. where the time goes in one RAG request
df = pd.read_csv(root / "results" / "buckets_results_v5e1.csv")
g = lambda c, k: float(df[(df.config == c) & (df.workload == "rag")][k].iloc[0]) * 1000
cfg = [("default", "default buckets", "smallest bucket: 16", GRAY), ("dp_rag_prefill", "optimizer sees prompts only", "smallest bucket: 928", ORANGE),
       ("dpd_rag", "optimizer sees prompts + decode", "smallest bucket: 16", BLUE)]
fig, ax = canvas(100, 56, "Where the time of one RAG request goes (median, ms)")
sc = 0.95
for i, (c, lab, note, col) in enumerate(cfg):
    y = 38 - i * 15
    ttft, lat = g(c, "ttft_p50_s"), g(c, "lat_p50_s")
    ax.text(1, y + 8.2, lab, fontsize=9, color=INK)
    ax.add_patch(Rectangle((1, y), ttft * sc, 6, facecolor=BLUE if c != "dp_rag_prefill" else BLUE, edgecolor=BG, linewidth=1.5, alpha=0.9))
    ax.text(1 + ttft * sc / 2, y + 3, f"prompt\n{ttft:.0f}", fontsize=7.6, ha="center", va="center", color="white")
    rest = (lat - ttft) / 7
    for k in range(7):
        ax.add_patch(Rectangle((1 + ttft * sc + k * rest * sc, y), rest * sc, 6, facecolor=ORANGE if c == "dp_rag_prefill" else AQUA, edgecolor=BG, linewidth=1.5, alpha=0.9))
    ax.text(1 + lat * sc + 1.5, y + 3, f"{lat:.0f} ms total", fontsize=9, va="center", color=INK, fontweight="bold")
    ax.text(1 + ttft * sc + (lat - ttft) * sc / 2, y - 2.1, f"7 decode steps ({note})", fontsize=7.6, ha="center", color=MUTED)
ax.text(1, 1.5, "Decode part = total latency minus time to first token, drawn split evenly in 7 steps.", fontsize=8, color=MUTED)
save(fig, "p2_prefill_decode.png")

# 3. the three bucket sets over a RAG workload
lengths = B.sample_lengths("rag", 3000, 1)
rag_dp = [928, 1104, 1280, 1424, 1568, 1712, 1856, 2048]
rag_dpd = [16, 1024, 1232, 1392, 1536, 1696, 1856, 2048]
default = [16, 32, 64, 128, 256, 512, 1024, 2048]
fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=150, facecolor=BG); ax.set_facecolor(BG)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.hist(lengths, bins=60, range=(0, 2048), color=BLUE, alpha=0.28, weights=[1 / len(lengths) * 6] * len(lengths))
ax.set_yticks([]); ax.set_xlim(0, 2100); ax.set_ylim(-1.3, 0.5)
ax.set_xlabel("tokens in the step", color=MUTED)
rows = [("default (8 buckets)", default, GRAY, 0.0), ("prompt-only optimizer: smallest bucket is 928, so decode steps round up to 928", rag_dp, ORANGE, -0.5), ("decode-aware optimizer: keeps a 16-token bucket for decode", rag_dpd, BLUE, -1.0)]
for lab, bs, col, y in rows:
    ax.vlines(bs, y - 0.1, y + 0.1, color=col, linewidth=2.2)
    ax.text(20, y + 0.19, lab, ha="left", va="center", fontsize=8.8, color=INK, fontweight="bold")
ax.set_title("Same RAG workload, three sets of buckets (bars = sampled prompt lengths)", loc="left", fontsize=11.5, color=INK)
fig.tight_layout(); fig.savefig(out / "p2_bucket_sets.png", facecolor=BG); plt.close(fig); print("wrote p2_bucket_sets.png")
