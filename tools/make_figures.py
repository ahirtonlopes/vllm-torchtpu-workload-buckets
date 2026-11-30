#!/usr/bin/env python3
"""Figures for the article, built from results/*.csv. Needs matplotlib and pandas."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent.parent
out = root / "docs" / "img"; out.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def base(w=7.2, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150, facecolor=BG)
    ax.set_facecolor(BG)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.tight_layout(); fig.savefig(out / name, facecolor=BG); plt.close(fig); print("wrote", name)


# 1. time per bucket
bt = pd.read_csv(root / "results" / "bucket_times_v5e1.csv")
fig, ax = base()
xs = range(len(bt))
ax.plot(xs, bt.step_ms, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor=BG, markeredgewidth=2)
for x, v in zip(xs, bt.step_ms): ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=10)
ax.set_xticks(list(xs)); ax.set_xticklabels(bt.bucket.astype(str))
ax.set_xlabel("bucket size (tokens in the step)"); ax.set_ylabel("time per step (ms)")
ax.set_ylim(0, 33); ax.axvspan(-0.4, 4.4, color=BLUE, alpha=0.07, linewidth=0)
ax.text(2, 29.5, "16 to 256 tokens: +1.8 ms", ha="center", color=MUTED, fontsize=10)
ax.set_title("A step of 256 tokens costs almost the same as a step of 16", loc="left", fontsize=12, color=INK)
save(fig, "p2_bucket_time.png")

# 2. padding diagram
fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150, facecolor=BG); ax.set_facecolor(BG); ax.axis("off")
ax.set_xlim(0, 100); ax.set_ylim(0, 30)
bks = [16, 32, 64, 128, 256]
ax.text(0, 27, "A 70-token prompt, default buckets", fontsize=12, color=INK)
y = 14
scale = 100 / 256
ax.barh(y, 70 * scale, height=7, left=0, color=BLUE)
ax.barh(y, (128 - 70) * scale, height=7, left=70 * scale, color=ORANGE, alpha=0.9)
ax.text(35 * scale, y, "70 real tokens", ha="center", va="center", color="white", fontsize=10)
ax.text((70 + 29) * scale, y, "58 padding", ha="center", va="center", color="white", fontsize=10)
for b in bks:
    ax.plot([b * scale] * 2, [9, 20.5], color=GRAY, linewidth=1, linestyle=":")
    ax.text(b * scale, 6.5, str(b), ha="center", color=MUTED, fontsize=10)
ax.text(0, 2, "compile buckets (tokens). The step is rounded up to 128, so 58 of 128 slots are wasted (45%).", color=MUTED, fontsize=9.5)
save(fig, "p2_padding_diagram.png")

# results
df = pd.read_csv(root / "results" / "buckets_results_v5e1.csv")
g = lambda c, w, k: float(df[(df.config == c) & (df.workload == w)][k].iloc[0])

# 3. the decode trap (RAG)
fig, ax = base(7.2, 4.2)
cfgs = [("default", "default (8 buckets)", GRAY), ("dp_rag_prefill", "optimizer sees prompts only", ORANGE), ("dpd_rag", "optimizer sees prompts + decode", BLUE)]
groups = [("ttft_p50_s", "time to first token"), ("lat_p50_s", "total latency")]
w = 0.26
for gi, (k, lab) in enumerate(groups):
    for ci, (c, clab, col) in enumerate(cfgs):
        v = g(c, "rag", k) * 1000
        x = gi + (ci - 1) * w
        ax.bar(x, v, width=w * 0.9, color=col, label=clab if gi == 0 else None)
        ax.text(x, v + 1.5, f"{v:.0f}", ha="center", color=INK, fontsize=10)
ax.set_xticks([0, 1]); ax.set_xticklabels([l for _, l in groups]); ax.set_ylabel("ms (median, RAG-like prompts)")
ax.set_ylim(0, 95); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
ax.set_title("Only looking at the prompt makes first-token faster and everything else slower", loc="left", fontsize=11.5, color=INK)
save(fig, "p2_decode_trap.png")

# 4. built-in options vs chosen buckets (RAG)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.8), dpi=150, facecolor=BG)
cf = [("default", "default\n8", GRAY), ("extra", "EXTRA\n11", GRAY), ("linear", "LINEAR\n12", GRAY), ("dpd_rag", "chosen\n8", BLUE)]
for ax, (k, t) in zip(axs, [("ttft_p50_s", "time to first token (ms)"), ("lat_p50_s", "total latency (ms)")]):
    ax.set_facecolor(BG)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for i, (c, lab, col) in enumerate(cf):
        v = g(c, "rag", k) * 1000
        ax.bar(i, v, width=0.65, color=col); ax.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in cf], fontsize=9); ax.set_title(t, loc="left", fontsize=11, color=INK)
    ax.set_ylim(0, max(g(c, "rag", k) * 1000 for c, _, _ in cf) * 1.18)
fig.text(0.01, 0.01, "RAG-like workload; number under each name = how many compile buckets", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "p2_rag_options.png", facecolor=BG); plt.close(fig); print("wrote p2_rag_options.png")

# 5. cost of tuning for one workload (evaluated on chat)
fig, ax = base(7.2, 3.8)
rows = [("default", "default buckets", GRAY), ("dpd_rag", "tuned for RAG", ORANGE), ("dpd_doc", "tuned for documents", ORANGE)]
for i, (c, lab, col) in enumerate(rows):
    v = g(c, "chat", "ttft_p50_s") * 1000
    ax.bar(i, v, width=0.6, color=col if i else GRAY); ax.text(i, v + 0.4, f"{v:.1f} ms", ha="center", fontsize=10, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in rows]); ax.set_ylabel("time to first token, short chat prompts (ms)")
ax.set_ylim(0, 22); ax.set_title("Buckets tuned for long prompts make short prompts slower", loc="left", fontsize=12, color=INK)
save(fig, "p2_chat_tradeoff.png")
