"""Equity and drawdown figures for the acceptance pack (§8.4 last row).

Three accounts (L20/S10/LS50) for the frozen route candidate vs the matched B0
control, dev and history panels.  Plain matplotlib, English labels.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "outputs" / "weekly_architecture_v1"

dev = pd.read_parquet(R / "eval/route_B0long_CSshort_3seed/route_weekly.parquet")
hist = pd.read_parquet(R / "eval/history_weekly.parquet")
books = [("L20", "Long-only Top-20"), ("S10", "Short-only Bottom-10"),
         ("LS50", "Long/short 50/50")]
fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
for col, (book, title) in enumerate(books):
    for row, (frame, label) in enumerate(((dev, "dev 2018-2020"), (hist, "history 2021-2026"))):
        ax = axes[row, col]
        sub = frame[frame.book == book]
        for cell, color, name in (("B0/B0", "#888888", "B0"),
                                  ("AB", "#1f6fb4", "AB route")):
            if cell not in set(sub.cell):
                continue
            s = sub[sub.cell == cell].sort_values("date")
            eq = (1 + s.net.to_numpy()).cumprod()
            ax.plot(pd.to_datetime(s.date), eq, color=color, label=name, lw=1.3)
            peak = np.maximum.accumulate(np.r_[1., eq])[1:]
            ax.fill_between(pd.to_datetime(s.date), 1., eq / peak,
                            color=color, alpha=.10)
            ax.set_title(f"{title} — {label}", fontsize=9)
            ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.25)
        ax.set_ylabel("equity (drawdown shaded)", fontsize=7)
fig.suptitle("weekly_architecture_v1 — B0 vs B0-long/CS-short route, 10bps", fontsize=10)
fig.tight_layout()
out = R / "acceptance_equity.png"
fig.savefig(out, dpi=135)
print("figure ->", out)
