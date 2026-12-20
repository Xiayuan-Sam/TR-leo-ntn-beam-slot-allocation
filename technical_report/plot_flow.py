"""Method schematic for the paired full-pass experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(9, 7))
ax.set(xlim=(0, 10), ylim=(0, 10))
ax.axis("off")
navy, teal, orange = "#173e52", "#006f68", "#ad4d24"


def box(x, y, width, title, detail, color=navy, fill="#eef4f7"):
    ax.add_patch(FancyBboxPatch((x-width/2, y-.67), width, 1.34,
                                boxstyle="round,pad=0.04,rounding_size=0.15",
                                edgecolor=color, facecolor=fill, linewidth=1.3))
    ax.text(x, y+.23, title, ha="center", va="center", weight="bold", size=12, color=color)
    ax.text(x, y-.25, detail, ha="center", va="center", size=10, color=navy)


def link(x, y, dest):
    ax.annotate("", xy=(dest, y-1.30), xytext=(x, y-.71),
                arrowprops=dict(arrowstyle="-|>", color=navy, lw=1.3, mutation_scale=13))


box(5, 9.2, 8, "01    Refresh the geometry", "Fixed beam IDs, RTT envelopes, leakage and traffic demand")
link(5, 9.2, 5)
box(5, 7.15, 8, "02    Build and verify the starting schedule", "SSB / PRACH, DL-first quotas, residual filling and control reuse")
link(3.1, 7.15, 2.55)
link(6.9, 7.15, 7.45)
box(2.55, 5.1, 4.55, "Control", "Keep the checked incumbent", teal, "#e7f6f2")
box(7.45, 5.1, 4.55, "Exchange", "Try profitable same-slot replacements", orange, "#fff1e7")
link(2.55, 5.1, 3.1)
link(7.45, 5.1, 6.9)
box(5, 3.05, 8, "03    Check each path against its previous pattern", "Verify control and guard constraints, plan gaps, project net service")
link(5, 3.05, 5)
box(5, 1, 8, "04    Record service and latency separately", "Confirm realized delivery at exit and count any deadline overrun")
fig.tight_layout(pad=.2)
fig.savefig(Path(__file__).resolve().parents[1]/"results/tech_report_flow_en.png",
            bbox_inches="tight", dpi=220, facecolor="white")
plt.close(fig)
