from style_jim import *
plt.rcParams["mathtext.fontset"] = "stix"
import numpy as np
from matplotlib.patches import Patch

D = load()
mod = D["mod10s"]
si = D["split_int"]

fig = plt.figure(figsize=(W2 * MM, 102 * MM))

# (a) Matched 10-seed module re-test (Mod-10S, G0, RTX 3090, 493/499 COCO)
ax = fig.add_axes([0.115, 0.160, 0.345, 0.640])
fig.text(0.005, 0.980, "(a)", fontsize=10, fontweight="bold", va="top")

mods = [("yolo11n-cbam", "+CBAM"), ("yolo11n-ema", "+EMA"), ("yolo11n-bifpn", "+BiFPN")]
rng = np.random.default_rng(19)
ax.axvspan(2.2, 3.5, color=C["blue_l"], alpha=0.9, lw=0, zorder=0)
ax.axvline(0, color=C["line"], lw=0.85, zorder=1)
ax.axvline(2.0, color=C["mute"], lw=0.8, ls=(0, (3, 2)), zorder=1)

for i, (key, lab) in enumerate(mods):
    d = mod["paired_vs_base"][key]["test_map50"]
    vals = np.array(d["values"], dtype=float)
    yj = i + rng.uniform(0.12, 0.30, len(vals))   # seed pairs sit below the CI bar, labels above it
    # keep any extreme positive outlier visibly separated from the cherry-pick diamond at y=i
    cp = mod["cherry_pick_inflation"][key]["best_var_test_minus_worst_base_test"]
    for idx, vx in enumerate(vals):
        if abs(vx - cp) < 0.35 and abs(yj[idx] - i) < 0.11:
            yj[idx] = i + 0.22
    ax.scatter(vals, yj, s=16, c=C["blue"], alpha=0.75, edgecolors="white", linewidths=0.4, zorder=3)
    ax.plot([d["ci95_lo"], d["ci95_hi"]], [i, i], color=C["red"], lw=2.0, zorder=4, solid_capstyle="butt")
    ax.plot(d["mean"], i, "o", ms=6.2, mfc=C["red"], mec="white", mew=0.6, zorder=5)
    ax.plot(cp, i, "D", ms=5.5, mfc=C["amber"], mec="white", mew=0.6, zorder=6)
    sr = mod["single_run_noise"][key]["all_100_pairs_pos_ge_2pp"]
    ax.text(
        d["mean"], i - 0.13,
        f"{d['mean']:+.2f} pp\n[{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}]".replace("-", "\u2212"),
        ha="center", va="bottom", fontsize=8.0, linespacing=1.05, color=C["ink"],
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.4), zorder=6,
    )
    ax.text(
        cp + 0.18, i, f"{cp:+.2f}\n({sr}% \u2265 2)", ha="left", va="center",
        fontsize=8.0, color=C["amber"], fontweight="bold", zorder=6,
    )

ax.set_yticks(range(len(mods)))
ax.set_yticklabels([m[1] for m in mods], color=C["ink"], fontweight="bold")
ax.invert_yaxis()
ax.set_ylim(len(mods) - 0.42, -0.82)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(-2.8, 6.8)
ax.set_xticks([-2, 0, 2, 4, 6])
ax.set_xlabel("Paired test mAP@0.5 diff. vs. base (pp)")
grid(ax, "x")

h_a = [
    plt.Line2D([], [], marker="o", ls="", ms=4.8, mfc=C["blue"], mec="white", label="Seed pair (n=10)"),
    plt.Line2D([], [], marker="o", color=C["red"], lw=1.8, ms=5.8, mec="white", label="Mean & 95% CI"),
    plt.Line2D([], [], marker="D", ls="", ms=5.2, mfc=C["amber"], mec="white", label="Best-vs-worst"),
    Patch(fc=C["blue_l"], ec="none", label=r"Single-run $\Delta_{\min}$ (2.2–3.5 pp)"),
    plt.Line2D([], [], color=C["mute"], lw=0.8, ls=(0, (3, 2)), label="+2.0 pp reference"),
]
ax.legend(handles=h_a, loc="lower left", bbox_to_anchor=(-0.25, 1.02), ncol=2, handletextpad=0.3, columnspacing=0.8, labelspacing=0.3, borderaxespad=0)

# (b) Split x Model interaction across G0..G9 (60 runs, Base vs BiFPN)
ax = fig.add_axes([0.560, 0.160, 0.425, 0.640])
fig.text(0.495, 0.980, "(b)", fontsize=10, fontweight="bold", va="top")

splits = [f"g{g:02d}" for g in range(10)]
base_m = [si["per_split"][g]["base_test_map50"]["mean"] for g in splits]
bif_m = [si["per_split"][g]["bifpn_test_map50"]["mean"] for g in splits]
base_sd = [si["per_split"][g]["base_test_map50"]["sd"] for g in splits]
bif_sd = [si["per_split"][g]["bifpn_test_map50"]["sd"] for g in splits]
diffs = [si["per_split"][g]["paired_diff_map50"]["mean"] for g in splits]

xs = np.arange(10)
for i in range(10):
    ax.plot([i - 0.13, i + 0.13], [base_m[i], bif_m[i]], color=C["line"], lw=1.0, zorder=2)

ax.errorbar(xs - 0.13, base_m, yerr=base_sd, fmt="o", ms=5.2, color=C["navy"], mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=4, label="YOLO11n-base")
ax.errorbar(xs + 0.13, bif_m, yerr=bif_sd, fmt="s", ms=5.0, color=C["teal"], mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=4, label="YOLO11n + BiFPN")

for i, dm in enumerate(diffs):
    top_y = max(base_m[i] + base_sd[i], bif_m[i] + bif_sd[i])
    col_d = C["teal"] if dm > 0 else C["red"]
    ax.text(i, top_y + 0.35, f"{dm:+.1f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=8.0, color=col_d)

ax.set_xticks(xs)
ax.set_xticklabels([f"G{g}" for g in range(10)], color=C["ink"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, 9.6)
ax.set_ylim(64.8, 83.2)
ax.set_xlabel("Registration-grouped split (3 seeds per cell)")
ax.set_ylabel("Test mAP@0.5 (%), mean ± SD")
grid(ax)

ax.text(
    0.03, 0.96, "Paired diff. Δ = BiFPN − Base (pp)",
    transform=ax.transAxes, ha="left", va="top", fontsize=7.6, color=C["mute"],
)
ax.text(
    0.97, 0.04,
    r"r = 0.965 (p = $6.1 \times 10^{-6}$)" + "\nInteraction F(9,40) = 0.54 (p = 0.834)\n10-split \u0394 = +0.28 [\u22120.24, +0.81] pp",
    transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0, color=C["ink"],
    bbox=dict(fc="white", ec=C["grid"], lw=0.6, pad=2.0), zorder=6,
)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handletextpad=0.3, columnspacing=1.2, borderaxespad=0)

save(fig, "figG_modules")
