"""Fig. 14: Operating-point escape/miss rates and paired partner shifts on NEU-DET (YOLO11n)."""
from style_jim import *
import numpy as np

D = load()
E = D["escape"]

fig = plt.figure(figsize=(W2 * MM, 76 * MM))

rows = [
    ("Leaked\nimg. escape", "Leaked:\nimg. escape", "leak_img_escape"),
    ("Other\nimg. escape", "Other:\nimg. escape", "clean_img_escape"),
    ("Leaked\ninst. miss", "Leaked:\ninst. miss", "leak_inst_miss"),
    ("Other\ninst. miss", "Other:\ninst. miss", "clean_inst_miss"),
]

# ==================== PANEL (a): Absolute Rates (Grouped Columns + 95% CI) ====================
ax_a = fig.add_axes([0.065, 0.21, 0.435, 0.56])
fig.text(0.005, 0.975, "(a)", fontsize=10, fontweight="bold", va="top")

x = np.arange(len(rows), dtype=float)
w_bar = 0.18
offsets = [-0.295, -0.105, 0.105, 0.295]
specs = [
    ("fppi_0.15", "C", C["teal"], C["teal"], "No partners (0.15 FP/img)"),
    ("fppi_0.15", "L", C["teal_m"], C["teal"], "With partners (0.15 FP/img)"),
    ("fppi_0.25", "C", C["blue"], C["blue"], "No partners (0.25 FP/img)"),
    ("fppi_0.25", "L", C["blue_m"], C["blue"], "With partners (0.25 FP/img)"),
]

for off, (fppi, cond, fc_b, ec_b, lbl) in zip(offsets, specs):
    vals, yerr_lo, yerr_hi = [], [], []
    for _, _, key in rows:
        d = E[fppi][key][cond]
        m = float(d["mean"])
        vals.append(m)
        yerr_lo.append(max(0.0, m - float(d["ci95_lo"])))
        yerr_hi.append(max(0.0, float(d["ci95_hi"]) - m))
    ax_a.bar(x + off, vals, width=w_bar, color=fc_b, edgecolor=ec_b, linewidth=0.7, label=lbl, zorder=3)
    ax_a.errorbar(
        x + off, vals, yerr=[yerr_lo, yerr_hi], fmt="none",
        ecolor=C["ink"], elinewidth=0.9, capsize=1.8, capthick=0.7, zorder=4
    )

ax_a.axvline(1.5, color=C["grid"], lw=0.9, ls="--", zorder=1)
ax_a.set_xticks(x)
ax_a.set_xticklabels([r[0] for r in rows], color=C["ink"])
ax_a.set_ylim(0, 56)
ax_a.set_yticks([0, 10, 20, 30, 40, 50])
ax_a.set_ylabel("Escape or miss rate (%)")
grid(ax_a, "y")

ax_a.legend(
    loc="lower left", bbox_to_anchor=(-0.02, 1.03), ncol=2,
    fontsize=8.0, handlelength=1.2, columnspacing=1.0, borderaxespad=0
)

# ==================== PANEL (b): Paired Partner Shift (Diverging Bars + 95% CI) ====================
ax_b = fig.add_axes([0.635, 0.21, 0.350, 0.56])
fig.text(0.525, 0.975, "(b)", fontsize=10, fontweight="bold", va="top")

y_b = np.arange(len(rows), dtype=float)
h_bar = 0.30
b_specs = [
    ("fppi_0.15", -0.17, C["teal"], "0.15 FP/img"),
    ("fppi_0.25", 0.17, C["blue"], "0.25 FP/img"),
]

ax_b.axvline(0.0, color=C["ink"], lw=0.9, zorder=2)

for fppi, y_off, col_b, lbl in b_specs:
    for i, (_, _, key) in enumerate(rows):
        dl = E[fppi][key]["delta_L_minus_C"]
        m = float(dl["mean"])
        lo = float(dl["ci95_lo"])
        hi = float(dl["ci95_hi"])
        yy = i + y_off
        ax_b.barh(yy, m, height=h_bar, color=col_b, alpha=0.88, edgecolor=col_b, linewidth=0.6,
                  label=lbl if i == 0 else None, zorder=3)
        ax_b.plot([lo, hi], [yy, yy], color=C["ink"], lw=1.05, zorder=4, solid_capstyle="butt")
        ax_b.plot([lo, lo], [yy - 0.07, yy + 0.07], color=C["ink"], lw=0.9, zorder=4)
        ax_b.plot([hi, hi], [yy - 0.07, yy + 0.07], color=C["ink"], lw=0.9, zorder=4)
        sig = (hi < 0.0) or (lo > 0.0)
        val_txt = "0.0" if abs(m) < 0.05 else f"{m:+.1f}".replace("-", "\u2212")
        ax_b.text(
            3.35, yy, val_txt, ha="right", va="center", fontsize=8.0,
            fontweight="bold" if sig else "normal",
            color=C["ink"] if sig else C["mute"], zorder=5
        )

ax_b.axhline(1.5, color=C["grid"], lw=0.9, ls="--", zorder=1)
ax_b.set_yticks(y_b)
ax_b.set_yticklabels([r[1] for r in rows], color=C["ink"])
ax_b.invert_yaxis()
ax_b.tick_params(axis="y", length=0)
ax_b.spines["left"].set_visible(False)
ax_b.set_xlim(-7.2, 3.6)
ax_b.set_xticks([-6, -4, -2, 0, 2])
ax_b.set_xticklabels(["−6", "−4", "−2", "0", "+2"])
ax_b.set_xlabel("Paired shift Δ = L − C (pp)")
grid(ax_b, "x")
ax_b.text(3.35, -0.68, "Δ (pp)", ha="right", va="center", fontsize=8.0, color=C["mute"])

ax_b.legend(
    loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2,
    fontsize=8.0, handlelength=1.2, columnspacing=1.2, borderaxespad=0
)

save(fig, "figF_escape")
print("Saved redesigned figF_escape.pdf and .png")
