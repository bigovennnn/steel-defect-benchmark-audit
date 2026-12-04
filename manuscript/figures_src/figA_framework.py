"""Fig. 1: Overall study workflow and common single-run resolution yardstick (JIM Visio style)."""
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from style_jim_diagram import *

_P2 = Path(__file__).resolve().parents[2]


def _load_json(candidates: list[Path]) -> dict:
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"None of {[str(p) for p in candidates]} exist")


def _load_stats() -> dict:
    rollup = _load_json([
        _P2 / "docs" / "coding_v1" / "rollup_20261103.json",
        _P2 / "audit_data" / "rollup_20261103.json",
    ])
    ext = _load_json([_P2 / "results" / "stepH_expanded_cohort_manuscript_stats.json"])
    rev = _load_json([_P2 / "results" / "step3_reviewer_sensitivity_stats.json"])
    cd = _load_json([_P2 / "results" / "step4_claimed_deltas_182.json"])
    c297 = _load_json([_P2 / "results" / "cloud_297_comprehensive_stats.json"])

    n_pmc_p = int(rollup["metadata"]["included_papers"])
    n_pmc_e = int(rollup["metadata"]["total_evaluations"])
    n_ext_p = int(ext["groups"]["expanded_all"]["n_papers"])
    n_ext_e = int(ext["groups"]["expanded_all"]["n_evaluations"])
    n_cd_pmc = int(cd["verbatim_verified_count"])
    med_pmc = float(cd["all_verified"]["median"])
    n_cd_ext = int(ext["claimed_deltas"]["n_paired"])
    med_ext = float(ext["claimed_deltas"]["all"]["median"])
    dmin_neu = float(rev["m4_pooled_variance"]["NEU-DET"]["five_detectors_df45"]["delta_min_pp"])
    dmin_gc10 = float(rev["m4_pooled_variance"]["GC10-DET"]["five_detectors_df45"]["delta_min_pp"])
    leak_all = float(c297["counterfactual_k10"]["split_level_k10"]["map50"]["delta_all"]["mean"])
    vd = c297["e2_variance_decomposition"]["variance_decomposition"]["test_map50"]
    cross_dmin = 1.96 * math.sqrt(2.0 * (float(vd["var_split"]) + float(vd["var_seed"])))

    return {
        "n_pmc_p": n_pmc_p, "n_pmc_e": n_pmc_e,
        "n_ext_p": n_ext_p, "n_ext_e": n_ext_e,
        "n_cd_pmc": n_cd_pmc, "n_cd_ext": n_cd_ext,
        "med_pmc": med_pmc, "med_ext": med_ext, "dmin_neu": dmin_neu,
        "dmin_gc10": dmin_gc10, "leak_all": leak_all,
        "cross_dmin": cross_dmin,
    }


S = _load_stats()
W, H = W2, 129.0
fig, ax = canvas(W, H)

# ---------------- 1. TOP PROBLEM STRIP ----------------
hy, hh = 106.0, 21.0
rect(ax, 2.0, hy, 52.0, hh, fc=PAL["bg"], ec=PAL["edge"], lw=0.75, shadow=True, z=2)

img_p = _P2 / "benchmark" / "datasets" / "neu_grouped_v6" / "images" / "train" / "rolled-in_scale_80.jpg"
lbl_p = _P2 / "benchmark" / "datasets" / "neu_grouped_v6" / "labels" / "train" / "rolled-in_scale_80.txt"
tx, ty, ts = 4.0, hy + 2.0, 17.0
if img_p.exists():
    ax_img = fig.add_axes([tx / W, ty / H, ts / W, ts / H], zorder=5)
    im = np.asarray(Image.open(img_p).convert("L"))
    ax_img.imshow(im, cmap="gray", vmin=0, vmax=255)
    if lbl_p.exists():
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                cx_b, cy_b, bw_b, bh_b = (float(v) for v in parts[1:])
                ih_px, iw_px = im.shape[:2]
                rx = (cx_b - bw_b / 2.0) * iw_px
                ry = (cy_b - bh_b / 2.0) * ih_px
                ax_img.add_patch(Rectangle((rx, ry), bw_b * iw_px, bh_b * ih_px,
                                           fc="none", ec="#C86D1A", lw=1.2, zorder=6))
    for sp in ax_img.spines.values():
        sp.set_color(PAL["edge"])
        sp.set_linewidth(0.7)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
else:
    from matplotlib.patches import Ellipse
    rect(ax, tx, ty, ts, ts, fc="#8E969E", ec=PAL["edge"], lw=0.7, z=4)
    ax.add_patch(Ellipse((tx + 12.2, ty + 6.2), 4.8, 7.6, fc="#4C545C", ec="none", zorder=5))
    ax.add_patch(Ellipse((tx + 11.8, ty + 14.0), 5.6, 3.2, fc="#4C545C", ec="none", zorder=5))
    ax.add_patch(Rectangle((tx + 9.4, ty + 1.8), 6.2, 9.2, fc="none", ec="#C86D1A", lw=1.1, zorder=6))
    ax.add_patch(Rectangle((tx + 8.6, ty + 12.0), 6.8, 3.8, fc="none", ec="#C86D1A", lw=1.1, zorder=6))

txt(ax, 22.8, hy + 15.8, "Steel strip AOI", size=8.3, weight="bold", ha="left")
txt(ax, 22.8, hy + 10.8, "NEU / GC10 testbed", size=8.0, color=PAL["mute"], ha="left")
rect(ax, 22.8, hy + 2.4, 29.2, 5.4, fc=PAL["sand_l"], ec=PAL["sand_ec"], lw=0.65, z=3)
txt(ax, 37.4, hy + 5.1, f"Med. claims: ~{S['med_pmc']:.1f} pp", size=7.8, weight="bold", z=4)

arrow(ax, (54.4, hy + hh / 2), (58.6, hy + hh / 2), color=PAL["edge"], lw=0.9, head=4.2)

rect(ax, 59.0, hy, 113.0, hh, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.85, shadow=True, z=2)
txt(ax, 115.5, hy + 15.5, "Central Empirical Question", size=8.6, weight="bold", z=4)
txt(ax, 115.5, hy + 7.2,
    "How large must a reported mAP@0.5 gain be\nto exceed single-run seed and split noise?",
    size=9.0, style="italic", linespacing=1.18, z=4)

# ---------------- 2. MIDDLE 4 DASHED WORKFLOW COLUMNS ----------------
cols = [
    ("Question 1", "How large are\npublished gains?", PAL["blue_l"], PAL["blue_ec"], "#FAFCFF", [
        f"PMC OA: {S['n_pmc_p']} ({S['n_pmc_e']} evals)\nExternal: {S['n_ext_p']} ({S['n_ext_e']} evals)",
        "17-item audit (unpooled)\n(F01–F17, Manual v1.4)",
        f"Paired claimed gains:\n{S['n_cd_pmc']} PMC; {S['n_cd_ext']} external",
    ]),
    ("Question 2", "How much do scores move\nwithout model change?", PAL["green_l"], PAL["green_ec"], "#FAFCF9", [
        "5 detectors × 10 seeds\n(NEU-DET & GC10-DET)",
        "10 grouped splits × 3 seeds\n(YOLO11n on NEU-DET)",
        "ANOVA variance share:\n83% split vs. 17% seed",
    ]),
    ("Question 3", "How much does\nleakage add?", PAL["sand_l"], PAL["sand_ec"], "#FFFDFA", [
        r"$\mathrm{SE}(2)$ graph: 223 edges" + "\n(349 hand-checked pairs)",
        r"$K = 10$ paired swaps:" + "\nCond. L vs. C (5 seeds)",
        "5 partner doses (0–100%)\n& FP-budget escape rates",
    ]),
    ("Question 4", "Do common modules\nsurvive a re-test?", PAL["lav_l"], PAL["lav_ec"], "#FCFBFD", [
        "YOLO11n + CBAM, EMA,\nand BiFPN at P3–P5",
        "Verified 493/499 COCO\nweights (0.0 drift gate)",
        "Mod-10S (40) & Split ×\nBiFPN factorial (60 runs)",
    ]),
]

n_c, gap = 4, 3.2
cw = (W - 4.0 - gap * (n_c - 1)) / n_c
g_bot, g_h = 43.2, 58.2
g_top = g_bot + g_h
bh, bgap = 11.4, 3.4
bw = cw - 4.4

for i, (ctitle, qtxt, tint, ec_col, bg_col, steps) in enumerate(cols):
    x = 2.0 + i * (cw + gap)
    dashed_group(ax, x, g_bot, cw, g_h, title=ctitle, fc=bg_col, ec=ec_col,
                 lw=0.75, title_bg="#FFFFFF", title_size=8.1, pad_x=2.2, z=1)
    txt(ax, x + cw / 2, g_top - 6.6, qtxt, size=8.2, weight="bold", linespacing=1.08, z=4)
    sy = g_top - 12.8
    for j, st in enumerate(steps):
        fc_box = tint if j == 0 else "#FFFFFF"
        rect(ax, x + 2.2, sy - bh, bw, bh, fc=fc_box, ec=PAL["edge"], lw=0.7, shadow=True, z=3)
        txt(ax, x + cw / 2, sy - bh / 2, st, size=8.0, linespacing=1.10, z=4)
        if j < len(steps) - 1:
            arrow(ax, (x + cw / 2, sy - bh), (x + cw / 2, sy - bh - bgap + 0.15),
                  color=PAL["edge"], lw=0.75, head=3.5, z=4)
        sy -= bh + bgap

    # Downward arrow from dashed group into Common Yardstick
    arrow(ax, (x + cw / 2, g_bot), (x + cw / 2, 39.0), color=PAL["edge"], lw=0.8, head=3.8, z=4)

# ---------------- 3. CONVERGENCE TECHNICAL SCALE ----------------
yb_bot, yb_h = 13.8, 25.0
yb_top = yb_bot + yb_h
rect(ax, 2.0, yb_bot, W - 4.0, yb_h, fc="#FFFFFF", ec=PAL["edge"], lw=0.85, shadow=True, z=2)
txt(ax, 4.5, yb_top - 3.3, "Common scale:", size=8.4, weight="bold", ha="left", z=4)
txt(ax, 27.8, yb_top - 3.3,
    "Difference in test mAP@0.5 (pp): 95% null reference thresholds vs. claimed gains and leakage",
    size=7.8, color=PAL["mute"], ha="left", z=4)

x0_ax, x1_ax = 12.0, 162.0
y_ax = yb_bot + 6.4
map_x = lambda v: x0_ax + (v / 9.0) * (x1_ax - x0_ax)
ax.plot([x0_ax, x1_ax], [y_ax, y_ax], color=PAL["edge"], lw=0.9, zorder=4)
for tk in range(0, 10):
    tx_k = map_x(tk)
    t_len = 1.5 if tk % 2 == 0 or tk == 9 else 0.9
    ax.plot([tx_k, tx_k], [y_ax - t_len, y_ax], color=PAL["edge"], lw=0.75, zorder=4)
    if tk in (0, 2, 4, 6, 8, 9):
        txt(ax, tx_k, y_ax - 3.4, "9 pp" if tk == 9 else str(tk), size=8.0, color=PAL["ink"], z=5)

# Claimed median reference stem (upper tier)
xm_cl = map_x(0.5 * (S["med_pmc"] + S["med_ext"]))
ax.plot([xm_cl, xm_cl], [y_ax, y_ax + 9.2], color=PAL["dash"], lw=0.8, ls=(0, (2.5, 1.5)), zorder=3)
ax.scatter([xm_cl], [y_ax], s=26, marker="s", facecolor="#FFFFFF", edgecolor=PAL["edge"], lw=1.0, zorder=6)
rect(ax, xm_cl - 29.0, y_ax + 8.6, 58.0, 4.4, fc=PAL["bg"], ec=PAL["dash"], lw=0.6, z=4)
txt(ax, xm_cl, y_ax + 10.8,
    f"Claimed med.: {S['med_pmc']:.2f} / {S['med_ext']:.2f} pp (unpooled)",
    size=7.6, weight="bold", z=5)

# Threshold pins (staggered vertically so labels never touch)
pins = [
    (S["leak_all"], PAL["sand_ec"], "o", f"Leakage +{S['leak_all']:.1f} pp\n(YOLO11n, det.)", 6.8, "left", 0.6),
    (S["dmin_neu"], PAL["blue_ec"], "s", rf"NEU $\Delta_{{\min}}={S['dmin_neu']:.2f}$ pp", 3.9, "center", 0.0),
    (S["dmin_gc10"], PAL["green_ec"], "D", rf"GC10 $\Delta_{{\min}}={S['dmin_gc10']:.2f}$ pp", 3.9, "left", 0.9),
    (S["cross_dmin"], PAL["rose_ec"], "^", f"Cross-split = {S['cross_dmin']:.1f} pp\n(YOLO11n, NEU)", 5.3, "center", 0.0),
]
for val, col, mk, lab, dy, ha_al, dx_off in pins:
    xv = map_x(val)
    ax.plot([xv, xv], [y_ax, y_ax + 2.2], color=PAL["edge"], lw=0.75, zorder=4)
    ax.scatter([xv], [y_ax], s=28, marker=mk, color=col, edgecolor=PAL["edge"], lw=0.65, zorder=6)
    txt(ax, xv + dx_off, y_ax + dy, lab, size=7.6, color=PAL["ink"], weight="bold", ha=ha_al, linespacing=1.02, z=6)

# ---------------- 4. BOTTOM DELIVERABLES STRIP ----------------
outs = [
    "5-Item Reporting Checklist",
    r"Exact Noncentral-$t$ Seed Tables",
    "Released Splits, Summaries & Code",
]
ow = (W - 4.0 - 2 * 4.0) / 3
# Orthogonal distributor trunk from bottom of yardstick to 3 boxes
ax.plot([W / 2, W / 2], [yb_bot, 11.4], color=PAL["edge"], lw=0.8, zorder=3)
ax.plot([2.0 + ow / 2, W - 2.0 - ow / 2], [11.4, 11.4], color=PAL["edge"], lw=0.8, zorder=3)
for i, o in enumerate(outs):
    x = 2.0 + i * (ow + 4.0)
    arrow(ax, (x + ow / 2, 11.4), (x + ow / 2, 9.6), color=PAL["edge"], lw=0.8, head=3.6, z=4)
    rect(ax, x, 1.8, ow, 7.6, fc=PAL["bg"], ec=PAL["edge"], lw=0.75, shadow=True, z=2)
    txt(ax, x + ow / 2, 5.6, o, size=8.1, weight="bold", z=4)

save(fig, "figA_framework")
print("Saved redesigned figA_framework.pdf and .png")
