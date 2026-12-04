"""Fig. 4: AOI detection benchmark pipeline, 17 protocol items, and left-accented distortion callouts."""
from pathlib import Path
import json
import math
from matplotlib.patches import Polygon
from style_jim_diagram import *

_P2 = Path(__file__).resolve().parents[2]


def _load_json(candidates: list[Path]) -> dict:
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"None of {[str(p) for p in candidates]} exist")


_ROLLUP = _load_json([
    _P2 / "docs" / "coding_v1" / "rollup_20261103.json",
    _P2 / "audit_data" / "rollup_20261103.json",
])
_REV = _load_json([_P2 / "results" / "step3_reviewer_sensitivity_stats.json"])
_C297 = _load_json([_P2 / "results" / "cloud_297_comprehensive_stats.json"])

_EV = _ROLLUP["evaluation_level_stats"]
DMIN_NEU = float(_REV["m4_pooled_variance"]["NEU-DET"]["five_detectors_df45"]["delta_min_pp"])
DMIN_GC10 = float(_REV["m4_pooled_variance"]["GC10-DET"]["five_detectors_df45"]["delta_min_pp"])
VAL_TEST = float(_REV["m6_val_minus_test_10splits"]["mean_val_minus_test"])
_VD = _C297["e2_variance_decomposition"]["variance_decomposition"]["test_map50"]
PCT_SPLIT = round(float(_VD["pct_split"]))
CROSS_DMIN = 1.96 * math.sqrt(2.0 * (float(_VD["var_split"]) + float(_VD["var_seed"])))

F03_PCT = float(_EV["F03"]["reported_pct"])
F08_PCT = float(_EV["F08"]["reported_pct"])
F16_PCT = float(_EV["F16"]["reported_pct"])
F17_PCT = float(_EV["F17"]["reported_pct"])

CRITICAL = {"F03", "F04", "F08", "F12", "F13", "F17"}
PROVISIONAL = {"F07", "F08", "F14"}

STAGES = [
    ("Dataset", [("F01", "Dataset and\nversion"), ("F04", "Duplicate\naudit")]),
    ("Data split", [("F02", "Split ratio\nor counts"), ("F03", "Split\nmanifest")]),
    ("Training", [("F05", "Pretrained\nweights"), ("F09", "Input\nresolution"),
                  ("F10", "Epoch\nbudget"), ("F11", "Batch\nsize"), ("F12", "Random\nseed")]),
    ("Model sel.", [("F06", "Checkpoint\ncriterion"), ("F08", "Val / test\nseparation")]),
    ("Evaluation", [("F07", "Eval. split\nidentity"), ("F13", "Multi-run\ndispersion"),
                    ("F14", "Baseline\nprovenance"), ("F15", "Hardware\nand latency")]),
    ("Release", [("F16", "Code\nrepository"), ("F17", "Trained\nweights")]),
]

W, H = W2, 116.0
fig, ax = canvas(W, H)

n = len(STAGES)
gap = 1.8
cw = (W - 4.0 - gap * (n - 1)) / n
xs = [2.0 + i * (cw + gap) for i in range(n)]

hh = 13.0
ytop = H - 2.0
y0 = ytop - hh
ch, cg = 11.4, 1.4
tip = 2.0

# ---------------- 1. ROW 1: 6 INTERLOCKING CHEVRON STAGE BANNERS ----------------
for i, (name, fields) in enumerate(STAGES):
    x = xs[i]
    ym = y0 + hh / 2
    if i == 0:
        pts = [(x, y0), (x + cw - tip * 0.4, y0), (x + cw + tip * 0.6, ym),
               (x + cw - tip * 0.4, y0 + hh), (x, y0 + hh)]
    elif i == n - 1:
        pts = [(x - tip * 0.4, y0), (x + cw, y0), (x + cw, y0 + hh),
               (x - tip * 0.4, y0 + hh), (x + tip * 0.6, ym)]
    else:
        pts = [(x - tip * 0.4, y0), (x + cw - tip * 0.4, y0), (x + cw + tip * 0.6, ym),
               (x + cw - tip * 0.4, y0 + hh), (x - tip * 0.4, y0 + hh), (x + tip * 0.6, ym)]
    fc_s = PAL["blue_m"] if i % 2 == 0 else PAL["blue_l"]
    ax.add_patch(Polygon(pts, closed=True, fc=fc_s, ec=PAL["blue_ec"], lw=0.85, joinstyle="miter", zorder=3))
    cx_t = x + cw / 2 + (0.4 if 0 < i < n - 1 else 0.0)
    txt(ax, cx_t, y0 + hh - 3.6, f"Stage {i + 1}", size=8.0, color=PAL["blue_ec"], weight="bold", z=5)
    txt(ax, cx_t, y0 + 4.0, name, size=8.2, weight="bold", color=PAL["ink"], z=5)

    # ---------------- 2. ROW 2: LEFT-ACCENTED F01-F17 CARDS ----------------
    last_y = y0 - 2.8 - len(fields) * ch - (len(fields) - 1) * cg
    ax.plot([x + cw / 2] * 2, [y0, last_y], color=PAL["edge"], lw=0.75, zorder=1)
    ax.plot([x + cw / 2] * 2, [last_y, 32.0], color=PAL["dash"], lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)

    for j, (code, lab) in enumerate(fields):
        y = y0 - 2.8 - ch - j * (ch + cg)
        is_crit = code in CRITICAL
        fc_c = PAL["sand_l"] if is_crit else "#FFFFFF"
        ec_c = PAL["sand_ec"] if is_crit else PAL["edge"]
        bar_c = PAL["sand_ec"] if is_crit else PAL["blue_ec"]
        rect(ax, x, y, cw, ch, fc=fc_c, ec=ec_c, lw=0.75, shadow=True, z=2)
        rect(ax, x, y, 1.5, ch, fc=bar_c, ec=ec_c, lw=0.5, z=3)

        code_lbl = f"{code}†" if code in PROVISIONAL else code
        txt(ax, x + 2.6, y + ch - 2.5, code_lbl, size=8.0, weight="bold", color=PAL["ink"], ha="left", z=4)
        txt(ax, x + 2.6, y + 3.7, lab, size=8.0, color=PAL["ink"], ha="left", va="center",
            linespacing=1.12, z=4)

# ---------------- 3. ROW 3: HORIZONTAL RULE + 4 LEFT-BAR WARNING CALLOUT CARDS ----------------
ax.plot([2.0, W - 2.0], [28.6, 28.6], color=PAL["rose_ec"], lw=0.85, zorder=2)
# Center the 2-line heading inside the 43 mm clear span between the two inner vertical drops (x=65.5..108.5)
ax.text(W / 2, 28.6, "  Primary sources of\nexperimental bias & variance  ",
        fontsize=8.0, fontweight="bold", color=PAL["rose_ec"], ha="center", va="center",
        linespacing=1.05, zorder=6,
        bbox=dict(boxstyle="square,pad=0.14", fc="#FFFFFF", ec="none"))

m_gap = 2.8
mw = (W - 4.0 - 3 * m_gap) / 4
mxs = [2.0 + k * (mw + m_gap) for k in range(4)]

# Routing lines along y = 32.0 into the 4 callouts (drop straight to card top y = 24.4)
ax.plot([xs[0] + cw / 2, xs[1] + cw / 2], [32.0, 32.0], color=PAL["dash"], lw=0.75, ls=(0, (2.5, 1.8)), zorder=2)
ax.plot([xs[4] + cw / 2, xs[5] + cw / 2], [32.0, 32.0], color=PAL["dash"], lw=0.75, ls=(0, (2.5, 1.8)), zorder=2)

card_bot, card_h = 8.4, 15.6
card_top = card_bot + card_h
for cd_i, x_src in [(0, (xs[0] + xs[1] + cw) / 2), (1, xs[2] + cw / 2),
                    (2, xs[3] + cw / 2), (3, (xs[4] + xs[5] + cw) / 2)]:
    xc = mxs[cd_i] + mw / 2
    ortho_arrow(ax, [(x_src, 32.0), (xc, 32.0), (xc, card_top + 0.15)],
                color=PAL["dash"], lw=0.8, ls=(0, (2.5, 1.8)), head=3.6, z=4)

mechs = [
    ("Data & split bias", f"223 edges · F03 {F03_PCT:.0f}%", f"split = {PCT_SPLIT}% var. ({CROSS_DMIN:.1f} pp)"),
    ("Seed & init noise", rf"1-run $\Delta_{{\min}}$: {DMIN_NEU:.2f}/{DMIN_GC10:.2f} pp", "unmatched init / recipe"),
    ("Selection optimism", f"Val > test by +{VAL_TEST:.2f} pp", f"(YOLO11n; F08: {F08_PCT:.1f}%)"),
    ("Unverifiable claims", "Copying not ruled out (53%)", f"F16 {F16_PCT:.1f}%, F17 {F17_PCT:.1f}%"),
]
for k, (mt, l1, l2) in enumerate(mechs):
    mx = mxs[k]
    rect(ax, mx, card_bot, mw, card_h, fc="#FFFAF8", ec=PAL["edge"], lw=0.75, shadow=True, z=3)
    rect(ax, mx, card_bot, 2.0, card_h, fc=PAL["rose_ec"], ec=PAL["rose_ec"], lw=0.5, z=4)
    cx_m = mx + 2.0 + (mw - 2.0) / 2
    txt(ax, cx_m, card_top - 2.9, mt, size=8.1, weight="bold", color=PAL["ink"], z=5)
    txt(ax, cx_m, card_top - 7.8, l1, size=8.0, color=PAL["ink"], z=5)
    txt(ax, cx_m, card_top - 12.4, l2, size=8.0, color=PAL["ink"], z=5)

# ---------------- 4. LEFT-ACCENT SWATCH LEGEND ----------------
yl = 3.6
rect(ax, 2.0, yl - 1.7, 5.2, 3.4, fc=PAL["sand_l"], ec=PAL["sand_ec"], lw=0.75, z=2)
rect(ax, 2.0, yl - 1.7, 1.2, 3.4, fc=PAL["sand_ec"], ec=PAL["sand_ec"], lw=0.5, z=3)
txt(ax, 8.4, yl, "= Verification-critical items (F03, F04, F08, F12, F13, F17)", size=8.0, ha="left")

rect(ax, 84.0, yl - 1.7, 5.2, 3.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=2)
rect(ax, 84.0, yl - 1.7, 1.2, 3.4, fc=PAL["blue_ec"], ec=PAL["edge"], lw=0.5, z=3)
txt(ax, 90.4, yl, "= Core protocol parameters", size=8.0, ha="left")

txt(ax, 172.0, yl, "† Provisional interpretive items", size=8.0, color=PAL["mute"], ha="right")

save(fig, "fig03_protocol_pipeline")
print("Saved redesigned fig03_protocol_pipeline.pdf and .png")
