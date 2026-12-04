"""Fig. 13: Origin of near-duplicate leakage and paired counterfactual design (JIM Visio style)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from style_jim_diagram import *

_P2 = Path(__file__).resolve().parents[2]


def _load_json(p: Path) -> dict:
    if not p.exists():
        raise FileNotFoundError(f"Missing required stats JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_cf_stats() -> dict:
    sp_data = _load_json(_P2 / "benchmark" / "split_designs" / "neu_counterfactual_k10_splits.json")
    c297 = _load_json(_P2 / "results" / "cloud_297_comprehensive_stats.json")
    splits = sp_data["splits"]
    n_tr = [s["n_train_matched"] for s in splits]
    n_val = [s["n_val_clean"] for s in splits]
    n_lk = [s["n_test_leaked"] for s in splits]
    n_pt = [s["n_train_partners_P_leak"] for s in splits]
    n_cl = [s["n_test_all"] - s["n_test_leaked"] for s in splits]
    tot_lk = sum(n_lk)

    k10 = c297["counterfactual_k10"]["split_level_k10"]
    d_leak = float(k10["map50"]["delta_leak"]["mean"])
    d_clean = float(k10["map50"]["delta_clean"]["mean"])
    d_all50 = float(k10["map50"]["delta_all"]["mean"])
    d_all95 = float(k10["map50_95"]["delta_all"]["mean"])

    # Exact verified K0 patches pair (c1=1, c2=1 in 349-pair human audit)
    ex_edge = next(
        e for e in splits[0]["leaked_partner_edges"]
        if e["test_stem"] == "patches_57" and e["train_partner_stem"] == "patches_59"
    )
    ex_ov_pct = round(float(ex_edge["overlap_fraction"]) * 100)
    ex_ncc = float(ex_edge["pixel_ncc"])

    return {
        "tr_rng": f"{min(n_tr):,}–{max(n_tr):,}",
        "val_rng": f"{min(n_val)}–{max(n_val)}",
        "lk_rng": f"{min(n_lk)}–{max(n_lk)}",
        "cl_rng": f"{min(n_cl)}–{max(n_cl)}",
        "pt_rng": f"{min(n_pt)}–{max(n_pt)}",
        "tot_lk": tot_lk,
        "d_leak": d_leak,
        "d_clean": d_clean,
        "d_all50": d_all50,
        "d_all95": d_all95,
        "ex_ov_pct": ex_ov_pct,
        "ex_ncc": ex_ncc,
    }


def _place_thumb(fig, ax, img_path: Path, x_mm: float, y_mm: float, size_mm: float,
                 ec: str, W: float, H: float, fall_label: str = ""):
    if img_path.exists():
        ax_i = fig.add_axes([x_mm / W, y_mm / H, size_mm / W, size_mm / H], zorder=6)
        im = np.asarray(Image.open(img_path).convert("L"))
        ax_i.imshow(im, cmap="gray", vmin=0, vmax=255)
        for sp in ax_i.spines.values():
            sp.set_color(ec)
            sp.set_linewidth(0.95)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
    else:
        from matplotlib.patches import Ellipse
        rect(ax, x_mm, y_mm, size_mm, size_mm, fc="#C6CBD0", ec=ec, lw=0.95, z=6)
        ax.add_patch(Ellipse((x_mm + size_mm * 0.52, y_mm + size_mm * 0.48),
                             size_mm * 0.34, size_mm * 0.62, fc="#4A5158", ec="none", zorder=7))
        if fall_label:
            txt(ax, x_mm + size_mm / 2, y_mm + size_mm * 0.80, fall_label, size=8.0, color="#111111", z=8)


ST = _load_cf_stats()
W, H = W2, 114.0
fig, ax = canvas(W, H)

IMG_DIR = _P2 / "benchmark" / "datasets" / "neu_grouped_v6" / "images"
IMG_TEST = IMG_DIR / "train" / "patches_57.jpg"
IMG_PART = IMG_DIR / "train" / "patches_59.jpg"
IMG_REPL = IMG_DIR / "train" / "patches_224.jpg"

# ==================== PANEL (a) ====================
dashed_group(ax, 2.0, 70.5, W - 4.0, 40.5,
             title="(a)  Origin of near-duplicate leakage and confounding in naive comparisons",
             fc="#FAFAFA", ec=PAL["dash"], lw=0.75, title_bg="#FFFFFF", title_size=8.4, z=1)

# Left: Line-scan strip + crops + thumbnails (x = 4.0..56.5)
from matplotlib.patches import Ellipse
rect(ax, 4.0, 72.5, 52.5, 35.0, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, shadow=True, z=2)
rect(ax, 6.0, 98.5, 48.5, 7.2, fc="#B9C0C7", ec=PAL["edge"], lw=0.65, z=3)
for cx_b, cy_b, bw_b, bh_b in [(21.5, 102.0, 7.2, 4.6), (31.0, 101.6, 5.2, 4.2), (43.0, 102.2, 4.4, 3.8)]:
    ax.add_patch(Ellipse((cx_b, cy_b), bw_b, bh_b, fc="#4E555E", ec="none", alpha=0.88, zorder=4))
ax.add_patch(Rectangle((14.0, 99.0), 17.5, 6.2, fc="none", ec=PAL["blue_ec"], lw=1.05, ls="--", zorder=5))
ax.add_patch(Rectangle((19.5, 99.0), 17.5, 6.2, fc="none", ec=PAL["sand_ec"], lw=1.05, ls="--", zorder=5))
txt(ax, 30.25, 96.2, "Plausible origin · shifted / 90° crops", size=8.0, color=PAL["mute"], z=4)

_place_thumb(fig, ax, IMG_TEST, 6.0, 78.2, 13.4, PAL["edge"], W, H, "57")
_place_thumb(fig, ax, IMG_PART, 41.0, 78.2, 13.4, PAL["edge"], W, H, "59")
txt(ax, 12.7, 75.0, "patches_57", size=8.0, style="italic", z=5)
txt(ax, 47.7, 75.0, "patches_59", size=8.0, style="italic", z=5)
rect(ax, 21.1, 81.2, 18.2, 7.6, fc=PAL["bg"], ec=PAL["dash"], lw=0.6, z=4)
txt(ax, 30.2, 85.0, rf"$\Omega = {ST['ex_ov_pct']}\%$" + "\n" + rf"$\mathrm{{NCC}} = {ST['ex_ncc']:.3f}$",
    size=8.0, linespacing=1.06, z=5)

arrow(ax, (57.0, 90.0), (64.5, 90.0), color=PAL["edge"], lw=0.85, head=4.0, z=4)
txt(ax, 60.75, 94.6, "8:1:1\nsplit", size=8.0, color=PAL["mute"], linespacing=0.98, z=5)

# Middle: Naive split boundary crossing (x = 65.0..108.0)
rect(ax, 65.0, 72.5, 43.0, 35.0, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, shadow=True, z=2)
rect(ax, 67.1, 95.8, 38.8, 9.8, fc=PAL["sand_l"], ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 86.5, 102.6, "Train (random)", size=8.0, weight="bold", z=4)
txt(ax, 86.5, 98.2, "contains patches_59", size=8.0, z=4)

ax.plot([77.5, 77.5], [85.2, 95.8], color=PAL["rose_ec"], lw=0.95, ls=(0, (2.2, 1.5)), zorder=3)
rect(ax, 68.8, 86.8, 35.4, 7.2, fc=PAL["rose_l"], ec=PAL["rose_ec"], lw=0.65, z=4)
txt(ax, 86.5, 90.4, "74 cross-split edges\n(32 train–test)", size=7.2, weight="bold", linespacing=1.06, z=5)

rect(ax, 67.1, 74.5, 38.8, 10.7, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 86.5, 82.6, "Test set", size=8.0, weight="bold", z=4)
rect(ax, 67.8, 75.8, 21.4, 4.8, fc=PAL["sand_m"], ec=PAL["edge"], lw=0.65, z=4)
txt(ax, 78.5, 78.2, r"$T_{\mathrm{leak}}$ (patches_57)", size=7.4, weight="bold", z=5)
rect(ax, 90.0, 75.8, 14.8, 4.8, fc="#FFFFFF", ec=PAL["edge"], lw=0.65, z=4)
txt(ax, 97.4, 78.2, r"$T_{\mathrm{clean}}$", size=7.6, weight="bold", z=5)

arrow(ax, (108.5, 90.0), (116.0, 90.0), color=PAL["edge"], lw=0.85, head=4.0, z=4)
txt(ax, 112.25, 94.6, "naive\ntest", size=8.0, color=PAL["mute"], linespacing=0.98, z=5)

# Right: Confounded naive comparison (x = 116.5..170.0)
rect(ax, 116.5, 72.5, 53.5, 35.0, fc=PAL["rose_l"], ec=PAL["edge"], lw=0.75, shadow=True, z=2)
txt(ax, 143.25, 104.0, "Confounded naive comparison", size=8.3, weight="bold", z=4)
rect(ax, 119.0, 93.2, 48.5, 7.6, fc="#FFFFFF", ec=PAL["edge"], lw=0.65, z=3)
txt(ax, 143.25, 97.0, r"$\mathrm{Score}(T_{\mathrm{leak}}) - \mathrm{Score}(T_{\mathrm{clean}})$",
    size=8.1, weight="bold", z=4)
txt(ax, 118.8, 88.2, "• Half of scratches lie in dup. graph", size=8.0, ha="left", z=4)
txt(ax, 118.8, 82.5, "• +5.6 pp pooled AP at 0 partners", size=8.0, ha="left", z=4)
txt(ax, 118.8, 76.2, "→ Mixes leakage with difficulty", size=8.0, weight="bold", ha="left", z=4)

# ==================== PANEL (b) ====================
dashed_group(ax, 2.0, 1.8, W - 4.0, 64.5,
             title=r"(b)  Paired counterfactual partner-swap protocol ($K = 10$ splits $\times$ 5 seeds, YOLO11n on NEU-DET)",
             fc="#FAFAFA", ec=PAL["dash"], lw=0.75, title_bg="#FFFFFF", title_size=8.4, z=1)

# Left column: Fixed Held-Out Data (x = 4.0..41.5, y = 3.8..62.0)
rect(ax, 4.0, 3.8, 37.5, 58.2, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.8, shadow=True, z=2)
txt(ax, 22.75, 59.0, "Fixed Evaluation Sets", size=8.1, weight="bold", z=4)
txt(ax, 22.75, 55.6, "Shared by L & C within split", size=7.4, color=PAL["mute"], z=4)

rect(ax, 5.8, 40.6, 33.9, 13.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 22.75, 50.8, f"Clean Val ({ST['val_rng']})", size=8.0, weight="bold", z=4)
txt(ax, 22.75, 45.2, "All partners of Train\nand Test removed", size=8.0, color=PAL["mute"], linespacing=1.06, z=4)

rect(ax, 5.8, 5.6, 33.9, 33.2, fc="#FFFFFF", ec=PAL["edge"], lw=0.75, z=3)
txt(ax, 22.75, 35.8, r"Fixed Test $T_{\mathrm{all}}$ (180)", size=8.1, weight="bold", z=4)

rect(ax, 7.2, 20.4, 31.1, 12.2, fc=PAL["sand_l"], ec=PAL["sand_ec"], lw=0.7, z=4)
txt(ax, 22.75, 29.0, rf"$T_{{\mathrm{{leak}}}}$ ({ST['lk_rng']} / split)", size=7.8, weight="bold", z=5)
txt(ax, 22.75, 23.6, rf"{ST['tot_lk']} cases (210 unique)", size=7.3, z=5)

rect(ax, 7.2, 7.4, 31.1, 11.2, fc=PAL["bg"], ec=PAL["dash"], lw=0.65, z=4)
txt(ax, 22.75, 15.0, rf"$T_{{\mathrm{{clean}}}}$ ({ST['cl_rng']} / split)", size=8.0, weight="bold", z=5)
txt(ax, 22.75, 10.0, "Negative control", size=8.0, color=PAL["mute"], z=5)

# Middle column: Condition L vs Condition C (x = 45.5..117.5)
# Condition L (top)
rect(ax, 45.5, 37.5, 72.0, 24.5, fc=PAL["sand_l"], ec=PAL["edge"], lw=0.8, shadow=True, z=2)
txt(ax, 47.8, 59.0, "Condition L: Trained with partners", size=8.2, weight="bold", ha="left", z=4)

rect(ax, 47.4, 44.2, 31.0, 12.0, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 62.9, 52.0, "Shared clean", size=8.0, weight="bold", z=4)
txt(ax, 62.9, 47.4, "training core", size=8.0, color=PAL["mute"], z=4)

rect(ax, 79.8, 44.2, 35.8, 12.0, fc="#FFFFFF", ec=PAL["sand_ec"], lw=0.75, z=3)
_place_thumb(fig, ax, IMG_PART, 81.2, 46.2, 8.0, PAL["edge"], W, H, "P")
txt(ax, 90.6, 52.2, rf"$P_{{\mathrm{{leak}}}}$ ({ST['pt_rng']})", size=8.0, weight="bold", ha="left", z=4)
txt(ax, 90.6, 47.4, rf"partner of $T_{{\mathrm{{leak}}}}$", size=8.0, ha="left", z=4)

rect(ax, 47.4, 39.0, 68.2, 4.0, fc="#FFFFFF", ec=PAL["dash"], lw=0.6, z=3)
txt(ax, 81.5, 41.0, "Dose series (3 splits × 3 seeds): 0 · 25 · 50 · 75 · 100%", size=7.2, z=4)

# Swap bar (y = 29.8..36.0)
rect(ax, 47.0, 30.2, 46.5, 5.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 70.25, 32.9, rf"Same $N$ ({ST['tr_rng']}) & classes", size=8.0, weight="bold", z=4)
arrow(ax, (97.6, 37.2), (97.6, 28.6), color=PAL["edge"], lw=0.85, head=3.8, z=4)
arrow(ax, (97.6, 28.6), (97.6, 37.2), color=PAL["edge"], lw=0.85, head=3.8, z=4)
txt(ax, 99.6, 32.9, "1-for-1 swap", size=8.0, weight="bold", ha="left", z=4)

# Condition C (bottom)
rect(ax, 45.5, 3.8, 72.0, 24.5, fc=PAL["green_l"], ec=PAL["edge"], lw=0.8, shadow=True, z=2)
txt(ax, 47.8, 25.3, "Condition C: Partners replaced", size=8.2, weight="bold", ha="left", z=4)

rect(ax, 47.4, 10.5, 31.0, 12.0, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=3)
txt(ax, 62.9, 18.3, "Identical clean", size=8.0, weight="bold", z=4)
txt(ax, 62.9, 13.7, "training core", size=8.0, color=PAL["mute"], z=4)

rect(ax, 79.8, 10.5, 35.8, 12.0, fc="#FFFFFF", ec=PAL["green_ec"], lw=0.75, z=3)
_place_thumb(fig, ax, IMG_REPL, 81.2, 12.5, 8.0, PAL["edge"], W, H, "R")
txt(ax, 90.6, 18.5, rf"Repl. $R$ ({ST['pt_rng']})", size=7.8, weight="bold", ha="left", z=4)
txt(ax, 90.6, 13.7, "unlinked to test set", size=7.3, ha="left", z=4)

rect(ax, 47.4, 5.3, 68.2, 4.0, fc="#FFFFFF", ec=PAL["dash"], lw=0.6, z=3)
txt(ax, 81.5, 7.3, rf"Same class counts as $P_{{\mathrm{{leak}}}}$ · zero graph edges to $T_{{\mathrm{{all}}}}$",
    size=7.4, z=4)

# Arrows into L/C and converging at operator circle (-) -> Results
arrow(ax, (41.7, 49.8), (45.2, 49.8), color=PAL["edge"], lw=0.8, head=3.6, z=4)
arrow(ax, (41.7, 16.0), (45.2, 16.0), color=PAL["edge"], lw=0.8, head=3.6, z=4)

opx, opy = 122.4, 32.9
ortho_arrow(ax, [(117.5, 49.8), (opx, 49.8), (opx, opy + 2.8)], color=PAL["edge"], lw=0.8, head=3.4, z=4)
ortho_arrow(ax, [(117.5, 16.0), (opx, 16.0), (opx, opy - 2.8)], color=PAL["edge"], lw=0.8, head=3.4, z=4)
op_circle(ax, opx, opy, "−", r=2.6, fc="#FFFFFF", ec=PAL["edge"], lw=0.85, size=10.5, z=6)
arrow(ax, (opx + 2.6, opy), (127.6, opy), color=PAL["edge"], lw=0.85, head=3.8, z=4)

# Right column: Clean Thin-Ruled Outcome Ledger (x = 128.0..170.0)
rect(ax, 128.0, 3.8, 42.0, 58.2, fc="#FFFFFF", ec=PAL["edge"], lw=0.85, shadow=True, z=2)
rect(ax, 128.0, 52.8, 42.0, 9.2, fc=PAL["gray_l"], ec=PAL["edge"], lw=0.85, z=3)
txt(ax, 149.0, 58.6, r"Paired $\Delta = \mathrm{L} - \mathrm{C}$", size=8.4, weight="bold", z=4)
txt(ax, 149.0, 54.4, r"5 seeds $\times$ $K=10$ splits", size=8.0, color=PAL["mute"], z=4)

rows_out = [
    (PAL["sand_l"], r"$T_{\mathrm{leak}}$ (leaked subset)",
     f"+{ST['d_leak']:.2f} pp (mAP@0.5)", "isolates leakage effect"),
    (PAL["bg"], r"$T_{\mathrm{clean}}$ (neg. control)",
     f"{ST['d_clean']:+.2f}".replace("-", "\u2212") + " pp (mAP@0.5)", "95% CI [−0.85, +0.38]"),
    (PAL["blue_l"], r"$T_{\mathrm{all}}$ (full benchmark)",
     f"+{ST['d_all50']:.2f} (@0.5), +{ST['d_all95']:.2f} (50:95) pp", "reg. pairs (64 outside)"),
]
oy = 51.0
oh = 14.2
for idx_r, (fc_o, t_o, val_o, sub_o) in enumerate(rows_out):
    rect(ax, 129.8, oy - oh, 38.4, oh, fc=fc_o, ec=PAL["edge"], lw=0.65, z=3)
    txt(ax, 149.0, oy - 3.0, t_o, size=7.8, weight="bold", z=4)
    txt(ax, 149.0, oy - 7.3, val_o, size=7.2 if idx_r == 2 else 7.8, weight="bold", z=4)
    txt(ax, 149.0, oy - 11.4, sub_o, size=7.6, color=PAL["mute"], z=4)
    oy -= oh + 1.6

save(fig, "figE0_counterfactual_design")
print("Saved redesigned figE0_counterfactual_design.pdf and .png")
