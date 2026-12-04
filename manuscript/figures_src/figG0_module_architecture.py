"""Fig. G0: Controlled YOLO11n insertion slot, 3D feature cuboids, and matched designs (JIM style)."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from style_jim_diagram import *

_P2 = Path(__file__).resolve().parents[2]


def _load_fix100_counts() -> dict:
    p = _P2 / "results" / "cloud_fix100_stats.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing required stats JSON: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    return {
        "n_runs": int(d["integrity"]["n_runs_verified"]),
        "n_mod": int(d["mod10s"]["n_runs"]),
        "n_si": int(d["split_interaction"]["n_runs"]),
    }


def _init_badge(ax, cx: float, cy: float, coco: bool = True, scale: float = 1.0, z: int = 7):
    """Crisp non-locking initialization badge (filled navy = COCO-initialized; warm outline = newly initialized)."""
    bw, bh = 3.2 * scale, 2.2 * scale
    if coco:
        rect(ax, cx - bw / 2, cy - bh / 2, bw, bh, fc=PAL["blue_ec"], ec="#111111", lw=0.45, r=0.4, z=z)
        txt(ax, cx, cy - 0.05, "C", size=6.6 * scale, color="#FFFFFF", weight="bold", z=z + 1)
    else:
        rect(ax, cx - bw / 2, cy - bh / 2, bw, bh, fc=PAL["rose_m"], ec=PAL["rose_ec"], lw=0.65, r=0.4, z=z)
        txt(ax, cx, cy - 0.05, "N", size=6.6 * scale, color=PAL["rose_ec"], weight="bold", z=z + 1)


FC = _load_fix100_counts()
W, H = W2, 114.0
fig, ax = canvas(W, H)

IMG_INP = _P2 / "benchmark" / "datasets" / "neu_grouped_v6" / "images" / "train" / "inclusion_246.jpg"

# ==================== PANEL (a): Architecture & 493/499 COCO Transfer ====================
dashed_group(ax, 2.0, 2.0, 116.0, 108.0,
             title="(a)  YOLO11n insertion slot and verified 493/499 COCO weight transfer",
             fc="#FAFAFA", ec=PAL["dash"], lw=0.75, title_bg="#FFFFFF", title_size=8.3, z=1)

# Top COCO bracket spanning Backbone + PAN-FPN Neck
bx0, bx1, by = 18.2, 64.2, 101.2
ax.plot([bx0, bx0, bx1, bx1], [by - 1.4, by, by, by - 1.4], color=PAL["edge"], lw=0.85, zorder=4)
txt(ax, (bx0 + bx1) / 2, by + 1.0, "378 COCO tensors intact (L0–L22)",
    size=8.0, weight="bold", va="bottom", z=5)

# Flow vertical range
fy_bot, fy_h = 60.5, 36.5
fy_mid = fy_bot + fy_h / 2

# 1. Input image (x = 4.0..15.2)
tx, ty, ts = 4.2, fy_mid - 5.5, 11.0
if IMG_INP.exists():
    ax_i = fig.add_axes([tx / W, ty / H, ts / W, ts / H], zorder=6)
    ax_i.imshow(np.asarray(Image.open(IMG_INP).convert("L")), cmap="gray", vmin=0, vmax=255)
    for sp in ax_i.spines.values():
        sp.set_color(PAL["edge"])
        sp.set_linewidth(0.85)
    ax_i.set_xticks([])
    ax_i.set_yticks([])
else:
    rect(ax, tx, ty, ts, ts, fc="#9BA3AB", ec=PAL["edge"], lw=0.8, z=5)
    ax.plot([tx + 3.4, tx + 3.4], [ty + 1.4, ty + 4.8], color="#4A525A", lw=1.2, zorder=6)
    ax.plot([tx + 9.2, tx + 9.2], [ty + 1.0, ty + 10.0], color="#3A4046", lw=1.6, zorder=6)
txt(ax, tx + ts / 2, ty - 3.6, "Input\n640×640", size=8.0, linespacing=1.02, z=5)
arrow(ax, (tx + ts + 0.3, fy_mid), (18.0, fy_mid), color=PAL["edge"], lw=0.8, head=3.4, z=5)

# 2. Backbone (L0-L10) (x = 18.2..36.4)
rect(ax, 18.2, fy_bot, 18.2, fy_h, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.8, shadow=True, z=2)
txt(ax, 25.8, fy_bot + fy_h - 3.4, "Backbone", size=8.1, weight="bold", z=4)
txt(ax, 25.8, fy_bot + fy_h - 7.4, "(L0–L10)", size=8.0, color=PAL["mute"], z=4)
_init_badge(ax, 34.2, fy_bot + fy_h - 3.4, coco=True, scale=0.92, z=7)
for yb, lb in [(fy_bot + 19.8, "C3k2 P3–P5"),
               (fy_bot + 12.6, "SPPF (L9)"),
               (fy_bot + 5.4, "C2PSA (L10)")]:
    rect(ax, 19.4, yb - 2.4, 15.8, 4.8, fc="#FFFFFF", ec=PAL["edge"], lw=0.65, z=3)
    txt(ax, 27.3, yb, lb, size=7.3, z=4)

# 3. PAN-FPN Neck (L11-L22) with true 3D feature-map cuboids (x = 39.2..64.2)
arrow(ax, (36.6, fy_mid), (39.0, fy_mid), color=PAL["edge"], lw=0.8, head=3.2, z=5)
rect(ax, 39.2, fy_bot, 25.0, fy_h, fc="#F4F7FC", ec=PAL["blue_ec"], lw=0.75, shadow=True, z=2)
txt(ax, 49.5, fy_bot + fy_h - 3.4, "PAN-FPN Neck", size=8.0, weight="bold", z=4)
txt(ax, 49.5, fy_bot + fy_h - 7.4, "(L11–L22)", size=8.0, color=PAL["mute"], z=4)
_init_badge(ax, 61.8, fy_bot + fy_h - 3.4, coco=True, scale=0.92, z=7)

scale_ys = [fy_bot + 21.8, fy_bot + 13.0, fy_bot + 4.2]
cuboid_specs = [
    (5.4, 5.2, 1.5, 1.2, "P3 (64ch)"),
    (4.6, 4.8, 1.8, 1.2, "P4 (128ch)"),
    (3.8, 4.4, 2.1, 1.2, "P5 (256ch)"),
]
for sy, (cw3, ch3, dx3, dy3, slab_lbl) in zip(scale_ys, cuboid_specs):
    cuboid_3d(ax, 40.4, sy - ch3 / 2, cw3, ch3, dx3, dy3,
              fc_front=PAL["blue_l"], fc_top=PAL["blue_m"], fc_side=PAL["blue_d"],
              ec=PAL["edge"], lw=0.6, z=4)
    txt(ax, 48.2, sy, slab_lbl, size=8.0, ha="left", z=5)

# 4. Controlled Plug-in Slot (L23-L25) with 3D cuboids (x = 67.6..87.8)
rect(ax, 67.6, fy_bot, 20.2, fy_h, fc="#F9FCF8", ec=PAL["green_ec"], lw=0.85, ls="--", z=2)
txt(ax, 76.0, fy_bot + fy_h - 3.4, "Plug-in Slot", size=8.0, weight="bold", z=4)
txt(ax, 76.0, fy_bot + fy_h - 7.4, "(L23–L25)", size=8.0, color=PAL["mute"], z=4)
_init_badge(ax, 85.6, fy_bot + fy_h - 3.4, coco=False, scale=0.92, z=7)

for sy, mod_lbl in zip(scale_ys, ["P3 Mod", "P4 Mod", "P5 Mod"]):
    arrow(ax, (64.3, sy), (67.4, sy), color=PAL["edge"], lw=0.75, head=2.9, z=5)
    cuboid_3d(ax, 69.2, sy - 2.3, 4.6, 4.6, 1.7, 1.2,
              fc_front=PAL["green_l"], fc_top=PAL["green_m"], fc_side=PAL["green_d"],
              ec=PAL["edge"], lw=0.6, z=4)
    txt(ax, 76.6, sy, mod_lbl, size=8.0, weight="bold", ha="left", z=5)
    arrow(ax, (87.9, sy), (91.0, sy), color=PAL["edge"], lw=0.75, head=2.9, z=5)

# 5. Detect Head (L23 or L26) (x = 91.2..115.8)
rect(ax, 91.2, fy_bot, 24.6, fy_h, fc="#FFFFFF", ec=PAL["edge"], lw=0.8, shadow=True, z=2)
txt(ax, 103.5, fy_bot + fy_h - 3.4, "Detect Head", size=8.1, weight="bold", z=4)
txt(ax, 103.5, fy_bot + fy_h - 7.4, "(L23 or L26)", size=8.0, color=PAL["mute"], z=4)

rect(ax, 92.4, fy_bot + 13.0, 22.2, 12.2, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.7, z=3)
_init_badge(ax, 112.0, fy_bot + 22.8, coco=True, scale=0.80, z=7)
txt(ax, 101.6, fy_bot + 21.4, "115 COCO", size=7.6, weight="bold", z=5)
txt(ax, 103.5, fy_bot + 16.0, "box+DFL+stem", size=7.2, z=5)

rect(ax, 92.4, fy_bot + 1.8, 22.2, 9.6, fc=PAL["sand_m"], ec=PAL["rose_ec"], lw=0.75, z=3)
_init_badge(ax, 112.0, fy_bot + 9.2, coco=False, scale=0.80, z=7)
txt(ax, 101.4, fy_bot + 7.8, "6 cls tensors", size=7.5, weight="bold", z=5)
txt(ax, 103.5, fy_bot + 3.6, "(80→6) new", size=7.1, color=PAL["mute"], z=5)

# Dashed callout lines from Plug-in Slot -> Module options detail box
ax.plot([67.6, 4.0], [fy_bot, 50.8], color=PAL["dash"], lw=0.7, ls=(0, (2.5, 1.8)), zorder=2)
ax.plot([87.8, 115.8], [fy_bot, 50.8], color=PAL["dash"], lw=0.7, ls=(0, (2.5, 1.8)), zorder=2)

# ---------------- DETAIL BOX: 4 Module Options ----------------
dashed_group(ax, 4.0, 12.8, 111.8, 38.0,
             title="Module options inserted at P3, P4, P5",
             fc="#FFFFFF", ec=PAL["green_ec"], lw=0.75, title_bg="#FFFFFF", title_size=8.1, z=2)

vw, vgap = 25.4, 2.0
vx0 = 6.1
vy_top, vh = 46.6, 31.8

for idx_v in range(4):
    vx = vx0 + idx_v * (vw + vgap)
    vcx = vx + vw / 2
    if idx_v == 0:
        rect(ax, vx, vy_top - vh, vw, vh, fc=PAL["bg"], ec=PAL["edge"], lw=0.75, shadow=True, z=3)
        txt(ax, vcx, vy_top - 4.0, "YOLO11n-base", size=8.1, weight="bold", z=5)
        arrow(ax, (vx + 4.5, vy_top - 13.0), (vx + vw - 4.5, vy_top - 13.0),
              color=PAL["edge"], lw=0.85, head=3.5, z=5)
        txt(ax, vcx, vy_top - 18.6, "Bypass\n(Detect L23)", size=8.0, linespacing=1.06, z=5)
        rect(ax, vx + 1.8, vy_top - vh + 2.0, vw - 3.6, 5.4, fc="#FFFFFF", ec=PAL["dash"], lw=0.6, z=4)
        txt(ax, vcx, vy_top - vh + 4.7, "+0 tensors", size=8.0, weight="bold", z=5)
    elif idx_v == 1:
        rect(ax, vx, vy_top - vh, vw, vh, fc=PAL["green_l"], ec=PAL["edge"], lw=0.75, shadow=True, z=3)
        txt(ax, vcx, vy_top - 4.0, "+CBAM", size=8.1, weight="bold", z=5)
        rect(ax, vx + 2.2, vy_top - 14.5, 9.2, 5.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.6, z=4)
        txt(ax, vx + 6.8, vy_top - 11.8, "Ch.", size=8.0, z=5)
        arrow(ax, (vx + 11.5, vy_top - 11.8), (vx + 13.8, vy_top - 11.8), color=PAL["edge"], lw=0.7, head=2.8, z=5)
        rect(ax, vx + 14.0, vy_top - 14.5, 9.2, 5.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.6, z=4)
        txt(ax, vx + 18.6, vy_top - 11.8, "Sp.", size=8.0, z=5)
        txt(ax, vcx, vy_top - 19.6, "Channel + spatial", size=8.0, z=5)
        rect(ax, vx + 1.8, vy_top - vh + 2.0, vw - 3.6, 5.4, fc="#FFFFFF", ec=PAL["green_ec"], lw=0.6, z=4)
        txt(ax, vcx, vy_top - vh + 4.7, "+9 tensors", size=8.0, weight="bold", z=5)
    elif idx_v == 2:
        rect(ax, vx, vy_top - vh, vw, vh, fc=PAL["green_l"], ec=PAL["edge"], lw=0.75, shadow=True, z=3)
        txt(ax, vcx, vy_top - 4.0, "+EMA", size=8.1, weight="bold", z=5)
        rect(ax, vx + 2.2, vy_top - 14.5, 9.2, 5.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.6, z=4)
        txt(ax, vx + 6.8, vy_top - 11.8, "Pool", size=8.0, z=5)
        arrow(ax, (vx + 11.5, vy_top - 11.8), (vx + 13.8, vy_top - 11.8), color=PAL["edge"], lw=0.7, head=2.8, z=5)
        rect(ax, vx + 14.0, vy_top - 14.5, 9.2, 5.4, fc="#FFFFFF", ec=PAL["edge"], lw=0.6, z=4)
        txt(ax, vx + 18.6, vy_top - 11.8, "Attn", size=8.0, z=5)
        txt(ax, vcx, vy_top - 19.6, "Grouped\nmulti-scale attn.", size=8.0, linespacing=1.02, z=5)
        rect(ax, vx + 1.8, vy_top - vh + 2.0, vw - 3.6, 5.4, fc="#FFFFFF", ec=PAL["green_ec"], lw=0.6, z=4)
        txt(ax, vcx, vy_top - vh + 4.7, "+18 tensors", size=8.0, weight="bold", z=5)
    else:
        rect(ax, vx, vy_top - vh, vw, vh, fc=PAL["sand_l"], ec=PAL["edge"], lw=0.75, shadow=True, z=3)
        txt(ax, vcx, vy_top - 4.0, "+BiFPN", size=8.1, weight="bold", z=5)
        txt(ax, vx + 4.4, vy_top - 11.8, r"$w_0 x$", size=8.0, z=5)
        arrow(ax, (vx + 6.8, vy_top - 11.8), (vcx - 2.5, vy_top - 11.8), color=PAL["edge"], lw=0.7, head=2.6, z=5)
        op_circle(ax, vcx, vy_top - 11.8, "+", r=2.0, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, size=8.5, z=5)
        arrow(ax, (vx + 18.6, vy_top - 11.8), (vcx + 2.5, vy_top - 11.8), color=PAL["edge"], lw=0.7, head=2.6, z=5)
        txt(ax, vx + 21.8, vy_top - 11.8, r"$w_1 f$", size=8.0, z=5)
        txt(ax, vcx, vy_top - 19.6, "Residual\nidentity-init", size=8.0, linespacing=1.02, z=5)
        rect(ax, vx + 1.8, vy_top - vh + 2.0, vw - 3.6, 5.4, fc="#FFFFFF", ec=PAL["sand_ec"], lw=0.6, z=4)
        txt(ax, vcx, vy_top - vh + 4.7, "+24 tensors", size=8.0, weight="bold", z=5)

# Bottom compact verification & initialization legend strip
rect(ax, 4.0, 4.0, 111.8, 6.8, fc="#FFFFFF", ec=PAL["edge"], lw=0.7, z=3)
_init_badge(ax, 6.8, 7.4, coco=True, scale=0.84, z=6)
txt(ax, 9.2, 7.4, "COCO-init (493/499, drift=0)", size=7.1, ha="left", z=5)
_init_badge(ax, 47.4, 7.4, coco=False, scale=0.84, z=6)
txt(ax, 49.8, 7.4, "Newly init. · All layers fine-tuned (SGD FP32, 100 ep)", size=7.0, ha="left", z=5)

# ==================== PANEL (b): Matched Experimental Matrices ====================
dashed_group(ax, 120.5, 2.0, 51.5, 108.0,
             title=f"(b)  Matched re-tests ({FC['n_runs']} runs)",
             fc="#FAFAFA", ec=PAL["dash"], lw=0.75, title_bg="#FFFFFF", title_size=8.3, z=1)

bx_r, bw_r = 122.5, 47.5

# Top matrix: Mod-10S (40 runs)
rect(ax, bx_r, 56.5, bw_r, 49.5, fc="#FFFFFF", ec=PAL["edge"], lw=0.75, shadow=True, z=2)
rect(ax, bx_r, 98.0, bw_r, 8.0, fc=PAL["blue_l"], ec=PAL["edge"], lw=0.75, z=3)
txt(ax, bx_r + bw_r / 2, 102.0, rf"Mod-10S ({FC['n_mod']} runs on $G_0$)",
    size=8.1, weight="bold", z=4)

gx0, gy0 = bx_r + 13.2, 68.8
cw_g, ch_g = 2.8, 4.8
g_gap_x, g_gap_y = 0.45, 1.4
v_names = ["Base", "+CBAM", "+EMA", "+BiFPN"]
v_fcs = [PAL["blue_l"], PAL["green_l"], PAL["green_l"], PAL["sand_l"]]
for r_i, (vn, fc_c) in enumerate(zip(v_names, v_fcs)):
    ry = gy0 + (3 - r_i) * (ch_g + g_gap_y)
    txt(ax, gx0 - 1.0, ry + ch_g / 2, vn, size=8.0, weight="bold", ha="right", z=4)
    for c_i in range(10):
        rx = gx0 + c_i * (cw_g + g_gap_x)
        rect(ax, rx, ry, cw_g, ch_g, fc=fc_c, ec=PAL["edge"], lw=0.55, z=4)
txt(ax, bx_r + bw_r / 2, 64.6, r"Seeds $s_0\text{–}s_9$ (paired, same GPU)", size=8.0, color=PAL["mute"], z=4)
txt(ax, bx_r + bw_r / 2, 59.8, r"Paired $\Delta$ = Variant − Base", size=8.0, weight="bold", z=4)

# Bottom matrix: Split-Interaction (60 runs)
rect(ax, bx_r, 4.0, bw_r, 49.5, fc="#FFFFFF", ec=PAL["edge"], lw=0.75, shadow=True, z=2)
rect(ax, bx_r, 45.5, bw_r, 8.0, fc=PAL["green_l"], ec=PAL["edge"], lw=0.75, z=3)
txt(ax, bx_r + bw_r / 2, 49.5, f"Split-Interaction ({FC['n_si']} runs)",
    size=8.1, weight="bold", z=4)

gx1, gy1 = bx_r + 13.2, 22.8
ch_g2 = 7.8
g2_gap_y = 2.2
for r_i, (vn, fc_c) in enumerate([("Base", PAL["blue_l"]), ("+BiFPN", PAL["sand_l"])]):
    ry = gy1 + (1 - r_i) * (ch_g2 + g2_gap_y)
    txt(ax, gx1 - 1.0, ry + ch_g2 / 2, vn, size=8.0, weight="bold", ha="right", z=4)
    for c_i in range(10):
        rx = gx1 + c_i * (cw_g + g_gap_x)
        rect(ax, rx, ry, cw_g, ch_g2, fc=fc_c, ec=PAL["edge"], lw=0.55, z=4)
        for s_k in range(3):
            ax.add_patch(Circle((rx + cw_g / 2, ry + 1.6 + s_k * 2.3), 0.52,
                                fc=PAL["edge"], ec="none", zorder=5))

txt(ax, bx_r + bw_r / 2, 18.2, r"Splits $G_0\text{–}G_9$ (3 seeds / cell)", size=8.0, color=PAL["mute"], z=4)
txt(ax, bx_r + bw_r / 2, 10.6, "Two-way ANOVA:\nsplit vs. split × architecture",
    size=8.0, weight="bold", linespacing=1.10, z=4)

save(fig, "figG0_module_architecture")
print("Saved redesigned figG0_module_architecture.pdf and .png")
