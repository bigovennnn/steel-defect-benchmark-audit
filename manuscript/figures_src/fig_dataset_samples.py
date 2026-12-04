"""Representative images and public ground-truth boxes for the two audited benchmarks.
NEU-DET: one image per class (200 x 200 px, YOLO-format labels of the source copy).
GC10-DET: one image per class (2048 x 1000 px, Pascal-VOC XML of the Kaggle release).
Only the images listed below are read; edit NEU / GC10 to show other examples."""
from style_jim import *
import re
from pathlib import Path
import numpy as np
from PIL import Image

_BENCH = Path(__file__).resolve().parents[2] / "benchmark"
NEU_ROOT = _BENCH / "paper-try" / "datasets" / "neu"
GC10_ROOT = _BENCH / "datasets" / "raw_gc10_kaggle"
if not NEU_ROOT.exists() or not GC10_ROOT.exists():
    print("[SKIP] Raw NEU-DET / GC10-DET images not present; keeping pre-rendered fig_dataset_samples.pdf")
    raise SystemExit(0)

# (class label, split folder in the source copy, file stem)
NEU = [
    ("Crazing", "test", "crazing_87"),
    ("Inclusion", "val", "inclusion_43"),
    ("Patches", "train", "patches_188"),
    ("Pitted surface", "train", "pitted_surface_66"),
    ("Rolled-in scale", "train", "rolled-in_scale_48"),
    ("Scratches", "train", "scratches_142"),
]
# (class label, Kaggle folder, file stem, XML class name)
GC10 = [
    ("Punching hole", "1", "img_03_425507400_00018", "1_chongkong"),
    ("Welding line", "2", "img_02_425614400_00001", "2_hanfeng"),
    ("Crescent gap", "3", "img_04_424826800_00003", "3_yueyawan"),
    ("Water spot", "4", "img_01_425006600_00599", "4_shuiban"),
    ("Oil spot", "5", "img_02_424799200_00178", "5_youban"),
    ("Silk spot", "6", "img_01_425243300_00467", "6_siban"),
    ("Inclusion", "7", "img_06_425508200_00471", "7_yiwu"),
    ("Rolled pit", "8", "img_03_4402724500_01242", "8_yahen"),
    ("Crease", "9", "img_01_425382900_00002", "9_zhehen"),
    ("Waist folding", "10", "img_06_4402719200_00017", "10_yaozhed"),
]
BOX = C["amber"]


def neu_boxes(split, stem, w=200, h=200):
    out = []
    for line in (NEU_ROOT / "labels" / split / f"{stem}.txt").read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            cx, cy, bw, bh = (float(v) for v in p[1:])
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h))
    return sorted(set(out))


def gc10_boxes(stem, cls):
    s = (GC10_ROOT / "lable" / f"{stem}.xml").read_text(encoding="utf-8", errors="ignore")
    out = []
    for obj in re.findall(r"<object>(.*?)</object>", s, flags=re.S):
        if re.search(r"<name>\s*([^<]+?)\s*</name>", obj).group(1) != cls:
            continue
        x0, y0, x1, y1 = (int(re.search(rf"<{k}>\s*(\d+)", obj).group(1)) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def show(ax, img, boxes, title, lw, raster=None):
    h, w = img.shape   # boxes are in original pixel units; the drawn raster may be a downsampled copy
    ax.imshow(raster if raster is not None else img, cmap="gray", vmin=0, vmax=255, interpolation="none",
              extent=(0, w, h, 0))
    for x, y, bw, bh in boxes:
        # keep the outline inside the frame so that edge-touching boxes stay visible
        x0, y0 = max(x, 0.012 * w), max(y, 0.012 * w)
        x1, y1 = min(x + bw, w - 0.012 * w), min(y + bh, h - 0.012 * w)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=BOX, lw=lw, zorder=3))
    ax.set_rasterization_zorder(3.5)   # image and boxes go into one 600 dpi raster, so every PDF viewer shows them alike
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(C["line"]); sp.set_linewidth(0.6)
    ax.set_title(title, fontsize=8.0, color=C["ink"], pad=2.5)


W, H = W2, 90.0
fig = plt.figure(figsize=(W * MM, H * MM))
mm_x = lambda v: v / W
mm_y = lambda v: v / H
LEFT, RIGHT = 2.0, 2.0

# (a) NEU-DET, six classes
fig.text(mm_x(0.5), 1 - mm_y(0.8), "(a)", fontsize=10, fontweight="bold", va="top")
fig.text(mm_x(8.0), 1 - mm_y(1.1), "NEU-DET: six classes, 200 × 200 px hot-rolled strip images", fontsize=8.0, va="top", color=C["mute"])
n, gap = len(NEU), 2.6
s = (W - LEFT - RIGHT - gap * (n - 1)) / n
top = 10.5
for i, (lab, split, stem) in enumerate(NEU):
    ax = fig.add_axes([mm_x(LEFT + i * (s + gap)), 1 - mm_y(top + s), mm_x(s), mm_y(s)])
    img = np.asarray(Image.open(NEU_ROOT / "images" / split / f"{stem}.jpg").convert("L"))
    show(ax, img, neu_boxes(split, stem, img.shape[1], img.shape[0]), lab, 1.1)

# (b) GC10-DET, ten classes
y_b = top + s + 4.0
fig.text(mm_x(0.5), 1 - mm_y(y_b), "(b)", fontsize=10, fontweight="bold", va="top")
fig.text(mm_x(8.0), 1 - mm_y(y_b + 0.3), "GC10-DET: ten classes, 2048 × 1000 px steel strip images", fontsize=8.0, va="top", color=C["mute"])
cols, gap = 5, 2.6
w = (W - LEFT - RIGHT - gap * (cols - 1)) / cols
h = w * 1000 / 2048
row0 = y_b + 9.6
for i, (lab, folder, stem, cls) in enumerate(GC10):
    r, c = divmod(i, cols)
    ax = fig.add_axes([mm_x(LEFT + c * (w + gap)), 1 - mm_y(row0 + r * (h + 6.4) + h), mm_x(w), mm_y(h)])
    pil = Image.open(GC10_ROOT / folder / f"{stem}.jpg").convert("L")
    img = np.asarray(pil)
    small = np.asarray(pil.resize((820, round(820 * pil.height / pil.width)), Image.LANCZOS))  # about 600 dpi in print
    show(ax, img, gc10_boxes(stem, cls), lab, 1.1, raster=small)

print("figure height needed (mm):", round(row0 + 2 * h + 6.4 + 1.5, 1))
save(fig, "fig_dataset_samples")
