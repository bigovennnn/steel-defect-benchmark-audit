from style_jim import *
import json
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_ROLLUP_PATH = _ROOT / "docs" / "coding_v1" / "rollup_20261103.json"
_OUT_V2_DIR = _ROLLUP_PATH.parent / "out_v2"
if not _ROLLUP_PATH.exists():
    _ROLLUP_PATH = _ROOT / "audit_data" / "rollup_20261103.json"
    _OUT_V2_DIR = _ROOT / "audit_data" / "first_pass_coding_v2"
_ROLLUP = json.loads(_ROLLUP_PATH.read_text(encoding="utf-8"))
N = int(_ROLLUP["metadata"]["total_evaluations"])
N_PAPERS = int(_ROLLUP["metadata"]["included_papers"])
_EV = _ROLLUP["evaluation_level_stats"]

# Per-evaluation codes for panel (b), read from the same out_v2 files the rollup is built from.
_CODES = [f"F{i:02d}" for i in range(1, 18)]
EVALS = []
for _f in sorted(_OUT_V2_DIR.glob("*.json")):
    _d = json.loads(_f.read_text(encoding="utf-8"))
    if _d.get("eligibility") != "include":
        continue
    for _ds in _d.get("datasets", []):
        _st = {c: _ds.get("fields", {}).get(c, {}).get("status", "not_reported_in_paper") for c in _CODES}
        EVALS.append((_ds.get("dataset", "Unknown"), _st))
assert len(EVALS) == N, (len(EVALS), N)
for _c in _CODES:  # the matrix must reproduce the rollup counts exactly
    assert sum(e[1][_c] == "reported" for e in EVALS) == int(_EV[_c]["reported_count"]), _c
    assert sum(e[1][_c] == "ambiguous" for e in EVALS) == int(_EV[_c]["ambiguous_count"]), _c


def _row(code: str, label: str):
    st = _EV[code]
    rep = int(st["reported_count"])
    amb = int(st["ambiguous_count"])
    other = int(st.get("non_positive_other_count", N - rep - amb))
    return (code, label, rep, amb, other)


PROVISIONAL = {"F07", "F08", "F14"}

GROUPS = [
    ("Data and split", [
        _row("F01", "Dataset version / source"),
        _row("F02", "Split ratio or counts"),
        _row("F04", "Duplicate / leakage audit"),
        _row("F03", "Split manifest / image list"),
    ]),
    ("Training configuration", [
        _row("F10", "Epoch budget"),
        _row("F11", "Batch size"),
        _row("F09", "Input resolution"),
        _row("F05", "Pretrained-weight source"),
        _row("F12", "Random seed"),
    ]),
    ("Selection and evaluation", [
        _row("F14", "Baseline provenance"),
        _row("F07", "Evaluation-split identity"),
        _row("F15", "Hardware and latency scope"),
        _row("F13", "Multiple runs with dispersion"),
        _row("F06", "Checkpoint-selection criterion"),
        _row("F08", "Validation / test separation"),
    ]),
    ("Released artifacts", [
        _row("F16", "Code repository link"),
        _row("F17", "Trained weights"),
    ]),
]
COL = [C["blue"], C["amber"], C["none"]]
LAB = ["Reported with verbatim evidence", "Ambiguous or inconsistent", "Not reported / N/A / not assessed"]


def wilson_ci_pct(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


from matplotlib.colors import ListedColormap

H = 172
fig = plt.figure(figsize=(W2 * MM, H * MM))
X0, XW = 0.455, 0.41

# ---------------- (a) share of evaluations per item ----------------
ax = fig.add_axes([X0, 0.562, XW, 0.383])
fig.text(0.005, 0.992, "(a)", fontsize=10, fontweight="bold", va="top")
y = 0
bh = 0.66
ROWS = []          # (y position, code) in plotting order, reused by panel (b)
for gname, items in GROUPS:
    y0 = y
    for code, lab, r, a, nr in items:
        left = 0
        for v, c in zip((r, a, nr), COL):
            p = 100 * v / N
            if p > 0:
                ax.barh(y, p, left=left, height=bh, color=c, edgecolor="white", linewidth=0.9, zorder=3)
            left += p
        pr = 100 * r / N
        lo, hi = wilson_ci_pct(r, N)
        ax.plot([lo, hi], [y, y], color=C["navy"], lw=1.1, zorder=5)
        ax.plot([lo, lo], [y - 0.14, y + 0.14], color=C["navy"], lw=0.9, zorder=5)
        ax.plot([hi, hi], [y - 0.14, y + 0.14], color=C["navy"], lw=0.9, zorder=5)
        ax.text(102.0, y, f"{pr:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C["ink"])
        ax.text(119.5, y, f"({r})", va="center", ha="left", fontsize=8.0, color=C["mute"])
        ax.text(-2.0, y, lab, va="center", ha="right", fontsize=8.0, color=C["ink"])
        code_disp = f"{code}†" if code in PROVISIONAL else code
        ax.text(-62.5, y, code_disp, va="center", ha="left", fontsize=8.0, color=C["blue"], fontweight="bold")
        ROWS.append((y, code))
        y += 1
    ax.plot([-65.5, -65.5], [y0 - 0.33, y - 1 + 0.33], color=C["navy"], lw=1.4, clip_on=False, solid_capstyle="butt")
    ax.text(-68.0, (y0 + y - 1) / 2,
            gname.replace(" and ", "\nand ").replace(" configuration", "\nconfiguration").replace(" artifacts", "\nartifacts"),
            va="center", ha="right", fontsize=8.0, fontweight="bold", color=C["navy"], linespacing=1.08)
    y += 0.55
YLIM = (y - 0.9, -0.75)
ax.set_ylim(*YLIM)
ax.set_xlim(0, 100)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 25, 50, 75, 100])
ax.xaxis.grid(True, color="white", lw=0.6, zorder=4)
ax.set_xlabel(f"Share of benchmark evaluations (%), N = {N} in {N_PAPERS} papers (whiskers: Wilson 95% CI)", fontsize=8.0)
ax.text(102.0, -0.88, "Reported", fontsize=8.0, color=C["mute"], ha="left", va="bottom")
h = [Rectangle((0, 0), 1, 1, fc=c, ec="none") for c in COL]
fig.legend(h, LAB, loc="upper center", bbox_to_anchor=(0.515, 0.998), ncol=3, fontsize=7.8, handlelength=1.0,
           handleheight=0.9, columnspacing=1.0, handletextpad=0.4, borderaxespad=0)

# ---------------- (b) one column per evaluation ----------------
fig.text(0.005, 0.499, "(b)", fontsize=10, fontweight="bold", va="top")
score = np.array([sum(v == "reported" for v in st.values()) for _, st in EVALS])
order = np.argsort(-score, kind="stable")
LVL = {"reported": 0, "ambiguous": 1}
M = np.array([[LVL.get(EVALS[j][1][code], 2) for j in order] for _, code in ROWS])
BX0, BW = 0.115, 0.87

# items reported per evaluation
axs = fig.add_axes([BX0, 0.432, BW, 0.048])
axs.bar(np.arange(N), score[order], width=1.0, color=C["navy"], lw=0, zorder=3)
axs.set_xlim(-0.5, N - 0.5); axs.set_ylim(0, 14); axs.set_yticks([0, 7, 14])
axs.set_xticks([]); axs.spines["bottom"].set_visible(False)
axs.set_ylabel("Items\nreported", fontsize=8.0, rotation=0, ha="right", va="center", labelpad=8, linespacing=1.05)
axs.yaxis.grid(True, color=C["grid"], lw=0.5, zorder=0); axs.set_axisbelow(True)
axs.axhline(float(np.mean(score)), color=C["amber"], lw=0.9, ls=(0, (3, 2)), zorder=4)
axs.text(N - 1.5, float(np.mean(score)) + 1.6, f"mean {np.mean(score):.2f} of 17", ha="right", va="bottom", fontsize=8.0, color=C["ink"])

# dataset strip
axd = fig.add_axes([BX0, 0.409, BW, 0.011])
DSCOL = {"NEU-DET": C["navy"], "GC10-DET": C["teal"]}
for i, j in enumerate(order):
    axd.add_patch(Rectangle((i - 0.5, 0), 1, 1, fc=DSCOL[EVALS[j][0]], ec="none"))
axd.set_xlim(-0.5, N - 0.5); axd.set_ylim(0, 1); axd.axis("off")
axd.text(-5.5, 0.5, "Dataset", ha="right", va="center", fontsize=8.0, color=C["ink"])

# matrix, with the same row order and group gaps as panel (a)
axm = fig.add_axes([BX0, 0.060, BW, 0.340])
cmap = ListedColormap(COL)
for (yy, code), row in zip(ROWS, M):
    axm.imshow(row[None, :], cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="nearest",
               extent=(-0.5, N - 0.5, yy + 0.45, yy - 0.45), zorder=2)
    code_disp = f"{code}†" if code in PROVISIONAL else code
    axm.text(-2.5, yy, code_disp, ha="right", va="center", fontsize=8.0, color=C["blue"], fontweight="bold")
axm.set_ylim(ROWS[-1][0] + 0.6, -0.6); axm.set_xlim(-0.5, N - 0.5)
axm.set_yticks([]); axm.spines["left"].set_visible(False); axm.spines["bottom"].set_visible(False)
axm.set_xticks([0, 49, 99, 149, N - 1]); axm.set_xticklabels(["1", "50", "100", "150", str(N)])
axm.set_xlabel(f"Benchmark evaluations (n = {N}), ordered by number of items reported", fontsize=8.0)
hd = [Rectangle((0, 0), 1, 1, fc=DSCOL[k], ec="none") for k in DSCOL]
fig.legend(hd, [f"{k} (n = {sum(e[0] == k for e in EVALS)})" for k in DSCOL], loc="upper right",
           bbox_to_anchor=(BX0 + BW, 0.499), ncol=2, fontsize=8.0, handlelength=1.1, handleheight=0.9,
           columnspacing=1.4, handletextpad=0.5, borderaxespad=0)
save(fig, "fig04_reporting_completeness")
