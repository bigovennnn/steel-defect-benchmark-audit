from style_jim import *
import numpy as np, statistics as st, math

D = load()
ARCH = ["yolo11n", "yolov8n", "yolo11s", "yolov8s", "rtdetr-l"]
Z = 1.96 * math.sqrt(2)
sd = {ds: [st.stdev([r[2] for r in D["base"][ds][a]]) for a in ARCH] for ds in ("NEU-DET", "GC10-DET")}
pool_dmin = {ds: Z * math.sqrt(sum(s ** 2 for s in v) / len(v)) for ds, v in sd.items()}
thr = {ds: (Z * min(v), Z * max(v)) for ds, v in sd.items()}            # single-run 95% threshold range, same split
thr_cross = Z * math.sqrt(D["e2_var"]["var_split"] + D["e2_var"]["var_seed"])  # different splits, YOLO11n on NEU-DET
claims = {ds: [float(c["delta"]) for c in D["claims"] if c["dataset"] == ds and c["delta"] not in (None, "", "None")] for ds in ("NEU-DET", "GC10-DET")}
allc = sorted(claims["NEU-DET"] + claims["GC10-DET"])
q = lambda p: float(np.percentile(allc, p))
print("thresholds", thr, "cross-split", round(thr_cross, 2), "claims n", len(allc), "median", round(q(50), 2), "IQR", round(q(25), 2), round(q(75), 2))
for ds in claims:
    v = claims[ds]
    print(ds, len(v), "below lower thr: %.1f%%  below upper thr: %.1f%%" % (100 * np.mean(np.array(v) < thr[ds][0]), 100 * np.mean(np.array(v) < thr[ds][1])))

fig = plt.figure(figsize=(W2 * MM, 152 * MM))
COL = {"NEU-DET": C["navy"], "GC10-DET": C["teal"]}

# (a) published gains against single-run 95% reference thresholds
ax = fig.add_axes([0.075, 0.655, 0.50, 0.28]); fig.text(0.005, 0.985, "(a)", fontsize=10, fontweight="bold", va="top")
bins = np.arange(-2, 23, 1)
ax.hist([np.clip(claims["NEU-DET"], -2, 22), np.clip(claims["GC10-DET"], -2, 22)], bins=bins, stacked=True,
        color=[COL["NEU-DET"], COL["GC10-DET"]], edgecolor="white", linewidth=0.8, zorder=3)
ymax = ax.get_ylim()[1] * 1.12
ax.axvspan(*thr["NEU-DET"], color=C["blue_m"], alpha=0.55, lw=0, zorder=1)
ax.axvspan(*thr["GC10-DET"], color=C["teal_m"], alpha=0.55, lw=0, zorder=1)
ax.axvline(pool_dmin["NEU-DET"], color=C["navy"], lw=1.1, ls="--", zorder=4)
ax.axvline(pool_dmin["GC10-DET"], color=C["teal"], lw=1.1, ls="--", zorder=4)
ax.set_ylim(0, ymax); ax.set_xlim(-2, 22); ax.set_xticks(range(0, 23, 5))
ax.set_xlabel("Claimed gain over baseline, mAP@0.5 (pp)"); ax.set_ylabel("Number of evaluations"); grid(ax)
h = [Rectangle((0, 0), 1, 1, fc=COL["NEU-DET"], ec="none"), Rectangle((0, 0), 1, 1, fc=COL["GC10-DET"], ec="none"),
     Rectangle((0, 0), 1, 1, fc=C["blue_m"], alpha=0.55, ec="none"), Rectangle((0, 0), 1, 1, fc=C["teal_m"], alpha=0.55, ec="none"),
     plt.Line2D([], [], color=C["navy"], lw=1.1, ls="--"), plt.Line2D([], [], color=C["teal"], lw=1.1, ls="--")]
ax.legend(h, ["Claims on NEU-DET", "Claims on GC10-DET", "95% threshold range, NEU-DET", "95% threshold range, GC10-DET",
              f"Pooled 95% threshold, NEU ({pool_dmin['NEU-DET']:.2f})", f"Pooled 95% threshold, GC10 ({pool_dmin['GC10-DET']:.2f})"],
          loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.6, handlelength=1.1, handleheight=0.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.0)

# (b) minimum integer seeds needed (exact two-sample equal-variance noncentral-t power >= 0.80, two-sided alpha = 0.05)
from scipy import stats as _sp_stats

def _n_exact_t_int(delta_pp: float, sd_pp: float) -> int:
    eff = delta_pp / sd_pp
    for n in range(2, 1000):
        df = 2.0 * n - 2.0
        tc = float(_sp_stats.t.ppf(0.975, df))
        ncp = eff * math.sqrt(n / 2.0)
        p_hi = float(_sp_stats.nct.sf(tc, df, ncp))
        p_lo = float(_sp_stats.nct.cdf(-tc, df, ncp))
        if math.isnan(p_lo):
            p_lo = 0.0
        if p_hi + p_lo >= 0.80:
            return n
    return 1000

ax = fig.add_axes([0.70, 0.655, 0.285, 0.28]); fig.text(0.625, 0.985, "(b)", fontsize=10, fontweight="bold", va="top")
d = np.linspace(0.5, 6, 221)
for ds in ("GC10-DET", "NEU-DET"):
    lo = np.array([_n_exact_t_int(x, min(sd[ds])) for x in d])
    hi = np.array([_n_exact_t_int(x, max(sd[ds])) for x in d])
    sd_pool = math.sqrt(sum(s ** 2 for s in sd[ds]) / len(sd[ds]))
    mid = np.array([_n_exact_t_int(x, sd_pool) for x in d])
    ax.fill_between(d, lo, hi, step="post", color=COL[ds], alpha=0.28, lw=0, zorder=2)
    ax.step(d, mid, where="post", color=COL[ds], lw=1.5, zorder=3, label=ds)
ax.set_yscale("log"); ax.set_ylim(1, 300); ax.set_xlim(0.5, 6)
ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["1", "3", "10", "30", "100", "300"]); ax.minorticks_off()
ax.set_xticks([1, 2, 3, 4, 5, 6]); ax.set_xlabel("True gain to detect, mAP@0.5 (pp)"); ax.set_ylabel("Seeds per model (min. integer)")
grid(ax); grid(ax, "x"); ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)

# (c) one ruler for every quantity
ext_path = Path(__file__).resolve().parents[2] / "results" / "stepH_expanded_cohort_manuscript_stats.json"
if not ext_path.exists():
    raise FileNotFoundError(f"Missing external cohort stats JSON: {ext_path}")
ext_all = json.loads(ext_path.read_text(encoding="utf-8"))["claimed_deltas"]["all"]

ax = fig.add_axes([0.455, 0.075, 0.53, 0.46]); fig.text(0.005, 0.57, "(c)", fontsize=10, fontweight="bold", va="top")
cf = D["cf"]["map50"]
mod = D["mod10s"]["paired_vs_base"]
si_diff = D["split_int"]["split_level_paired_diff_map50"]
rows = [
    ("Published gains, main corpus (median, IQR)", "iqr", (q(25), q(50), q(75)), C["mute"]),
    ("Published gains, external cohort (median, IQR)", "iqr", (ext_all["q25"], ext_all["median"], ext_all["q75"]), C["blue"]),
    ("95% single-run reference threshold, NEU-DET", "range_pool", (thr["NEU-DET"][0], thr["NEU-DET"][1], pool_dmin["NEU-DET"]), C["navy"]),
    ("95% single-run reference threshold, GC10-DET", "range_pool", (thr["GC10-DET"][0], thr["GC10-DET"][1], pool_dmin["GC10-DET"]), C["teal"]),
    ("Cross-split 95% threshold (YOLO11n, NEU-DET)", "pt", (thr_cross,), C["navy"]),
    ("Leakage effect on the full test set", "ci", (cf["delta_all"]["ci95_lo"], cf["delta_all"]["mean"], cf["delta_all"]["ci95_hi"]), C["amber"]),
    ("Leakage effect on leaked test images only", "ci", (cf["delta_leak"]["ci95_lo"], cf["delta_leak"]["mean"], cf["delta_leak"]["ci95_hi"]), C["amber"]),
    ("Matched module gain: YOLO11n + CBAM (10 seeds)", "ci", (mod["yolo11n-cbam"]["test_map50"]["ci95_lo"], mod["yolo11n-cbam"]["test_map50"]["mean"], mod["yolo11n-cbam"]["test_map50"]["ci95_hi"]), C["red"]),
    ("Matched module gain: YOLO11n + EMA (10 seeds)", "ci", (mod["yolo11n-ema"]["test_map50"]["ci95_lo"], mod["yolo11n-ema"]["test_map50"]["mean"], mod["yolo11n-ema"]["test_map50"]["ci95_hi"]), C["red"]),
    ("Matched module gain: YOLO11n + BiFPN (10 seeds)", "ci", (mod["yolo11n-bifpn"]["test_map50"]["ci95_lo"], mod["yolo11n-bifpn"]["test_map50"]["mean"], mod["yolo11n-bifpn"]["test_map50"]["ci95_hi"]), C["red"]),
    ("YOLO11n + BiFPN vs. Base, 10 splits (3 seeds/split)", "ci", (si_diff["ci95_lo"], si_diff["mean"], si_diff["ci95_hi"]), C["red"]),
]
for i, (lab, kind, v, col) in enumerate(rows):
    if kind == "range_pool":
        ax.barh(i, v[1] - v[0], left=v[0], height=0.45, color=col, zorder=3)
        ax.plot([v[2], v[2]], [i - 0.225, i + 0.225], color="white", lw=1.6, zorder=4)
        ax.text(v[1] + 0.2, i, f"{v[0]:.1f}–{v[1]:.1f} (pool {v[2]:.2f})", va="center", ha="left", fontsize=8)
    elif kind == "pt":
        ax.plot(v[0], i, "D", ms=6.2, mfc=col, mec="white", mew=0.6, zorder=4)
        ax.text(v[0] + 0.25, i, f"{v[0]:.1f}", va="center", ha="left", fontsize=8)
    else:
        ax.plot([v[0], v[2]], [i, i], color=col, lw=1.8, zorder=3, solid_capstyle="butt")
        ax.plot(v[1], i, "o" if kind == "ci" else "s", ms=6.2, mfc=col, mec="white", mew=0.6, zorder=4)
        lbl = f"{v[1]:+.2f} [{v[0]:+.2f}, {v[2]:+.2f}]" if kind == "ci" else f"{v[1]:.2f} [{v[0]:.2f}, {v[2]:.2f}]"
        ax.text(v[2] + 0.2, i, lbl.replace("-", "\u2212"), va="center", ha="left", fontsize=8)
ax.axvline(0, color=C["line"], lw=0.8)
for y in (1.5, 4.5, 6.5):
    ax.axhline(y, color=C["grid"], lw=0.8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], color=C["ink"]); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlim(-1.5, 10.5); ax.set_xticks(range(0, 11, 2)); ax.set_xlabel("Difference in test mAP@0.5 (pp)"); grid(ax, "x")
save(fig, "figD_ruler")
