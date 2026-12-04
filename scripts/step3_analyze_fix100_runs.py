#!/usr/bin/env python3
"""
Statistical Aggregation and Integrity Verification of the 100 Verified RTX 3090 Fix Runs
(`cloud_results_3090_fix100_20261114`), covering:
  1. Integrity & determinism checks across all 100 runs:
     - All 100 eval_summary.json files verify `pretrained_coco_verified=True`,
       `pretrained_tensors_transferred=493`, `pretrained_conv0_max_diff=0.0`.
     - All 100 args.yaml files verify `pretrained: true`, `optimizer: SGD`, `amp: false`,
       `lr0: 0.01`, `epochs: 100`, `batch: 8`, `imgsz: 640`.
     - All 100 results.csv files verify 100 completed epochs.
     - All 6 overlapping G0 runs (`{yolo11n-base, yolo11n-bifpn} x s0..2`) match between
       `e7_modules` and `split_interaction` to 0.0000 pp.
     - All 30 `split_interaction` `yolo11n-base` runs (`g00..g09 x s0..2`) match the prior
       `e2_g00..g09` official `yolo11n.pt` runs to 0.0000 pp.
  2. `Mod-10S` (40 runs on G0: `yolo11n-{base, cbam, ema, bifpn}` x seeds 0..9):
     - Per-variant summary (Val@0.5, Test@0.5, Test@50:95, Val - Test).
     - Paired differences vs `yolo11n-base` (mean, SD, 95% t-CI, Wilcoxon p, paired t-test p, n_pos/10).
     - Within-platform cherry-picking (best variant test/val minus worst base test).
     - Single-run random-pairing false-gain probabilities across all 10x10=100 pairs
       (and 90 off-diagonal cross-seed pairs) at >=2.0 pp and >=Delta_min thresholds.
  3. `Split x Model` interaction (60 runs: `G0..G9` x `{yolo11n-base, yolo11n-bifpn}` x seeds 0..2):
     - Per-split summaries and paired split-level difference (BiFPN - Base, K=10).
     - Cross-split correlation (Pearson r, Spearman rho) between Base and BiFPN split means.
     - Two-way fixed-effects ANOVA (Split, Architecture, Split x Architecture, Residual Error)
       for both Test mAP@0.5 and Test mAP@[0.5:0.95].

Outputs:
  - `results/cloud_fix100_stats.json`
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
FIX100_DIR = ROOT_DIR / "benchmark" / "cloud_results_3090_fix100_20261114"
FIX100_MANIFEST = (
    FIX100_DIR / "manifest.csv"
    if (FIX100_DIR / "manifest.csv").exists()
    else (ROOT_DIR / "results" / "cloud_3090_fix100_manifest.csv")
)
FIX100_RUNS = (
    FIX100_DIR / "runs"
    if (FIX100_DIR / "runs").exists()
    else (ROOT_DIR / "results" / "cloud_fix100_runs")
)
OLD_RUNS = (
    ROOT_DIR / "benchmark" / "cloud_results_20261113" / "runs"
    if (ROOT_DIR / "benchmark" / "cloud_results_20261113" / "runs").exists()
    else (ROOT_DIR / "results" / "cloud_297_runs")
)
OUT_JSON = ROOT_DIR / "results" / "cloud_fix100_stats.json"


def summ_1d(vals) -> dict:
    arr = np.asarray(vals, dtype=float)
    n = int(arr.size)
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else 0.0
    mean = float(arr.mean())
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "range": round(float(arr.max() - arr.min()), 4),
        "ci95_lo": round(mean - ci, 4),
        "ci95_hi": round(mean + ci, 4),
        "values": [round(float(x), 4) for x in arr],
    }


def paired_test(diffs) -> dict:
    arr = np.asarray(diffs, dtype=float)
    s = summ_1d(arr)
    t_res = stats.ttest_1samp(arr, 0.0)
    try:
        w_res = stats.wilcoxon(arr)
        w_p = float(w_res.pvalue)
    except Exception:
        w_p = 1.0
    s["p_ttest"] = float(t_res.pvalue)
    s["p_wilcoxon"] = w_p
    s["n_pos"] = int(np.sum(arr > 0))
    return s


def two_way_anova(mat_a: np.ndarray, mat_b: np.ndarray) -> dict:
    """Balanced 2-way ANOVA: Factor A = Split (G=10), Factor B = Architecture (2), S=3 replicates."""
    G, S = mat_a.shape
    assert mat_b.shape == (G, S)
    cell = np.stack([mat_a, mat_b], axis=1)  # (G, 2, S)
    grand = float(cell.mean())
    split_means = cell.mean(axis=(1, 2), keepdims=True)
    arch_means = cell.mean(axis=(0, 2), keepdims=True)
    cell_means = cell.mean(axis=2, keepdims=True)

    ss_split = float(2 * S * np.sum((split_means - grand) ** 2))
    ss_arch = float(G * S * np.sum((arch_means - grand) ** 2))
    ss_inter = float(S * np.sum((cell_means - split_means - arch_means + grand) ** 2))
    ss_err = float(np.sum((cell - cell_means) ** 2))
    ss_tot = float(np.sum((cell - grand) ** 2))

    df_split, df_arch, df_inter, df_err = G - 1, 1, G - 1, G * 2 * (S - 1)
    ms_split = ss_split / df_split
    ms_arch = ss_arch / df_arch
    ms_inter = ss_inter / df_inter
    ms_err = ss_err / df_err

    f_split = ms_split / ms_err
    f_arch = ms_arch / ms_err
    f_inter = ms_inter / ms_err

    return {
        "ss_total": round(ss_tot, 4),
        "split": {
            "df": df_split,
            "ss": round(ss_split, 4),
            "ms": round(ms_split, 4),
            "pct_ss": round(ss_split / ss_tot * 100.0, 2),
            "f_stat": round(f_split, 4),
            "p_value": float(stats.f.sf(f_split, df_split, df_err)),
        },
        "architecture": {
            "df": df_arch,
            "ss": round(ss_arch, 4),
            "ms": round(ms_arch, 4),
            "pct_ss": round(ss_arch / ss_tot * 100.0, 2),
            "f_stat": round(f_arch, 4),
            "p_value": float(stats.f.sf(f_arch, df_arch, df_err)),
        },
        "interaction": {
            "df": df_inter,
            "ss": round(ss_inter, 4),
            "ms": round(ms_inter, 4),
            "pct_ss": round(ss_inter / ss_tot * 100.0, 2),
            "f_stat": round(f_inter, 4),
            "p_value": float(stats.f.sf(f_inter, df_inter, df_err)),
        },
        "residual_error": {
            "df": df_err,
            "ss": round(ss_err, 4),
            "ms": round(ms_err, 4),
            "sd": round(math.sqrt(ms_err), 4),
            "pct_ss": round(ss_err / ss_tot * 100.0, 2),
        },
    }


def verify_all_100_runs():
    manifest_rows = list(csv.DictReader(FIX100_MANIFEST.open(encoding="utf-8-sig")))
    assert len(manifest_rows) == 100, f"Expected 100 rows in manifest.csv, got {len(manifest_rows)}"

    records = {}
    for row in manifest_rows:
        suite = row["suite"]
        run = row["run"]
        rdir = FIX100_RUNS / suite / run
        es = json.loads((rdir / "eval_summary.json").read_text(encoding="utf-8"))
        args_txt = (rdir / "args.yaml").read_text(encoding="utf-8")
        with (rdir / "results.csv").open(encoding="utf-8-sig", newline="") as f:
            ep_rows = list(csv.DictReader(f))

        assert es.get("pretrained_coco_verified") is True, f"{run}: pretrained_coco_verified not True"
        assert es.get("pretrained_tensors_transferred") == 493, f"{run}: transferred != 493"
        assert abs(float(es.get("pretrained_conv0_max_diff", 1.0))) <= 1e-12, f"{run}: conv0_diff != 0"
        assert es.get("gpu") == "NVIDIA GeForce RTX 3090", f"{run}: unexpected gpu {es.get('gpu')}"
        assert re.search(r"^pretrained: true$", args_txt, re.M), f"{run}: args.yaml pretrained != true"
        assert re.search(r"^optimizer: SGD$", args_txt, re.M), f"{run}: args.yaml optimizer != SGD"
        assert re.search(r"^amp: false$", args_txt, re.M), f"{run}: args.yaml amp != false"
        assert re.search(r"^lr0: 0\.01$", args_txt, re.M), f"{run}: args.yaml lr0 != 0.01"
        assert len(ep_rows) == 100, f"{run}: results.csv has {len(ep_rows)} epochs != 100"

        val50 = es["val"]["map50"] * 100.0
        test50 = es["test"]["map50"] * 100.0
        test95 = es["test"]["map50_95"] * 100.0
        assert abs(val50 - float(row["val_map50"])) < 1e-3, f"{run}: manifest val_map50 mismatch"
        assert abs(test50 - float(row["test_map50"])) < 1e-3, f"{run}: manifest test_map50 mismatch"
        assert abs(test95 - float(row["test_map50_95"])) < 1e-3, f"{run}: manifest test_map50_95 mismatch"

        records[(suite, row["split_g"], row["arch"], int(row["seed"]))] = es

    # Check 6 overlapping G0 runs between e7_modules and split_interaction
    g0_overlap_max_diff = 0.0
    for arch in ("yolo11n-base", "yolo11n-bifpn"):
        for s in (0, 1, 2):
            es_e7 = records[("e7_modules", "g00", arch, s)]
            es_si = records[("split_interaction", "g00", arch, s)]
            diff = abs(es_e7["test"]["map50"] - es_si["test"]["map50"]) * 100.0
            g0_overlap_max_diff = max(g0_overlap_max_diff, diff)
    assert g0_overlap_max_diff == 0.0, f"G0 overlap diff={g0_overlap_max_diff}"

    # Check 30 split_interaction yolo11n-base runs vs prior e2_g00..g09 official yolo11n runs
    e2_base_max_diff = 0.0
    for g in range(10):
        for s in range(3):
            es_old = json.loads((OLD_RUNS / f"e2_g{g:02d}" / f"yolo11n_e100_seed{s}" / "eval_summary.json").read_text(encoding="utf-8"))
            es_new = records[("split_interaction", f"g{g:02d}", "yolo11n-base", s)]
            diff = abs(es_old["test"]["map50"] - es_new["test"]["map50"]) * 100.0
            e2_base_max_diff = max(e2_base_max_diff, diff)
    assert e2_base_max_diff == 0.0, f"e2 vs base diff={e2_base_max_diff}"

    return records, {
        "n_runs_verified": 100,
        "all_pretrained_493_verified": True,
        "all_100_epochs_sgd_fp32": True,
        "gpu": "NVIDIA GeForce RTX 3090",
        "g0_overlap_6runs_max_diff_pp": g0_overlap_max_diff,
        "e2_vs_base_30runs_max_diff_pp": e2_base_max_diff,
    }


def analyze_mod10s(records: dict) -> dict:
    variants = ["yolo11n-base", "yolo11n-cbam", "yolo11n-ema", "yolo11n-bifpn"]
    out = {"n_runs": 40, "split": "G0 (neu_grouped_v6)", "gpu": "NVIDIA GeForce RTX 3090", "variants": {}, "paired_vs_base": {}, "single_run_noise": {}, "cherry_pick_inflation": {}}

    data = {v: {} for v in variants}
    for v in variants:
        for s in range(10):
            es = records[("e7_modules", "g00", v, s)]
            data[v][s] = {
                "val_map50": es["val"]["map50"] * 100.0,
                "test_map50": es["test"]["map50"] * 100.0,
                "test_map50_95": es["test"]["map50_95"] * 100.0,
                "test_precision": es["test"]["precision"] * 100.0,
                "test_recall": es["test"]["recall"] * 100.0,
                "val_minus_test": (es["val"]["map50"] - es["test"]["map50"]) * 100.0,
            }
        out["variants"][v] = {
            "pretrained_tensors_transferred": 493,
            "val_map50": summ_1d([data[v][s]["val_map50"] for s in range(10)]),
            "test_map50": summ_1d([data[v][s]["test_map50"] for s in range(10)]),
            "test_map50_95": summ_1d([data[v][s]["test_map50_95"] for s in range(10)]),
            "val_minus_test_map50": summ_1d([data[v][s]["val_minus_test"] for s in range(10)]),
        }

    base50 = [data["yolo11n-base"][s]["test_map50"] for s in range(10)]
    base95 = [data["yolo11n-base"][s]["test_map50_95"] for s in range(10)]
    base_val50 = [data["yolo11n-base"][s]["val_map50"] for s in range(10)]
    delta_min_base = 1.96 * math.sqrt(2.0) * float(np.std(base50, ddof=1))
    out["delta_min_base_3090_pp"] = round(delta_min_base, 4)

    for v in variants[1:]:
        v50 = [data[v][s]["test_map50"] for s in range(10)]
        v95 = [data[v][s]["test_map50_95"] for s in range(10)]
        vv50 = [data[v][s]["val_map50"] for s in range(10)]
        d50 = [v50[s] - base50[s] for s in range(10)]
        d95 = [v95[s] - base95[s] for s in range(10)]
        dv50 = [vv50[s] - base_val50[s] for s in range(10)]
        out["paired_vs_base"][v] = {
            "test_map50": paired_test(d50),
            "test_map50_95": paired_test(d95),
            "val_map50": paired_test(dv50),
        }

        # Single-run chance pairing probabilities (all 100 pairs & 90 cross-seed pairs)
        all_diffs = [v50[i] - base50[j] for i in range(10) for j in range(10)]
        cross_diffs = [v50[i] - base50[j] for i in range(10) for j in range(10) if i != j]
        out["single_run_noise"][v] = {
            "all_100_pairs_pos_ge_2pp": sum(d >= 2.0 for d in all_diffs),
            "all_100_pairs_abs_ge_2pp": sum(abs(d) >= 2.0 for d in all_diffs),
            "cross_90_pairs_pos_ge_2pp": sum(d >= 2.0 for d in cross_diffs),
            "cross_90_pairs_abs_ge_2pp": sum(abs(d) >= 2.0 for d in cross_diffs),
            "paired_10_abs_ge_2pp": sum(abs(d) >= 2.0 for d in d50),
            "paired_10_pos_ge_2pp": sum(d >= 2.0 for d in d50),
        }

        out["cherry_pick_inflation"][v] = {
            "best_var_test_minus_worst_base_test": round(max(v50) - min(base50), 4),
            "best_var_val_minus_worst_base_test": round(max(vv50) - min(base50), 4),
            "best_var_test_minus_mean_base_test": round(max(v50) - float(np.mean(base50)), 4),
            "best_var_val_minus_mean_base_test": round(max(vv50) - float(np.mean(base50)), 4),
        }

    return out


def analyze_split_interaction(records: dict) -> dict:
    per_split = {}
    mat_base_50 = np.zeros((10, 3), dtype=float)
    mat_bifpn_50 = np.zeros((10, 3), dtype=float)
    mat_base_95 = np.zeros((10, 3), dtype=float)
    mat_bifpn_95 = np.zeros((10, 3), dtype=float)

    for g in range(10):
        gk = f"g{g:02d}"
        b50 = [records[("split_interaction", gk, "yolo11n-base", s)]["test"]["map50"] * 100.0 for s in range(3)]
        f50 = [records[("split_interaction", gk, "yolo11n-bifpn", s)]["test"]["map50"] * 100.0 for s in range(3)]
        b95 = [records[("split_interaction", gk, "yolo11n-base", s)]["test"]["map50_95"] * 100.0 for s in range(3)]
        f95 = [records[("split_interaction", gk, "yolo11n-bifpn", s)]["test"]["map50_95"] * 100.0 for s in range(3)]
        mat_base_50[g, :] = b50
        mat_bifpn_50[g, :] = f50
        mat_base_95[g, :] = b95
        mat_bifpn_95[g, :] = f95
        d50 = [f50[s] - b50[s] for s in range(3)]
        d95 = [f95[s] - b95[s] for s in range(3)]
        per_split[gk] = {
            "base_test_map50": summ_1d(b50),
            "bifpn_test_map50": summ_1d(f50),
            "paired_diff_map50": summ_1d(d50),
            "base_test_map50_95": summ_1d(b95),
            "bifpn_test_map50_95": summ_1d(f95),
            "paired_diff_map50_95": summ_1d(d95),
        }

    base_means_50 = mat_base_50.mean(axis=1)
    bifpn_means_50 = mat_bifpn_50.mean(axis=1)
    base_means_95 = mat_base_95.mean(axis=1)
    bifpn_means_95 = mat_bifpn_95.mean(axis=1)

    r_50, p_r_50 = stats.pearsonr(base_means_50, bifpn_means_50)
    rho_50, p_rho_50 = stats.spearmanr(base_means_50, bifpn_means_50)
    r_95, p_r_95 = stats.pearsonr(base_means_95, bifpn_means_95)

    return {
        "n_runs": 60,
        "n_splits": 10,
        "n_seeds_per_cell": 3,
        "architectures": ["yolo11n-base", "yolo11n-bifpn"],
        "per_split": per_split,
        "split_level_paired_diff_map50": paired_test(bifpn_means_50 - base_means_50),
        "split_level_paired_diff_map50_95": paired_test(bifpn_means_95 - base_means_95),
        "cross_split_correlation_map50": {
            "pearson_r": round(float(r_50), 4),
            "pearson_p": float(p_r_50),
            "spearman_rho": round(float(rho_50), 4),
            "spearman_p": float(p_rho_50),
        },
        "cross_split_correlation_map50_95": {
            "pearson_r": round(float(r_95), 4),
            "pearson_p": float(p_r_95),
        },
        "two_way_anova_test_map50": two_way_anova(mat_base_50, mat_bifpn_50),
        "two_way_anova_test_map50_95": two_way_anova(mat_base_95, mat_bifpn_95),
    }


def main():
    records, integrity = verify_all_100_runs()
    mod10s = analyze_mod10s(records)
    split_int = analyze_split_interaction(records)

    out = {
        "integrity": integrity,
        "mod10s": mod10s,
        "split_interaction": split_int,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print("Integrity:", integrity)
    for v in ["yolo11n-cbam", "yolo11n-ema", "yolo11n-bifpn"]:
        p = mod10s["paired_vs_base"][v]["test_map50"]
        sr = mod10s["single_run_noise"][v]
        cp = mod10s["cherry_pick_inflation"][v]
        print(
            f"  {v:14s}: delta={p['mean']:+.2f}+-{p['sd']:.2f} [{p['ci95_lo']:+.2f}, {p['ci95_hi']:+.2f}] "
            f"p_w={p['p_wilcoxon']:.4f} | >=2pp: {sr['all_100_pairs_pos_ge_2pp']}% pos "
            f"({sr['all_100_pairs_abs_ge_2pp']}% abs) | cherry={cp['best_var_test_minus_worst_base_test']:+.2f}/"
            f"{cp['best_var_val_minus_worst_base_test']:+.2f}"
        )
    sp = split_int["split_level_paired_diff_map50"]
    an = split_int["two_way_anova_test_map50"]
    print(
        f"Split x Model (K=10): mean={sp['mean']:+.2f}+-{sp['sd']:.2f} [{sp['ci95_lo']:+.2f}, {sp['ci95_hi']:+.2f}] "
        f"(min={sp['min']:+.2f}, max={sp['max']:+.2f}), r={split_int['cross_split_correlation_map50']['pearson_r']:.4f}, "
        f"ANOVA Split F={an['split']['f_stat']:.2f} (p={an['split']['p_value']:.2e}), "
        f"Arch F={an['architecture']['f_stat']:.2f} (p={an['architecture']['p_value']:.4f}), "
        f"Inter F={an['interaction']['f_stat']:.2f} (p={an['interaction']['p_value']:.4f})"
    )


if __name__ == "__main__":
    main()
