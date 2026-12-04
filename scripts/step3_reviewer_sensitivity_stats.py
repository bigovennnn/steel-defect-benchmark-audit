#!/usr/bin/env python3
"""Reproducible statistical sensitivity analyses requested in manuscript review (M1, M4, M6).

Outputs `results/step3_reviewer_sensitivity_stats.json` from primary run statistics
and audit files so every manuscript number can be verified end-to-end by step5_verify.
"""
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
OUT_V2_DIR = (
    DOCS / "coding_v1" / "out_v2"
    if (DOCS / "coding_v1" / "out_v2").exists()
    else (ROOT / "audit_data" / "first_pass_coding_v2")
)
SCREEN_CSV = (
    DOCS / "europepmc_combined_screening.csv"
    if (DOCS / "europepmc_combined_screening.csv").exists()
    else (ROOT / "audit_data" / "europepmc_combined_screening.csv")
)
AUDITS = ROOT / "benchmark" / "audits"

ARCHS = ["yolo11n", "yolov8n", "yolo11s", "yolov8s", "rtdetr-l"]
Z2 = 1.96 * math.sqrt(2.0)


def exact_two_sample_t_power(n_per_group: float, d_over_sd: float, alpha: float = 0.05) -> float:
    """Two-sided two-sample equal-variance t-test power at sample size n_per_group."""
    df = 2.0 * n_per_group - 2.0
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ncp = d_over_sd * math.sqrt(n_per_group / 2.0)
    p_hi = float(stats.nct.sf(t_crit, df, ncp))
    p_lo = float(stats.nct.cdf(-t_crit, df, ncp))
    return p_hi + (0.0 if math.isnan(p_lo) else p_lo)


def required_n_exact_t(d_over_sd: float, alpha: float = 0.05, target_power: float = 0.80) -> dict:
    """Find smallest integer n >= 2 with power >= target_power and continuous solution."""
    n_int, pw_int = None, None
    for n in range(2, 2000):
        pw = exact_two_sample_t_power(n, d_over_sd, alpha=alpha)
        if pw >= target_power:
            n_int, pw_int = n, pw
            break
    if n_int == 2:
        n_cont = 2.0
    else:
        n_cont = float(
            optimize.brentq(
                lambda x: exact_two_sample_t_power(x, d_over_sd, alpha=alpha) - target_power,
                max(2.0, n_int - 1.0),
                float(n_int),
            )
        )
    n_z = math.ceil(2.0 * ((stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(target_power)) / d_over_sd) ** 2)
    pw_at_z = exact_two_sample_t_power(max(2, n_z), d_over_sd, alpha=alpha)
    return {
        "d_over_sd": round(float(d_over_sd), 4),
        "n_z_approx": int(n_z),
        "actual_power_at_nz": round(float(pw_at_z), 4),
        "n_exact_t": int(n_int),
        "power_at_n_exact_t": round(float(pw_int), 4),
        "n_exact_t_continuous": round(float(n_cont), 3),
    }


def _runs_root() -> Path:
    p = ROOT / "benchmark" / "cloud_results_20261113" / "runs"
    return p if p.exists() else (ROOT / "results" / "cloud_297_runs")


def _load_baseline_eval_summaries(suite: str) -> dict[str, np.ndarray]:
    """Load exact per-run test mAP@0.5 (%) from raw eval_summary.json files."""
    rdir = _runs_root() / suite
    out = {}
    for arch in ARCHS:
        pairs = []
        for p in sorted(rdir.glob(f"{arch}_*/eval_summary.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            pairs.append((int(d["seed"]), float(d["test"]["map50"]) * 100.0))
        pairs.sort(key=lambda x: x[0])
        assert len(pairs) == 10, f"Expected 10 runs for {suite}/{arch}, got {len(pairs)} in {rdir}"
        out[arch] = np.asarray([v for _, v in pairs], dtype=float)
    return out


def analyze_m4_pooled_variance(fix100: dict, claimed: dict) -> dict:
    """Variance homogeneity tests, pooled sigma with chi-square 95% CIs, and A100-vs-3090 F-test."""
    out = {"input_precision_source": "per_run_eval_summary_json"}
    raw_by_ds = {}
    for bkey, dsname in [("baseline_neu", "NEU-DET"), ("baseline_gc10", "GC10-DET")]:
        by_arch = _load_baseline_eval_summaries(bkey)
        raw_by_ds[dsname] = by_arch
        samples = [by_arch[a] for a in ARCHS]
        sds = [float(np.std(s, ddof=1)) for s in samples]

        ds_res = {}
        for label, idx_slice in [("five_detectors_df45", 5), ("four_yolo_sgd_df36", 4)]:
            grp = samples[:idx_slice]
            gsds = sds[:idx_slice]
            df = sum(len(x) - 1 for x in grp)
            lev = stats.levene(*grp)
            bar = stats.bartlett(*grp)
            pooled_sd = math.sqrt(sum((len(x) - 1) * (sd ** 2) for x, sd in zip(grp, gsds)) / df)
            ci_lo = pooled_sd * math.sqrt(df / float(stats.chi2.ppf(0.975, df)))
            ci_hi = pooled_sd * math.sqrt(df / float(stats.chi2.ppf(0.025, df)))
            dmin_pt = Z2 * pooled_sd
            dmin_lo = Z2 * ci_lo
            dmin_hi = Z2 * ci_hi
            ds_res[label] = {
                "df": int(df),
                "per_arch_sd": [round(x, 4) for x in gsds],
                "per_arch_dmin_exact": [float(Z2 * x) for x in gsds],
                "levene_stat": round(float(lev.statistic), 4),
                "levene_p": round(float(lev.pvalue), 4),
                "bartlett_stat": round(float(bar.statistic), 4),
                "bartlett_p": round(float(bar.pvalue), 4),
                "pooled_sd": round(float(pooled_sd), 4),
                "pooled_sd_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
                "delta_min_pp": round(float(dmin_pt), 2),
                "delta_min_ci95": [round(float(dmin_lo), 2), round(float(dmin_hi), 2)],
                "delta_min_exact_raw": [float(dmin_lo), float(dmin_pt), float(dmin_hi)],
            }
        out[dsname] = ds_res

    # Cross-hardware variance F-test on identical YOLO11n G0 configuration
    a100_vals = raw_by_ds["NEU-DET"]["yolo11n"]
    r3090_vals = np.asarray(fix100["mod10s"]["variants"]["yolo11n-base"]["test_map50"]["values"], dtype=float)
    var_a = float(np.var(a100_vals, ddof=1))
    var_b = float(np.var(r3090_vals, ddof=1))
    f_ratio = var_b / var_a
    p_two = float(2.0 * min(stats.f.cdf(f_ratio, 9, 9), 1.0 - stats.f.cdf(f_ratio, 9, 9)))
    out["yolo11n_a100_vs_3090"] = {
        "a100_mean": round(float(np.mean(a100_vals)), 2),
        "a100_sd": round(float(math.sqrt(var_a)), 4),
        "rtx3090_mean": round(float(np.mean(r3090_vals)), 2),
        "rtx3090_sd": round(float(math.sqrt(var_b)), 4),
        "f_ratio_3090_over_a100": round(float(f_ratio), 4),
        "df1": 9,
        "df2": 9,
        "p_two_sided": round(float(p_two), 4),
    }

    # Share of n=172 claimed gains below pooled bounds and unrounded per-detector extremes
    neu_claims = np.asarray([r["claimed_delta_map50_pp"] for r in claimed["records"] if r["dataset"] == "NEU-DET" and r["claimed_delta_map50_pp"] is not None], dtype=float)
    gc_claims = np.asarray([r["claimed_delta_map50_pp"] for r in claimed["records"] if r["dataset"] == "GC10-DET" and r["claimed_delta_map50_pp"] is not None], dtype=float)
    n_tot = len(neu_claims) + len(gc_claims)
    claims_shares = {}
    for scheme in ("five_detectors_df45", "four_yolo_sgd_df36"):
        nb = out["NEU-DET"][scheme]["delta_min_exact_raw"]
        gb = out["GC10-DET"][scheme]["delta_min_exact_raw"]
        rows = {}
        for idx, tag in enumerate(("ci95_lo", "point", "ci95_hi")):
            cn = int((neu_claims < nb[idx]).sum())
            cg = int((gc_claims < gb[idx]).sum())
            ct = cn + cg
            rows[tag] = {
                "neu_thresh": round(nb[idx], 2),
                "gc10_thresh": round(gb[idx], 2),
                "neu_count": cn,
                "neu_pct": round(100.0 * cn / len(neu_claims), 1),
                "gc10_count": cg,
                "gc10_pct": round(100.0 * cg / len(gc_claims), 1),
                "total_count": ct,
                "total_pct": round(100.0 * ct / n_tot, 1),
            }
        claims_shares[scheme] = rows
    out["claimed_gains_below_pooled_bounds"] = claims_shares

    neu_ext = out["NEU-DET"]["five_detectors_df45"]["per_arch_dmin_exact"]
    gc_ext = out["GC10-DET"]["five_detectors_df45"]["per_arch_dmin_exact"]
    n_lo_ext = int((neu_claims < min(neu_ext)).sum()) + int((gc_claims < min(gc_ext)).sum())
    n_hi_ext = int((neu_claims < max(neu_ext)).sum()) + int((gc_claims < max(gc_ext)).sum())
    out["unrounded_per_detector_extreme_bounds"] = {
        "neu_lo_pp": float(min(neu_ext)),
        "neu_hi_pp": float(max(neu_ext)),
        "gc10_lo_pp": float(min(gc_ext)),
        "gc10_hi_pp": float(max(gc_ext)),
        "n_below_lo": n_lo_ext,
        "pct_below_lo": round(100.0 * n_lo_ext / n_tot, 1),
        "n_below_hi": n_hi_ext,
        "pct_below_hi": round(100.0 * n_hi_ext / n_tot, 1),
        "n_total": int(n_tot),
    }
    return out


def analyze_m6_power(pooled: dict) -> dict:
    """Exact noncentral-t power comparison table across d/sigma and concrete pp effects."""
    standardized = [required_n_exact_t(k) for k in (3.0, 2.5, 2.0, 1.5, 1.0, 0.75, 0.5)]
    concrete = {}
    for dsname in ("NEU-DET", "GC10-DET"):
        sds = pooled[dsname]["five_detectors_df45"]["per_arch_sd"]
        sig_lo, sig_pool, sig_hi = min(sds), pooled[dsname]["five_detectors_df45"]["pooled_sd"], max(sds)
        concrete[dsname] = {}
        for delta_pp in (1.0, 2.0, 3.0, 4.0, 5.0):
            concrete[dsname][f"{delta_pp:.1f}pp"] = {
                "n_min_arch": required_n_exact_t(delta_pp / sig_lo)["n_exact_t"],
                "n_pooled": required_n_exact_t(delta_pp / sig_pool)["n_exact_t"],
                "n_max_arch": required_n_exact_t(delta_pp / sig_hi)["n_exact_t"],
                "n_z_range": [
                    required_n_exact_t(delta_pp / sig_lo)["n_z_approx"],
                    required_n_exact_t(delta_pp / sig_hi)["n_z_approx"],
                ],
            }
    return {"standardized_effects": standardized, "concrete_deltas_by_dataset": concrete}


def analyze_m1_leakage_sensitivity(c297: dict) -> dict:
    """Linear recall sensitivity projection of full-test counterfactual leakage lift."""
    m50 = c297["counterfactual_k10"]["split_level_k10"]["map50"]["delta_all"]
    m95 = c297["counterfactual_k10"]["split_level_k10"]["map50_95"]["delta_all"]
    recalls = [
        ("r=1.00 (graph complete)", 1.0),
        ("r=0.777 (223/(223+64) sensitivity scenario)", 223.0 / (223.0 + 64.0)),
        ("r=0.50", 0.50),
        ("r=0.25", 0.25),
    ]
    rows = []
    for label, r in recalls:
        rows.append({
            "label": label,
            "recall": round(float(r), 4),
            "map50_point_pp": round(float(m50["mean"] / r), 2),
            "map50_ci95_hi_pp": round(float(m50["ci95_hi"] / r), 2),
            "map50_95_point_pp": round(float(m95["mean"] / r), 2),
            "map50_95_ci95_hi_pp": round(float(m95["ci95_hi"] / r), 2),
        })
    return {
        "observed_map50_all_mean": round(float(m50["mean"]), 4),
        "observed_map50_all_ci95_hi": round(float(m50["ci95_hi"]), 4),
        "rows": rows,
        "critical_recall_for_2_2pp": round(float(m50["mean"] / 2.2), 3),
        "critical_recall_for_pooled_2_75pp": round(float(m50["mean"] / 2.75), 3),
    }


def analyze_m6_consensus_graph() -> dict:
    """Compare full 223-edge graph vs strict dual-confirmed 184-edge subgraph."""
    edges_223 = [
        tuple(sorted([r["a_file"].replace(".jpg", ""), r["b_file"].replace(".jpg", "")]))
        for r in csv.DictReader(open(AUDITS / "neu_candidate_edges_223_20261101.csv", newline="", encoding="utf-8"))
    ]
    cons_map = {
        tuple(sorted([r["image_a"].replace(".jpg", ""), r["image_b"].replace(".jpg", "")])): (
            int(r["coder1_rating"]),
            int(r["coder2_rating"]),
        )
        for r in csv.DictReader(open(RESULTS / "human_audit" / "pair_labels_consensus.csv", newline="", encoding="utf-8"))
    }
    edges_184 = [e for e in edges_223 if cons_map.get(e) == (1, 1)]
    sp_rand = json.loads((ROOT / "benchmark/datasets/neu_naive_random/split.json").read_text(encoding="utf-8"))
    sr_of = {img.replace(".jpg", ""): s for s in ("train", "val", "test") for img in sp_rand.get("splits", sp_rand)[s]}

    def summarize(elist):
        adj = collections.defaultdict(set)
        for a, b in elist:
            adj[a].add(b)
            adj[b].add(a)
        seen, comps = set(), []
        for n in sorted(adj):
            if n in seen:
                continue
            q, c = [n], []
            seen.add(n)
            while q:
                u = q.pop()
                c.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            comps.append(c)
        cross = sum(sr_of[a] != sr_of[b] for a, b in elist)
        trte = sum(sorted([sr_of[a], sr_of[b]]) == ["test", "train"] for a, b in elist)
        return {
            "n_edges": len(elist),
            "n_components": len(comps),
            "n_images": sum(len(c) for c in comps),
            "max_component_size": max((len(c) for c in comps), default=0),
            "naive_random_cross_edges": int(cross),
            "naive_random_train_test_edges": int(trte),
        }

    return {"full_223_graph": summarize(edges_223), "unanimous_184_subgraph": summarize(edges_184)}


def analyze_corpus_metadata() -> dict:
    """Compute exact 130-paper journal/year concentration and F14 reported subtype counts."""
    inc_pmcs = {}
    f14_sub = collections.Counter()
    f08_sub = collections.Counter()
    for p in sorted(OUT_V2_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("eligibility") != "include":
            continue
        inc_pmcs[d["pmcid"]] = d
        for ds in d["datasets"]:
            f14 = ds["fields"]["F14"]
            if f14["status"] == "reported":
                val = str(f14.get("value", ""))
                if val.lower().startswith("mixed"):
                    f14_sub["mixed"] += 1
                else:
                    f14_sub["rerun_stated"] += 1
            elif f14["status"] == "not_applicable":
                f14_sub["not_applicable"] += 1
            f08 = ds["fields"]["F08"]
            if f08["status"] == "reported":
                v08 = str(f08.get("value", "")).lower()
                f08_sub["separate" if "separate" in v08 else "same_set"] += 1

    scr = {}
    with open(SCREEN_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pm = (row.get("pmcid") or "").strip()
            if pm:
                scr[pm] = row
    journals, years = collections.Counter(), collections.Counter()
    for pm in inc_pmcs:
        row = scr.get(pm, {})
        journals[row.get("journal") or "UNKNOWN"] += 1
        years[row.get("year") or "UNK"] += 1
    top3_sum = sum(c for _, c in journals.most_common(3))
    return {
        "included_papers": len(inc_pmcs),
        "journal_counts": dict(journals.most_common()),
        "top3_journals_count": int(top3_sum),
        "top3_journals_pct": round(100.0 * top3_sum / len(inc_pmcs), 1),
        "n_distinct_journals": len(journals),
        "year_counts": dict(sorted(years.items())),
        "years_2025_2026_count": int(years.get("2025", 0) + years.get("2026", 0)),
        "years_2025_2026_pct": round(100.0 * (years.get("2025", 0) + years.get("2026", 0)) / len(inc_pmcs), 1),
        "f14_breakdown": dict(f14_sub),
        "f08_breakdown": dict(f08_sub),
    }


def main():
    c297 = json.loads((RESULTS / "cloud_297_comprehensive_stats.json").read_text(encoding="utf-8"))
    fix100 = json.loads((RESULTS / "cloud_fix100_stats.json").read_text(encoding="utf-8"))
    claimed = json.loads((RESULTS / "step4_claimed_deltas_182.json").read_text(encoding="utf-8"))

    m4 = analyze_m4_pooled_variance(fix100, claimed)
    m6_pw = analyze_m6_power(m4)
    m1 = analyze_m1_leakage_sensitivity(c297)
    m6_g = analyze_m6_consensus_graph()
    corpus = analyze_corpus_metadata()

    ea = c297["e2_variance_decomposition"]["per_split"]
    vt_diffs = {k: round(float(ea[k]["val_map50"]["mean"] - ea[k]["test_map50"]["mean"]), 2) for k in sorted(ea)}
    vt_summary = {
        "per_split_pp": vt_diffs,
        "mean_val": round(float(np.mean([ea[k]["val_map50"]["mean"] for k in sorted(ea)])), 2),
        "mean_test": round(float(np.mean([ea[k]["test_map50"]["mean"] for k in sorted(ea)])), 2),
        "mean_val_minus_test": round(float(np.mean(list(vt_diffs.values()))), 2),
        "min_val_minus_test": min(vt_diffs.values()),
        "max_val_minus_test": max(vt_diffs.values()),
    }

    payload = {
        "m4_pooled_variance": m4,
        "m6_exact_noncentral_t_power": m6_pw,
        "m1_leakage_recall_sensitivity": m1,
        "m6_consensus_graph_184": m6_g,
        "m6_val_minus_test_10splits": vt_summary,
        "corpus_journals_years_and_subtypes": corpus,
    }
    dst = RESULTS / "step3_reviewer_sensitivity_stats.json"
    dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written {dst}")
    print("M4 summary:", json.dumps(m4, indent=2)[:1200])
    print("M1 summary:", json.dumps(m1, indent=2))
    print("M6 exact t table:", json.dumps(m6_pw, indent=2))


if __name__ == "__main__":
    main()
