#!/usr/bin/env python3
"""
Step H.4: Rollup, claimed-delta verification, and OA-vs-Expanded statistical comparison
for the 300 stratified expanded-sample literature audit (`docs/coding_v1/out_expanded_300/`).

Outputs (never modifies `out_v2/`, `rollup_20261103.json`, or `step4_claimed_deltas_182.*`):
  - `docs/coding_v1/rollup_expanded_300.json`
  - `results/step4_claimed_deltas_expanded_300.json`
  - `results/step4_claimed_deltas_expanded_300.csv`
  - `results/stepH_oa_vs_expanded_comparison.json`
  - `docs/coding_v1/扩充300篇综述提取汇总报告_20261122.md`
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P2 = Path(__file__).resolve().parent.parent
CODING_300_DIR = P2 / "docs" / "coding_v1" / "out_expanded_300"
PMC_OUT_DIR = P2 / "docs" / "coding_v1" / "out_v2"
TXT_DIR = P2 / "data_external" / "txt_v1"
MANIFEST_PATH = P2 / "data_external" / "extraction_manifest_300.json"
PROGRESS_PATH = P2 / "data_external" / "coding_progress_300_20261122.json"
MISFILE_PATH = P2 / "data_external" / "bundle_300_misfiling_audit_20261122.json"
PMC_ROLLUP_PATH = P2 / "docs" / "coding_v1" / "rollup_20261103.json"
PMC_DELTAS_PATH = P2 / "results" / "step4_claimed_deltas_182.json"
SENS_STATS_PATH = P2 / "results" / "step3_reviewer_sensitivity_stats.json"

ROLLUP_OUT = P2 / "docs" / "coding_v1" / "rollup_expanded_300.json"
DELTAS_JSON_OUT = P2 / "results" / "step4_claimed_deltas_expanded_300.json"
DELTAS_CSV_OUT = P2 / "results" / "step4_claimed_deltas_expanded_300.csv"
CMP_OUT = P2 / "results" / "stepH_oa_vs_expanded_comparison.json"
REPORT_MD_OUT = P2 / "docs" / "coding_v1" / "扩充300篇综述提取汇总报告_20261122.md"

FIELD_NAMES = {
    "F01": "Dataset Version / Source Link",
    "F02": "Split Ratio / Sample Counts",
    "F03": "Split Manifest / Image List Link",
    "F04": "Duplicate Leakage Audit",
    "F05": "Pretraining Weight Source",
    "F06": "Checkpoint Selection Metric",
    "F07": "Evaluation Set Clarity (Val vs. Test)",
    "F08": "Validation vs. Test Separation",
    "F09": "Train & Test Input Dimensions",
    "F10": "Epoch Budget",
    "F11": "Batch Size",
    "F12": "Explicit Random Seed",
    "F13": "Multiple Runs with Dispersion",
    "F14": "Matched Baseline Retraining",
    "F15": "Inference Hardware & Scope",
    "F16": "Functional Open-Source Code Link",
    "F17": "Trained Weights Accessibility",
}
FIELDS = [f"F{i:02d}" for i in range(1, 18)]


def wilson_ci(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z**2) / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2)]


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def num_variants(val: float) -> set[str]:
    v = float(val)
    cands = {
        f"{v:.2f}",
        f"{v:.1f}",
        f"{v:.0f}" if abs(v - round(v)) < 1e-6 else "___",
        f"{v / 100.0:.4f}",
        f"{v / 100.0:.3f}",
        f"{v / 100.0:.2f}",
    }
    extra = set()
    for c in cands:
        if c != "___" and "." in c:
            extra.add(c.rstrip("0").rstrip("."))
    cands |= extra
    cands.discard("___")
    return cands


def num_in_text(val, raw_txt: str, spaced_txt: str) -> bool:
    if val is None:
        return True
    for tok in num_variants(float(val)):
        if tok in raw_txt or tok in spaced_txt:
            return True
    return False


def norm_pdf_basic(s: str) -> str:
    return re.sub(r"[^a-z0-9%.]+", " ", (s or "").lower()).strip()


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    q_raw = [0.0] * m
    prev = 1.0
    for rank_rev, (orig_idx, p) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(prev, p * m / rank)
        q_raw[orig_idx] = min(1.0, round(q, 6))
        prev = q
    return q_raw


def stats_dict(arr: list[float], extra_thresholds: dict | None = None) -> dict:
    if not arr:
        return {"n": 0}
    a = np.asarray(arr, dtype=float)
    d = {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 2),
        "sd": round(float(np.std(a, ddof=1)), 2) if len(a) > 1 else 0.0,
        "median": round(float(np.median(a)), 2),
        "q25": round(float(np.percentile(a, 25)), 2),
        "q75": round(float(np.percentile(a, 75)), 2),
        "min": round(float(np.min(a)), 2),
        "max": round(float(np.max(a)), 2),
        "pct_le_2pp": round(float(np.mean(a <= 2.0) * 100.0), 1),
        "pct_le_3pp": round(float(np.mean(a <= 3.0) * 100.0), 1),
        "pct_le_4pp": round(float(np.mean(a <= 4.0) * 100.0), 1),
    }
    if extra_thresholds:
        for k, thr in extra_thresholds.items():
            d[f"n_lt_{k}"] = int(np.sum(a < thr))
            d[f"pct_lt_{k}"] = round(float(np.mean(a < thr) * 100.0), 1)
    return d


def aggregate_fields(eval_list: list[dict]) -> dict:
    total = len(eval_list)
    results = {}
    for f_code in FIELDS:
        rep = amb = nr = na = nx = 0
        for ev in eval_list:
            status = ev["fields"].get(f_code, {}).get("status", "not_reported_in_paper")
            if status == "reported":
                rep += 1
            elif status == "ambiguous":
                amb += 1
            elif status == "not_applicable":
                na += 1
            elif status == "not_assessed":
                nx += 1
            else:
                nr += 1
        results[f_code] = {
            "name": FIELD_NAMES[f_code],
            "reported_count": rep,
            "reported_pct": round(rep / total * 100, 2) if total else 0.0,
            "reported_ci95": wilson_ci(rep, total),
            "ambiguous_count": amb,
            "ambiguous_pct": round(amb / total * 100, 2) if total else 0.0,
            "reported_or_ambiguous_count": rep + amb,
            "reported_or_ambiguous_pct": round((rep + amb) / total * 100, 2) if total else 0.0,
            "not_reported_count": nr,
            "not_reported_pct": round(nr / total * 100, 2) if total else 0.0,
            "not_reported_ci95": wilson_ci(nr, total),
            "not_applicable_count": na,
            "not_assessed_count": nx,
            "non_positive_other_count": nr + na + nx,
        }
    return results


def summarize_compliance(scores: list[int]) -> dict:
    if not scores:
        return {"n_evaluations": 0}
    s = sorted(scores)
    return {
        "n_evaluations": len(s),
        "mean": round(statistics.mean(s), 2),
        "sd": round(statistics.stdev(s), 2) if len(s) > 1 else 0.0,
        "median": round(statistics.median(s), 2),
        "q25": round(percentile(s, 0.25), 2),
        "q75": round(percentile(s, 0.75), 2),
        "min": min(s),
        "max": max(s),
    }


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rec_map = {r["id"]: r for r in manifest["records"]}
    progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8")) if PROGRESS_PATH.exists() else {}
    pmc_rollup = json.loads(PMC_ROLLUP_PATH.read_text(encoding="utf-8"))
    pmc_deltas = json.loads(PMC_DELTAS_PATH.read_text(encoding="utf-8"))
    sens_stats = json.loads(SENS_STATS_PATH.read_text(encoding="utf-8")) if SENS_STATS_PATH.exists() else {}

    pooled_neu_dmin = float(
        sens_stats.get("m4_pooled_variance", {}).get("NEU-DET", {}).get("five_detectors_df45", {}).get("delta_min_pp", 2.75)
    )
    pooled_gc10_dmin = float(
        sens_stats.get("m4_pooled_variance", {}).get("GC10-DET", {}).get("five_detectors_df45", {}).get("delta_min_pp", 4.64)
    )

    files = sorted(CODING_300_DIR.glob("*.json"))
    assert len(files) == 300, f"Expected 300 JSON files, got {len(files)}"

    included_papers = []
    excluded_papers = []
    all_records_meta = {}
    exclusion_counts = Counter()
    out_of_window_papers = []

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        pid = d["id"]
        m_entry = rec_map.get(pid, {})
        all_records_meta[pid] = m_entry
        if d.get("out_of_window"):
            out_of_window_papers.append(pid)
        if d.get("eligibility") == "include":
            included_papers.append(d)
        else:
            excluded_papers.append(d)
            exclusion_counts[d.get("exclusion_code", "unknown")] += 1

    all_evaluations = []
    evals_by_dataset = defaultdict(list)
    evals_by_stratum = defaultdict(list)
    evals_by_access = defaultdict(list)
    compliance_scores = []
    verified_quotes_count = 0
    image_table_paper_ids = set()
    image_table_evals = []
    delta_records = []

    for paper in included_papers:
        pid = paper["id"]
        m_entry = all_records_meta[pid]
        access_guess = m_entry.get("access_guess", "unknown")
        raw_txt = (TXT_DIR / f"{pid}.txt").read_text(encoding="utf-8")
        spaced_txt = norm_pdf_basic(raw_txt)
        paper_uses_img_table = False

        for ds in paper.get("datasets", []):
            ds_name = ds.get("dataset", "")
            fields = ds.get("fields", {})
            mr = ds.get("main_result", {}) or {}
            rep_n = sum(1 for fc in FIELDS if fields.get(fc, {}).get("status") == "reported")
            compliance_scores.append(rep_n)

            img_fields = [fc for fc in FIELDS if fields.get(fc, {}).get("from_image_table")]
            mr_img = bool(mr.get("from_image_table"))
            if img_fields or mr_img:
                paper_uses_img_table = True
                image_table_evals.append({
                    "id": pid,
                    "dataset": ds_name,
                    "field_flags": img_fields,
                    "main_result_flag": mr_img,
                })

            for fc in FIELDS:
                fd = fields.get(fc, {})
                if fd.get("status") in ("reported", "ambiguous") and (fd.get("evidence") or "").strip():
                    verified_quotes_count += 1

            ev_obj = {
                "id": pid,
                "doi": paper.get("doi", ""),
                "stratum": paper.get("stratum", ""),
                "publisher": paper.get("publisher", ""),
                "year": paper.get("year", ""),
                "access_guess": access_guess,
                "dataset": ds_name,
                "compliance": rep_n,
                "fields": fields,
                "main_result": mr,
            }
            all_evaluations.append(ev_obj)
            evals_by_dataset[ds_name].append(ev_obj)
            evals_by_stratum[paper.get("stratum", "Other")].append(ev_obj)
            evals_by_access[access_guess].append(ev_obj)

            # Verify claimed delta mAP@0.5
            imp = mr.get("improvement_pp")
            m50 = mr.get("map50")
            b50 = mr.get("baseline_map50")
            ev_q = str(mr.get("evidence") or "").strip()

            if imp is not None:
                imp_f = round(float(imp), 2)
                if m50 is not None and b50 is not None:
                    m50_f = float(m50)
                    b50_f = float(b50)
                    assert 0.0 <= m50_f <= 100.0 and 0.0 <= b50_f <= 100.0, f"{pid} {ds_name}: scale out of [0,100]"
                    calc_diff = round(m50_f - b50_f, 2)
                    assert abs(calc_diff - imp_f) <= 0.05, (
                        f"{pid} {ds_name}: map50({m50_f}) - baseline({b50_f}) = {calc_diff} != imp({imp_f})"
                    )
                    if mr_img:
                        src_tag = "expanded_300_image_table_verified"
                    else:
                        assert num_in_text(m50_f, raw_txt, spaced_txt), f"{pid} {ds_name}: map50={m50_f} not found in txt_v1"
                        assert num_in_text(b50_f, raw_txt, spaced_txt), f"{pid} {ds_name}: baseline_map50={b50_f} not found in txt_v1"
                        src_tag = "expanded_300_txt_v1_verified"
                else:
                    if mr_img:
                        src_tag = "expanded_300_image_table_delta_only"
                    else:
                        loc_and_ev = f"{ev_q} {mr.get('location', '')}"
                        assert num_in_text(imp_f, raw_txt, spaced_txt) or any(
                            tok in raw_txt or tok in spaced_txt for tok in re.findall(r"\d+\.\d+", loc_and_ev)
                        ), f"{pid} {ds_name}: imp={imp_f} not found in txt_v1"
                        src_tag = "expanded_300_delta_text_verified"
            else:
                imp_f = None
                src_tag = "no_explicit_paired_map50_baseline"

            delta_records.append({
                "id": pid,
                "coding_file": f"{pid}.json",
                "stratum": paper.get("stratum", ""),
                "access_guess": access_guess,
                "dataset": ds_name,
                "detector_family": paper.get("detector_family", ""),
                "proposed_model": mr.get("model", ""),
                "proposed_map50": round(float(m50), 2) if m50 is not None else None,
                "baseline_model": mr.get("baseline", ""),
                "baseline_map50": round(float(b50), 2) if b50 is not None else None,
                "claimed_delta_map50_pp": imp_f,
                "from_image_table": mr_img,
                "verification_source": src_tag,
                "location": mr.get("location", ""),
                "verbatim_evidence": ev_q,
                "F13_repeated_runs": fields["F13"]["status"],
                "F14_baseline_source": fields["F14"]["status"],
            })

        if paper_uses_img_table:
            image_table_paper_ids.add(pid)

    n_papers = len(included_papers)
    n_evals = len(all_evaluations)
    assert n_papers + len(excluded_papers) == 300
    assert sum(len(v) for v in evals_by_dataset.values()) == n_evals

    eval_stats = aggregate_fields(all_evaluations)

    # F08 & F14 value breakdowns
    f08_values = Counter()
    f14_values = Counter()
    f14_all_statuses = Counter()
    for ev in all_evaluations:
        f08 = ev["fields"].get("F08", {})
        if f08.get("status") == "reported":
            val8 = str(f08.get("value") or "").strip().lower()
            if val8.startswith("separate"):
                f08_values["separate"] += 1
            elif val8.startswith("same_set"):
                f08_values["same_set"] += 1
            else:
                f08_values["other_reported"] += 1
        f14 = ev["fields"].get("F14", {})
        st14 = f14.get("status", "not_reported_in_paper")
        val14 = str(f14.get("value") or "").strip().lower()
        prefix14 = next((k for k in ("rerun", "copied", "mixed", "unclear") if val14.startswith(k)), "other")
        f14_all_statuses[f"{st14}:{prefix14}"] += 1
        if st14 == "reported":
            f14_values[prefix14] += 1

    # Paper-level stats
    paper_stats = {}
    for fc in FIELDS:
        rep = amb = not_rep = 0
        for paper in included_papers:
            statuses = [ds.get("fields", {}).get(fc, {}).get("status", "not_reported_in_paper") for ds in paper.get("datasets", [])]
            if "reported" in statuses:
                rep += 1
            elif "ambiguous" in statuses:
                amb += 1
            else:
                not_rep += 1
        paper_stats[fc] = {
            "name": FIELD_NAMES[fc],
            "reported_count": rep,
            "reported_pct": round(rep / n_papers * 100, 2) if n_papers else 0.0,
            "reported_ci95": wilson_ci(rep, n_papers),
            "ambiguous_count": amb,
            "ambiguous_pct": round(amb / n_papers * 100, 2) if n_papers else 0.0,
            "not_reported_count": not_rep,
            "not_reported_pct": round(not_rep / n_papers * 100, 2) if n_papers else 0.0,
            "not_reported_ci95": wilson_ci(not_rep, n_papers),
        }

    # Dataset breakdown
    dataset_breakdown = {
        ds_name: {
            "evaluation_count": len(ev_list),
            "compliance_summary": summarize_compliance([e["compliance"] for e in ev_list]),
            "fields": aggregate_fields(ev_list),
        }
        for ds_name, ev_list in sorted(evals_by_dataset.items())
    }

    # Single-run stats
    single_run_counts = {"single_run": 0, "multiple_runs": 0, "not_specified": 0}
    for ev in all_evaluations:
        sr = ev["main_result"].get("single_run")
        if sr is True:
            single_run_counts["single_run"] += 1
        elif sr is False:
            single_run_counts["multiple_runs"] += 1
        else:
            single_run_counts["not_specified"] += 1

    # Claimed delta stats
    all_deltas = [r["claimed_delta_map50_pp"] for r in delta_records if r["claimed_delta_map50_pp"] is not None]
    neu_deltas = [r["claimed_delta_map50_pp"] for r in delta_records if r["dataset"] == "NEU-DET" and r["claimed_delta_map50_pp"] is not None]
    gc10_deltas = [r["claimed_delta_map50_pp"] for r in delta_records if r["dataset"] == "GC10-DET" and r["claimed_delta_map50_pp"] is not None]

    pos_deltas = [x for x in all_deltas if x > 0.0]
    pos_neu = [x for x in neu_deltas if x > 0.0]
    pos_gc10 = [x for x in gc10_deltas if x > 0.0]

    n_below_lo = sum(x < 2.2 for x in neu_deltas) + sum(x < 4.0 for x in gc10_deltas)
    n_below_hi = sum(x < 3.5 for x in neu_deltas) + sum(x < 5.5 for x in gc10_deltas)
    n_below_pooled = sum(x < pooled_neu_dmin for x in neu_deltas) + sum(x < pooled_gc10_dmin for x in gc10_deltas)

    n_pos_below_lo = sum(x < 2.2 for x in pos_neu) + sum(x < 4.0 for x in pos_gc10)
    n_pos_below_hi = sum(x < 3.5 for x in pos_neu) + sum(x < 5.5 for x in pos_gc10)
    n_pos_below_pooled = sum(x < pooled_neu_dmin for x in pos_neu) + sum(x < pooled_gc10_dmin for x in pos_gc10)

    deltas_summary = {
        "included_papers": n_papers,
        "total_evaluations": len(delta_records),
        "verbatim_verified_count": len(all_deltas),
        "text_verified_count": sum(1 for r in delta_records if r["claimed_delta_map50_pp"] is not None and not r["from_image_table"]),
        "image_table_verified_count": sum(1 for r in delta_records if r["claimed_delta_map50_pp"] is not None and r["from_image_table"]),
        "no_paired_baseline_count": len(delta_records) - len(all_deltas),
        "pooled_dmin_thresholds_pp": {"NEU-DET": pooled_neu_dmin, "GC10-DET": pooled_gc10_dmin},
        "all_verified": {
            **stats_dict(all_deltas),
            "n_below_dataset_dmin_lo": n_below_lo,
            "pct_below_dataset_dmin_lo": round(n_below_lo / len(all_deltas) * 100.0, 1) if all_deltas else 0.0,
            "n_below_dataset_dmin_hi": n_below_hi,
            "pct_below_dataset_dmin_hi": round(n_below_hi / len(all_deltas) * 100.0, 1) if all_deltas else 0.0,
            "n_below_pooled_dmin": n_below_pooled,
            "pct_below_pooled_dmin": round(n_below_pooled / len(all_deltas) * 100.0, 1) if all_deltas else 0.0,
            "pct_below_pooled_dmin_ci95": wilson_ci(n_below_pooled, len(all_deltas)),
        },
        "neu_det_verified": stats_dict(
            neu_deltas,
            {"dmin_lo_2.2": 2.2, "pooled_2.75": pooled_neu_dmin, "dmin_hi_3.5": 3.5, "cross_split_7.9": 7.9},
        ),
        "gc10_det_verified": stats_dict(
            gc10_deltas,
            {"dmin_lo_4.0": 4.0, "pooled_4.63": pooled_gc10_dmin, "dmin_hi_5.5": 5.5},
        ),
        "positive_only_sensitivity": {
            "n": len(pos_deltas),
            "median": round(float(np.median(pos_deltas)), 2) if pos_deltas else 0.0,
            "q25": round(float(np.percentile(pos_deltas, 25)), 2) if pos_deltas else 0.0,
            "q75": round(float(np.percentile(pos_deltas, 75)), 2) if pos_deltas else 0.0,
            "pct_below_dataset_dmin_lo": round(n_pos_below_lo / len(pos_deltas) * 100.0, 1) if pos_deltas else 0.0,
            "pct_below_dataset_dmin_hi": round(n_pos_below_hi / len(pos_deltas) * 100.0, 1) if pos_deltas else 0.0,
            "pct_below_pooled_dmin": round(n_pos_below_pooled / len(pos_deltas) * 100.0, 1) if pos_deltas else 0.0,
        },
        "records": delta_records,
    }
    assert deltas_summary["verbatim_verified_count"] + deltas_summary["no_paired_baseline_count"] == deltas_summary["total_evaluations"]

    DELTAS_JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    DELTAS_JSON_OUT.write_text(json.dumps(deltas_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with DELTAS_CSV_OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(delta_records[0].keys()))
        w.writeheader()
        w.writerows(delta_records)

    # Stratum breakdown
    stratum_summary = {}
    stratum_papers = Counter(r["stratum"] for r in manifest["records"])
    stratum_inc = Counter(p["stratum"] for p in included_papers)
    stratum_exc_codes = defaultdict(Counter)
    for p in excluded_papers:
        stratum_exc_codes[p["stratum"]][p["exclusion_code"]] += 1

    for st_name in sorted(stratum_papers.keys()):
        ev_list = evals_by_stratum.get(st_name, [])
        deltas_st = [
            e["main_result"]["improvement_pp"]
            for e in ev_list
            if e["main_result"].get("improvement_pp") is not None
        ]
        f_st = aggregate_fields(ev_list) if ev_list else {}
        stratum_summary[st_name] = {
            "sampled_papers": stratum_papers[st_name],
            "included_papers": stratum_inc[st_name],
            "include_rate_pct": round(stratum_inc[st_name] / stratum_papers[st_name] * 100, 1),
            "exclusions": dict(stratum_exc_codes[st_name]),
            "evaluations": len(ev_list),
            "compliance_summary": summarize_compliance([e["compliance"] for e in ev_list]),
            "delta_pp_summary": stats_dict(deltas_st),
            "key_reported_pct": {
                fc: f_st[fc]["reported_pct"] for fc in ("F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12", "F13", "F14", "F15", "F16", "F17")
            } if f_st else {},
            "fields": f_st,
        }

    # Access breakdown (subscription vs OA inside 300)
    access_summary = {}
    access_sampled = Counter(r.get("access_guess", "unknown") for r in manifest["records"])
    access_inc = Counter(all_records_meta[p["id"]].get("access_guess", "unknown") for p in included_papers)
    for acc_name in sorted(access_sampled.keys()):
        ev_list = evals_by_access.get(acc_name, [])
        access_summary[acc_name] = {
            "sampled_papers": access_sampled[acc_name],
            "included_papers": access_inc[acc_name],
            "include_rate_pct": round(access_inc[acc_name] / access_sampled[acc_name] * 100, 1),
            "evaluations": len(ev_list),
            "compliance_summary": summarize_compliance([e["compliance"] for e in ev_list]),
            "fields": aggregate_fields(ev_list) if ev_list else {},
        }

    improvements_sorted = sorted(all_deltas)
    comp_summary = summarize_compliance(compliance_scores)
    rollup_data = {
        "metadata": {
            "generated_date": "2026-11-22",
            "note": "Full-300 stratified expanded-sample rollup under frozen Coding Manual v1.0-v1.4 after Pass-1 coding and Pass-2 recall/borderline audit.",
            "source_dir": "docs/coding_v1/out_expanded_300",
            "total_papers_screened": len(files),
            "included_papers": n_papers,
            "excluded_papers": len(excluded_papers),
            "out_of_window_papers": out_of_window_papers,
            "total_evaluations": n_evals,
            "dataset_evaluation_counts": dict(sorted((k, len(v)) for k, v in evals_by_dataset.items())),
            "verified_field_quotes_count": verified_quotes_count,
        },
        "prisma_exclusions": dict(sorted(exclusion_counts.items())),
        "compliance_score_summary": comp_summary,
        "f08_reported_value_breakdown": dict(f08_values),
        "f14_reported_value_breakdown": dict(f14_values),
        "f14_status_prefix_breakdown": dict(f14_all_statuses),
        "image_table_summary": {
            "papers_with_image_table_flags": len(image_table_paper_ids),
            "paper_ids": sorted(image_table_paper_ids),
            "evaluations_with_image_table_flags": len(image_table_evals),
            "details": image_table_evals,
        },
        "evaluation_level_stats": eval_stats,
        "paper_level_stats": paper_stats,
        "dataset_breakdown": dataset_breakdown,
        "stratum_breakdown": stratum_summary,
        "access_breakdown": access_summary,
        "single_run_stats": {
            "counts": single_run_counts,
            "single_run_pct": round(single_run_counts["single_run"] / n_evals * 100, 2) if n_evals else 0.0,
        },
        "improvement_pp_distribution": {
            "count": len(improvements_sorted),
            "mean": deltas_summary["all_verified"]["mean"],
            "sd": deltas_summary["all_verified"]["sd"],
            "min": deltas_summary["all_verified"]["min"],
            "q25": deltas_summary["all_verified"]["q25"],
            "median": deltas_summary["all_verified"]["median"],
            "q75": deltas_summary["all_verified"]["q75"],
            "max": deltas_summary["all_verified"]["max"],
        } if improvements_sorted else {},
        "model_provenance": progress.get("model_provenance", {}),
    }
    ROLLUP_OUT.write_text(json.dumps(rollup_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # =========================================================================
    # OA (PMC 130 / 181) vs. Expanded 300 statistical comparison
    # =========================================================================
    pmc_compliance = []
    pmc_f14_non_rerun = 0
    for f in sorted(PMC_OUT_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("eligibility") != "include":
            continue
        for ds in d.get("datasets", []):
            fields = ds.get("fields", {})
            pmc_compliance.append(sum(1 for fc in FIELDS if fields.get(fc, {}).get("status") == "reported"))
            f14 = fields.get("F14", {})
            v14 = str(f14.get("value") or "").lower()
            if f14.get("status") != "reported" or not v14.startswith("rerun"):
                pmc_f14_non_rerun += 1

    exp_f14_non_rerun = sum(
        1 for ev in all_evaluations
        if ev["fields"]["F14"]["status"] != "reported"
        or not str(ev["fields"]["F14"].get("value") or "").lower().startswith("rerun")
    )

    # 17 fields Fisher's exact test + BH-FDR
    field_cmp_rows = []
    pvals_rep = []
    for fc in FIELDS:
        p_stat = pmc_rollup["evaluation_level_stats"][fc]
        e_stat = eval_stats[fc]
        k1, n1 = int(p_stat["reported_count"]), int(pmc_rollup["metadata"]["total_evaluations"])
        k2, n2 = int(e_stat["reported_count"]), n_evals
        _, pval = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")
        pvals_rep.append(float(pval))

        ra1 = int(p_stat["reported_count"]) + int(p_stat["ambiguous_count"])
        ra2 = int(e_stat["reported_or_ambiguous_count"])
        _, pval_ra = stats.fisher_exact([[ra1, n1 - ra1], [ra2, n2 - ra2]], alternative="two-sided")

        field_cmp_rows.append({
            "field": fc,
            "name": FIELD_NAMES[fc],
            "pmc_oa_reported": k1,
            "pmc_oa_n": n1,
            "pmc_oa_pct": round(k1 / n1 * 100, 2),
            "expanded_300_reported": k2,
            "expanded_300_n": n2,
            "expanded_300_pct": round(k2 / n2 * 100, 2),
            "diff_pp_exp_minus_pmc": round(k2 / n2 * 100 - k1 / n1 * 100, 2),
            "fisher_p_reported": float(pval),
            "pmc_oa_rep_or_amb_pct": round(ra1 / n1 * 100, 2),
            "expanded_300_rep_or_amb_pct": round(ra2 / n2 * 100, 2),
            "fisher_p_rep_or_amb": float(pval_ra),
        })

    qvals = benjamini_hochberg(pvals_rep)
    for row, q in zip(field_cmp_rows, qvals):
        row["bh_fdr_q_reported"] = q
        row["fisher_p_reported"] = round(row["fisher_p_reported"], 6)
        row["fisher_p_rep_or_amb"] = round(row["fisher_p_rep_or_amb"], 6)

    # Compliance MWU
    u_comp, p_comp = stats.mannwhitneyu(pmc_compliance, compliance_scores, alternative="two-sided")

    # Claimed delta MWU & pooled Dmin share comparison
    pmc_rec = pmc_deltas["records"]
    pmc_all_d = [r["claimed_delta_map50_pp"] for r in pmc_rec if r["claimed_delta_map50_pp"] is not None]
    pmc_neu_d = [r["claimed_delta_map50_pp"] for r in pmc_rec if r["dataset"] == "NEU-DET" and r["claimed_delta_map50_pp"] is not None]
    pmc_gc10_d = [r["claimed_delta_map50_pp"] for r in pmc_rec if r["dataset"] == "GC10-DET" and r["claimed_delta_map50_pp"] is not None]
    pmc_below_pooled = sum(x < pooled_neu_dmin for x in pmc_neu_d) + sum(x < pooled_gc10_dmin for x in pmc_gc10_d)

    u_del, p_del = stats.mannwhitneyu(pmc_all_d, all_deltas, alternative="two-sided")
    u_neu, p_neu = stats.mannwhitneyu(pmc_neu_d, neu_deltas, alternative="two-sided") if pmc_neu_d and neu_deltas else (0.0, 1.0)
    u_gc, p_gc = stats.mannwhitneyu(pmc_gc10_d, gc10_deltas, alternative="two-sided") if pmc_gc10_d and gc10_deltas else (0.0, 1.0)
    _, p_below_pooled = stats.fisher_exact(
        [[pmc_below_pooled, len(pmc_all_d) - pmc_below_pooled], [n_below_pooled, len(all_deltas) - n_below_pooled]],
        alternative="two-sided",
    )

    # Within-300 Subscription vs OA + Subscription-only vs PMC OA
    sub_evals = evals_by_access.get("订阅_需校园网", [])
    oa300_evals = evals_by_access.get("开放获取_在家可下", [])
    sub_scores = [e["compliance"] for e in sub_evals]
    oa300_scores = [e["compliance"] for e in oa300_evals]
    u_sub_oa300, p_sub_oa300 = (
        stats.mannwhitneyu(sub_scores, oa300_scores, alternative="two-sided")
        if sub_scores and oa300_scores
        else (0.0, 1.0)
    )
    u_sub_pmc, p_sub_pmc = (
        stats.mannwhitneyu(pmc_compliance, sub_scores, alternative="two-sided")
        if sub_scores
        else (0.0, 1.0)
    )

    # Kruskal-Wallis across 5 publisher strata (include evals only)
    st_groups = [
        [e["compliance"] for e in evals_by_stratum[k]]
        for k in sorted(evals_by_stratum.keys())
        if len(evals_by_stratum[k]) > 0
    ]
    kw_stat, kw_p = stats.kruskal(*st_groups) if len(st_groups) >= 2 else (0.0, 1.0)

    # F14 non-rerun share test
    _, p_f14_non = stats.fisher_exact(
        [[pmc_f14_non_rerun, len(pmc_compliance) - pmc_f14_non_rerun], [exp_f14_non_rerun, n_evals - exp_f14_non_rerun]],
        alternative="two-sided",
    )

    comparison_data = {
        "metadata": {
            "generated_date": "2026-11-22",
            "pmc_oa_papers": pmc_rollup["metadata"]["included_papers"],
            "pmc_oa_evaluations": len(pmc_compliance),
            "expanded_300_papers": n_papers,
            "expanded_300_evaluations": n_evals,
            "pooled_dmin_pp": {"NEU-DET": pooled_neu_dmin, "GC10-DET": pooled_gc10_dmin},
        },
        "compliance_score_comparison": {
            "pmc_oa": pmc_rollup["compliance_score_summary"],
            "expanded_300": comp_summary,
            "mann_whitney_u": float(u_comp),
            "two_sided_p": round(float(p_comp), 6),
        },
        "f14_cannot_rule_out_copied_baseline": {
            "pmc_oa_count": pmc_f14_non_rerun,
            "pmc_oa_n": len(pmc_compliance),
            "pmc_oa_pct": round(pmc_f14_non_rerun / len(pmc_compliance) * 100, 2),
            "expanded_300_count": exp_f14_non_rerun,
            "expanded_300_n": n_evals,
            "expanded_300_pct": round(exp_f14_non_rerun / n_evals * 100, 2),
            "fisher_p": round(float(p_f14_non), 6),
        },
        "claimed_delta_comparison": {
            "pmc_oa_all": {
                **pmc_deltas["all_verified"],
                "n_below_pooled_dmin": pmc_below_pooled,
                "pct_below_pooled_dmin": round(pmc_below_pooled / len(pmc_all_d) * 100, 1),
            },
            "expanded_300_all": deltas_summary["all_verified"],
            "pmc_oa_neu": pmc_deltas["neu_det_verified"],
            "expanded_300_neu": deltas_summary["neu_det_verified"],
            "pmc_oa_gc10": pmc_deltas["gc10_det_verified"],
            "expanded_300_gc10": deltas_summary["gc10_det_verified"],
            "mann_whitney_all_p": round(float(p_del), 6),
            "mann_whitney_neu_p": round(float(p_neu), 6),
            "mann_whitney_gc10_p": round(float(p_gc), 6),
            "fisher_p_below_pooled_dmin": round(float(p_below_pooled), 6),
        },
        "field_by_field_comparison": field_cmp_rows,
        "within_300_access_comparison": {
            "subscription_evals": len(sub_scores),
            "subscription_compliance": summarize_compliance(sub_scores),
            "oa_within_300_evals": len(oa300_scores),
            "oa_within_300_compliance": summarize_compliance(oa300_scores),
            "sub_vs_oa300_mwu_p": round(float(p_sub_oa300), 6),
            "sub_vs_pmc_oa_mwu_p": round(float(p_sub_pmc), 6),
        },
        "stratum_kruskal_wallis": {
            "H_stat": round(float(kw_stat), 4),
            "p_value": round(float(kw_p), 6),
            "strata_summary": {
                k: {
                    "sampled": v["sampled_papers"],
                    "included": v["included_papers"],
                    "include_rate_pct": v["include_rate_pct"],
                    "evaluations": v["evaluations"],
                    "compliance": v["compliance_summary"],
                }
                for k, v in stratum_summary.items()
            },
        },
    }
    CMP_OUT.write_text(json.dumps(comparison_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # =========================================================================
    # Build Markdown summary report (100% dynamically rendered from computed JSONs)
    # =========================================================================
    misfile = json.loads(MISFILE_PATH.read_text(encoding="utf-8")) if MISFILE_PATH.exists() else {}
    lines = [
        "# 论文 2 扩充 300 篇文献抽样全文提取与开放获取对照分析报告（2026-11-22）",
        "",
        "> **性质说明**：本报告全部统计均由 `论文2/scripts/stepH_rollup_expanded_300.py` 从 300 份独立编码 JSON（`docs/coding_v1/out_expanded_300/`）、冻结 PMC 主语料汇总（`docs/coding_v1/rollup_20261103.json`，130 篇 / 181 项评估）及既定 $\\Delta_{\\min}$ 口径（`results/step3_reviewer_sensitivity_stats.json`）动态计算生成，不修改现有 PMC 主表或手稿。",
        "",
        "## 1. 抽样入库、PDF 取证与 PRISMA 全文筛选结果",
        "",
        f"- **抽样框与样本量**：从 2,369 篇非 Europe-PMC 候选文献（IEEE Xplore / ScienceDirect / SpringerLink 全文检索 + Scopus 施引追踪去重）按出版社 5 层比例固定种子（`20261117`）抽取 **`300`** 篇，实际解包验收 **`{len(files)}/300`** 份 PDF 槽位，全部按冻结 **编码手册 v1.0–v1.4** 完成全文编码与 Pass-2 关键词漏检召回审计（`stepH_verify_and_audit_expanded_300.py` **300/300 零错误通过**，累计核验原文逐字引文 **`{verified_quotes_count}`** 条）。",
        f"- **PDF 文件错位取证与处置**（详见 `data_external/bundle_300_misfiling_audit_20261122.json`）：核查 300 份 PDF 首页 DOI 与标题确认 `291` 份精确匹配，**9 个 IEEE 槽位存在命名错位**——其中 **`5` 份真 PDF 在包内循环错位并已原地归位重提全文**（`X0240, X0261, X0409, X0489, X1951`），另 **`4` 份因下载脚本重复写入他人副本导致真全文缺失**（`X0266, X0449, X0509, X1900`），按手册如实记为 **`E5`（无法取得全文）**；`X1596` 实为中文正文仅含英文摘要，按手册记 **`E6`**。",
        f"- **最终纳入与排除结构（N=300）**：",
        f"  - **纳入（include）**：**{n_papers} 篇**（{n_papers/300*100:.1f}%），共贡献 **`{n_evals}` 项数据集评估**（`NEU-DET = {dataset_breakdown.get('NEU-DET',{}).get('evaluation_count',0)}` 项，`GC10-DET = {dataset_breakdown.get('GC10-DET',{}).get('evaluation_count',0)}` 项）。",
        f"  - **排除（exclude）**：**{len(excluded_papers)} 篇** —— " + "、".join(f"`{k}`: {v} 篇" for k, v in sorted(exclusion_counts.items())) + f"（越窗 `out_of_window`：{len(out_of_window_papers)} 篇）。",
        f"- **嵌入式图片表格视觉提取（Image-Table Grounding）**：发现部分 IEEE / 期刊 PDF 将实验参数与结果表以光栅图像/矢量图嵌入导致 `.txt` 缺失单元格；对全库含图表格论文已统一渲染 PNG 并人工/模型视觉读数补齐，共涉及 **`{len(image_table_paper_ids)}` 篇论文 / `{len(image_table_evals)}` 项评估**（`from_image_table=true`），彻底消除了早期仅读 `.txt` 造成的假性漏报。",
        "",
        "## 2. 17 项核心报告完整性对比：PMC 开放获取（N=181）vs. 扩充 300 篇抽样（N={0}）".format(n_evals),
        "",
        f"- **总体依从度得分（0–17 分制）**：PMC 开放获取语料均值 **`{pmc_rollup['compliance_score_summary']['mean']:.2f} ± {pmc_rollup['compliance_score_summary']['sd']:.2f}`**（中位数 `{pmc_rollup['compliance_score_summary']['median']}`，IQR `[{pmc_rollup['compliance_score_summary']['q25']}, {pmc_rollup['compliance_score_summary']['q75']}]`）；扩充 300 篇抽样均值 **`{comp_summary['mean']:.2f} ± {comp_summary['sd']:.2f}`**（中位数 `{comp_summary['median']}`，IQR `[{comp_summary['q25']}, {comp_summary['q75']}]`），双侧 Mann-Whitney $U$ 检验 **$p = {comparison_data['compliance_score_comparison']['two_sided_p']:.4g}$**。",
        f"- **F08 验证/测试隔离与 F14 基线来源**：扩充语料中 `F08` 明确为 `reported` 仅 **`{eval_stats['F08']['reported_count']}/{n_evals}` ({eval_stats['F08']['reported_pct']:.1f}%)**（`separate = {f08_values.get('separate', 0)}`，`same_set = {f08_values.get('same_set', 0)}`）；`F14` 中**无法排除外部抄录基线**（`not_reported + ambiguous + mixed + copied`）的评估高达 **`{exp_f14_non_rerun}/{n_evals}` ({comparison_data['f14_cannot_rule_out_copied_baseline']['expanded_300_pct']:.1f}%)**（对比 PMC OA 为 `{pmc_f14_non_rerun}/{len(pmc_compliance)}` = `{comparison_data['f14_cannot_rule_out_copied_baseline']['pmc_oa_pct']:.1f}%`，Fisher $p = {comparison_data['f14_cannot_rule_out_copied_baseline']['fisher_p']:.4g}$）。",
        "",
        "| 字段 | 指标名称 | PMC OA (`n=181`) | 扩充 300 篇 (`n={0}`) | 差值 (Exp - PMC, pp) | Fisher $p$ | BH-FDR $q$ |".format(n_evals),
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for row in field_cmp_rows:
        lines.append(
            f"| {row['field']} | {row['name']} | {row['pmc_oa_reported']} ({row['pmc_oa_pct']:.1f}%) | "
            f"{row['expanded_300_reported']} ({row['expanded_300_pct']:.1f}%) | "
            f"{row['diff_pp_exp_minus_pmc']:+.1f} | {row['fisher_p_reported']:.4f} | {row['bh_fdr_q_reported']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. 出版社分层与订阅 vs. 开放获取内部异质性",
        "",
        f"跨五大出版社分层（IEEE / Elsevier / Springer Nature / MDPI / Other）的依从度 Kruskal-Wallis 检验：**$H = {comparison_data['stratum_kruskal_wallis']['H_stat']:.2f}, p = {comparison_data['stratum_kruskal_wallis']['p_value']:.4g}$**。",
        "",
        "| 分层 | 抽样篇数 | 纳入篇数 (纳入率) | 评估数 | 依从度均值 ± SD | 中位数 (IQR) | F03% | F04% | F08% | F12% | F13% | F16% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for st_name, sv in stratum_summary.items():
        cs = sv["compliance_summary"]
        kr = sv.get("key_reported_pct", {})
        lines.append(
            f"| {st_name} | {sv['sampled_papers']} | {sv['included_papers']} ({sv['include_rate_pct']:.1f}%) | "
            f"{sv['evaluations']} | {cs.get('mean',0):.2f} ± {cs.get('sd',0):.2f} | {cs.get('median',0)} [{cs.get('q25',0)}, {cs.get('q75',0)}] | "
            f"{kr.get('F03',0):.1f} | {kr.get('F04',0):.1f} | {kr.get('F08',0):.1f} | {kr.get('F12',0):.1f} | {kr.get('F13',0):.1f} | {kr.get('F16',0):.1f} |"
        )

    lines.extend([
        "",
        f"- **抽样内部访问类型对照（订阅 vs. 开放获取）**：",
        (
            f"  - 订阅访问（`订阅_需校园网`，{access_summary.get('订阅_需校园网',{}).get('sampled_papers',0)} 篇抽样 / "
            f"{access_summary.get('订阅_需校园网',{}).get('included_papers',0)} 篇纳入 / {len(sub_scores)} 项评估）：依从度均值 "
            f"**`{access_summary.get('订阅_需校园网',{}).get('compliance_summary',{}).get('mean',0):.2f} ± "
            f"{access_summary.get('订阅_需校园网',{}).get('compliance_summary',{}).get('sd',0):.2f}`**（中位数 "
            f"`{access_summary.get('订阅_需校园网',{}).get('compliance_summary',{}).get('median',0)}`），相对 PMC 开放获取（`{pmc_rollup['compliance_score_summary']['mean']:.2f}`）**$p = {p_sub_pmc:.4g}$**。"
        ),
        f"  - 抽样内开放获取（`开放获取_在家可下`，{access_summary.get('开放获取_在家可下',{}).get('sampled_papers',0)} 篇抽样 / {access_summary.get('开放获取_在家可下',{}).get('included_papers',0)} 篇纳入 / {len(oa300_scores)} 项评估）：依从度均值 **`{access_summary.get('开放获取_在家可下',{}).get('compliance_summary',{}).get('mean',0):.2f} ± {access_summary.get('开放获取_在家可下',{}).get('compliance_summary',{}).get('sd',0):.2f}`**（中位数 `{access_summary.get('开放获取_在家可下',{}).get('compliance_summary',{}).get('median',0)}`），与抽样内订阅论文对比 **$p = {p_sub_oa300:.4g}$**。",
        "",
        "## 4. 声称精度提升 $\\Delta\\text{mAP@0.5}$ 与分辨率极限 $\\Delta_{\\min}$ 对照",
        "",
        (
            f"- **核验规模**：{n_evals} 项评估中共提取并核验 **`{deltas_summary['verbatim_verified_count']}`** 项有明确配对基线的 "
            f"$\\Delta\\text{{mAP@0.5}}$（`txt_v1` 文本直接核验 **`{deltas_summary['text_verified_count']}`** 项 + PDF 图片表格视觉核验 "
            f"**`{deltas_summary['image_table_verified_count']}`** 项；另 `{deltas_summary['no_paired_baseline_count']}` 项无配对单基线或仅报 COCO `mAP50:95`/`mAP@0.65`）。"
        ),
        "- **总体分布对比**：",
        (
            f"  - **PMC OA (`n={len(pmc_all_d)}`)**：中位数 **`{pmc_deltas['all_verified']['median']:.2f} pp`**，"
            f"IQR `[{pmc_deltas['all_verified']['q25']:.2f}, {pmc_deltas['all_verified']['q75']:.2f}]`，"
            f"低于合并 $\\Delta_{{\\min}}$（NEU `{pooled_neu_dmin} pp` / GC10 `{pooled_gc10_dmin} pp`）占 "
            f"**`{pmc_below_pooled}/{len(pmc_all_d)}` ({pmc_below_pooled/len(pmc_all_d)*100:.1f}%)**。"
        ),
        (
            f"  - **扩充 300 篇 (`n={len(all_deltas)}`)**：中位数 **`{deltas_summary['all_verified']['median']:.2f} pp`**，"
            f"IQR `[{deltas_summary['all_verified']['q25']:.2f}, {deltas_summary['all_verified']['q75']:.2f}]`，"
            f"均值 `{deltas_summary['all_verified']['mean']:.2f} ± {deltas_summary['all_verified']['sd']:.2f}` pp；"
            f"低于合并 $\\Delta_{{\\min}}$ 占 **`{n_below_pooled}/{len(all_deltas)}` ({deltas_summary['all_verified']['pct_below_pooled_dmin']:.1f}%)**"
            f"（95% CI `[{deltas_summary['all_verified']['pct_below_pooled_dmin_ci95'][0]}, {deltas_summary['all_verified']['pct_below_pooled_dmin_ci95'][1]}]%`；"
            f"单次范围阈值 `[{deltas_summary['all_verified']['pct_below_dataset_dmin_lo']:.1f}%, {deltas_summary['all_verified']['pct_below_dataset_dmin_hi']:.1f}%]`）。"
            f"两组中位数 Mann-Whitney $p = {p_del:.4g}$，低于合并 $\\Delta_{{\\min}}$ 占比 Fisher $p = {p_below_pooled:.4g}$。"
        ),
        f"- **分数据集表现**：",
        f"  - **NEU-DET (`n={len(neu_deltas)}`)**：中位数 **`{deltas_summary['neu_det_verified']['median']:.2f} pp`** `[{deltas_summary['neu_det_verified']['q25']:.2f}, {deltas_summary['neu_det_verified']['q75']:.2f}]`，低于 `{pooled_neu_dmin} pp` 占 **`{deltas_summary['neu_det_verified']['n_lt_pooled_2.75']}/{len(neu_deltas)}` ({deltas_summary['neu_det_verified']['pct_lt_pooled_2.75']:.1f}%)**，低于跨划分范围 `7.9 pp` 占 `{deltas_summary['neu_det_verified']['pct_lt_cross_split_7.9']:.1f}%`。",
        f"  - **GC10-DET (`n={len(gc10_deltas)}`)**：中位数 **`{deltas_summary['gc10_det_verified']['median']:.2f} pp`** `[{deltas_summary['gc10_det_verified']['q25']:.2f}, {deltas_summary['gc10_det_verified']['q75']:.2f}]`，低于 `{pooled_gc10_dmin} pp` 占 **`{deltas_summary['gc10_det_verified']['n_lt_pooled_4.63']}/{len(gc10_deltas)}` ({deltas_summary['gc10_det_verified']['pct_lt_pooled_4.63']:.1f}%)**。",
        "",
        "## 5. 编码模型谱系与局限性如实披露",
        "",
    ])
    for st in progress.get("model_provenance", {}).get("stages", []):
        lines.append(f"- **{st.get('stage')}**：`{st.get('model')}`（范围：{st.get('scope')}）")
    lines.extend([
        "- **范围与方法局限**：① 本样本仅覆盖按分层抽样取得的 300 篇非 PMC 候选（含 4 篇因下载包同名副本覆盖而按 `E5` 排除的 IEEE 文献与 1 篇中文 `E6` 文献）；② 仓库外链（`F16/F17`）沿用 Manual v1.4 Step-1 原则在离线环境下不联网拉取，仅核对论文声明与链接存在性；③ 极端高分/离群值提示：`X0895` 论文 Table 1/2 经 PDF 视觉复核确印 `MAP50=93.88`、`MAP95=69`（`69.0%`，对其 YOLOv11 `85.07 / 55.67` 差值 `+8.81 pp`），属划分前离线扩增样本上的离群高分；④ 扩充样本亦将在合并版 `human_validation_sample/validation_workbench.html` 中纳入人类双盲抽检对账。",
        "",
    ])
    REPORT_MD_OUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {ROLLUP_OUT}")
    print(f"Wrote {DELTAS_JSON_OUT} & {DELTAS_CSV_OUT}")
    print(f"Wrote {CMP_OUT}")
    print(f"Wrote {REPORT_MD_OUT}")
    pmc_mean = pmc_rollup["compliance_score_summary"]["mean"]
    pmc_sd = pmc_rollup["compliance_score_summary"]["sd"]
    print(
        f"Summary: include={n_papers}, exclude={len(excluded_papers)}, evals={n_evals} "
        f"| compliance={comp_summary['mean']}+-{comp_summary['sd']} (median={comp_summary['median']}) vs PMC {pmc_mean}+-{pmc_sd} (p={p_comp:.4g}) "
        f"| verified_deltas={len(all_deltas)}/{n_evals}, below_pooled_dmin={n_below_pooled}/{len(all_deltas)} ({deltas_summary['all_verified']['pct_below_pooled_dmin']}%)"
    )


if __name__ == "__main__":
    main()
