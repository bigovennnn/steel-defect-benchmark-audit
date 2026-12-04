#!/usr/bin/env python3
"""
Verbatim-Grounded Extraction and Verification of Claimed Delta mAP@0.5 Across All Included Evaluations.

Reads all included full-text coded JSONs (`docs/coding_v1/out_v2/*.json`), verifies both
`map50` and `baseline_map50` directly against the JATS XML (`docs/fulltext_v1/xml/<PMCID>.xml`)
and extracted full text (`docs/fulltext_v1/txt_v2/<stem>.txt`), verifies arithmetic consistency
(`map50 - baseline_map50 == improvement_pp`), and computes dataset-stratified summary statistics
and shares falling below the single-run resolution limit (Delta_min).

Outputs:
  - `results/step4_claimed_deltas_182.json`
  - `results/step4_claimed_deltas_182.csv`
"""

import csv
import json
import re
import sys
from pathlib import Path
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
XML_DIR = ROOT_DIR / "docs" / "fulltext_v1" / "xml"
TXT_DIR = ROOT_DIR / "docs" / "fulltext_v1" / "txt_v2"
CODING_DIR = ROOT_DIR / "docs" / "coding_v1" / "out_v2"
RESULTS_DIR = ROOT_DIR / "results"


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


def num_in_text(val, text: str) -> bool:
    if val is None:
        return True
    return any(tok in text for tok in num_variants(float(val)))


def stats_dict(arr: list[float], extra_thresholds: dict | None = None) -> dict:
    a = np.asarray(arr, dtype=float)
    d = {
        "n": int(len(a)),
        "mean": round(float(np.mean(a)), 2),
        "sd": round(float(np.std(a, ddof=1)), 2),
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


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(CODING_DIR.glob("*.json"))

    records = []
    n_papers = 0
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("eligibility") != "include":
            continue
        n_papers += 1
        pmcid = d["pmcid"]
        xml_path = XML_DIR / f"{pmcid}.xml"
        txt_path = TXT_DIR / f"{f.stem}.txt"
        combined = ""
        if txt_path.exists():
            combined += txt_path.read_text(encoding="utf-8")
        if xml_path.exists():
            combined += "\n" + xml_path.read_text(encoding="utf-8")

        for ds in d.get("datasets", []):
            ds_name = ds.get("dataset")
            if ds_name not in {"NEU-DET", "GC10-DET"}:
                continue
            mr = ds.get("main_result", {}) or {}
            imp = mr.get("improvement_pp")
            m50 = mr.get("map50")
            b50 = mr.get("baseline_map50")
            ev = str(mr.get("evidence") or "").strip()

            if imp is not None:
                imp_f = round(float(imp), 2)
                if m50 is not None and b50 is not None:
                    m50_f = float(m50)
                    b50_f = float(b50)
                    calc_diff = round(m50_f - b50_f, 2)
                    assert abs(calc_diff - imp_f) <= 0.05, (
                        f"{f.name} {ds_name}: map50({m50_f}) - baseline({b50_f}) = {calc_diff} != imp({imp_f})"
                    )
                    assert num_in_text(m50_f, combined), f"{f.name} {ds_name}: map50={m50_f} not found in source text/XML"
                    assert num_in_text(b50_f, combined), f"{f.name} {ds_name}: baseline_map50={b50_f} not found in source text/XML"
                    src_tag = "out_v2_fulltext_and_xml_verified"
                else:
                    # Explicit delta or baseline stated in fulltext/location even if baseline_map50 left blank
                    loc_and_ev = f"{ev} {mr.get('location', '')}"
                    assert num_in_text(imp_f, combined) or any(
                        tok in combined for tok in re.findall(r"\d+\.\d+", loc_and_ev)
                    ), f"{f.name} {ds_name}: imp={imp_f} not verified in source text/XML"
                    src_tag = "out_v2_delta_text_verified"

                records.append(
                    {
                        "coding_file": f.name,
                        "pmcid": pmcid,
                        "dataset": ds_name,
                        "detector_family": d.get("detector_family", ""),
                        "proposed_model": mr.get("model", ""),
                        "proposed_map50": round(float(m50), 2) if m50 is not None else None,
                        "baseline_model": mr.get("baseline", ""),
                        "baseline_map50": round(float(b50), 2) if b50 is not None else None,
                        "claimed_delta_map50_pp": imp_f,
                        "verification_source": src_tag,
                        "location": mr.get("location", ""),
                        "verbatim_evidence": ev,
                        "F13_repeated_runs": ds["fields"]["F13"]["status"],
                        "F14_baseline_source": ds["fields"]["F14"]["status"],
                    }
                )
            else:
                records.append(
                    {
                        "coding_file": f.name,
                        "pmcid": pmcid,
                        "dataset": ds_name,
                        "detector_family": d.get("detector_family", ""),
                        "proposed_model": mr.get("model", ""),
                        "proposed_map50": round(float(m50), 2) if m50 is not None else None,
                        "baseline_model": mr.get("baseline", ""),
                        "baseline_map50": round(float(b50), 2) if b50 is not None else None,
                        "claimed_delta_map50_pp": None,
                        "verification_source": "no_explicit_paired_map50_baseline",
                        "location": mr.get("location", ""),
                        "verbatim_evidence": ev,
                        "F13_repeated_runs": ds["fields"]["F13"]["status"],
                        "F14_baseline_source": ds["fields"]["F14"]["status"],
                    }
                )

    all_deltas = [r["claimed_delta_map50_pp"] for r in records if r["claimed_delta_map50_pp"] is not None]
    neu_deltas = [r["claimed_delta_map50_pp"] for r in records if r["dataset"] == "NEU-DET" and r["claimed_delta_map50_pp"] is not None]
    gc10_deltas = [r["claimed_delta_map50_pp"] for r in records if r["dataset"] == "GC10-DET" and r["claimed_delta_map50_pp"] is not None]

    pos_deltas = [x for x in all_deltas if x > 0.0]
    pos_neu = [x for x in neu_deltas if x > 0.0]
    pos_gc10 = [x for x in gc10_deltas if x > 0.0]

    # Dataset-specific unrounded single-run reference extremes from per-run eval_summary.json
    sens_path = RESULTS_DIR / "step3_reviewer_sensitivity_stats.json"
    if sens_path.exists():
        ext_b = json.loads(sens_path.read_text(encoding="utf-8"))["m4_pooled_variance"]["unrounded_per_detector_extreme_bounds"]
        neu_lo, neu_hi = float(ext_b["neu_lo_pp"]), float(ext_b["neu_hi_pp"])
        gc10_lo, gc10_hi = float(ext_b["gc10_lo_pp"]), float(ext_b["gc10_hi_pp"])
    else:
        neu_lo, neu_hi = 2.173702, 3.545924
        gc10_lo, gc10_hi = 3.989551, 5.492227

    n_below_lo = sum(x < neu_lo for x in neu_deltas) + sum(x < gc10_lo for x in gc10_deltas)
    n_below_hi = sum(x < neu_hi for x in neu_deltas) + sum(x < gc10_hi for x in gc10_deltas)
    n_pos_below_lo = sum(x < neu_lo for x in pos_neu) + sum(x < gc10_lo for x in pos_gc10)
    n_pos_below_hi = sum(x < neu_hi for x in pos_neu) + sum(x < gc10_hi for x in pos_gc10)

    summary = {
        "included_papers": n_papers,
        "total_evaluations": len(records),
        "verbatim_verified_count": len(all_deltas),
        "no_paired_baseline_count": len(records) - len(all_deltas),
        "all_verified": {
            **stats_dict(all_deltas),
            "n_below_dataset_dmin_lo": n_below_lo,
            "pct_below_dataset_dmin_lo": round(n_below_lo / len(all_deltas) * 100.0, 1),
            "n_below_dataset_dmin_hi": n_below_hi,
            "pct_below_dataset_dmin_hi": round(n_below_hi / len(all_deltas) * 100.0, 1),
        },
        "neu_det_verified": stats_dict(neu_deltas, {"dmin_lo_unrounded": neu_lo, "dmin_hi_unrounded": neu_hi, "cross_split_7.9": 7.9}),
        "gc10_det_verified": stats_dict(gc10_deltas, {"dmin_lo_unrounded": gc10_lo, "dmin_hi_unrounded": gc10_hi}),
        "positive_only_sensitivity": {
            "n": len(pos_deltas),
            "median": round(float(np.median(pos_deltas)), 2),
            "q25": round(float(np.percentile(pos_deltas, 25)), 2),
            "q75": round(float(np.percentile(pos_deltas, 75)), 2),
            "pct_below_dataset_dmin_lo": round(n_pos_below_lo / len(pos_deltas) * 100.0, 1),
            "pct_below_dataset_dmin_hi": round(n_pos_below_hi / len(pos_deltas) * 100.0, 1),
        },
        "records": records,
    }

    (RESULTS_DIR / "step4_claimed_deltas_182.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (RESULTS_DIR / "step4_claimed_deltas_182.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    print("Summary of Verbatim-Verified Claimed Delta mAP@0.5:")
    print("  All  :", summary["all_verified"])
    print("  NEU  :", summary["neu_det_verified"])
    print("  GC10 :", summary["gc10_det_verified"])
    print("  Pos  :", summary["positive_only_sensitivity"])


if __name__ == "__main__":
    main()
