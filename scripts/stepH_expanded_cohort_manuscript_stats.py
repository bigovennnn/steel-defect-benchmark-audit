#!/usr/bin/env python3
"""Manuscript numbers for the external non-PMC validation cohort (expanded 300-paper sample).

Recomputes, from raw coding JSONs and the committed sampling/screening ledgers, every number that the
manuscript states about the expanded cohort, so that step5_verify_manuscript_numbers.py can check them.

Inputs (all committed):
  docs/外部检索包_20261111/扩充题录筛选台账_20261117.csv   merged title/abstract ledger (3,298 records)
  data_external/扩充抽样下载清单_20261117.csv               sampling frame with strata and ranks
  data_external/扩充抽样下载清单_已回填_300篇_20261121.csv  the 300 sampled records
  docs/coding_v1/out_expanded_300/*.json                    300 v1.4 codings (Gemini, verified as T020)
  docs/coding_v1/out_v2/*.json                              main PMC corpus (130 papers / 181 evaluations)
  results/step4_claimed_deltas_expanded_300.json            text/PDF-verified claimed gains (stepH_rollup)
  results/step3_reviewer_sensitivity_stats.json             pooled Delta_min (2.75 / 4.64 pp)
  data_external/coding_progress_300_20261122.json           model provenance and Pass-2 counts

Output:
  results/stepH_expanded_cohort_manuscript_stats.json

Main-cohort F08 state (T021 hook)
  "t021" (current, since the user approved the verified T021 sync on 2026-11-22) reads out_v2 from disk;
  "frozen" reproduces the pre-harmonisation main-cohort values from commit FROZEN_COMMIT.

Inference
  51 papers in each cohort contribute two evaluations, so group comparisons use two-sided permutation tests
  with whole papers as exchangeable blocks (20,000 permutations, seed 20261122) and BH adjustment across
  the 17 items; the stratum comparison uses Kruskal-Wallis on paper-level means. Evaluation-level Fisher/MWU
  values are kept in the output for reference only.

    python scripts/stepH_expanded_cohort_manuscript_stats.py
    python scripts/stepH_expanded_cohort_manuscript_stats.py --pmc-f08 t021
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

P2 = Path(__file__).resolve().parents[1]
LEDGER = P2 / "docs" / "外部检索包_20261111" / "扩充题录筛选台账_20261117.csv"
FRAME = P2 / "data_external" / "扩充抽样下载清单_20261117.csv"
SAMPLE = P2 / "data_external" / "扩充抽样下载清单_已回填_300篇_20261121.csv"
EXP_DIR = P2 / "docs" / "coding_v1" / "out_expanded_300"
PMC_DIR = P2 / "docs" / "coding_v1" / "out_v2"
DELTAS = P2 / "results" / "step4_claimed_deltas_expanded_300.json"
SENS = P2 / "results" / "step3_reviewer_sensitivity_stats.json"
PROGRESS = P2 / "data_external" / "coding_progress_300_20261122.json"
OUT = P2 / "results" / "stepH_expanded_cohort_manuscript_stats.json"

PMC_F08_STATE = "t021"  # T021 verified (GPT, 014d4cb) and approved by the user on 2026-11-22
# "frozen" reads the main-cohort codings exactly as they were before the F08 harmonisation (the commit
# before 230405b), which is the state the manuscript's main tables report; "t021" reads out_v2 from disk.
FROZEN_COMMIT = "fb3de38"

FIELDS = [f"F{i:02d}" for i in range(1, 18)]
CONFERENCE_DOCTYPES = {"Conference paper", "IEEE Conferences", "IET Conferences"}
JOURNAL_DOCTYPES = {"Article", "IEEE Journals", "JOUR"}
SUBSCRIPTION = "订阅_需校园网"
OPEN_ACCESS = "开放获取_在家可下"
OUTLIER_ID = "X0895"


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def pct(k: int, n: int) -> float:
    return round(100 * k / n, 1) if n else 0.0


def quantile(v: list[float], q: float) -> float:
    s = sorted(v)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def describe(v: list[float]) -> dict:
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return {"n": n, "mean": round(m, 2), "sd": round(sd, 2), "median": round(quantile(v, 0.5), 2),
            "q25": round(quantile(v, 0.25), 2), "q75": round(quantile(v, 0.75), 2),
            "min": round(min(v), 2), "max": round(max(v), 2)}


def bh(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * n / rank)
        q[i] = prev
    return q


def f14_cannot_rule_out(f: dict) -> bool | None:
    """Main-text definition: ambiguous, not reported, mixed or copied among applicable evaluations."""
    st = f.get("status")
    if st == "not_applicable":
        return None
    v = str(f.get("value") or "").lower()
    return st != "reported" or not v.startswith("rerun")


def _pmc_docs(state: str) -> list[tuple[str, dict]]:
    if state == "t021":
        return [(fp.stem, json.loads(fp.read_text(encoding="utf-8"))) for fp in sorted(PMC_DIR.glob("*.json"))]
    rel = "docs/coding_v1/out_v2/"  # paths relative to P2 (git resolves them against cwd)
    names = subprocess.run(["git", "ls-tree", "--name-only", FROZEN_COMMIT, "--", rel],
                           cwd=P2, capture_output=True, check=True, encoding="utf-8").stdout.split()
    docs = []
    for n in sorted(x for x in names if x.endswith(".json")):
        blob = subprocess.run(["git", "show", f"{FROZEN_COMMIT}:./{n}"], cwd=P2, capture_output=True,
                              check=True).stdout.decode("utf-8")
        docs.append((Path(n).stem, json.loads(blob)))
    assert docs, "no frozen out_v2 codings found"
    return docs


def load_evals(dirn: Path | None, pmc_state: str | None = None) -> list[dict]:
    docs = _pmc_docs(pmc_state) if pmc_state else [(fp.stem, json.loads(fp.read_text(encoding="utf-8")))
                                                    for fp in sorted(dirn.glob("*.json"))]
    out = []
    for pid, d in docs:
        if d.get("eligibility") != "include":
            continue
        for ds in d.get("datasets", []):
            status = {fc: ds["fields"].get(fc, {}).get("status") for fc in FIELDS}
            out.append({"id": d.get("id", pid), "dataset": ds["dataset"], "status": status,
                        "score": sum(1 for fc in FIELDS if status[fc] == "reported"),
                        "f14_cannot_rule_out": f14_cannot_rule_out(ds["fields"].get("F14", {}))})
    return out


def group_summary(evals: list[dict]) -> dict:
    n = len(evals)
    f14 = [e["f14_cannot_rule_out"] for e in evals if e["f14_cannot_rule_out"] is not None]
    return {
        "n_evaluations": n,
        "n_papers": len({e["id"] for e in evals}),
        "compliance": describe([e["score"] for e in evals]),
        "fields": {fc: {"reported": (k := sum(e["status"][fc] == "reported" for e in evals)),
                        "pct": pct(k, n), "wilson95": wilson(k, n)} for fc in FIELDS},
        "f14_cannot_rule_out": {"k": sum(f14), "n": len(f14), "pct": pct(sum(f14), len(f14))},
    }


def mwu(a: list[dict], b: list[dict]) -> float:
    """Evaluation-level MWU (treats evaluations as independent; kept for reference only)."""
    return round(float(stats.mannwhitneyu([e["score"] for e in a], [e["score"] for e in b],
                                          alternative="two-sided").pvalue), 4)


PERM_N = 20000
PERM_SEED = 20261122


def paper_matrix(evals: list[dict]) -> np.ndarray:
    """One row per paper: [n_evaluations, sum of scores, reported count for F01..F17]."""
    rows = {}
    for e in evals:
        r = rows.setdefault(e["id"], np.zeros(2 + len(FIELDS)))
        r[0] += 1
        r[1] += e["score"]
        for j, fc in enumerate(FIELDS):
            r[2 + j] += e["status"][fc] == "reported"
    return np.array(list(rows.values()))


def block_permutation(a: list[dict], b: list[dict], n_perm: int = PERM_N, seed: int = PERM_SEED) -> dict:
    """Two-sided permutation tests with papers as exchangeable blocks.

    Group labels are permuted across papers (keeping all evaluations of a paper together and the number of
    papers per group fixed); the statistics are evaluation-level differences (mean items reported, and the
    share of evaluations reporting each field), so the observed values match the descriptive percentages.
    """
    ma, mb = paper_matrix(a), paper_matrix(b)
    m = np.vstack([ma, mb])
    na = len(ma)
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_perm, len(m)))
    for i in range(n_perm):
        masks[i, rng.permutation(len(m))[:na]] = 1.0
    tot = m.sum(axis=0)
    sa = masks @ m
    sb = tot - sa
    diff = sa[:, 1:] / sa[:, [0]] - sb[:, 1:] / sb[:, [0]]
    obs = ma.sum(axis=0)[1:] / ma[:, 0].sum() - mb.sum(axis=0)[1:] / mb[:, 0].sum()
    p = (1 + (np.abs(diff) >= np.abs(obs) - 1e-12).sum(axis=0)) / (n_perm + 1)
    return {"n_papers": [int(na), int(len(mb))], "score_p": float(p[0]),
            "field_p": {fc: float(p[1 + j]) for j, fc in enumerate(FIELDS)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmc-f08", choices=["frozen", "t021"], default=PMC_F08_STATE)
    args = ap.parse_args()

    # ---- identification and title/abstract screening ------------------------------------------
    ledger = list(csv.DictReader(LEDGER.open(encoding="utf-8-sig")))
    decisions = Counter(r["decision"] for r in ledger)
    sources = Counter()
    for r in ledger:
        for s in r["sources"].split(";"):
            sources[s.strip()] += 1
    frame_all = list(csv.DictReader(FRAME.open(encoding="utf-8-sig")))
    frame_sizes = {}
    for r in frame_all:
        frame_sizes[r["stratum"]] = int(r["stratum_size"])
    sample = {r["id"]: r for r in csv.DictReader(SAMPLE.open(encoding="utf-8-sig"))}
    by_stratum = Counter(r["stratum"] for r in sample.values())
    strata = {k: {"frame": frame_sizes[k], "sampled": by_stratum[k],
                  "fraction_pct": round(100 * by_stratum[k] / frame_sizes[k], 2)} for k in sorted(frame_sizes)}
    led_by_doi = {r["doi"].lower(): r for r in ledger if r["doi"]}
    led_by_title = {r["title"].strip().lower(): r for r in ledger}

    # ---- full-text eligibility ------------------------------------------------------------------
    papers = {fp.stem: json.loads(fp.read_text(encoding="utf-8")) for fp in sorted(EXP_DIR.glob("*.json"))}
    assert set(papers) == set(sample), "coding files do not match the 300 sampled records"
    elig = Counter(p["eligibility"] for p in papers.values())
    exc = Counter(p["exclusion_code"] for p in papers.values() if p["eligibility"] != "include")
    inc_ids = sorted(k for k, p in papers.items() if p["eligibility"] == "include")

    def venue(pid: str) -> str:
        doi = sample[pid]["doi_url"].lower().replace("https://doi.org/", "")
        rec = led_by_doi.get(doi) if doi else led_by_title[sample[pid]["title"].strip().lower()]
        dt = rec["doctype"]
        if dt in CONFERENCE_DOCTYPES:
            return "conference"
        if dt in JOURNAL_DOCTYPES:
            return "journal"
        raise ValueError(f"unmapped doctype {dt!r} for {pid}")

    access = {pid: ("subscription" if sample[pid]["access_guess"] == SUBSCRIPTION else
                    "open_access" if sample[pid]["access_guess"] == OPEN_ACCESS else "unknown") for pid in sample}
    venues = {pid: venue(pid) for pid in sample}

    exp = load_evals(EXP_DIR)
    pmc = load_evals(None, args.pmc_f08)
    for e in exp:
        e["access"] = access[e["id"]]
        e["venue"] = venues[e["id"]]
        e["stratum"] = sample[e["id"]]["stratum"]
    groups = {
        "pmc_main": pmc,
        "expanded_all": exp,
        "subscription": [e for e in exp if e["access"] == "subscription"],
        "open_access_non_pmc": [e for e in exp if e["access"] == "open_access"],
        "journal": [e for e in exp if e["venue"] == "journal"],
        "conference": [e for e in exp if e["venue"] == "conference"],
    }
    summaries = {k: group_summary(v) for k, v in groups.items()}

    # per-field Fisher tests, expanded vs main PMC cohort, BH-adjusted
    pv = []
    for fc in FIELDS:
        k1, n1 = summaries["pmc_main"]["fields"][fc]["reported"], len(pmc)
        k2, n2 = summaries["expanded_all"]["fields"][fc]["reported"], len(exp)
        pv.append(float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]))
    qv = bh(pv)
    # Primary inference: papers as blocks (51 papers in each cohort contribute two evaluations).
    perm_main = block_permutation(exp, pmc)
    pq = bh([perm_main["field_p"][fc] for fc in FIELDS])
    field_tests = {fc: {"fisher_p_eval_level": round(p, 4), "bh_q_eval_level": round(q, 4),
                        "perm_p": round(perm_main["field_p"][fc], 4), "perm_bh_q": round(q2, 4)}
                   for fc, p, q, q2 in zip(FIELDS, pv, qv, pq)}
    perm_access = block_permutation(groups["subscription"], groups["open_access_non_pmc"])
    perm_venue = block_permutation(groups["journal"], groups["conference"])

    strata_scores = {}
    for e in exp:
        strata_scores.setdefault(e["stratum"], []).append(e["score"])
    # paper-level means for the stratum comparison (one value per paper, so papers are the units)
    paper_strata = {}
    for e in exp:
        paper_strata.setdefault(e["stratum"], {}).setdefault(e["id"], []).append(e["score"])
    kw = stats.kruskal(*[[sum(v) / len(v) for v in paper_strata[k].values()] for k in sorted(paper_strata)])
    papers_multi = {"pmc_main": sum(1 for c in Counter(e["id"] for e in pmc).values() if c > 1),
                    "expanded_all": sum(1 for c in Counter(e["id"] for e in exp).values() if c > 1)}
    tests = {
        "inference": f"two-sided permutation tests with papers as blocks, {PERM_N} permutations, seed {PERM_SEED}",
        "papers_with_multiple_evaluations": papers_multi,
        "expanded_vs_pmc_perm_p": round(perm_main["score_p"], 4),
        "subscription_vs_open_access_perm_p": round(perm_access["score_p"], 4),
        "journal_vs_conference_perm_p": round(perm_venue["score_p"], 4),
        "expanded_vs_pmc_mwu_p_eval_level": mwu(exp, pmc),
        "subscription_vs_open_access_mwu_p_eval_level": mwu(groups["subscription"], groups["open_access_non_pmc"]),
        "journal_vs_conference_mwu_p_eval_level": mwu(groups["journal"], groups["conference"]),
        "strata_kruskal_paper_level_H": round(float(kw.statistic), 2),
        "strata_kruskal_paper_level_p": round(float(kw.pvalue), 4),
        "strata_compliance_mean": {k: round(sum(v) / len(v), 2) for k, v in sorted(strata_scores.items())},
        "strata_n_evaluations": {k: len(v) for k, v in sorted(strata_scores.items())},
    }

    # ---- claimed gains ---------------------------------------------------------------------------
    sens = json.loads(SENS.read_text(encoding="utf-8"))["m4_pooled_variance"]
    dmin = {ds: float(sens[ds]["five_detectors_df45"]["delta_min_pp"]) for ds in ("NEU-DET", "GC10-DET")}
    drec = json.loads(DELTAS.read_text(encoding="utf-8"))
    paired = [r for r in drec["records"] if r.get("claimed_delta_map50_pp") is not None]
    no_pair = len(exp) - len(paired)

    def below(recs):
        k = sum(r["claimed_delta_map50_pp"] < dmin[r["dataset"]] for r in recs)
        return {"k": k, "n": len(recs), "pct": pct(k, len(recs)), "wilson95": wilson(k, len(recs))}

    deltas = {
        "n_paired": len(paired), "n_without_paired_baseline": no_pair,
        "n_text_verified": sum(not r.get("from_image_table") for r in paired),
        "n_image_table": sum(bool(r.get("from_image_table")) for r in paired),
        "all": describe([r["claimed_delta_map50_pp"] for r in paired]),
        "below_pooled_dmin": below(paired),
        "by_dataset": {ds: {"summary": describe([r["claimed_delta_map50_pp"] for r in paired if r["dataset"] == ds]),
                            "below_pooled_dmin": below([r for r in paired if r["dataset"] == ds])}
                       for ds in ("NEU-DET", "GC10-DET")},
        "without_outlier": {"excluded": OUTLIER_ID,
                            "below_pooled_dmin": below([r for r in paired if r["id"] != OUTLIER_ID]),
                            "median": describe([r["claimed_delta_map50_pp"] for r in paired
                                                if r["id"] != OUTLIER_ID])["median"]},
        "outlier_record": [{k: r[k] for k in ("id", "dataset", "proposed_map50", "baseline_map50",
                                              "claimed_delta_map50_pp")} for r in paired if r["id"] == OUTLIER_ID],
        "pooled_dmin_pp": dmin,
    }
    deltas["by_subgroup"] = {
        "subscription": below([r for r in paired if access[r["id"]] == "subscription"]),
        "open_access_non_pmc": below([r for r in paired if access[r["id"]] == "open_access"]),
        "journal": below([r for r in paired if venues[r["id"]] == "journal"]),
        "conference": below([r for r in paired if venues[r["id"]] == "conference"]),
    }
    for k in deltas["by_subgroup"]:
        sub = [r["claimed_delta_map50_pp"] for r in paired
               if (access[r["id"]] if k in ("subscription", "open_access_non_pmc") else venues[r["id"]])
               == {"subscription": "subscription", "open_access_non_pmc": "open_access"}.get(k, k)]
        deltas["by_subgroup"][k]["median"] = describe(sub)["median"]
    neu = [r["claimed_delta_map50_pp"] for r in paired if r["dataset"] == "NEU-DET"]
    k79 = sum(x < 7.9 for x in neu)
    deltas["neu_below_cross_split_7.9"] = {"k": k79, "n": len(neu), "pct": pct(k79, len(neu))}

    # ---- coding provenance -------------------------------------------------------------------------
    tiers = Counter()
    tier_incl = Counter()
    for pid, p in papers.items():
        notes = p.get("coder_notes", "")
        t = "flash" if "tier=flash" in notes.replace(" ", "") else "other"
        tiers[t] += 1
        if p["eligibility"] == "include":
            tier_incl[t] += 1
    prog = json.loads(PROGRESS.read_text(encoding="utf-8"))
    n_quotes = sum(1 for pid in inc_ids for ds in papers[pid]["datasets"] for fc in FIELDS
                   if ds["fields"].get(fc, {}).get("status") in ("reported", "ambiguous")
                   and (ds["fields"][fc].get("evidence") or "").strip())
    img_papers = {pid for pid in inc_ids for ds in papers[pid]["datasets"]
                  if (ds.get("main_result") or {}).get("from_image_table")
                  or any(ds["fields"].get(fc, {}).get("from_image_table") for fc in FIELDS)}

    report = {
        "pmc_f08_state": args.pmc_f08,
        "identification": {"merged_records": len(ledger), "by_source": dict(sources),
                           "title_abstract_decisions": dict(decisions),
                           "frame_size": decisions["include_ft"] + decisions["unclear_ft"]},
        "strata": strata,
        "sample_size": len(sample),
        "access_sampled": dict(Counter(access.values())),
        "access_included": dict(Counter(access[p] for p in inc_ids)),
        "venue_sampled": dict(Counter(venues.values())),
        "venue_included": dict(Counter(venues[p] for p in inc_ids)),
        "full_text": {"eligibility": dict(elig), "exclusions": dict(exc),
                      "retrieved": len(sample) - exc.get("E5", 0),
                      "evaluations": dict(Counter(e["dataset"] for e in exp)),
                      "field_quotations": n_quotes, "image_table_papers": len(img_papers)},
        "groups": summaries,
        "field_tests_vs_pmc": field_tests,
        "tests": tests,
        "claimed_deltas": deltas,
        "provenance": {"flash_tier_papers": tiers["flash"], "flash_tier_included": tier_incl["flash"],
                       "model_stages": prog["model_provenance"]["stages"],
                       "pass2": prog["pass2_recall_audit"]},
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    s = summaries
    print(f"PMC F08 state: {args.pmc_f08}")
    print("frame", report["identification"]["frame_size"], "strata", strata)
    print("full text", report["full_text"])
    for k in s:
        print(f"{k:22s} n={s[k]['n_evaluations']:3d} papers={s[k]['n_papers']:3d} "
              f"score={s[k]['compliance']['mean']:.2f}±{s[k]['compliance']['sd']:.2f}")
    print("tests", tests)
    print("deltas", {k: deltas[k] for k in ("n_paired", "n_without_paired_baseline", "below_pooled_dmin")})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
