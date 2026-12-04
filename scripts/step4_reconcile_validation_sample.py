#!/usr/bin/env python3
"""Reconcile the reduced human validation sample against the model-coded audit.

Inputs (all inside docs/coding_v1/human_validation_sample/ unless overridden):
  validation_bundle_coder1.json, validation_bundle_coder2.json
      exported by validation_workbench.html (one per human coder)
  answer_key_llm.json, sample_manifest.json
      written by step4_build_validation_sample.py
  adjudication.csv (optional)
      item_id,field,final  -- third-person or joint resolution of human disagreements

Outputs:
  results/step4_validation_sample_report.json
  docs/coding_v1/human_validation_sample/disagreements_for_adjudication.csv

What is computed (no number is entered into the manuscript by this script):
  1. Human-human reliability per field: observed agreement, Cohen kappa, Gwet AC1.
  2. Human consensus versus model label per field (same three statistics), on the
     items where the two humans agree or an adjudicated label exists.
  3. Random part (design-based): share of model "not reported" labels that the
     human consensus calls "reported" (miss rate), with Wilson and
     Clopper-Pearson intervals; human versus model prevalence.
  4. Census part: every model "reported"/"ambiguous" label on F03, F04, F12, F13
     checked by humans (confirmation rate).
  5. Corrected population count for the rare fields: confirmed positives from the
     census plus misses projected from the random part.
  6. F08 / F14 category values, claimed-gain extraction verdicts.
  7. Title/abstract screening: false-exclusion rate among sampled exclusions and
     recovery of the included controls.

Usage:
  python scripts/step4_reconcile_validation_sample.py
  python scripts/step4_reconcile_validation_sample.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT_DIR / "docs" / "coding_v1" / "human_validation_sample"
OUT_JSON = ROOT_DIR / "results" / "step4_validation_sample_report.json"

FIELDS = ["F03", "F04", "F07", "F08", "F12", "F13", "F14"]
RARE_FIELDS = ["F03", "F04", "F12", "F13"]
CATS = ["reported", "ambiguous", "not_reported_in_paper"]
VALUE_CATS = {
    "F08": ["separate", "same_set", "unclear"],
    "F14": ["rerun", "copied", "mixed", "unclear"],
}
INCLUDE_LIKE = {"include_ft", "unclear_ft"}  # records that would have gone to full text
Z95 = 1.959963984540054


# ----------------------------------------------------------------------------
# Statistics (pure Python, no third-party dependency)
# ----------------------------------------------------------------------------
def agreement_stats(pairs: list[tuple[str, str]], cats: list[str]) -> dict:
    """Observed agreement, Cohen kappa and Gwet AC1 for two raters."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "po": None, "kappa": None, "ac1": None}
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe_k = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    kappa = None if abs(1 - pe_k) < 1e-12 else (po - pe_k) / (1 - pe_k)
    q = len(cats)
    pi = [(ca[c] + cb[c]) / (2 * n) for c in cats]
    pe_g = sum(p * (1 - p) for p in pi) / (q - 1) if q > 1 else 0.0
    ac1 = None if abs(1 - pe_g) < 1e-12 else (po - pe_g) / (1 - pe_g)
    return {"n": n, "po": round(po, 4),
            "kappa": None if kappa is None else round(kappa, 4),
            "ac1": None if ac1 is None else round(ac1, 4)}


def wilson(x: int, n: int, z: float = Z95) -> list[float] | None:
    if n == 0:
        return None
    p = x / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def _binom_cdf(x: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, x + 1))


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """Exact two-sided interval by bisection on the binomial CDF."""
    if n == 0:
        return None

    def solve(target_fn) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if target_fn(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if x == 0 else solve(lambda p: 1 - _binom_cdf(x - 1, n, p) < alpha / 2)
    upper = 1.0 if x == n else solve(lambda p: _binom_cdf(x, n, p) > alpha / 2)
    return [round(lower, 4), round(upper, 4)]


def prop(x: int, n: int) -> dict:
    return {"x": x, "n": n, "p": None if n == 0 else round(x / n, 4),
            "wilson95": wilson(x, n), "exact95": clopper_pearson(x, n)}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def norm_value(field: str, raw: str) -> str:
    """Map a free-text model value onto the workbench categories."""
    t = (raw or "").strip().lower()
    if field == "F08":
        if t.startswith("separate"):
            return "separate"
        if t.startswith("same_set") or t.startswith("same set"):
            return "same_set"
        return "unclear"
    if field == "F14":
        if t.startswith("rerun"):
            return "rerun"
        if t.startswith("copied"):
            return "copied"
        if t.startswith("mixed"):
            return "mixed"
        return "unclear"
    return t


def load_bundle(path: Path, package_id: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("package_id") != package_id:
        raise SystemExit(f"[FAIL] {path.name}: package_id {data.get('package_id')} != {package_id}. "
                         "The bundle was produced from a different sample; do not mix packages.")
    state = data.get("state") or {}
    return {"coder": data.get("coder"), "evals": state.get("evals") or {}, "screen": state.get("screen") or {},
            "page_version": data.get("page_version"), "tool": data.get("tool")}


def load_adjudication(path: Path) -> dict:
    out: dict[tuple[str, str], str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            final = (row.get("final") or "").strip()
            if final:
                out[(row["item_id"].strip(), row["field"].strip())] = final
    return out


# ----------------------------------------------------------------------------
# Reconciliation
# ----------------------------------------------------------------------------
def _reconcile_subset(
    items: list[dict],
    screen_rows: list[dict],
    c1: dict,
    c2: dict,
    human: dict,
    manifest_sub_pop: dict | None = None,
    pop_evals: int | None = None,
    pop_pos_map: dict | None = None,
) -> dict:
    """Compute reconciliation stats for either the full package or a single corpus slice."""
    fields_out = {}
    for f in FIELDS:
        hh = []
        hl_all, hl_rand = [], []
        miss_x = miss_n = 0
        conf_x = conf_n = 0
        strict_x = 0
        hum_rep = llm_rep = n_rand = unresolved = 0
        for it in items:
            h = human.get((it["id"], f))
            if h is None:
                continue
            hh.append((h["c1"], h["c2"]))
            if h["final"] is None:
                unresolved += 1
                continue
            llm = it["llm"][f]["status"]
            if llm not in CATS:
                continue
            hl_all.append((h["final"], llm))
            if it["in_random"]:
                hl_rand.append((h["final"], llm))
                n_rand += 1
                hum_rep += h["final"] == "reported"
                llm_rep += llm == "reported"
                if llm == "not_reported_in_paper":
                    miss_n += 1
                    miss_x += h["final"] == "reported"
            if f in RARE_FIELDS and llm in ("reported", "ambiguous"):
                conf_n += 1
                conf_x += h["final"] == llm
                strict_x += h["final"] == "reported"
        entry = {
            "human_human": agreement_stats(hh, CATS),
            "human_disagreements": sum(1 for a, b in hh if a != b),
            "unresolved_disagreements": unresolved,
            "consensus_vs_model_all": agreement_stats(hl_all, CATS),
            "consensus_vs_model_random": agreement_stats(hl_rand, CATS),
            "random_part": {
                "n": n_rand,
                "human_reported": prop(hum_rep, n_rand),
                "model_reported": prop(llm_rep, n_rand),
                "model_not_reported_but_human_reported": prop(miss_x, miss_n),
            },
        }
        if f in RARE_FIELDS:
            entry["census_part"] = {
                "model_positive_checked": conf_n,
                "human_same_label": prop(conf_x, conf_n),
                "human_reported": prop(strict_x, conf_n),
            }
            pop_pos = (pop_pos_map or {}).get(f)
            if pop_evals and pop_pos is not None and miss_n:
                n_neg_pop = pop_evals - pop_pos
                up = clopper_pearson(miss_x, miss_n)[1]
                entry["corrected_population_reported"] = {
                    "confirmed_in_census": strict_x,
                    "projected_misses_point": round(n_neg_pop * miss_x / miss_n, 1),
                    "projected_misses_upper95": round(n_neg_pop * up, 1),
                    "note": "census positives are checked exhaustively; misses are projected from the random part",
                }
        fields_out[f] = entry

    values_out = {}
    for f, cats in VALUE_CATS.items():
        hh, hl = [], []
        for it in items:
            e1, e2 = c1["evals"].get(it["id"], {}), c2["evals"].get(it["id"], {})
            a, b = e1.get(f + "_value"), e2.get(f + "_value")
            if a in cats and b in cats:
                hh.append((a, b))
                if a == b:
                    hl.append((a, norm_value(f, it["llm"][f]["value"])))
        values_out[f] = {
            "human_human": agreement_stats(hh, cats),
            "consensus_vs_model": agreement_stats(hl, cats),
            "consensus_counts": dict(Counter(a for a, _ in hl)),
            "model_counts_same_items": dict(Counter(b for _, b in hl)),
        }

    verdicts = {"coder1": Counter(), "coder2": Counter()}
    both_correct = both_n = any_wrong = 0
    for it in items:
        a = c1["evals"].get(it["id"], {}).get("delta_verdict")
        b = c2["evals"].get(it["id"], {}).get("delta_verdict")
        if a:
            verdicts["coder1"][a] += 1
        if b:
            verdicts["coder2"][b] += 1
        if a and b:
            both_n += 1
            both_correct += a == "correct" and b == "correct"
            any_wrong += a in ("wrong_baseline", "wrong_number") or b in ("wrong_baseline", "wrong_number")

    sx = sn = cx = cn = 0
    hh_s = []
    flagged = []
    for s in screen_rows:
        a = c1["screen"].get(s["id"], {}).get("decision")
        b = c2["screen"].get(s["id"], {}).get("decision")
        if not a or not b:
            continue
        ba, bb = a in INCLUDE_LIKE, b in INCLUDE_LIKE
        hh_s.append(("in" if ba else "out", "in" if bb else "out"))
        if s["is_control"]:
            cn += 1
            cx += ba and bb
        else:
            sn += 1
            if ba or bb:
                flagged.append({"id": s["id"], "key": s["key"], "coder1": a, "coder2": b, "model_code": s["llm_code"]})
            sx += ba and bb

    res = {
        "n_items": len(items),
        "n_random": sum(1 for it in items if it.get("in_random")),
        "n_census": sum(1 for it in items if it.get("in_census")),
        "fields": fields_out,
        "values": values_out,
        "delta_extraction": {
            "verdicts": {k: dict(v) for k, v in verdicts.items()},
            "both_coders_say_correct": prop(both_correct, both_n),
            "either_coder_flags_error": prop(any_wrong, both_n),
        },
        "screening": {
            "human_human_binary": agreement_stats(hh_s, ["in", "out"]),
            "excluded_sample_both_humans_would_send_to_full_text": prop(sx, sn),
            "excluded_sample_flagged_by_either_human": flagged,
            "controls_both_humans_would_send_to_full_text": prop(cx, cn),
        },
    }
    if manifest_sub_pop:
        res["population"] = manifest_sub_pop
    return res


def reconcile(pkg_dir: Path, bundle1: Path, bundle2: Path, out_json: Path) -> dict:
    manifest = json.loads((pkg_dir / "sample_manifest.json").read_text(encoding="utf-8"))
    key = json.loads((pkg_dir / "answer_key_llm.json").read_text(encoding="utf-8"))
    pid = manifest["package_id"]
    if key.get("package_id") != pid:
        raise SystemExit("[FAIL] answer key and manifest come from different packages.")
    c1, c2 = load_bundle(bundle1, pid), load_bundle(bundle2, pid)
    if c1["coder"] == c2["coder"]:
        raise SystemExit(f"[FAIL] both bundles are labelled {c1['coder']}; need one per coder.")
    # Both coders must have used the same page (portable workbench stamps page_version; T022 return).
    if c1["page_version"] != c2["page_version"]:
        raise SystemExit(f"[FAIL] the two bundles come from different page versions "
                         f"({c1['tool'] or 'workbench'} {c1['page_version']} vs {c2['tool'] or 'workbench'} {c2['page_version']}); "
                         "both coders must use the same HTML file.")
    adjud = load_adjudication(pkg_dir / "adjudication.csv")

    items = key["items"]
    n_pop = manifest["population_evaluations"]
    report: dict = {
        "package_id": pid, "corpus_mode": manifest.get("corpus_mode", "pmc"),
        "seed": manifest["seed"], "population_evaluations": n_pop,
        "n_items": len(items), "n_random": manifest["n_random"], "n_census": manifest["n_census"],
        "adjudicated_cells": len(adjud), "fields": {}, "incomplete": [],
        "page_version": c1["page_version"],
        # Screening records without any abstract: how each coder recorded the basis (title_only / evidence_pending).
        "screening_basis": {sid: {"coder1": c1["screen"].get(sid, {}).get("basis"), "coder2": c2["screen"].get(sid, {}).get("basis")}
                            for sid in sorted(set(c1["screen"]) | set(c2["screen"]))
                            if c1["screen"].get(sid, {}).get("basis") or c2["screen"].get(sid, {}).get("basis")},
        "frozen_key_notes": (
            [
                {
                    "item_id": "V070",
                    "key": "045_PMC9783860|NEU-DET",
                    "field": "F08",
                    "frozen_key_label": {"status": "reported", "value": "same_set"},
                    "harmonized_t021_label": {"status": "ambiguous", "value": "ambiguous"},
                    "impact_on_consensus_metrics": "none (coder1=not_reported_in_paper, coder2=ambiguous; no human consensus)",
                }
            ]
            if pid == "83fcf8ae323d"
            else []
        ),
    }
    disagreements: list[dict] = []

    human: dict[tuple[str, str], dict] = {}
    for it in items:
        iid = it["id"]
        e1, e2 = c1["evals"].get(iid, {}), c2["evals"].get(iid, {})
        for f in FIELDS:
            a, b = e1.get(f), e2.get(f)
            if a not in CATS or b not in CATS:
                report["incomplete"].append({"item": iid, "field": f, "coder1": a, "coder2": b})
                continue
            final = a if a == b else adjud.get((iid, f))
            human[(iid, f)] = {"c1": a, "c2": b, "final": final}
            if a != b:
                disagreements.append({"item_id": iid, "key": it["key"], "field": f, "coder1": a, "coder2": b,
                                      "coder1_loc": e1.get(f + "_loc", ""), "coder2_loc": e2.get(f + "_loc", ""),
                                      "final": adjud.get((iid, f), "")})

    for s in key["screening"]:
        a = c1["screen"].get(s["id"], {}).get("decision")
        b = c2["screen"].get(s["id"], {}).get("decision")
        if not a or not b:
            report["incomplete"].append({"item": s["id"], "field": "screening", "coder1": a, "coder2": b})

    overall = _reconcile_subset(
        items, key["screening"], c1, c2, human,
        pop_evals=n_pop,
        pop_pos_map=manifest.get("population_model_positive", {}),
    )
    report["fields"] = overall["fields"]
    report["values"] = overall["values"]
    report["delta_extraction"] = overall["delta_extraction"]
    report["screening"] = {
        "population_excluded": manifest["screening_population_excluded"],
        **overall["screening"],
        "note": "flagged records must be opened in full text before any is counted as a false exclusion",
    }

    corpora = sorted({it.get("corpus") for it in items if it.get("corpus")})
    if corpora:
        pop_by_c = manifest.get("population_by_corpus", {})
        pos_by_c = manifest.get("population_model_positive_by_corpus", {})
        report["by_corpus"] = {}
        for corp in corpora:
            c_items = [it for it in items if it.get("corpus") == corp]
            c_screen = [s for s in key["screening"] if s.get("corpus") == corp]
            c_pop = pop_by_c.get(corp, {})
            report["by_corpus"][corp] = _reconcile_subset(
                c_items, c_screen, c1, c2, human,
                manifest_sub_pop=c_pop,
                pop_evals=c_pop.get("evaluations"),
                pop_pos_map=pos_by_c.get(corp, {}),
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    dis_path = pkg_dir / "disagreements_for_adjudication.csv"
    with dis_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "key", "field", "coder1", "coder2", "coder1_loc", "coder2_loc", "final"])
        w.writeheader()
        w.writerows(disagreements)
    return report


def print_summary(rep: dict) -> None:
    print(f"Package {rep['package_id']}: {rep['n_items']} evaluations "
          f"(random {rep['n_random']}, census {rep['n_census']}), {rep['adjudicated_cells']} adjudicated cells")
    if rep["incomplete"]:
        print(f"[WARN] {len(rep['incomplete'])} cells are not filled by both coders; they are left out.")
    print(f"{'field':5} {'H-H n':>5} {'Po':>6} {'kappa':>6} {'AC1':>6} | {'C-M n':>5} {'Po':>6} {'kappa':>6} {'AC1':>6} | miss (random)")
    fmt = lambda v: "   n/a" if v is None else f"{v:6.3f}"
    for f, e in rep["fields"].items():
        hh, cm = e["human_human"], e["consensus_vs_model_all"]
        m = e["random_part"]["model_not_reported_but_human_reported"]
        print(f"{f:5} {hh['n']:5d} {fmt(hh['po'])} {fmt(hh['kappa'])} {fmt(hh['ac1'])} | "
              f"{cm['n']:5d} {fmt(cm['po'])} {fmt(cm['kappa'])} {fmt(cm['ac1'])} | {m['x']}/{m['n']} exact95={m['exact95']}")
    s = rep["screening"]
    fe = s["excluded_sample_both_humans_would_send_to_full_text"]
    ct = s["controls_both_humans_would_send_to_full_text"]
    print(f"Screening: exclusions both humans would send to full text {fe['x']}/{fe['n']} exact95={fe['exact95']}; "
          f"controls recovered {ct['x']}/{ct['n']}")
    d = rep["delta_extraction"]["both_coders_say_correct"]
    print(f"Claimed-gain extraction: both coders say correct {d['x']}/{d['n']}")


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------
def self_test() -> int:
    ok = True

    def check(name: str, cond: bool) -> None:
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    pairs = [("a", "a")] * 20 + [("a", "b")] * 5 + [("b", "a")] * 10 + [("b", "b")] * 15
    st = agreement_stats(pairs, ["a", "b"])
    check("kappa hand example = 0.40", abs(st["kappa"] - 0.4) < 1e-4 and abs(st["po"] - 0.7) < 1e-9)
    check("AC1 hand example = 0.4059", abs(st["ac1"] - 0.4059) < 1e-4)
    allneg = agreement_stats([("n", "n")] * 30, ["y", "n"])
    check("all-negative item: kappa undefined, AC1 = 1", allneg["kappa"] is None and allneg["ac1"] == 1.0)
    check("Wilson 0/50 upper = 0.0713", abs(wilson(0, 50)[1] - 0.0713) < 2e-4)
    check("Clopper-Pearson 0/50 upper = 0.0711", abs(clopper_pearson(0, 50)[1] - 0.0711) < 2e-4)
    cp = clopper_pearson(5, 20)
    check("Clopper-Pearson 5/20 = [0.0866, 0.4910]", abs(cp[0] - 0.0866) < 3e-4 and abs(cp[1] - 0.4910) < 3e-4)
    check("value normaliser", norm_value("F14", "rerun (all Table 8)") == "rerun"
          and norm_value("F08", "same_set (only train and valid)") == "same_set"
          and norm_value("F14", "not stated") == "unclear")

    # End-to-end on the real package if it exists: coder 1 copies the model, coder 2 flips a known set.
    if (PKG_DIR / "answer_key_llm.json").exists():
        key = json.loads((PKG_DIR / "answer_key_llm.json").read_text(encoding="utf-8"))
        pid = key["package_id"]
        flip = {"reported": "ambiguous", "ambiguous": "not_reported_in_paper", "not_reported_in_paper": "reported"}

        def bundle(coder: str, flip_every: int) -> dict:
            evals, screen = {}, {}
            for i, it in enumerate(key["items"]):
                e = {}
                for f in FIELDS:
                    s = it["llm"][f]["status"]
                    e[f] = flip[s] if flip_every and i % flip_every == 0 and f == "F07" else s
                e["F08_value"] = norm_value("F08", it["llm"]["F08"]["value"])
                e["F14_value"] = norm_value("F14", it["llm"]["F14"]["value"])
                e["delta_verdict"] = "correct"
                evals[it["id"]] = e
            for s in key["screening"]:
                screen[s["id"]] = {"decision": "include_ft" if s["is_control"] else "exclude_E3"}
            return {"package_id": pid, "coder": coder, "state": {"evals": evals, "screen": screen}}

        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            for name in ("answer_key_llm.json", "sample_manifest.json"):
                (t / name).write_bytes((PKG_DIR / name).read_bytes())
            (t / "b1.json").write_text(json.dumps(bundle("coder1", 0)), encoding="utf-8")
            (t / "b2.json").write_text(json.dumps(bundle("coder2", 5)), encoding="utf-8")
            rep = reconcile(t, t / "b1.json", t / "b2.json", t / "report.json")
            n = len(key["items"])
            n_flip = len(range(0, n, 5))
            check("end-to-end: F03 perfect agreement", rep["fields"]["F03"]["human_human"]["po"] == 1.0)
            check("end-to-end: F07 disagreements = planted flips",
                  rep["fields"]["F07"]["human_disagreements"] == n_flip
                  and rep["fields"]["F07"]["unresolved_disagreements"] == n_flip)
            check("end-to-end: screening controls recovered",
                  rep["screening"]["controls_both_humans_would_send_to_full_text"]["p"] == 1.0
                  and rep["screening"]["excluded_sample_both_humans_would_send_to_full_text"]["x"] == 0)
            check("end-to-end: disagreement sheet rows",
                  sum(1 for _ in (t / "disagreements_for_adjudication.csv").open(encoding="utf-8-sig")) == n_flip + 1)
            check("end-to-end: no incomplete cells", not rep["incomplete"])
            if key.get("corpus_mode") == "combined":
                check("end-to-end: by_corpus contains PMC & Expanded",
                      set(rep.get("by_corpus", {}).keys()) == {"PMC", "Expanded"}
                      and rep["by_corpus"]["Expanded"]["screening"]["controls_both_humans_would_send_to_full_text"]["p"] == 1.0)
    else:
        print("[SKIP] end-to-end test: build the package first (step4_build_validation_sample.py)")
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg-dir", type=Path, default=PKG_DIR)
    ap.add_argument("--coder1", type=Path, default=None)
    ap.add_argument("--coder2", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    b1 = args.coder1 or args.pkg_dir / "validation_bundle_coder1.json"
    b2 = args.coder2 or args.pkg_dir / "validation_bundle_coder2.json"
    for p in (b1, b2):
        if not p.exists():
            print(f"[FAIL] missing {p}. Each coder exports one bundle from validation_workbench.html.")
            return 1
    rep = reconcile(args.pkg_dir, b1, b2, args.out)
    print_summary(rep)
    print(f"Report: {args.out}")
    print(f"Disagreements: {args.pkg_dir / 'disagreements_for_adjudication.csv'} "
          "(fill the 'final' column, save as adjudication.csv in the same folder, rerun)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
