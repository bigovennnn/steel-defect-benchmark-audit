#!/usr/bin/env python3
"""Export and verify Tier-A de-identified external-cohort CSVs for public release.

Outputs (`docs/coding_v1/external_cohort_public/` in workspace, staged to `audit_data/` in public repo):
  - `external_cohort_records.csv`        (300 sampled non-PMC records: IDs, metadata, eligibility)
  - `external_cohort_evaluations.csv`    (218 included evaluations: F01-F17 status/value/location, no verbatim quotes)
  - `external_cohort_claimed_deltas.csv` (218 evaluations: paired mAP@0.5 gains, provenance flag & location)

Usage:
  python scripts/stepH_export_public_external_cohort.py          # export from workspace & verify
  python scripts/stepH_export_public_external_cohort.py --verify # verify CSVs against stepH_expanded_cohort_manuscript_stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from scipy import stats

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P2 = Path(__file__).resolve().parents[1]
LEDGER = P2 / "docs" / "外部检索包_20261111" / "扩充题录筛选台账_20261117.csv"
SAMPLE = P2 / "data_external" / "扩充抽样下载清单_已回填_300篇_20261121.csv"
EXP_DIR = P2 / "docs" / "coding_v1" / "out_expanded_300"
DELTAS_JSON = P2 / "results" / "step4_claimed_deltas_expanded_300.json"
MAN_STATS = P2 / "results" / "stepH_expanded_cohort_manuscript_stats.json"
SENS_STATS = P2 / "results" / "step3_reviewer_sensitivity_stats.json"

WS_OUT_DIR = P2 / "docs" / "coding_v1" / "external_cohort_public"
PUB_OUT_DIR = P2 / "audit_data"

FIELDS = [f"F{i:02d}" for i in range(1, 18)]
CONFERENCE_DOCTYPES = {"Conference paper", "IEEE Conferences", "IET Conferences"}
JOURNAL_DOCTYPES = {"Article", "IEEE Journals", "JOUR"}
SUBSCRIPTION = "订阅_需校园网"
OPEN_ACCESS = "开放获取_在家可下"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
DRIVE_RE = re.compile(r"(?:^|[\s\"'(\[`])[A-Za-z]:[\\/]")
URL_RE = re.compile(r"https?s?://[^\s)\]'\",;<>]+")
LOC_TOKEN_RE = re.compile(
    r"\b(?:"
    r"Abstract|Introduction|Methods?|Experiments?(?:\s+and\s+Analysis)?|Conclusion|"
    r"Data\s+[Aa]vailability(?:\s+[Ss]tatement)?|Availability\s+of\s+Data(?:\s+and\s+Materials)?|"
    r"Code\s+[Aa]vailability|References|Appendix(?:\s+[A-Z0-9]+)?|"
    r"Algorithm\s+\d+|Fig(?:ure)?s?\.?\s*[A-Z0-9]+(?:[-–][A-Z0-9]+)?|"
    r"Tables?\s+[IVXLCDM\d]+(?:[-–][IVXLCDM\d]+)?|"
    r"Sec(?:tion)?s?\.?\s*(?:[IVXLCDM]+(?:\.[A-Z0-9]+)*|\d+(?:\.\d+)*)"
    r")\b",
    re.I,
)


def clean_text(s: object) -> str:
    txt = str(s or "").strip()
    # Strip trailing bracketed Chinese translations in bilingual titles (X1564, X1596)
    txt = re.sub(r"\s*;\s*\[[^\]]*[\u4e00-\u9fff][^\]]*\]", "", txt)
    txt = txt.replace("\uff1a", ":").replace("\u3000", " ").strip()
    return re.sub(r"\s+", " ", txt)


def _strip_urls(s: str) -> str:
    return URL_RE.sub("", s)


def _norm_for_overlap(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _strip_urls(s).lower()).strip()


def _normalize_url(raw: str) -> str:
    m = URL_RE.search(raw)
    if not m:
        return ""
    u = m.group(0).rstrip(".,;:)")
    if u.startswith("httpss://"):
        u = "https://" + u[len("httpss://"):]
    return u


def normalize_field_value(fc: str, status: str, raw_val: str, dname: str) -> str:
    """Return a concise structured categorical/parametric value with zero verbatim quotes."""
    st = clean_text(status)
    raw = clean_text(raw_val)
    lo = raw.lower()
    if st == "not_applicable":
        return "not_applicable"
    if st == "not_assessed":
        return "not_assessed"
    if st == "not_reported_in_paper":
        return "unclear" if fc in ("F08", "F14") else ""

    if fc == "F01":
        return f"{dname} (source_cited)" if st == "reported" else f"{dname} (partial_metadata)"
    if fc == "F02":
        m_ratio = re.search(r"\b\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?(?:\s*:\s*\d+(?:\.\d+)?)?\b", raw)
        m_pct = re.findall(r"\b\d+(?:\.\d+)?\s*%", raw)
        m_cnt = re.search(r"\b\d{3,4}\s*/\s*\d{2,4}(?:\s*/\s*\d{2,4})?\b", raw)
        m_fold = re.search(r"\b(\d+)\s*-?\s*fold\b", lo)
        if m_ratio:
            tok = re.sub(r"\s+", "", m_ratio.group(0))
        elif len(m_pct) >= 2:
            tok = "/".join(re.sub(r"\s+", "", p) for p in m_pct[:3])
        elif m_cnt:
            tok = re.sub(r"\s+", "", m_cnt.group(0))
        elif m_fold:
            tok = f"{m_fold.group(1)}-fold"
        else:
            tok = "custom_split"
        return f"{tok} (ambiguous)" if st == "ambiguous" else tok
    if fc == "F03":
        u = _normalize_url(raw)
        if u:
            return f"{u} (ambiguous)" if st == "ambiguous" else u
        return "manifest_ambiguous" if st == "ambiguous" else "split_manifest"
    if fc == "F04":
        return "cleaning_ambiguous" if st == "ambiguous" else "duplicate_check"
    if fc == "F05":
        if st == "ambiguous":
            return "pretraining_ambiguous"
        if "scratch" in lo or "no pre-train" in lo or "no pretrain" in lo or "random init" in lo:
            return "from_scratch"
        if "coco" in lo and "imagenet" in lo:
            return "COCO_and_ImageNet_pretrained"
        if "coco" in lo:
            return "COCO_pretrained"
        if "imagenet" in lo:
            return "ImageNet_pretrained"
        return "pretrained_weights"
    if fc == "F06":
        if st == "ambiguous":
            return "selection_ambiguous"
        if "last" in lo and "best" not in lo:
            return "last_epoch"
        if "early stopping" in lo or "patience" in lo:
            return "early_stopping"
        return "best_val_checkpoint"
    if fc == "F07":
        if st == "ambiguous":
            return "eval_split_ambiguous"
        if "cross" in lo or "k-fold" in lo or "fold" in lo:
            return "cross_val"
        if re.search(r"\bval(?:idation|ification)?\b", lo) and not re.search(r"\btest\b", lo):
            return "val"
        return "test"
    if fc == "F08":
        if lo.startswith("separate"):
            return "separate"
        if lo.startswith("same_set") or lo.startswith("same set"):
            return "same_set"
        return "unclear"
    if fc == "F09":
        dims = re.findall(r"\b(\d{2,4})\s*[x×*]\s*(\d{2,4})\b", lo)
        seen: list[str] = []
        for a, b in dims:
            d = f"{a}x{b}"
            if d not in seen:
                seen.append(d)
        tok = "; ".join(seen[:3]) if seen else ("input_size_ambiguous" if st == "ambiguous" else "custom_resolution")
        if st == "ambiguous" and seen:
            return f"{tok} (ambiguous)"
        return tok
    if fc == "F10":
        m_ep = re.search(r"\b(\d{1,5})\s*(?:epochs?|iterations?|iters?|steps?)\b", lo)
        if m_ep:
            unit = "iters" if ("iter" in m_ep.group(0) or "step" in m_ep.group(0)) else "epochs"
            tok = f"{m_ep.group(1)} {unit}"
        else:
            m_num = re.match(r"^\s*(\d{1,5})\b", raw)
            tok = f"{m_num.group(1)} epochs" if m_num else ("budget_ambiguous" if st == "ambiguous" else "budget_reported")
        return f"{tok} (ambiguous)" if st == "ambiguous" and tok != "budget_ambiguous" else tok
    if fc == "F11":
        nums = re.findall(r"\b\d{1,4}\b", raw.split("(", 1)[0])
        seen_n: list[str] = []
        for n in nums:
            if n not in seen_n and int(n) <= 2048:
                seen_n.append(n)
        tok = "/".join(seen_n[:3]) if seen_n else ("batch_ambiguous" if st == "ambiguous" else "batch_reported")
        return f"{tok} (ambiguous)" if st == "ambiguous" and seen_n else tok
    if fc == "F12":
        if st == "ambiguous":
            return "seed_ambiguous"
        head = re.sub(r"\([^)]*\)", "", raw)
        nums = re.findall(r"\b\d{1,6}\b", head)
        return ", ".join(nums[:5]) if nums else "seed_reported"
    if fc == "F13":
        if st == "ambiguous":
            return "multi_run_no_dispersion"
        m_n = re.search(r"\b(\d+)\s*(?:independent|repeated|random)?\s*(?:runs?|trials?|times?|seeds?)\b", lo)
        n_tag = f"{m_n.group(1)} runs" if m_n else "multi_run"
        if "sd" in lo or "std" in lo or "standard deviation" in lo or "±" in raw or "+/-" in raw:
            metric = "SD"
        elif "ci" in lo or "confidence interval" in lo:
            metric = "CI"
        elif "se" in lo or "standard error" in lo:
            metric = "SE"
        elif "iqr" in lo or "interquartile" in lo:
            metric = "IQR"
        else:
            metric = "dispersion"
        return f"{n_tag} ({metric})"
    if fc == "F14":
        if lo.startswith("rerun"):
            return "rerun"
        if lo.startswith("copied"):
            return "copied"
        if lo.startswith("mixed"):
            return "mixed"
        return "unclear"
    if fc == "F15":
        hw_tags: list[str] = []
        for pat, label in [
            (r"rtx\s*[a-z]*\s*\d{4}(?:\s*ti)?", None),
            (r"gtx\s*\d{3,4}(?:\s*ti)?", None),
            (r"titan\s*[rxv]*", None),
            (r"v100|a100|a40|a30|t4|p100|h100|l40s?|k80", None),
            (r"i[3579]-\d{4,5}[a-z]*|xeon\b|ryzen\s*\d(?:\s*\d{4}[a-z]*)?", None),
            (r"jetson\s*[a-z0-9-]+", None),
        ]:
            m_hw = re.search(pat, raw, re.I)
            if m_hw:
                hw_tags.append(re.sub(r"\s+", " ", m_hw.group(0)).upper() if len(m_hw.group(0)) <= 6 else re.sub(r"\s+", " ", m_hw.group(0)))
        m_bs = re.search(r"batch(?:\s*size)?\s*[=:]?\s*(\d+)", lo)
        if m_bs:
            hw_tags.append(f"bs={m_bs.group(1)}")
        base_tag = "; ".join(hw_tags[:2]) if hw_tags else ("hardware_ambiguous" if st == "ambiguous" else "hardware_reported")
        if st == "ambiguous" and hw_tags:
            return f"{base_tag} (partial_scope)"
        return base_tag
    if fc == "F16":
        u = _normalize_url(raw)
        if st == "ambiguous":
            return f"{u} (scope_ambiguous)" if u else "code_link_ambiguous"
        return u or "code_link_stated"
    if fc == "F17":
        u = _normalize_url(raw)
        if st == "ambiguous":
            return f"{u} (ambiguous)" if u else "weights_link_ambiguous"
        return u or "weights_available"
    return raw[:40]


def normalize_location(raw_loc: str) -> str:
    """Return a clean structural section/table/figure location pointer without verbatim quotes."""
    loc = clean_text(raw_loc)
    if not loc:
        return ""
    loc = _normalize_url(loc) if loc.startswith("http") else URL_RE.sub("", loc).strip()
    if loc.lower().startswith("full text checked"):
        tokens: list[str] = []
        for m in LOC_TOKEN_RE.finditer(loc):
            t = re.sub(r"\s+", " ", m.group(0)).strip(" .;,:")
            if t and t.lower() not in {x.lower() for x in tokens}:
                tokens.append(t)
        return f"full text checked ({', '.join(tokens[:5])})" if tokens else "full text checked"
    # Strip quoted text and long prose parenthetical explanations
    cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", "", loc)
    cleaned = re.sub(r"\([^)]*\b(?:without|states?|mentions?|lists?|specifies|neither|coded|manual|prompt\.md)\b[^)]*\)", "", cleaned, flags=re.I)
    cleaned = re.sub(r";\s*(?:referenced|stated|used|only)\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ;,:")
    if len(cleaned) > 65 or any(w in cleaned.lower() for w in ("prompt.md", "manual v", "states ", "mentions ")):
        tokens = []
        for m in LOC_TOKEN_RE.finditer(loc):
            t = re.sub(r"\s+", " ", m.group(0)).strip(" .;,:")
            if t and t.lower() not in {x.lower() for x in tokens}:
                tokens.append(t)
        return ", ".join(tokens[:5]) if tokens else "full text"
    return cleaned or "full text"


def quantile(v: list[float], q: float) -> float:
    s = sorted(v)
    i = (len(s) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def mean_sd(v: list[float]) -> tuple[float, float]:
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return round(m, 2), round(sd, 2)


def export_csvs(out_dir: Path) -> None:
    for req in (LEDGER, SAMPLE, EXP_DIR, DELTAS_JSON):
        if not req.exists():
            raise FileNotFoundError(f"Required workspace source missing for export: {req}")

    ledger = list(csv.DictReader(LEDGER.open(encoding="utf-8-sig")))
    led_by_doi = {r["doi"].lower(): r for r in ledger if r.get("doi")}
    led_by_title = {r["title"].strip().lower(): r for r in ledger}
    sample = {r["id"]: r for r in csv.DictReader(SAMPLE.open(encoding="utf-8-sig"))}
    papers = {fp.stem: json.loads(fp.read_text(encoding="utf-8")) for fp in sorted(EXP_DIR.glob("*.json"))}
    assert set(papers) == set(sample), "out_expanded_300 JSONs do not match 300-paper sample CSV"

    deltas_raw = json.loads(DELTAS_JSON.read_text(encoding="utf-8"))["records"]
    delta_by_key = {(r["id"], r["dataset"]): r for r in deltas_raw}
    assert len(delta_by_key) == 218

    def meta_for(pid: str) -> tuple[str, str, str, str]:
        sr = sample[pid]
        doi = (sr.get("doi_url") or "").replace("https://doi.org/", "").strip()
        rec = led_by_doi.get(doi.lower()) if doi else led_by_title[sr["title"].strip().lower()]
        dt = rec["doctype"]
        if dt in CONFERENCE_DOCTYPES:
            venue = "conference"
        elif dt in JOURNAL_DOCTYPES:
            venue = "journal"
        else:
            raise ValueError(f"Unmapped doctype {dt!r} for {pid}")
        acc = (
            "subscription"
            if sr["access_guess"] == SUBSCRIPTION
            else "open_access"
            if sr["access_guess"] == OPEN_ACCESS
            else "unknown"
        )
        src_id = clean_text(rec.get("key") or f"title:{pid}")
        return doi, src_id, venue, acc

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. external_cohort_records.csv (300 rows)
    rec_cols = [
        "id", "doi", "source_record_id", "stratum", "venue_type",
        "access_type", "year", "title", "eligibility", "exclusion_code",
    ]
    rec_rows = []
    for pid in sorted(papers):
        p = papers[pid]
        doi, src_id, venue, acc = meta_for(pid)
        rec_rows.append({
            "id": pid,
            "doi": clean_text(doi or p.get("doi") or ""),
            "source_record_id": "" if doi else src_id,
            "stratum": clean_text(sample[pid]["stratum"]),
            "venue_type": venue,
            "access_type": acc,
            "year": clean_text(sample[pid].get("year") or p.get("year") or ""),
            "title": clean_text(sample[pid].get("title") or p.get("title") or ""),
            "eligibility": clean_text(p.get("eligibility")),
            "exclusion_code": clean_text(p.get("exclusion_code") or ""),
        })

    # 2. external_cohort_evaluations.csv (218 rows) & 3. external_cohort_claimed_deltas.csv (218 rows)
    eval_cols = ["id", "dataset", "stratum", "venue_type", "access_type", "compliance_reported_count"]
    for fc in FIELDS:
        eval_cols.extend([f"{fc}_status", f"{fc}_value", f"{fc}_location"])
    eval_rows = []

    delta_cols = [
        "id", "dataset", "stratum", "venue_type", "access_type",
        "proposed_model", "baseline_model", "proposed_map50", "baseline_map50",
        "claimed_delta_map50_pp", "from_image_table", "location",
    ]
    delta_rows = []

    for pid in sorted(papers):
        p = papers[pid]
        if p.get("eligibility") != "include":
            continue
        _, _, venue, acc = meta_for(pid)
        stratum = clean_text(sample[pid]["stratum"])
        for ds in p.get("datasets", []):
            dname = clean_text(ds["dataset"])
            row = {
                "id": pid,
                "dataset": dname,
                "stratum": stratum,
                "venue_type": venue,
                "access_type": acc,
                "compliance_reported_count": sum(
                    1 for fc in FIELDS if (ds["fields"].get(fc) or {}).get("status") == "reported"
                ),
            }
            for fc in FIELDS:
                fobj = ds["fields"].get(fc) or {}
                st = clean_text(fobj.get("status") or "")
                row[f"{fc}_status"] = st
                row[f"{fc}_value"] = normalize_field_value(fc, st, str(fobj.get("value") or ""), dname)
                row[f"{fc}_location"] = normalize_location(str(fobj.get("location") or ""))
            eval_rows.append(row)

            drec = delta_by_key[(pid, dname)]
            delta_rows.append({
                "id": pid,
                "dataset": dname,
                "stratum": stratum,
                "venue_type": venue,
                "access_type": acc,
                "proposed_model": clean_text(drec.get("proposed_model")),
                "baseline_model": clean_text(drec.get("baseline_model")),
                "proposed_map50": "" if drec.get("proposed_map50") is None else drec["proposed_map50"],
                "baseline_map50": "" if drec.get("baseline_map50") is None else drec["baseline_map50"],
                "claimed_delta_map50_pp": "" if drec.get("claimed_delta_map50_pp") is None else drec["claimed_delta_map50_pp"],
                "from_image_table": "True" if drec.get("from_image_table") else "False",
                "location": clean_text(drec.get("location")),
            })

    for fname, cols, rows in [
        ("external_cohort_records.csv", rec_cols, rec_rows),
        ("external_cohort_evaluations.csv", eval_cols, eval_rows),
        ("external_cohort_claimed_deltas.csv", delta_cols, delta_rows),
    ]:
        out_path = out_dir / fname
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        txt = out_path.read_text(encoding="utf-8")
        assert not CJK_RE.search(txt), f"CJK leak in {out_path}"
        assert not DRIVE_RE.search(txt), f"Drive-path leak in {out_path}"
        print(f"Wrote {out_path} ({len(rows)} rows, 0 CJK, 0 drive paths)")


def verify_csvs(csv_dir: Path) -> None:
    stats_ref = json.loads(MAN_STATS.read_text(encoding="utf-8"))
    sens = json.loads(SENS_STATS.read_text(encoding="utf-8"))["m4_pooled_variance"]
    dmin = {ds: float(sens[ds]["five_detectors_df45"]["delta_min_pp"]) for ds in ("NEU-DET", "GC10-DET")}

    recs = list(csv.DictReader((csv_dir / "external_cohort_records.csv").open(encoding="utf-8-sig")))
    evals = list(csv.DictReader((csv_dir / "external_cohort_evaluations.csv").open(encoding="utf-8-sig")))
    deltas = list(csv.DictReader((csv_dir / "external_cohort_claimed_deltas.csv").open(encoding="utf-8-sig")))

    for fn in ("external_cohort_records.csv", "external_cohort_evaluations.csv", "external_cohort_claimed_deltas.csv"):
        txt = (csv_dir / fn).read_text(encoding="utf-8")
        assert not CJK_RE.search(txt), f"CJK found in {fn}"
        assert not DRIVE_RE.search(txt), f"Drive path found in {fn}"

    assert len(recs) == 300, len(recs)
    assert len(evals) == 218, len(evals)
    assert len(deltas) == 218, len(deltas)

    # Tier-A de-identification hygiene: no raw quote marks, no prompt/manual leaks, no verbatim evidence overlap
    for r in evals:
        for fc in FIELDS:
            for col in (f"{fc}_value", f"{fc}_location"):
                cell = r.get(col, "")
                assert "'" not in cell and '"' not in cell, f"Quote mark in {r['id']} {r['dataset']} {col}: {cell!r}"
                assert "prompt.md" not in cell.lower() and "manual v" not in cell.lower(), (
                    f"Internal prompt/manual ref in {r['id']} {r['dataset']} {col}: {cell!r}"
                )
    if EXP_DIR.exists():
        ev_by_key = {(r["id"], r["dataset"]): r for r in evals}
        for fp in sorted(EXP_DIR.glob("*.json")):
            p = json.loads(fp.read_text(encoding="utf-8"))
            if p.get("eligibility") != "include":
                continue
            for ds in p.get("datasets", []):
                row = ev_by_key[(p["id"], clean_text(ds["dataset"]))]
                for fc in FIELDS:
                    fobj = ds["fields"].get(fc) or {}
                    assert row[f"{fc}_status"] == clean_text(fobj.get("status") or "")
                    evi_norm = _norm_for_overlap(str(fobj.get("evidence") or ""))
                    if len(evi_norm) < 12:
                        continue
                    for col in (f"{fc}_value", f"{fc}_location"):
                        cell_norm = _norm_for_overlap(row.get(col, ""))
                        if not cell_norm:
                            continue
                        min_span = 20 if col.endswith("_value") else 28
                        assert evi_norm not in cell_norm, f"Evidence leaked in {p['id']} {col}: {row[col]!r}"
                        if len(cell_norm) >= min_span and cell_norm in evi_norm:
                            raise AssertionError(f"Long verbatim evidence match in {p['id']} {col}: {row[col]!r}")
                        for i in range(0, len(cell_norm) - (min_span - 1)):
                            sub = cell_norm[i : i + min_span]
                            assert sub not in evi_norm, (
                                f"{min_span}-char overlap with evidence in {p['id']} {ds['dataset']} {col}: {sub!r} | cell={row[col]!r}"
                            )

    elig = Counter(r["eligibility"] for r in recs)
    exc = Counter(r["exclusion_code"] for r in recs if r["eligibility"] != "include")
    assert elig == Counter(stats_ref["full_text"]["eligibility"]), elig
    assert exc == Counter(stats_ref["full_text"]["exclusions"]), exc

    # Recompute compliance & field rates from evaluations CSV alone
    def check_group(name: str, sub: list[dict]) -> None:
        gref = stats_ref["groups"][name]
        assert len(sub) == gref["n_evaluations"], (name, len(sub))
        assert len({r["id"] for r in sub}) == gref["n_papers"], name
        scores = [float(r["compliance_reported_count"]) for r in sub]
        m, sd = mean_sd(scores)
        assert (m, sd) == (gref["compliance"]["mean"], gref["compliance"]["sd"]), (name, m, sd, gref["compliance"])
        for fc in FIELDS:
            rep = sum(1 for r in sub if r[f"{fc}_status"] == "reported")
            assert rep == gref["fields"][fc]["reported"], (name, fc, rep, gref["fields"][fc]["reported"])
            assert round(100 * rep / len(sub), 1) == gref["fields"][fc]["pct"]

    check_group("expanded_all", evals)
    check_group("subscription", [r for r in evals if r["access_type"] == "subscription"])
    check_group("open_access_non_pmc", [r for r in evals if r["access_type"] == "open_access"])
    check_group("journal", [r for r in evals if r["venue_type"] == "journal"])
    check_group("conference", [r for r in evals if r["venue_type"] == "conference"])

    # Paper-level Kruskal-Wallis across strata
    pstrata: dict[str, dict[str, list[float]]] = {}
    for r in evals:
        pstrata.setdefault(r["stratum"], {}).setdefault(r["id"], []).append(float(r["compliance_reported_count"]))
    kw = stats.kruskal(*[[sum(v) / len(v) for v in pstrata[k].values()] for k in sorted(pstrata)])
    assert round(float(kw.statistic), 2) == stats_ref["tests"]["strata_kruskal_paper_level_H"]
    assert round(float(kw.pvalue), 4) == stats_ref["tests"]["strata_kruskal_paper_level_p"]

    # Recompute claimed-delta provenance & thresholds from claimed_deltas CSV alone
    paired = [r for r in deltas if r["claimed_delta_map50_pp"] != ""]
    dvals = [float(r["claimed_delta_map50_pp"]) for r in paired]
    n_txt = sum(1 for r in paired if r["from_image_table"] == "False")
    n_img = sum(1 for r in paired if r["from_image_table"] == "True")
    k_below = sum(1 for r in paired if float(r["claimed_delta_map50_pp"]) < dmin[r["dataset"]])
    cdref = stats_ref["claimed_deltas"]
    assert len(paired) == cdref["n_paired"] == 195
    assert (n_txt, n_img) == (cdref["n_text_verified"], cdref["n_image_table"]) == (182, 13)
    assert round(quantile(dvals, 0.5), 2) == cdref["all"]["median"]
    assert round(quantile(dvals, 0.25), 2) == cdref["all"]["q25"]
    assert round(quantile(dvals, 0.75), 2) == cdref["all"]["q75"]
    assert k_below == cdref["below_pooled_dmin"]["k"] == 81
    assert round(100 * k_below / len(paired), 1) == cdref["below_pooled_dmin"]["pct"] == 41.5

    print(
        f"[VERIFIED Tier-A External Cohort CSVs in {csv_dir}] "
        f"300 records (167 include / 133 exclude), 218 evals (5.01+/-2.26), "
        f"195 deltas (182 text / 13 image-table, median 3.70 pp, 81/195 = 41.5% < Delta_min), "
        f"KW H={kw.statistic:.2f} (p={kw.pvalue:.4f}), 0 CJK, 0 drive paths."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true", help="Only verify existing CSVs against manuscript JSON stats")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.verify:
        csv_dir = args.out_dir or (WS_OUT_DIR if (WS_OUT_DIR / "external_cohort_records.csv").exists() else PUB_OUT_DIR)
        verify_csvs(csv_dir)
        return 0

    out_dir = args.out_dir or WS_OUT_DIR
    export_csvs(out_dir)
    verify_csvs(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
