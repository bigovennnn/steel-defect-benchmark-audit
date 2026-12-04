#!/usr/bin/env python3
"""
Step H.2: Strict validator & corpus-wide recall auditor for the 300 expanded papers.

Validates:
  - Schema & allowed status/enum values (Manual v1.0-v1.4)
  - F08 (separate/same_set/unclear) & F14 (rerun/copied/mixed/unclear) prefixes
  - Verbatim quote existence in extracted PDF text (`data_external/txt_v1/<id>.txt`)
  - Word-count bound on evidence quotes (<= 45 words; target <= 40)
  - Arithmetic & verbatim numeric verification of `main_result` claimed delta mAP@0.5
  - Percentage scale [0, 100] enforcement (never 0.762)
  - Cross-corpus (PMC 433 ledger / 130 included) & within-corpus duplicate check
  - Optional `--audit-recall` keyword sweep flagging potential missed fields or false exclusions

Usage:
  python 论文2/scripts/stepH_verify_and_audit_expanded_300.py
  python 论文2/scripts/stepH_verify_and_audit_expanded_300.py --audit-recall
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P2 = Path(__file__).resolve().parents[1]
DATA_EXT = P2 / "data_external"
TXT_DIR = DATA_EXT / "txt_v1"
MANIFEST_PATH = DATA_EXT / "extraction_manifest_300.json"
OUT_DIR = P2 / "docs" / "coding_v1" / "out_expanded_300"
PMC_OUT_DIR = P2 / "docs" / "coding_v1" / "out_v2"
PMC_LEDGER = P2 / "docs" / "europepmc_combined_screening.csv"
RECALL_OUT = DATA_EXT / "recall_audit_queue_300.json"

FIELDS = [f"F{i:02d}" for i in range(1, 18)]
OK_STATUSES = {"reported", "not_reported_in_paper", "ambiguous", "not_applicable", "not_assessed"}
EXCLUSION_CODES = {"E1", "E2", "E3", "E4", "E5", "E6", "out_of_window"}
DATASETS = {"NEU-DET", "GC10-DET"}
F08_VALS = ("separate", "same_set", "unclear")
F14_VALS = ("rerun", "copied", "mixed", "unclear")

REQUIRED_TOP_KEYS = {
    "id",
    "doi",
    "stratum",
    "publisher",
    "journal",
    "year",
    "batch",
    "title",
    "online_date_found",
    "out_of_window",
    "eligibility",
    "exclusion_code",
    "eligibility_reason",
    "detector_family",
    "is_preprint_or_version_note",
    "datasets",
    "code_links",
    "coder_notes",
}

OPTIONAL_TABLE_IMAGE_FIELDS = {"table_image_pages"}

RECALL_PATTERNS = {
    "F03": re.compile(r"split\s+(?:list|manifest|file)|github\.com|gitee\.com|zenodo|figshare|huggingface", re.I),
    "F04": re.compile(r"\bduplicat|\bdeduplicat|near[-\s]?duplicate|data\s+leakage|\bssim\b|\bphash\b|\bmd5\b|\bsha256\b", re.I),
    "F12": re.compile(r"\brandom\s+seed\b|\bseed\s*(?:=|is|was|set\s+to)?\s*\d+\b|manual_seed|np\.random\.seed", re.I),
    "F13": re.compile(r"\b(?:3|three|5|five|10|ten)\s+(?:independent\s+)?(?:runs|trials|seeds)\b|±\s*\d+\.\d+|\bstandard\s+deviation\b|\b(?:k|5|10)[-\s]?fold\b|cross[-\s]?validation|repeated\s+(?:runs|experiments|trials)|averaged\s+over", re.I),
    "F16": re.compile(r"https?://(?:github\.com|gitee\.com|gitlab\.com|bitbucket\.org|zenodo\.org|figshare\.com|huggingface\.co|drive\.google\.com|pan\.baidu\.com)[^\s)\]>]+", re.I),
    "F17": re.compile(r"\b(?:trained|pretrained)\s+weights\b|checkpoints?\s+(?:are|is)\s+available|\.pt\b|\.pth\b|\.onnx\b", re.I),
}


def check_numeric_context(mr: dict, raw_txt: str, full_spaced: str) -> list[str]:
    """Stronger numeric grounding check: verify main_result numbers appear near Table/mAP/baseline context, not random page numbers."""
    warns: list[str] = []
    if mr.get("from_image_table"):
        return warns
    for label, val in (("map50", mr.get("map50")), ("baseline_map50", mr.get("baseline_map50"))):
        if val is None:
            continue
        toks = num_variants(float(val))
        # Check if any occurrence is within 400 chars of table/mAP/ap/model keywords
        found_in_ctx = False
        for tok in toks:
            for m in re.finditer(re.escape(tok), raw_txt):
                win = raw_txt[max(0, m.start() - 350):min(len(raw_txt), m.end() + 350)].lower()
                if any(k in win for k in ("table", "map", "ap50", "ap@50", "ap 50", "baseline", "yolo", "detr", "r-cnn", "rtdetr", "ssd", "%")):
                    found_in_ctx = True
                    break
            if found_in_ctx:
                break
        if not found_in_ctx:
            warns.append(f"weak_numeric_context({label}={val})")
    return warns

EXCLUSION_RECHECK_DS = re.compile(r"\bneu[-\s]?det\b|\bgc10[-\s]?det\b|\bneu\s+surface\s+defect|\bgc10\b", re.I)
EXCLUSION_RECHECK_DET = re.compile(r"\bmap@?0?\.?5|\bmap50|\bap50|\byolo|\bfaster\s*r[-\s]?cnn|\bssd\b|\bdetr\b|\bbounding\s+box", re.I)


def norm_pdf(s: str) -> str:
    """Normalize PDF-extracted text and evidence strings for verbatim substring matching."""
    if not s:
        return ""
    s = (
        s.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace("×", "x")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return re.sub(r"[^a-z0-9%.]+", " ", s.lower()).strip()


def prepare_full_forms(txt: str) -> tuple[str, str]:
    """Return (norm_spaced, norm_dehyphenated) forms of extracted PDF text."""
    spaced = norm_pdf(txt)
    txt_no_shy = re.sub(r"\xad\s*\n\s*", "", txt).replace("\xad", "")
    dehyph_raw = re.sub(r"([a-zA-Z])(?:[-‐‑‒–—])\s*\n\s*([a-zA-Z])", r"\1\2", txt_no_shy)
    dehyph = norm_pdf(text_joined := (txt_no_shy + "\n" + dehyph_raw))
    return spaced, dehyph


def quote_in_full(quote: str, full_spaced: str, full_dehyph: str) -> bool:
    nq = norm_pdf(quote)
    if not nq:
        return False
    return (nq in full_spaced) or (nq in full_dehyph)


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


def num_in_text(val, raw_txt: str, full_spaced: str) -> bool:
    if val is None:
        return True
    v = float(val)
    # Match exact numeric formatting or normalized decimals (also handle space-separated decimals)
    for tok in num_variants(v):
        if tok in raw_txt or tok in full_spaced:
            return True
    return False


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def norm_doi(s: str) -> str:
    s = (s or "").strip().lower()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", s).strip().rstrip(".")


def validate_record(
    paper_id: str,
    json_path: Path,
    txt_path: Path,
    manifest_entry: dict | None = None,
) -> list[str]:
    """Validate one coded JSON record against Manual v1.0-v1.4 and txt_v1/<id>.txt."""
    errors: list[str] = []
    if not json_path.exists():
        return [f"{paper_id}: missing JSON {json_path.name}"]
    if not txt_path.exists():
        return [f"{paper_id}: missing txt {txt_path.name}"]

    try:
        j = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"{paper_id}: invalid JSON ({e})"]

    missing_top = sorted(REQUIRED_TOP_KEYS - set(j.keys()))
    if missing_top:
        errors.append(f"{paper_id}: missing top keys {missing_top}")

    if j.get("id") != paper_id:
        errors.append(f"{paper_id}: id mismatch ({j.get('id')!r})")

    elig = j.get("eligibility")
    if elig not in ("include", "exclude"):
        errors.append(f"{paper_id}: bad eligibility {elig!r}")
        return errors

    exc = j.get("exclusion_code", "")
    ds_list = j.get("datasets")
    if not isinstance(ds_list, list):
        errors.append(f"{paper_id}: datasets must be a list")
        return errors

    if elig == "include":
        if exc:
            errors.append(f"{paper_id}: include record has non-empty exclusion_code {exc!r}")
        if not ds_list:
            errors.append(f"{paper_id}: include record has empty datasets")
        if j.get("out_of_window") is True:
            errors.append(f"{paper_id}: include record cannot have out_of_window=True")
    else:
        if exc not in EXCLUSION_CODES:
            errors.append(f"{paper_id}: exclude record has invalid exclusion_code {exc!r}")
        if ds_list:
            errors.append(f"{paper_id}: exclude record must have empty datasets (got {len(ds_list)})")
        if not str(j.get("eligibility_reason") or "").strip():
            errors.append(f"{paper_id}: exclude record missing eligibility_reason")

    raw_txt = txt_path.read_text(encoding="utf-8")
    full_spaced, full_dehyph = prepare_full_forms(raw_txt)

    seen_ds: set[str] = set()
    for ds in ds_list:
        if not isinstance(ds, dict):
            errors.append(f"{paper_id}: dataset entry is not an object")
            continue
        ds_name = ds.get("dataset")
        if ds_name not in DATASETS:
            errors.append(f"{paper_id}: invalid dataset {ds_name!r}")
            continue
        if ds_name in seen_ds:
            errors.append(f"{paper_id}: duplicate dataset {ds_name!r}")
        seen_ds.add(ds_name)

        fields = ds.get("fields")
        if not isinstance(fields, dict):
            errors.append(f"{paper_id} {ds_name}: missing fields dict")
            continue

        for fk in FIELDS:
            fv = fields.get(fk)
            if not isinstance(fv, dict):
                errors.append(f"{paper_id} {ds_name}: {fk} missing dict")
                continue
            st = fv.get("status")
            if st not in OK_STATUSES:
                errors.append(f"{paper_id} {ds_name} {fk}: bad status {st!r}")
                continue
            val = str(fv.get("value") or "").strip()
            ev = str(fv.get("evidence") or "").strip()
            loc = str(fv.get("location") or "").strip()

            if st in ("reported", "ambiguous"):
                # Allow PDF image-table provenance when a field is genuinely reported inside an embedded rasterized table
                # (e.g. IEEE Access Table 1/2 rendered as PNG in PDF), provided location cites the PDF table/page and
                # `from_image_table: true` is set OR verbatim caption/prose evidence exists in txt_v1.
                img_field = bool(fv.get("from_image_table"))
                if not ev and not img_field:
                    errors.append(f"{paper_id} {ds_name} {fk}: {st} missing verbatim evidence")
                elif ev:
                    wc = len(ev.split())
                    if wc > 45:
                        errors.append(f"{paper_id} {ds_name} {fk}: evidence too long ({wc} words > 45)")
                    if not quote_in_full(ev, full_spaced, full_dehyph):
                        errors.append(f"{paper_id} {ds_name} {fk}: quote not found in txt_v1: {ev[:90]!r}")
                if not loc:
                    errors.append(f"{paper_id} {ds_name} {fk}: {st} missing location")
            elif st == "not_reported_in_paper":
                if ev:
                    errors.append(f"{paper_id} {ds_name} {fk}: not_reported_in_paper must have empty evidence")
                if not loc:
                    errors.append(f"{paper_id} {ds_name} {fk}: not_reported_in_paper missing checked scope in location")

            if fk == "F08" and st in ("reported", "ambiguous"):
                if not val.lower().startswith(F08_VALS):
                    errors.append(f"{paper_id} {ds_name} F08: value {val!r} must start with {F08_VALS}")
            if fk == "F14" and st in ("reported", "ambiguous"):
                if not val.lower().startswith(F14_VALS):
                    errors.append(f"{paper_id} {ds_name} F14: value {val!r} must start with {F14_VALS}")

        mr = ds.get("main_result")
        if not isinstance(mr, dict):
            errors.append(f"{paper_id} {ds_name}: missing main_result dict")
            continue
        for k in ("model", "map50", "map50_95", "baseline", "baseline_map50", "improvement_pp", "single_run", "evidence", "location"):
            if k not in mr:
                errors.append(f"{paper_id} {ds_name}: main_result missing key {k!r}")

        sr = mr.get("single_run")
        if sr not in (True, False, None):
            errors.append(f"{paper_id} {ds_name}: single_run must be true/false/null, got {sr!r}")

        m50 = mr.get("map50")
        m5095 = mr.get("map50_95")
        b50 = mr.get("baseline_map50")
        imp = mr.get("improvement_pp")
        mev = str(mr.get("evidence") or "").strip()

        for num_name, num_val in (("map50", m50), ("map50_95", m5095), ("baseline_map50", b50)):
            if num_val is not None:
                if not isinstance(num_val, (int, float)) or isinstance(num_val, bool):
                    errors.append(f"{paper_id} {ds_name}: {num_name} not numeric ({num_val!r})")
                elif 0.0 < float(num_val) <= 1.0:
                    errors.append(f"{paper_id} {ds_name}: {num_name}={num_val} looks like 0-1 scale; must convert to 0-100%")
                elif float(num_val) < 0.0 or float(num_val) > 100.0:
                    errors.append(f"{paper_id} {ds_name}: {num_name}={num_val} out of [0, 100]")

        if mev and not quote_in_full(mev, full_spaced, full_dehyph):
            errors.append(f"{paper_id} {ds_name}: main_result quote not found in txt_v1: {mev[:90]!r}")

        if imp is not None:
            if not isinstance(imp, (int, float)) or isinstance(imp, bool):
                errors.append(f"{paper_id} {ds_name}: improvement_pp not numeric ({imp!r})")
            else:
                imp_f = round(float(imp), 2)
                if m50 is not None and b50 is not None:
                    calc = round(float(m50) - float(b50), 2)
                    if abs(calc - imp_f) > 0.05:
                        errors.append(
                            f"{paper_id} {ds_name}: arithmetic mismatch map50({m50}) - baseline({b50}) = {calc} != {imp_f}"
                        )
                    # If the paper has visually inspected image tables (annotated via `table_image_verified: true`
                    # or `main_result.from_image_table: true`), values may live inside rasterized PDF tables rather
                    # than txt_v1; otherwise require strict verbatim appearance in txt_v1.
                    from_img = bool(mr.get("from_image_table"))
                    if not from_img:
                        if not num_in_text(m50, raw_txt, full_spaced):
                            errors.append(f"{paper_id} {ds_name}: map50={m50} not found in txt_v1 (set from_image_table=true if read from PDF image table)")
                        if not num_in_text(b50, raw_txt, full_spaced):
                            errors.append(f"{paper_id} {ds_name}: baseline_map50={b50} not found in txt_v1 (set from_image_table=true if read from PDF image table)")
                        for cw in check_numeric_context(mr, raw_txt, full_spaced):
                            errors.append(f"{paper_id} {ds_name}: {cw}")
                    else:
                        # Even for image tables, require table/page location and verify at least the paper has PDF/image context
                        if not str(mr.get("location") or "").strip():
                            errors.append(f"{paper_id} {ds_name}: from_image_table=true requires explicit PDF table/page location")
                else:
                    if not bool(mr.get("from_image_table")) and not num_in_text(abs(imp_f), raw_txt, full_spaced):
                        errors.append(f"{paper_id} {ds_name}: improvement_pp={imp_f} without baseline_map50 not found in txt_v1")

    return errors


def check_duplicates(records_by_id: dict[str, dict]) -> list[str]:
    """Check DOI/title duplicates within the 300-paper corpus and against PMC 130/433."""
    warnings: list[str] = []
    # 1) Load PMC included DOIs/titles
    pmc_included_pmcids: set[str] = set()
    for f in sorted(PMC_OUT_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("eligibility") == "include":
            pmc_included_pmcids.add(d.get("pmcid", ""))

    pmc_dois: dict[str, str] = {}
    pmc_titles: dict[str, str] = {}
    if PMC_LEDGER.exists():
        with PMC_LEDGER.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                pmcid = r.get("pmcid", "")
                if pmcid not in pmc_included_pmcids:
                    continue
                d = norm_doi(r.get("doi", ""))
                t = norm_title(r.get("title", ""))
                if d:
                    pmc_dois[d] = pmcid
                if t:
                    pmc_titles[t] = pmcid

    seen_dois: dict[str, list[str]] = defaultdict(list)
    seen_titles: dict[str, list[str]] = defaultdict(list)

    for pid, rec in sorted(records_by_id.items()):
        if rec.get("eligibility") == "exclude" and rec.get("exclusion_code") == "E4":
            continue
        d = norm_doi(rec.get("doi", ""))
        t = norm_title(rec.get("title", ""))
        if d:
            seen_dois[d].append(pid)
            if d in pmc_dois and rec.get("eligibility") == "include":
                warnings.append(f"DUPLICATE_WITH_PMC_DOI: {pid} matches included {pmc_dois[d]} (doi={d})")
        if t:
            seen_titles[t].append(pid)
            if t in pmc_titles and rec.get("eligibility") == "include":
                warnings.append(f"DUPLICATE_WITH_PMC_TITLE: {pid} matches included {pmc_titles[t]} ({rec.get('title','')[:60]})")

    for d, pids in seen_dois.items():
        if len(pids) > 1:
            warnings.append(f"WITHIN_300_DUP_DOI: {pids} share doi={d}")
    for t, pids in seen_titles.items():
        if len(pids) > 1:
            warnings.append(f"WITHIN_300_DUP_TITLE: {pids} share title")
    return warnings


def build_recall_audit_queue(records_by_id: dict[str, dict]) -> dict:
    """Scan all 300 txt_v1 files for potential false-negative fields or false exclusions."""
    queue: list[dict] = []
    for pid, rec in sorted(records_by_id.items()):
        txt_path = TXT_DIR / f"{pid}.txt"
        if not txt_path.exists():
            continue
        txt = txt_path.read_text(encoding="utf-8")
        elig = rec.get("eligibility")
        exc = rec.get("exclusion_code", "")

        if elig in ("exclude",) and exc in ("E2", "E3"):
            m_ds = EXCLUSION_RECHECK_DS.findall(txt)
            m_det = EXCLUSION_RECHECK_DET.findall(txt)
            if m_ds and m_det:
                # Extract first 3 matching lines around dataset mention
                snippets = []
                for line in txt.splitlines():
                    if EXCLUSION_RECHECK_DS.search(line):
                        snippets.append(line.strip()[:220])
                        if len(snippets) >= 5:
                            break
                queue.append(
                    {
                        "id": pid,
                        "kind": f"exclusion_recheck_{exc}",
                        "ds_hits": sorted(set(x.lower() for x in m_ds))[:6],
                        "det_hits": sorted(set(x.lower() for x in m_det))[:6],
                        "snippets": snippets,
                    }
                )
        elif elig == "include":
            missed_hits: dict[str, list[str]] = {}
            for ds in rec.get("datasets", []):
                fields = ds.get("fields", {})
                for fk, pat in RECALL_PATTERNS.items():
                    st = fields.get(fk, {}).get("status")
                    if st != "not_reported_in_paper":
                        continue
                    matches = []
                    for line in txt.splitlines():
                        if pat.search(line):
                            matches.append(line.strip()[:220])
                            if len(matches) >= 4:
                                break
                    if matches:
                        missed_hits.setdefault(f"{ds.get('dataset')}:{fk}", matches)
            if missed_hits:
                queue.append({"id": pid, "kind": "field_recall_check", "hits": missed_hits})

    payload = {
        "total_flagged": len(queue),
        "exclusion_recheck_count": sum(1 for q in queue if q["kind"].startswith("exclusion_recheck")),
        "field_recall_check_count": sum(1 for q in queue if q["kind"] == "field_recall_check"),
        "items": queue,
    }
    RECALL_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-recall", action="store_true", help="Also write recall_audit_queue_300.json")
    ap.add_argument("--allow-partial", action="store_true", help="Only validate existing JSONs instead of requiring all 300")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_ids = [r["id"] for r in manifest["records"]]
    manifest_map = {r["id"]: r for r in manifest["records"]}

    all_errors: list[str] = []
    records_by_id: dict[str, dict] = {}
    elig_counts: Counter[str] = Counter()
    exc_counts: Counter[str] = Counter()
    eval_counts: Counter[str] = Counter()
    quote_count = 0

    for pid in expected_ids:
        jp = OUT_DIR / f"{pid}.json"
        tp = TXT_DIR / f"{pid}.txt"
        if not jp.exists():
            if not args.allow_partial:
                all_errors.append(f"{pid}: missing JSON")
            continue
        errs = validate_record(pid, jp, tp, manifest_map.get(pid))
        all_errors.extend(errs)
        if not errs:
            rec = json.loads(jp.read_text(encoding="utf-8"))
            records_by_id[pid] = rec
            elig_counts[rec["eligibility"]] += 1
            if rec["eligibility"] == "exclude":
                exc_counts[rec["exclusion_code"]] += 1
            for ds in rec.get("datasets", []):
                eval_counts[ds["dataset"]] += 1
                for fk in FIELDS:
                    if ds["fields"][fk]["status"] in ("reported", "ambiguous"):
                        quote_count += 1

    dup_warnings = check_duplicates(records_by_id)
    for w in dup_warnings:
        all_errors.append(w)

    print(
        f"Validated {len(records_by_id)}/{len(expected_ids)} valid JSONs | "
        f"elig={dict(elig_counts)} | exc={dict(exc_counts)} | evals={dict(eval_counts)} | quotes={quote_count}"
    )
    print(f"Total errors/warnings: {len(all_errors)}")
    for e in all_errors[:50]:
        print("  [ERR]", e)
    if len(all_errors) > 50:
        print(f"  ... ({len(all_errors) - 50} more)")

    if args.audit_recall and records_by_id:
        rq = build_recall_audit_queue(records_by_id)
        print(
            f"Recall audit queue -> {RECALL_OUT}: total={rq['total_flagged']} "
            f"(exclusion_recheck={rq['exclusion_recheck_count']}, field_recall={rq['field_recall_check_count']})"
        )

    return 1 if all_errors else 0


if __name__ == "__main__":
    sys.exit(main())
