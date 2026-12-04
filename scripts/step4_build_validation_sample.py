#!/usr/bin/env python3
"""
Build the reduced human validation-sample package for the literature audit (board tasks T004 / T018).

Supports both the legacy PMC-only mode (`--corpus pmc`) and the unified combined mode
(`--corpus combined`, default after T020) spanning BOTH the 130 Europe PMC Open-Access papers
(`out_v2/`) and the 300 stratified expanded-sample papers (`out_expanded_300/`), so human
coauthors perform ONE unified blind pass in a single self-contained offline HTML workbench.

Design (all selection is deterministic by SHA-256 of "<seed>|<key>"):
  Part A  random sample drawn per corpus: default 30 PMC + 30 Expanded (= 60 evaluations)
  Part B  census of EVERY evaluation across both corpora whose model label is `reported`
          or `ambiguous` on any rare field in {F03, F04, F12, F13}
  Part C  title/abstract screening check: 25 excluded + 5 controls from PMC screening ledger,
          plus 25 excluded (E1/E2/E3) + 5 controls (include_ft) from the expanded screening
          ledger (= 60 records total)

Strict blindness:
  - Coders see Part A and Part B as one shuffled list ordered by hashed paper ID and cannot
    distinguish random from rare-field census items.
  - `validation_workbench.html` NEVER embeds any model label (`reported`/`ambiguous`/
    `not_reported_in_paper`), `in_random`, `in_census`, `is_control`, or screening codes.
  - Pre-extracted mAP@0.5 pairs are intentionally displayed for arithmetic/table verification.

Outputs (`docs/coding_v1/human_validation_sample/`):
  validation_workbench.html     single-file zero-dependency offline workbench
  sample_manifest.json          sampling metadata & input SHA-256 hashes (no LLM labels)
  answer_key_llm.json           model labels for reconciliation (do NOT open before coding ends)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
CODING_PMC_DIR = ROOT_DIR / "docs" / "coding_v1" / "out_v2"
CODING_EXP_DIR = ROOT_DIR / "docs" / "coding_v1" / "out_expanded_300"
XML_DIR = ROOT_DIR / "docs" / "fulltext_v1" / "xml"
TXT_EXP_DIR = ROOT_DIR / "data_external" / "txt_v1"
RAW_EXP_DIR = ROOT_DIR / "data_external" / "raw"

DELTAS_PMC_CSV = ROOT_DIR / "results" / "step4_claimed_deltas_182.csv"
DELTAS_EXP_CSV = ROOT_DIR / "results" / "step4_claimed_deltas_expanded_300.csv"

SCREEN_PMC_CSV = ROOT_DIR / "docs" / "screening_title_abstract_v1.csv"
ABSTRACT_PMC_CSV = ROOT_DIR / "docs" / "europepmc_combined_screening.csv"
SCREEN_EXP_CSV = ROOT_DIR / "docs" / "外部检索包_20261111" / "扩充题录筛选台账_20261117.csv"

OUT_DIR = ROOT_DIR / "docs" / "coding_v1" / "human_validation_sample"

DATASETS = {"NEU-DET", "GC10-DET"}
FIELDS = ["F03", "F04", "F07", "F08", "F12", "F13", "F14"]
RARE_FIELDS = ["F03", "F04", "F12", "F13"]
DEFAULT_SEED = 20261122

KW_PRIMARY = [
    "split", "ratio", "train", "validation", "val set", "test set", "fold",
    "seed", "deterministic", "duplicate", "deduplicat", "hash", "leakage",
    "repeat", "independent run", "runs", "standard deviation", "mean ±", "mean±",
    "github", "gitlab", "zenodo", "figshare", "huggingface", "code availability",
    "data availability", "available upon", "weights", "checkpoint", "best.pt",
]


def sha_rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def dir_sha256(path: Path, pattern: str) -> str:
    h = hashlib.sha256()
    for f in sorted(path.glob(pattern)):
        h.update(f.name.encode("utf-8"))
        h.update(f.read_bytes())
    return h.hexdigest()


def load_xml_context_fn():
    """Reuse the paragraph/table extractor of the full Core-6 workbench."""
    src = Path(__file__).resolve().parent / "step4_build_core6_dual_coding_app.py"
    spec = importlib.util.spec_from_file_location("core6_app", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_xml_context


def extract_txt_context(txt_path: Path, max_snips: int = 10, max_chars_per_snip: int = 850) -> dict:
    """Compact keyword-ranked paragraph & table/caption extractor for expanded PDF txt_v1 files."""
    if not txt_path.exists():
        return {"snippets": "", "tables": []}
    raw = txt_path.read_text(encoding="utf-8", errors="ignore").replace("\x00", "")
    raw = re.sub(r"\xad\s*\n\s*", "", raw).replace("\xad", "")
    lines = raw.splitlines()

    # Build normalized paragraphs separated by blank lines or === PAGE headers
    paras: list[str] = []
    cur: list[str] = []
    cur_page = ""
    for ln in lines:
        s = ln.strip()
        if s.startswith("=== PAGE "):
            if cur:
                paras.append((f"[{cur_page}] " if cur_page else "") + " ".join(cur))
                cur = []
            cur_page = s.strip("= ").strip()
            continue
        if not s:
            if cur:
                paras.append((f"[{cur_page}] " if cur_page else "") + " ".join(cur))
                cur = []
            continue
        # Join soft line-wrap hyphens when next line starts lowercase
        if cur and cur[-1].endswith("-") and s and s[0].islower():
            cur[-1] = cur[-1][:-1] + s
        else:
            cur.append(s)
    if cur:
        paras.append((f"[{cur_page}] " if cur_page else "") + " ".join(cur))

    hits = []
    seen = set()
    # If a page had no blank lines (>1200 chars), split into ~400-750 char sentence chunks so pages are never skipped
    chunks: list[str] = []
    for p in paras:
        clean = re.sub(r"\s+", " ", p).strip()
        if len(clean) <= 1200:
            chunks.append(clean)
        else:
            sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", clean)
            buf = ""
            for st in sents:
                if len(buf) + len(st) + 1 <= 750:
                    buf = (buf + " " + st).strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = st[:850]
            if buf:
                chunks.append(buf)

    for idx, clean in enumerate(chunks):
        if not (35 <= len(clean) <= 1800) or clean in seen:
            continue
        low = clean.lower()
        score = sum(1 for k in KW_PRIMARY if k in low)
        if score >= 1:
            seen.add(clean)
            hits.append((score, idx, clean[:max_chars_per_snip]))

    hits.sort(key=lambda x: (-x[0], x[1]))
    snippets = "\n\n".join(h[2] for h in hits[:max_snips])

    # Extract up to 4 compact table/caption blocks related to detection results or settings
    table_blocks = []
    seen_lbl = set()
    for i, ln in enumerate(lines):
        m = re.match(r"^(Table\s+(?:[IVXLC]+|\d+)\b.*)$", ln.strip(), re.I)
        if not m:
            continue
        lbl_cap = m.group(1)[:180]
        if lbl_cap in seen_lbl:
            continue
        seen_lbl.add(lbl_cap)
        block_lines = [ln.strip() for ln in lines[i : min(len(lines), i + 16)] if ln.strip()]
        block_txt = " ".join(block_lines).lower()
        rel = sum(2 for k in ("map", "ap50", "ap@0.5", "neu", "gc10", "epoch", "batch", "ablation", "baseline", "yolo") if k in block_txt)
        rows = [[c[:45] for c in re.split(r"\s{2,}|\t+", bl)[:10]] for bl in block_lines[:12]]
        table_blocks.append((rel, i, {"label": lbl_cap.split(".")[0][:32], "caption": lbl_cap, "rows": rows}))

    table_blocks.sort(key=lambda x: (-x[0], x[1]))
    return {"snippets": snippets, "tables": [t[2] for t in table_blocks[:4]]}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_doi(s: str) -> str:
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (s or "").strip().lower()).rstrip(".")


def norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def load_expanded_raw_abstracts() -> tuple[dict[str, str], dict[str, str]]:
    doi_abs: dict[str, str] = {}
    title_abs: dict[str, str] = {}
    if not RAW_EXP_DIR.exists():
        return doi_abs, title_abs
    for p in sorted(RAW_EXP_DIR.glob("*.csv")):
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                ab = (r.get("Abstract") or "").strip()
                if not ab:
                    continue
                d = norm_doi(r.get("DOI") or "")
                t = norm_title(r.get("Document Title") or r.get("Title") or "")
                if d:
                    doi_abs.setdefault(d, ab)
                if t:
                    title_abs.setdefault(t, ab)
    for p in sorted(RAW_EXP_DIR.glob("*.ris")):
        cur: dict[str, str] = {}
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("ER  -"):
                ab = (cur.get("AB") or "").strip()
                if ab:
                    d = norm_doi(cur.get("DO") or "")
                    t = norm_title(cur.get("TI") or cur.get("T1") or "")
                    if d:
                        doi_abs.setdefault(d, ab)
                    if t:
                        title_abs.setdefault(t, ab)
                cur = {}
            elif len(line) >= 6 and line[2:6] == "  - ":
                tag, val = line[:2], line[6:].strip()
                cur[tag] = (cur.get(tag, "") + " " + val).strip()
    return doi_abs, title_abs


def load_pmc_evaluations() -> list[dict]:
    evals = []
    for f in sorted(CODING_PMC_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("eligibility") != "include":
            continue
        for ds in d.get("datasets", []):
            if ds.get("dataset") not in DATASETS:
                continue
            evals.append({
                "corpus": "PMC",
                "key": f"{f.stem}|{ds['dataset']}",
                "coding_file": f.name,
                "paper_id": d["pmcid"],
                "pmcid": d["pmcid"],
                "stratum": "PMC-OA",
                "publisher": "PMC-OA",
                "dataset": ds["dataset"],
                "fields": ds.get("fields", {}),
                "main_result": ds.get("main_result", {}),
                "meta_fallback": {},
            })
    return evals


def load_expanded_evaluations() -> list[dict]:
    evals = []
    if not CODING_EXP_DIR.exists():
        return evals
    for f in sorted(CODING_EXP_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("eligibility") != "include":
            continue
        pid = d["id"]
        for ds in d.get("datasets", []):
            if ds.get("dataset") not in DATASETS:
                continue
            evals.append({
                "corpus": "Expanded",
                "key": f"{pid}|{ds['dataset']}",
                "coding_file": f.name,
                "paper_id": pid,
                "pmcid": pid,  # backward-compat alias for sorting/display
                "stratum": d.get("stratum", ""),
                "publisher": d.get("publisher", ""),
                "dataset": ds["dataset"],
                "fields": ds.get("fields", {}),
                "main_result": ds.get("main_result", {}),
                "meta_fallback": {
                    "title": d.get("title", ""),
                    "year": d.get("year", ""),
                    "journal": d.get("journal", ""),
                    "doi": d.get("doi", ""),
                },
            })
    return evals


def build(
    corpus_mode: str,
    n_random_pmc: int,
    n_random_exp: int,
    n_screen_pmc: int,
    n_controls_pmc: int,
    n_screen_exp: int,
    n_controls_exp: int,
    seed: int,
) -> dict:
    pmc_evals = load_pmc_evaluations()
    exp_evals = load_expanded_evaluations() if corpus_mode == "combined" else []
    evals = pmc_evals + exp_evals
    if not pmc_evals:
        raise SystemExit(f"No included PMC evaluations found under {CODING_PMC_DIR}")
    if corpus_mode == "combined" and not exp_evals:
        raise SystemExit(f"No included Expanded evaluations found under {CODING_EXP_DIR}")

    ranked_pmc = sorted(pmc_evals, key=lambda e: sha_rank(seed, e["key"]))
    random_keys = {e["key"] for e in ranked_pmc[:n_random_pmc]}
    if corpus_mode == "combined":
        ranked_exp = sorted(exp_evals, key=lambda e: sha_rank(seed, e["key"]))
        random_keys |= {e["key"] for e in ranked_exp[:n_random_exp]}

    census_keys = {
        e["key"] for e in evals
        if any(e["fields"].get(fc, {}).get("status") in {"reported", "ambiguous"} for fc in RARE_FIELDS)
    }
    chosen = [e for e in evals if e["key"] in random_keys | census_keys]

    # Shuffle by paper_id so both datasets of the same paper stay adjacent while hiding corpus/sampling arm order.
    paper_rank: dict[str, str] = {}
    for e in chosen:
        paper_rank.setdefault(e["paper_id"], sha_rank(seed, "paper|" + e["paper_id"]))
    chosen.sort(key=lambda e: (paper_rank[e["paper_id"]], e["dataset"]))

    pmc_meta = {r.get("pmcid", ""): r for r in load_csv(ABSTRACT_PMC_CSV) if r.get("pmcid")}
    deltas_pmc = {(r.get("coding_file", ""), r.get("dataset", "")): r for r in load_csv(DELTAS_PMC_CSV)}
    deltas_exp = {(r.get("coding_file", ""), r.get("dataset", "")): r for r in load_csv(DELTAS_EXP_CSV)}

    extract_xml_context = load_xml_context_fn()
    ctx_cache: dict[str, dict] = {}
    missing_xml: list[str] = []
    missing_txt: list[str] = []

    items, key_rows, manifest_rows = [], [], []
    for i, e in enumerate(chosen, 1):
        item_id = f"V{i:03d}"
        pid = e["paper_id"]
        if e["corpus"] == "PMC":
            if pid not in ctx_cache:
                xp = XML_DIR / f"{pid}.xml"
                if not xp.exists():
                    missing_xml.append(pid)
                ctx_cache[pid] = extract_xml_context(xp)
            m = pmc_meta.get(pid, {})
            dl = deltas_pmc.get((e["coding_file"], e["dataset"]), {})
            from_img = False
        else:
            if pid not in ctx_cache:
                tp = TXT_EXP_DIR / f"{pid}.txt"
                if not tp.exists():
                    missing_txt.append(pid)
                ctx_cache[pid] = extract_txt_context(tp)
            m = e["meta_fallback"]
            dl = deltas_exp.get((e["coding_file"], e["dataset"]), {})
            from_img = bool((e.get("main_result") or {}).get("from_image_table"))

        ctx = ctx_cache[pid]
        items.append({
            "id": item_id,
            "corpus": e["corpus"],
            "paper_id": pid,
            "pmcid": pid if e["corpus"] == "PMC" else "",
            "stratum": e["stratum"],
            "publisher": e["publisher"],
            "dataset": e["dataset"],
            "title": m.get("title", ""),
            "year": m.get("year", ""),
            "journal": m.get("journal", ""),
            "doi": m.get("doi", ""),
            "baseline_model": dl.get("baseline_model", ""),
            "baseline_map50": dl.get("baseline_map50", ""),
            "proposed_model": dl.get("proposed_model", ""),
            "proposed_map50": dl.get("proposed_map50", ""),
            "delta_pp": dl.get("claimed_delta_map50_pp", ""),
            "delta_location": dl.get("location", ""),
            "delta_from_image_table": from_img,
            "snippets": ctx["snippets"],
            "tables": ctx["tables"],
        })
        key_rows.append({
            "id": item_id,
            "key": e["key"],
            "corpus": e["corpus"],
            "stratum": e["stratum"],
            "in_random": e["key"] in random_keys,
            "in_census": e["key"] in census_keys,
            "llm": {
                fc: {
                    "status": e["fields"].get(fc, {}).get("status", ""),
                    "value": e["fields"].get(fc, {}).get("value", ""),
                }
                for fc in FIELDS
            },
        })
        manifest_rows.append({
            "id": item_id,
            "key": e["key"],
            "corpus": e["corpus"],
            "paper_id": pid,
            "pmcid": e["pmcid"],
            "dataset": e["dataset"],
        })

    # Part C: screening check
    screen_pmc_rows = load_csv(SCREEN_PMC_CSV)
    abstracts_pmc = {r.get("key", ""): r for r in load_csv(ABSTRACT_PMC_CSV)}
    excl_pmc = sorted((r for r in screen_pmc_rows if r.get("decision") == "exclude"),
                      key=lambda r: sha_rank(seed, "screen|" + r["key"]))[:n_screen_pmc]
    ctrl_pmc = sorted((r for r in screen_pmc_rows if r.get("decision") == "include_ft"),
                      key=lambda r: sha_rank(seed, "control|" + r["key"]))[:n_controls_pmc]

    combined_screen_pool: list[dict] = []
    for r in excl_pmc + ctrl_pmc:
        a = abstracts_pmc.get(r["key"], {})
        combined_screen_pool.append({
            "corpus": "PMC",
            "key": r["key"],
            "title": r.get("title", ""),
            "year": r.get("year", ""),
            "journal": a.get("journal", ""),
            "doi": r.get("doi", ""),
            "abstract": a.get("abstract", ""),
            "llm_decision": r.get("decision", ""),
            "llm_code": r.get("code", ""),
            "is_control": r.get("decision") != "exclude",
        })

    n_exp_pop_excluded = 0
    if corpus_mode == "combined" and (n_screen_exp > 0 or n_controls_exp > 0):
        doi_abs, title_abs = load_expanded_raw_abstracts()
        exp_ledger = load_csv(SCREEN_EXP_CSV)
        for idx_l, r in enumerate(exp_ledger, 1):
            r["_exp_key"] = f"EXP_SCR|{norm_doi(r.get('doi','')) or norm_title(r.get('title',''))[:40]}|{idx_l:04d}"
        exp_excluded_all = [r for r in exp_ledger if r.get("decision") in {"exclude_E1", "exclude_E2", "exclude_E3"}]
        n_exp_pop_excluded = len(exp_excluded_all)
        excl_exp = sorted(exp_excluded_all, key=lambda r: sha_rank(seed, "exp_screen|" + r["_exp_key"]))[:n_screen_exp]
        ctrl_exp_all = [r for r in exp_ledger if r.get("decision") == "include_ft"]
        ctrl_exp = sorted(ctrl_exp_all, key=lambda r: sha_rank(seed, "exp_control|" + r["_exp_key"]))[:n_controls_exp]
        for r in excl_exp + ctrl_exp:
            d_n = norm_doi(r.get("doi", ""))
            t_n = norm_title(r.get("title", ""))
            ab = doi_abs.get(d_n) or title_abs.get(t_n) or ""
            dec = r.get("decision", "")
            code = dec.replace("exclude_", "") if dec.startswith("exclude_") else ""
            combined_screen_pool.append({
                "corpus": "Expanded",
                "key": r["_exp_key"],
                "title": r.get("title", ""),
                "year": r.get("year", ""),
                "journal": f"{r.get('publisher', '')} | {r.get('venue', '')}".strip(" |"),
                "doi": d_n or r.get("doi", ""),
                "abstract": ab if ab else "(SpringerLink 等原始导出不含摘要，当轮按题名排除；请点击 DOI 链接核对原文标题/摘要)",
                "llm_decision": "exclude" if dec.startswith("exclude_") else dec,
                "llm_code": code,
                "is_control": dec == "include_ft",
            })

    mixed_screen = sorted(combined_screen_pool, key=lambda r: sha_rank(seed, "mix|" + r["key"]))
    screen_items, screen_key = [], []
    for i, r in enumerate(mixed_screen, 1):
        sid = f"S{i:03d}"
        screen_items.append({
            "id": sid,
            "corpus": r["corpus"],
            "title": r["title"],
            "year": r["year"],
            "journal": r["journal"],
            "doi": r["doi"],
            "abstract": r["abstract"],
        })
        screen_key.append({
            "id": sid,
            "corpus": r["corpus"],
            "key": r["key"],
            "llm_decision": r["llm_decision"],
            "llm_code": r["llm_code"],
            "is_control": r["is_control"],
        })

    inputs = {
        "out_v2_sha256": dir_sha256(CODING_PMC_DIR, "*.json"),
        "out_expanded_300_sha256": dir_sha256(CODING_EXP_DIR, "*.json") if corpus_mode == "combined" else "",
        "screening_pmc_csv_sha256": file_sha256(SCREEN_PMC_CSV),
        "screening_exp_csv_sha256": file_sha256(SCREEN_EXP_CSV) if corpus_mode == "combined" else "",
        "deltas_pmc_csv_sha256": file_sha256(DELTAS_PMC_CSV),
        "deltas_exp_csv_sha256": file_sha256(DELTAS_EXP_CSV) if corpus_mode == "combined" else "",
    }
    package_id = hashlib.sha256(json.dumps(
        {
            "corpus_mode": corpus_mode,
            "seed": seed,
            "n_random_pmc": n_random_pmc,
            "n_random_exp": n_random_exp,
            "items": [r["key"] for r in manifest_rows],
            "screen": [r["key"] for r in screen_key],
            **inputs,
        },
        sort_keys=True,
    ).encode("utf-8")).hexdigest()[:12]

    manifest = {
        "package_id": package_id,
        "corpus_mode": corpus_mode,
        "seed": seed,
        "population_evaluations": len(evals),
        "population_papers": len({e["paper_id"] for e in evals}),
        "population_by_corpus": {
            "PMC": {"evaluations": len(pmc_evals), "papers": len({e["paper_id"] for e in pmc_evals})},
            "Expanded": {"evaluations": len(exp_evals), "papers": len({e["paper_id"] for e in exp_evals})},
        },
        "n_random_requested": n_random_pmc + (n_random_exp if corpus_mode == "combined" else 0),
        "n_random": len(random_keys),
        "n_random_by_corpus": {
            "PMC": sum(1 for r in key_rows if r["in_random"] and r["corpus"] == "PMC"),
            "Expanded": sum(1 for r in key_rows if r["in_random"] and r["corpus"] == "Expanded"),
        },
        "n_census": len(census_keys),
        "n_census_by_corpus": {
            "PMC": sum(1 for r in key_rows if r["in_census"] and r["corpus"] == "PMC"),
            "Expanded": sum(1 for r in key_rows if r["in_census"] and r["corpus"] == "Expanded"),
        },
        "n_overlap_random_and_census": len(random_keys & census_keys),
        "n_items": len(items),
        "n_items_by_corpus": {
            "PMC": sum(1 for r in key_rows if r["corpus"] == "PMC"),
            "Expanded": sum(1 for r in key_rows if r["corpus"] == "Expanded"),
        },
        "n_item_papers": len({r["paper_id"] for r in manifest_rows}),
        "fields": FIELDS,
        "rare_fields_for_census": RARE_FIELDS,
        "population_model_positive": {
            fc: sum(1 for e in evals if e["fields"].get(fc, {}).get("status") in {"reported", "ambiguous"})
            for fc in RARE_FIELDS
        },
        "population_model_positive_by_corpus": {
            "PMC": {fc: sum(1 for e in pmc_evals if e["fields"].get(fc, {}).get("status") in {"reported", "ambiguous"}) for fc in RARE_FIELDS},
            "Expanded": {fc: sum(1 for e in exp_evals if e["fields"].get(fc, {}).get("status") in {"reported", "ambiguous"}) for fc in RARE_FIELDS},
        },
        "screening_population_excluded": sum(1 for r in screen_pmc_rows if r.get("decision") == "exclude") + n_exp_pop_excluded,
        "n_screen_excluded_sampled": len(excl_pmc) + (n_screen_exp if corpus_mode == "combined" else 0),
        "n_screen_controls": len(ctrl_pmc) + (n_controls_exp if corpus_mode == "combined" else 0),
        "missing_xml": sorted(set(missing_xml)),
        "missing_txt": sorted(set(missing_txt)),
        "inputs": inputs,
        "items": manifest_rows,
        "screening_items": [{"id": r["id"], "corpus": r["corpus"], "key": r["key"]} for r in screen_key],
    }
    answer_key = {
        "package_id": package_id,
        "corpus_mode": corpus_mode,
        "note": "Model labels. Do not open before both coders have exported.",
        "items": key_rows,
        "screening": screen_key,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "sample_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "answer_key_llm.json").write_text(json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "validation_workbench.html").write_text(render_html(items, screen_items, package_id), encoding="utf-8")
    return manifest


def render_html(items: list[dict], screen_items: list[dict], package_id: str) -> str:
    payload_items = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    payload_screen = json.dumps(screen_items, ensure_ascii=False).replace("</", "<\\/")
    return (
        HTML_TEMPLATE
        .replace("__ITEMS__", payload_items)
        .replace("__SCREEN__", payload_screen)
        .replace("__PACKAGE_ID__", package_id)
        .replace("__N_ITEMS__", str(len(items)))
        .replace("__N_SCREEN__", str(len(screen_items)))
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>论文2 文献编码人工校验样本（PMC + 扩充 300 篇合并版）</title>
<style>
  :root { --bg:#f4f6f9; --card:#fff; --navy:#16324f; --teal:#0f766e; --amber:#b45309; --slate:#475569; --red:#b91c1c; --border:#dbe2ea; --muted:#5b6878; }
  * { box-sizing:border-box; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; margin:0; background:var(--bg); color:#1e293b; line-height:1.5; }
  header { position:sticky; top:0; z-index:50; background:var(--navy); color:#fff; padding:10px 16px; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; }
  .tabs { display:flex; gap:6px; margin-top:8px; flex-wrap:wrap; }
  .tab { border:1px solid rgba(255,255,255,.3); background:rgba(255,255,255,.08); color:#e2e8f0; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; font-weight:600; }
  .tab.on { background:#fff; color:var(--navy); }
  button.b { border:none; padding:6px 11px; border-radius:6px; cursor:pointer; font-weight:600; font-size:12.5px; background:#e0f2fe; color:#0c4a6e; }
  button.b.go { background:#14b8a6; color:#042f2e; }
  button.b.warn { background:#fee2e2; color:#7f1d1d; }
  .bar { background:#fff; border-bottom:1px solid var(--border); padding:8px 16px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .wrap { max-width:1100px; margin:14px auto; padding:0 12px 80px; }
  .card { background:var(--card); border:1px solid var(--border); border-left:4px solid var(--border); border-radius:8px; padding:12px 14px; margin-bottom:12px; }
  .card.done { border-left-color:var(--teal); }
  .meta { font-size:12.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .ttl { font-size:15px; font-weight:700; color:var(--navy); margin:4px 0 8px; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11px; font-weight:700; background:#e0e7ff; color:#3730a3; }
  .tag.c-pmc { background:#ccfbf1; color:#115e59; }
  .tag.c-exp { background:#f3e8ff; color:#6b21a8; }
  .snip { background:#f8fafc; border-left:3px solid #3b82f6; padding:8px 12px; font-size:12px; white-space:pre-wrap; max-height:220px; overflow-y:auto; margin:8px 0; color:#334155; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:8px; margin-top:8px; }
  .fld { border:1px solid var(--border); border-radius:6px; padding:8px 10px; background:#fcfcfd; }
  .fld h4 { margin:0 0 2px; font-size:12.5px; }
  .fld p { margin:0 0 6px; font-size:11.5px; color:var(--muted); }
  .pills { display:flex; gap:4px; flex-wrap:wrap; }
  .pill { border:1px solid #cbd5e1; background:#fff; color:#334155; padding:4px 8px; border-radius:5px; cursor:pointer; font-size:11.5px; }
  .pill.s-reported { background:var(--teal); color:#fff; border-color:var(--teal); font-weight:700; }
  .pill.s-ambiguous { background:#d97706; color:#fff; border-color:#d97706; font-weight:700; }
  .pill.s-not_reported_in_paper { background:var(--slate); color:#fff; border-color:var(--slate); font-weight:700; }
  .pill.s-on { background:#1d4ed8; color:#fff; border-color:#1d4ed8; font-weight:700; }
  input[type=text], select, textarea { font-size:12.5px; padding:5px 8px; border:1px solid #cbd5e1; border-radius:5px; }
  .delta { background:#fffbeb; border:1px solid #fde68a; border-radius:6px; padding:10px; margin-top:8px; font-size:12.5px; }
  details { margin-top:8px; border:1px solid var(--border); border-radius:6px; padding:6px 10px; background:#fafafa; }
  summary { cursor:pointer; font-size:12px; font-weight:600; color:#1d4ed8; }
  table.x { border-collapse:collapse; font-size:11px; margin:6px 0; display:block; overflow-x:auto; }
  table.x td { border:1px solid #cbd5e1; padding:3px 6px; white-space:nowrap; }
  table.x tr:first-child { background:#e2e8f0; font-weight:700; }
  .kw { background:#fef08a; padding:0 2px; border-radius:2px; }
  .note { background:#eff6ff; border:1px solid #bfdbfe; border-radius:8px; padding:10px 14px; font-size:13px; margin-bottom:12px; }
  a { color:#1d4ed8; }
  code { background:#e2e8f0; padding:1px 4px; border-radius:3px; font-size:11.5px; }
</style>
</head>
<body>
<header>
  <div class="row">
    <div>
      <div style="font-size:15px;font-weight:700;">论文2 文献编码人工校验样本（合并语料版） <span style="font-weight:400;font-size:12px;">包编号 __PACKAGE_ID__</span></div>
      <div id="stats" style="font-size:12px;color:#cbd5e1;"></div>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
      <select id="coder" onchange="switchCoder(this.value)" style="font-weight:700;">
        <option value="coder1">标注者 1</option>
        <option value="coder2">标注者 2</option>
      </select>
      <button class="b go" onclick="exportBundle()">导出结果 (.json)</button>
      <button class="b" onclick="document.getElementById('imp').click()">导入继续</button>
      <input id="imp" type="file" accept=".json" style="display:none" onchange="importBundle(event)">
      <button class="b warn" onclick="resetCoder()">清空当前标注者</button>
    </div>
  </div>
  <div class="tabs">
    <button class="tab on" id="t_evals" onclick="switchTab('evals')">1. 评测条目 (__N_ITEMS__ 条, 7 个字段)</button>
    <button class="tab" id="t_screen" onclick="switchTab('screen')">2. 题录筛选复核 (__N_SCREEN__ 条)</button>
  </div>
</header>
<div class="bar">
  <input id="q" type="text" placeholder="搜索编号 / PMCID / 论文ID / 标题" oninput="render()" style="min-width:220px;flex:1;">
  <select id="cflt" onchange="render()">
    <option value="all">全部语料</option>
    <option value="PMC">仅 PMC 开放获取</option>
    <option value="Expanded">仅扩充 300 篇</option>
  </select>
  <select id="flt" onchange="render()">
    <option value="all">全部状态</option>
    <option value="todo">只看未完成</option>
  </select>
  <label style="font-size:12px;"><input type="checkbox" id="hl" checked onchange="render()"> 高亮关键词</label>
</div>
<div class="wrap">
  <div class="note" id="howto"></div>
  <div id="app"></div>
</div>
<script>
const PACKAGE_ID = "__PACKAGE_ID__";
const ITEMS = __ITEMS__;
const SCREEN = __SCREEN__;
const FIELDS = [
  ["F03", "F03 划分可重建", "公开了划分文件名单，或给出可运行的划分代码 = reported。只写比例 (如 8:1:1) 或只写种子 = not reported。"],
  ["F04", "F04 重复/近重复处理", "明确描述了对重复或近重复图像的检查或处理 = reported。不要求特定算法。"],
  ["F07", "F07 主结果所用集合", "主结果表明确写出是 val、test 还是交叉验证 = reported。称谓前后矛盾或说不清 = ambiguous。"],
  ["F08", "F08 验证集与测试集关系", "仅当能明确判断选检查点和报告指标是分开(separate)或同一集合(same_set)时选 reported；仅给出两分且未写检查点选择规则记 not reported / unclear。"],
  ["F12", "F12 随机种子", "给出了种子的具体数值 = reported。只说“固定种子”但不给数值 = ambiguous。"],
  ["F13", "F13 重复运行与离散度", "主结果做了多次运行并报告了标准差/标准误/区间/极差 = reported。只说取平均但无离散度 = ambiguous。"],
  ["F14", "F14 基线来源", "明确说明对比基线是作者重训还是抄录他文数值 = reported。下方另选具体取值。"]
];
const STATUS = [["reported","已报告"],["ambiguous","含糊"],["not_reported_in_paper","未报告"]];
const VALUES = { F08: [["separate","分开"],["same_set","同一集合"],["unclear","无法判断"]],
                 F14: [["rerun","作者重训"],["copied","抄录他文"],["mixed","两者都有"],["unclear","无法判断"]] };
const DELTA_VERDICT = [["correct","提取正确"],["wrong_baseline","基线选错"],["wrong_number","数值有误"],["no_baseline","文中无可比基线"],["unsure","不确定"]];
const SCREEN_DEC = [["include_ft","应送全文"],["exclude_E1","排除 E1 非原始研究"],["exclude_E2","排除 E2 无边界框检测"],["exclude_E3","排除 E3 未用 NEU/GC10"],["exclude_E6","排除 E6 非英文"],["unclear_ft","摘要不足以判断"]];

let tab = "evals";
let coder = localStorage.getItem("p2val_coder") || "coder1";
document.getElementById("coder").value = coder;
const skey = c => `p2val_${PACKAGE_ID}_${c}`;
const blank = () => ({evals:{}, screen:{}});
let state = JSON.parse(localStorage.getItem(skey(coder)) || "null") || blank();

function save() { localStorage.setItem(skey(coder), JSON.stringify(state)); stats(); }
function switchCoder(c) { coder = c; localStorage.setItem("p2val_coder", c); state = JSON.parse(localStorage.getItem(skey(c)) || "null") || blank(); render(); }
function switchTab(t) { tab = t; ["evals","screen"].forEach(k => document.getElementById("t_"+k).classList.toggle("on", k===t)); render(); }
function esc(s) { return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }
function hl(raw) {
  const h = esc(raw);
  if (!document.getElementById("hl").checked) return h;
  return h.replace(/\b(seed|split|ratio|train\w*|val|validation|test|duplicat\w*|dedup\w*|hash|leakage|repeat\w*|runs?|standard deviation|github|zenodo|figshare|baseline|retrain\w*|reproduc\w*|checkpoint|best)\b/gi, '<span class="kw">$1</span>');
}
function ev(id) { if (!state.evals[id]) state.evals[id] = {}; return state.evals[id]; }
function sc(id) { if (!state.screen[id]) state.screen[id] = {}; return state.screen[id]; }
function setE(id, k, v, rerender) { ev(id)[k] = v; save(); if (rerender) render(); }
function setS(id, k, v, rerender) { sc(id)[k] = v; save(); if (rerender) render(); }
function pick(btn, kind, id, k, v, cls) {
  (kind === "E" ? ev(id) : sc(id))[k] = v; save();
  btn.parentElement.querySelectorAll("button.pill").forEach(b => { b.className = "pill"; });
  btn.className = "pill " + cls;
  const it = (kind === "E" ? ITEMS : SCREEN).find(x => x.id === id);
  btn.closest(".card").classList.toggle("done", kind === "E" ? evalDone(it) : screenDone(it));
}
function evalDone(it) {
  const s = state.evals[it.id] || {};
  return FIELDS.every(f => s[f[0]]) && (!s.F08 || s.F08 === "not_reported_in_paper" || s.F08_value)
      && (!s.F14 || s.F14 === "not_reported_in_paper" || s.F14_value) && !!s.delta_verdict;
}
function screenDone(it) { return !!(state.screen[it.id] || {}).decision; }
function stats() {
  const a = ITEMS.filter(evalDone).length, b = SCREEN.filter(screenDone).length;
  document.getElementById("stats").textContent = `当前: ${coder === "coder1" ? "标注者 1" : "标注者 2"} | 评测条目 ${a}/${ITEMS.length} | 题录筛选 ${b}/${SCREEN.length}`;
}
function tables(tbs) {
  if (!tbs || !tbs.length) return "";
  return tbs.map(tb => `<details><summary>${esc(tb.label)} ${esc(tb.caption)}</summary><table class="x">${tb.rows.map(r => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table></details>`).join("");
}
function renderEvals() {
  const q = document.getElementById("q").value.toLowerCase(), flt = document.getElementById("flt").value, cflt = document.getElementById("cflt").value;
  document.getElementById("howto").innerHTML =
    "<b>填写规则</b>：每条先打开全文（PMC 点公开全文链接；扩充 300 篇可点 DOI 链接或在本地配套 PDF 文件夹打开对应 <code>Xxxxx.pdf</code>），按论文原文独立判断，下方摘录与表格仅作定位辅助。" +
    "两位标注者各自独立完成并点右上角「导出结果 (.json)」；填完前不要互相讨论，也不要打开 <code>answer_key_llm.json</code>。";
  return ITEMS.filter(it => {
    if (cflt !== "all" && it.corpus !== cflt) return false;
    if (flt === "todo" && evalDone(it)) return false;
    return !q || (it.id + " " + it.paper_id + " " + it.stratum + " " + it.title).toLowerCase().includes(q);
  }).map(it => {
    const s = state.evals[it.id] || {};
    const flds = FIELDS.map(([fc, name, guide]) => {
      const pills = STATUS.map(([v, lbl]) => `<button class="pill ${s[fc]===v ? "s-"+v : ""}" onclick="pick(this,'E','${it.id}','${fc}','${v}','s-${v}')">${lbl}</button>`).join("");
      let extra = "";
      if (VALUES[fc]) extra = `<div class="pills" style="margin-top:6px;"><span style="font-size:11.5px;color:#5b6878;">取值:</span>` +
        VALUES[fc].map(([v, lbl]) => `<button class="pill ${s[fc+"_value"]===v ? "s-on" : ""}" onclick="pick(this,'E','${it.id}','${fc}_value','${v}','s-on')">${lbl}</button>`).join("") + `</div>`;
      return `<div class="fld"><h4>${name}</h4><p>${guide}</p><div class="pills">${pills}</div>${extra}
        <input type="text" style="width:100%;margin-top:6px;" placeholder="依据位置 (节/表/页)，可选" value="${esc(s[fc+"_loc"]||"")}" onchange="setE('${it.id}','${fc}_loc',this.value)"></div>`;
    }).join("");
    const dv = DELTA_VERDICT.map(([v, lbl]) => `<button class="pill ${s.delta_verdict===v ? "s-on" : ""}" onclick="pick(this,'E','${it.id}','delta_verdict','${v}','s-on')">${lbl}</button>`).join("");
    const hasDelta = it.delta_pp !== "" && it.delta_pp != null;
    const corpusBadge = it.corpus === "PMC"
      ? `<span class="tag c-pmc">PMC 开放获取</span>`
      : `<span class="tag c-exp">扩充样本 (${esc(it.stratum || "非PMC")})</span>`;
    const fullLink = it.corpus === "PMC"
      ? `<a href="https://pmc.ncbi.nlm.nih.gov/articles/${esc(it.pmcid)}/" target="_blank" rel="noopener">${esc(it.pmcid)} 全文</a>`
      : `<a href="../../data_external/pdfs/${esc(it.paper_id)}.pdf" target="_blank" rel="noopener">本地 PDF: <code>${esc(it.paper_id)}.pdf</code></a>`;
    return `<div class="card ${evalDone(it) ? "done" : ""}">
      <div class="meta"><b>${it.id}</b>${corpusBadge}<span class="tag">${esc(it.dataset)}</span><span>${esc(it.year)}</span><span>${esc(it.journal)}</span>
        ${fullLink}
        ${it.doi ? `<a href="https://doi.org/${esc(it.doi)}" target="_blank" rel="noopener">DOI</a>` : ""}</div>
      <div class="ttl">${esc(it.title)}</div>
      <details><summary>原文关键词段落摘录 (仅供定位)</summary><div class="snip">${hl(it.snippets || "(未提取到摘录，请直接看全文)")}</div></details>
      ${tables(it.tables)}
      <div class="grid">${flds}</div>
      <div class="delta"><b>提升值核对</b> (在 ${esc(it.dataset)} 上)：
        ${hasDelta ? `程序提取为 基线 <b>${esc(it.baseline_model)}</b> ${esc(it.baseline_map50)} → 所提 <b>${esc(it.proposed_model)}</b> ${esc(it.proposed_map50)}，Δ = <b>${esc(it.delta_pp)} pp</b>${it.delta_location ? "，位置 " + esc(it.delta_location) : ""}。`
                   : "程序未提取到可比基线。"}
        ${it.delta_from_image_table ? `<div style="color:#b45309;font-size:11.5px;margin-top:4px;">提示：该文结果表在 PDF 中以嵌入图片存储，纯文本摘录中不含表内数值，请直接对照原文 PDF 表格核对。</div>` : ""}
        <div class="pills" style="margin-top:6px;">${dv}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
          <input type="text" placeholder="更正后的基线 mAP@0.5" value="${esc(s.delta_base||"")}" onchange="setE('${it.id}','delta_base',this.value)">
          <input type="text" placeholder="更正后的所提 mAP@0.5" value="${esc(s.delta_prop||"")}" onchange="setE('${it.id}','delta_prop',this.value)">
          <input type="text" style="flex:1;min-width:200px;" placeholder="备注" value="${esc(s.notes||"")}" onchange="setE('${it.id}','notes',this.value)">
        </div></div>
    </div>`;
  }).join("");
}
function renderScreen() {
  const q = document.getElementById("q").value.toLowerCase(), flt = document.getElementById("flt").value, cflt = document.getElementById("cflt").value;
  document.getElementById("howto").innerHTML =
    "<b>填写规则</b>：只看标题和摘要，按编码手册第 2 节判断这条记录应否送全文评估。" +
    "纳入条件：原始研究，且至少一项实验在 NEU-DET 或 GC10-DET 上训练并评估边界框检测器。摘要没提数据集但其他条件符合时选“摘要不足以判断”。";
  return SCREEN.filter(it => {
    if (cflt !== "all" && it.corpus !== cflt) return false;
    if (flt === "todo" && screenDone(it)) return false;
    return !q || (it.id + " " + it.title + " " + it.journal).toLowerCase().includes(q);
  }).map(it => {
    const s = state.screen[it.id] || {};
    const pills = SCREEN_DEC.map(([v, lbl]) => `<button class="pill ${s.decision===v ? "s-on" : ""}" onclick="pick(this,'S','${it.id}','decision','${v}','s-on')">${lbl}</button>`).join("");
    const ctag = it.corpus === "PMC" ? `<span class="tag c-pmc">PMC</span>` : `<span class="tag c-exp">扩充台账</span>`;
    return `<div class="card ${screenDone(it) ? "done" : ""}">
      <div class="meta"><b>${it.id}</b>${ctag}<span>${esc(it.year)}</span><span>${esc(it.journal)}</span>${it.doi ? `<a href="https://doi.org/${esc(it.doi)}" target="_blank" rel="noopener">DOI</a>` : ""}</div>
      <div class="ttl">${esc(it.title)}</div>
      <div class="snip" style="max-height:none;">${hl(it.abstract || "(无摘要)")}</div>
      <div class="pills">${pills}</div>
      <input type="text" style="width:100%;margin-top:6px;" placeholder="备注，可选" value="${esc(s.notes||"")}" onchange="setS('${it.id}','notes',this.value)">
    </div>`;
  }).join("");
}
function render() { document.getElementById("app").innerHTML = tab === "evals" ? renderEvals() : renderScreen(); stats(); }
function exportBundle() {
  const blob = new Blob([JSON.stringify({package_id: PACKAGE_ID, coder, exported_at: new Date().toISOString(), state}, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = `validation_bundle_${coder}.json`; a.click();
}
function importBundle(e) {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    try {
      const d = JSON.parse(rd.result);
      if (d.package_id !== PACKAGE_ID) { document.getElementById("stats").textContent = "导入失败：包编号不一致"; return; }
      coder = d.coder || coder; document.getElementById("coder").value = coder;
      localStorage.setItem("p2val_coder", coder);
      state = Object.assign(blank(), d.state || {}); save(); render();
    } catch (err) { document.getElementById("stats").textContent = "导入失败：文件不是有效的 JSON"; }
  };
  rd.readAsText(f); e.target.value = "";
}
let resetArmed = 0;
function resetCoder() {
  const now = Date.now();
  if (now - resetArmed > 4000) { resetArmed = now; document.getElementById("stats").textContent = "再点一次“清空当前标注者”确认 (4 秒内)"; return; }
  state = blank(); save(); render();
}
render();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", choices=["combined", "pmc"], default="combined", help="combined (PMC+Expanded, default) or pmc-only")
    ap.add_argument("--n-random", type=int, default=40, help="random evaluations when --corpus pmc")
    ap.add_argument("--n-screen", type=int, default=50, help="PMC excluded screening records when --corpus pmc")
    ap.add_argument("--n-controls", type=int, default=10, help="PMC included controls when --corpus pmc")
    ap.add_argument("--n-random-pmc", type=int, default=30, help="random PMC evaluations when --corpus combined")
    ap.add_argument("--n-random-exp", type=int, default=30, help="random Expanded evaluations when --corpus combined")
    ap.add_argument("--n-screen-pmc", type=int, default=25)
    ap.add_argument("--n-controls-pmc", type=int, default=5)
    ap.add_argument("--n-screen-exp", type=int, default=25)
    ap.add_argument("--n-controls-exp", type=int, default=5)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    if args.corpus == "pmc":
        m = build("pmc", args.n_random, 0, args.n_screen, args.n_controls, 0, 0, args.seed)
    else:
        m = build(
            "combined",
            args.n_random_pmc,
            args.n_random_exp,
            args.n_screen_pmc,
            args.n_controls_pmc,
            args.n_screen_exp,
            args.n_controls_exp,
            args.seed,
        )

    print(f"Package {m['package_id']} ({m['corpus_mode']}) written to {OUT_DIR}")
    print(f"  Population: {m['population_evaluations']} evaluations in {m['population_papers']} papers ({m['population_by_corpus']})")
    print(f"  Part A random: {m['n_random']} ({m['n_random_by_corpus']}) | Part B census: {m['n_census']} ({m['n_census_by_corpus']}) | overlap: {m['n_overlap_random_and_census']}")
    print(f"  Items to code: {m['n_items']} evaluations ({m['n_items_by_corpus']}) in {m['n_item_papers']} papers x {len(FIELDS)} fields")
    print(f"  Part C screening: {m['n_screen_excluded_sampled']} excluded + {m['n_screen_controls']} controls")
    wb = OUT_DIR / "validation_workbench.html"
    print(f"  Workbench HTML size: {wb.stat().st_size / 1024:.1f} KB")
    if m["missing_xml"]:
        print(f"  [WARN] XML missing for {len(m['missing_xml'])} PMC papers: {', '.join(m['missing_xml'][:8])}")
    if m["missing_txt"]:
        print(f"  [WARN] TXT missing for {len(m['missing_txt'])} Expanded papers: {', '.join(m['missing_txt'][:8])}")


if __name__ == "__main__":
    main()
