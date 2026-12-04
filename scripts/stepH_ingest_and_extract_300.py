#!/usr/bin/env python3
"""
Step H.1: Ingest the 300-paper expanded sample bundle zip and extract clean full text.

Source zip (pass via `--zip` or `PAPER_BUNDLE_300_ZIP`, defaults to `论文2/data_external/paper_bundle_300_20261121.zip`):
  paper_bundle_300_20261121.zip

Outputs (PDFs, extra_pdfs, txt_v1 are strictly git-ignored; manifests/CSVs are lightweight metadata):
  - 论文2/data_external/pdfs/<id>.pdf                     (300 stratified sample PDFs)
  - 论文2/data_external/extra_pdfs/<doi>.pdf + 索引.csv   (5 out-of-sample PDFs, isolated)
  - 论文2/data_external/txt_v1/<id>.txt                   (300 extracted full-text files)
  - 论文2/data_external/bundle_300_README_20261121.txt
  - 论文2/data_external/扩充抽样下载清单_已回填_300篇_20261121.csv
  - 论文2/data_external/扩充抽样下载清单_20261117.csv      (backfilled pdf_downloaded_Y_N='Y' for 300 Y rows)
  - 论文2/data_external/extraction_manifest_300.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

P2 = Path(__file__).resolve().parents[1]
DATA_EXT = P2 / "data_external"
PDF_DIR = DATA_EXT / "pdfs"
EXTRA_DIR = DATA_EXT / "extra_pdfs"
TXT_DIR = DATA_EXT / "txt_v1"
SAMPLE_CSV = DATA_EXT / "扩充抽样下载清单_20261117.csv"
BACKFILLED_OUT = DATA_EXT / "扩充抽样下载清单_已回填_300篇_20261121.csv"
README_OUT = DATA_EXT / "bundle_300_README_20261121.txt"
MANIFEST_OUT = DATA_EXT / "extraction_manifest_300.json"

DEFAULT_ZIP_PATH = Path(os.environ.get("PAPER_BUNDLE_300_ZIP") or (DATA_EXT / "paper_bundle_300_20261121.zip"))

EN_STOPWORDS = (" the ", " and ", " of ", " in ", " to ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def decode_plus29(text: str) -> str:
    """Decode legacy IEEE/ISCTT PDF font encoding shifted by -29."""
    if "\x03" in text:
        # X2228 style: space itself is encoded as \x03
        return "".join(
            chr(ord(c) + 29) if 3 <= ord(c) <= 97 and c not in "\r\n\t" else c
            for c in text
        )
    # X0975 style: literal spaces preserved
    return "".join(
        chr(ord(c) + 29) if 3 <= ord(c) <= 97 and c not in " \r\n\t" else c
        for c in text
    )


def dedup_page_lines(page_text: str) -> str:
    """Remove duplicated layered text lines on a single page (e.g. X1571) using whitespace-collapsed keys."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw_ln in page_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        key = re.sub(r"\s+", "", ln)
        if key in seen:
            continue
        seen.add(key)
        kept.append(ln)
    return "\n".join(kept)


def extract_clean_text(pdf_path: Path, paper_id: str) -> tuple[str, dict]:
    """Extract clean text page-by-page without sort=True (preserving 2-column reading order)."""
    doc = fitz.open(pdf_path)
    n_pages = len(doc)
    meta = doc.metadata or {}
    raw_pages = [page.get_text("text") for page in doc]
    doc.close()

    joined_raw = "\n".join(raw_pages)
    low_raw = joined_raw.lower()
    en_hits_raw = sum(low_raw.count(w) for w in EN_STOPWORDS)
    raw_words = len(joined_raw.split())

    special: list[str] = []
    pages = raw_pages

    # 1) Check for +29 font shift encoding
    if raw_words >= 100 and en_hits_raw < 15:
        decoded_pages = [decode_plus29(p) for p in raw_pages]
        en_hits_dec = sum("\n".join(decoded_pages).lower().count(w) for w in EN_STOPWORDS)
        if en_hits_dec > en_hits_raw * 3 and en_hits_dec >= 50:
            pages = decoded_pages
            special.append("plus29_font_shift_decoded")

    # 2) Check for heavily duplicated layered text (e.g. X1571)
    all_lines = [re.sub(r"\s+", "", ln) for p in pages for ln in p.splitlines() if ln.strip()]
    uniq_lines = len(set(all_lines))
    dup_ratio = (len(all_lines) / uniq_lines) if uniq_lines else 1.0
    if raw_words > 20000 and dup_ratio > 3.0:
        pages = [dedup_page_lines(p) for p in pages]
        special.append(f"dedup_layered_text(raw_words={raw_words},ratio={dup_ratio:.1f})")

    formatted = []
    for idx, ptxt in enumerate(pages, 1):
        formatted.append(f"=== PAGE {idx}/{n_pages} ===\n{ptxt.strip()}\n")
    full_txt = "\n".join(formatted).strip() + "\n"

    # Extract explicit date hints from page 1 + PDF metadata
    p1 = pages[0] if pages else ""
    date_matches = re.findall(
        r"(?:published(?:\s+online)?|available\s+online|first\s+online|accepted|received|date\s+of\s+publication)"
        r"[^.\n;]{0,60}",
        p1,
        flags=re.I,
    )
    info = {
        "n_pages": n_pages,
        "n_words": len(full_txt.split()),
        "en_stopword_hits": sum(full_txt.lower().count(w) for w in EN_STOPWORDS),
        "zh_chars": len(re.findall(r"[\u4e00-\u9fff]", full_txt)),
        "special_handling": special,
        "pdf_creation_date": str(meta.get("creationDate") or ""),
        "pdf_mod_date": str(meta.get("modDate") or ""),
        "page1_date_snippets": [re.sub(r"\s+", " ", m).strip() for m in date_matches[:6]],
    }
    return full_txt, info


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest the 300-paper expanded bundle zip.")
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP_PATH, help="Path to paper_bundle_300_20261121.zip")
    args = ap.parse_args()
    zip_path = args.zip
    if zip_path.is_dir() and (zip_path / "paper_bundle_300_20261121.zip").is_file():
        zip_path = zip_path / "paper_bundle_300_20261121.zip"
    if not zip_path.exists():
        raise SystemExit(f"[FAIL] Source zip not found: {zip_path} (pass --zip /path/to/paper_bundle_300_20261121.zip)")
    if not SAMPLE_CSV.exists():
        raise SystemExit(f"[FAIL] Sample list not found: {SAMPLE_CSV}")

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)

    with SAMPLE_CSV.open(encoding="utf-8-sig", newline="") as fh:
        sample_reader = csv.DictReader(fh)
        sample_fieldnames = list(sample_reader.fieldnames or [])
        sample_rows = list(sample_reader)

    y_rows = [r for r in sample_rows if r.get("in_initial_sample") == "Y"]
    y_ids = {r["id"] for r in y_rows}
    if len(y_ids) != 300:
        raise SystemExit(f"[FAIL] Expected 300 in_initial_sample=Y rows, got {len(y_ids)}")

    backfilled_meta: dict[str, dict] = {}
    extracted_pdfs: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as z:
        # 1) README & backfilled checklist
        README_OUT.write_bytes(z.read("fightforpaper/README.txt"))
        chk_bytes = z.read("fightforpaper/download_checklist_300_backfilled_20261121.csv")
        BACKFILLED_OUT.write_bytes(chk_bytes)
        chk_rows = list(csv.DictReader(io.StringIO(chk_bytes.decode("utf-8-sig"))))
        for r in chk_rows:
            backfilled_meta[r["id"]] = r

        # 2) Extract 300 PDFs -> data_external/pdfs/
        zip_pdfs = {
            info.filename.split("/")[-1][:-4]: info
            for info in z.infolist()
            if info.filename.startswith("fightforpaper/paper2_pdfs/") and info.filename.endswith(".pdf")
        }
        if set(zip_pdfs) != y_ids:
            raise SystemExit(
                f"[FAIL] PDF ID mismatch! Missing={sorted(y_ids - set(zip_pdfs))}, "
                f"Extra={sorted(set(zip_pdfs) - y_ids)}"
            )

        for pid, info in sorted(zip_pdfs.items()):
            data = z.read(info.filename)
            if not data.startswith(b"%PDF-"):
                raise SystemExit(f"[FAIL] {pid}.pdf missing %PDF- header")
            out_pdf = PDF_DIR / f"{pid}.pdf"
            out_pdf.write_bytes(data)
            extracted_pdfs.append(pid)

        # 3) Extract 5 extra_pdfs -> data_external/extra_pdfs/ (strictly isolated)
        for info in z.infolist():
            if not info.filename.startswith("fightforpaper/extra_pdfs/") or info.is_dir():
                continue
            fname = info.filename.split("/")[-1]
            raw = z.read(info.filename)
            if fname.endswith(".csv"):
                # Decode mojibake entry name to 索引.csv in clean UTF-8-SIG
                (EXTRA_DIR / "索引.csv").write_text(raw.decode("utf-8-sig"), encoding="utf-8-sig")
            else:
                (EXTRA_DIR / fname).write_bytes(raw)

    # 4) Backfill pdf_downloaded_Y_N='Y' in 扩充抽样下载清单_20261117.csv
    for r in sample_rows:
        if r.get("in_initial_sample") == "Y":
            r["pdf_downloaded_Y_N"] = "Y"
    with SAMPLE_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sample_fieldnames)
        w.writeheader()
        w.writerows(sample_rows)

    # 5) Extract clean text for all 300 PDFs and write manifest
    manifest_records: list[dict] = []
    stratum_counts: Counter[str] = Counter()
    low_words: list[tuple[str, int]] = []
    garbled: list[tuple[str, int]] = []

    for r in sorted(y_rows, key=lambda x: x["id"]):
        pid = r["id"]
        pdf_path = PDF_DIR / f"{pid}.pdf"
        txt_path = TXT_DIR / f"{pid}.txt"
        txt, tinfo = extract_clean_text(pdf_path, pid)
        txt_path.write_text(txt, encoding="utf-8")

        if tinfo["n_words"] < 300:
            low_words.append((pid, tinfo["n_words"]))
        if tinfo["en_stopword_hits"] < 15:
            garbled.append((pid, tinfo["en_stopword_hits"]))

        low_txt = txt.lower()
        mentions_neu = bool(
            re.search(
                r"\bneu[-\s]?det\b|\bneu[-\s]?cls\b|\bneu\s+(?:surface|steel|hot|defect|dataset|database)\b|northeastern university",
                low_txt,
            )
        )
        mentions_gc10 = bool(re.search(r"\bgc10[-\s]?det\b|\bgc10\b", low_txt))

        bm = backfilled_meta.get(pid, {})
        doi = (r.get("doi_url") or "").replace("https://doi.org/", "").strip()
        notes = r.get("notes") or ""
        stratum = r.get("stratum") or ""
        stratum_counts[stratum] += 1

        manifest_records.append(
            {
                "id": pid,
                "doi": doi,
                "doi_url": r.get("doi_url") or "",
                "stratum": stratum,
                "stratum_rank": int(r["stratum_rank"]),
                "stratum_size": int(r["stratum_size"]),
                "batch": r.get("batch") or "",
                "publisher": r.get("publisher") or "",
                "publisher_detail": bm.get("出版社细分") or "",
                "journal": r.get("journal") or "",
                "year": r.get("year") or "",
                "title": r.get("title") or "",
                "access_guess": r.get("access_guess") or "",
                "screen_decision": r.get("screen_decision") or "",
                "screen_reason": r.get("screen_reason") or "",
                "source_db": r.get("source_db") or "",
                "notes": notes,
                "needs_online_date_check": ("无在线日期" in notes) or (str(r.get("year")) == "2026"),
                "pdf_bytes": pdf_path.stat().st_size,
                "pdf_sha256": sha256_bytes(pdf_path.read_bytes()),
                "txt_sha256": sha256_bytes(txt.encode("utf-8")),
                "mentions_neu": mentions_neu,
                "mentions_gc10": mentions_gc10,
                **tinfo,
            }
        )

    summary = {
        "source_zip": "paper_bundle_300_20261121.zip",
        "total_pdfs": len(manifest_records),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "low_words_lt_300": low_words,
        "garbled_en_hits_lt_15": garbled,
        "zh_gt_100": [
            {"id": m["id"], "zh_chars": m["zh_chars"], "journal": m["journal"]}
            for m in manifest_records
            if m["zh_chars"] > 100
        ],
        "special_handling_records": [
            {"id": m["id"], "special_handling": m["special_handling"], "n_words": m["n_words"]}
            for m in manifest_records
            if m["special_handling"]
        ],
        "mentions_neu_count": sum(m["mentions_neu"] for m in manifest_records),
        "mentions_gc10_count": sum(m["mentions_gc10"] for m in manifest_records),
        "mentions_either_count": sum(m["mentions_neu"] or m["mentions_gc10"] for m in manifest_records),
        "needs_online_date_check_count": sum(m["needs_online_date_check"] for m in manifest_records),
        "records": manifest_records,
    }
    MANIFEST_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Extracted {len(extracted_pdfs)} PDFs -> {PDF_DIR}")
    print(f"Strata: {dict(sorted(stratum_counts.items()))}")
    print(f"Total words: {sum(m['n_words'] for m in manifest_records):,}")
    print(f"Low-word (<300): {low_words}")
    print(f"Garbled (<15 EN stopwords): {garbled}")
    print(f"Special handling: {summary['special_handling_records']}")
    print(f"Chinese (>100 chars): {summary['zh_gt_100']}")
    print(f"Mentions NEU={summary['mentions_neu_count']}, GC10={summary['mentions_gc10_count']}, Either={summary['mentions_either_count']}")
    print(f"Manifest written -> {MANIFEST_OUT}")
    if low_words or garbled:
        print("[WARN] Quality flags found!")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
