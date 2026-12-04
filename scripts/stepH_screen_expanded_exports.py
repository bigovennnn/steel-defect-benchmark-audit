"""Screen the publisher full-text exports for the T005 literature expansion (2026-11-17).

Reads the IEEE Xplore CSV, ScienceDirect RIS and SpringerLink CSV full-text exports and the
Scopus cited-by CSV exports (seed papers C1-C3) in data_external/raw/, merges them into one
record per DOI, removes records already in the Europe PMC ledger and records
published online after the search cut-off, applies the title/abstract rules of
coding manual v1.0 section 2, and writes

  docs/外部检索包_20261111/扩充题录筛选台账_<date>.csv   every record with its decision
  data_external/扩充下载清单_<date>.csv                 records to fetch in full text

Decisions: include_ft (abstract names NEU-DET/GC10 and the study detects defects),
unclear_ft (detection or defect study, dataset not named or no abstract),
exclude_E1/E2/E3, dup_epmc, out_of_window. When an abstract is available and it has no
detection, localisation or bounding-box word, the record is excluded as E2 (defect
classification, recognition or segmentation only) or E3 (no defect word either); review titles
are E1. A record found only through Scopus cited-by (it cites a seed paper but matched no
full-text search) whose title, abstract and keywords name no defect and no dataset is E3. Hand-reviewed exclusions, and the records kept for full text despite these rules
(key "KEEP"), come from
docs/外部检索包_20261111/扩充题录人工判定_20261117.json (DOI -> title), made by
Claude after reading every title flagged by the keyword rules; they are not
re-derived here. Screening is model-assisted and must be disclosed as such.

    python scripts/stepH_screen_expanded_exports.py            # writes outputs
    python scripts/stepH_screen_expanded_exports.py --check    # recompute and compare counts only
"""
import csv, datetime, glob, json, re, sys
from collections import Counter
from pathlib import Path

csv.field_size_limit(10**9)
P2 = Path(__file__).resolve().parents[1]
RAW = P2 / "data_external" / "raw"
PKG = P2 / "docs" / "外部检索包_20261111"
LEDGER = P2 / "docs" / "europepmc_combined_screening.csv"
MANUAL = PKG / "扩充题录人工判定_20261117.json"
TAG = "20261117"
CUTOFF = datetime.date(2026, 10, 30)

OA_VENUES = {
    "IEEE Access", "Scientific Reports", "Nature Communications", "Complex & Intelligent Systems",
    "Journal of King Saud University Computer and Information Sciences", "Discover Artificial Intelligence",
    "Journal of Big Data", "International Journal of Computational Intelligence Systems",
    "Alexandria Engineering Journal", "Procedia Computer Science", "Procedia CIRP",
    "Computers, Materials and Continua", "Egyptian Informatics Journal", "Array", "Systems and Soft Computing",
    "Cognitive Robotics", "International Journal of Intelligent Networks",
    "Engineering Science and Technology, an International Journal", "Measurement: Sensors",
    "Journal of Pipeline Science and Engineering", "Smart Materials in Manufacturing",
    "Journal of Advanced Joining Processes", "Heliyon", "Results in Engineering", "Manufacturing Letters",
}


def ndoi(d):
    d = (d or "").strip().lower()
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d).strip().rstrip(".")


def load_records():
    recs = []
    for f in sorted(RAW.glob("ieee_fulltext_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            recs.append(dict(source="IEEE Xplore", file=f.name, title=r["Document Title"], year=r["Publication Year"],
                             date=r["Online Date"] or r["Date Added To Xplore"], venue=r["Publication Title"],
                             doi=ndoi(r["DOI"]), abstract=r["Abstract"], keywords=r["Author Keywords"],
                             doctype=r["Document Identifier"], publisher="IEEE", license=r.get("License", "")))
    for f in sorted(RAW.glob("springer_fulltext_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            recs.append(dict(source="SpringerLink", file=f.name, title=r["Item Title"], year=r["Publication Year"], date="",
                             venue=r["Publication Title"] or r["Book Series Title"], doi=ndoi(r["Item DOI"]),
                             abstract="", keywords="", doctype=r["Content Type"], publisher="Springer Nature", license=""))
    for f in sorted(RAW.glob("sciencedirect_fulltext_*.ris")):
        cur = last = None
        for line in open(f, encoding="utf-8-sig"):
            line = line.rstrip("\r\n")
            m = re.match(r"^([A-Z][A-Z0-9])  - ?(.*)$", line)
            if m:
                k, v = m.groups()
                if k == "TY":
                    cur, last = {"KW": []}, None
                elif k == "ER" and cur is not None:
                    recs.append(dict(source="ScienceDirect", file=f.name, title=cur.get("T1", cur.get("TI", "")),
                                     year=cur.get("PY", ""), date=cur.get("DA", "").strip("/"),
                                     venue=cur.get("JO", cur.get("T2", "")), doi=ndoi(cur.get("DO", "")),
                                     abstract=cur.get("AB", ""), keywords="; ".join(cur["KW"]), doctype="JOUR",
                                     publisher="Elsevier", license=""))
                    cur = None
                elif cur is not None:
                    if k == "KW":
                        cur["KW"].append(v)
                    elif k != "AU":
                        cur[k] = v
                    last = k
            elif cur is not None and last and last not in ("AU", "KW") and line.strip():
                cur[last] = cur.get(last, "") + " " + line.strip()
    for f in sorted(RAW.glob("scopus_citedby_*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            recs.append(dict(source="Scopus", file=f.name, title=r["Title"], year=r["Year"], date="",
                             venue=r["Source title"], doi=ndoi(r["DOI"]), abstract=r["Abstract"],
                             keywords="; ".join(x for x in (r["Author Keywords"], r["Index Keywords"]) if x),
                             doctype=r["Document Type"], publisher=publisher_from_doi(ndoi(r["DOI"])),
                             license="OA" if re.search(r"Gold|Bronze", r.get("Open Access", "")) else ""))
    return merge(recs)


PREFIX = {"10.1109": "IEEE", "10.23919": "IEEE", "10.1016": "Elsevier", "10.1007": "Springer Nature",
          "10.1038": "Springer Nature", "10.1186": "Springer Nature", "10.3390": "MDPI", "10.1088": "IOP Publishing",
          "10.1117": "SPIE", "10.1080": "Taylor & Francis", "10.1145": "ACM", "10.1002": "Wiley", "10.1111": "Wiley",
          "10.1155": "Wiley", "10.1049": "IET", "10.1177": "SAGE", "10.32604": "Tech Science Press",
          "10.3233": "IOS Press", "10.1364": "Optica", "10.1115": "ASME", "10.2355": "ISIJ", "10.1063": "AIP",
          "10.1142": "World Scientific", "10.3934": "AIMS Press", "10.1051": "EDP Sciences", "10.3788": "Chinese Optics"}


def publisher_from_doi(doi):
    return PREFIX.get(doi.split("/")[0], "Other") if doi else "Other"


def merge(recs):
    """One record per DOI (or per normalised title when the DOI is missing); keep every source name,
    the first non-empty abstract, date and venue, and mark open access if any source says so."""
    out, index = [], {}
    for r in recs:
        k = r["doi"] or re.sub(r"\W+", " ", r["title"].lower()).strip()
        if k not in index:
            r = dict(r, sources=r["source"], files=r["file"])
            index[k] = r
            out.append(r)
            continue
        m = index[k]
        if r["source"] not in m["sources"].split("+"):
            m["sources"] += "+" + r["source"]
        if r["file"] not in m["files"].split("+"):
            m["files"] += "+" + r["file"]
        for f in ("abstract", "keywords", "date", "venue", "year"):
            if not m[f] and r[f]:
                m[f] = r[f]
        if r["license"] and not m["license"]:
            m["license"] = r["license"]
    return out


DS = re.compile(r"\bNEU[\s\-_]?DET\b|\bNEU[\s\-]?(surface|steel|dataset|database|data set)|\bNEU\b|\bGC[\s\-]?10\b|Northeastern University", re.I)
DEF = re.compile(r"defect|flaw|crack|scratch|inclusion|anomal|blemish|surface inspection|surface quality|corrosion|damage", re.I)
DET = re.compile(r"detect|yolo|detr\b|r-?cnn|\bssd\b|\bobject|locali[sz]|bounding|retinanet|anchor", re.I)
VIS = re.compile(r"neural|deep|learning|convolution|image|vision|visual|inspect|\bcnn\b|transformer|steel|strip|segment|yolo|detr\b|detection", re.I)
CLS = re.compile(r"classif|segmentation|retrieval|captioning|super-resolution", re.I)
REV = re.compile(r"\b(review|survey|overview|state of the art|perspectives?|challenges and opportunities|research progress|"
                 r"position paper|tutorial|bibliometric)\b", re.I)
REV_KEEP = re.compile(r"benchmark|comparative|dataset|multi-perspective", re.I)
FRONT = re.compile(r"^(front matter|keynote speaker|icce-taiwan 2024 toc)", re.I)


def pdate(s):
    for fmt in ("%d %b %Y", "%Y/%m/%d", "%Y/%m", "%Y"):
        try:
            return datetime.datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            pass
    return None


def screen(recs):
    ledger = {ndoi(r["doi"]) for r in csv.DictReader(open(LEDGER, encoding="utf-8-sig"))} - {""}
    manual = json.load(open(MANUAL, encoding="utf-8"))
    code = {doi: c for c, m in manual.items() for doi in m}
    keep_ft = {doi for doi, c in code.items() if c == "KEEP"}
    for r in recs:
        mk = r["doi"] or r["title"].strip().lower()  # manual codes use the DOI, or the lower-case title if none
        text = " ".join((r["title"], r["abstract"], r["keywords"]))
        ds, de, dt = bool(DS.search(text)), bool(DEF.search(text)), bool(DET.search(text))
        d = pdate(r["date"])
        r["pub_date"] = str(d) if d else ""
        if r["doi"] and r["doi"] in ledger:
            dec, why = "dup_epmc", "DOI 已在 Europe PMC 433 条台账"
        elif FRONT.search(r["title"]):
            dec, why = "exclude_E1", "会议前言或目录"
        elif d and d > CUTOFF and r["source"] != "SpringerLink":
            dec, why = "out_of_window", "在线日期晚于 2026-10-30"
        elif mk in code and mk not in keep_ft:
            dec = "exclude_" + code[mk]
            why = {"E1": "综述或非原始研究（人工看题名/摘要）", "E2": "只做分类、分割或表面重建（人工看题名/摘要）",
                   "E3": "与图像缺陷检测无关（人工看题名/摘要）"}[code[mk]]
        elif mk in keep_ft:
            dec, why = ("include_ft", "摘要或关键词提到 NEU/GC10 且为检测研究") if ds and dt else \
                       ("unclear_ft", "人工看题名/摘要后认为可能含检测实验，送全文")
        elif REV.search(r["title"]) and not REV_KEEP.search(r["title"]):
            dec, why = "exclude_E1", "题名显示为综述或非原始研究"
        elif de and not dt and not ds and CLS.search(r["title"]):
            dec, why = "exclude_E2", "题名显示只做分类、分割、检索或超分"
        elif r["abstract"].strip() and not dt:
            dec, why = ("exclude_E2", "摘要只讲缺陷分类、识别或分割，无检测、定位或框相关词") if de else \
                       ("exclude_E3", "摘要既无缺陷词也无检测词")
        elif r["sources"] == "Scopus" and r["abstract"].strip() and not de and not ds:
            dec, why = "exclude_E3", "只因引用种子论文命中，题名、摘要和关键词无缺陷词也无数据集名"
        elif not VIS.search(text) and not (de and dt):
            dec, why = "exclude_E3", "题录既非缺陷检测，也无图像、视觉或学习相关词"
        elif ds and dt:
            dec, why = "include_ft", "摘要或关键词提到 NEU/GC10 且为检测研究"
        else:
            dec, why = "unclear_ft", "检测或缺陷研究，摘要未提数据集或无摘要，送全文"
        r["decision"], r["reason"] = dec, why
        oa = r["venue"] in OA_VENUES or r["publisher"] == "MDPI" or r["license"].upper().startswith(("CC", "OA"))
        r["access_guess"] = "开放获取_在家可下" if oa else "订阅_需校园网"
    return recs


def main():
    recs = screen(load_records())
    counts = Counter(r["decision"] for r in recs)
    print(len(recs), dict(counts))
    if "--check" in sys.argv:
        return
    led_path = PKG / f"扩充题录筛选台账_{TAG}.csv"
    cols = ["sources", "files", "doi", "title", "venue", "year", "pub_date", "doctype", "publisher", "decision", "reason"]
    with open(led_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    keep = [r for r in recs if r["decision"] in ("include_ft", "unclear_ft")]
    keep.sort(key=lambda r: (r["decision"] != "include_ft", r["publisher"], r["access_guess"], -int(r["year"] or 0), r["title"].lower()))
    # IDs already handed out (and any download progress) stay fixed. A listed record that is still kept gets its
    # screening fields refreshed; one that a later screen excludes keeps its row, marked batch "撤回" (do not
    # download). New records are appended with the next free numbers.
    out = P2 / "data_external" / f"扩充下载清单_{TAG}.csv"
    head = ["id", "batch", "doi_url", "title", "publisher", "journal", "year", "access_guess",
            "screen_decision", "screen_reason", "source_db", "pdf_downloaded_Y_N", "notes"]
    old_rows = list(csv.DictReader(open(out, encoding="utf-8-sig"))) if out.exists() else []
    key = lambda doi, title: doi or title.strip().lower()
    by_key = {key(r["doi"], r["title"]): r for r in recs}
    kept_keys = {key(r["doi"], r["title"]) for r in keep}
    NOTE_DOI, NOTE_RETIRED = "无 DOI，请在出版社平台按题名检索", "复筛排除（2026-11-17 并入 Scopus 摘要后），不下载"
    NOTE_2026 = "无在线日期：出版社页面在线日期晚于 2026-10-30 的不下载，notes 写“超出时间窗”"

    def notes(r, retired=False):
        n = [NOTE_RETIRED] if retired else []
        if not r["doi"]:
            n.append(NOTE_DOI)
        if not retired and r["year"] == "2026" and not r["pub_date"]:
            n.append(NOTE_2026)
        return "；".join(n)

    rows, retired, moved = [], 0, 0
    for o in old_rows:
        k = key(ndoi(o["doi_url"]), o["title"])
        r = by_key[k]
        if k in kept_keys:
            b = "1" if r["decision"] == "include_ft" else "2"
            moved += b != o["batch"]
            o.update(batch=b, publisher=r["publisher"], journal=r["venue"], access_guess=r["access_guess"],
                     screen_decision=r["decision"], screen_reason=r["reason"], source_db=r["sources"], notes=notes(r))
        else:
            retired += o["batch"] != "撤回"
            o.update(batch="撤回", screen_decision=r["decision"], screen_reason=r["reason"], source_db=r["sources"],
                     notes=notes(r, retired=True))
        rows.append(o)
    seen = {key(ndoi(o["doi_url"]), o["title"]) for o in old_rows}
    new = [r for r in keep if key(r["doi"], r["title"]) not in seen]
    for n, r in enumerate(new, len(old_rows) + 1):
        rows.append(dict(id=f"X{n:04d}", batch="1" if r["decision"] == "include_ft" else "2",
                         doi_url=f"https://doi.org/{r['doi']}" if r["doi"] else "", title=r["title"],
                         publisher=r["publisher"], journal=r["venue"], year=r["year"], access_guess=r["access_guess"],
                         screen_decision=r["decision"], screen_reason=r["reason"], source_db=r["sources"],
                         pdf_downloaded_Y_N="", notes=notes(r)))
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("wrote", led_path.name, "and", out.name, f"kept {len(old_rows)} existing rows ({retired} newly retired, "
          f"{moved} moved batch), appended {len(new)}; active rows {sum(r['batch'] != '撤回' for r in rows)}")


if __name__ == "__main__":
    main()
