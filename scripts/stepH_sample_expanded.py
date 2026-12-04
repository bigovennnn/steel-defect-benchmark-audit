"""Draw a fixed-seed stratified random sample from the T005 expansion download list (2026-11-17).

Frame: the active rows of data_external/扩充下载清单_20261117.csv (rows marked batch "撤回" are left out;
2,369 records after merging the Scopus cited-by exports and screening titles and abstracts).
Strata: publisher (IEEE, Elsevier, Springer Nature, MDPI, and all other publishers pooled as Other). Allocation: proportional to stratum size, so the
sample is self-weighting and pooled rates need no weights. Within each stratum every record gets a
random rank; the first n_h ranks form the initial sample. If too few sampled papers turn out eligible
at full text, extend every stratum by the same fraction, taking the next ranks in order, so the sample
stays a simple random sample within each stratum and stays proportional.

    python scripts/stepH_sample_expanded.py            # n = 300
    python scripts/stepH_sample_expanded.py --n 200
"""
import csv, random, sys
from collections import defaultdict
from pathlib import Path

P2 = Path(__file__).resolve().parents[1]
FRAME = P2 / "data_external" / "扩充下载清单_20261117.csv"
OUT = P2 / "data_external" / "扩充抽样下载清单_20261117.csv"
SEED = 20261117
MAIN = {"IEEE", "Elsevier", "Springer Nature", "MDPI"}


def main():
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 300
    rows = [r for r in csv.DictReader(open(FRAME, encoding="utf-8-sig")) if r["batch"] != "撤回"]
    strata = defaultdict(list)
    for r in rows:
        strata[r["publisher"] if r["publisher"] in MAIN else "Other"].append(r)
    total = len(rows)
    # largest-remainder rounding so the allocations sum to n exactly
    raw = {k: n * len(v) / total for k, v in strata.items()}
    alloc = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - alloc[k], reverse=True)[: n - sum(alloc.values())]:
        alloc[k] += 1
    rng = random.Random(SEED)
    out = []
    for k in sorted(strata):
        recs = sorted(strata[k], key=lambda r: r["id"])
        rng.shuffle(recs)
        for rank, r in enumerate(recs, 1):
            out.append(dict(r, stratum=k, stratum_size=len(recs), stratum_rank=rank,
                            in_initial_sample="Y" if rank <= alloc[k] else ""))
    out.sort(key=lambda r: (r["in_initial_sample"] != "Y", r["stratum_rank"], r["stratum"]))
    cols = ["id", "in_initial_sample", "stratum", "stratum_rank", "stratum_size", "batch", "doi_url", "title",
            "publisher", "journal", "year", "access_guess", "screen_decision", "screen_reason", "source_db",
            "pdf_downloaded_Y_N", "notes"]
    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    print("seed", SEED, "n", n, "allocation", alloc)
    for k in sorted(strata):
        s = [r for r in out if r["stratum"] == k and r["in_initial_sample"] == "Y"]
        print(k, len(strata[k]), "->", len(s), "batch1", sum(r["batch"] == "1" for r in s), "batch2",
              sum(r["batch"] == "2" for r in s), "open access", sum(r["access_guess"].startswith("开放") for r in s))


if __name__ == "__main__":
    main()
