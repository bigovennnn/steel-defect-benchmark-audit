"""Fig. 3: Dual-cohort comparative PRISMA 2020 flow diagram (Main PMC Census vs. External Stratified Sample)."""
import json
from pathlib import Path
from matplotlib.patches import Polygon
from style_jim import *

_P2 = Path(__file__).resolve().parents[2]


def _load_json(candidates: list[Path]) -> dict:
    for p in candidates:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"None of {[str(p) for p in candidates]} exist")


_REC = _load_json([_P2 / "results" / "step4_prisma_flow_reconciliation.json"])
_ROLLUP = _load_json([
    _P2 / "docs" / "coding_v1" / "rollup_20261103.json",
    _P2 / "audit_data" / "rollup_20261103.json",
])
_EXT = _load_json([_P2 / "results" / "stepH_expanded_cohort_manuscript_stats.json"])

# Main corpus counts (verified against step4_prisma_flow_reconciliation.json + rollup_20261103.json)
_M_META = _ROLLUP["metadata"]
assert int(_REC["identification"]) == 433
assert int(_REC["title_abstract_excluded"]) == 237
assert int(_REC["fulltext_retrieval_sought"]) == 196
assert int(_REC["records_outside_successful_xml_set"]) == 61
assert int(_REC["fulltext_assessed"]) == 135
assert int(_M_META["included_papers"]) == 130
assert int(_M_META["total_evaluations"]) == 181

MAIN = dict(
    id_n=int(_REC["identification"]),
    scr_n=int(_REC["title_abstract_screened"]),
    scr_ex_n=int(_REC["title_abstract_excluded"]),
    scr_ex=[("outside steel / metal scope", 16), ("cls. / seg. only", 50), ("no NEU / GC10 eval.", 171)],
    ret_n=int(_REC["fulltext_retrieval_sought"]),
    ret_ex_n=int(_REC["records_outside_successful_xml_set"]),
    ret_ex=[("no PMC XML (E4/E5)", 59), ("XML HTTP 500 error (E5)", 2)],
    elig_n=int(_REC["fulltext_assessed"]),
    elig_ex_n=int(_M_META["excluded_papers"]),
    elig_ex=[("cls. / seg. only (E2)", 3), ("no NEU / GC10 exp. (E3)", 2)],
    inc_p=int(_M_META["included_papers"]),
    inc_e=int(_M_META["total_evaluations"]),
    inc_neu=int(_M_META["dataset_evaluation_counts"]["NEU-DET"]),
    inc_gc10=int(_M_META["dataset_evaluation_counts"]["GC10-DET"]),
)

# External validation cohort counts (verified against stepH_expanded_cohort_manuscript_stats.json)
_EI = _EXT["identification"]
_ETA = _EI["title_abstract_decisions"]
_EFT = _EXT["full_text"]
_EEX = _EFT["exclusions"]
_EALL = _EXT["groups"]["expanded_all"]
_STR = _EXT["strata"]

EXT = dict(
    id_n=int(_EI["merged_records"]),
    rem_n=int(_ETA["dup_epmc"]) + int(_ETA["out_of_window"]),
    rem_items=[("in Europe PMC (E4)", int(_ETA["dup_epmc"])), ("after Oct 30, 2026", int(_ETA["out_of_window"]))],
    scr_n=int(_EI["merged_records"]) - int(_ETA["dup_epmc"]) - int(_ETA["out_of_window"]),
    scr_ex_n=int(_ETA["exclude_E1"]) + int(_ETA["exclude_E2"]) + int(_ETA["exclude_E3"]),
    scr_ex=[("non-original (E1)", int(_ETA["exclude_E1"])),
            ("cls. / seg. only (E2)", int(_ETA["exclude_E2"])),
            ("no NEU / GC10 eval. (E3)", int(_ETA["exclude_E3"]))],
    frame_n=int(_EI["frame_size"]),
    sample_n=int(_EXT["sample_size"]),
    not_ass_n=(int(_EI["frame_size"]) - int(_EXT["sample_size"])) + int(_EEX["E5"]),
    not_ass_items=[("not drawn in 300-paper sample", int(_EI["frame_size"]) - int(_EXT["sample_size"])),
                   ("wrong PDF file (E5)", int(_EEX["E5"]))],
    elig_n=int(_EFT["retrieved"]),
    elig_ex_n=int(_EEX["E2"]) + int(_EEX["E3"]) + int(_EEX["E1"]) + int(_EEX["E6"]),
    elig_ex=[("cls. / seg. only (E2)", int(_EEX["E2"])),
             ("no NEU / GC10 exp. (E3)", int(_EEX["E3"])),
             ("non-orig. / non-Eng. (E1, E6)", int(_EEX["E1"]) + int(_EEX["E6"]))],
    inc_p=int(_EALL["n_papers"]),
    inc_e=int(_EALL["n_evaluations"]),
    inc_neu=int(_EFT["evaluations"]["NEU-DET"]),
    inc_gc10=int(_EFT["evaluations"]["GC10-DET"]),
    strata=[
        ("IEEE", int(_STR["IEEE"]["frame"]), "#1B3A5C"),
        ("Springer", int(_STR["Springer Nature"]["frame"]), "#2A9D8F"),
        ("Elsevier", int(_STR["Elsevier"]["frame"]), "#4E88B8"),
        ("Other", int(_STR["Other"]["frame"]), "#8D99AE"),
        ("MDPI", int(_STR["MDPI"]["frame"]), "#D98A1F"),
    ],
)

W, H = W2, 154.0
fig, ax = canvas(W, H)

# Column geometry (all in mm inside 174 x 154)
XR = 1.6          # left stage rail x
WR = 7.4          # left stage rail width
XA = 10.6         # Track (a) x
WA = 79.4         # Track (a) width (10.6 .. 90.0)
XDIV = 91.9       # vertical separator
XB = 93.8         # Track (b) x
WB = 78.8         # Track (b) width (93.8 .. 172.6)

# Vertical coordinates (top-down layout; H=154mm fits comfortably inside LaTeX [t] float)
Y_HDR, H_HDR = 142.6, 9.8
Y_ID, H_ID = 130.2, 10.6
Y_ID_SUB, H_ID_SUB = 115.8, 12.6
Y_SCR, H_SCR = 103.2, 10.6
Y_SCR_SUB, H_SCR_SUB = 85.8, 15.6
Y_RET, H_RET = 59.4, 24.4     # taller stage for sampling funnel in (b)
Y_RET_SUB, H_RET_SUB = 45.0, 12.6
Y_ELIG, H_ELIG = 32.4, 10.6
Y_ELIG_SUB, H_ELIG_SUB = 15.0, 15.6
Y_INC, H_INC = 1.6, 11.4      # bottom included summary

# Subtle vertical divider between cohorts
ax.plot([XDIV, XDIV], [1.5, Y_HDR + H_HDR], color=C["grid"], lw=0.9, ls="--", zorder=1)

# Left vertical stage rail (shared across both tracks)
PHASES = [
    ("Ident.", Y_ID_SUB, Y_ID + H_ID, C["blue_m"], C["navy"]),
    ("Screening", Y_SCR_SUB, Y_SCR + H_SCR, C["blue_m"], C["navy"]),
    ("Retrieval /\nSample", Y_RET_SUB, Y_RET + H_RET, C["teal_m"], "#1D685F"),
    ("Eligibility", Y_ELIG_SUB, Y_ELIG + H_ELIG, C["blue_m"], C["navy"]),
    ("Included", Y_INC, Y_INC + H_INC, C["navy"], "white"),
]
for lab, y0, y1, fc_p, tc_p in PHASES:
    box(ax, XR, y0, WR, y1 - y0, fc=fc_p, ec="none", r=1.4, z=2)
    txt(ax, XR + WR / 2, (y0 + y1) / 2, lab, size=8.0 if lab != "Included" else 7.4, weight="bold", color=tc_p, rotation=90)

# Cohort headers
box(ax, XA, Y_HDR, WA, H_HDR, fc=C["navy"], ec="none", r=1.5, z=2)
txt(ax, XA + 3.0, Y_HDR + H_HDR - 3.0, "(a)  Main Corpus: Europe PMC OA Census", size=8.4, weight="bold", color="white", ha="left")
txt(ax, XA + 3.0, Y_HDR + 2.7, "Full-text JATS XML programmatic audit", size=8.0, color="#C9D6E5", ha="left")

box(ax, XB, Y_HDR, WB, H_HDR, fc="#1D685F", ec="none", r=1.5, z=2)
txt(ax, XB + 3.0, Y_HDR + H_HDR - 3.0, "(b)  External Cohort: 4-Database Sample", size=8.4, weight="bold", color="white", ha="left")
txt(ax, XB + 3.0, Y_HDR + 2.7, "Publisher PDFs + Scopus citation records", size=8.0, color="#CFECE8", ha="left")


def draw_main_node(x, y, w, h, title, sub, n_val, accent_ec, pill_fc, pill_tc):
    box(ax, x, y, w, h, fc="white", ec=accent_ec, lw=0.85, r=1.4, z=2)
    box(ax, x, y, 1.8, h, fc=accent_ec, ec="none", r=0.4, z=3)
    txt(ax, x + 3.4, y + h - 3.2, title, size=8.3, weight="bold", ha="left", z=5)
    txt(ax, x + 3.4, y + 3.0, sub, size=8.0, color=C["mute"], ha="left", z=5)
    pw = 22.0
    box(ax, x + w - pw - 2.0, y + 2.0, pw, h - 4.0, fc=pill_fc, ec="none", r=1.2, z=3)
    txt(ax, x + w - pw / 2 - 2.0, y + h / 2, f"n = {n_val:,}", size=8.2, weight="bold", color=pill_tc, z=5)


def draw_attrition_card(x, y, w, h, title, n_val, items, arrow_x, y_parent_bot, accent_col):
    sub_x = x + 6.5
    sub_w = w - 6.5
    # Branch elbow from vertical flow trunk
    ym = y + h / 2
    ax.plot([arrow_x, sub_x - 0.5], [ym, ym], color=C["line"], lw=0.85, zorder=2)
    box(ax, sub_x, y, sub_w, h, fc=C["bg"], ec=C["line"], lw=0.65, r=1.3, z=2)
    txt(ax, sub_x + 2.6, y + h - 2.8, title, size=8.0, weight="bold", ha="left", z=5)
    txt(ax, sub_x + sub_w - 2.4, y + h - 2.8, f"n = {n_val:,}", size=8.0, weight="bold", color=accent_col, ha="right", z=5)
    ax.plot([sub_x + 2.4, sub_x + sub_w - 2.4], [y + h - 5.1] * 2, color=C["grid"], lw=0.65, zorder=3)
    n_it = len(items)
    top_y = y + h - 7.3
    bot_y = y + 2.0
    step = min(3.7, (top_y - bot_y) / max(n_it - 1, 1)) if n_it > 1 else 0.0
    for idx_i, (lab, cnt) in enumerate(items):
        yy = top_y - idx_i * step
        txt(ax, sub_x + 2.6, yy, lab, size=8.0, color=C["mute"], ha="left", z=5)
        txt(ax, sub_x + sub_w - 2.4, yy, f"{cnt:,}", size=8.0, color=C["ink"], ha="right", z=5)
    if n_it == 2 and "wrong PDF file" in items[1][0]:
        sep_y = top_y - 0.5 * step
        ax.plot([sub_x + 2.4, sub_x + sub_w - 2.4], [sep_y, sep_y], color=C["grid"], lw=0.6, ls=":", zorder=3)


def draw_included_card(x, y, w, h, papers, evals, neu, gc10, bg_col, pill_col):
    box(ax, x, y, w, h, fc=bg_col, ec="none", r=1.6, z=2)
    txt(ax, x + 3.0, y + h - 3.4, "Included studies", size=8.3, weight="bold", color="white", ha="left", z=5)
    txt(ax, x + 3.0, y + 3.1, f"n = {papers:,} papers", size=8.1, color="#DCE7F2", ha="left", z=5)
    px0 = x + 31.5
    gap_p = 1.6
    pw = (x + w - 2.4 - px0 - 2 * gap_p) / 3.0
    for idx_p, (val, lab) in enumerate([(evals, "evals"), (neu, "NEU"), (gc10, "GC10")]):
        px = px0 + idx_p * (pw + gap_p)
        box(ax, px, y + 1.6, pw, h - 3.2, fc=pill_col, ec="none", r=1.1, z=3)
        txt(ax, px + pw / 2, y + h - 3.6, f"{val:,}", size=8.3, weight="bold", color="white", z=5)
        txt(ax, px + pw / 2, y + 3.1, lab, size=8.0, color="#DCE7F2", z=5)


# ==================== TRACK (a): MAIN CORPUS ====================
AX_TRUNK = XA + 3.2
# Vertical flow spine running through Track (a)
ax.plot([AX_TRUNK, AX_TRUNK], [Y_INC + H_INC + 0.4, Y_ID], color=C["blue"], lw=1.05, zorder=1)
for y_dst in (Y_SCR + H_SCR, Y_RET + H_RET, Y_ELIG + H_ELIG, Y_INC + H_INC):
    arrow(ax, (AX_TRUNK, y_dst + 2.2), (AX_TRUNK, y_dst + 0.2), color=C["blue"], lw=1.0, head=3.6, z=4)

draw_main_node(XA, Y_ID, WA, H_ID, "Records identified", "Europe PMC (3 queries)", MAIN["id_n"],
               C["blue"], C["blue_l"], C["navy"])
# Aligned pre-screening parity pill
ax.plot([AX_TRUNK, XA + 6.5], [Y_ID_SUB + H_ID_SUB / 2] * 2, color=C["line"], lw=0.85, zorder=2)
box(ax, XA + 6.5, Y_ID_SUB + 1.8, WA - 6.5, H_ID_SUB - 3.6, fc=C["bg"], ec=C["grid"], lw=0.7, r=1.2, z=2)
txt(ax, XA + 6.5 + (WA - 6.5) / 2, Y_ID_SUB + H_ID_SUB / 2,
    "DOI-deduplicated at query merge (0 removed pre-screen)", size=8.0, color=C["mute"], z=5)

draw_main_node(XA, Y_SCR, WA, H_SCR, "Records screened", "title and abstract", MAIN["scr_n"],
               C["blue"], C["blue_l"], C["navy"])
draw_attrition_card(XA, Y_SCR_SUB, WA, H_SCR_SUB, "Excluded at screening", MAIN["scr_ex_n"], MAIN["scr_ex"],
                    AX_TRUNK, Y_SCR, C["navy"])

# Stage 3 in Track (a): Retrieval card aligned with Stage 3 funnel height
box(ax, XA, Y_RET, WA, H_RET, fc="white", ec=C["blue"], lw=0.85, r=1.4, z=2)
box(ax, XA, Y_RET, 1.8, H_RET, fc=C["blue"], ec="none", r=0.4, z=3)
txt(ax, XA + 3.6, Y_RET + H_RET - 4.0, "Reports sought for retrieval", size=8.3, weight="bold", ha="left", z=5)
txt(ax, XA + 3.6, Y_RET + H_RET - 8.4, "Full-text JATS XML census", size=8.0, color=C["mute"], ha="left", z=5)
box(ax, XA + WA - 24.0, Y_RET + H_RET - 9.8, 22.0, 7.6, fc=C["blue_l"], ec="none", r=1.2, z=3)
txt(ax, XA + WA - 13.0, Y_RET + H_RET - 6.0, f"n = {MAIN['ret_n']:,}", size=8.3, weight="bold", color=C["navy"], z=5)
# Mini census methodology summary box inside Y_RET
box(ax, XA + 3.6, Y_RET + 2.0, WA - 5.6, 10.6, fc=C["bg"], ec=C["grid"], lw=0.65, r=1.1, z=3)
txt(ax, XA + 3.6 + (WA - 5.6) / 2, Y_RET + 9.1, "135 of 137 PMC XMLs retrieved", size=8.0, weight="bold", color=C["navy"], z=5)
txt(ax, XA + 3.6 + (WA - 5.6) / 2, Y_RET + 4.6, "2 PMCIDs failed with HTTP 500 server errors", size=8.0, color=C["mute"], z=5)

draw_attrition_card(XA, Y_RET_SUB, WA, H_RET_SUB, "Not retrieved as XML", MAIN["ret_ex_n"], MAIN["ret_ex"],
                    AX_TRUNK, Y_RET, C["navy"])

draw_main_node(XA, Y_ELIG, WA, H_ELIG, "Reports assessed", "full-text JATS XML", MAIN["elig_n"],
               C["blue"], C["blue_l"], C["navy"])
draw_attrition_card(XA, Y_ELIG_SUB, WA, H_ELIG_SUB, "Excluded at full text", MAIN["elig_ex_n"], MAIN["elig_ex"],
                    AX_TRUNK, Y_ELIG, C["navy"])

draw_included_card(XA, Y_INC, WA, H_INC, MAIN["inc_p"], MAIN["inc_e"], MAIN["inc_neu"], MAIN["inc_gc10"],
                   C["navy"], "#305884")


# ==================== TRACK (b): EXTERNAL VALIDATION COHORT ====================
BX_TRUNK = XB + 3.2
ax.plot([BX_TRUNK, BX_TRUNK], [Y_INC + H_INC + 0.4, Y_ID], color=C["teal"], lw=1.05, zorder=1)
for y_dst in (Y_SCR + H_SCR, Y_RET + H_RET, Y_ELIG + H_ELIG, Y_INC + H_INC):
    arrow(ax, (BX_TRUNK, y_dst + 2.2), (BX_TRUNK, y_dst + 0.2), color=C["teal"], lw=1.0, head=3.6, z=4)

draw_main_node(XB, Y_ID, WB, H_ID, "Records identified", "4 publisher & Scopus searches", EXT["id_n"],
               C["teal"], C["teal_l"], "#1D685F")
draw_attrition_card(XB, Y_ID_SUB, WB, H_ID_SUB, "Removed pre-screen", EXT["rem_n"], EXT["rem_items"],
                    BX_TRUNK, Y_ID, "#1D685F")

draw_main_node(XB, Y_SCR, WB, H_SCR, "Records screened", "title and abstract", EXT["scr_n"],
               C["teal"], C["teal_l"], "#1D685F")
draw_attrition_card(XB, Y_SCR_SUB, WB, H_SCR_SUB, "Excluded at screening", EXT["scr_ex_n"], EXT["scr_ex"],
                    BX_TRUNK, Y_SCR, "#1D685F")

# Stage 3 in Track (b): Distinctive Stratified Sampling Funnel Card
box(ax, XB, Y_RET, WB, H_RET, fc="white", ec=C["teal"], lw=0.85, r=1.4, z=2)
box(ax, XB, Y_RET, 1.8, H_RET, fc=C["teal"], ec="none", r=0.4, z=3)
txt(ax, XB + 3.5, Y_RET + H_RET - 3.3, "Eligible sampling frame", size=8.3, weight="bold", ha="left", z=5)
box(ax, XB + WB - 24.5, Y_RET + H_RET - 6.0, 22.5, 5.0, fc=C["teal_l"], ec="none", r=1.1, z=3)
txt(ax, XB + WB - 13.25, Y_RET + H_RET - 3.5, f"n = {EXT['frame_n']:,}", size=8.1, weight="bold", color="#1D685F", z=5)

# 5-stratum proportional bar inside Stage 3
bar_x, bar_y, bar_w, bar_h = XB + 3.6, Y_RET + 14.3, WB - 5.6, 3.6
cur_x = bar_x
tot_f = sum(s[1] for s in EXT["strata"])
for s_lab, s_cnt, s_col in EXT["strata"]:
    seg_w = bar_w * (s_cnt / tot_f)
    box(ax, cur_x, bar_y, seg_w, bar_h, fc=s_col, ec="white", lw=0.6, r=0.2, z=4)
    cur_x += seg_w

# 2-line crisp legend below bar (always >= 8 pt, zero overlap)
txt(ax, XB + 3.6, Y_RET + 11.7, "IEEE 40% · Springer 18% · Elsevier 17%", size=8.0, color=C["ink"], ha="left", z=5)
txt(ax, XB + 3.6, Y_RET + 8.4, "Other 18% · MDPI 7%  (12.3–12.7% draw)", size=8.0, color=C["mute"], ha="left", z=5)

# Funnel trapezoid collar -> Stratified sample box
fx_c = XB + WB / 2 + 1.0
trap = Polygon([(bar_x + 12.0, Y_RET + 6.7), (bar_x + bar_w - 12.0, Y_RET + 6.7),
                (fx_c + 18.0, Y_RET + 5.0), (fx_c - 18.0, Y_RET + 5.0)],
               closed=True, fc=C["teal_m"], ec="none", zorder=3)
ax.add_patch(trap)
box(ax, XB + 3.6, Y_RET + 1.0, WB - 5.6, 4.2, fc=C["teal_l"], ec=C["teal"], lw=0.65, r=1.0, z=4)
txt(ax, XB + 3.6 + (WB - 5.6) / 2, Y_RET + 3.1,
    f"Stratified random sample drawn: n = {EXT['sample_n']:,}", size=8.0, weight="bold", color="#1D685F", z=5)

draw_attrition_card(XB, Y_RET_SUB, WB, H_RET_SUB, "Reports not assessed", EXT["not_ass_n"], EXT["not_ass_items"],
                    BX_TRUNK, Y_RET, "#1D685F")

draw_main_node(XB, Y_ELIG, WB, H_ELIG, "Reports assessed", "publisher PDF full text", EXT["elig_n"],
               C["teal"], C["teal_l"], "#1D685F")
draw_attrition_card(XB, Y_ELIG_SUB, WB, H_ELIG_SUB, "Excluded at full text", EXT["elig_ex_n"], EXT["elig_ex"],
                    BX_TRUNK, Y_ELIG, "#1D685F")

draw_included_card(XB, Y_INC, WB, H_INC, EXT["inc_p"], EXT["inc_e"], EXT["inc_neu"], EXT["inc_gc10"],
                   "#1D685F", "#2A8579")

save(fig, "fig02_prisma")
print("Saved dual-cohort fig02_prisma.pdf and .png")
