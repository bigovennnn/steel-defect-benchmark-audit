#!/usr/bin/env python3
"""Comprehensive Manuscript & Benchmark Consistency Verification (Paper 2 / JIM sn-jnl)."""
import json
import os
import re
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
MANUSCRIPT_DIR = ROOT_DIR / "manuscript"
TEX_PATH = MANUSCRIPT_DIR / "main.tex"
BIB_PATH = MANUSCRIPT_DIR / "refs.bib"
BLG_PATH = MANUSCRIPT_DIR / "main.blg"
LOG_PATH = MANUSCRIPT_DIR / "main.log"
FIG05_SRC = MANUSCRIPT_DIR / "figures_src" / "fig05_duplicate_pipeline.py"
STATS_JSON = RESULTS_DIR / "cloud_297_comprehensive_stats.json"


def check(name: str, passed: bool, detail: str, bag: dict):
    bag[name] = {"pass": bool(passed), "detail": detail}


def main():
    print("=== Step 5: Comprehensive JIM Manuscript Verification ===")
    assert TEX_PATH.exists(), f"Missing {TEX_PATH}"
    assert BIB_PATH.exists(), f"Missing {BIB_PATH}"
    assert STATS_JSON.exists(), f"Missing {STATS_JSON}"

    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    checks = {}

    # 1. Springer sn-jnl Author-Year structure and Introduction subheading ban
    # Heading case follows the journal style (sentence case since 2026-11-17); accept both spellings.
    intro_block = re.split(r"\\section\{Related [Ww]ork\}", tex.split(r"\section{Introduction}")[1])[0]
    has_sn = (
        r"\documentclass[pdflatex,sn-apa]{sn-jnl}" in tex
        or r"\documentclass[pdflatex,sn-basic]{sn-jnl}" in tex
    )
    intro_no_sub = r"\subsection" not in intro_block
    check(
        "springer_sn_jnl_structure",
        has_sn and intro_no_sub,
        f"sn-jnl[sn-apa/sn-basic]={has_sn}, zero_intro_subheadings={intro_no_sub}",
        checks,
    )

    # 2. Abstract compliance: 150-250 words, no $, no internal jargon/filenames
    abs_txt = ""
    idx_abs = tex.find(r"\abstract{")
    if idx_abs != -1:
        pos = idx_abs + len(r"\abstract{")
        depth = 1
        start = pos
        while pos < len(tex) and depth > 0:
            if tex[pos] == "{":
                depth += 1
            elif tex[pos] == "}":
                depth -= 1
            pos += 1
        abs_txt = tex[start : pos - 1]
    abs_words = len(abs_txt.split())
    abs_clean = (
        150 <= abs_words <= 250
        and "$" not in abs_txt
        and "F01" not in abs_txt
        and "neu_grouped" not in abs_txt
        and "CBAM" not in abs_txt
    )
    check(
        "abstract_springer_compliance",
        abs_clean,
        f"words={abs_words} (150-250), zero_math={'$' not in abs_txt}, zero_jargon={abs_clean}",
        checks,
    )

    # 3. Literature F04 (3 / 1.7%), F08 split after T021 (6 separate / 2 same_set), 130 / 181 counts & zero todos
    rollup_path = ROOT_DIR / "docs" / "coding_v1" / "rollup_20261103.json"
    if not rollup_path.exists():
        rollup_path = ROOT_DIR / "audit_data" / "rollup_20261103.json"
    rollup_full = json.loads(rollup_path.read_text(encoding="utf-8"))
    meta_r = rollup_full["metadata"]
    f08_brk = rollup_full.get("f08_reported_value_breakdown", {})
    lit_ok = (
        meta_r["included_papers"] == 130
        and meta_r["total_evaluations"] == 181
        and f08_brk == {"same_set": 2, "separate": 6}
        and bool(re.search(r"\\textbf\{F04\}.*?\\textbf\{3 \(1\.7\\%\)\}.*?\\textbf\{176 \(97\.2\\%\)\}", tex))
        and bool(re.search(r"\\textbf\{F08\}.*?\\textbf\{8 \(4\.4\\%\)\}.*?158 \(87\.3\\%\)", tex))
        and "130 " in tex
        and "181 " in tex
        and "1,319" in tex
        and "1,322" not in tex
        and meta_r["verified_field_quotes_count"] == 1319
        and "\\todo" not in tex
        and not re.search(r"\b131\s+(?:articles|papers|studies|included|peer-reviewed)", tex)
        # 182 is banned as the old main-corpus count; since T023 it is also the external text-verified gain count ("182 gains").
        and not re.search(r"\b182\s+(?!gains\b)", tex)
    )
    check("literature_f04_and_corpus_counts", lit_ok, "130/181, 1319 quotes, F04=3(1.7%), F08=8(4.4%; 6 sep/2 same), zero \\todo", checks)

    # 4. Terminology hygiene: no E2/E5/E7 experiment-ID collisions, no raw file paths, no pre-registered, no TODO
    raw_terms = [
        "neu_v5_frozen",
        "neu_grouped_v6",
        "gc10_grouped_v1",
        "neu_naive_random",
        "e2_g00",
        "neu_k00",
        "pre-registered",
        "smoke-test",
        "2.92 pp",
        "crazing_119",
        "**",
        "\\todo",
    ]
    found_raw = [t for t in raw_terms if t.lower() in tex.lower()]
    no_exp_collision = not bool(
        re.search(
            r"\\texttt\{(?:E7|e2_|e5_|e7_)\}|(?:[Ss]plit|ANOVA|[Dd]ose|[Ss]caling|[Mm]odule)[^\n]{0,20}\b(?:E2|E5|E7)\b|\b(?:E2|E5|E7)\b[^\n]{0,20}(?:ANOVA|[Dd]ose|[Ss]caling|[Mm]odule)",
            tex,
        )
    )
    check(
        "terminology_and_collision_hygiene",
        len(found_raw) == 0 and no_exp_collision,
        f"found_raw={found_raw}, zero_exp_E_collision={no_exp_collision}",
        checks,
    )

    # 5. Live numbers match cloud_297_comprehensive_stats.json + full Table 6 (tab:e2_anova) check
    e2_per_split = stats["e2_variance_decomposition"]["per_split"]
    e2_sd_split = f"{stats['e2_variance_decomposition']['variance_decomposition']['test_map50']['sd_split']:.2f}"
    e2_span = f"{stats['e2_variance_decomposition']['variance_decomposition']['test_map50']['split_means_summary']['range']:.2f}"
    cf_dl = f"{stats['counterfactual_k10']['split_level_k10']['map50']['delta_leak']['mean']:.2f}"
    cf_micro = f"{stats['counterfactual_k10']['split_level_k10']['micro_ap50']['delta_leak']['mean']:.2f}"
    op15_miss = f"{stats['counterfactual_k10']['operating_point_escape_rates']['fppi_0.15']['leak_inst_miss']['delta_L_minus_C']['mean']:.2f}"
    op15_esc = f"{stats['counterfactual_k10']['operating_point_escape_rates']['fppi_0.15']['leak_img_escape']['delta_L_minus_C']['mean']:.2f}"
    tokens_needed = [e2_sd_split, e2_span, cf_dl, cf_micro, op15_miss.replace("-", ""), op15_esc.replace("-", "")]
    missing_vals = [t for t in tokens_needed if t not in tex]
    # Table 6 (tab:e2_anova) 10-split exact verification
    tab6_bad = []
    for g in range(10):
        sp = e2_per_split[f"e2_g{g:02d}"]
        t50 = f"{sp['test_map50']['mean']:.2f}"
        sd50 = f"{sp['test_map50']['sd']:.2f}"
        v50 = f"{sp['val_map50']['mean']:.2f}"
        t5095 = f"{sp['test_map50_95']['mean']:.2f}"
        pat_g = rf"\$G_{g}\$\*?\s*&\s*(?:\\textbf\{{)?{re.escape(t50)}(?:\}})?\s*&\s*{re.escape(sd50)}\s*&\s*{re.escape(v50)}\s*&\s*{re.escape(t5095)}\s*&"
        if not re.search(pat_g, tex):
            tab6_bad.append(f"G{g}")
    if "82.9\\% / 17.1\\%" not in tex or "81.2\\% / 18.8\\%" not in tex:
        tab6_bad.append("var_pct")
    # Pre-fix random-init e7 values must stay excluded.
    e7_cbam = f"{stats['e7_modules']['paired_vs_base']['yolo11n-cbam']['all_10_test_map50']['mean']:.2f}"
    e7_withheld = f"+{e7_cbam} [" not in tex and "+2.80/+3.06" not in tex
    check(
        "stats_json_297_consistency",
        len(missing_vals) == 0 and not tab6_bad and e7_withheld,
        f"checked={tokens_needed}, missing={missing_vals}, tab6_bad={tab6_bad}, old_e7_withheld={e7_withheld}",
        checks,
    )

    # 5a'. Fix100 (Mod-10S 40 runs + Split-Interaction 60 runs) consistency with results/cloud_fix100_stats.json
    fix100_path = RESULTS_DIR / "cloud_fix100_stats.json"
    fix100 = json.loads(fix100_path.read_text(encoding="utf-8"))
    mod = fix100["mod10s"]
    si = fix100["split_interaction"]
    mod_tokens = [
        f"{mod['variants']['yolo11n-base']['test_map50']['mean']:.2f} $\\pm$ {mod['variants']['yolo11n-base']['test_map50']['sd']:.2f}",
        f"{mod['delta_min_base_3090_pp']:.2f}",
    ]
    for vk in ("yolo11n-cbam", "yolo11n-ema", "yolo11n-bifpn"):
        vv = mod["variants"][vk]
        pv = mod["paired_vs_base"][vk]["test_map50"]
        cpv = mod["cherry_pick_inflation"][vk]
        snv = mod["single_run_noise"][vk]
        mod_tokens.extend([
            f"{vv['test_map50']['mean']:.2f} $\\pm$ {vv['test_map50']['sd']:.2f}",
            f"{vv['test_map50_95']['mean']:.2f} $\\pm$ {vv['test_map50_95']['sd']:.2f}",
            f"+{pv['mean']:.2f} [$-${abs(pv['ci95_lo']):.2f}, +{pv['ci95_hi']:.2f}]",
            f"{cpv['best_var_test_minus_worst_base_test']:.2f}",
            f"{snv['all_100_pairs_pos_ge_2pp']}\\%",
        ])
    si_aov = si["two_way_anova_test_map50"]
    mod_tokens.extend([
        f"{si['cross_split_correlation_map50']['pearson_r']:.3f}",
        f"{si_aov['split']['pct_ss']:.1f}\\%",
        f"{si_aov['split']['f_stat']:.2f}",
        f"{si_aov['interaction']['f_stat']:.2f}",
        f"{si_aov['interaction']['p_value']:.3f}",
        f"+{si['split_level_paired_diff_map50']['mean']:.2f}",
    ])
    missing_fix100 = [t for t in mod_tokens if t not in tex]
    integ = fix100["integrity"]
    fix100_integrity = (
        integ["n_runs_verified"] == 100
        and integ["all_pretrained_493_verified"] is True
        and integ["all_100_epochs_sgd_fp32"] is True
    )
    check(
        "fix100_mod10s_and_split_interaction",
        fix100_integrity and not missing_fix100,
        f"integrity_100={fix100_integrity}, missing_tokens={missing_fix100}",
        checks,
    )

    # 5b. Audit mean compliance recomputed from the per-evaluation codes
    import glob
    import statistics
    scores = []
    out_v2_dir = ROOT_DIR / "docs" / "coding_v1" / "out_v2"
    if not out_v2_dir.exists():
        out_v2_dir = ROOT_DIR / "audit_data" / "first_pass_coding_v2"
    for fp in sorted(glob.glob(str(out_v2_dir / "*.json"))):
        rec = json.loads(Path(fp).read_text(encoding="utf-8"))
        if rec.get("eligibility") != "include":
            continue
        for ds in rec["datasets"]:
            fields = ds["fields"]
            n = sum(fields[f"F{i:02d}"]["status"] == "reported" for i in range(1, 18))
            scores.append(n)
    comp_token = f"{statistics.mean(scores):.2f} \\pm {statistics.stdev(scores):.2f}"
    check(
        "audit_mean_compliance",
        len(scores) == 181 and comp_token in tex,
        f"n_evals={len(scores)}, expected='{comp_token}' in text={comp_token in tex}",
        checks,
    )

    # 5b'. Table 3 (tab:audit_table) and fig04 source agree with post-T017 rollup_20261103.json
    rollup = rollup_full["evaluation_level_stats"]
    fig04_src = (MANUSCRIPT_DIR / "figures_src" / "fig04_reporting_completeness.py").read_text(encoding="utf-8")
    fig04_reads_rollup = "rollup_20261103.json" in fig04_src and "F04" in fig04_src
    tab3_bad = []
    for fid, st_ in rollup.items():
        if not isinstance(st_, dict) or "reported_count" not in st_:
            continue
        rep, amb, nr = st_["reported_count"], st_["ambiguous_count"], st_["not_reported_count"]
        rep_pct = re.escape(f"{rep * 100 / 181:.1f}\\%")
        if not re.search(rf"\\textbf\{{{fid}\}}.*?{rep}\s*\({rep_pct}\).*?{amb}\s*\(.*?{nr}\s*\(", tex):
            tab3_bad.append(fid)
    check(
        "fig04_and_tab3_match_rollup",
        fig04_reads_rollup and not tab3_bad,
        f"fig04_reads_rollup={fig04_reads_rollup}, tab3_mismatched={tab3_bad}",
        checks,
    )

    # 5b''. Claimed deltas (n=172 verbatim-verified) match step4_claimed_deltas_182.json
    cd = json.loads((RESULTS_DIR / "step4_claimed_deltas_182.json").read_text(encoding="utf-8"))
    cd_tokens = [
        f"n={cd['verbatim_verified_count']}",
        f"{cd['all_verified']['median']:.2f}~pp",
        f"[{cd['all_verified']['q25']:.2f}, {cd['all_verified']['q75']:.2f}]",
        f"{cd['neu_det_verified']['median']:.2f}~pp",
        f"{cd['gc10_det_verified']['median']:.2f}~pp",
        f"{cd['all_verified']['pct_below_dataset_dmin_lo']:.1f}\\%",
        f"{cd['all_verified']['pct_below_dataset_dmin_hi']:.1f}\\%",
        f"{cd['neu_det_verified']['pct_lt_cross_split_7.9']:.1f}\\%",
    ]
    missing_cd = [t for t in cd_tokens if t not in tex]
    check(
        "claimed_deltas_traceability",
        cd["verbatim_verified_count"] == 172 and not missing_cd,
        f"n=172, missing={missing_cd}",
        checks,
    )

    # 5c. Training protocol text matches args.yaml of the cloud runs (RT-DETR-L uses optimizer=auto + AMP)
    runs_dir = ROOT_DIR / "benchmark" / "cloud_results_20261113" / "runs"
    if not runs_dir.exists():
        runs_dir = ROOT_DIR / "results" / "cloud_297_runs"
    rt_args = list(runs_dir.glob("baseline_*/rtdetr-l_*/args.yaml"))
    yolo_args = [p for p in runs_dir.glob("baseline_*/*/args.yaml") if "rtdetr" not in p.parent.name]
    rt_non_sgd = all(re.search(r"^optimizer: (auto|AdamW)$", p.read_text(encoding="utf-8"), re.M) for p in rt_args)
    yolo_sgd = all(re.search(r"^optimizer: SGD$", p.read_text(encoding="utf-8"), re.M) for p in yolo_args)
    protocol_ok = (not rt_args or (rt_non_sgd and "AdamW" in tex and "optimizer=auto" in tex)) and yolo_sgd
    check(
        "training_protocol_matches_args",
        protocol_ok,
        f"rtdetr_runs={len(rt_args)} auto/AdamW={rt_non_sgd}, yolo_runs={len(yolo_args)} SGD={yolo_sgd}, disclosed={'AdamW' in tex}",
        checks,
    )

    # 5d. Dose trend tests and missed-pair counts are produced by committed scripts
    dose = json.loads((RESULTS_DIR / "step3_dose_trend_tests.json").read_text(encoding="utf-8"))["metrics"]
    missed = json.loads((RESULTS_DIR / "step2_missed_overlap_pairs_64.json").read_text(encoding="utf-8"))
    g0 = missed["grouped_splits"]["G0"]
    clean_touch = [missed["counterfactual_splits"][f"K{k}"]["L"]["touch_test_clean"] for k in range(10)]
    trace_tokens = [
        f"L={dose['leak_micro']['page']['L']:.1f}",
        f"+{dose['leak_micro']['slope_mean']:.2f} \\pm {dose['leak_micro']['slope_sd']:.2f}",
        f"{missed['n_missed_cross_component']} of those",
        f"{g0['cross']} cases on $G_0$, including {g0['train_test']} between training and test",
        f"{min(clean_touch)}--{max(clean_touch)} per split touch",
    ]
    missing_trace = [t for t in trace_tokens if t not in tex]
    check("dose_and_missed_pair_traceability", not missing_trace, f"checked={trace_tokens}, missing={missing_trace}", checks)

    # 5e. Stale phrases found in the 2026-11-13 audit must not return
    stale = ["4.69 \\pm 1.98", "Five detectors, one training recipe", "under an hour", "weight-transfer mismatch", "module replications", "causal leakage/module"]
    found_stale = [s for s in stale if s in tex]
    check("no_stale_phrases", not found_stale, f"found={found_stale}", checks)

    # 6. Figure 05 threshold sync (0.95 / 0.90) + Fig 06b & FigG present and cited
    f5_src = FIG05_SRC.read_text(encoding="utf-8")
    fig_sync = (
        "0.95" in f5_src
        and "0.90" in f5_src
        and "0.85" not in f5_src
        and "fig06b_registration_examples.pdf" in tex
        and (MANUSCRIPT_DIR / "figures" / "fig06b_registration_examples.pdf").exists()
        and "figG_modules.pdf" in tex
        and (MANUSCRIPT_DIR / "figures" / "figG_modules.pdf").exists()
    )
    check("figure_pipeline_and_examples_sync", fig_sync, "fig05 uses 0.95/0.90; fig06b & figG PDFs present & cited", checks)

    # 7. Verified citations in refs.bib and clean BibTeX/LaTeX build
    bib_ok = all(
        k in bib
        for k in (
            "ramos2025leakage",
            "bourezgui2026rock",
            "wei2026amfnet",
            "li2026dpsnet",
            "cheng2026survey",
            "liu2025sfc",
            "lema2025reproducible",
            "recht2019imagenet",
        )
    ) and "2724--2750" in bib and "Woowon" in bib and "mlsys.org" in bib and "holm1979simple" not in bib
    bbl_path = MANUSCRIPT_DIR / "main.bbl"
    bbl_ok = (not bbl_path.exists()) or (not re.search(r",\s*,", bbl_path.read_text(encoding="utf-8")))
    blg_txt = BLG_PATH.read_text(encoding="utf-8") if BLG_PATH.exists() else ""
    blg_ok = ("warning$ -- 0" in blg_txt or "\nwarning$ -- 0" in blg_txt or "warnings)" not in blg_txt) and ("error message" not in blg_txt)
    log_txt = LOG_PATH.read_text(encoding="utf-8", errors="ignore") if LOG_PATH.exists() else ""
    overfull_pts = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    log_clean = (
        "LaTeX Error:" not in log_txt
        and "Undefined control sequence" not in log_txt
        and "There were undefined references" not in log_txt
        and "Citation `" not in log_txt
        and all(pt <= 1.5 for pt in overfull_pts)
    )
    check(
        "bibtex_and_latex_clean_build",
        bib_ok and bbl_ok and blg_ok and log_clean,
        f"bib_entries_ok={bib_ok}, bbl_clean={bbl_ok}, blg_zero_err_warn={blg_ok}, log_clean={log_clean}, max_overfull_pt={max(overfull_pts) if overfull_pts else 0.0:.2f}",
        checks,
    )

    # 8. Reviewer sensitivity analyses, naming consistency, and monotonic Def == Cite order
    rev_path = RESULTS_DIR / "step3_reviewer_sensitivity_stats.json"
    rev = json.loads(rev_path.read_text(encoding="utf-8"))
    neu_p = rev["m4_pooled_variance"]["NEU-DET"]["five_detectors_df45"]
    gc_p = rev["m4_pooled_variance"]["GC10-DET"]["five_detectors_df45"]
    cl_p = rev["m4_pooled_variance"]["claimed_gains_below_pooled_bounds"]["five_detectors_df45"]
    gpu_c = rev["m4_pooled_variance"]["yolo11n_a100_vs_3090"]
    rec_r = rev["m1_leakage_recall_sensitivity"]
    cg184 = rev["m6_consensus_graph_184"]["unanimous_184_subgraph"]
    vmt = rev["m6_val_minus_test_10splits"]
    rev_tokens = [
        f"{neu_p['delta_min_pp']:.2f}",
        f"{neu_p['delta_min_ci95'][0]:.2f}",
        f"{neu_p['delta_min_ci95'][1]:.2f}",
        f"{gc_p['delta_min_pp']:.2f}",
        f"{gc_p['delta_min_ci95'][0]:.2f}",
        f"{gc_p['delta_min_ci95'][1]:.2f}",
        f"{cl_p['point']['total_pct']:.1f}\\%",
        f"{cl_p['ci95_lo']['total_pct']:.1f}--{cl_p['ci95_hi']['total_pct']:.1f}\\%",
        f"{gpu_c['f_ratio_3090_over_a100']:.2f}",
        f"{gpu_c['p_two_sided']:.3f}",
        f"+{rec_r['rows'][1]['map50_point_pp']:.2f}",
        f"+{rec_r['rows'][2]['map50_point_pp']:.2f}",
        f"+{rec_r['rows'][3]['map50_point_pp']:.2f}",
        f"{rec_r['critical_recall_for_2_2pp']*100:.1f}\\%",
        f"{dose['leak_micro']['split_unit_n3_endpoint_diffs'][0]:.2f}",
        f"{dose['leak_micro']['split_unit_n3_endpoint_diffs'][1]:.2f}",
        f"{dose['leak_micro']['split_unit_n3_endpoint_diffs'][2]:.2f}",
        f"+{vmt['mean_val_minus_test']:.2f}",
        f"{cg184['n_components']} components",
        f"{cg184['n_images']} images",
        "GC10-PrefixGrouped",
    ]
    missing_rev = [t for t in rev_tokens if t not in tex]
    banned_rev = [
        b
        for b in (
            "GC10-CoilGrouped",
            # "Scopus" was banned while the only non-PMC list was the Crossref pool; since 2026-11-22 the external
            # cohort really uses Scopus cited-by exports, so only Web of Science (never searched) stays banned.
            "Web of Science",
            "Crossref",
            "prior study",
            "Reviewer Statistical",
            "reviewer sensitivity",
            "selectively retain",
            "confirming insensitivity to the 36",
            "variance scales roughly inversely with",
            "three corrupted raw files",
            "seed lottery",
            "routinely rely",
            "holm1979simple",
        )
        if b.lower() in tex.lower()
    ]
    order_ok = True
    order_detail = {}
    for kind, pat in (("fig", r"fig:[a-zA-Z0-9_]+"), ("tab", r"tab:[a-zA-Z0-9_]+"), ("app", r"app:[a-zA-Z0-9_]+")):
        defs = list(dict.fromkeys(m.group(1) for m in re.finditer(rf"\\label\{{({pat})\}}", tex)))
        cites = list(dict.fromkeys(m.group(1) for m in re.finditer(rf"\\ref\{{({pat})\}}", tex)))
        eq = defs == cites
        order_ok = order_ok and eq
        order_detail[kind] = f"eq={eq}({len(defs)})"
    d123_ok = (
        rev["m4_pooled_variance"].get("input_precision_source") == "per_run_eval_summary_json"
        and "4.64" in tex
        and "3.85" in tex
        and re.search(r"(?<!\d)4\.63", tex) is None
        and re.search(r"50\.6\\%", tex) is None
        and "52.3\\%" in tex
        and "166/181" in tex
        and "91.7\\%" in tex
        and "shi2026dfenet" in bib
        and "shi2026dfenet" in tex
        and "resolution limit" not in tex.lower()
    )
    check(
        "reviewer_sensitivity_and_order",
        not missing_rev and not banned_rev and order_ok and d123_ok,
        f"missing={missing_rev}, banned={banned_rev}, order={order_detail}, d123_ok={d123_ok}",
        checks,
    )

    # 9. External non-PMC validation cohort (expanded 300-paper sample), recomputed from raw codings by
    #    scripts/stepH_expanded_cohort_manuscript_stats.py -> results/stepH_expanded_cohort_manuscript_stats.json
    ext = json.loads((RESULTS_DIR / "stepH_expanded_cohort_manuscript_stats.json").read_text(encoding="utf-8"))
    eg = ext["groups"]
    ecd = ext["claimed_deltas"]
    idn = ext["identification"]
    tad = idn["title_abstract_decisions"]
    fr = [v["fraction_pct"] for v in ext["strata"].values()]
    ft = ext["full_text"]
    tst = ext["tests"]

    def fmt_n(x):
        return f"{x:,}"

    ext_tokens = [
        fmt_n(idn["merged_records"]), f"{tad['dup_epmc']} records already in the Europe PMC set",
        f"{tad['out_of_window']} published online", f"excluded {tad['exclude_E1'] + tad['exclude_E2'] + tad['exclude_E3']} more",
        f"{tad['exclude_E1']} E1, {tad['exclude_E2']} E2, {tad['exclude_E3']} E3", fmt_n(idn["frame_size"]),
        "IEEE {IEEE}, Springer Nature {Springer Nature}, Elsevier {Elsevier}, MDPI {MDPI}, and {Other} from other".format(
            **{k: v["frame"] for k, v in ext["strata"].items()}),
        f"drew {ext['sample_size']} records", f"{min(fr):.1f}--{max(fr):.1f}\\%",
        f"across {ft['image_table_papers']} papers", f"Of the {ft['retrieved']} assessed papers, {ft['eligibility']['include']} were eligible",
        f"{eg['expanded_all']['n_evaluations']} evaluations: {ft['evaluations']['NEU-DET']} on NEU-DET and {ft['evaluations']['GC10-DET']} on GC10-DET",
        f"{ext['provenance']['flash_tier_papers']} of the 300 papers, with {ext['provenance']['flash_tier_papers'] - ext['provenance']['flash_tier_included']} ultimately excluded",
        f"flagged {ext['provenance']['pass2']['total_flagged']} items",
        f", namely {ext['provenance']['pass2']['exclusion_recheck_flagged']} exclusions and {ext['provenance']['pass2']['field_recall_flagged']} field codes",
        f"All {fmt_n(ft['field_quotations'])} field quotations",
        f"extracted text for {ecd['n_text_verified']} gains", f"table image for {ecd['n_image_table']} gains",
        # results paragraph
        f"${eg['expanded_all']['compliance']['mean']:.2f} \\pm {eg['expanded_all']['compliance']['sd']:.2f}$",
        f"IQR $[{eg['expanded_all']['compliance']['q25']:.2f}, {eg['expanded_all']['compliance']['q75']:.1f}]$",
        f"permutation $p={tst['expanded_vs_pmc_perm_p']:.2f}$",
        f"{eg['expanded_all']['fields']['F12']['pct']:.1f}\\%, or {eg['expanded_all']['fields']['F12']['reported']}/218",
        f"{eg['expanded_all']['fields']['F13']['pct']:.1f}\\%, or {eg['expanded_all']['fields']['F13']['reported']}/218",
        f"{eg['expanded_all']['fields']['F10']['pct']:.1f}\\% versus {eg['pmc_main']['fields']['F10']['pct']:.1f}\\%",
        f"{eg['expanded_all']['fields']['F15']['pct']:.1f}\\% versus {eg['pmc_main']['fields']['F15']['pct']:.1f}\\%",
        f"{eg['expanded_all']['f14_cannot_rule_out']['pct']:.1f}\\% of external evaluations, or {eg['expanded_all']['f14_cannot_rule_out']['k']}/218",
        f"against {eg['pmc_main']['f14_cannot_rule_out']['pct']:.1f}\\% in the main corpus",
        f"${eg['subscription']['compliance']['mean']:.2f} \\pm {eg['subscription']['compliance']['sd']:.2f}$ versus ${eg['open_access_non_pmc']['compliance']['mean']:.2f} \\pm {eg['open_access_non_pmc']['compliance']['sd']:.2f}$",
        f"$p={tst['subscription_vs_open_access_perm_p']:.2f}$",
        f"${eg['conference']['compliance']['mean']:.2f} \\pm {eg['conference']['compliance']['sd']:.2f}$ items against ${eg['journal']['compliance']['mean']:.2f} \\pm {eg['journal']['compliance']['sd']:.2f}$",
        f"none of the {eg['conference']['n_evaluations']} conference evaluations",
        f"$H={tst['strata_kruskal_paper_level_H']:.2f}$", f"$p={tst['strata_kruskal_paper_level_p']:.3f}$",
        f"{tst['papers_with_multiple_evaluations']['expanded_all']} papers in each cohort contribute two evaluations",
        f"from {tst['strata_compliance_mean']['Other']:.2f} items", f"to {tst['strata_compliance_mean']['Springer Nature']:.2f} for Springer Nature",
        f"extracted for {ecd['n_paired']} of the 218", f"the other {ecd['n_without_paired_baseline']} give",
        f"{ecd['all']['median']:.2f}~pp, with IQR $[{ecd['all']['q25']:.2f}, {ecd['all']['q75']:.2f}]$",
        f"{ecd['below_pooled_dmin']['pct']:.1f}\\% of gains, or {ecd['below_pooled_dmin']['k']}/{ecd['below_pooled_dmin']['n']} with a 95\\% CI of $[{ecd['below_pooled_dmin']['wilson95'][0]:.1f}\\%, {ecd['below_pooled_dmin']['wilson95'][1]:.1f}\\%]$",
        "{:.1f}\\% on NEU-DET, or {}/{}".format(ecd['by_dataset']['NEU-DET']['below_pooled_dmin']['pct'], ecd['by_dataset']['NEU-DET']['below_pooled_dmin']['k'], ecd['by_dataset']['NEU-DET']['below_pooled_dmin']['n']),
        "{:.1f}\\% on GC10-DET, or {}/{}".format(ecd['by_dataset']['GC10-DET']['below_pooled_dmin']['pct'], ecd['by_dataset']['GC10-DET']['below_pooled_dmin']['k'], ecd['by_dataset']['GC10-DET']['below_pooled_dmin']['n']),
        f"{ecd['neu_below_cross_split_7.9']['pct']:.1f}\\% of external claims",
        f"only slightly, to {ecd['without_outlier']['below_pooled_dmin']['pct']:.1f}\\%",
        f"mAP@0.5 of {ecd['outlier_record'][0]['proposed_map50']:.2f}\\%",
        "at {:.1f}\\% or {}/{}".format(ecd['by_subgroup']['conference']['pct'], ecd['by_subgroup']['conference']['k'], ecd['by_subgroup']['conference']['n']),
        "at {:.1f}\\% or {}/{}".format(ecd['by_subgroup']['journal']['pct'], ecd['by_subgroup']['journal']['k'], ecd['by_subgroup']['journal']['n']),
        # abstract
        f"of {eg['expanded_all']['n_papers']} papers and {eg['expanded_all']['n_evaluations']} evaluations",
        f"{ecd['below_pooled_dmin']['pct']:.1f}\\% of {ecd['n_paired']} external claims",
        r"Fig.~\ref{fig:prisma_flow}b",
    ]
    fig02_src = (MANUSCRIPT_DIR / "figures_src" / "fig02_prisma.py").read_text(encoding="utf-8")
    fig02_reads_both = (
        "step4_prisma_flow_reconciliation.json" in fig02_src
        and "stepH_expanded_cohort_manuscript_stats.json" in fig02_src
        and "fig02b_prisma_expanded" not in tex
    )
    if not fig02_reads_both:
        ext_tokens.append("__fig02_prisma_missing_json_or_stale_fig02b__")
    ext_tokens.append(f"in journals with $p={tst['journal_vs_conference_perm_p']:.3f}$")
    # no item may be described as significant after adjustment unless the permutation BH q supports it
    if all(v["perm_bh_q"] > 0.05 for v in ext["field_tests_vs_pmc"].values()):
        ext_tokens.append("no item differs after adjustment for 17 comparisons with all $q>0.05$")
    else:
        ext_tokens.append("__some item has perm_bh_q <= 0.05: rewrite the field-comparison sentence__")
    if tst["papers_with_multiple_evaluations"]["pmc_main"] != tst["papers_with_multiple_evaluations"]["expanded_all"]:
        ext_tokens.append("__multi-evaluation paper counts differ between cohorts: rewrite the methods sentence__")
    # Table: every cell of tab:external_cohort
    tab_block = tex.split(r"\label{tab:external_cohort}")[1].split(r"\end{tabularx}")[0] if r"\label{tab:external_cohort}" in tex else ""
    order = ["pmc_main", "expanded_all", "subscription", "open_access_non_pmc", "journal", "conference"]
    tab_bad = []
    for fc in [f"F{i:02d}" for i in range(1, 18)]:
        cells = " & ".join(
            f"{eg[k]['fields'][fc]['reported']} ({eg[k]['fields'][fc]['pct']:.1f})" if k in order[:2]
            else f"{eg[k]['fields'][fc]['pct']:.1f}" for k in order)
        if not re.search(rf"\n{fc} [^\n]*& {re.escape(cells)} \\\\", tab_block):
            tab_bad.append(fc)
    comp_row = " & ".join(f"{eg[k]['compliance']['mean']:.2f} ({eg[k]['compliance']['sd']:.2f})" for k in order)
    if comp_row not in tab_block:
        tab_bad.append("compliance")
    # The main-cohort reference values must use the same F08 state as Table 3 (T021 synced on 2026-11-22).
    f08_state_ok = (ext["pmc_f08_state"] == "t021") == bool(re.search(r"\\textbf\{F08\}.*?\\textbf\{8 \(4\.4\\%\)\}", tex))
    missing_ext = [t for t in ext_tokens if t not in tex]
    check(
        "external_cohort_traceability",
        not missing_ext and not tab_bad and f08_state_ok,
        f"pmc_f08_state={ext['pmc_f08_state']} consistent={f08_state_ok}, missing={missing_ext}, table_bad={tab_bad}",
        checks,
    )

    # 10. Human validation hook (T018) & Tier-A external cohort public CSVs (T029)
    hv_on = re.search(r"^\\humanvalidationtrue", tex, re.M) is not None
    hv_report_path = RESULTS_DIR / "step4_validation_sample_report.json"
    hv_report = hv_report_path.exists()
    hv_m = re.search(r"(?m)^\\ifhumanvalidation\b(.*?)^\\fi\b", tex, re.S)
    hv_body = hv_m.group(1) if hv_m else ""
    placeholders_left = "\\HV{" in hv_body
    hv_stale = [s for s in ("no human dual coding of the literature", "no human literature coding was performed") if s in tex.lower()]
    hv_stale.extend(s for s in ("218 paired claimed-gain", "$0/55$--$0/56$") if s in tex)
    repo_updated = re.search(r"^\\publicrepoupdatedtrue", tex, re.M) is not None
    abs_rel_ok = ("We release splits, per-run evaluation summaries, code, and exact seed-count tables." in abs_txt) == repo_updated
    app_range_ok = "$0/52$--$0/56$" in tex
    hv_nums_ok = True
    hv_missing = []
    if hv_on and hv_report:
        rep = json.loads(hv_report_path.read_text(encoding="utf-8"))
        flds = rep["fields"]
        scr_r = rep["screening"]
        dlt_r = rep["delta_extraction"]
        req_hv_tokens = [
            f"{rep['n_items']} evaluations",
            f"{rep['by_corpus']['PMC']['n_items']} from the main corpus and {rep['by_corpus']['Expanded']['n_items']} from the external cohort",
            f"{rep['n_random']}-evaluation stratified random sample",
            f"{rep['n_census']}-evaluation census",
            f"{scr_r['human_human_binary']['n']} title-and-abstract screening records",
            f"{flds['F13']['human_human']['ac1']:.3f}",
            f"{flds['F03']['human_human']['ac1']:.3f}",
            f"{flds['F13']['consensus_vs_model_all']['po']*100:.1f}\\%",
            f"{flds['F03']['consensus_vs_model_all']['po']*100:.1f}\\%",
            f"0/{flds['F03']['random_part']['model_not_reported_but_human_reported']['n']}",
            f"0/{flds['F04']['random_part']['model_not_reported_but_human_reported']['n']}",
            f"0/{flds['F12']['random_part']['model_not_reported_but_human_reported']['n']}",
            f"0/{flds['F13']['random_part']['model_not_reported_but_human_reported']['n']}",
            f"{dlt_r['both_coders_say_correct']['x']}/{dlt_r['both_coders_say_correct']['n']}",
            f"{scr_r['human_human_binary']['po']*100:.1f}\\%",
            f"{scr_r['human_human_binary']['ac1']:.3f}",
            f"{scr_r['controls_both_humans_would_send_to_full_text']['x']}/{scr_r['controls_both_humans_would_send_to_full_text']['n']}",
            f"{scr_r['excluded_sample_both_humans_would_send_to_full_text']['x']}/{scr_r['excluded_sample_both_humans_would_send_to_full_text']['n']}",
        ]
        hv_missing = [t for t in req_hv_tokens if t not in hv_body]
        hv_nums_ok = not hv_missing
    elif hv_on:
        hv_nums_ok = False

    ext_pub_dir = ROOT_DIR / "docs" / "coding_v1" / "external_cohort_public"
    if not ext_pub_dir.exists():
        ext_pub_dir = ROOT_DIR / "audit_data"
    ext_csv_ok = True
    for fn, exp_n in (("external_cohort_records.csv", 300), ("external_cohort_evaluations.csv", 218), ("external_cohort_claimed_deltas.csv", 218)):
        cp = ext_pub_dir / fn
        if not cp.exists():
            ext_csv_ok = False
        else:
            txt_c = cp.read_text(encoding="utf-8")
            n_lines = len(txt_c.splitlines()) - 1
            if n_lines != exp_n or re.search(r"[\u4e00-\u9fff]", txt_c):
                ext_csv_ok = False

    hv_ok = ((not hv_on) or (hv_report and not placeholders_left and hv_nums_ok and not hv_stale and app_range_ok)) and ext_csv_ok and abs_rel_ok
    check(
        "human_validation_hook",
        hv_ok,
        f"switch_on={hv_on}, repo_updated={repo_updated}, abs_rel_ok={abs_rel_ok}, app_range_ok={app_range_ok}, report_exists={hv_report}, placeholders_left={placeholders_left}, hv_missing={hv_missing}, hv_stale={hv_stale}, tierA_csv_ok={ext_csv_ok}",
        checks,
    )

    all_pass = all(v["pass"] for v in checks.values())
    print("\n--- Manuscript Verification Checklist ---")
    for k, v in checks.items():
        tag = "PASS [OK]" if v["pass"] else "FAIL [X]"
        print(f"[{tag}] {k}: {v['detail']}")

    out_path = RESULTS_DIR / "step5_verification_report.json"
    out_path.write_text(json.dumps({"overall_pass": all_pass, "checks": checks}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport written to {out_path}")
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
