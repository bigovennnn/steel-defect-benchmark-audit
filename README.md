# How Large Must a Gain Be? Seed Noise, Split Choice and Near-Duplicate Leakage in Steel Surface Defect Detection Benchmarks

Official open-science companion repository for the manuscript:

> **How Large Must a Gain Be? Seed Noise, Split Choice and Near-Duplicate Leakage in Steel Surface Defect Detection Benchmarks**  
> Wenzhuo Liu† and Shiling Yu† (2026) — †These authors contributed equally to this work (co-first authors).

---

## Overview

This repository provides all code, data-hygiene audit artifacts, exact split manifests, custom attention/neck modules, and statistical reproduction scripts supporting our empirical audit and controlled benchmark study on **NEU-DET** and **GC10-DET**. During peer review, the manuscript text/PDF and rendered figures are omitted from this public repository; all code, split manifests, per-run evaluation summaries, de-identified audit tables, and figure-generation scripts needed to reproduce the reported results are provided below:

1. **Literature Reporting Completeness Audit (`audit_data/`)**:
   - 433-record PRISMA screening table (`audit_data/europepmc_combined_screening.csv`), PRISMA reconciliation (`results/step4_prisma_flow_reconciliation.json`), and structured full-text extraction records (`audit_data/first_pass_coding_v2/` across 135 screened full texts + `audit_data/rollup_20261103.json` for **130 included studies / 181 dataset evaluations**).
   - Re-extracted claimed mAP@0.5 deltas (`results/step4_claimed_deltas_182.csv`, `.json`; `n=172` paired baseline-to-proposed comparisons; blank dual-author core-6 sheets released in `audit_data/human_dual_coding/core6_182_blank_coder{1,2}.csv`), de-identified external-cohort tables (`audit_data/external_cohort_records.csv`, `audit_data/external_cohort_evaluations.csv`, `audit_data/external_cohort_claimed_deltas.csv`; `300` sampled non-PMC records / `218` evaluations / `218` claimed-gain rows [`195` with paired gains: `182` text + `13` rendered table image, plus `23` without a paired baseline]; verified by `scripts/stepH_export_public_external_cohort.py --verify` against `results/stepH_expanded_cohort_manuscript_stats.json`), and the blind two-author human validation report (`results/step4_validation_sample_report.json`; `112` evaluations + `60` screening records).
2. **Two-Stage Near-Duplicate Detection & Human Verification (`benchmark/near_duplicate_20261101/`, `benchmark/audits/`, `results/human_audit/`)**:
   - FFT translation screening + 64x64 Hanning-windowed sub-pixel phase correlation / 200x200 crop overlap check + dual pixel (NCC >= 0.95) and gradient (NCC >= 0.90) SE(2) verification (`223` registration edges across `1,797` NEU-DET images; `benchmark/audits/neu_candidate_edges_223_20261101.csv`).
   - Two-author blind human verification of **349 candidate image pairs** (`results/human_audit/pair_labels_coder1.csv`, `pair_labels_coder2.csv`, `pair_labels_consensus.csv`, `internal_pool_mapping.json`; on the 223 registration edges: `83.9%` agreement, Gwet's AC1 = `0.805`; plus `64` additional human-confirmed overlapping pairs outside the graph component analyzed in sensitivity checks on `G0`–`G9` and `K0`–`K9`).
3. **Registration-Grouped & Prefix-Grouped Benchmark Splits (`benchmark/split_designs/`, `benchmark/datasets/*/split.json`, `results/step2_v6_splits_manifest.json`)**:
   - **NEU-DET (`NEU-Grouped`)**: 1,437 train / 180 val / 180 test images across 1,593 grouping units (147 multi-image registration components + 1,446 singletons) (`benchmark/split_designs/neu_grouped_v6_split.json`, `benchmark/datasets/neu_grouped_v6/split.json`; 0 registration-detected cross-split edges; SHA-256: `1a635ccfc6a61b3bdeb8f198f4812dc7693ef93954bc138ff9294f01ec11ce85`).
   - **GC10-DET (`GC10-PrefixGrouped`)**: 1,831 train / 230 val / 230 test images across 467 filename-prefix groups (tentative proxy for acquisition coils/passes; no image registration run on GC10-DET) (`benchmark/split_designs/gc10_grouped_v1_split.json`, `benchmark/datasets/gc10_grouped_v1/split.json`; `2,291` valid images from `2,294` raw files; SHA-256: `ead84d9fe29c2678a2e30ccd0b2b99d2af1ad8e91452f777b1094cb0a191d7d1`).
4. **Multi-Seed Benchmarks, Split-ANOVA, Counterfactual Partner-Removal, Fixed-FP Escape Audit & Architectural Modules (`benchmark/cloud/`, `scripts/`)**:
   - **357 Valid Cloud GPU Runs (`results/cloud_297_runs_manifest.csv`, `results/cloud_297_comprehensive_stats.json`, `results/cloud_297_per_run_fppi_cache.json`, `results/step3_dose_trend_tests.json`, `results/cloud_3090_fix100_manifest.csv`, `results/cloud_fix100_stats.json`, `results/step3_reviewer_sensitivity_stats.json`, 297 per-run evaluation summaries in `results/cloud_297_runs/` + 100 runs rerun after a custom-YAML weight-loading fix in `results/cloud_fix100_runs/`)**:
     - `Baseline-10S` (100 A100 runs across Colab A & B): 5 detectors (`yolo11n`, `yolov8n`, `yolo11s`, `yolov8s`, `rtdetr-l`) x 10 seeds (`s0`–`s9`) on `NEU-Grouped` and `GC10-PrefixGrouped` (single-run 95% reference threshold $\Delta_{\min} = 1.96\sqrt{2}\,\sigma_{\text{seed}}$: **2.75 pp pooled** [95% CI 2.28–3.46] on NEU-DET, **4.64 pp pooled** [3.85–5.84] on GC10-DET; exact noncentral-$t$ sample-size planning tables in `results/step3_reviewer_sensitivity_stats.json`).
     - `Split-ANOVA` (30 RTX 3090 runs): 10 registration-grouped splits (`G0`–`G9`) x 3 seeds (`7.9` pp cross-split $\Delta_{\min}$; split variance 82.9% vs. seed variance 17.1%, $F(9,20)=15.50$).
     - `CF-K10` matched counterfactual partner-removal (`YOLO11n` on NEU-DET, 100 RTX 3090 runs; +4.08 pp leaked-image mAP@0.5, +0.38 pp full-test mAP@0.5 [-0.29, +1.06], +0.69 pp mAP@[0.5:0.95], -2.6 to -3.0 pp absolute fixed-FP leaked-image escape drop; inverse-recall sensitivity down to $r=0.25$) & 5-level `CF-Dose` series (27 intermediate-dose + 18 shared 0/100% baseline runs across 3 splits; Page's $L=438.0$, $p=0.028$, descriptive $n=3$ split curves).
     - `Mod-10S` (40 RTX 3090 runs) + `Split×Model` Interaction (60 RTX 3090 runs) (`benchmark/cloud/run_3090_fix_100runs.{py,sh}`, analyzed by `scripts/step3_analyze_fix100_runs.py`): fixes Ultralytics YAML `model.ckpt=None` loading so all variants verify `493/499` COCO tensors in `on_train_start`, showing +0.05 to +0.40 pp paired differences and no detectable split-by-architecture interaction for BiFPN ($F(9,40)=0.54, p=0.834$; $r=0.965$).

---

## Repository Structure

```text
├── audit_data/                  # Main PRISMA & XML codings + de-identified external cohort CSVs & blank sheets
│   ├── external_cohort_*.csv    # 300 external records, 218 F01-F17 codings, 218 delta pointers (no quotes/PDFs)
│   ├── first_pass_coding_v2/    # 135 paper-level structured JSON records
│   └── human_dual_coding/       # Blank dual-author core-6 sheets, 26-paper IRR manifest & report
├── benchmark/
│   ├── cloud/                   # Multi-seed / multi-architecture / module replication suite
│   │   ├── custom_modules.py    # CBAM, EMA, BiFPNFusion & verified 493/499 COCO checkpoint loader
│   │   ├── run_cloud_suite.py   # Unified training & evaluation runner
│   │   ├── run_3090_fix_100runs.py # Preflight-gated 100-run RTX 3090 queue (40 Mod-10S + 60 Split×Model)
│   │   └── models/              # YOLO11n-base, CBAM, EMA, BiFPN YAML architectures
│   ├── datasets/                # Frozen split.json manifests (neu_grouped_v6, gc10_grouped_v1)
│   ├── near_duplicate_20261101/ # Two-stage FFT + SE(2) NCC near-duplicate detection & MIP solver
│   └── split_designs/           # Frozen JSON split manifests (incl. neu_grouped_v6_split, gc10_grouped_v1_split, K10, G1-G9)
├── manuscript/
│   └── figures_src/             # Matplotlib reproduction scripts (`make_stats_jim.py`, `stats_jim.json`, shared styles, and 16 figure scripts; manuscript source/PDF and rendered figures omitted during peer review)
├── results/                     # JSON/CSV statistical outputs, human audit records & cloud run summaries
└── scripts/                     # End-to-end reproduction scripts (splits, stats, verification)
```

---

## Quick Start & Reproduction

### 1. Generate Registration-Grouped & Prefix-Grouped Splits
```bash
# Requires raw NEU-DET and GC10-DET dataset images (not redistributed here due to licensing/size)
python scripts/step2_generate_new_splits_v6.py
python scripts/step2_generate_gc10_grouped_v1.py
```

### 2. Re-run Statistical Analysis & Cohort Verification
```bash
# Runs standalone directly against the files in this repository
python scripts/step3_analyze_all_297_cloud_runs.py
python scripts/step3_analyze_fix100_runs.py
python scripts/step3_dose_trend_tests.py
python scripts/step3_reviewer_sensitivity_stats.py
python scripts/stepH_export_public_external_cohort.py --verify
```
*(Note: `scripts/step5_verify_manuscript_numbers.py` cross-checks a local `manuscript/main.tex` against these outputs and is not run standalone while the manuscript source is omitted during peer review.)*

### 3. Run Verified 100-Run RTX 3090 Module + Interaction Queue
```bash
# Runs CPU preflight (493/499 COCO transfer check), then 40 Mod-10S + 60 Split×Model runs
nohup bash benchmark/cloud/run_3090_fix_100runs.sh > fix100.log 2>&1 &
```

The example leaves the host running. Only add `--shutdown` if you are using your own dedicated cloud instance and want it to power off after results are exported. Do not use it on a shared host.

### 4. Regenerate Publication Figures (16 Active Figure Scripts)
```bash
# Note: scripts embedding dataset sample thumbnails (`fig_dataset_samples.py`, `fig06b_registration_examples.py`,
# `figA_framework.py`, `figE0_counterfactual_design.py`, `figG0_module_architecture.py`) require locally obtained
# NEU-DET / GC10-DET images (not redistributed here); the pure data-plot scripts regenerate standalone from
# `manuscript/figures_src/stats_jim.json` and `audit_data/`.
python manuscript/figures_src/make_stats_jim.py
for f in manuscript/figures_src/fig*.py; do python "$f"; done
```

---

## License

Original code, split manifests, and derived audit tables in this repository are released under the [MIT License](LICENSE). Third-party datasets (NEU-DET, GC10-DET) and audited publications are not redistributed here and remain subject to their respective creators' licenses.
