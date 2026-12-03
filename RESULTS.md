# RESULTS – every reported number and where its evidence is

All experiments were run in Google Colab (T4 GPU / CPU) between 16 Nov and 30 Nov 2026 by the team, using the code in this
repository. Output files live in Google Drive under `GenAI_Capstone_Project/outputs/` (paths below are relative to it).
Notes in CHANGES.md written *before* a run (e.g. "needs a GPU experiment", "real model not run here") are superseded by
this file: those runs were done afterwards and their results are recorded here.

Evidence status: **file** = saved output file in Drive; **log** = printed notebook output (keep the executed notebook,
File → Download .ipynb, or re-run the cell with `| tee` into `outputs/` – see "Re-saving evidence" at the end).

## 1. Detection

| Result | Value | Evidence |
|---|---|---|
| BharatPotHole model (YOLO11n, 100 epochs) on its own test split | mAP50 0.531, mAP50-95 0.221, 4.2 ms/img (T4) | file `runs/cv/yolo11n_bharat_test_metrics.json` |
| Run 3 (YOLO11n, RDD2022 India + other countries) on RDD2022 India test, all 4 classes | mAP50 ≈ 0.38–0.41 | file `runs/cv/yolo11n_multi_test_metrics.json` |

**Cross-dataset test, pothole class only, same metric code** (26 Nov, notebook 02 §8) – file `cross_eval.csv`

| Model ↓ / test set → | RDD2022 India (1,155 img, 522 potholes) | BharatPotHole (662 img, 1,150) | IDD hand-labelled (198 frames, 13) |
|---|---|---|---|
| Run 3 – AP@0.5 / frame AUROC | **0.405*** / 0.957 | 0.014 / 0.645 | 0.097 / 0.743 |
| BharatPotHole – AP@0.5 / frame AUROC | 0.038 / 0.742 | **0.511*** / 0.962 | 0.077 / 0.479 |

\* = model tested on its own dataset. IDD evaluated at image size 1280.

**Re-evaluation on the larger IDD test set with 95 % bootstrap intervals** (3 Dec 2026, notebook 04 §A3, T4) – file
`paper/cross_eval_ci.csv`. IDD = the original 198 frames + 311 new frames (second label pack, 3 labellers, labels not
independently reviewed) = 509 frames, 61 pothole boxes in 57 frames. The new frames are dense (a few metres apart), so
the same pothole often appears in several frames; the IDD bootstrap therefore resamples ~30 m blocks of each drive
(`--block-frames 80`, 0.38 m per frame number), not single frames. 1,000 resamples, seed 0, same metric code as above.

| Model ↓ / test set → | RDD2022 India (1,155 img, 522 potholes) | BharatPotHole (662 img, 1,150) | IDD (509 frames, 61 pothole boxes) |
|---|---|---|---|
| Run 3 – AP@0.5 [95 %] | **0.405*** [0.370, 0.451] | 0.014 [0.007, 0.026] | **0.177** [0.075, 0.303] |
| Run 3 – frame AUROC [95 %] | 0.957 [0.944, 0.969] | 0.645 [0.602, 0.686] | 0.735 [0.631, 0.821] |
| BharatPotHole – AP@0.5 [95 %] | 0.038 [0.023, 0.059] | **0.511*** [0.471, 0.550] | 0.020 [0.001, 0.088] |
| BharatPotHole – frame AUROC [95 %] | 0.742 [0.710, 0.776] | 0.962 [0.947, 0.975] | 0.617 [0.500, 0.718] |

RDD and BharatPotHole values are identical to the 26 Nov table (reproducible). Reading: the drop of run 3 from its own
test set to IDD is outside both intervals (domain gap); run 3 is the better detector on IDD (the BharatPotHole model's
AUROC interval reaches chance, 0.5). The IDD AP of run 3 (0.177 vs 0.097 on the 198 frames) is a different, larger test
set, not a better model. Seed repeats and run 4 were not finished in time: single training runs.

**Technique comparison on the 198 IDD frames, run 3** (notebook 01 §11, log) – pothole AP@IoU0.1 / frame AUROC:
size 1280 0.113 / 0.743 · size 1920 0.104 / 0.707 · 1280+TTA 0.108 / 0.725 · road-only 640 tiles 0.061 / 0.665 ·
tiles ×1.5 0.059 / 0.680. Size 1280 chosen for the inventory.

**In-domain fine-tuning** (26 Nov, notebook 02 §7, 2-fold spatial cross-validation, 150 m GPS blocks, 30 m buffer;
fold 0 trained 16/20 epochs – resume failed, best checkpoint used; trained 26 Nov, evaluation re-run from the saved weights on
2 Dec with identical results) – files `finetune_eval.txt`, `crossval_results.json`, `folds.json`; weights `runs/cv/yolo11n_iddft_fold0|1/`

| Model on the same 198 IDD frames | AP@0.1 | found@0.25 | false potholes /100 frames | frame AUROC |
|---|---|---|---|---|
| BharatPotHole model fine-tuned on IDD (cross-val, 960) | 0.008 | 0/13 | 4.5 | 0.547 |
| Run 3 (1280) – **final detector** | 0.113 | 2/13 | 1.5 | 0.743 |
| BharatPotHole model (960, stretched) | 0.087 | 2/13 | 17.7 | 0.453 |

Decision rule fixed before the run: adopt only if false alarms clearly lower AND recall not lower → not adopted (false alarms
3× higher, recall lower). Paired bootstrap of the frame-AUROC difference vs run 3: −0.404 to +0.002 (95 %), i.e. not
statistically clear on its own with 13 potholes; the rejection rests on the pre-set rule, not on AUROC alone.

**In-domain fine-tuning, attempt 2** (3 Dec, notebook 04, same 2-fold spatial cross-validation on the **509-frame** set;
start = BharatPotHole model; 20 epochs per fold, imgsz 960, AdamW lr 0.0005, batch 8; each fold trains on Bharat images +
that fold's IDD frames ×8; best.pt chosen on 600 Bharat validation images, never on IDD) – file `finetune_v2_eval.txt`,
weights `runs/cv/yolo11n_iddft_v2_fold0|1/`

| Model on the same 509 IDD frames (61 potholes) | AP@0.1 | AP@0.3 | found@0.25 | false potholes /100 frames | frame AUROC |
|---|---|---|---|---|---|
| BharatPotHole model fine-tuned on IDD (cross-val, 960) | 0.132 | 0.112 | 4/61 | 2.36 | 0.724 |
| Run 3 (1280) – **final detector** | **0.222** | **0.204** | **13/61** | **1.77** | **0.735** |
| BharatPotHole model (960, stretched) | 0.054 | 0.045 | 9/61 | 17.68 | 0.639 |

Same pre-set rule (adopt only if false alarms clearly lower AND recall not lower than run 3) → **not adopted**: more false
potholes (2.36 vs 1.77 /100 frames) and fewer found (4 vs 13 of 61). Frame-AUROC difference vs run 3: −0.078 to +0.057
(paired bootstrap over frames, 95 %) – not different; vs the Bharat model it starts from: +0.018 to +0.154 – better. So
in-domain fine-tuning clearly improves the Bharat model on IDD, but not to the level of run 3, which stays the final
detector. (This bootstrap resamples single frames, not 30 m blocks, so its intervals are somewhat too narrow.)

**Error taxonomy** (26 Nov, notebook 02 §9, run 3, size 1280, conf ≥ 0.25) – files `error_taxonomy/errors.csv`,
`false_alarms.jpg`, `missed.jpg`, `figure_2x2.jpg`: 2 correct, 11 missed (9 clearly visible, 2 small/distant),
3 false alarms (2 on labelled cracks, 1 on a labelled manhole).

**Stretch inventory** (24 Nov, notebook 02 §3) – files `stretch_inventory/yolo11n_multi_1280/` (`stretch_inventory.csv`,
`sampled_frames.csv`, `damage_map.html`, `run_meta.json`): 9,333 GPS frames → 1,118 sampled (one per 3 m), 55 detections,
37 stretches of ~100 m.

## 2. Risk (exposure proxy)

File `stretch_risk.csv` (notebook 03 §3): road users and vulnerable road users per frame counted with a stock COCO
YOLO11n; traffic_factor about 0.6–1.2×, accident_risk 0.1–0.8 on the stretches treated. A proxy from one drive.

## 3. Costs

File `treatment_catalogue.csv` (= `src/optimize/treatments.csv` in this repo since 2 Dec). Maharashtra PWD SSR 2022-23,
excl. GST: crack sealing 51.135 (₹38/m²) → ₹53/m; pothole patching 8.08 (₹342/m²) → ₹239/m; resurfacing 4.12 + 4.03 +
3.30 tack coat (₹278/m²) → ₹1,946/m; 7.0 m width; share treated 10 % / 20 % and `removes_*` effectiveness are
ASSUMPTIONS. Telangana Common SoR 2022-23 and 2025-26 and T.S. Standard Data 2022-23 (I&CAD, Part I) were searched in
full: no finished road-maintenance item rates (only basic/hire rates, e.g. pot-hole repair machine ₹1,041/h).

## 4. Budget optimizer (30 Nov, final costs, notebook 03 §5) – file `optimizer/comparison.csv`, `optimizer/plan_*.csv`

37 stretches; resurfacing everything = ₹69,25,230.

| Budget | Safety-plan gain vs condition-only (safety risk removed) | 500 unseen re-weightings: safety ≥ condition (median gain) | ±30 % cost changes, 200 draws: safety ≥ condition / treated-stretch overlap (worst 5 %) | Detector errors 30 % miss + 3 % false, 200 draws: wins / % of perfect-detection benefit | Detector errors 60 % miss + 5 % false: wins / % of benefit |
|---|---|---|---|---|---|
| ₹25,000 | +0.0 % (same plan) | 100 % (+0.0 %) | 100 % / 50 % (0 %) | 51 % / 5 % | 42 % / 0 % |
| ₹50,000 | +13.5 % | 68 % (+9.9 %) | 100 % / 50 % (17 %) | 80 % / 45 % | 38 % / 4 % |
| **₹1,00,000** | **+38.4 %** (2.856 vs 2.064) | **92 % (+31.6 %)** | **100 % / 67 % (43 %)** | **99 % / 57 %** | 65 % / 11 % |
| ₹2,00,000 | +2.7 % | 67 % (+1.8 %) | 100 % / 82 % (67 %) | 98 % / 68 % | 94 % / 35 % |
| ₹4,00,000 | +1.7 % | 94 % (+1.3 %) | 100 % / 100 % (78 %) | 89 % / 81 % | 84 % / 61 % |

Source: printed output of notebook 03 §5 (executed copy `03_cpu_tasks.ipynb`), 30 Nov.

The headline gain is measured with the project's own safety-risk model (exposure × defect hazard × damage share), so it
is partly true by construction; the robustness columns test it under weights, costs and detections the plan was not
optimised for.
At ₹1 lakh the safety plan patches d0-S010, d2-S004, d2-S005, d2-S010; the condition plan crack-seals 4 stretches and
patches d0-S004 (traffic 0.63×), d2-S004, d2-S005, leaving the busiest (d2-S010, 1.22×) and most vulnerable (d0-S010,
0.81) stretches' potholes untreated.

## 4b. Optimizer vs simple baselines, full budget curve (3 Dec 2026, CPU, this repository) – files `results/baselines/`

Run: `python -m src.optimize.baselines --inventory results/stretch_inventory.csv --risk results/stretch_risk.csv
--out results/baselines --save-plans results/baselines/plans` (log `run_log.txt`; figure `budget_curve.png/.pdf`).
Same 37 stretches, costs, exposure and removal assumptions as §4; every method checks the budget with the same
₹1,000-rounded costs; 34 budgets (log grid ₹10,000 → ₹69.3 lakh plus the five budgets of §4).
"unseen" = mean over 500 random hazard-weight/exposure re-weightings (seed 7) of the safety risk removed, % of that
draw's maximum (plans fixed, so no method was optimised for it). "pothole det." = pothole detections on treated stretches ×
removal effectiveness (no weights at all).

At ₹1,00,000 (% of maximum):

| Method | Stretches treated | Safety (own objective) | Unseen weights | Pothole det. | Condition |
|---|---|---|---|---|---|
| Safety-weighted knapsack (ours) | 4 | **46.7** | **45.0** | 50.2 | 40.0 |
| Greedy safety-per-rupee | 4 | 46.7 (same plan) | 45.0 | 50.2 | 40.0 |
| Worst-first rule (standard treatment) | 4 | 40.5 | 39.3 | **52.3** | 41.4 |
| Condition-only knapsack (§4 baseline) | 7 | 33.8 | 33.7 | 44.0 | **42.5** |
| Random order (mean of 200) | 6 | 20.5 | 20.4 | 21.7 | 19.2 |
| Worst-first, resurface | 0 (nothing fits) | 0 | 0 | 0 | 0 |

Mean over budgets ≤ ₹4 lakh (21 budgets; above that the rule-based methods stop spending because they never
resurface) – file `summary_upto_4lakh.csv`:

| Method | Unseen weights | Pothole det. | Ours ≥ method (unseen), share of budgets |
|---|---|---|---|
| Safety-weighted knapsack (ours) | **38.9** | 41.5 | – |
| Greedy safety-per-rupee | 38.3 | 40.4 | 100 % |
| Worst-first rule | 36.3 | **43.9** | 100 % |
| Condition-only knapsack | 36.1 | 42.1 | 100 % |
| Random order | 25.2 | 27.3 | 90 % |

Honest reading: under weights it was not optimised for, the safety-weighted plan is never worse than a deterministic
baseline at any budget ≤ ₹4 lakh, but the margin is small (≈0.5 points over the greedy heuristic, ≈2.5–3 points over
worst-first and condition-only). The +38.4 % of §4 is the largest gap of the five budgets, against the weakest
deterministic baseline. On the unweighted pothole-detection measure the worst-first rule is better at 9 of the 21 budgets ≤ ₹4 lakh and equal at the other 12 (mean 43.9 vs 41.5).
Most of the value over random comes from treating damaged stretches first at all.

## 5. RAG

| Result | Value | Evidence |
|---|---|---|
| Index of IRC:82-2015 | 81 pages → 240 chunks, 7/7 key clauses found, 11 contents stubs removed, printed page = viewer page − 7 | log (notebook 03 §4), file `rag_index/irc82_2015.jsonl` |
| Clauses cited by the report, checked by hand against the PDF (24 Nov) | **12/12 correct** (pothole 7.5.3.3–.5 p.31; alligator 7.3.3.3–.5 pp.15–16; longitudinal 7.3.4.3–.5 p.17; transverse 7.3.5.3–.5 p.18) | manual check, team |
| Cited report for the ₹1 lakh plan | 4 stretches, 12 citations, all found via clause structure, citation check OK | files `report.md`, `report.citations.csv` |
| Retrieval on 33 held-out questions (written by a team member from the PDF only; 30 Nov) | BM25 hit@1 55 % / hit@3 79 % / hit@5 85 % / MRR 0.67; dense (bge-small-en-v1.5) 61 / 76 / 82 / 0.69; **hybrid (RRF k=60) 64 / 82 / 85 / 0.73**; 10/10 out-of-scope refused (in/out-of-scope coverage overlaps) | printed output in executed `03_cpu_tasks.ipynb` (cells 1b and 4b) |

Settings of the dense/hybrid retrievers were fixed before evaluation (no tuning on the held-out set).

## 6. GenAI justification step (26 Nov, notebook 03 §6b) – files `report_llm.md`, `report_llm.checks.csv` (raw drafts)

Model Qwen/Qwen2.5-1.5B-Instruct, greedy decoding. Automatic grounding checks (cites only retrieved clauses, only given
numbers, names the optimizer's treatment): 4/4 passed (3 first draft, 1 after one retry). Human faithfulness review of
the 4 paragraphs: 2 with major issues (severity attributed to the wrong clause / frame share treated as IRC severity;
invented cost comparison), 2 with minor citation errors; none fully faithful. The template report (§5) remains the
official cited output. Phi-3.5-mini could not be loaded in free Colab RAM.

## Executed notebooks (evidence)
`03_cpu_tasks.ipynb` (executed copy) contains the printed outputs of: unit tests (45 passed), retrieval comparison
(BM25 / dense / hybrid, with every missed question listed), and the optimizer with all robustness tests.
`02_final_pipeline.ipynb` (executed copy) contains the error taxonomy output (§9). §7c (fine-tuning) is backed by
`finetune_eval.txt` / `crossval_results.json` (re-evaluated 2 Dec from the saved weights, same 150 m split, identical to
26 Nov); §8 (cross-dataset) is backed by the file `cross_eval.csv`.

## Re-saving evidence (optional, as plain text files)

```
PROJECT = '/content/drive/MyDrive/GenAI_Capstone_Project'
IDX = f'{PROJECT}/outputs/rag_index/irc82_2015.jsonl'
for R in ['bm25', 'dense', 'hybrid']:
    !python -m src.rag.eval_retrieval --index {IDX} --eval src/rag/eval_set.csv --retriever {R} --verbose 2>/dev/null | tee {PROJECT}/outputs/retrieval_eval_{R}.txt | grep heldout
```
For notebooks: after running, File → Download .ipynb keeps the outputs; store those copies in Drive `outputs/notebooks/`.
