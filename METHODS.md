# METHODS – exact formulas and settings (taken from the code; results are in RESULTS.md)

Where a value comes from a file in Google Drive (`GenAI_Capstone_Project/outputs/`), the path is given; open it and
copy the value from there.

## 1. Detection (YOLO)

| Item | Value | Where to find it |
|---|---|---|
| Model | YOLO11n (Ultralytics 8.4.208), trained on a Colab T4 GPU | `requirements.txt`; notebook 01 |
| Final detector | "run 3" `yolo11n_multi`: RDD2022 India + other countries (training only), 4 classes: longitudinal crack, transverse crack, alligator crack, pothole | `runs/cv/yolo11n_multi/` |
| Second detector | `yolo11n_bharat`: BharatPotHole (CC BY-SA 4.0, per its Kaggle page), 1 class pothole | `runs/cv/yolo11n_bharat/` |
| Training settings (epochs, image size, batch, optimiser, learning rate, augmentation) | Exactly as used: | `runs/cv/<run>/args.yaml` (written by Ultralytics for every run) |
| Training curves, confusion matrix | | `runs/cv/<run>/results.csv`, `results.png`, `confusion_matrix.png` |
| Test-split metrics (mAP50, mAP50-95, precision, recall, speed) | | `runs/cv/<run>_test_metrics.json` |
| Inventory settings | image size 1280, confidence ≥ 0.25, one frame every 3 m, stretches of ~100 m by GPS distance | `stretch_inventory/yolo11n_multi_1280/run_meta.json` |
| Cross-dataset test | pothole AP@0.5, AP@0.3, frame-level AUROC (does the frame contain a pothole?), same code for every model and test set | `src/cv/cross_eval.py`; `cross_eval.csv` |
| IDD fine-tuning | start from `yolo11n_bharat`; Bharat data + IDD frames repeated ×8; image size 960; AdamW, lr0 0.0005; 2-fold spatial cross-validation, 150 m GPS blocks, frames within 30 m of a test frame dropped; split seed 0 | `src/cv/idd_crossval.py`; `folds.json`; `runs/cv/yolo11n_iddft_fold0|1/args.yaml` |

## 2. Risk (exposure proxy) – `src/optimize/make_risk_proxy.py`

A stock COCO YOLO11n (image size 640, confidence ≥ 0.3) counts objects in every sampled frame.
- road users = person, bicycle, motorcycle, car, bus, truck; vulnerable road users (VRU) = person, bicycle, motorcycle
- traffic_factor_i = (road users per frame in stretch i) / (mean over all stretches), clipped to [0.25, 4]
- accident_risk_i = (VRU per frame in stretch i) / (max over all stretches) → 0 to 1
- **exposure_i = traffic_factor_i × (1 + accident_risk_i)**

## 3. Budget optimizer – `src/optimize/budget_optimizer.py`

Notation: stretch i, defect class c, treatment t ∈ {none, crack sealing, pothole patching, resurfacing};
share_ic = share of sampled frames in stretch i with defect c (from the inventory); removes_tc = share of defect c removed
by treatment t (`treatments.csv`, assumption); L_i = stretch length (m); cost_per_m_t from `treatments.csv`.

- **Hazard weights:** pothole 3, alligator crack 2, longitudinal crack 1, transverse crack 1 (assumption; tested by the
  robustness test below)
- **Safety benefit:** S_it = exposure_i × Σ_c hazard_c × share_ic × removes_tc
- **Condition benefit (baseline):** C_it = 100 × (1/4) Σ_c share_ic × removes_tc (all defects equal, no traffic)
- **Cost:** cost_it = L_i × cost_per_m_t
- **Problem:** choose exactly one t per stretch to maximise Σ_i benefit_i,t(i) subject to Σ_i cost_i,t(i) ≤ budget
  (multiple-choice knapsack), solved exactly by dynamic programming with costs rounded up to ₹1,000 units.
- The safety plan maximises S, the condition plan maximises C; both are scored on S and C at the same budget.
  Gain = (S of safety plan − S of condition plan) / S of condition plan.
- Budgets: ₹25,000, ₹50,000, ₹1,00,000, ₹2,00,000, ₹4,00,000.

**Robustness tests (all on the same 37 stretches):**
| Test | What changes | Draws | Seed |
|---|---|---|---|
| Re-weighting (`--robust`) | each hazard weight × lognormal(0, 0.5); each stretch's exposure × lognormal(0, 0.5); the two FIXED plans are re-scored | 500 | 7 |
| Cost change (`--cost-noise`) | each treatment's cost × uniform(0.7, 1.3); both plans re-optimised | 200 | 13 |
| Detector errors (`--detector-noise`) | inventory taken as truth; each damaged frame missed with p = 0.3 (0.6), each clean frame falsely flagged with p = 0.03 (0.05); plans made on the noisy inventory, scored on the true one | 200 per level | 11 |

**Costs** (Maharashtra PWD SSR 2022-23, excl. GST; width 7.0 m assumed):
crack sealing 51.135 ₹38/m² × 7.0 × 0.2 = ₹53.2/m · pothole patching 8.08 ₹342/m² × 7.0 × 0.1 = ₹239.4/m ·
resurfacing (4.12 ₹193 + 4.03 ₹67 + 3.30 tack coat ₹18 = ₹278/m²) × 7.0 = ₹1,946/m.
removes_tc (assumption): crack sealing 0 / 0.3 / 0.8 / 0.8 (pothole / alligator / longitudinal / transverse);
patching 0.9 / 0.2 / 0 / 0; resurfacing 1 / 1 / 1 / 1.

## 4. RAG – `src/rag/build_index.py`, `retrieve.py`, `eval_retrieval.py`, `make_report.py`

- **Source:** IRC:82-2015 (81 PDF pages). Printed page = PDF-viewer page − 7.
- **Chunking:** one chunk per numbered clause (e.g. 7.5.3.5) or table; each chunk keeps its parent titles
  (e.g. "Disintegration > Potholes > Treatment") and its printed page; table-of-contents stubs removed → 240 chunks.
- **Report citations (used in the final report):** found by clause structure, not by search: for a defect clause x.y.z,
  x.y.z.3 = causes, x.y.z.4 = severity, x.y.z.5 = treatment. The report stops if it would cite a clause not retrieved.
- **BM25 (keyword):** k1 = 1.5, b = 0.75; clause titles and parent titles counted 3× ; small synonym list.
- **Dense:** BAAI/bge-small-en-v1.5, CLS pooling, L2-normalised, max 512 tokens, cosine similarity.
- **Hybrid:** reciprocal rank fusion of the BM25 and dense top-50 lists, score = Σ 1/(60 + rank).
- **Out-of-scope refusal:** answer only if the best chunk covers ≥ 0.5 of the question's content words (idf-weighted).
- **Evaluation set:** `src/rag/eval_set.csv`; held-out = 33 in-scope questions (written by a team member from the PDF
  only) + 10 out-of-scope; metrics hit@1, hit@3, hit@5 (expected clause in the top k), MRR. Settings fixed before the run.

## 5. GenAI justification – `src/rag/llm_report.py`

- Model Qwen/Qwen2.5-1.5B-Instruct (open weights), greedy decoding (no sampling), max 230 new tokens.
- Input per stretch: the stretch's facts (damage shares, exposure, chosen treatment, cost) + only the clauses retrieved
  for it. The prompt (system message and one example) is in the code (`SYSTEM`).
- Automatic checks: cites ≥ 1 clause; cites only retrieved clauses; uses only numbers present in the input; names the
  optimizer's treatment. Fail → one corrective retry → else a template paragraph.
- Human review: each paragraph read against the clauses (results in RESULTS.md §6).
