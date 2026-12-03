# What changed in this review, and how each change was checked

All checks below were run on synthetic or invented data (no GPU, no real PDF available here). Items marked ⚠ need one run on
your real data to confirm.

## Bugs found and fixed
1. **`detect_stretches` ignored the 4-class model (run 4).** `crack` detections never reached `damage_score` (a stretch with
   cracks in 6 of 10 frames scored 0.0) and `manhole`/`patch` detections raised `worst_severity`. Now class names go through
   `src/pipeline/schema.py`; manhole/patch are reported but never scored. *Check:* test with a fake 4-class model; old-vs-new
   `aggregate` gives identical numbers for the 4 RDD classes on 60 random inventories.
2. **Inventory was made at size 640** while your validated setting is 1280. Default is now 1280, written to `run_meta.json`.
3. **Report cited the equipment clause for potholes** (a long BM25 query preferred "Pothole Filling/Patching" over "Treatment").
   Clauses are now found by document structure first (`structured_lookup`), BM25 only as a gated fallback.
   *Check:* test reproduces the old failure and the fix. ⚠ run `eval_retrieval --lookups` and check the printed clauses in the PDF.
4. **Contents-page stubs stole the clean clause ids** (real clauses became `10.1#2`). `drop_toc_duplicates` removes them.
   ⚠ the real PDF's contents layout may differ from my test text: look at the "dropped N" line.
5. **Stemmer:** `causes`→`caus` but `cause` stayed `cause`. Fixed. ⚠ rerun the retrieval evaluation: numbers can move a little.
6. **Optimizer ignored cracks** when the inventory had only a merged `crack` column (plans were identical, "+0.0%").
7. Report crashed/misbehaved on NaN shares in mixed inventories (found by the end-to-end test).

## Additions
- Pothole width in metres (ground-plane model, camera height fitted from labelled manholes) compared with the small/medium cut-offs
  **read from the retrieved IRC clause text**, not hard-coded. Depth is not measurable and the report says so.
- Report shows only the treatment option matching the stretch's severity when the clause lists options by severity.
- Report verifies its own citations and stops if any clause was not retrieved.
- Retrieval evaluation: out-of-scope questions (should not be answered), dev/heldout split, coverage score for a refusal cut-off.
- `--robust N` for the optimizer; `low_coverage` flag for stretches with few frames; `run_meta.json`; 26 tests.

## Known limits (not fixed)
- Split of RDD2022 is random by image: near-duplicate frames may sit in both train and test. Not testable without sequence metadata.
- The only IDD labels are ~200 frames from 3 drives, two of which overlap on the same roads: split by place, not by drive, if you fine-tune.
- GPS noise while stationary inflates cumulative distance, so "100 m" stretches can be slightly shorter.
- RF-DETR code has never been run (its dataset loader does accept the converter's folder layout).

## 24 Nov: detection accuracy - diagnosis and in-domain fine-tuning (`src/cv/idd_crossval.py`, notebook 02 section 7)
- Diagnosis: three independently trained models (RDD2022 run 3, BharatPotHole, PotholeNet) all score ~0.05-0.11 pothole AP on the
  198 IDD frames vs 0.41-0.53 on their own test sets; size/TTA/tiles/ROI/squash did not close the gap -> data (domain) gap.
  IDD potholes are small and flat (median ~155x58 px at 1920x1080) and the roads are covered in patches (190 boxes / 198 frames)
  that no training set marked as "not a pothole"; the example false potholes sit on dark patches/stains and a chalk drawing.
- Fix tried: fine-tune the BharatPotHole model with IDD frames (pothole boxes = positives, the rest of each frame = background),
  imgsz 960, IDD frames oversampled x8. Measured by 2-fold SPATIAL cross-validation (200 m GPS blocks, 30 m buffer, all drives),
  best.pt selected on Bharat val only, pooled predictions, paired bootstrap for the frame-AUROC difference.
  Decision rule fixed in the notebook BEFORE results are seen.
- Also: Bharat label files that mix polygon and box rows (16+5+3 images Ultralytics was discarding) are converted to boxes.
- Checked here: split/build/train/eval run end to end on the real label exports with fake GPS and a fake Bharat folder (1 epoch, CPU);
  folds never split a block; no test frame in its own training set; pothole-only inventory runs through the optimizer. 30 tests.
  NOT checked: whether it actually improves accuracy (needs the GPU run).

## 24 Nov: risk proxy + CPU notebook
- `src/optimize/make_risk_proxy.py`: stretch_risk.csv from the survey video (stock COCO YOLO counts of road users and vulnerable
  road users per sampled frame). A PROXY, documented as such in the file's `source` column. Tested: unit tests + a real
  yolo11n COCO run on 6 real IDD frames.
- `notebooks/03_cpu_tasks.ipynb`: risk -> RAG -> optimizer -> report on a CPU session, reading the inventory from Drive,
  so it can run while notebook 02 section 7 trains on the GPU. 02 also got the risk cell (5a).

## 26 Nov: GenAI generation step + detector-noise test
- `src/rag/llm_report.py`: an open LLM (default Qwen/Qwen2.5-1.5B-Instruct) writes one justification paragraph per chosen
  stretch from its facts and the clauses make_report retrieved; each paragraph is checked (cites >=1 clause, only retrieved
  clauses, only numbers present in the context, names the optimizer's treatment); one corrective retry, then template text.
  Writes report_llm.md + report_llm.checks.csv (pass rate = a result). Tested: mock good/bad models end to end, and the real
  transformers code path with a tiny random local model (gibberish -> caught -> template). The real model was NOT run here.
- budget_optimizer `--detector-noise N --noise-levels miss:fp ...`: simulate missed and false detections, re-plan both
  objectives on the noisy inventory, score on the original; reports win share, median gain and % of the perfect-detection
  plan's risk reduction. Zero-noise test reproduces the plain result exactly. 37 tests.

## 26 Nov (2): cross-dataset detector test
- `src/cv/cross_eval.py` + notebook 02 section 8: each detector scored on RDD2022 India test, BharatPotHole test and the
  198 IDD frames with the same metric code (pothole AP@0.5/0.3, frame AUROC); within- vs cross-dataset cells marked.
  Tested: both YOLO folder layouts, RDD class 3 -> pothole, polygon rows, perfect predictions -> AP 1.0 / AUROC 1.0. 41 tests.
- llm_report: citation check accepts any clause-number style (still must be retrieved), allows % <-> fraction of given
  numbers, ignores document names, example paragraph in the prompt, raw drafts saved.

## 26 Nov (3): error taxonomy + pinned requirements
- `src/pipeline/error_taxonomy.py` + notebook 02 section 9: every pothole false alarm on the 198 IDD frames is sorted
  automatically where the labels say what is there (patch / manhole / crack), the rest marked CHECK (above the road vs
  on the road); missed potholes split small/distant vs visible; errors.csv to fill in, image sheets, a 2x2 report figure.
  Tested with constructed cases and a fake-prediction run on the real label exports. 42 tests.
- requirements.txt now records the versions used (ultralytics 8.4.208).

## 30 Nov: hybrid retrieval + 33-question held-out set
- eval_set.csv: +30 held-out questions written by a team member from the PDF (25 in scope, 5 out of scope).
- retrieve.HybridIndex: BM25 + dense embeddings (BAAI/bge-small-en-v1.5, CLS pooling) fused by reciprocal rank fusion
  (k=60, top-50 each); `eval_retrieval --retriever bm25|dense|hybrid`. Settings fixed BEFORE evaluating on the held-out set.
  Tested with a stand-in embedder and the real transformers code path (tiny local model). 44 tests.
- budget_optimizer `--cost-noise N --cost-spread 0.3`: each treatment's cost varied independently (rate ratios change, as
  between states' schedules); reports overlap of treated stretches with the base plan and the safety-vs-condition win share.
  (The Telangana Common SoR 2022-23 lists no finished bituminous road items - R&B prices them by rate analysis - so a
  direct Telangana comparison was not possible.) Resurfacing cost now includes tack coat (SSR 3.30). 45 tests.

## 2 Dec: results recorded, real costs as default
- RESULTS.md lists every reported number with its date, notebook cell and output file. Earlier notes here that say a
  run was still needed (IDD fine-tuning, real Qwen run, cross-dataset test) are superseded: those runs were done in
  Colab on 24-30 Nov and their results are in RESULTS.md.
- src/optimize/treatments.csv now holds the Maharashtra PWD SSR 2022-23 catalogue (the costs used for all reported
  plans); the old placeholder file is kept as treatments_placeholder.csv for reference only.

## 3 Dec: paper preparation (reviewer-proofing)
- `src/optimize/baselines.py`: worst-first, worst-first-resurface, greedy benefit-per-rupee and random baselines next to the
  two knapsack plans; full budget curve (34 budgets); scores under unseen weights and with no weights (pothole detections
  treated); summaries over all budgets and over budgets <= Rs 4 lakh. RUN on the repository data: results in
  `results/baselines/` and RESULTS.md §4b (the gain over simple baselines is small - see there).
  `scripts/plot_budget_curve.py` draws the paper figure.
- `src/optimize/expert_compare.py`: blind, shuffled rating sheet for 1-2 engineers (`results/expert/expert_ratings.csv`,
  18 damaged stretches) and the comparison (top-k overlap with each plan, Kendall tau-b between engineers). Needs people.
- `src/cv/cross_eval.py --bootstrap N`: 95 % bootstrap intervals (images resampled) for AP@0.5 and frame AUROC.
- `src/cv/train.py --optimizer`: fix the optimizer for seed repeats (runs 1 and 3 had 'auto' pick different ones);
  `src/cv/seed_summary.py`: mean +- sd over seeds (metrics JSONs or cross_eval rows named <model>_s<seed>).
- `src/data/make_label_pack.py --exclude-index`: a second label pack that skips frames already labelled and their
  neighbours (default 10 m).
- `src/rag/llm_report.py --load-4bit`: 7B models on a T4. `src/rag/faithfulness_agreement.py`: blind rating sheet
  across models, Cohen's kappa (plain and linear-weighted) between two raters.
- `notebooks/04_paper_experiments.ipynb`: the GPU and human steps above in one Colab notebook, plus an evidence-collection
  cell. NOT run here (no GPU, data or IRC PDF in this environment).
- 53 tests (8 new).

## 3 Dec (2): dense second label pack -> grouped bootstrap
- The second label pack (311 frames, 509 in total with the first) is dense: frames are a few metres apart, so one
  pothole appears in several consecutive frames (61 pothole boxes are far fewer distinct potholes).
  `cross_eval --block-frames 80` resamples IDD frames in ~30 m blocks per drive (0.38 m per frame number, measured from
  the inventory), so the intervals are not over-confident. Notebook 04 A3 uses it and reads `outputs/labels_v2`.
