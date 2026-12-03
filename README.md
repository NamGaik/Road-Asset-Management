# RAG-Grounded Road Asset Management – code

Pipeline: dashcam frames + GPS → 100 m stretches → detector → **stretch inventory** → budget optimizer → clause-cited report.
Modules talk through CSV files, so each teammate works in their own folder.

| Folder | Purpose | Notebook |
|---|---|---|
| `src/cv/` | RDD2022 → YOLO conversion (`rdd4` classes, or `idd4` = crack/manhole/patch/pothole), training, model comparison | `01_daily_training` |
| `src/data/` | IDD loader (frames → stretches), label pack for Label Studio, Mapillary, BharatPotHole | `01_daily_training` |
| `src/pipeline/` | `detect_stretches` (inventory), `eval_labels` (score on your hand labels), `ground_plane` + `calibrate_ground` (pothole width in metres), `schema` (class names → table columns) | `02_final_pipeline` |
| `src/optimize/` | safety-weighted multiple-choice-knapsack optimizer + robustness check; `baselines` (budget curve vs simple rules) | `02_final_pipeline`, `04_paper_experiments` |
| `src/rag/` | clause index, structured + BM25 retrieval, retrieval evaluation, cited report | `02_final_pipeline` |
| `tests/` | `python -m pytest -q tests` (52 tests, about 3 s, no GPU needed) | – |

Paper experiments (seeds, run 4, confidence intervals, second label pack, baselines, LLM study): `notebooks/04_paper_experiments.ipynb`.

## The stretch table (the contract between modules)
Always present: `stretch_id, drive, length_m, start/end lat-lon, frames_sampled, low_coverage, pothole_frame_share,
crack_frame_share, worst_severity, damage_score`. Present when the detector has the class: `<class>_detections`,
`<class>_frame_share` (crack types, `manhole`, `patch`). Optional (needs `--cam-height-m`): `pothole_median_width_m`,
`pothole_max_width_m`, `pothole_worst_width_class`. `manhole` / `patch` are never counted as damage.
Teammates: read the file, never edit it by hand.

## Things to say in the report (honestly)
- Every score comes from single training runs; run 1 and run 3 used different optimizers (AdamW vs MuSGD, auto-selected).
- RDD2022 mAP of a 4-class model and a `idd4` model are not comparable (different label definitions). Compare detectors on the
  hand-labelled IDD frames.
- Severity from video is a size proxy. IRC:82 grades potholes by depth and width; depth cannot be measured from video.
- The optimizer's "safety plan beats condition plan" is true by construction; `--robust` shows whether it survives unseen weights.
- Costs in `treatments.csv` are Maharashtra PWD SSR 2022-23 item rates (excl. GST); share of width treated and removal effectiveness are assumptions. See RESULTS.md.
- RAG retrieval and report are keyword/template based (auditable); the IRC PDFs are copyrighted: keep them in your own Drive.
