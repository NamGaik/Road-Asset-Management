# Paper plan

Working title: *From Dashcam to Clause: An Auditable, Standards-Grounded Pipeline for Budget-Constrained Road
Maintenance on Indian Roads*

## Target venue (check dates on the official sites; they were not confirmed there on 3 Dec 2026)
| Venue | Deadline (unconfirmed) | Notes |
|---|---|---|
| IEEE ITSC 2027 (main target) | ~1 Mar 2027 (aggregator sites) | 6 pages; needs items A1–A4 and B below |
| ACM COMPASS 2027 | not yet announced (2026 round 1 was in March) | strong fit: computing for development, India |
| TRB Annual Meeting 2028 | likely ~1 Aug 2027 (inferred from earlier years) | more time for the engineer comparison and more labels |

## Claims the evidence supports (and ones it does not)
- Supported: end-to-end auditable pipeline; every report citation verified (12/12); hybrid retrieval 64/82/85 % hit@1/3/5;
  a large cross-dataset gap on Indian dashcam roads (AP@0.5 0.41 → 0.10), explained by patches/manholes/cracks
  (error taxonomy); automatic grounding checks passed by LLM paragraphs that humans judged unfaithful (n = 4: to be enlarged).
- Supported, with care: the safety-weighted knapsack is never worse than four simple baselines under unseen weights for
  budgets ≤ ₹4 lakh, **but the margin is small** (RESULTS.md §4b). Do not lead with "+38.4 %"; show the budget curve.
- Not supported (yet): that the detector produces a reliable inventory on the target roads (2/13 potholes found);
  anything about real accident reduction (exposure is a proxy from one drive).

## Status of the reviewer-proofing items
| # | Item | Code | Run | Who / what is needed |
|---|---|---|---|---|
| B | Optimizer baselines + budget curve | ✅ `src/optimize/baselines.py` | ✅ `results/baselines/` | – |
| B2 | Engineer comparison | ✅ `src/optimize/expert_compare.py` | ⏳ sheet ready: `results/expert/expert_ratings.csv` | 1–2 civil/PWD engineers, ~1 h each |
| A1 | 3 seeds of the final detector, mean ± sd | ✅ `train.py --optimizer`, `seed_summary.py` | ⏳ notebook 04 §A1 | T4 GPU (3 × run 3's training time) |
| A2 | Run 4 (`idd4`, patches/manholes as classes) on IDD | ✅ (existing converter) | ⏳ notebook 04 §A2–A3 | T4 GPU |
| A3 | Bootstrap 95 % intervals for every model × test set | ✅ `cross_eval.py --bootstrap` | ⏳ notebook 04 §A3 | T4 GPU, ~30 min |
| A4 | Larger IDD test set (~1,000 more frames, new places) | ✅ `make_label_pack --exclude-index` | ⏳ notebook 04 §A4 | labellers (team) |
| D | LLM study: 18 stretches × 3 models × 2 blind raters, kappa | ✅ `llm_report --load-4bit`, `faithfulness_agreement.py` | ⏳ notebook 04 §D | T4 GPU + 2 raters |
| E | RAG: more questions from a second author; optionally a second IRC document | – | ⏳ | team member who has not seen the dev set; write questions from the PDF only, before running anything |
| C | Evidence (args.yaml, metrics JSONs, logs, executed notebooks) in the repository | ✅ notebook 04 §C | ⏳ | copy `paper_evidence.zip` into `results/evidence/` and commit |
| W | Related work (RDD challenges, pavement management optimisation, RAG over engineering codes) | – | ⏳ | read and cite real papers only; verify every reference |

Order suggested for an ITSC deadline: A4 labelling starts now (longest) → A1/A2 training in parallel → A3 when both
are done → D → writing. If A4 cannot reach ~50+ potholes in time, present detection on IDD as a limitation and a
diagnosis (gap + error taxonomy), not as a result.

## Outline (6 pages, ITSC style)
1. Introduction – the maintenance problem in Indian cities; why auditability (IRC clauses) matters; contributions.
2. Related work – road damage detection and its cross-domain gap; pavement maintenance prioritisation; RAG/LLMs for
   engineering standards and their faithfulness.
3. Pipeline – stretches, detector, exposure proxy, knapsack, structure-aware retrieval, citation verification, LLM step.
4. Experiments – (a) detection within/cross-dataset with CIs and seeds, error taxonomy; (b) optimizer vs baselines,
   budget curve, robustness (weights, costs, detector noise), engineer agreement; (c) retrieval; (d) LLM faithfulness.
5. Discussion and limitations – detector recall on target roads, proxy exposure, single city, depth not measurable,
   assumed removal effectiveness, copyright of IRC documents.
6. Conclusion.
