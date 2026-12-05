"""
Web front end: safety-weighted road maintenance planning (Streamlit).

Runs the budget optimizer live on the saved pipeline outputs in results/ (stretch inventory from the YOLO11n detector,
exposure from the COCO road-user counts, Maharashtra PWD SSR 2022-23 costs). Detection and the LLM are not run here:
they need the IDD video frames and a GPU (notebooks 01-04).

Local run:   pip install -r app/requirements.txt && streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.optimize.budget_optimizer import (build_matrices, evaluate, load_inputs, pick_classes,  # noqa: E402
                                           robustness, solve_mck)

RES = ROOT / "results"
UNIT = 1000.0                       # DP cost resolution in rupees (same as the reported runs)
NAMES = {"none": "No treatment", "crack_sealing": "Crack sealing", "pothole_patching": "Pothole patching",
         "resurfacing": "Resurfacing"}
DEFECTS = {"pothole": "Potholes", "alligator_crack": "Alligator cracking", "longitudinal_crack": "Longitudinal cracks",
           "transverse_crack": "Transverse cracks"}
# IRC:82-2015 clause structure used by the report: x.y.z.4 = severity, x.y.z.5 = treatment (printed pages)
IRC = {"pothole": ("7.5.3", {4: 31, 5: 31}), "alligator_crack": ("7.3.3", {4: 15, 5: 16}),
       "longitudinal_crack": ("7.3.4", {4: 17, 5: 17}), "transverse_crack": ("7.3.5", {4: 18, 5: 18})}

st.set_page_config(page_title="Road Maintenance Planner", page_icon="🛣️", layout="wide")


@st.cache_data
def load():
    inv = pd.read_csv(RES / "stretch_inventory.csv")
    risk = pd.read_csv(RES / "stretch_risk.csv")
    treat = pd.read_csv(ROOT / "src" / "optimize" / "treatments.csv")
    classes = pick_classes(inv)
    inv, treat = load_inputs(inv, risk, treat, classes)
    safety, cond, cost = build_matrices(inv, treat, classes)
    return inv, treat, classes, safety, cond, cost


@st.cache_data
def plan(budget):
    inv, treat, classes, safety, cond, cost = load()
    units = np.ceil(cost / UNIT).astype(int)
    out = {}
    for name, ben in (("safety", safety), ("condition", cond)):
        sel, _ = solve_mck(ben, units, int(budget // UNIT))
        s, c, k = evaluate(sel, safety, cond, cost)
        out[name] = {"sel": sel, "safety": s, "cond": c, "cost": k}
    out["robust"] = robustness(out["safety"]["sel"], out["condition"]["sel"], inv, treat, classes, n=500, seed=7)
    out["max_safety"] = safety.max(axis=1).sum()
    out["max_cond"] = cond.max(axis=1).sum()
    return out


inv, treat, classes, safety, cond, cost = load()
idx = np.arange(len(inv))

# ---------------- sidebar ----------------
st.sidebar.header("Budget")
budget = st.sidebar.select_slider(
    "Maintenance budget (Rs)", options=[10_000, 25_000, 50_000, 75_000, 1_00_000, 1_50_000, 2_00_000, 3_00_000, 4_00_000],
    value=1_00_000, format_func=lambda b: f"Rs {b:,}")
st.sidebar.caption("Resurfacing all 37 stretches would cost about Rs 69.3 lakh, so the budget covers only a few repairs.")
st.sidebar.markdown("---")
st.sidebar.markdown("**Data:** 3 dashcam drives (IDD, Hyderabad), 37 stretches of ~100 m, 1,118 sampled frames.\n\n"
                    "**Costs:** Maharashtra PWD SSR 2022-23, 7.0 m road width.\n\n"
                    "[Code on GitHub](https://github.com/NamGaik/Road-Asset-Management)")

res = plan(budget)
S, C = res["safety"], res["condition"]
gain = 100 * (S["safety"] / C["safety"] - 1) if C["safety"] > 0 else 0.0

# ---------------- header ----------------
st.title("Safety-weighted road maintenance planner")
st.write("Dashcam video → damage inventory → road-user exposure → budget-limited repair plan → IRC:82-2015 citations. "
         "Choose a budget on the left; the optimizer runs live.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Stretches treated", f"{int((S['sel'] != 0).sum())} of {len(inv)}")
m2.metric("Plan cost", f"Rs {S['cost']:,.0f}", f"of Rs {budget:,}", delta_color="off")
m3.metric("Safety risk removed", f"{100 * S['safety'] / res['max_safety']:.1f}%",
          f"{gain:+.1f}% vs condition-only plan")
m4.metric("Robustness (500 re-weightings)", f"{res['robust']['safety_plan_wins_share']:.0%}",
          "safety plan at least as good", delta_color="off")

tab_plan, tab_map, tab_report, tab_results, tab_about = st.tabs(
    ["Repair plan", "Damage map", "IRC evidence", "Project results", "How it works"])


def plan_table(sel):
    rows = []
    for i in idx[sel != 0]:
        r = inv.iloc[i]
        rows.append({"Stretch": r.stretch_id, "Treatment": NAMES[treat.treatment[sel[i]]],
                     "Cost (Rs)": f"{cost[i, sel[i]]:,.0f}",
                     "Potholes (% frames)": f"{100 * r.pothole_frame_share:.0f}%",
                     "Exposure": f"{r.exposure:.2f}"})
    return pd.DataFrame(rows)


with tab_plan:
    a, b = st.columns(2)
    with a:
        st.subheader("Safety-weighted plan (ours)")
        st.caption("Benefit = exposure × hazard weight × damage share × share removed")
        st.dataframe(plan_table(S["sel"]), hide_index=True, width="stretch")
        st.write(f"**Total: Rs {S['cost']:,.0f}** · safety risk removed **{100 * S['safety'] / res['max_safety']:.1f}%** "
                 f"of the maximum")
    with b:
        st.subheader("Condition-only plan (baseline)")
        st.caption("All damage types equal; traffic ignored")
        st.dataframe(plan_table(C["sel"]), hide_index=True, width="stretch")
        st.write(f"**Total: Rs {C['cost']:,.0f}** · safety risk removed **{100 * C['safety'] / res['max_safety']:.1f}%** "
                 f"of the maximum")
    st.info(f"At Rs {budget:,} the safety-weighted plan removes **{gain:+.1f}%** safety risk compared with the "
            f"condition-only plan. It is optimised for safety, so it wins on this score by design; under 500 random "
            f"hazard-weight and exposure draws it is at least as good in "
            f"**{res['robust']['safety_plan_wins_share']:.0%}** of cases.")

with tab_map:
    st.caption("Each stretch drawn from its start to its end GPS point, coloured by damage score "
               "(green < 5, amber 5–15, red ≥ 15). Dark outline = treated in the safety-weighted plan. Hover for details.")
    fmap = folium.Map(location=[inv.start_lat.mean(), inv.start_lon.mean()], zoom_start=14, tiles="Esri.WorldStreetMap")
    for i, r in inv.iterrows():
        col = "#1D9E75" if r.damage_score < 5 else "#EF9F27" if r.damage_score < 15 else "#E24B4A"
        t = treat.treatment[S["sel"][i]]
        pts = [[r.start_lat, r.start_lon], [r.end_lat, r.end_lon]]
        if t != "none":
            folium.PolyLine(pts, weight=16, color="#163F36", opacity=0.6).add_to(fmap)
        folium.PolyLine(pts, weight=8, color=col, tooltip=(
            f"{r.stretch_id} | damage score {r.damage_score} | potholes {r.pothole_frame_share:.0%} of frames | "
            f"exposure {r.exposure:.2f} | plan: {NAMES[t]}")).add_to(fmap)
    st.iframe(fmap.get_root().render(), height=560)

with tab_report:
    st.caption("For each treated stretch: the evidence and the IRC:82-2015 clauses the report cites "
               "(x.x.x.4 = how the code grades severity, x.x.x.5 = recommended treatment). Severity from video is a "
               "size proxy; depth cannot be measured.")
    for i in idx[S["sel"] != 0]:
        r = inv.iloc[i]
        with st.expander(f"{r.stretch_id}: {NAMES[treat.treatment[S['sel'][i]]]}, Rs {cost[i, S['sel'][i]]:,.0f}",
                         expanded=True):
            found = [c for c in classes if r[f"{c}_frame_share"] > 0]
            st.write(" · ".join(f"{DEFECTS[c]}: {r[f'{c}_frame_share']:.0%} of frames" for c in found)
                     + f" · provisional severity: {r.worst_severity}")
            st.write(f"Road users per frame {r.traffic_factor:.2f}× the average stretch; share of pedestrians, cyclists "
                     f"and two-wheelers {r.accident_risk:.2f} (0–1) → exposure {r.exposure:.2f}")
            cites = []
            for c in found:
                base, pages = IRC[c]
                cites += [f"IRC:82-2015 cl. {base}.5 ({DEFECTS[c]}: treatment), p. {pages[5]}",
                          f"IRC:82-2015 cl. {base}.4 ({DEFECTS[c]}: severity), p. {pages[4]}"]
            st.markdown("\n".join(f"- {x}" for x in cites))
    st.caption("All 12 citations of the Rs 1 lakh report were checked by hand against the PDF (12/12 correct). "
               "Hybrid retrieval (BM25 + bge-small, reciprocal rank fusion) on 33 held-out questions: hit@1 64%, "
               "hit@5 85%, MRR 0.73; 10/10 out-of-scope questions refused.")

with tab_results:
    c1, c2, c3 = st.columns(3)
    c1.metric("Pothole AP@0.5, local footage", "0.177", "0.405 on RDD2022 India", delta_color="off")
    c2.metric("Gain at Rs 1 lakh", "+38.4%", "safety vs condition plan", delta_color="off")
    c3.metric("Retrieval MRR", "0.73", "12/12 citations correct", delta_color="off")
    g1, g2 = st.columns(2)
    g1.image(str(RES / "figures" / "cross_dataset_ap.png"),
             caption="Detection: each model is best on its own data; on local footage run 3 scores 0.177")
    g2.image(str(RES / "figures" / "safety_vs_condition.png"),
             caption="Planning: safety risk removed by both plans at five budgets")
    st.image(str(RES / "baselines" / "budget_curve.png"),
             caption="All planning methods across budgets, under unseen weights (a) and on raw pothole detections (b)")

with tab_about:
    st.markdown("""
**Pipeline (5 modules)**
1. **Road stretches**: GPS track of 3 IDD drives (9,333 frames) cut into 37 stretches of ~100 m; one frame every 3 m.
2. **Damage**: YOLO11n (run 3, trained on RDD2022) detects potholes and three crack types at 1280 px, confidence ≥ 0.25.
3. **Exposure**: a stock COCO YOLO11n counts road users; exposure = traffic factor × (1 + VRU share). A proxy, not crash data.
4. **Optimizer**: one treatment per stretch, total cost within budget, maximum safety benefit; exact multiple-choice knapsack
   by dynamic programming. Costs from Maharashtra PWD SSR 2022-23.
5. **Report (RAG)**: IRC:82-2015 split into 240 clause chunks; hybrid search; the report cites only retrieved clauses.
   A Qwen2.5-1.5B draft was also tested; none of 4 drafts was fully faithful, so the template report is the official output.

**What runs on this page:** the optimizer (live) on the saved outputs of modules 1–3. Detection and the LLM need the video
frames and a GPU and were run in the project notebooks.

**Limitations:** single training runs; small local test set (509 frames, 61 potholes); exposure is a video proxy; road width
and treated share are assumptions; Hyderabad footage with Maharashtra rates. A qualified engineer makes the final decision.
""")
