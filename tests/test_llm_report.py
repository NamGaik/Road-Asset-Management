import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.rag.llm_report import check
from tests.test_rag import chunks

ROOT = Path(__file__).resolve().parents[1]
CTX = "FACTS:\n- Potholes: seen in 13% of surveyed frames (4 detections)\n- Optimizer decision: pothole patching, cost Rs 23,892"


def test_grounded_paragraph_passes():
    t = "Potholes appear in 13% of frames (4 detections). Pothole patching costs Rs 23,892 [IRC:82-2015 cl. 7.5.3.5]."
    assert check(t, {"7.5.3.5"}, CTX, "pothole_patching") == []


def test_invented_clause_number_and_wrong_treatment_are_caught():
    t = "Potholes cover 47% of the stretch, so resurfacing is needed [IRC:82-2015 cl. 9.9.9]."
    probs = " ".join(check(t, {"7.5.3.5"}, CTX, "pothole_patching"))
    assert "9.9.9" in probs and "47" in probs and "pothole_patching" in probs


def test_no_citation_is_caught():
    assert any("no clause number cited" in p for p in check("Patch it.", {"7.5.3.5"}, CTX, "pothole_patching"))


def _report(tmp_path):
    idx = tmp_path / "idx.jsonl"
    idx.write_text("\n".join(json.dumps(c) for c in chunks()), encoding="utf-8")
    inv = pd.DataFrame([{"stretch_id": "d0-S001", "length_m": 100, "damage_score": 9.0, "worst_severity": "high",
                         "pothole_frame_share": 0.2, "pothole_detections": 6, "longitudinal_crack_frame_share": 0.1,
                         "transverse_crack_frame_share": 0.0, "alligator_crack_frame_share": 0.0}])
    plan = pd.DataFrame([{"stretch_id": "d0-S001", "treatment": "pothole_patching", "cost_inr": 23892.0}])
    risk = pd.DataFrame([{"stretch_id": "d0-S001", "traffic_factor": 1.215, "accident_risk": 0.698}])
    for n, d in (("inv", inv), ("plan", plan), ("risk", risk)):
        d.to_csv(tmp_path / f"{n}.csv", index=False)
    r = subprocess.run([sys.executable, "-m", "src.rag.make_report", "--inventory", str(tmp_path / "inv.csv"), "--index",
                        str(idx), "--plan", str(tmp_path / "plan.csv"), "--out", str(tmp_path / "report.md")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return idx


def _llm(tmp_path, idx, model):
    out = tmp_path / f"llm_{model.split(':')[1]}.md"
    r = subprocess.run([sys.executable, "-m", "src.rag.llm_report", "--inventory", str(tmp_path / "inv.csv"),
                        "--citations", str(tmp_path / "report.citations.csv"), "--index", str(idx), "--plan",
                        str(tmp_path / "plan.csv"), "--risk", str(tmp_path / "risk.csv"), "--model", model, "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return out.read_text(), pd.read_csv(out.with_suffix(".checks.csv"))


def test_good_model_passes_and_bad_model_falls_back_to_template(tmp_path):
    idx = _report(tmp_path)
    txt, log = _llm(tmp_path, idx, "mock:good")
    assert list(log.status) == ["passed"] and "pothole patching" in txt and "1.22x" in txt
    txt, log = _llm(tmp_path, idx, "mock:bad")
    assert list(log.status) == ["template fallback"] and "9.9.9" in log.problems[0]
    assert "cl. 9.9.9" not in txt.split("<details>")[0]          # the invented clause never reaches the report text


def test_any_citation_style_counts_but_clause_must_be_retrieved():
    ok = "Pothole patching is planned; clause 7.5.3.5 of IRC:82-2015 recommends premix filling. Cost Rs 23,892."
    assert check(ok, {"7.5.3.5"}, CTX, "pothole_patching") == []
    bad = "Pothole patching is planned (see 7.5.3.9)."
    assert any("7.5.3.9" in p for p in check(bad, {"7.5.3.5"}, CTX, "pothole_patching"))


def test_percent_of_a_given_fraction_is_not_an_invented_number():
    ctx = CTX + "\n- vulnerable share on a 0-1 scale: 0.70"
    t = "Pothole patching is planned because 70% of road users here are vulnerable [IRC:82-2015 cl. 7.5.3.5]."
    assert check(t, {"7.5.3.5"}, ctx, "pothole_patching") == []
    assert any("71" in p for p in check(t.replace("70%", "71%"), {"7.5.3.5"}, ctx, "pothole_patching"))
