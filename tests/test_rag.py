import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tests.fixture_code import PAGES
from src.rag import build_index as bi
from src.rag.make_report import parse_pothole_widths, select_by_severity, verify_citations
from src.rag.retrieve import Index, structured_lookup

SKIP = re.compile(r"^(IRC\s*:\s*[\w:\-]+|\d{1,3}|[ivx]{1,4})$", re.I)


def chunks(dedupe=True):
    if not dedupe:                                    # reproduce the OLD behaviour
        orig = bi.drop_toc_duplicates
        bi.drop_toc_duplicates = lambda raw, toc_pages=4, min_body=40: (raw, 0)
        try:
            return bi.build(PAGES, "IRC:TEST", SKIP, toc_pages=1)
        finally:
            bi.drop_toc_duplicates = orig
    return bi.build(PAGES, "IRC:TEST", SKIP, toc_pages=1)


def test_old_index_buries_real_clauses_under_hash_ids():
    ids = [c["id"] for c in chunks(dedupe=False)]
    assert "7.5.3.5#2" in ids          # the real clause lost its clean id to the contents stub


def test_new_index_gives_real_clauses_their_clean_ids():
    cs = chunks()
    ids = [c["id"] for c in cs]
    assert not [i for i in ids if "#" in i]
    treat = [c for c in cs if c["id"] == "7.5.3.5"]
    assert len(treat) == 1 and "premix" in treat[0]["text"]       # the real text, not the stub
    assert len(ids) == len(set(ids))


def test_structure_finds_treatment_clause_where_long_bm25_query_finds_equipment_clause():
    cs = chunks()
    idx = Index(cs)
    old_query = "pothole treatment repair filling patching premix"       # the query the old report used
    assert idx.search(old_query, 1)[0][1]["id"] == "11.2"                 # the bug: equipment clause wins
    assert structured_lookup(cs, "pothole", "treatment")[0]["id"] == "7.5.3.5"
    assert structured_lookup(cs, "pothole", "severity")[0]["id"] == "7.5.3.4"
    assert structured_lookup(cs, "pothole", "causes")[0]["id"] == "7.5.3.3"
    assert structured_lookup(cs, "longitudinal", "treatment")[0]["id"] == "7.3.4.5"
    assert structured_lookup(cs, "alligator", "treatment") == []           # absent -> nothing (caller must not invent)


def test_select_by_severity_picks_only_the_matching_option():
    t = [c for c in chunks() if c["id"] == "7.3.4.5"][0]["text"]
    assert "rubberised" in select_by_severity(t, "medium") and "Remove and replace" not in select_by_severity(t, "medium")
    assert "Remove and replace" in select_by_severity(t, "high")
    assert select_by_severity(t, "none") is None
    assert select_by_severity("Fill and compact the hole.", "high") is None


def test_pothole_width_cutoffs_are_read_from_the_clause():
    t = [c for c in chunks() if c["id"] == "7.5.3.4"][0]["text"]
    assert parse_pothole_widths(t) == (0.2, 0.5)
    assert parse_pothole_widths("no numbers here") is None


def test_coverage_separates_in_scope_from_out_of_scope():
    idx = Index(chunks())
    inside = min(idx.coverage(q) for q in ["how should a pothole be treated", "severity of longitudinal cracks",
                                           "what causes potholes"])
    outside = max(idx.coverage(q) for q in ["recipe for chocolate cake", "who won the football world cup",
                                            "visa requirements for travel to japan"])
    assert outside < 0.5 <= inside


def test_stemmer_unifies_singular_and_plural():
    from src.rag.retrieve import stem
    assert stem("cause") == stem("causes") and stem("pothole") == stem("potholes") and stem("surface") == stem("surfaces")


def test_report_end_to_end(tmp_path):
    idxfile = tmp_path / "idx.jsonl"
    import json
    idxfile.write_text("\n".join(json.dumps(c) for c in chunks()), encoding="utf-8")
    inv = pd.DataFrame([{"stretch_id": "d0-S001", "length_m": 100, "start_lat": 17.5, "start_lon": 78.4, "damage_score": 9.0,
                         "worst_severity": "high", "frames_sampled": 30, "low_coverage": False,
                         "pothole_frame_share": 0.2, "pothole_detections": 6, "pothole_max_width_m": 0.38,
                         "longitudinal_crack_frame_share": 0.1, "transverse_crack_frame_share": 0.0,
                         "alligator_crack_frame_share": 0.0},
                        {"stretch_id": "d0-S002", "length_m": 100, "start_lat": 17.5, "start_lon": 78.4, "damage_score": 2.0,
                         "worst_severity": "low", "frames_sampled": 4, "low_coverage": True,
                         "pothole_frame_share": 0.0, "crack_frame_share": 0.3}])   # merged-crack style row
    invf = tmp_path / "inv.csv"
    inv.to_csv(invf, index=False)
    out = tmp_path / "report.md"
    r = subprocess.run([sys.executable, "-m", "src.rag.make_report", "--inventory", str(invf), "--index", str(idxfile),
                        "--out", str(out)], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr + r.stdout
    txt = out.read_text()
    assert "clause 7.5.3.5" in txt and "clause 11.2" not in txt              # treatment clause, not equipment
    assert "**medium**" in txt and "200 mm / 500 mm" in txt                  # 0.38 m vs cut-offs parsed from the text
    assert "option for high severity" in txt and "Remove and replace" in txt # severity-specific longitudinal option
    assert "type not distinguished" in txt and "few surveyed frames: yes" in txt
    assert "no matching clause found" in txt                                  # alligator/transverse absent in fixture: refuses
    cites = pd.read_csv(out.with_suffix(".citations.csv"))
    assert set(cites["method"]) == {"structure"} and not cites["clause"].astype(str).str.contains("#").any()


def test_verify_citations_catches_a_made_up_clause():
    assert verify_citations("see [IRC:X clause 9.9.9 (A > B), p.1]: text", ["7.5.3.5"]) == ["9.9.9"]
    assert verify_citations("see [IRC:X clause 7.5.3.5 (A > B), p.1]: text", ["7.5.3.5#2"]) == []
