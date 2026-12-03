"""
Code-grounded inspection / funding-justification report for chosen stretches.
Every maintenance statement is a RETRIEVED clause with its citation (document, clause id, page); nothing is free text.
This is deliberately template-based (auditable): an LLM can be added later to rephrase, but it may only cite the clause
ids listed here (verify_citations is run on the finished report, and a failure stops the script).

How a clause is found (per defect and purpose):
  1. structured_lookup - the clause called 'Treatment' / 'Severity' under the heading for that defect (reliable);
  2. otherwise BM25, accepted only if the clause heading mentions the defect (never cite an unrelated clause);
  3. otherwise the report says 'no matching clause found' and cites nothing.

Stretch-specific content (what makes the report more than a template):
  * if a treatment clause lists options by severity (a) low/medium ... b) high ...), only the option matching the stretch's
    provisional severity is shown;
  * potholes: if the inventory has pothole_max_width_m (detect_stretches --cam-height-m), the width is compared with the
    small/medium cut-offs READ FROM the retrieved severity clause text (not hard-coded). Depth cannot be measured from video.

Usage:
    python -m src.rag.make_report --inventory stretch_inventory.csv --index index/irc82_2015.jsonl \\
        [--plan opt_out/plan_safety_<budget>.csv] --out report.md
Without --plan the top --top stretches by damage_score are reported.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.rag.retrieve import Index, load_chunks, structured_lookup, tok

HAZARD = {"pothole": 3.0, "alligator_crack": 2.0, "longitudinal_crack": 1.0, "transverse_crack": 1.0, "crack": 4.0 / 3.0}
DEFECTS = {   # key: (display name, defect keyword in the clause's parent heading, BM25 treatment q, BM25 severity q)
    "pothole": ("Potholes", "pothole", "pothole treatment repair", "pothole severity small medium large depth width"),
    "alligator_crack": ("Alligator (map) cracking", "alligator", "alligator map cracking treatment",
                        "alligator cracking severity levels crack width"),
    "longitudinal_crack": ("Longitudinal cracks", "longitudinal", "longitudinal cracking treatment",
                           "longitudinal cracks severity levels crack width"),
    "transverse_crack": ("Transverse cracks", "transverse", "transverse cracks treatment",
                         "transverse cracks severity levels crack width"),
}
SUBTYPES = ["alligator_crack", "longitudinal_crack", "transverse_crack"]
PURPOSES = (("Recommended treatment", "treatment", 2), ("How the code grades severity", "severity", 3))


def cite(c):
    return f"{c['doc']} clause {c['id'].split('#')[0]}, p.{c['page']}"


def label(c):
    where = " > ".join(x for x in (c.get("path", "").split(" > ")[-1:] + [c["title"]]) if x)
    return f"{c['doc']} clause {c['id'].split('#')[0]} ({where}), p.{c['page']}"


def clean(c):
    t = re.sub(r"\s+", " ", c["text"]).strip()
    return t[len(c["title"]):].strip() if c["title"] and t.startswith(c["title"]) else t


def shorten(t, n):
    if len(t) <= n:
        return t
    cut = t[:n]
    end = cut.rfind(". ")
    return (cut[:end + 1] if end > 80 else cut.rsplit(" ", 1)[0]) + " ..."


def excerpt(c, n=260):
    return shorten(clean(c), n)


def select_by_severity(text, severity):
    """If the clause lists options like 'a) Low and medium ... b) High ...', return only the option(s) that mention
    `severity` (low/medium/high), else None (caller shows the plain excerpt)."""
    if severity not in ("low", "medium", "high"):
        return None
    parts = re.split(r"\s(?=[a-e]\)\s)", text)
    items = [p for p in parts if re.match(r"^[a-e]\)\s", p)]
    chosen = [p for p in items if re.search(rf"\b{severity}\b", p, re.I)]
    return " ".join(chosen) if chosen and len(chosen) < len(items) else None


def parse_pothole_widths(text):
    """(small_max_m, medium_max_m) from a pothole severity clause such as '... small pothole is defined as 25 mm deep and
    200 mm wide. The medium pothole is ... 500 mm wide ...'. None when the text does not give two ascending widths."""
    w = [int(x) for x in re.findall(r"(\d+)\s*mm\s*wide", text)]
    return (w[0] / 1000, w[1] / 1000) if len(w) >= 2 and w[0] < w[1] else None


def find_clause(idx, defect_key, role, bm25_query, keyword):
    """-> (chunk, method) or (None, None)"""
    hits = structured_lookup(idx.chunks, keyword, role)
    if hits:
        return hits[0], "structure"
    kw = tok(keyword)
    for _, c in idx.search(bm25_query, 10):
        if all(w in set(tok(c.get("path", "") + " " + c["title"])) for w in kw):
            return c, "bm25"
    return None, None


def verify_citations(report_text, allowed_ids):
    """Every '[<doc> clause X ...' label in the report must be a clause that was retrieved. Returns the offenders."""
    cited = set(re.findall(r"\[[^\]]*?clause\s+([\w.]+)", report_text))
    return sorted(cited - {a.split("#")[0] for a in allowed_ids})


def _share(r, col):
    v = r.get(col)
    return float(v) if v is not None and pd.notna(v) else 0.0


def defect_list(r):
    """defects to report for one inventory row, whichever class scheme the detector had.
    Crack types are used when the row has real values for them; otherwise the merged crack share. NaN counts as 0."""
    out = [("pothole", _share(r, "pothole_frame_share"))]
    cols = [f"{c}_frame_share" for c in SUBTYPES]
    if all(c in r.index for c in cols) and any(pd.notna(r[c]) for c in cols):
        out += [(c, _share(r, f"{c}_frame_share")) for c in SUBTYPES]
    else:
        out.append(("crack", _share(r, "crack_frame_share")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--min-share", type=float, default=0.02, help="ignore defect types seen in fewer frames than this share")
    ap.add_argument("--out", default="report.md")
    args = ap.parse_args()

    inv = pd.read_csv(args.inventory)
    idx = Index(load_chunks(args.index))
    plan = pd.read_csv(args.plan) if args.plan else None
    if plan is not None:
        inv = inv[inv.stretch_id.isin(plan[plan.treatment != "none"].stretch_id)]
    else:
        inv = inv.sort_values("damage_score", ascending=False).head(args.top)

    lines = ["# Stretch inspection and maintenance justification", "",
             "_Detections are automatic and provisional (see the detector evaluation: on Indian city footage the detector is "
             "a noisy damage indicator). Every maintenance statement below is a retrieved clause with its citation. Severity "
             "from video is a size proxy, NOT the depth/width criteria of the code - depth cannot be measured from video._", ""]
    cites, allowed = [], []
    for _, r in inv.iterrows():
        cov = "yes - read with care" if bool(r.get("low_coverage", False)) else "no"
        lines.append(f"## Stretch {r.stretch_id}")
        lines.append(f"- Length {r.get('length_m', float('nan')):.0f} m | start ({r.get('start_lat', float('nan')):.5f}, "
                     f"{r.get('start_lon', float('nan')):.5f}) | damage score {r.get('damage_score', float('nan')):.1f} | "
                     f"worst provisional severity: {r.get('worst_severity', 'n/a')} | few surveyed frames: {cov}")
        if plan is not None:
            p = plan[plan.stretch_id == r.stretch_id].iloc[0]
            lines.append(f"- Optimiser decision: **{p.treatment}** (cost Rs {p.cost_inr:,.0f} at the treatment rates the optimiser was given - see its treatment catalogue)")
        sev = str(r.get("worst_severity", ""))
        found = False
        for key, share in sorted(defect_list(r), key=lambda kv: -HAZARD[kv[0]]):
            if share < args.min_share:
                continue
            found = True
            if key == "crack":      # merged crack class: the detector does not say which type -> cite each type's treatment
                lines.append(f"- **Cracks (type not distinguished by the detector)**: seen in {share:.0%} of surveyed frames")
                for sub in SUBTYPES:
                    name, kw, qt, _ = DEFECTS[sub]
                    c, how = find_clause(idx, sub, "treatment", qt, kw)
                    if c is None:
                        lines.append(f"  - If {name.lower()}: no matching clause found (not cited)")
                        continue
                    lines.append(f"  - If {name.lower()} - [{label(c)}]: {shorten(select_by_severity(clean(c), sev) or clean(c), 200)}")
                    cites.append({"stretch_id": r.stretch_id, "defect": sub, "purpose": "Recommended treatment",
                                  "doc": c["doc"], "clause": c["id"], "page": c["page"], "method": how})
                    allowed.append(c["id"])
                continue
            name, kw, qt, qs = DEFECTS[key]
            n_det = r.get(f"{key}_detections")
            lines.append(f"- **{name}**: seen in {share:.0%} of surveyed frames"
                         + (f" ({int(n_det)} detections)" if pd.notna(n_det) else ""))
            sev_clause = None
            for purpose, role, _ in PURPOSES:
                c, how = find_clause(idx, key, role, qt if role == "treatment" else qs, kw)
                if c is None:
                    lines.append(f"  - {purpose}: no matching clause found in the indexed documents (not cited)")
                    continue
                text = clean(c)
                if role == "severity":
                    sev_clause = c
                shown = shorten(select_by_severity(text, sev) or text, 300) if role == "treatment" else shorten(text, 260)
                tag = f" (option for {sev} severity)" if role == "treatment" and select_by_severity(text, sev) else ""
                lines.append(f"  - {purpose}{tag} - [{label(c)}]: {shown}")
                cites.append({"stretch_id": r.stretch_id, "defect": key, "purpose": purpose, "doc": c["doc"],
                              "clause": c["id"], "page": c["page"], "method": how})
                allowed.append(c["id"])
            wmax = r.get("pothole_max_width_m") if key == "pothole" else None
            if wmax is not None and pd.notna(wmax) and sev_clause is not None:
                cut = parse_pothole_widths(clean(sev_clause))
                if cut:
                    cls = "small" if wmax <= cut[0] else "medium" if wmax <= cut[1] else "large"
                    lines.append(f"  - Estimated widest pothole {wmax:.2f} m (ground-plane estimate, approximate) -> **{cls}** "
                                 f"by the width cut-offs {cut[0] * 1000:.0f} mm / {cut[1] * 1000:.0f} mm read from "
                                 f"{cite(sev_clause)}. Depth, which the code also uses, cannot be measured from video.")
        if not found:
            lines.append("- No defect type above the reporting threshold; no action recommended from this survey.")
        lines.append("")
    text = "\n".join(lines)
    bad = verify_citations(text, allowed)
    if bad:
        raise SystemExit(f"❌ citation check failed - report cites clauses that were not retrieved: {bad}")
    Path(args.out).write_text(text, encoding="utf-8")
    pd.DataFrame(cites).to_csv(Path(args.out).with_suffix(".citations.csv"), index=False)
    by = pd.Series([c["method"] for c in cites]).value_counts().to_dict() if cites else {}
    print(f"Saved {args.out} and {Path(args.out).with_suffix('.citations.csv')} ({len(inv)} stretches, {len(cites)} citations; "
          f"found by {by}; citation check OK)")


if __name__ == "__main__":
    main()
