"""
PDF (or text) -> clause-level chunks (JSONL) so every retrieved passage can be cited as  <doc> clause <id>, page <n>.

Built for Indian Roads Congress style documents: numbered clauses (7.5.3.5 Treatment), 'SECTION 7' headings and
'Table 5.2 ...' tables. Each chunk keeps its ancestor titles (e.g. 'Disintegration > Potholes > Treatment') because a
clause titled just 'Treatment' is meaningless without its parent.

Usage:
    python -m src.rag.build_index --pdf IRC82_2015.pdf --doc "IRC:82-2015" --out index/irc82_2015.jsonl \
        --expect 7.5.3.5 7.3.3.5 7.3.4.5
    python -m src.rag.build_index --txt page_text.txt ...    (pages separated by form-feed; for testing / fallback)

The PDFs are copyrighted: keep them (and the index) in your own Drive, do not publish them; quote only short excerpts with the citation.
"""
import argparse
import collections
import json
import re
import shutil
import subprocess
from pathlib import Path

CLAUSE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,4})\.?\s+([A-Z(][^\n]{1,140})$")
SECTION = re.compile(r"^SECTION\s*[-:]?\s*(\d{1,2})\s*$", re.I)
TABLE = re.compile(r"^Table\s+(\d{1,2}\.\d{1,2})\b\s*([A-Z(].*)?$")
APPENDIX = re.compile(r"^Appendix[\s-]*(\d+)\b\s*([A-Z(].*)?$")
TOC_TAIL = re.compile(r"\s\d{1,3}$")


def read_pages(pdf=None, txt=None):
    if txt:
        return Path(txt).read_text(encoding="utf-8").split("\f")
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        return out.split("\f")
    from pypdf import PdfReader                       # pip install pypdf
    return [p.extract_text() or "" for p in PdfReader(str(pdf)).pages]


def ancestors(cid, titles):
    """titles of 'x.y.z' ancestors, outermost first, e.g. ['7', '7.5', '7.5.3'] -> their titles"""
    if not re.match(r"^\d", cid):
        return []
    parts = cid.split(".")
    return [titles[".".join(parts[:i])] for i in range(1, len(parts)) if ".".join(parts[:i]) in titles]


def _base(i):
    return re.sub(r"#\d+$", "", i)


def drop_toc_duplicates(raw, toc_pages=4, min_body=40):
    """A clause id that appears twice is usually 'table-of-contents stub' + 'the real clause'. The stub came FIRST, so it
    kept the clean id and the real clause became '10.1#2' - which breaks lookups by clause id. Drop the stub (a heading-only
    duplicate, or any duplicate on a contents page when a later one exists) and give the survivor the clean id back.
    Returns (kept, n_dropped)."""
    body = lambda c: len(" ".join(c["lines"]).strip()) - len(c["title"] or "")
    groups = collections.defaultdict(list)
    for c in raw:
        groups[_base(c["id"])].append(c)
    keep, dropped = [], 0
    for c in raw:
        g = groups[_base(c["id"])]
        others = [o for o in g if o is not c]
        if others:
            has_body = [o for o in g if body(o) >= min_body]
            if body(c) < min_body:
                # a body-less copy has nothing to cite: drop it when a copy with text exists; if EVERY copy is a bare
                # heading (e.g. '7.5.3 Potholes' in the contents and again on the page) keep only the last one
                if has_body or g.index(c) < len(g) - 1:
                    dropped += 1
                    continue
            elif c["page"] <= toc_pages and any(o["page"] > toc_pages and body(o) >= min_body for o in others):
                dropped += 1                              # a contents page that swallowed text, real clause comes later
                continue
        keep.append(c)
    left = collections.Counter(_base(c["id"]) for c in keep)
    for c in keep:
        if left[_base(c["id"])] == 1:
            c["id"] = _base(c["id"])
    return keep, dropped


def build(pages, doc, skip_re, max_chars=2500, toc_pages=4):
    raw, titles, seen = [], {}, collections.Counter()
    cur = None

    def flush():
        nonlocal cur
        if cur and (" ".join(cur["lines"]).strip()):
            raw.append(cur)
        cur = None

    def start(cid, title, page, section=False):
        nonlocal cur
        flush()
        seen[cid] += 1
        uid = cid if seen[cid] == 1 else f"{cid}#{seen[cid]}"
        cur = {"id": uid, "title": title, "page": page, "lines": [title] if title else [], "section": section}
        if seen[cid] == 1:
            titles[cid.replace("Section ", "")] = title

    for pno, page in enumerate(pages, 1):
        for line in (l.strip() for l in page.splitlines()):
            if not line or skip_re.match(line):
                continue
            m = SECTION.match(line)
            if m:
                start(f"Section {m.group(1)}", "", pno, section=True)
                continue
            if cur and cur.get("section") and not cur["title"]:
                cur["title"] = line.title()
                cur["lines"].append(line)
                titles[cur["id"].replace("Section ", "")] = cur["title"]
                continue
            m = CLAUSE.match(line)
            if m and not (pno <= toc_pages and TOC_TAIL.search(line)):
                start(m.group(1), m.group(2), pno)
                continue
            m = TABLE.match(line)
            if m and not (pno <= toc_pages and TOC_TAIL.search(line)):
                start(f"Table {m.group(1)}", (m.group(2) or "").strip(), pno)
                continue
            m = APPENDIX.match(line)
            if m and not (pno <= toc_pages and TOC_TAIL.search(line)):
                start(f"Appendix {m.group(1)}", (m.group(2) or "").strip(), pno)
                continue
            if cur is not None:
                cur["lines"].append(line)
    flush()
    raw, n_dropped = drop_toc_duplicates(raw, toc_pages)
    build.last_dropped = n_dropped

    chunks = []
    for c in raw:
        text = " ".join(c["lines"]).strip()
        base = re.sub(r"#\d+$", "", c["id"]).replace("Section ", "")
        path = " > ".join(ancestors(base, titles))
        parts = [text[i:i + max_chars] for i in range(0, len(text), max_chars)] or [text]
        for k, p in enumerate(parts, 1):
            chunks.append({"doc": doc, "id": c["id"], "title": c["title"], "path": path, "page": c["page"],
                           "part": k, "text": p})
    return chunks


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pdf")
    g.add_argument("--txt")
    ap.add_argument("--doc", required=True, help='document name used in citations, e.g. "IRC:82-2015"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=2500)
    ap.add_argument("--skip-regex", default=r"^(IRC\s*:\s*[\w:\-]+|\d{1,3}|[ivx]{1,4})$",
                    help="header/footer lines to drop (running title, page numbers)")
    ap.add_argument("--expect", nargs="*", default=[], help="clause ids that MUST be found (sanity check)")
    ap.add_argument("--page-offset", type=int, default=0,
                    help="PDF-viewer page minus PRINTED page (cover/contents pages); citations then show the printed page")
    args = ap.parse_args()

    pages = read_pages(args.pdf, args.txt)
    chunks = build(pages, args.doc, re.compile(args.skip_regex, re.I), args.max_chars)
    for c in chunks:                      # keep the viewer page too, cite the printed one
        c["pdf_page"] = c["page"]
        c["page"] = c["page"] - args.page_offset if c["page"] > args.page_offset else c["page"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    ids = [c["id"] for c in chunks]
    print(f"{args.doc}: {len(pages)} pages -> {len(chunks)} chunks ({len(set(ids))} distinct ids). Saved {args.out}")
    print(f"dropped {getattr(build, 'last_dropped', 0)} table-of-contents / stub duplicates | "
          f"ids still carrying a '#n' suffix: {sorted({i for i in ids if '#' in i})[:8] or 'none'}")
    print("first ids:", ids[:12])
    empty = [c["id"] for c in chunks if len(c["text"]) < 40]
    print(f"very short chunks (<40 chars): {len(empty)}  e.g. {empty[:6]}")
    if args.expect:
        missing = [e for e in args.expect if e not in set(ids)]
        print("expected clauses found:", [e for e in args.expect if e not in missing], "| MISSING:", missing or "none")


if __name__ == "__main__":
    main()
