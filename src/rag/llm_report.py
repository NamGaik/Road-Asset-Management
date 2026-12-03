"""
GenAI step of the RAG report: an open language model writes a short funding justification for each chosen stretch,
using ONLY the facts and the IRC clauses that were retrieved for that stretch - then every answer is checked.

Input = what make_report.py already produced (its citations CSV says which clauses were retrieved for which stretch),
plus the inventory, the optimizer plan and (optionally) the risk file.

Checks on every generated paragraph (all must pass, else one corrective retry, else a template paragraph is used):
  1. cites at least one clause, in the form [IRC:82-2015 cl. 7.5.3.5]
  2. cites ONLY clauses retrieved for this stretch            (no invented or wrong clause)
  3. every number in the text appears in the facts/clauses     (no invented costs, shares, depths ...)
  4. names the treatment the optimizer chose                   (does not contradict the plan)
The share of paragraphs that pass is reported - it is a measured result, not a promise.

Usage (Colab, T4 GPU recommended; CPU works but is slow):
    python -m src.rag.llm_report --inventory INV.csv --plan plan_safety_100000.csv --citations report.citations.csv \
        --index irc82_2015.jsonl --risk stretch_risk.csv --out report_llm.md
    --model mock:good / mock:bad  -> fake models for testing the checks without downloading anything
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from src.rag.make_report import DEFECTS, clean, shorten
from src.rag.retrieve import load_chunks

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TREATMENT_WORDS = {"pothole_patching": ["patch"], "crack_sealing": ["seal"], "resurfacing": ["resurfac", "overlay", "renewal"],
                   "none": []}
CITE_RE = re.compile(r"\[\s*([A-Z]{2,4}:[\w:.-]+)\s+cl(?:ause|\.)\s*([\w.]+?)\s*\]")
# any x.y.z(.w) number is a clause reference, however the model formats it ("clause 7.5.3.5", "(7.5.3.5)", "[... cl. 7.5.3.5]")
CLAUSE_RE = re.compile(r"(?<![\d.])(\d+\.\d+(?:\.\d+)+)(?![\d.]*\d)")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
DOC_RE = re.compile(r"\b[A-Z]{2,5}:\s?[\w:.-]+")          # document names such as IRC:82-2015, IRC:SP:20-2002

SYSTEM = ("You are a road maintenance engineer writing a short funding justification for one 100 m road stretch. "
          "Use ONLY the facts and code clauses given. Write one paragraph of 3 to 5 sentences in plain English, no lists, "
          "no headings. Name the chosen treatment in the first sentence. Cite the code clause numbers you rely on in "
          "square brackets, like [IRC:82-2015 cl. 7.3.4.5]. Never mention a clause, number, cost or treatment that is not "
          "given. Say briefly that detections are provisional.\n\n"
          "EXAMPLE (a different stretch, for style only - do not copy its numbers):\n"
          "Crack sealing is recommended for stretch X-S000 because longitudinal cracks were seen in 9% of surveyed frames "
          "and the stretch carries 1.40x the average number of road users. The code recommends crack sealing, preferably "
          "with rubberised bitumen, for low and medium severity cracks [IRC:82-2015 cl. 7.3.4.5]. The planned cost is "
          "Rs 5,300. The detections come from video and are provisional, so the crack width should be confirmed on site "
          "before work starts.")


# ------------------------------------------------------------------ facts and prompt
def _num(x):
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.2f}".rstrip("0").rstrip(".")


def stretch_facts(inv_row, plan_row, risk_row):
    f = [f"Stretch: {inv_row.stretch_id}, length {_num(inv_row.get('length_m', 100))} m"]
    for key, (name, *_rest) in DEFECTS.items():
        s = inv_row.get(f"{key}_frame_share")
        if s is not None and pd.notna(s) and s > 0:
            n = inv_row.get(f"{key}_detections")
            f.append(f"{name}: seen in {round(100 * s)}% of surveyed frames"
                     + (f" ({int(n)} detections)" if n is not None and pd.notna(n) else ""))
    if pd.notna(inv_row.get("worst_severity")):
        f.append(f"Provisional severity from video (size proxy, depth not measurable): {inv_row.worst_severity}")
    if plan_row is not None:
        f.append(f"Optimizer decision: {plan_row.treatment.replace('_', ' ')}, cost Rs {_num(plan_row.cost_inr)}")
    if risk_row is not None:
        f.append(f"Road users per frame relative to an average stretch: {risk_row.traffic_factor:.2f}x; "
                 f"share of pedestrians, cyclists and two-wheelers on a 0-1 scale: {risk_row.accident_risk:.2f}")
    return f


def clause_block(c, doc):
    return f"[{doc} cl. {c['id'].split('#')[0]}] {c['title']} (p.{c['page']}): {shorten(clean(c), 600)}"


def build_prompt(facts, clauses, doc):
    return ("FACTS:\n- " + "\n- ".join(facts) + "\n\nCODE CLAUSES (cite only these):\n"
            + "\n".join(clause_block(c, doc) for c in clauses)
            + "\n\nWrite the justification paragraph for this stretch now.")


# ------------------------------------------------------------------ checks
def numbers(text):
    return {n.replace(",", "").rstrip(".") for n in NUM_RE.findall(text)}


def allowed_numbers(context):
    """numbers in the context, plus the same values written as percentages or fractions (0.70 <-> 70, 13% <-> 0.13)"""
    base = numbers(CLAUSE_RE.sub(" ", context)) | {p for cid in CLAUSE_RE.findall(context) for p in cid.split(".")}
    out = set(base)
    for n in base:
        try:
            v = float(n)
        except ValueError:
            continue
        if 0 < v <= 1:
            out |= {str(round(v * 100)), f"{v * 100:g}"}
        if 1 <= v <= 100 and float(v).is_integer():
            out |= {f"{v / 100:.2f}", f"{v / 100:g}"}
    return out


def check(text, allowed_ids, context, treatment):
    """-> list of problems (empty = passes)"""
    probs = []
    cited = set(CLAUSE_RE.findall(text))
    if not cited:
        probs.append("no clause number cited")
    bad = sorted(cited - allowed_ids)
    if bad:
        probs.append(f"cites clauses that were not retrieved for this stretch: {bad}")
    stripped = CLAUSE_RE.sub(" ", DOC_RE.sub(" ", text))   # clause numbers and document names are not quantities
    extra = sorted(numbers(stripped) - allowed_numbers(context) - {p for cid in allowed_ids for p in cid.split(".")})
    if extra:
        probs.append(f"numbers not found in the facts or clauses: {extra}")
    words = TREATMENT_WORDS.get(treatment, [])
    if words and not any(w in text.lower() for w in words):
        probs.append(f"does not name the chosen treatment ({treatment})")
    return probs


def fallback_paragraph(facts, clauses, doc, treatment):
    """deterministic text used when the model fails the checks twice"""
    c = clauses[0] if clauses else None
    s = f"{facts[0]}. " + " ".join(f + "." for f in facts[1:])
    if c is not None:
        s += f" The applicable code provision is {c['title']} [{doc} cl. {c['id'].split('#')[0]}]."
    return s + " (Template text: the language model's draft did not pass the automatic checks.)"


# ------------------------------------------------------------------ generators
class MockGenerator:
    """'good' writes a grounded paragraph from the prompt; 'bad' invents a clause and a number (tests the checks)"""
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, system, user):
        ids = re.findall(r"\[([A-Z]{2,4}:[\w:.-]+) cl\. ([\w.]+)\]", user)
        dec = re.search(r"Optimizer decision: ([a-z ]+), cost Rs ([\d,]+)", user)
        share = re.search(r"seen in (\d+)% of surveyed frames", user)
        if self.mode == "bad":
            return "Potholes cover 47% of this stretch, so resurfacing is needed [IRC:82-2015 cl. 9.9.9]."
        cite = f"[{ids[0][0]} cl. {ids[0][1]}]" if ids else ""
        return (f"Damage was seen in {share.group(1) if share else 'some'}% of surveyed frames. "
                f"The optimizer chose {dec.group(1) if dec else 'no treatment'} at Rs {dec.group(2) if dec else '0'}. "
                f"The code recommends this treatment {cite}. Detections are provisional.")


class HFGenerator:
    def __init__(self, name, max_new_tokens=230, load_4bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.max_new = max_new_tokens
        if load_4bit:      # 7B-class models on a 16 GB T4 (needs: pip install bitsandbytes accelerate)
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map="auto").eval()
            return
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)          # newer transformers
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)    # older transformers
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def __call__(self, system, user):
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}      # works whether a dict or BatchEncoding comes back
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id if self.tok.pad_token_id is not None
                                      else self.tok.eos_token_id)
        return self.tok.decode(out[0, n_in:], skip_special_tokens=True).strip()


def make_generator(name, load_4bit=False):
    return MockGenerator(name.split(":", 1)[1]) if name.startswith("mock:") else HFGenerator(name, load_4bit=load_4bit)


# ------------------------------------------------------------------ main
def generate_one(gen, facts, clauses, doc, treatment):
    allowed = {c["id"].split("#")[0] for c in clauses}
    prompt = build_prompt(facts, clauses, doc)
    text = gen(SYSTEM, prompt)
    generate_one.drafts = [text]
    probs = check(text, allowed, prompt, treatment)
    if not probs:
        return text, "passed", []
    retry = gen(SYSTEM, prompt + "\n\nYour previous draft had these problems: " + "; ".join(probs)
                + ". Rewrite it, using only the given clauses and numbers.")
    generate_one.drafts.append(retry)
    probs2 = check(retry, allowed, prompt, treatment)
    if not probs2:
        return retry, "passed after retry", probs
    return fallback_paragraph(facts, clauses, doc, treatment), "template fallback", probs + probs2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--citations", required=True, help="report.citations.csv written by make_report")
    ap.add_argument("--index", nargs="+", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--risk", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--load-4bit", action="store_true", help="4-bit quantised loading (bitsandbytes) for 7B models on a T4")
    ap.add_argument("--out", default="report_llm.md")
    a = ap.parse_args()

    inv = pd.read_csv(a.inventory).set_index("stretch_id", drop=False)
    cites = pd.read_csv(a.citations)
    chunks = {c["id"]: c for c in load_chunks(a.index)}
    plan = pd.read_csv(a.plan).set_index("stretch_id") if a.plan else None
    risk = pd.read_csv(a.risk).set_index("stretch_id") if a.risk and Path(a.risk).exists() else None
    gen = make_generator(a.model, a.load_4bit)
    print(f"model: {a.model}")

    lines = ["# Maintenance justification (generated, grounded and checked)", "",
             f"_Each paragraph was written by the language model `{a.model}` from the listed facts and retrieved IRC "
             "clauses only, then checked automatically: it must cite only retrieved clauses, use only given numbers and "
             "name the optimizer's treatment. Paragraphs that failed twice were replaced by template text. "
             "Detections are provisional._", ""]
    log = []
    for sid, grp in cites.groupby("stretch_id", sort=False):
        r = inv.loc[sid]
        p = plan.loc[sid] if plan is not None and sid in plan.index else None
        k = risk.loc[sid] if risk is not None and sid in risk.index else None
        clauses = [chunks[c] for c in dict.fromkeys(grp.clause) if c in chunks]
        doc = grp["doc"].iloc[0]
        treatment = p.treatment if p is not None else "none"
        facts = stretch_facts(r, p, k)
        text, status, probs = generate_one(gen, facts, clauses, doc, treatment)
        lines += [f"## Stretch {sid}", "", text, "",
                  "<details><summary>Evidence used</summary>", "", *[f"- {f}" for f in facts],
                  *[f"- [{doc} cl. {c['id'].split('#')[0]}] {c['title']}, p.{c['page']}" for c in clauses],
                  f"- Check: **{status}**" + (f" (first-draft problems: {'; '.join(probs)})" if probs else ""),
                  "", "</details>", ""]
        d = generate_one.drafts + [""]
        log.append({"stretch_id": sid, "status": status, "problems": " | ".join(probs), "draft_1": d[0], "draft_2": d[1]})
        print(f"  {sid}: {status}" + (f"  <- {'; '.join(probs)}" if probs else ""))
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    lg = pd.DataFrame(log)
    lg.to_csv(Path(a.out).with_suffix(".checks.csv"), index=False)
    vc = lg.status.value_counts().to_dict()
    print(f"\n{len(lg)} stretches | {vc} | first-draft pass rate {vc.get('passed', 0)}/{len(lg)}")
    print(f"Saved {a.out} and {Path(a.out).with_suffix('.checks.csv')} (the .checks.csv has the model's raw drafts)")
    for _, row in lg.iterrows():
        if row.status != "passed":
            print(f"\n--- raw first draft for {row.stretch_id} (failed: {row.problems}) ---\n{row.draft_1}")


if __name__ == "__main__":
    main()
