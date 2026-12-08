"""Retrieval-only probe: language detection + top-3 chunks per query. No LLM calls.

Run from the repo root:  .probe-venv/bin/python probe.py
"""

import ast
import collections
import json
import logging
from pathlib import Path

from langdetect import detect, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from src.language import detect_language
from src.retriever import Retriever

logging.disable(logging.CRITICAL)

# read CUTOFFS/DEFAULT_CUTOFF from src/rag.py without importing it (it pulls in the Groq client)
tree = ast.parse(Path("src/rag.py").read_text())
consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
          for t in n.targets if isinstance(t, ast.Name) and t.id in ("CUTOFFS", "DEFAULT_CUTOFF")}
CUTOFFS, DEFAULT_CUTOFF = consts["CUTOFFS"], consts["DEFAULT_CUTOFF"]

RUNS = 20  # the repo doesn't seed langdetect, so its answer can change between calls

# (group, label, query, gold pages 1-indexed or None). "eval#N" = taken from eval/questions.jsonl;
# "mine" = written for this probe.
QUERIES = [
    ("same-q yearly amount", "en eval#1", "How much money does an eligible farmer family get in a year under PM-KISAN?", {2, 10}),
    ("same-q yearly amount", "hi eval#21", "पीएम-किसान योजना में एक किसान परिवार को साल में कितने रुपये मिलते हैं?", {2, 10}),
    ("same-q yearly amount", "hi-roman mine", "PM-Kisan yojana mein ek kisan parivar ko saal mein kitne rupaye milte hain?", {2, 10}),
    ("same-q yearly amount", "bn eval#41", "পিএম-কিষাণ প্রকল্পে একটি কৃষক পরিবার বছরে কত টাকা পায়?", {2, 10}),
    ("same-q yearly amount", "ta eval#46", "பிஎம்-கிசான் திட்டத்தில் ஒரு விவசாயக் குடும்பத்திற்கு ஆண்டுக்கு எவ்வளவு பணம் கிடைக்கும்?", {2, 10}),

    ("same-q instalments", "en eval#2", "In how many instalments is the yearly amount paid, and how much is each one?", {10}),
    ("same-q instalments", "hi eval#22", "हर किस्त कितने रुपये की होती है और साल में कितनी किस्तें मिलती हैं?", {10}),
    ("same-q instalments", "hi-roman mine", "Har kist kitne rupaye ki hoti hai aur saal mein kitni kiste milti hain?", {10}),
    ("same-q instalments", "bn eval#44", "টাকা কয়টি কিস্তিতে দেওয়া হয়?", {10}),
    ("same-q instalments", "ta mine", "ஆண்டுத் தொகை எத்தனை தவணைகளில் வழங்கப்படுகிறது?", {10}),

    ("short", "en", "instalment", None),
    ("short", "en", "eligible farmers", None),
    ("short", "hi", "किस्त", None),
    ("short", "hi", "पात्र किसान", None),
    ("short", "hi-roman", "kist", None),
    ("short", "hi-roman", "kisan paisa", None),
    ("short", "bn", "কিস্তি", None),
    ("short", "bn", "যোগ্য কৃষক", None),
    ("short", "ta", "தவணை", None),
    ("short", "ta", "தகுதியான விவசாயி", None),

    ("code-mixed", "hi+en Devanagari", "PM-KISAN scheme में farmer family को एक साल में कितने पैसे मिलते हैं?", {2, 10}),
    ("code-mixed", "hi+en roman", "PM-KISAN mein ek farmer family ko saal mein kitna amount milta hai?", {2, 10}),
    ("code-mixed", "hi+en Devanagari", "हर installment का amount कितना है और कितनी installments मिलती हैं?", {10}),
    ("code-mixed", "hi+en Devanagari", "Eligible farmers की list कहाँ publish होती है?", {7, 12}),
]


def raw_detect(q):
    seen = collections.Counter()
    for _ in range(RUNS):
        try:
            seen[detect(q)] += 1
        except LangDetectException:
            seen["error"] += 1
    return dict(seen.most_common())


def main():
    retriever = Retriever()
    store = retriever.store
    rows = []
    for group, label, q, gold in QUERIES:
        repo_lang = detect_language(q)
        try:
            probs = [f"{l.lang}:{l.prob:.2f}" for l in detect_langs(q)]
        except LangDetectException:
            probs = ["error"]
        results = store.similarity_search_with_score(q, k=3)
        top = [{"chunk": d.metadata["chunk_id"], "page": d.metadata["page"] + 1, "dist": round(float(s), 3)}
               for d, s in results]
        cutoff = CUTOFFS.get(repo_lang, DEFAULT_CUTOFF)
        rows.append({
            "group": group, "label": label, "query": q, "chars": len(q.strip()),
            "repo_language": repo_lang, "raw_langdetect_20_runs": raw_detect(q), "detect_langs_once": probs,
            "top3": top, "cutoff_used": cutoff, "app_would_refuse": top[0]["dist"] > cutoff,
            "gold_pages": sorted(gold) if gold else None,
            "top1_on_gold": (top[0]["page"] in gold) if gold else None,
            "top3_hits_gold": any(t["page"] in gold for t in top) if gold else None,
        })
    Path("probe_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for r in rows:
        t = " ".join(f"c{x['chunk']}/p{x['page']}/{x['dist']}" for x in r["top3"])
        gold = "" if r["gold_pages"] is None else f" gold{r['gold_pages']} top1:{r['top1_on_gold']} top3:{r['top3_hits_gold']}"
        print(f"[{r['group']}] {r['label']}: {r['query']}")
        print(f"   repo={r['repo_language']}  raw x{RUNS}={r['raw_langdetect_20_runs']}  probs={r['detect_langs_once']}")
        print(f"   top3={t}  cutoff={r['cutoff_used']} refuse={r['app_would_refuse']}{gold}")


if __name__ == "__main__":
    main()
