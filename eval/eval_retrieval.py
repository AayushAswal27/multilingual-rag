"""Retrieval eval on the PM-KISAN index.

Run from the repo root:
    python -m eval.eval_retrieval

Pages in questions.jsonl are 1-indexed, same as the app's citations.
A question with no pages is off-topic and should be refused.
"""

import json
from collections import defaultdict
from math import comb
from pathlib import Path

from src.language import detect_language
from src.rag import cutoff_for
from src.retriever import Retriever

QUESTIONS = Path(__file__).parent / "questions.jsonl"
K = 5


def chance_of_hit(n_chunks, n_gold, k):
    # odds that k chunks picked at random include one from a correct page
    return 1 - comb(n_chunks - n_gold, k) / comb(n_chunks, k)


def main():
    retriever = Retriever()
    store = retriever.store
    chunk_pages = [
        store.docstore.search(store.index_to_docstore_id[i]).metadata.get("page")
        for i in range(store.index.ntotal)
    ]

    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    stats = defaultdict(lambda: defaultdict(float))
    misses = []

    for q in questions:
        cutoff = cutoff_for(detect_language(q["question"]))
        refused = not retriever.retrieve_relevant(q["question"], max_distance=cutoff)

        if not q["pages"]:
            stats["off-topic"]["n"] += 1
            stats["off-topic"]["refused"] += refused
            continue

        gold = {p - 1 for p in q["pages"]}  # index metadata is 0-indexed
        got = [c.page for c in retriever.retrieve(q["question"], top_k=K)]
        hit = any(p in gold for p in got)
        n_gold = sum(p in gold for p in chunk_pages)

        for group in (q["lang"], "all"):
            s = stats[group]
            s["n"] += 1
            s["hit1"] += got[0] in gold
            s["hitk"] += hit
            s["chance"] += chance_of_hit(len(chunk_pages), n_gold, K)
            s["refused"] += refused

        if not hit:
            misses.append((q["id"], q["question"], q["pages"], [p + 1 for p in got]))

    print(f"{len(chunk_pages)} chunks in the index\n")
    print(f"{'lang':<6}{'n':>4}{'hit@1':>8}{'hit@5':>8}{'chance@5':>10}{'refused':>9}")
    for lang in ("en", "hi", "bn", "ta", "all"):
        s = stats[lang]
        if not s["n"]:
            continue
        n = s["n"]
        print(f"{lang:<6}{int(n):>4}{s['hit1'] / n:>8.0%}{s['hitk'] / n:>8.0%}"
              f"{s['chance'] / n:>10.0%}{int(s['refused']):>9}")

    off = stats["off-topic"]
    print(f"\noff-topic refused: {int(off['refused'])} of {int(off['n'])}")

    if misses:
        print("\nmissed at k=5:")
        for qid, text, gold, got in misses:
            print(f"  #{qid} gold {gold} got {got}  {text}")


if __name__ == "__main__":
    main()
