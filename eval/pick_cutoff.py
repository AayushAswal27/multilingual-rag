"""Pick the "not found" distance cutoff on dev_questions.jsonl.

Run from the repo root:
    python -m eval.pick_cutoff

Uses only the dev set, so questions.jsonl stays a clean test set.
"""

import json
from pathlib import Path

from src.retriever import Retriever

DEV = Path(__file__).parent / "dev_questions.jsonl"


def main():
    retriever = Retriever()
    rows = [json.loads(line) for line in DEV.open(encoding="utf-8")]

    # a question is refused when even its nearest chunk is past the cutoff
    scored = []
    for r in rows:
        nearest = retriever.retrieve(r["question"], top_k=1)[0].distance
        scored.append((nearest, r["on_topic"], r["lang"], r["question"]))
    scored.sort()

    print("nearest distance per dev question:")
    for d, on, lang, q in scored:
        print(f"  {d:.3f}  {'on ' if on else 'off'}  {lang}  {q}")

    n_on = sum(s[1] for s in scored)
    n_off = len(scored) - n_on
    distances = [s[0] for s in scored]
    candidates = [(a + b) / 2 for a, b in zip(distances, distances[1:])]

    results = []
    for c in candidates:
        kept = sum(on and d <= c for d, on, *_ in scored)
        refused = sum(not on and d > c for d, on, *_ in scored)
        balanced = (kept / n_on + refused / n_off) / 2
        results.append((balanced, c, kept, refused))

    best = max(r[0] for r in results)
    ties = [r for r in results if r[0] == best]
    balanced, cutoff, kept, refused = ties[len(ties) // 2]  # middle of the best range

    print(f"\ncutoff {cutoff:.2f}: keeps {kept}/{n_on} on-topic, refuses {refused}/{n_off} off-topic")


if __name__ == "__main__":
    main()
