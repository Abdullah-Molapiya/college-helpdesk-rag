"""
Check retrieval only (no LLM): see which chunks come back and how far they are.
Use this to tune DISTANCE_THRESHOLD in config.py.

Run: python search_test.py
"""
import rag
from config import DISTANCE_THRESHOLD

print(f"Threshold = {DISTANCE_THRESHOLD}  (distance below this counts as a match)")
while True:
    q = input("\nQuestion (type 'exit' to quit): ").strip()
    if q.lower() in ("exit", "quit", ""):
        break
    try:
        hits = rag.retrieve(q)
    except rag.IndexNotReady as exc:
        print(exc)
        break
    for h in hits:
        flag = "PASS" if h["distance"] <= DISTANCE_THRESHOLD else "FAIL"
        print(f"\n[{flag}] distance={h['distance']:.3f} | {h['source']} | page {h['page']}")
        print(h["text"][:300].replace("\n", " "))
