"""
Run every question in questions.txt and check that the bot behaves correctly.
Format (one per line):  question | yes   -> the answer is in the documents
                        question | no    -> it is NOT in the documents, so the bot must refuse

Run: python evaluate.py
"""
import rag
from config import BASE_DIR

lines = (BASE_DIR / "questions.txt").read_text(encoding="utf-8").splitlines()
passed = total = 0

for line in lines:
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    question, _, expected = line.rpartition("|")
    if not question:                      # the line had no '|'
        question, expected = line, ""
    question, expected = question.strip(), expected.strip().lower()

    res = rag.answer(question)
    total += 1
    ok = (expected == "yes" and res["answered"]) or (expected == "no" and not res["answered"])
    passed += ok
    status = "OK  " if ok else "FAIL"
    print(f"\n[{status}] {question}  (expected: {expected or '-'})")
    print(f"   answered={res['answered']} distance={res['best_distance']}")
    print(f"   {res['answer'][:200]}")
    for s in res["sources"]:
        print(f"   - {s['source']}, page {s['page']}")

print(f"\nResult: {passed}/{total} as expected")
