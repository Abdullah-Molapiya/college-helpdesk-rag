"""Chat in the terminal to test the bot (no server needed). Run: python chat.py"""
import rag

print("College Helpdesk (type 'exit' to quit)")
while True:
    q = input("\nQuestion: ").strip()
    if q.lower() in ("exit", "quit", ""):
        break
    try:
        res = rag.answer(q)
    except (rag.IndexNotReady, rag.LLMUnavailable) as exc:
        print(f"Error: {exc}")
        continue
    print(f"\n{res['answer']}")
    for s in res["sources"]:
        print(f"  - {s['source']}, page {s['page']}")
