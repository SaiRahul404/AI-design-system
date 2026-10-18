"""Stale-answer demo. IDENTICAL in project1 and project2.

1. Ask about refunds (in project2 this answer gets cached).
2. Change the refund policy: "30 days" -> "45 days".
3. Ask the same question again.
4. FRESH if the new answer mentions 45 days, STALE if it still says the old policy.
5. Put the original policy back.

Run: .venv\\Scripts\\python stale_demo.py --url http://127.0.0.1:8301
"""

import argparse

import httpx

QUESTION = "What is your refund policy?"


def main(url: str) -> None:
    with httpx.Client(base_url=url, timeout=60) as client:
        original = client.get("/kb/refunds").json()["text"]
        if "30 days" not in original:
            raise SystemExit("Expected the refund policy to mention '30 days'; reset kb.json and restart the API.")
        try:
            first = client.post("/ask", json={"question": QUESTION}).json()
            print(f"1) before the change  [{first['source']:<8}] {first['answer']}")

            update = client.put("/kb/refunds", json={"text": original.replace("30 days", "45 days")}).json()
            print(f"2) policy changed to 45 days (cache entries invalidated: {update.get('invalidated', 'n/a - no cache')})")

            second = client.post("/ask", json={"question": QUESTION}).json()
            print(f"3) after the change   [{second['source']:<8}] {second['answer']}")
            verdict = "FRESH" if "45" in second["answer"] else "STALE"
            print(f"\nResult: {verdict}  ({'the answer reflects the new policy' if verdict == 'FRESH' else 'the answer still shows the OLD policy'})")
        finally:
            client.put("/kb/refunds", json={"text": original})
            print("(original refund policy restored)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="API base URL, e.g. http://127.0.0.1:8301")
    main(parser.parse_args().url)
