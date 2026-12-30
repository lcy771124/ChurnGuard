"""Check a running ChurnGuard server without opening a second local Qdrant client."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import httpx


def main():
    rows = []
    def check(label, response, ok):
        rows.append(dict(test=label, passed=bool(ok), http=response.status_code,
                         response=response.json()))
        print("PASS" if ok else "CHECK", label, response.status_code, flush=True)

    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=140, trust_env=False) as client:
        r = client.get("/health")
        h = r.json()
        ready = r.is_success and h.get("rag_ready") and h.get("knowledge_chunks") == 27
        check("Health", r, ready and h.get("model_loaded"))
        print("RAG ready:", h.get("rag_ready"), "| Chunks:", h.get("knowledge_chunks"))
        paths = client.get("/openapi.json").json()["paths"]
        for route in ["/predict", "/qa"]:
            print(route, "POST registered:", "post" in paths.get(route, {}))
        for name, body in [("Blank", {"question":" "}), ("Too long", {"question":"x"*1001}),
                           ("Extra field", {"question":"test","extra":1})]:
            r = client.post("/qa", json=body)
            check(name, r, r.status_code == 422)
        if ready:
            r = client.post("/qa", json={"question":"How can I apply for a mortgage in Malaysia?"})
            data = r.json()
            check("Local rejection", r, r.status_code == 200 and data.get("llm_called") is False
                  and data.get("status") == "insufficient_knowledge" and data.get("citations") == [])
            r = client.post("/qa", json={"question":"What are the alternatives to cancelling my internet service?"})
            data = r.json()
            sources = data.get("citations", [])
            check("Grounded answer", r, r.status_code == 200 and data.get("status") == "answered"
                  and data.get("llm_called") is True and any(c["chunk_id"]=="DOC08_CH02"
                  and "KM1009500" in c["source_url"] for c in sources))
            print(data.get("answer", data.get("detail")))
            print("Sources:", [s["chunk_id"] for s in sources])
        else:
            print("QA not ready. Live questions skipped.")
    report = Path(__file__).resolve().parents[1]/"reports"/"qa_api_check.json"
    report.parent.mkdir(exist_ok=True)
    passed = sum(r["passed"] for r in rows)
    report.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), passed=passed,
        planned=6, results=rows), indent=2, ensure_ascii=False), encoding="utf-8")
    print("Passed:", passed, "/ 6 | Report:", report.name)
    return int(passed != 6 or "post" not in paths.get("/predict", {}))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except httpx.HTTPError as error:
        sys.exit("Check Uvicorn on port 8000: " + type(error).__name__)
