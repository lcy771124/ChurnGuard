"""Run from the project root with python -m backend.app.rag.verify_rag."""
import json
from pathlib import Path
from unittest.mock import Mock
from .rag_service import RAGService, LLMServiceError, redact

ROOT = Path(__file__).resolve().parents[3]


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def offline():
    hit = dict(chunk_id="DOC08_CH02", title="Test", section="Options",
               provider="AT&T", text="Move the service.", source_url="https://www.att.com/")
    r, client = Mock(), Mock()
    r.retrieve.return_value = dict(results=[hit], confidence="high", top_score=.8, retrieval_ms=1)
    service = RAGService(r, client)
    service.load()
    try:
        for status, ids, expected in [
            ("answered", ["DOC08_CH02"], "answered"),
            ("partial", ["DOC08_CH02"], "partial"),
            ("answered", ["DOC99_CH99"], "unavailable"),
            ("answered", [], "unavailable"),
            ("insufficient_knowledge", ["DOC08_CH02"], "unavailable"),
            ("insufficient_knowledge", [], "insufficient_knowledge"),
        ]:
            client.generate.return_value = dict(model="mock", usage={}, fallback_used=False,
                answer=json.dumps(dict(status=status, citations=ids, answer="Move the service.")))
            result = service.ask("Customer 1234-ABCDE")
            check(result["status"] == expected, "citation validation")
            check("1234-ABCDE" not in client.generate.call_args.kwargs["user_prompt"], "ID masking")
        check(redact("user@example.com +60123456789") == "[EMAIL] [NUMBER]", "contact masking")
        client.generate.return_value["answer"] = "invalid"
        check(service.ask("test")["error_code"] == "invalid_response", "JSON validation")
        client.generate.side_effect = LLMServiceError("unavailable", status_code=429)
        check(service.ask("test")["error_code"] == "http_429", "API error")
        r.retrieve.return_value["confidence"] = "low"
        client.reset_mock()
        check(not service.ask("test")["llm_called"], "low score")
        client.generate.assert_not_called()
    finally:
        service.close()
    print("Offline checks: PASS")


def main():
    offline()
    cases = [
        ("R01", "What are the alternatives to cancelling my internet service?"),
        ("R02", "What exact retention discount is customer 1234-ABCDE eligible to receive?"),
        ("R03", "How can I apply for a mortgage in Malaysia?"),
    ]
    service = RAGService()
    rows = []
    service.load()
    try:
        for label, question in cases:
            result = service.ask(question)
            ids = [c["chunk_id"] for c in result["citations"]]
            ok = {"R01": result["status"] == "answered" and "DOC08_CH02" in ids,
                  "R02": result["status"] == "insufficient_knowledge" and not ids,
                  "R03": result["status"] == "insufficient_knowledge" and not result["llm_called"]}[label]
            rows.append(dict(case=label, question=redact(question), expected_path=ok, **result))
            print(label, "PASS" if ok else "REVIEW", result["status"], result["confidence"],
                  "LLM:", result["llm_called"], ids, result["error_code"] or "")
            if label == "R01" or not ok:
                print(result["answer"])
    finally:
        service.close()
    path = ROOT / "reports/rag_service_verification.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Report:", path)


if __name__ == "__main__":
    main()
