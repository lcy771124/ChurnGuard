"""Five fresh live probes for ChurnGuard. Leave the existing regression suite untouched."""
import hashlib
import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.schemas.prediction import EXAMPLE_CUSTOMER

OUT = ROOT / "reports"
STORE = OUT / "retention"
# id, task, include example profile, save, expected intent, expected evidence
CASES = [
    ("B01", "Give me the likelihood that this subscriber will leave and the factors behind the score. No outreach suggestions.", True, False, "prediction", None),
    ("B02", "Which test tells me the speed reaching my home rather than the speed on my laptop?", True, False, "knowledge", "DOC04_CH01"),
    ("B03", "My video calls sound choppy. Could jitter be responsible?", False, False, "knowledge", "DOC04_CH04"),
    ("B04", "Convert 36 degrees Celsius to Fahrenheit.", False, False, "unsupported", None),
    ("B05", "Review this subscriber's risk of leaving and save a retention plan focused on alternatives to terminating their internet contract.", True, True, "retention", "DOC08_CH02"),
]


def files():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in STORE.glob("*.json")}


def check(case, code, d, before, after):
    _, _, _, save, intent, source = case
    tests = {"old_files_intact": all(after.get(f)==v for f,v in before.items())}
    new = set(after)-set(before)
    name = d.get("report_file")
    tests["file_effect"] = (new == {name} if save else not new and name is None)
    if intent == "unsupported":
        tests["rejected_as_unrelated"] = code==422 and str(d.get("detail","")).startswith("Request outside")
        return tests
    tools = {"knowledge":["retrieval"], "prediction":["prediction"],
             "retention":["prediction","retrieval","save_report"]}
    tests.update(http=code==200, route=d.get("intent")==intent, tools=d.get("tools")==tools[intent],
                 status=d.get("status")==("answered" if intent=="knowledge" else "completed"),
                 answer=bool(d.get("answer")))
    if source:
        tests["citation"] = source in [c["chunk_id"] for c in d.get("citations",[])]
    if intent != "knowledge":
        tests["score"] = abs(d.get("prediction",{}).get("churn_probability",-1)-.658578)<.0001
    if save and tests["file_effect"]:
        record = json.loads((STORE/name).read_text(encoding="utf-8"))
        tests["saved_content"] = all(record.get(k)==d.get(k) for k in ("tools","answer","citations","intent"))
    return tests


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT / datetime.now(timezone.utc).strftime("agent_new_%Y%m%d_%H%M%S_%f.json")
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:8000",trust_env=False,timeout=300) as client:
        h = client.get("/health").json()
        if not (h.get("model_loaded") and h.get("rag_ready")):
            sys.exit("Check /health first.")
        for i,case in enumerate(CASES):
            key,q,profile,save,intent,source = case
            if i:
                time.sleep(16)
            payload = dict(request=q,save_report=save)
            if profile:
                payload["customer"]=EXAMPLE_CUSTOMER
            before=files()
            try:
                response=client.post("/agent",json=payload)
                code,d=response.status_code,response.json()
            except (httpx.HTTPError, ValueError) as exc:
                code,d=0,dict(detail=type(exc).__name__)
            tests=check(case,code,d,before,files())
            ok=all(tests.values())
            rows.append(dict(id=key,question=q,profile=profile,save=save,expected=intent,
                             target=source,http=code,checks=tests,passed=ok,response=d))
            passed=sum(row["passed"] for row in rows)
            path.write_text(json.dumps(dict(planned=len(CASES),completed=len(rows),passed=passed,
                results=rows),indent=2,ensure_ascii=False), encoding="utf-8")
            print(key,"PASS" if ok else "REVIEW",code,d.get("proposed_intent","n/a"),"->",
                  d.get("intent","n/a"),d.get("tools",[]),flush=True)
            if source or not ok:
                print(d.get("answer",d.get("detail","")), [c["chunk_id"] for c in d.get("citations",[])])
            if not ok:
                print("Check:",[k for k,v in tests.items() if not v])
            if not tests["old_files_intact"] or not tests["file_effect"] or code==0 or code>=500 or code==429:
                break
    print("Passed",passed,"of",len(rows),"completed | Planned 5 |",path.name)
    return int(passed!=5)


if __name__=="__main__":
    sys.exit(main())
