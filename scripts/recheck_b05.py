"""Repeat the original B05 case and checks only. Keep all original evaluation reports."""
from datetime import datetime, timezone
import json
import httpx
from check_new_intents import CASES, OUT, EXAMPLE_CUSTOMER, check, files

case = next(c for c in CASES if c[0] == "B05")
before = files()
with httpx.Client(base_url="http://127.0.0.1:8000",timeout=300,trust_env=False) as client:
    response = client.post("/agent", json={"request":case[1],"customer":EXAMPLE_CUSTOMER,
                                            "save_report":case[3]})
data = response.json()
tests = check(case,response.status_code,data,before,files())
tests["topic"] = data.get("topic")=="contract"
tests["guard"] = data.get("evidence_supported") is True
OUT.mkdir(exist_ok=True)
path = OUT / datetime.now(timezone.utc).strftime("agent_B05_retest_%Y%m%d_%H%M%S_%f.json")
path.write_text(json.dumps(dict(question=case[1],http=response.status_code,checks=tests,
                               response=data),indent=2,ensure_ascii=False), encoding="utf-8")
print("B05", "PASS" if all(tests.values()) else "REVIEW", response.status_code)
print("Topic:", data.get("proposed_topic"), "->", data.get("topic"), data.get("topic_source"))
print("Tools:", data.get("tools"))
print(data.get("answer",data.get("detail")))
print("Evidence:", data.get("evidence"))
print("Sources:", [c["chunk_id"] for c in data.get("citations",[])])
print("Review:",[k for k,v in tests.items() if not v])
print("Retention report:",data.get("report_file"))
print("Test report:",path.name)
