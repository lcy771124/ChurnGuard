"""Server-side front end for the existing /agent endpoint."""
import os,json
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
import httpx
import streamlit as st
from scoring import ADD, LOW, result

TASKS={
    "Retention plan":"Review this subscriber's risk of leaving and recommend a retention plan focused on alternatives to terminating their internet contract.",
    "Risk only":"Only predict this customer's churn risk, without retention advice.",
    "Knowledge":"How can I pause AutoPay for a month?",
    "Custom":""
}

def edit(base,prefix):
    billing,services,details=st.tabs(["Billing","Services","Customer"])
    body={}
    def pick(c,k,title,opts=("No","Yes")):
        value=base[k]
        body[k]=c.selectbox(title,opts,index=opts.index(value) if value in opts else 0,
            key=prefix+k,format_func=(lambda v:"Yes" if v else "No") if k=="SeniorCitizen" else str)
    with billing:
        a,b=st.columns(2)
        pick(a,"Contract","Contract",["Month-to-month","One year","Two year"])
        body["tenure"]=b.number_input("Tenure (months)",min_value=0,value=int(base["tenure"]),key=prefix+"tenure")
        for c,k,title in [(a,"MonthlyCharges","Monthly charges ($)"),(b,"TotalCharges","Total charges ($)")]:
            body[k]=c.number_input(title,min_value=0.,value=float(base[k]),step=1.,format="%.2f",key=prefix+k)
        pick(a,"PaymentMethod","Payment method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        pick(b,"PaperlessBilling","Paperless billing")
    with services:
        a,b=st.columns(2)
        pick(a,"PhoneService","Phone service")
        pick(b,"InternetService","Internet service",["No","DSL","Fiber optic"])
        if body["PhoneService"]=="Yes":
            pick(a,"MultipleLines","Multiple lines")
        else:
            body["MultipleLines"]="No phone service"
        if body["InternetService"]=="No":
            body.update(dict.fromkeys(ADD,"No internet service"))
            st.caption("Internet add-ons are set to No internet service.")
        else:
            for i,(k,title) in enumerate(ADD.items()):
                pick((a,b)[i%2],k,title)
    with details:
        a,b=st.columns(2)
        pick(a,"gender","Gender",["Female","Male"])
        pick(b,"SeniorCitizen","Senior citizen",[0,1])
        pick(a,"Partner","Partner")
        pick(b,"Dependents","Dependents")
    return body

def show(d):
    p=d.get("prediction")
    names={"prediction":"Prediction","retrieval":"Retrieval","save_report":"Save report"}
    trace=" → ".join(names.get(t,t) for t in d["tools"])
    status=d["status"].replace("_"," ").title()
    saved=d.get("report_file") and "save_report" in d["tools"]
    badge='<span style="background:#174d51;color:#a4ffea;border-radius:14px;padding:3px 9px;letter-spacing:0">✓ Report saved</span>' if saved else ""
    score=""
    if p:
        prob=float(p["churn_probability"])
        cut=float(p["decision_threshold"])
        ink="#ffb18a" if prob>=cut else "#75e8d5"
        score=f"""<div style="border-top:1px solid #ffffff33;margin-top:12px;padding-top:10px;display:flex;align-items:center;gap:12px;flex-wrap:wrap">
<strong style="font-size:32px">{prob:.2%}</strong><b style="color:{ink}">{escape(p['predicted_outcome'])}</b>
<span style="margin-left:auto;color:#d1e1ed">Threshold {cut:.0%}</span></div>"""
    st.markdown(f"""<div style="background:#112b46;color:white;margin-bottom:14px;padding:16px 18px;border-radius:16px">
<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;font-weight:700;font-size:12px;letter-spacing:1px;color:#7de7d5">{escape(d['intent'].upper())} · {escape(status.upper())}{badge}</div>
<div style="font-weight:600;margin-top:6px">{escape(trace)}</div>{score}</div>""",unsafe_allow_html=True)
    if d["status"] in ("needs_review","partial","insufficient_knowledge"):
        st.warning("Evidence is limited. Review the response before acting.")
    labels=["Overview"]
    if p: labels.append("SHAP")
    if d.get("evidence") or d.get("citations"): labels.append("Sources")
    labels.append("Run details")
    tabs=dict(zip(labels,st.tabs(labels)))
    with tabs["Overview"]:
        st.markdown("**Recommended next step**" if d["intent"]=="retention" else "**Response**")
        answer=d["answer"]
        if p and d["intent"]=="retention":
            summary=f"Estimated churn probability {prob:.2%} at a {cut:.0%} threshold. Model outcome: {p['predicted_outcome']}. "
            answer=answer.removeprefix(summary)
        st.text(answer)
        if d.get("citations"):
            st.caption("Sources · "+", ".join(c["chunk_id"] for c in d["citations"]))
        if d.get("scope"): st.caption(d["scope"])
    if p:
        with tabs["SHAP"]:
            factors=sorted([f for key in ("risk_increasing_factors","risk_reducing_factors") for f in p.get(key,[])],key=lambda f:abs(f["shap_contribution"]),reverse=True)
            for f in factors[:3]:
                value=float(f["shap_contribution"])
                label={**ADD,"InternetService":"Internet service","PaymentMethod":"Payment method","MonthlyCharges":"Monthly charges"}.get(f["feature"],f["feature"])
                color="#b94e30" if value>0 else "#08766d"
                st.markdown(f'<div class="driver">{escape(label)}<b style="color:{color}">{value:+.3f}</b></div>',unsafe_allow_html=True)
            if not factors: st.caption("No contributions returned.")
            if d.get("rationale"): st.text(d["rationale"])
            st.caption("SHAP contributions in log-odds. Positive values raise the model score and negative values lower it.")
    if "Sources" in tabs:
        with tabs["Sources"]:
            if d.get("evidence"): st.text(d["evidence"])
            for c in d.get("citations",[]):
                st.text(c["chunk_id"]+" · "+c["section"])
                u=urlsplit(c["source_url"])
                if u.scheme=="https" and u.netloc in ("www.att.com","att.com"):
                    st.link_button("View AT&T article",c["source_url"])
            if not d.get("citations"): st.caption("No source cited.")
    with tabs["Run details"]:
        rows=[("Planner",d.get("planner_model")),("Intent",d.get("intent")),("Topic",d.get("topic")),("Evidence",d.get("evidence_status"))]
        if "evidence_supported" in d:
            rows.append(("Evidence check","Supported" if d["evidence_supported"] else "Needs review"))
        markup="".join(f'<div class="driver"><span>{k}</span><b style="overflow-wrap:anywhere">{escape(str(v))}</b></div>' for k,v in rows if v is not None)
        st.markdown(markup,unsafe_allow_html=True)
        if saved:
            st.markdown(f'<div style="overflow-wrap:anywhere;font-size:13px;color:#335166">Saved report · {escape(Path(d["report_file"]).name)}</div>',unsafe_allow_html=True)
        with st.expander("Technical details · JSON"):
            st.json({k:d[k] for k in ("created_utc","planner_model","proposed_intent","intent","topic","topic_source","evidence_question","evidence_status","evidence_supported","tools","status") if k in d})

def page():
    title,options=st.columns([1,1.85],vertical_alignment="center")
    title.markdown('<div class="heading">Retention agent</div>',unsafe_allow_html=True)
    task=options.radio("Starting request",list(TASKS),horizontal=True,key="agent_task",label_visibility="collapsed")
    st.markdown("""<style>
[data-testid="stHorizontalBlock"]:has(.st-key-agInput):has(.st-key-agOutput){align-items:stretch!important}
[data-testid="stColumn"]:has(.st-key-agInput),[data-testid="stColumn"]:has(.st-key-agOutput){
align-self:stretch!important;height:auto!important;box-sizing:border-box;
border:1px solid #dce3eb;border-radius:18px;padding:clamp(14px,1.3vw,20px);background:white}
[data-testid="stColumn"]:has(.st-key-agOutput){background:#f0f5f9}
.st-key-agInput,.st-key-agOutput{gap:0.65rem!important}
.st-key-agOutput .driver{gap:12px}
.agHead413{font-size:21px;font-weight:700;margin:5px 0 12px;color:#142c45}
.st-key-agOutput [role="tab"][aria-selected="true"] p{font-weight:700;color:#067368}

.agIdle414{display:flex;align-items:center;justify-content:center;flex-direction:column;text-align:center;padding:24px 16px;min-height:200px}
.agIcon414{background:#d8f2ee;color:#08796f;border-radius:50%;width:68px;height:68px;display:grid;place-items:center}
.agReady414{font-size:21px;font-weight:700;color:#132b45;margin:15px 0 6px}
.agHint414{color:#476078;line-height:1.6;font-size:15px;max-width:340px}
.agHint414 b{color:#086e68}
@media(min-width:800px){
[data-testid="stColumn"]:has(.agIdle414){position:relative;min-height:375px}
.agIdle414{position:absolute;inset:76px 0 12px;min-height:0;box-sizing:border-box}
[data-testid="stColumn"]:has(.agIdle414) :is(div,section):has(.agIdle414){position:static!important}
}
.st-key-agOutput [role="tablist"]{gap:1.15rem}
.st-key-agOutput [role="tab"]:focus:not(:focus-visible){outline:none;box-shadow:none}
.st-key-agOutput .driver:last-child{margin-bottom:8px}
</style>""",unsafe_allow_html=True)
    left,right=st.columns([1,1.06])
    with left,st.container(key="agInput"):
        st.markdown('<div class="eyebrow">01 / INPUT</div><div class="agHead413">Agent request</div>',unsafe_allow_html=True)
        q=st.text_area("Instructions",value=TASKS[task],max_chars=600,height=110,key="agent_q_"+task).strip()
        st.caption("Activity may be recorded. Omit personal identifiers.")
        profile=None
        if task!="Knowledge":
            profiles={"Month-to-month plan":json.loads(Path(__file__).with_name("example.json").read_text(encoding="utf-8-sig")),"Two-year plan":LOW}
            if st.session_state.get("score_pair"):
                profiles["Last prediction in this session"]=st.session_state.score_pair[0]
            if task=="Custom":
                profiles["No profile"]=None
            name=st.selectbox("Customer profile",list(profiles))
            if profiles[name] is not None:
                with st.expander("Review or edit customer details"):
                    profile=edit(profiles[name],"agent41_"+name+":"+str(profiles[name].get("tenure"))+":")
                st.caption(f"{profile['Contract']} · {profile['tenure']} months · ${profile['MonthlyCharges']:.2f}/mo")
        save=False
        if task in ("Retention plan","Custom") and profile is not None:
            save=st.checkbox("Save a report if the evidence supports the plan",key="agent_save_"+task)
        run=st.button("Run agent",type="primary",width="stretch",key="cg_agent_submit")
    payload=dict(request=q,customer=profile,save_report=save)
    with right,st.container(key="agOutput"):
        st.markdown('<div class="eyebrow">02 / OUTPUT</div><div class="agHead413">Agent response</div>',unsafe_allow_html=True)
        if run:
            st.session_state.pop("agent41_pair",None)
            if not q:
                st.warning("Enter a request first.")
                return
            try:
                url=os.getenv("API_BASE_URL","http://127.0.0.1:8000").rstrip("/")+"/agent"
                r=httpx.post(url,json=payload,timeout=300,trust_env=False)
                if r.status_code==422:
                    detail=r.json().get("detail")
                    st.warning(detail if isinstance(detail,str) else "Check the request and customer fields.")
                    return
                r.raise_for_status()
                d=r.json()
                if not isinstance(d,dict) or not {"tools","intent","answer","status"}<=d.keys():
                    raise ValueError()
                st.session_state.agent41_pair=(payload,d)
            except (ValueError,httpx.HTTPError):
                st.error("No confirmed response. Check Activity history before retrying.")
                return
        pair=st.session_state.get("agent41_pair")
        if not pair or pair[0]!=payload:
            hints={
                "Retention plan":"Review the customer profile, then select <b>Run agent</b> to see the risk assessment and suggested next step.",
                "Risk only":"Select <b>Run agent</b> to see the churn probability and the factors behind it.",
                "Knowledge":"Select <b>Run agent</b> to check the knowledge base for an answer and sources.",
                "Custom":"Enter your instructions, then select <b>Run agent</b> to see the response."
            }
            heading="Request changed" if pair else "Ready to run"
            st.markdown(f"""<div class="agIdle414">
<div class="agIcon414" aria-hidden="true"><svg width="34" height="34" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 4h22v18H15l-7 6v-6H5Z"/><path d="M11 11h10M11 16h6"/></svg></div>
<div class="agReady414">{heading}</div>
<div class="agHint414">{hints[task]}</div></div>""",unsafe_allow_html=True)
            return
        show(pair[1])
        if save and not pair[1].get("report_file"):
            st.warning("No saved report was confirmed.")
