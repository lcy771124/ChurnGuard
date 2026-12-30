"""Single-profile scoring using the deployed prediction API."""
import os
import json
from pathlib import Path
import httpx
import streamlit as st
from html import escape

ADD = {"OnlineSecurity":"Online security","OnlineBackup":"Online backup",
       "DeviceProtection":"Device protection","TechSupport":"Technical support",
       "StreamingTV":"Streaming TV","StreamingMovies":"Streaming movies"}
LOW = dict(gender="Male",SeniorCitizen=0,Partner="No",Dependents="No",tenure=13,
           PhoneService="Yes",MultipleLines="No",InternetService="No",Contract="Two year",
           PaperlessBilling="No",PaymentMethod="Mailed check",MonthlyCharges=19.75,TotalCharges=265.75)
LOW.update(dict.fromkeys(ADD,"No internet service"))

def send(profile):
    url=os.getenv("API_BASE_URL","http://127.0.0.1:8000").rstrip("/")+"/predict"
    try:
        response=httpx.post(url,json=profile,trust_env=False,timeout=25)
        if response.status_code==422:
            errors=response.json().get("detail",[])
            if isinstance(errors,list) and errors:
                e=errors[0]
                st.error(" · ".join([str(e["loc"][-1]),e["msg"]]))
            else:
                st.error("Please check the profile values.")
            return None
        response.raise_for_status()
        return response.json()
    except (ValueError,httpx.HTTPError):
        st.error("Prediction unavailable. Check the API and Activity history before retrying.")
        return None

def result(data):
    prob=float(data["churn_probability"])
    cut=float(data["decision_threshold"])
    name=escape(str(data["predicted_outcome"]))
    color="#bb4e2f" if data.get("predicted_churn",prob>=cut) else "#08766d"
    st.markdown(f"""<div class="scorebox"><div class="eyebrow">CHURN PROBABILITY</div>
<div class="scoreline">{prob:.2%}<span style="color:{color}">{name}</span></div>
<div class="track"><div style="width:{prob:.5%};background:{color}"></div><i style="left:{cut:.5%}"></i></div>
<div class="sub">Decision threshold · {cut:.0%}</div></div>""",unsafe_allow_html=True)
    factors=sorted([f for key in ("risk_increasing_factors","risk_reducing_factors")
                    for f in data.get(key,[])], key=lambda x:abs(x["shap_contribution"]),reverse=True)
    if factors:
        st.markdown("**Largest model contributions**")
        for f in factors[:3]:
            value=float(f["shap_contribution"])
            st.markdown(f'<div class="driver">{escape(str(f["feature"]))}<b style="color:{"#bb4e2f" if value>0 else "#08766d"}">{value:+.3f}</b></div>',unsafe_allow_html=True)
        st.caption("SHAP values in log-odds. Positive values increase the model score. These associations do not establish causation.")

def page():
    st.markdown("""<style>
    :is(.stHorizontalBlock,[data-testid="stHorizontalBlock"]):has(.st-key-cgedit):has(.st-key-cgoutput){align-items:stretch!important}
    :is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgedit),:is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgoutput){align-self:stretch!important;height:auto!important;box-sizing:border-box;}
    :is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgedit),:is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgoutput){border-radius:18px!important;padding:clamp(15px,1.5vw,25px)!important;border:1px solid #dbe4ed!important;box-shadow:0 5px 16px #10243e06}
    :is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgedit){background:white!important}
    :is(.stColumn,[data-testid="stColumn"]):has(.st-key-cgoutput){background:#112b46!important;border-color:#112b46!important}
    .cgcap{font:bold 10px/16px sans-serif;letter-spacing:1.65px;color:#087970}
    .cgtitle{font-size:21px;font-weight:730;letter-spacing:-.55px;color:#152e48;line-height:1.35;margin-top:3px}
    .st-key-cgoutput .cgcap{color:#7be1d5}
    .st-key-cgoutput .cgtitle{color:white}
    .cgsoft{color:#c0d0df;font-size:13px;line-height:1.5}
    .cgprob{font-size:clamp(32px,3.5vw,52px);font-weight:720;letter-spacing:-1.5px;color:white;line-height:1.15}
    .cgrow{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap}
    .cgflag{font-size:13px;font-weight:700;padding:4px 10px;border-radius:20px;background:#ffffff14}
    .cgline{border-top:1px solid #ffffff27;padding-top:12px;margin-top:12px}
    .cgfactor{font-size:14px;color:#edf5ff;padding:5px 0}
    .cgbar{position:relative;height:8px;border-radius:10px;background:#37536b;margin:16px 0 10px}
    .cgbar i{height:18px;width:2px;position:absolute;top:-5px;background:white}
    .cgbar div{height:100%;border-radius:8px}
    .st-key-cgedit [role="tablist"]{gap:16px}
    .st-key-cgedit [role="tab"]{padding:0 1px}
    .st-key-cgedit [role="tab"] p{font-size:14px}
    .st-key-cgselect{margin-bottom:5px}
    .st-key-cgoutput{padding-bottom:5px}
    .st-key-cgselect button{white-space:normal}
    @media(max-width:760px){
      :is(.stHorizontalBlock,[data-testid="stHorizontalBlock"]):has(.st-key-cgedit):has(.st-key-cgoutput)>:is(.stColumn,[data-testid="stColumn"]){width:100%!important;flex:1 1 100%!important}
    }
    </style><div class="heading">Churn prediction</div>""",unsafe_allow_html=True)
    presets={"Two-year plan":LOW}
    sample=Path(__file__).with_name("example.json")
    if sample.is_file():
        presets["Month-to-month plan"]=json.loads(sample.read_text(encoding="utf-8-sig"))
    with st.container(key="cgselect"):
        choose,reset=st.columns([3,1],vertical_alignment="bottom")
        label=choose.radio("Sample customer profile",list(presets),horizontal=True)
        if reset.button("Reset profile",width="stretch",help="Restore the selected example without running a prediction."):
            st.session_state["cg_revision"]=st.session_state.get("cg_revision",0)+1
            st.session_state.pop("score_pair",None)
        prefix=label+str(st.session_state.get("cg_revision",0))+":"
    left,right=st.columns([1.46,1],vertical_alignment="top")
    with left, st.container(key="cgedit"):
        st.markdown('<div class="cgcap">01 &nbsp; / &nbsp; INPUT</div><div class="cgtitle">Customer profile</div>',unsafe_allow_html=True)
        billing,services,details=st.tabs(["Billing","Services","Customer"])
        base=presets[label]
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
        run=st.button("Run prediction",key="cg_predict_submit",type="primary",width="stretch")
        st.caption("Each run adds a history entry when storage is available.")
    with right,st.container(key="cgoutput"):
        st.markdown('<div class="cgcap">02 &nbsp; / &nbsp; OUTPUT</div><div class="cgtitle">Risk assessment</div>',unsafe_allow_html=True)
        slot=st.empty()
        if run:
            st.session_state.pop("score_pair",None)
            slot.markdown('<div class="cgsoft">Scoring profile…</div>',unsafe_allow_html=True)
            answer=send(body)
            if answer:
                st.session_state.score_pair=(body.copy(),answer)
        prev=st.session_state.get("score_pair")
        top=f'<div class="cgsoft">{escape(body["Contract"])} · {body["tenure"]} months · ${body["MonthlyCharges"]:.2f}/mo</div>'
        if not prev or prev[0]!=body:
            note=("Profile changed. Run prediction again to update the assessment." if prev
                  else "Select Run prediction to see the estimated churn risk and the three strongest model factors.")
            slot.markdown(top+'<div class="cgline cgsoft">Churn probability</div><div class="cgprob">—</div><div class="cgbar"></div><div class="cgsoft">Awaiting prediction</div><div class="cgline cgsoft">'+note+'</div>',unsafe_allow_html=True)
            return
        data=prev[1]
        prob=float(data["churn_probability"])
        cut=float(data["decision_threshold"])
        color="#ffac89" if data.get("predicted_churn",prob>=cut) else "#64e5c6"
        name=escape(str(data["predicted_outcome"]))
        html=top+f'''<div class="cgline cgsoft">Churn probability</div>
<div class="cgrow"><span class="cgprob">{prob:.2%}</span><span class="cgflag" style="color:{color}">{name}</span></div>
<div class="cgbar"><div style="width:{prob:.5%};background:{color}"></div><i style="left:{cut:.5%}"></i></div>
<div class="cgsoft">Decision threshold · {cut:.0%}</div>'''
        names={**ADD,"InternetService":"Internet service","PaymentMethod":"Payment method","MonthlyCharges":"Monthly charges","TotalCharges":"Total charges","tenure":"Tenure","PaperlessBilling":"Paperless billing","MultipleLines":"Multiple lines","PhoneService":"Phone service","TechSupport":"Technical support"}
        factors=sorted([f for key in ("risk_increasing_factors","risk_reducing_factors")
                        for f in data.get(key,[])],key=lambda f:abs(f["shap_contribution"]),reverse=True)
        if factors:
            html+='<div class="cgline cgcap">TOP FACTORS · SHAP</div>'
            for f in factors[:3]:
                value=float(f["shap_contribution"])
                field=escape(str(names.get(f["feature"],f["feature"])))
                ink="#ffac89" if value>0 else "#64e5c6"
                html+=f'<div class="cgrow cgfactor"><span>{field}</span><b style="color:{ink}">{value:+.3f}</b></div>'
            html+='<div class="cgline cgsoft">SHAP values show changes in log-odds, not causal effects.</div>'
        slot.markdown(html,unsafe_allow_html=True)
