"""ChurnGuard operations dashboard. Run from the frontend directory."""
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import scoring
from cg_api import TABLES, read, recent

st.set_page_config(page_title="ChurnGuard | Operations",page_icon="🛡️",layout="wide")
def markup(content):
    st.markdown(content,unsafe_allow_html=True)

def stamp(value):
    ts = datetime.fromisoformat(value.replace("Z","+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone(timedelta(hours=8))).strftime("%d %b · %H:%M")

def safe(value):
    return escape(str(value))

colors = dict(zip(TABLES, ["#087f87","#526ad9","#945ac0","#d58a24"]))
markup("<style>"+Path(__file__).with_name("style.css").read_text(encoding="utf8")+"</style>")
with st.sidebar:
    markup('<div class="brand">Churn<b>Guard</b></div><div class="eyebrow">WORKSPACE</div>')
    page = st.radio("Workspace",["Dashboard","Churn prediction","Model explainability","Knowledge assistant","Retention agent","Activity history"],label_visibility="collapsed")
    refreshing = st.button("Refresh data",width="stretch")
    st.divider()
    markup('<div class="eyebrow">SERVICE STATUS</div>')
# CG loading feedback 40.2
preview = st.query_params.get("preview_loading") == "1" and not st.session_state.get("_cg_preview_done", False)
busy = st.empty()
message = "Loading " + page + "…"
if preview:
    message = "Calculating churn risk…"
elif st.session_state.get("cg_agent_submit"):
    message = "Running the retention agent…"
elif st.session_state.get("cg_ask_submit"):
    message = "Checking the knowledge base…"
elif st.session_state.get("cg_predict_submit"):
    message = "Calculating churn risk…"
elif refreshing:
    message = "Refreshing data…"
busy.markdown("""<style>
[data-testid="stStatusWidget"] [data-testid="stStatusWidgetRunningMan"],[data-testid="stStatusWidget"] svg{visibility:hidden}
.cgWait402 .cgLong{display:block;font:400 14px/1.5 sans-serif;color:#d2e5f1;max-height:0;overflow:hidden;animation:cgLongShow 0s 3s forwards}
@keyframes cgLongShow{to{max-height:6em;margin-top:6px}}
@keyframes cgShow {from{opacity:0}to{opacity:1}}
@keyframes cgTurn {to{transform:rotate(360deg)}}
.cgWait402{position:fixed;inset:0;z-index:999999;display:grid;place-items:center;
background:rgba(10,31,54,.20);pointer-events:none;animation:cgShow 90ms ease-out 800ms both}
.cgWait402>div{display:flex;align-items:center;gap:18px;background:#112b46;
padding:22px 28px;border:1px solid #35516a;border-radius:18px;
box-shadow:0 12px 42px #07172e40;max-width:90vw;color:white;font:600 18px/1.45 sans-serif}
.cgWait402 i{display:block;flex:none;width:32px;height:32px;border-radius:50%;
border:4px solid #37556d;border-top-color:#66efcf;animation:cgTurn .82s linear infinite}
.cgWait402 small{display:block;color:#7fe5d4;letter-spacing:2px;font-size:11px;margin-bottom:4px}
@media(prefers-reduced-motion:reduce){.cgWait402 i{animation:none}.cgWait402{animation-duration:0s}}
</style><div class="cgWait402" role="status" aria-live="polite"><div><i aria-hidden="true"></i><span><small>CHURNGUARD</small>""" + escape(message) + '<span class="cgLong">Still working. Please wait…</span></span></div></div>' ,unsafe_allow_html=True)
if preview:
    import time
    st.session_state["_cg_preview_done"] = True
    try:
        time.sleep(5)
    finally:
        busy.empty()
    st.success("Preview complete. No prediction was submitted.")
    st.stop()

try:
    health=read("/health")
    with st.sidebar:
        for name,key in [("Prediction","model_loaded"),("Knowledge","rag_ready"),("MongoDB","database_ready")]:
            state = '<span>● Ready</span>' if health[key] else '<span class="off">Offline</span>'
            markup(f'<div class="status">{state}{name}</div>')
        st.divider()
        markup(f'<div class="eyebrow">{safe(health["model_name"])} · V{safe(health["model_version"])}</div>')
        st.write(f'{health["decision_threshold"]:.0%} decision threshold')
        st.write(f'{health["knowledge_chunks"]} knowledge chunks')
    if page=="Churn prediction":
        scoring.page()
        busy.empty()
        st.stop()
    if page=="Model explainability":
        import explain
        explain.page(read, stamp)
        busy.empty()
        st.stop()
    if page=="Retention agent":
        import retention_ui
        retention_ui.page()
        busy.empty()
        st.stop()
    if page=="Knowledge assistant":
        import knowledge
        knowledge.page()
        busy.empty()
        st.stop()
    summary=read("/history/summary")
    counts=summary["counts"]
    markup('<div class="eyebrow">TELECOM &nbsp; / &nbsp; RETENTION OPERATIONS</div>')
    if page=="Dashboard":
        markup('<div class="heading">Operations overview</div><div class="sub">All recorded activity, including test requests and internal agent calls. Repeated runs count separately.</div>')
        n=counts["predictions"]
        high=summary["predicted_churn_count"]
        notes=[f'{high} above or at threshold',f'{summary["qa_with_llm_count"]} used the LLM','Recorded agent responses','Retention plans saved']
        markup('<div class="cards">'+''.join(f'<div class="tile" style="--ink:{colors[k]}"><em></em><div class="sub">{label}</div><strong>{counts[k]:,}</strong><small>{note}</small></div>' for (k,label),note in zip(TABLES.items(),notes))+'</div>')
        left,right=st.columns([1,1.22])
        with left, st.container(border=True):
            markup('<div class="title">Prediction outcomes</div><div class="sub">Share of runs classified as churn</div>')
            if n:
                fig=go.Figure(go.Pie(labels=["Churn","Retained"],values=[high,n-high],sort=False,hole=.78,
                    marker=dict(colors=["#e97759","#10a99b"]),textinfo="none",
                    hovertemplate="%{label} · %{value} runs (%{percent})<extra></extra>"))
                fig.update_layout(height=271,margin=dict(t=6,b=6,l=2,r=2),paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h",x=.5,xanchor="center",y=-.04,font=dict(color="#42576e")),
                    annotations=[dict(x=.5,y=.5,text=f"<b>{high/n:.1%}</b><br><span style='font-size:13px'>{high} of {n} runs</span>",font=dict(size=26,color="#162842"),showarrow=False)])
                st.plotly_chart(fig,theme=None,config={"displayModeBar":False})
            else:
                st.info("Run a prediction to see its outcome here.")
        with right, st.container(border=True):
            markup('<div class="title">Recent activity</div><div class="sub">Latest five events · UTC+8</div>')
            events=recent()
            if not events:
                st.info("No events recorded yet.")
            lines=[]
            for k,r in events:
                detail = (f'{r["predicted_outcome"]} · {r["churn_probability"]:.2%}' if k=="predictions" else
                          str(r.get("status","Recorded")).replace("_"," ").capitalize())
                lines.append(f'<div class="event" style="--ink:{colors[k]}"><i></i><div><b>{TABLES[k]}</b><small>{safe(detail)}</small></div><time>{stamp(r["created_at"])}</time></div>')
            if lines:
                markup("".join(lines))
        markup('<div class="sub">Predictions are model estimates. The chart does not measure observed customer churn.</div>')
    else:
        markup('<div class="heading">Activity history</div><div class="sub">Newest first · UTC+8 · Read only</div>')
        col1,col2=st.columns([3,1])
        kind=col1.selectbox("Record type",list(TABLES),format_func=TABLES.get)
        pages=max(1,(counts[kind]+9)//10)
        p=col2.number_input("Page",1,min(10001,pages),1,key=kind+str(pages))
        records=read("/history/"+kind,limit=10,offset=(p-1)*10)
        st.caption(f'{records["total"]} records · Page {p} of {pages}')
        for row in records["items"]:
            label=row.get("predicted_outcome") or row.get("status","Recorded")
            with st.expander(f'{stamp(row["created_at"])}   ·   {label}   ·   {row["id"][:12]}'):
                for field in ("request","answer","evidence"):
                    if row.get(field):
                        st.markdown("**"+field.title()+"**")
                        st.text(row[field])
                if kind=="predictions":
                    scoring.result(row)
                if row.get("tools"):
                    st.text(" → ".join(row["tools"]))
                if st.checkbox("Show technical JSON",key="json_"+kind+row["id"]):
                    st.json(row,expanded=False)
        if not records["items"]:
            st.info("No records in this category.")
except RuntimeError as exc:
    st.error(str(exc))
except (KeyError,ValueError,TypeError):
    st.error("Unexpected API response. Verify the Step 36 routes and refresh.")

finally:
    busy.empty()
