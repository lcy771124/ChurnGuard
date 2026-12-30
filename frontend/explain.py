"""Read-only local SHAP explanations. No inference or LLM calls."""
import re
from html import escape
import plotly.graph_objects as go
import streamlit as st

UP, DOWN = "#C25232", "#078277"


def label(name):
    if name in ("StreamingTV","Streaming_TV"): return "Streaming TV"
    if name == "TechSupport": return "Technical support"
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.replace("_", " ")).capitalize()


def factors(row):
    pairs = [(label(str(f["feature"])), float(f["shap_contribution"]))
             for key in ("risk_increasing_factors", "risk_reducing_factors")
             for f in row.get(key, [])]
    return sorted(pairs, key=lambda f: abs(f[1]), reverse=True)


def chart(pairs):
    names, values = zip(*pairs)
    extent = max(0.01, max(map(abs, values))) * 1.46
    fig = go.Figure(go.Bar(
        y=list(range(len(names))), x=values, orientation="h",
        marker_color=[UP if v > 0 else DOWN if v < 0 else "#8696ab" for v in values],
        width=.6, text=[f"{v:+.3f}" for v in values], textposition="outside",
        textfont=dict(size=13,color="#183551"),cliponaxis=False,
        customdata=names,hovertemplate="%{customdata}<br>SHAP %{x:+.5f} log-odds<extra></extra>"))
    fig.update_layout(height=max(200, 26*len(names)+42),
        paper_bgcolor="white",plot_bgcolor="white",font=dict(color="#344c63",size=13),
        margin=dict(t=6,r=22,l=10,b=34),
        xaxis=dict(range=[-extent,extent],title=None,automargin=True,
                   gridcolor="#eaf0f6",zeroline=True,zerolinecolor="#798da1",zerolinewidth=1.5,
                   fixedrange=True,nticks=7),
        yaxis=dict(autorange="reversed",automargin=True,tickmode="array",tickvals=list(range(len(names))),
                   ticktext=names,showgrid=False,fixedrange=True))
    return fig


def page(read, stamp):

    options={}
    pair=st.session_state.get("score_pair")
    if pair:
        options["Last prediction in this tab"]=pair[1]
    try:
        records=read("/history/predictions",limit=50)["items"]
        for r in records:
            options[f'{stamp(r["created_at"])} · {r["predicted_outcome"]} · {r["churn_probability"]:.2%} · {r["id"][:8]}']=r
    except RuntimeError as e:
        st.warning(str(e))
    if not options:
        st.info("No prediction available. Open Churn prediction and run the model once.")
        return
    heading, picker = st.columns([1,1.18],vertical_alignment="center")
    heading.markdown('<div class="heading" style="font-size:26px">Model explainability</div>', unsafe_allow_html=True)
    selected=picker.selectbox("Select prediction · UTC+8",list(options),label_visibility="collapsed")
    st.markdown("""<style>
    .ex39.cards{margin:0;gap:12px}
    .ex39 .tile{padding:11px 14px}
    .ex39 .tile em{display:none}
    .ex39 .tile strong{line-height:1.35}
    </style>""",unsafe_allow_html=True)
    row=options[selected]
    prob=float(row["churn_probability"])
    cut=float(row["decision_threshold"])
    delta=(prob-cut)*100
    outcome=escape(str(row["predicted_outcome"]))
    tone=UP if row.get("predicted_churn",prob>=cut) else DOWN
    cards=[("Churn probability",f"{prob:.2%}",tone),("Decision threshold",f"{cut:.0%}","#456aaa"),
           ("Gap to threshold",f"{delta:+.2f} pp",tone),("Prediction",outcome,tone)]
    st.markdown('<div class="ex39 cards">'+''.join(
        f'<div class="tile" style="--ink:{c}"><em></em><div class="sub">{k}</div><strong style="color:{c};font-size:25px">{v}</strong></div>'
        for k,v,c in cards)+'</div>',unsafe_allow_html=True)
    pairs=factors(row)
    if not pairs:
        st.info("This record does not include feature contributions.")
        return
    with st.container(border=True):
        st.markdown(f'<div class="title">What influenced this prediction?</div><div class="sub"><b style="color:{DOWN}">← Lower score</b>　 ·　 <b style="color:{UP}">Higher score →</b>　 ·　 SHAP · log-odds · largest magnitude first</div>',unsafe_allow_html=True)
        st.plotly_chart(chart(pairs),theme=None,width="stretch",config={"displayModeBar":False})
        name,impact=pairs[0]
        if impact:
            direction="raised" if impact>0 else "lowered"
            st.write(f"{name} had the largest displayed effect. It {direction} the model score by {abs(impact):.3f} log-odds.")
        st.caption("UTC+8 · pp = percentage points. Only selected factors are shown. SHAP explains model scores, not causation.")
