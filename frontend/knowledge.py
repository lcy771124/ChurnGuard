"""Telecom Q&A. Only explicit submissions call the API."""
import os
from html import escape
from urllib.parse import urlsplit
import httpx
import streamlit as st

EXAMPLES = {
    'Cancellation options': 'What are the alternatives to cancelling my internet service?',
    'Account discount': 'What exact retention discount is customer 7590-VHVEG eligible to receive?',
    'Outside scope': 'How can I apply for a mortgage in Malaysia?',
}

def ask(q):
    base = os.getenv('API_BASE_URL','http://127.0.0.1:8000').rstrip('/')
    r = httpx.post(base+'/qa',json={'question':q},timeout=180,trust_env=False)
    r.raise_for_status()
    return r.json()

def choose(q):
    st.session_state.qa_text = q
    st.session_state.qa_selected = q
    st.session_state.pop('qa_pair',None)

def page():
    st.markdown('<div class="heading">Knowledge assistant</div><div class="sub">Ask about AT&amp;T services and check the supporting documents.</div>',unsafe_allow_html=True)
    with st.container(border=True):
        st.caption('TRY AN EXAMPLE')
        st.markdown('''
        <style>
        .st-key-qa_examples button {
            transition: background-color 0.18s ease,
                        border-color 0.18s ease;
        }
        .st-key-qa_examples button:hover {
            background-color: #edf9f7 !important;
            border-color: #168b80 !important;
            color: #08796f !important;
        }
        .st-key-qa_examples button[kind="primary"] {
            background-color: #d9f3ee !important;
            border: 2px solid #07877c !important;
            color: #05695f !important;
        }
        .st-key-qa_examples button[kind="primary"] p {
            color: #05695f !important;
            font-weight: 700 !important;
        }
        </style>
        ''', unsafe_allow_html=True)

        with st.container(key="qa_examples"):
            for col,(name,q) in zip(st.columns(3),EXAMPLES.items()):
                selected = st.session_state.get("qa_selected") == q
                col.button(
                    ("\u2713  " if selected else "") + name,
                    key="example_" + name,
                    type="primary" if selected else "secondary",
                    on_click=choose,
                    args=(q,),
                    width="stretch"
                )
        with st.form('qa_submit'):
            q = st.text_area('Your question',key='qa_text',max_chars=1000,height=100,
                             placeholder='How can I pause AutoPay?').strip()
            submit = st.form_submit_button('Ask question',key='cg_ask_submit',type='primary',width='stretch')
        st.caption('Submitted questions may be saved in activity history. Leave out personal details.')
    if submit:
        st.session_state.pop('qa_pair',None)
        if not q:
            st.warning('Enter a question first.')
            return
        try:
            with st.spinner('Checking the knowledge base…'):
                st.session_state.qa_pair = (q,ask(q))
        except httpx.TimeoutException:
            st.error('Request timed out. Check activity history before submitting again.')
        except (httpx.HTTPError,ValueError):
            st.error('Unable to retrieve an answer. Check the API and knowledge service.')
    if 'qa_pair' not in st.session_state:
        return
    question,d = st.session_state.qa_pair
    left,right = st.columns([1.85,1])
    with left, st.container(border=True):
        status = {'answered':'Answered','partial':'Partial answer','insufficient_knowledge':'Insufficient evidence'}[d['status']]
        st.caption('LAST SUBMITTED QUESTION')
        st.text(question)
        st.subheader(status)
        st.markdown('<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.6">'+escape(d['answer'])+'</div>',unsafe_allow_html=True)
        st.divider()
        st.caption('CITED SOURCES')
        if not d['citations']:
            st.caption('No sources cited for this response.')
        for c in d['citations']:
            st.text(c['section'])
            st.caption(escape(c['chunk_id'])+' · '+escape(c['title']),unsafe_allow_html=False)
            url=c['source_url']
            u=urlsplit(url)
            if u.scheme=='https' and u.netloc.lower() in ('www.att.com','att.com'):
                st.link_button('View AT&T article',url)
    with right:
        score=d['top_score']
        rows=[('Retrieval confidence',d['confidence'].title()),
              ('Top similarity',f'{score:.4f}' if score is not None else '—'),
              ('LLM called','Yes' if d['llm_called'] else 'No'),
              ('Total tokens',(d.get('usage') or {}).get('total_tokens')),
              ('Total time',f"{d['total_ms']:.0f} ms")]
        html='<div style="background:#112b46;color:white;padding:24px;border-radius:18px"><strong>Retrieval details</strong>'
        for k,v in rows:
            html+=f'<div style="display:flex;justify-content:space-between;gap:8px;border-top:1px solid #345069;margin-top:14px;padding-top:14px;color:#c7dcea">{k}<b style="color:#77e2d4">{escape(str(v)) if v is not None else "—"}</b></div>'
        st.markdown(html+'</div>',unsafe_allow_html=True)
        st.caption('Confidence describes the document match. It does not measure answer accuracy.')
        with st.expander('Technical details'):
            st.json({k:d.get(k) for k in ('retrieved_ids','retrieval_ms','model','fallback_used','generation_ms','usage')})
