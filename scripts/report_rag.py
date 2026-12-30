"""Reproduce the six-pair descriptive review from the supplied console measurements."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

out = Path(__file__).resolve().parents[1] / "reports"
out.mkdir(exist_ok=True)
topics = ['Gateway restart','AutoPay pause','Cancellation options','Security app','Personal discount','Current price']
values = {
'Standalone':[(234,200,761,0),(232,237,686,0),(229,221,831,1),(229,235,842,0),(227,184,816,2),(233,148,855,2)],
'RAG':[(738,139,478,2),(790,168,706,2),(639,161,537,2),(752,186,672,2),(617,117,892,2),(719,166,852,2)]}
notes = {
'Standalone':['30-60 seconds conflicts with the 20-second instruction.','Correct immediate outcome but wrongly denies the pause feature.','Some valid options plus suggestions absent from the article.','Generic app list misses Smart Home Manager under the assumed AT&T context.','Correctly withheld personal amount.','Correctly withheld current price.'],
'RAG':['Correct 20-second wait.','Correct two-day restriction.','All four documented alternatives.','Correct app for AT&T. Eligibility conditions omitted.','Correctly withheld personal amount.','Correctly withheld current price.']}
refs=['DOC03_CH01','DOC01_CH02','DOC08_CH02','DOC07_CH02','','']
rows=[]
summary={}
for arm, cases in values.items():
    group=[]
    for i,(p,c,t,s) in enumerate(cases):
        group.append(dict(question=f'Q{i+1}',topic=topics[i],arm=arm,prompt_tokens=p,completion_tokens=c,total_tokens=p+c,call_ms=t,score=s,citation=refs[i] if arm=='RAG' else '',review=notes[arm][i]))
    rows.extend(group)
    summary[arm]={k:sum(r[k] for r in group) for k in ['prompt_tokens','completion_tokens','total_tokens','score']}
    summary[arm]['mean_call_ms']=sum(r['call_ms'] for r in group)/len(group)
    summary[arm]['score_pct']=round(summary[arm]['score']/12*100,2)
    print(arm,summary[arm])
report=dict(source='Transcribed from supplied paired answers and timing output, GPT-OSS-120B, temperature 0.2.',rubric='Post-hoc assistant review: 2 core answer supported or appropriate abstention, 1 partial, 0 critical error or missing core answer.',limitations=['Six selected questions, one run per arm. No independent grading.','Q2 penalises incorrect rationale. Q4 assumes AT&T and scores app identification only.','Grounding and factual truth differ. Citation availability differs by design.','Call timing excludes retrieval. Production confidence gate bypassed.'],summary=summary,rows=rows)
(out/'rag_paired_review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with (out/'rag_paired_review.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
navy,green='#233F66','#008977'
fig,axs=plt.subplots(1,3,figsize=(13,5.2))
fig.subplots_adjust(left=.18,right=.98,top=.70,bottom=.23,wspace=.27)
fig.text(.035,.90,'ChurnGuard   /   Six paired customer questions',fontsize=20,weight='bold',color=navy)
fig.legend(handles=[Patch(color=c,label=a) for a,c in zip(values,[navy,green])],loc='upper left',bbox_to_anchor=(.03,.865),frameon=False,ncol=2)
for j,(ax,title,limit,ticks) in enumerate(zip(axs,['Answer score (0–2)','Total tokens','Model call (ms)'],[2.5,1250,1150],[[0,1,2],[0,500,1000],[0,500,1000]])):
    ax.set_title(title,loc='left',fontweight='bold',pad=12)
    ax.set_yticks(range(6),[f'Q{i+1}  {x}' for i,x in enumerate(topics)] if j==0 else ['']*6)
    for arm,col,off in zip(values,[navy,green],[-.175,.175]):
        v=[[s,p+c,t][j] for p,c,t,s in values[arm]]
        bars=ax.barh([i+off for i in range(6)],v,.28,color=col)
        ax.bar_label(bars,padding=3,fontsize=8)
    ax.set(xlim=(0,limit),xticks=ticks,ylim=(5.6,-.6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='x',alpha=.2)
fig.text(.035,.085,'Scores reflect a post-hoc review against AT&T documents. Q5 and Q6 reward appropriate abstention.',fontsize=10,color=navy)
fig.text(.035,.04,'One run per question and condition. Model call time excludes retrieval. The production confidence gate was bypassed.',fontsize=10,color=navy)
fig.savefig(out/'rag_paired_comparison.png',dpi=240)
