#!/usr/bin/env python3
"""Plot matched fixture results. No raw model data needed."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
here=Path(__file__).resolve().parent
rows={r["label"]:r for r in csv.DictReader((here/"results/summary.csv").open())}
data=json.loads((here/"results/summary.json").read_text())
keys=["k1-bf16-a","k1-bf16-b","k1-q8-g64","k1-q4-g64","k1-q8-aligned-scan","k1-hybrid","k1-q8-tile2","k1-q8-combined"]
labels=["BF16 A","BF16 B","Q8 v1","Q4 v1","Q8 aligned","Q4/8 hybrid","Q8 + B2","Q8 + B2 + snap"]
r=[rows[k] for k in keys]
def v(k): return np.array([float(x[k]) for x in r])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"dspark-quant","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"grid.alpha":.2})
fig,ax=plt.subplots(1,3,figsize=(15.2,6.0),sharey=True)
y=np.arange(len(r))
p=v("warm_mean_proposal_s")*1000
t=v("warm_mean_verification_s")*1000
a=v("warm_mean_append_s")*1000
other=np.maximum(0,v("warm_mean_round_s")*1000-p-t-a)
for vals,left,c,label in [(p,0,"#008e91","Proposal"),(t,p,"#3675be","Target verify"),(a,p+t,"#e9a23b","Append"),(other,p+t+a,"#94a3b8","Other")]:
 ax[0].barh(y,vals,left=left,color=c,label=label)
ax[0].legend(loc="lower right",fontsize=8)
ax[0].set(xlabel="Mean warm round stage time (ms)",yticks=y,yticklabels=labels,title="Round cost (K=1)")
ax[0].invert_yaxis()
accept=v("accepted")
ax[1].barh(y,accept,color="#008e91")
for i,n in enumerate(accept):ax[1].text(n+.3,i,f"{n:.0f}/32",va="center")
ax[1].set(xlim=(0,37),xlabel="Accepted draft tokens / 32",title="Actual proposals")
rate=v("warm_equiv_tok_s")
ax[2].axvspan(*data["sequential_tok_s_range"],color="#94a3b8",alpha=.42,label="Earlier sequential")
ax[2].axvspan(*data["combined_sequential_tok_s_range"],color="#e9a23b",alpha=.18,label="Nearby combined seq.")
ax[2].barh(y,rate,color="#3675be",alpha=.86)
for i,n in enumerate(rate):ax[2].text(n+.2,i,f"{n:.2f}",va="center",fontsize=9)
ax[2].set(xlim=(0,20),xlabel="Equivalent tok/s (warm)",title="Draft + verify + correction")
ax[2].legend(loc="lower left",fontsize=8)
for a in ax:a.grid(axis="x")
fig.suptitle("DSpark | INT8 is the best measured proposal trade-off",fontsize=20,fontweight="bold",x=.02,y=.98,ha="left")
fig.text(.02,.89,"Same 32 held-out contexts / seed · 8 workers · target Q5_K_M unchanged · BF16 repeats reveal VM variance",color="#52677b")
fig.text(.02,.035,"One audit per condition, first round excluded; fixed-context equivalent throughput is not free-running production decoding.",color="#52677b",fontsize=9)
fig.subplots_adjust(left=.13,right=.985,top=.78,bottom=.14,wspace=.27)
p=here/"results/summary.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
