#!/usr/bin/env python3
"""Plot both matched windows for the exact experimental DiT. No cherry-picking."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"dit"/"experiments"/"ultra"/"results"
a=json.loads((BASE/"all-runs.json").read_text())
b=json.loads((BASE/"paired-results.json").read_text())
groups=[[a["baseline"],a["old"],a["final2"]],[b["paired-ref"],b["paired-old"],b["paired-new"]]]
labels=["GGML","Prior native","Hybrid"]
colors=["#94a3b8","#3675be","#008e91"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-dit-ultra","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"axes.grid":True,"grid.alpha":.18})
fig,ax=plt.subplots(1,2,sharey=True,figsize=(12.8,5.4))
for i,g in enumerate(groups):
    x=np.arange(3);med=[r["warm_median_s"] for r in g]
    bars=ax[i].bar(x,med,color=colors,alpha=.8,width=.58)
    for j,r in enumerate(g):
        v=r["warm_s"];ax[i].text(j,max(v)+.14,f"{med[j]:.3f}",ha="center",va="bottom",fontweight="bold");ax[i].scatter(j+np.linspace(-.08,.08,len(v)),v,s=25,facecolors="white",edgecolors="#17314c",zorder=4)
    ax[i].axhline(med[0]/1.5,color="#e9a23b",linestyle="--",label="1.5× vs GGML")
    ax[i].legend(loc="upper right",fontsize=8)
    ax[i].set_ylim(0,6.1);ax[i].set_xticks(x,labels)
    ax[i].set_title(["First exact hybrid window","Repeat paired window"][i],loc="left",fontweight="bold")
ax[0].set_ylabel("Warm latency per velocity (s, lower is better)")
fig.suptitle("DiT | Ultra sprint: speed varies across benchmark windows",fontsize=19,fontweight="bold",x=.06,y=.98,ha="left")
fig.text(.06,.88,"Same T750 / S930, 8 workers · bars = medians, markers = all warm samples · exact outputs · no robust full-stage 1.5×",color="#52677b")
fig.subplots_adjust(top=.78,bottom=.14,left=.09,right=.97,wspace=.2)
p=HERE/"figures"/"dit-ultra.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots DiT ultra plotter"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
