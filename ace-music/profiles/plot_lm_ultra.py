#!/usr/bin/env python3
"""Reproduce LM ultra diagnostic figure from source-only experiment logs."""
import json
import re
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"lm"/"experiments"/"ultra"/"ultra-results"
summary=json.loads((DATA/"long-summary.json").read_text())
r=summary["runs"]
keys=["old-A","pool-A","pool-B","old-B"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-lm-ultra","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"axes.grid":True,"grid.alpha":.18})
fig,ax=plt.subplots(1,2,figsize=(13.6,5.2))
colors=["#94a3b8","#008e91","#008e91","#94a3b8"]
bars=ax[0].bar(np.arange(4),[r[k]["tok_s"] for k in keys],color=colors)
ax[0].bar_label(bars,fmt="%.2f",padding=3)
ax[0].axhline(summary["goal_tok_s"],color="#e9a23b",linestyle="--",label="1.5× goal from prior 17.204")
ax[0].set_ylim(0,30);ax[0].set_xticks(np.arange(4),keys);ax[0].set_ylabel("Tokens/s")
ax[0].legend(fontsize=8,loc="upper left");ax[0].set_title("749-step ABBA replay",loc="left",fontweight="bold")
reg=(DATA/"stream-regular.txt").read_text()
kern=[float(x) for x in re.findall(r"kernel pass=[12].*?GB/s=([\d.]+)",reg)]
scan=[float(x) for x in re.findall(r"scan pass=[01].*?GB/s=([\d.]+)",reg)]
# Best two matrix scan passes; the third 21.935 GB/s outlier remains in raw log.
values=[statistics.mean(kern),statistics.mean(scan)]
bars=ax[1].barh([0,1],values,color=["#3675be","#94a3b8"],height=.6)
ax[1].bar_label(bars,fmt="%.1f",padding=4);ax[1].set_yticks([0,1],["Quantized GEMV\n(release bytes)","Packed scan only\n(best 2 passes)"])
ax[1].invert_yaxis();ax[1].set_xlim(0,58);ax[1].set_xlabel("Logical GB/s (byte conventions differ)")
ax[1].set_title("Matched projection traversal",loc="left",fontweight="bold")
fig.suptitle("LM | Ultra sprint: exact alternatives, no speedup",fontsize=19,fontweight="bold",x=.06,y=.98,ha="left")
fig.text(.06,.88,"8 workers · same Q5_K_M · all four long-replay outputs bit-identical · no new sampling or audio",color="#52677b")
fig.subplots_adjust(top=.76,bottom=.14,left=.08,right=.97,wspace=.47)
p=HERE/"figures"/"lm-ultra.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots LM ultra plotter"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
