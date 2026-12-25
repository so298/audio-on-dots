#!/usr/bin/env python3
"""Guest-observed fixed-work scaling and steal time; not physical topology."""
import csv
import statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
rows=list(csv.DictReader((HERE/"results/cpu-scaling.csv").open()))
ent=list(csv.DictReader((HERE/"results/cpu-entitlement.csv").open()))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-cpu-scaling","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"axes.grid":True,"grid.alpha":.2})
fig,ax=plt.subplots(1,2,figsize=(13,5.6))
w=np.array([int(r["workers"]) for r in rows]);f=np.array([float(r["fma_gflops"]) for r in rows])
base=statistics.median(f[w==1])
ax[0].plot([1,9],[base,9*base],color="#94a3b8",linestyle=":",label="Ideal linear from 1-worker median")
for n in sorted(set(w)):
    y=f[w==n];ax[0].scatter(np.full(len(y),n),y,color="#008e91",s=55,zorder=3)
ax[0].scatter([],[],color="#008e91",label="Fixed-work observations")
ax[0].set_xticks(range(1,10));ax[0].set_xlabel("Worker count");ax[0].set_ylabel("FP32 FMA GFLOP/s")
ax[0].set_title("Fixed-work throughput is variable",loc="left",fontweight="bold")
ax[0].legend(fontsize=8,loc="upper left")
n=np.array([int(r["workers"]) for r in ent]);x=np.arange(len(n));steal=np.array([float(r["guest_steal_pct"]) for r in ent]);eff=np.array([float(r["cpu_equivalent"]) for r in ent])
bars=ax[1].bar(x,steal,color="#e9a23b",label="Guest aggregate steal %")
ax[1].bar_label(bars,fmt="%.1f%%",padding=2,fontsize=8)
ax[1].set_xticks(x,[f"{j}w" for j in n]);ax[1].set_ylim(0,24);ax[1].set_ylabel("Guest steal time (%)")
ax2=ax[1].twinx(); ax2.grid(False);ax2.plot(x,eff,color="#3675be",marker="o",label="Thread CPU time / wall")
ax2.set_ylim(0,10);ax2.set_ylabel("Accounted CPU equivalents")
ax[1].set_title("2 s busy-worker samples",loc="left",fontweight="bold")
ax[1].legend(loc="upper left",fontsize=8);ax2.legend(loc="upper right",fontsize=8,bbox_to_anchor=(1,0.90))
fig.suptitle("VM CPU | Visible vCPUs are not dedicated cores",x=.06,y=.98,ha="left",fontsize=19,fontweight="bold")
fig.text(.06,.88,"Single session, Dec 25 · thread CPU counters and guest steal have different accounting · no host topology inferred",color="#52677b")
fig.subplots_adjust(top=.74,bottom=.13,left=.08,right=.94,wspace=.38)
p=HERE/"figures"/"cpu-scaling.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots CPU scaling plotter"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
