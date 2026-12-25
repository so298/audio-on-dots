#!/usr/bin/env python3
"""Read paired, same-build DiT replay timings, not E2E audio."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
rows = {r["trial"]: r for r in csv.DictReader((HERE.parent/"pipeline"/"dit-ultra"/"results"/"timings.csv").open())}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-dit-solver","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"grid.alpha":.2})
fig, axs = plt.subplots(1,2,figsize=(12.8,5.4))
colors = ["#94a3b8","#008e91"]
for ax, prefix, title in zip(axs,["smoke","replay30"],["8 s latent | 5 velocity calls","30 s latent | 16 velocity calls"]):
    rs = [rows[prefix+"-"+mode] for mode in ("baseline","ultra")]
    for i,r in enumerate(rs):
        t=float(r["solve_s"]); wall=float(r["process_wall_s"]); steal=float(r["guest_steal_pct"])
        ax.bar(i,t,color=colors[i],width=.57)
        ax.bar(i,max(0,wall-t),bottom=t,color=colors[i],alpha=.28,width=.57)
        ax.text(i,t/2,f"{t:.2f} s\nSolver",ha="center",va="center",color="white" if i else "#17314c",fontweight="bold")
        ax.text(i,wall+max(float(rr["process_wall_s"]) for rr in rs)*.025,f"Total {wall:.2f}s\nSteal {steal:.1f}%",ha="center",va="bottom")
    ratio=float(rs[0]["solve_s"])/float(rs[1]["solve_s"])
    ax.set_xticks([0,1],["GGML","Native Ultra"])
    ax.set_ylim(0, max(float(r["process_wall_s"]) for r in rs)*1.25)
    ax.set_title(f"{title}  ·  {ratio:.2f}×",loc="left",fontweight="bold")
    ax.grid(axis="y")
    ax.set_ylabel("Time (s)")
fig.suptitle("DiT | Real AB3 solver replay, bit-exact latents",fontsize=19,fontweight="bold",x=.06,y=.98,ha="left")
fig.text(.06,.88,"Same request within each pair · Q5_K_M · 8 workers · one paired sample per length · lighter bars = non-solver time",color="#52677b")
fig.text(.06,.035,"VM steal and cold model loading differ; these are stage-level observations, not independent 1.5× or E2E proof.",color="#52677b",fontsize=9)
fig.subplots_adjust(left=.075,right=.97,top=.77,bottom=.15,wspace=.26)
p=HERE/"figures"/"dit-solver.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
