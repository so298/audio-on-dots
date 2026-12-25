#!/usr/bin/env python3
"""Plot the verifier-only upper bound and actual proposal cost separately."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
raw=json.loads((HERE.parent/"lm"/"experiments"/"speculative"/"results"/"summary.json").read_text())
ver={r["label"]:r for r in raw["verify"]}
aud={r["label"]:r for r in raw["audit"]}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-dspark","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"grid.alpha":.2})
fig,ax=plt.subplots(1,2,figsize=(12.8,5.4))
rates=[ver[f"verify-w{k}"]["throughput"] for k in (1,4,8)]
ax[0].bar([0,1,2],rates,color=["#94a3b8","#3675be","#3675be"],width=.65)
for i,v in enumerate(rates): ax[0].text(i,v+.7,f"{v:.2f}",ha="center",fontweight="bold")
ax[0].set(xticks=[0,1,2],xticklabels=["Width 1","Width 4","Width 8"],ylim=(0,62),ylabel="Known-token throughput (tok/s)")
ax[0].set_title("Verifier only | optimistic bound",loc="left",fontweight="bold")
base=sorted([ver[f"verify-repeat{i}-w1"]["throughput"] for i in (1,2)])
ax[1].axhspan(*base,color="#94a3b8",alpha=.35,label=f"Sequential {base[0]:.2f}–{base[1]:.2f}")
rates=[aud[f"audit-wide-k{k}-unshifted"]["warm_equivalent_tok_s"] for k in (1,2,4)]
ax[1].bar([0,1,2],rates,color="#008e91",width=.65)
for i,(k,v) in enumerate(zip((1,2,4),rates)):
    acceptance=aud[f"audit-wide-k{k}-unshifted"]["mean_accepted"]
    ax[1].text(i,v-.4,f"{v:.2f}\n{acceptance:.2f} accept/round",ha="center",va="top",fontsize=9,color="white",fontweight="bold")
ax[1].set(xticks=[0,1,2],xticklabels=["Draft 1","Draft 2","Draft 4"],ylim=(0,20),ylabel="Warm equivalent throughput (tok/s)")
ax[1].legend(loc="upper right",fontsize=8)
ax[1].set_title("Actual proposal audit | 32 contexts",loc="left",fontweight="bold")
for a in ax:a.grid(axis="y")
fig.suptitle("LM | Fast batched verification is not enough",fontsize=19,fontweight="bold",x=.06,y=.98,ha="left")
fig.text(.06,.88,"8 workers · Q5_K_M target · exact verify / rollback · draft BF16 trunk + tied quantized target table",color="#52677b")
fig.text(.06,.035,"Left supplies known future tokens; right includes proposal and rejection costs, not a continuous generation run. VM variation applies.",color="#52677b",fontsize=9)
fig.subplots_adjust(left=.075,right=.97,top=.77,bottom=.15,wspace=.27)
p=HERE/"figures"/"lm-speculative.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
