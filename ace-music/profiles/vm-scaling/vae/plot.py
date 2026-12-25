#!/usr/bin/env python3
"""Plot VAE thread sweep and observed guest scheduling quantities."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from summary import load
rows=load()
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","svg.hashsalt":"audio-on-dots-vae-vm","axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"axes.grid":True,"grid.alpha":.2})
fig,ax=plt.subplots(1,3,figsize=(15,5.5))
colors={4:"#94a3b8",6:"#3675be",8:"#008e91"}
for a,frames in zip(ax[:2],(200,750)):
    groups=sorted({r["workers"] for r in rows if r["frames"]==frames})
    for i,n in enumerate(groups):
        v=[r["wall_s"] for r in rows if r["workers"]==n and r["frames"]==frames]
        a.bar(i,np.median(v),color=colors[n],width=.6)
        a.scatter(i+np.linspace(-.08,.08,len(v)),v,color="white",edgecolors="#18344a",zorder=4)
        a.text(i,max(v)*1.04,f"{np.median(v):.1f}",ha="center",fontweight="bold")
    a.set_xticks(range(len(groups)),[f"{n}w" for n in groups])
    a.set_ylim(0,max(r["wall_s"] for r in rows if r["frames"]==frames)*1.22)
    a.set_title(f"{frames/25:.0f} s latent → PCM" + (" • 2 each" if frames==200 else " • 1 each"),loc="left",fontweight="bold")
    a.set_ylabel("Process wall seconds")
for r in rows:
    if r["frames"]!=200:continue
    ax[2].scatter(r["steal_pct"],r["wall_s"],c=colors[r["workers"]],s=60,edgecolors="#18344a")
for n in colors: ax[2].scatter([],[],c=colors[n],s=50,label=f"{n} workers")
ax[2].set_xlabel("Guest aggregate steal (%)");ax[2].set_ylabel("8 s process wall seconds")
ax[2].set_title("More workers still faster",loc="left",fontweight="bold")
ax[2].legend(fontsize=8)
fig.suptitle("VAE | Native-fast worker count on the shared VM",fontsize=19,fontweight="bold",x=.06,y=.98,ha="left")
fig.text(.06,.88,"Same latents · float output bit-identical within each length · independent cold processes · guest counters, no host attribution",color="#52677b")
fig.subplots_adjust(top=.76,bottom=.14,left=.07,right=.97,wspace=.38)
p=pathlib.Path(__file__).resolve().parents[2]/"figures"/"vae-vm-scaling.svg"
fig.savefig(p,metadata={"Date":None,"Creator":"audio-on-dots VAE scaling plotter"})
p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")
