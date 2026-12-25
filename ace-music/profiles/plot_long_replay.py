#!/usr/bin/env python3
"""Plot paired teacher-forced benchmark (no checkpoint or audio needed)."""
import csv
import json
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "lm" / "results" / "long-replay"
OUT = HERE / "figures" / "lm-long-replay.svg"
KEYS = ["ref-1", "native-1", "native-2", "ref-2"]

def load():
    runs = {}
    for key in KEYS:
        text = (DATA / (key+".log")).read_text()
        m = re.search(r"prefill=(\d+) ([\d.]+)s decode_steps=(\d+) ([\d.]+)s \(([\d.]+) tok/s\).*?total=([\d.]+)s peak_rss_kib=(\d+)", text)
        assert m, key
        prefill, pre, steps, dec, rate, total, rss = map(float, m.groups())
        p = re.search(r"\bpack=([\d.]+)s", text)
        times = list(csv.DictReader((DATA / (key+".csv")).open()))
        assert prefill == 234 and steps == 749 and len(times) == 749
        assert [int(t["step"]) for t in times] == list(range(749))
        vals = np.array([float(t["forward_seconds"])*1000 for t in times])
        pack = float(p.group(1)) if p else 0.
        runs[key] = dict(pre=pre,dec=dec,rate=rate,total=total,rss=rss/1048576,pack=pack,steps=vals)
    return runs

def main():
    runs=load()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "svg.fonttype":"none","svg.hashsalt":"audio-on-dots-long-replay",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
                         "axes.grid":True,"grid.alpha":.2})
    fig,ax=plt.subplots(2,2,figsize=(13.5,8),gridspec_kw={"height_ratios":[1,1.1]})
    x=np.arange(4); colors=["#94a3b8","#008e91","#008e91","#94a3b8"]
    bars=ax[0,0].bar(x,[runs[k]["rate"] for k in KEYS],color=colors)
    ax[0,0].bar_label(bars,fmt="%.2f",padding=3);ax[0,0].set_xticks(x,KEYS)
    ax[0,0].set_ylabel("Tokens/s (decode, incl. writes)")
    ax[0,0].set_ylim(0,max(runs[k]["rate"] for k in KEYS)*1.2)
    ax[0,0].set_title("Full 749-step decode • ABBA order",loc="left",fontweight="bold")
    bottom=np.zeros(4)
    for k,label,c in [("load","Load / other","#cbd5e1"),("pack","Pack (within prefill)","#e9a23b"),("pre","Prefill excl. pack","#3675be"),("dec","Decode incl. writes","#008e91")]:
        vals=[]
        for key in KEYS:
            r=runs[key]
            vals.append(r["total"]-r["pre"]-r["dec"] if k=="load" else r["pre"]-r["pack"] if k=="pre" else r[k])
        ax[0,1].bar(x,vals,bottom=bottom,color=c,label=label);bottom+=np.array(vals)
    ax[0,1].set_xticks(x,KEYS);ax[0,1].set_ylabel("Seconds")
    ax[0,1].set_title("Cold process wall time",loc="left",fontweight="bold");ax[0,1].legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,fontsize=8,frameon=False)
    ax[1,0].remove(); ax[1,1].remove(); a=fig.add_subplot(ax[0,0].get_gridspec()[1,:])
    for key,c in zip(KEYS,colors):
        v=runs[key]["steps"]
        ranges=[v[i:i+50] for i in range(0,len(v),50)]
        xx=[235+i*50+(len(w)-1)/2 for i,w in enumerate(ranges)]
        a.plot(xx,[np.median(w) for w in ranges],marker="o",markersize=3,label=key,color=c, linestyle="--" if key.endswith("2") else "-")
    for boundary in [256,512,768]:
        a.axvline(boundary,linestyle=":",color="#52677b",alpha=.5)
    a.set_title("Per-range latency • 50-token median (vertical lines = GGML n_kv buckets)",loc="left",fontweight="bold")
    a.set_xlabel("Context length (prefix + teacher-forced tokens)")
    a.set_ylabel("Forward latency (ms/token; excludes output write)")
    a.legend(ncol=4)
    fig.suptitle("LM | Matched long-context replay",fontweight="bold",fontsize=20,x=.06,y=.985,ha="left")
    fig.text(.06,.915,"234-token prefix + 749 forced steps · same 32,801 head rows · 8 workers · separate processes, ABBA ordering",color="#52677b")
    fig.subplots_adjust(top=.83,bottom=.09,left=.09,right=.97,wspace=.35,hspace=.57)
    fig.savefig(OUT,metadata={"Date":None,"Creator":"audio-on-dots LM replay plotter"})
    OUT.write_text("\n".join(line.rstrip() for line in OUT.read_text().splitlines())+"\n")

if __name__=="__main__":
    main()
