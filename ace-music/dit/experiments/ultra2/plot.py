#!/usr/bin/env python3
"""Text-native SVG: measured warm wall times and stage profile, no audio."""
from pathlib import Path
import csv,statistics as S,html,sys,collections
d=Path(sys.argv[1] if len(sys.argv)>1 else "results")
v={x["label"]:x for x in csv.DictReader(open(d/"velocity-summary.csv"))}
p=collections.defaultdict(list)
for x in csv.DictReader(open(d/"velocity-profile.csv")):
 if int(x["repeat"])>0:p[(x["label"],x["category"])].append(float(x["seconds"]))
s=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="650" viewBox="0 0 960 650">','<rect width="960" height="650" fill="#f8fbfd"/>']
def txt(x,y,t,size=15,weight="normal",color="#203449"):
 s.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{html.escape(str(t))}</text>')
def rect(x,y,w,h,c):s.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" rx="3" fill="{c}"/>')
txt(35,32,"ACE-Music DiT native CPU: exact phase 2",24,"bold")
txt(35,57,"T750 / P166 / L12 / S930, 8 vCPU. Prompt, lyric and velocity hashes match.",14)
txt(35,91,"Warm velocity median, seconds (lower is better)",17,"bold")
labels=[("screen-base-r1","Previous Ultra, pair1"),("screen-all-r1","All-on, pair1"),("tuned-base-r2","Previous Ultra, reversed pair2"),("tuned-new-r2","Tuned phase2, reversed pair2")]
for i,(key,name) in enumerate(labels):
 if key not in v:continue
 y=112+i*38;z=float(v[key]["warm_median_s"])
 txt(35,y+14,name,14);rect(278,y,z*128,22,"#969fae" if "base" in key else "#127d8c")
 txt(287+z*128,y+15,f"{z:.3f}s",14,"bold")
 txt(835,y+15,f"steal {float(v[key]['steal_pct']):.1f}%",12)
txt(35,290,"Mean warm layer decomposition, profile-enabled runs",17,"bold")
categories=[("ffn","#1e789c","FFN"),("gdn_mat","#53a6b5","GDN mat"),("gdn_other","#a1d3c5","GDN other"),("attn_mat","#e2a15f","Attention mat"),("attn_other","#f1c88a","Attention other"),("other_mat","#acafd0","Other mat")]
for i,(key,name) in enumerate(labels):
 if key not in v:continue
 y=315+i*39;txt(35,y+14,name,14);x=278
 for cat,col,label in categories:
  q=p.get((key,cat));ss=S.mean(q) if q else 0
  if ss:rect(x,y,ss*128,22,col);x+=ss*128
i=0
for cat,col,l in categories:
 x=35+(i%3)*292;y=487+(i//3)*26;rect(x,y,18,12,col);txt(x+26,y+11,l,13);i+=1
txt(35,557,"No audio or sampler generated; paired isolated velocity, not whole-song throughput.",13)
txt(35,583,"Individual exact kernel: batch4 attention ~1.87× paired median; fused FFN/local Q5 improvements vary.",13)
txt(35,608,"VM steal, weight-pack cold cost and changing host load limit claims from single pairs.",13)
s.append("</svg>");(d/"summary.svg").write_text("\n".join(s))
