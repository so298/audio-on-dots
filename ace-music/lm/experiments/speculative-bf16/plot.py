#!/usr/bin/env python3
"""Generate compact, text-native SVG graph from measured CSV summaries."""
import csv,sys,html
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else "results")
a={x["label"]:x for x in csv.DictReader(open(p/"audit-summary.csv"))}
v={x["label"]:x for x in csv.DictReader(open(p/"verifier-summary.csv"))}
k=list(csv.DictReader(open(p/"kernel-summary.csv")))
s=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="570" viewBox="0 0 960 570">','<rect width="960" height="570" fill="#f9fbfd"/>']
def txt(x,y,t,size=16,color="#25364a",weight="normal",anchor="start"):
 s.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{html.escape(str(t))}</text>')
def rect(x,y,w,h,c):s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="3" fill="{c}"/>')
txt(40,33,"DSpark BF16: exact CPU kernel and rollback optimization",24,weight="bold")
txt(40,57,"Measured fixed fixture, unchanged weights. Whole speculative throughput varied with VM load.",14)
# paired actual proposal means
txt(40,96,"A. Actual warm proposal time (ms; lower is better)",17,weight="bold")
for i,(label,x,y) in enumerate([("K4 first pair","baseline-k4","all-k4"),("K1 reversed pair","repeat-base-k1","repeat-all-k1")]):
 y0=118+i*64;txt(40,y0+12,label,14)
 aa=float(a[x]["proposal_warm_mean_ms"]);bb=float(a[y]["proposal_warm_mean_ms"])
 rect(206,y0,aa*11,14,"#9ba9b9");rect(206,y0+23,bb*11,14,"#157f8d")
 txt(216+aa*11,y0+11,f"{aa:.2f}",13);txt(216+bb*11,y0+34,f"{bb:.2f}",13);txt(742,y0+24,f"{aa/bb:.2f}×",17,weight="bold")
txt(40,251,"B. Rejected-prefix restore time (ms; lower is better)",17,weight="bold")
for i,w in enumerate([2,3,5]):
 x=40+i*302; y=273; aa=float(v[f"verifier-base-w{w}"]["reject_only_rollback_ms"]);bb=float(v[f"verifier-snap-w{w}"]["reject_only_rollback_ms"])
 txt(x,y,f"Width {w}",14);rect(x,y+10,aa*35,14,"#9ba9b9");rect(x,y+34,bb*35,14,"#157f8d")
 txt(x+aa*35+8,y+21,f"{aa:.2f}",13);txt(x+bb*35+8,y+45,f"{bb:.2f}",13);txt(x,y+70,f"{aa/bb:.2f}×",17,weight="bold")
txt(40,379,"C. Selected BF16 projection microkernels (paired median speedup)",17,weight="bold")
for i,(shape,mode,T,label) in enumerate([("gate_up","fused",4,"Fused gate/up T4"),("down","rows",4,"Row-block down T4"),("q","rows",4,"Row-block Q T4"),("fc","rows",16,"FC append T16")]):
 x=40;y=398+27*i
 row=next(z for z in k if z["shape"]==shape and z["variant"]==mode and int(z["T"])==T);speed=float(row["paired_median_speedup"])
 txt(x,y+14,label,14);rect(241,y,speed*180,17,"#157f8d");txt(250+speed*180,y+14,f"{speed:.2f}×",14)
rect(40,531,16,12,"#9ba9b9");txt(64,541,"baseline",13);rect(156,531,16,12,"#157f8d");txt(180,541,"optimized",13)
txt(300,541,"A/B: warm fixture stages; C: repeated selected matrices, cache hot. All checks exact.",12)
s.append("</svg>")
(p/"summary.svg").write_text("\n".join(s))
