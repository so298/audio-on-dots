#!/usr/bin/env python3
"""Dependency-free SVG of warm latency, accounted cores, and guest steal."""
import csv,html,sys
from pathlib import Path
res=(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)/"results"
rows=list(csv.DictReader((res/"aggregate.csv").open()))
colors={"ref":"#2563eb","strict":"#16a34a","ultra":"#ea580c"}
names={"ref":"GGML reference","strict":"Prior native","ultra":"Ultra hybrid"}
def f(r,k):
 try:return float(r[k])
 except (ValueError,TypeError,KeyError):return None
w,h=1180,790
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>']
def tx(x,y,t,size=13,color="#111827",weight=400,anchor="start"):
 svg.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(str(t))}</text>')
def line(x1,y1,x2,y2,col="#cbd5e1",width=1):
 svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{width}"/>')
tx(42,35,"ACE Music DiT CPU sweep | T=750 · P=166 · L=12",23,weight=700)
tx(42,60,"Warm velocity evaluations, independent processes; guest counters are descriptive, not causal",14,"#475569")
for i,b in enumerate(["ref","strict","ultra"]):
 x=48+i*230
 svg.append(f'<circle cx="{x}" cy="87" r="5" fill="{colors[b]}"/>');tx(x+12,92,names[b],14)
panels=[("Warm velocity latency (seconds, lower is better)","warm_median_s","warm_min_s","warm_max_s",0),
        ("Accounted child CPU equivalents (warm boundary intervals)","warm_cpu_equiv_median",None,None,1),
        ("Guest CPU steal (%) across warm boundary intervals","warm_steal_median_pct","warm_steal_min_pct","warm_steal_max_pct",2)]
threads=sorted(set(int(r["threads"]) for r in rows))
for title,key,lo,hi,pi in panels:
 y0=108+pi*218;left=80;right=1140;top=y0+28;bottom=y0+184
 tx(42,y0+18,title,16,weight=600)
 values=[f(r,key) for r in rows]+([f(r,hi) for r in rows] if hi else [])
 vmax=max([v for v in values if v is not None]+[1])*1.15
 def Y(v):return bottom-(v/vmax)*(bottom-top)
 for j in range(5):
  value=vmax*j/4;y=Y(value)
  line(left,y,right,y);tx(left-8,y+4,f"{value:.1f}",11,"#64748b",anchor="end")
 if len(threads)<=1:
  xpos={n:(left+right)/2 for n in threads}
 else:xpos={n:left+100+i*(right-left-200)/(len(threads)-1) for i,n in enumerate(threads)}
 for n in threads:
  tx(xpos[n],bottom+18,f"{n} workers",12,anchor="middle")
 for bi,b in enumerate(["ref","strict","ultra"]):
  rlist=sorted([r for r in rows if r["backend"]==b],key=lambda r:int(r["threads"]))
  pts=[]
  for r in rlist:
   value=f(r,key)
   if value is None:continue
   x=xpos[int(r["threads"])]+(bi-1)*24;y=Y(value);pts.append((x,y))
   low=f(r,lo) if lo else None;high=f(r,hi) if hi else None
   if low is not None and high is not None:
    line(x,Y(low),x,Y(high),colors[b],2);line(x-4,Y(low),x+4,Y(low),colors[b],2);line(x-4,Y(high),x+4,Y(high),colors[b],2)
   svg.append(f'<circle cx="{x}" cy="{y}" r="4.8" fill="{colors[b]}"/>')
   tx(x,y-9,f"{value:.2f}",10,colors[b],anchor="middle")
  if len(pts)>1:svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in pts)}" fill="none" stroke="{colors[b]}" stroke-width="1.5" opacity="0.6"/>')
svg.append("</svg>")
(res/"scaling.svg").write_text("\n".join(svg)+"\n")
