#!/usr/bin/env python3
"""Static SVG from analytical stripe geometry sweep; not a measured throughput plot."""
import sys,csv,html
from pathlib import Path
rows=list(csv.DictReader(open(sys.argv[1])));out=Path(sys.argv[2]);w=1180;h=694
L,R,T,B=95,50,100,145;pw=w-L-R;ph=h-T-B
xmin,xmax=200,3250;ymin,ymax=0,72
xx=lambda x:L+(x-xmin)/(xmax-xmin)*pw
yy=lambda y:T+ph-(y-ymin)/(ymax-ymin)*ph
colors=['#2d84e5','#009e99','#835bd5','#e09629','#d95470']
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="50" y="43" font-size="30" font-weight="700">VAE | Spatial strip trade-off</text>','<text x="50" y="68" font-size="14" fill="#4a647d">383-frame window · theoretical graph-lifetime floor (not RSS) · dense FP32 work including halo repeats</text>']
for y in range(0,71,10):
 s += [f'<line x1="{L}" x2="{w-R}" y1="{yy(y):.2f}" y2="{yy(y):.2f}" stroke="#dbe4eb"/>',f'<text x="{L-12}" y="{yy(y)+5:.2f}" font-size="13" fill="#506579" text-anchor="end">{y}%</text>']
for x in range(500,3001,500):
 s += [f'<line x1="{xx(x):.2f}" x2="{xx(x):.2f}" y1="{T}" y2="{T+ph}" stroke="#eff3f6"/>',f'<text x="{xx(x):.2f}" y="{T+ph+19}" font-size="13" fill="#506579" text-anchor="middle">{x}</text>']
for r in rows:
 x,y=float(r['phase_peak_live_mib']),float(r['dense_overhead_pct']);i=int(r['first'])-2
 if xmin<=x<=xmax and ymin-1e-6<=y<=ymax:
  s.append(f'<circle cx="{xx(x):.2f}" cy="{yy(y):.2f}" r="3.8" fill="{colors[i]}" opacity=".34"><title>{html.escape(str(r))}</title></circle>')
pareto=[r for r in rows if r['pareto']=='True']
pts=' '.join(f'{xx(float(r["phase_peak_live_mib"])):.2f},{yy(float(r["dense_overhead_pct"])):.2f}' for r in pareto)
s.append(f'<polyline points="{pts}" fill="none" stroke="#18334b" stroke-width="2" stroke-linejoin="round"/>')
for r in pareto:
 s.append(f'<circle cx="{xx(float(r["phase_peak_live_mib"])):.2f}" cy="{yy(float(r["dense_overhead_pct"])):.2f}" r="3.8" fill="#18334b"/>')
# The exact V2 flags 512/4/80 use identical actual 67-bin geometry as cap72.
a=next(r for r in rows if (r['first'],r['time_cap'],r['freq_cap'])==('4','512','72'))
b=next(r for r in rows if (r['first'],r['time_cap'],r['freq_cap'])==('3','384','0'))
for r,dx,dy,label,color in [(a,35,-55,'Selected V2: 823 MiB, +5.95%','#cc3765'),(b,75,-23,'Candidate shape: 864 MiB, +4.82%','#0c8968')]:
 x,y=xx(float(r['phase_peak_live_mib'])),yy(float(r['dense_overhead_pct']));s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="none" stroke="{color}" stroke-width="3"/><path d="M{x:.2f},{y:.2f} L{x+dx:.2f},{y+dy:.2f}" stroke="{color}" fill="none"/><text x="{x+dx+5:.2f}" y="{y+dy-4:.2f}" font-size="13" font-weight="700" fill="{color}">{label}</text>')
s+= [f'<text x="{L+pw/2}" y="{T+ph+51}" text-anchor="middle" font-size="16">Estimated simultaneous activation floor (MiB)</text>',f'<text x="25" y="{T+ph/2}" transform="rotate(-90 25 {T+ph/2})" text-anchor="middle" font-size="16">Dense work overhead vs no subdivision</text>']
for i,c in enumerate(colors):
 x=L+i*170;s += [f'<circle cx="{x}" cy="{h-65}" r="5" fill="{c}"/>',f'<text x="{x+13}" y="{h-60}" font-size="13">Start stream {i+2}</text>']
s += ['<text x="50" y="658" font-size="13" fill="#4a647d">Black line: Pareto frontier among 275 shapes. No weights, page slack, library scratch, or timing measured here.</text>','</g></svg>'];out.write_text('\n'.join(s))
