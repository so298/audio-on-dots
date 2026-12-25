#!/usr/bin/env python3
"""SVG of actual arena event timeline and optional offline placement plan.
Event order is not elapsed time; size-only, no tensor values/real addresses."""
import argparse,re,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('trace');p.add_argument('plan');p.add_argument('summary');p.add_argument('output');a=p.parse_args()
plan=[tuple(map(int,l.split())) for l in Path(a.plan).read_text().splitlines() if l and not l.startswith('#')];summary=json.load(open(a.summary))
actual={};planned={};ix=0;rows=[]
for l in Path(a.trace).read_text().splitlines():
 m=re.match(r'arena_trace (alloc|free) (\d+) (\d+)',l)
 if not m:continue
 kind,n0,n=m[1],int(m[2]),int(m[3])
 if kind=='alloc':
  assert n0 not in actual;assert plan[ix][0]==n;actual[n0]=(n,ix);planned[ix]=(plan[ix][1],n);ix+=1
 else:
  n1,i=actual.pop(n0);assert n==n1;planned.pop(i)
 rows.append((sum(n for n,_ in actual.values())/2**20,max((o+n for o,(n,_) in actual.items()),default=0)/2**20,max((o+n for o,n in planned.values()),default=0)/2**20))
assert ix==len(plan)
w,h=1150,690;L,R,T,B=95,55,125,143;pw=w-L-R;ph=h-T-B;ylim=math.ceil(max(v[1] for v in rows)/250)*250
xx=lambda k:L+k/(len(rows)-1)*pw
yy=lambda v:T+ph-v/ylim*ph
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="36" y="47" font-size="30" font-weight="700">VAE | Exact arena allocation lifetimes</text>','<text x="36" y="74" font-size="14" fill="#4a647d">383/16 ownership · same model and existing latent · event order, not elapsed time or process RSS</text>']
for i,(txt,c) in enumerate([('Actual live bytes','#386fb6'),('Original occupied extent','#b65377'),('Simulated planned extent','#139b92')]):
 x=L+i*310;s+= [f'<line x1="{x}" x2="{x+28}" y1="100" y2="100" stroke="{c}" stroke-width="3"/>',f'<text x="{x+35}" y="105" font-size="14">{txt}</text>']
for v in range(0,ylim+1,250):
 y=yy(v);s += [f'<line x1="{L}" x2="{w-R}" y1="{y:.2f}" y2="{y:.2f}" stroke="#e1e9ef"/>',f'<text x="{L-10}" y="{y+5:.2f}" text-anchor="end" font-size="14" fill="#4a647d">{v}</text>']
for vv in (0,.25,.5,.75,1):
 k=round(vv*(len(rows)-1));x=xx(k);s += [f'<line x1="{x:.2f}" x2="{x:.2f}" y1="{T}" y2="{T+ph}" stroke="#edf3f6"/>',f'<text x="{x:.2f}" y="{T+ph+22}" text-anchor="middle" font-size="14" fill="#4a647d">{k+1}</text>']
for col,c in [(1,'#b65377'),(2,'#139b92'),(0,'#386fb6')]:
 points=' '.join(f'{xx(k):.1f},{yy(v[col]):.1f}' for k,v in enumerate(rows));s.append(f'<polyline points="{points}" stroke="{c}" fill="none" stroke-width="1.7" opacity=".8"/>')
s.extend([f'<text x="{L+pw/2}" y="{T+ph+52}" font-size="15" text-anchor="middle">Arena allocation / free event index</text>',f'<text x="22" y="{T+ph/2}" transform="rotate(-90 22 {T+ph/2})" text-anchor="middle" font-size="16">MiB</text>'])
orig=summary['variants_mib']['actual'];best=summary['selected_highwater_mib'];floor=summary['shape_peak_live_mib'];s.extend([f'<text x="36" y="630" font-weight="600" font-size="15">Peak live {floor:.1f} MiB · actual high-water {orig:.1f} MiB · compact simulation {best:.1f} MiB ({summary["max_compaction_pct"]:.1f}% lower)</text>','<text x="36" y="653" font-size="13" fill="#4a647d">Complete placement is checked for overlapping lifetimes. Planned extent is simulation until separately replayed.</text>','</g></svg>']);Path(a.output).write_text('\n'.join(s))
