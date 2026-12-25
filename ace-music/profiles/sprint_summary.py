#!/usr/bin/env python3
"""Build the sprint's normalized timing summary from checked-in public metrics.
No model weights, generated audio or raw token fixtures required.
"""
from pathlib import Path
from statistics import mean
import csv,json,html
R=Path(__file__).resolve().parents[1]
P=R/'pipeline/full-e2e'
def load(n): return json.loads((P/n).read_text())
stages=['Plan','Music','DiT','VAE (process + format)','Process / load / other']
names=['Plan','Music','DiT','VAE + format','Other']
colors=['#64748b','#3174b9','#8b5cf6','#008e92','#cfab60']
def times(d):
 t=[d['stage'][x]['wall_s'] for x in stages[:-1]]
 return [*t, d.get('e2e',d.get('timing'))['wall_s']-sum(t)]
a,b=map(load,['f4-actual-30s.json','f4-actual-repeat-30s.json'])
strict=load('hybrid-30s.json');long=load('long90-f4.json')
rows=[('30s strict (one run)',30,times(strict)),('30s F4 (two-run mean)',30,[mean(x) for x in zip(times(a),times(b))]),('89.24s F4 (one run)',89.24,times(long))]
out=R/'profiles/figures';out.mkdir(exist_ok=True)
with (out/'sprint-normalized.csv').open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['condition','output_seconds',*names,'total_seconds','real_time_factor'])
 for label,s,t in rows:w.writerow([label,s,*t,sum(t),sum(t)/s])
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="440" viewBox="0 0 1100 440">','<rect width="1100" height="440" fill="#ffffff"/>','<g font-family="system-ui,sans-serif" fill="#142b42">','<text x="40" y="42" font-size="26" font-weight="700">ACE Music CPU | Where time remains</text>','<text x="40" y="68" font-size="14" fill="#506478">Real application measurements · time per second of generated audio · lower is better</text>']
x0=300; width=700; maxx=7.0
for i in range(8):
 x=x0+width*i/maxx
 svg.append(f'<line x1="{x:.1f}" y1="112" x2="{x:.1f}" y2="312" stroke="#e2e8f0"/><text x="{x:.1f}" y="104" font-size="13" text-anchor="middle">{i}×</text>')
for j,(label,s,t) in enumerate(rows):
 y=135+j*69;x=x0
 svg.append(f'<text x="40" y="{y+17}" font-weight="600" font-size="15">{html.escape(label)}</text><text x="40" y="{y+38}" font-size="13" fill="#506478">{sum(t):.1f} s total</text>')
 for v,c in zip(t,colors):
  z=width*v/s/maxx
  svg.append(f'<rect x="{x:.2f}" y="{y}" width="{z:.2f}" height="38" fill="{c}" rx="2"/>')
  if z>59:svg.append(f'<text x="{x+z/2:.2f}" y="{y+24}" fill="white" text-anchor="middle" font-size="13" font-weight="700">{v/s:.2f}×</text>')
  x+=z
 svg.append(f'<text x="{x+9:.2f}" y="{y+24}" font-size="15" font-weight="700">{sum(t)/s:.2f}×</text>')
x=40
for name,c in zip(names,colors):
 svg.append(f'<rect x="{x}" y="348" width="15" height="15" fill="{c}"/><text x="{x+22}" y="360" font-size="14">{html.escape(name)}</text>');x+=max(100,len(name)*9+40)
svg.extend(['<text x="40" y="397" font-size="13" fill="#506478">Long run uses 4 overlapping DiT windows, short runs use a single whole window.</text>','<text x="40" y="418" font-size="13" fill="#506478">F4 is not bitwise identical to exact VAE; long tail crop is a separate replay, not included above.</text>','</g></svg>'])
(out/'sprint-normalized.svg').write_text('\n'.join(svg)+'\n')
