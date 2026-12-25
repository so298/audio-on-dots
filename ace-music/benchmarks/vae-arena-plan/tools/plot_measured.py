#!/usr/bin/env python3
"""Measured decoder memory and latency; distinguish trace instrumentation."""
import sys,json,re
from pathlib import Path
old=Path(sys.argv[1]);new=Path(sys.argv[2]);out=Path(sys.argv[3]);tags=[('exact V2 (clean)',old,'arena-huge30'),('exact V2 (trace)',new,'arena-trace30'),('offline 830MiB',new,'arena-compact30')]
rows=[]
for label,dir,k in tags:
 j=json.load(open(dir/(k+'.json')));l=(dir/(k+'.log')).read_text();dec=float(re.search(r'pass=0 frames=750 wall=([.\d]+)',l)[1]);live=float(re.search(r'peak_live_mib=([.\d]+)',l)[1]);high=float(re.search(r'highwater_mib=([.\d]+)',l)[1]);rows.append((label,[dec,j['peak_child_rss_kib']/2**20,high,live,j['child_user_cpu_s']+j['child_system_cpu_s'],j['guest_cpu']['cpu']['steal_pct']]))
items=[('Decoder wall','s',80),('Peak RSS','GiB',2.2),('Arena high-water','MiB',1400),('Peak simultaneous live','MiB',1400),('Aggregate CPU','s',500),('Guest steal','%',15)]
w,h=1160,790;L=288;pw=760;colors=['#447bbc','#9aabc0','#009b92'];s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="39" y="47" font-size="31" font-weight="700">VAE | Planned placement measured</text>','<text x="39" y="74" font-size="14" fill="#4a647d">Same fixed 30s latent, 383/16 partition, 8 workers; all float32 output bytes identical.</text>']
for j,(label,_) in enumerate(rows):
 x=L+j*250;s += [f'<rect x="{x}" y="91" width="17" height="14" fill="{colors[j]}"/><text x="{x+25}" y="104" font-size="14">{label}</text>']
for i,(label,unit,maxv) in enumerate(items):
 y=138+i*92;s.append(f'<text x="{L-18}" y="{y+25}" font-size="16" text-anchor="end">{label}</text>')
 for j,(name,vals) in enumerate(rows):
  v=vals[i];bw=pw*v/maxv;z=y+j*20;s+=[f'<rect x="{L}" y="{z}" width="{bw:.2f}" height="16" rx="2" fill="{colors[j]}"/>',f'<text x="{L+bw+8:.2f}" y="{z+13}" font-size="13">{v:.2f} {unit}</text>']
s+=['<text x="39" y="735" font-size="16" font-weight="600">Peak process RSS −20.9%; arena high-water −33.5%; no overflow; all 426 placements honored.</text>','<text x="39" y="761" font-size="13" fill="#4a647d">Wall essentially flat (+0.7% decoder), CPU +5.1%. Prefer this option for memory, not a speed claim.</text>','</g></svg>'];out.write_text('\n'.join(s))
