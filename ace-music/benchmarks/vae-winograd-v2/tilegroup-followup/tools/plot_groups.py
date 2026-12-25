#!/usr/bin/env python3
"""Numeric timing/CPU/RSS summaries of separately run existing-latent VAE trials."""
import json,re,sys
from pathlib import Path
exact=Path(sys.argv[1]);f4=Path(sys.argv[2]);follow=Path(sys.argv[3]);out=Path(sys.argv[4]);durations=[('8s',200,'arena-huge8','f4-arena-all8','f4-arena-tile2048-8'),('30s',750,'arena-huge30','f4-arena-all30','f4-arena-tile2048-30')]
rows=[]
for dur,frames,x,y,z in durations:
 rr=[]
 for path,stem in [(exact,x),(f4,y),(follow,z)]:
    a=json.load(open(path/(stem+'.json')));l=(path/(stem+'.log')).read_text();d=float(re.search(fr'pass=0 frames={frames} wall=([.\d]+)',l)[1]);rr.append([d,a['child_user_cpu_s']+a['child_system_cpu_s'],a['peak_child_rss_kib']/2**20,a['guest_cpu']['cpu']['steal_pct']])
 rows.append(rr)
w,h=1160,680;s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="35" y="43" font-size="30" font-weight="700">VAE | Larger F4 transform batches</text>','<text x="35" y="70" fill="#4a647d" font-size="14">Existing-latent replays, eight workers, within-duration fixed partition. F4 512 and 2048 output bytes are identical.</text>']
colors=['#447bbb','#adb8c9','#009b92'];legend=['Exact V2','F4 · group512','F4 · group2048']
for k,label in enumerate(legend):
 x=655+155*k;s+=[f'<rect x="{x}" y="91" width="17" height="12" fill="{colors[k]}"/>',f'<text x="{x+23}" y="102" font-size="13">{label}</text>']
labels=['Decoder wall (s)','Aggregate CPU (s)','Peak RSS (GiB)','Guest steal (%)'];maxvs=[[22,125,3,25],[80,500,3.5,25]]
for i,(d,rr) in enumerate(zip(durations,rows)):
 L=85+580*i;pw=430;s.append(f'<text x="{L}" y="140" font-size="20" font-weight="650">{d[0]} clip</text>')
 for j,label in enumerate(labels):
    y=170+104*j;s.append(f'<text x="{L}" y="{y-4}" font-size="14">{label}</text>')
    for k in range(3):
      v=rr[k][j];bw=pw*v/maxvs[i][j];y0=y+23*k;s.append(f'<rect x="{L}" y="{y0}" width="{bw:.2f}" height="17" rx="2" fill="{colors[k]}"/><text x="{L+bw+7:.2f}" y="{y0+13}" font-size="13">{v:.2f}</text>')
s += ['<text x="35" y="626" font-size="16" font-weight="600">30s: 1.41× decoder throughput / 1.57× aggregate CPU efficiency vs exact V2; higher RSS.</text>','<text x="35" y="650" font-size="13" fill="#4a647d">Single measurements at varying guest contention. F4 remains non-bitwise vs direct: max1 PCM16 LSB on the same 383/16 partition.</text>','</g></svg>'];out.write_text('\n'.join(s))
