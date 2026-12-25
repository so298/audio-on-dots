#!/usr/bin/env python3
"""Model replay summary; nominal multiplication costs are not HW FLOP counts."""
import json,sys
from pathlib import Path
import re
base=Path(sys.argv[1]);cand=Path(sys.argv[2]);out=Path(sys.argv[3]);a=json.load(open(base/'arena-huge30.json'));b=json.load(open(cand/'f4-arena-all30.json'));n=json.load(open(base/'arena30-nominal.json'));m=json.load(open(cand/'f4-all30-nominal.json'));q=json.load(open(cand/'f4-all30-vexact.qjson'))
def decoder(d,p):
 l=(d/p).read_text();return float(re.search(r'pass=0 frames=750 wall=([.\d]+)',l)[1])
work=lambda n:sum(r['matrix_products_gflop'] for r in n['blocks'].values())/1000
items=[('Dense-equivalent work',n['nominal_dense_ref_total_gflop']/1000,m['nominal_dense_ref_total_gflop']/1000,'TF',35),('Matrix-product work',work(n),work(m),'TF',35),('Decoder wall',decoder(base,'arena-huge30.log'),decoder(cand,'f4-arena-all30.log'),'s',80),('Aggregate CPU',a['child_user_cpu_s']+a['child_system_cpu_s'],b['child_user_cpu_s']+b['child_system_cpu_s'],'s',500),('Peak process RSS',a['peak_child_rss_kib']/2**20,b['peak_child_rss_kib']/2**20,'GiB',3.5),('Guest aggregate steal',a['guest_cpu']['cpu']['steal_pct'],b['guest_cpu']['cpu']['steal_pct'],'%',25)]
w,h=1040,640;L=301;plotw=620
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="38" y="42" font-size="30" font-weight="700">VAE | Exact vs experimental F4</text>','<text x="38" y="69" font-size="14" fill="#4a647d">Same 30s existing latent and 383/16 ownership; internal tail subdivision differs.</text>','<rect x="690" y="88" width="18" height="13" fill="#407bbd"/><text x="718" y="100" font-size="13">Exact V2</text>','<rect x="820" y="88" width="18" height="13" fill="#009b92"/><text x="848" y="100" font-size="13">F4 FP32</text>']
for i,(label,a,b,unit,maxv) in enumerate(items):
 y=131+i*75;s += [f'<text x="{L-18}" y="{y+17}" text-anchor="end" font-size="15">{label}</text>']
 for j,(v,c) in enumerate([(a,'#407bbd'),(b,'#009b92')]):
  z=y+j*22;bw=plotw*v/maxv;s.append(f'<rect x="{L}" y="{z}" width="{bw:.2f}" height="17" rx="2" fill="{c}"/><text x="{L+bw+9:.2f}" y="{z+13}" font-size="13">{v:.2f}{unit}</text>')
s+=['<text x="38" y="596" font-size="14" font-weight="600">F4 vs exact PCM16: max 1 LSB, SNR 95.42 dB; no bitwise parity.</text>','<text x="38" y="618" font-size="13" fill="#4a647d">Product counts exclude transforms, padding of final tile groups, and memory traffic. No speedup established.</text>','</g></svg>'];out.write_text('\n'.join(s))
