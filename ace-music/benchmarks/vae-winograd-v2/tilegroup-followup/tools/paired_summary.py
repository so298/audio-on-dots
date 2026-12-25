#!/usr/bin/env python3
"""Compare clean 30s standalone runs in reverse order. No trace/compact timing."""
import json,re,sys,statistics as st
from pathlib import Path
old=Path(sys.argv[1]);follow=Path(sys.argv[2]);out=Path(sys.argv[3]);svg=Path(sys.argv[4])
runspec=[('V2 earlier',old,'arena-huge30','exact'),('F4 A1',follow,'f4-arena-tile2048-30','f4'),('V2 B',follow,'arena-huge30-reverse','exact'),('F4 A2',follow,'f4-arena-tile2048-30-reverse','f4')]
r=[]
for label,path,stem,kind in runspec:
 a=json.load(open(path/(stem+'.json')));l=(path/(stem+'.log')).read_text();d=float(re.search(r'pass=0 frames=750 wall=([.\d]+)',l)[1]);r.append(dict(label=label,kind=kind,decoder_wall_s=d,process_wall_s=a['wall_s'],cpu_s=a['child_user_cpu_s']+a['child_system_cpu_s'],rss_gib=a['peak_child_rss_kib']/2**20,steal_pct=a['guest_cpu']['cpu']['steal_pct'],minor_faults=a['minor_page_faults']))
means={k:{f:st.mean(x[f] for x in r if x['kind']==k) for f in ['decoder_wall_s','process_wall_s','cpu_s','rss_gib','steal_pct','minor_faults']} for k in ['exact','f4']}
ratios={k:means['exact'][k]/means['f4'][k] for k in ['decoder_wall_s','process_wall_s','cpu_s']}
output=dict(runs=r,mean=means,ratios=ratios,note='Two standalone clean runs per route. F4 changes the summation order; compare quality JSONs and fixed partition. Scheduling varied. Ratios compare means, not CI or controlled hardware counter experiments.')
out.write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
w,h=1170,700;s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="#fff"/>','<g font-family="Inter,system-ui,sans-serif" fill="#192e42">','<text x="37" y="48" font-size="30" font-weight="700">VAE | 30s repetition check</text>','<text x="37" y="77" font-size="14" fill="#4a647d">Two clean runs per route · same fixed latent, 383/16 ownership · F4 has changed accumulation order</text>']
fields=[('decoder_wall_s','Decoder wall (s)',80),('cpu_s','Aggregate CPU (s)',500),('rss_gib','Peak RSS (GiB)',3.4),('steal_pct','Guest steal (%)',25)];colors={'exact':'#447bbb','f4':'#009b92'}
for i,(field,label,maxv) in enumerate(fields):
 L=155+i*255;W=190;y0=570;H=375;s += [f'<text x="{L+W/2}" y="132" text-anchor="middle" font-size="17" font-weight="650">{label}</text>']
 for j,n in enumerate(r):
    x=L+j*48;bar=H*n[field]/maxv;y=y0-bar;s += [f'<rect x="{x}" y="{y:.2f}" width="33" height="{bar:.2f}" fill="{colors[n["kind"]]}" rx="3"/>',f'<text x="{x+16.5}" y="{y-8:.2f}" font-size="13" text-anchor="middle">{n[field]:.1f}</text>']
    small=['V2','A1','B','A2'][j];s.append(f'<text x="{x+16.5}" y="{y0+24}" font-size="13" text-anchor="middle">{small}</text>')
 y=y0-H*means['exact'][field]/maxv;s.append(f'<line x1="{L-12}" x2="{L+W}" y1="{y:.2f}" y2="{y:.2f}" stroke="#447bbb" stroke-dasharray="4 3" opacity=".65"/>')
 y=y0-H*means['f4'][field]/maxv;s.append(f'<line x1="{L-12}" x2="{L+W}" y1="{y:.2f}" y2="{y:.2f}" stroke="#009b92" stroke-dasharray="4 3" opacity=".65"/>')
s += ['<rect x="37" y="99" width="16" height="12" fill="#447bbb"/><text x="62" y="110" font-size="13">Exact V2</text>','<rect x="163" y="99" width="16" height="12" fill="#009b92"/><text x="188" y="110" font-size="13">F4 group2048</text>',f'<text x="37" y="644" font-size="16" font-weight="650">Mean ratio: {ratios["decoder_wall_s"]:.2f}× decoder throughput, {ratios["cpu_s"]:.2f}× aggregate CPU efficiency; separate memory trade-off.</text>','<text x="37" y="670" font-size="13" fill="#4a647d">Dashed lines: per-route arithmetic means. Guest contention varied across serial runs; no HW counter or broad quality guarantee.</text>','</g></svg>'];svg.write_text('\n'.join(s))
