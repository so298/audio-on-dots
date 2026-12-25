import csv,statistics as S
from pathlib import Path
r=Path("results");z=list(csv.DictReader(open(r/"thp-summary.csv")))
a=[x for x in z if x["enabled"]=="0"];b=[x for x in z if x["enabled"]=="1"]
m=lambda z,k:S.median(float(x[k])for x in z)
metrics=[("Minor page faults",m(a,"minor_faults"),m(b,"minor_faults"),"count"),("System CPU",m(a,"sys_cpu_s"),m(b,"sys_cpu_s"),"s"),("Cold velocity wall",m(a,"cold_wall_s"),m(b,"cold_wall_s"),"s"),("Warm velocity wall",m(a,"warm_wall_s"),m(b,"warm_wall_s"),"s"),("Full process wall",m(a,"process_wall_s"),m(b,"process_wall_s"),"s")]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="380" viewBox="0 0 920 380">','<rect width="920" height="380" fill="#101b29"/>','<g font-family="system-ui,sans-serif" fill="#edf2f8">','<text x="28" y="36" font-size="22" font-weight="700">THP packed weights: fewer faults, near-flat latency</text>','<text x="28" y="60" font-size="13" fill="#a9bdce">Exact fixed diagnostic • two fresh ABBA pairs • normalized median (lower is better)</text>']
for i,(l,x,y,u) in enumerate(metrics):
 v=91+i*48
 svg.extend([f'<text x="28" y="{v+14}" font-size="13">{l}</text>',f'<rect x="230" y="{v}" width="330" height="14" rx="3" fill="#7288b4"/>',f'<rect x="230" y="{v+17}" width="{330*y/x}" height="14" rx="3" fill="#64c9a6"/>',f'<text x="590" y="{v+20}" font-size="13">{x:,.0f} → {y:,.0f}' + ('' if u=='count' else ' s')+'</text>' if u=='count' else f'<text x="590" y="{v+20}" font-size="13">{x:.3f}s → {y:.3f}s</text>'])
svg += ['<rect x="230" y="338" width="15" height="12" fill="#7288b4"/><text x="253" y="349" font-size="13">THP off</text>','<rect x="355" y="338" width="15" height="12" fill="#64c9a6"/><text x="378" y="349" font-size="13">THP on</text>','<text x="28" y="370" font-size="12" fill="#a9bdce">0 → 0.85–0.87 GiB actual anonymous huge pages; same ~3.536 GiB peak RSS, all exact.</text>','</g></svg>']
(r/"thp-overview.svg").write_text("\n".join(svg))
