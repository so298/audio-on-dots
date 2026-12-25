from pathlib import Path
import csv
r=Path("results");z=list(csv.DictReader(open(r/"q5ffn-summary.csv")));a={x["label"]:x for x in csv.DictReader(open(r/"ablation-summary.csv"))}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="340" viewBox="0 0 920 340">','<rect width="920" height="340" fill="#101b29"/>','<g font-family="system-ui,sans-serif" fill="#edf2f8">','<text x="28" y="36" font-size="22" font-weight="700">Exact Q5 FFN producer fusion</text>','<text x="28" y="59" font-size="13" fill="#a9bdce">Paired speed ratios • local actual weights and complete native velocity</text>']
rows=[]
for x in z:rows.append((f"Layer {x['layer']} · T{x['T']} · Q{'5' if x['weight_type']=='13' else '6'}",float(x["paired_cpu_speedup"]),float(x["paired_wall_speedup"])))
x=a["ablate-q5ffn"];rows.append(("Whole T750/P166/L12",float(x["paired_cpu_speedup"]),float(x["paired_wall_speedup"])))
svg.append('<path d="M510 82 V274" stroke="#a9bdce" stroke-dasharray="3 4"/><text x="510" y="291" text-anchor="middle" font-size="12">1×</text>')
for i,(l,c,w) in enumerate(rows):
 y=94+i*40
 svg.extend([f'<text x="28" y="{y+9}" font-size="13">{l}</text>',f'<line x1="310" y1="{y+5}" x2="710" y2="{y+5}" stroke="#344357"/>',f'<circle cx="{510+500*(c-1)}" cy="{y}" r="6" fill="#61caa6"/>',f'<circle cx="{510+500*(w-1)}" cy="{y+12}" r="5" fill="#7295cf"/>',f'<text x="865" y="{y+9}" text-anchor="end" font-size="13">{c:.3f}× CPU / {w:.3f}× wall</text>'])
svg.extend(['<text x="28" y="318" font-size="12" fill="#a9bdce">All outputs bit-exact. Green=CPU, blue=wall. Whole-stage wall result inconclusive.</text>','</g></svg>']);(r/"q5ffn-overview.svg").write_text("\n".join(svg))
