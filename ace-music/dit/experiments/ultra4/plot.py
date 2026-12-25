#!/usr/bin/env python3
from pathlib import Path
import csv
r=Path("results");z={x["label"]:x for x in csv.DictReader(open(r/"velocity-summary.csv"))}
labels=[("Phase3 tuned+pack","f32-base-r1"),("Phase4 graph","f32-new-graph"),("Graph + write-first","f32-new-nozero"),("Graph + write-first + pool","f32-new-pool")]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="360" viewBox="0 0 920 360">','<rect width="920" height="360" fill="#101b29"/>','<g font-family="system-ui,sans-serif" fill="#edf2f8">','<text x="28" y="36" font-size="22" font-weight="700">Phase4 exact F32 and graph screen</text>','<text x="28" y="60" font-size="13" fill="#a9bdce">Fixed T750/P166/L12 • 8 workers • actual Q5_K_M model • every result bit-exact</text>','<text x="28" y="88" font-size="14">Warm velocity median (seconds, lower is better)</text>']
for i,(l,k) in enumerate(labels):
 a=z[k];w=float(a["warm_median_s"]);y=107+43*i;svg.extend([f'<text x="28" y="{y+16}" font-size="13">{l}</text>',f'<rect x="240" y="{y}" width="{80*w}" height="23" rx="4" fill="#{"68c9a8" if i==0 else "7287b2"}"/>',f'<text x="{248+80*w}" y="{y+16}" font-size="13">{w:.3f}s</text>',f'<text x="850" y="{y+16}" text-anchor="end" font-size="13" fill="#a9bdce">{float(a["steal_pct"]):.1f}% steal</text>'])
svg+=['<path d="M28 294 H892" stroke="#344357"/>','<text x="28" y="319" font-size="14">Same-model phase4 graph A/B: paired CPU 1.005× (neutral); all exact.</text>','<text x="28" y="340" font-size="12" fill="#a9bdce">Fresh process variance confounds small changes. Pool is not a verified speed default.</text>','</g></svg>'];(r/"phase4-screen.svg").write_text("\n".join(svg))
