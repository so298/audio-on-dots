#!/usr/bin/env python3
from pathlib import Path
import csv,statistics as S
r=Path("results");v={x["label"]:x for x in csv.DictReader(open(r/"velocity-summary.csv"))};a=list(csv.DictReader(open(r/"ablation-summary.csv")))
b=v["phase3-base-r1"];c=v["phase3-new-r1"]
labels=[("Text encode",float(b["prompt_s"])+float(b["lyric_s"]),float(c["prompt_s"])+float(c["lyric_s"])),("Cold velocity",float(b["cold_s"]),float(c["cold_s"])),("Warm velocity median",float(b["warm_median_s"]),float(c["warm_median_s"])),("Process wall",float(b["process_wall_s"]),float(c["process_wall_s"]))]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="930" height="440" viewBox="0 0 930 440">','<rect width="930" height="440" fill="#101b29"/>','<g font-family="system-ui,sans-serif" fill="#edf2f8">','<text x="30" y="36" font-size="22" font-weight="700">Phase 3: exact SIMD setup, graph ablations</text>','<text x="30" y="60" font-size="13" fill="#a9bdce">Actual fixed T750/P166/L12 • same Q5_K_M/Q8_K model • 8 VM workers</text>','<text x="30" y="94" font-size="16" font-weight="600">Full process screen · normalized duration</text>']
for i,(l,x,z) in enumerate(labels):
 y=112+43*i;svg.extend([f'<text x="30" y="{y+17}" font-size="13">{l}</text>',f'<rect x="230" y="{y}" width="330" height="13" rx="3" fill="#6683b1"/>',f'<rect x="230" y="{y+16}" width="{330*z/x}" height="13" rx="3" fill="#63cba8"/>',f'<text x="585" y="{y+19}" font-size="13">{x:.3f}s → {z:.3f}s</text>'])
svg+=['<rect x="230" y="292" width="15" height="12" fill="#6683b1"/><text x="253" y="303" font-size="13">Phase2 tuned</text>','<rect x="375" y="292" width="15" height="12" fill="#63cba8"/><text x="398" y="303" font-size="13">Phase3 all-on</text>','<text x="30" y="339" font-size="16" font-weight="600">Same-model paired graph-only CPU ratios (1× = parity)</text>']
for i,x in enumerate(a):
 y=363+i*24;z=float(x["paired_cpu_speedup"]);name=x["label"].replace("ablate-","")
 svg.extend([f'<text x="30" y="{y+10}" font-size="13">{name}</text>',f'<line x1="230" y1="{y+6}" x2="560" y2="{y+6}" stroke="#344357" stroke-width="8"/>',f'<line x1="395" y1="{y-3}" x2="395" y2="{y+14}" stroke="#a9bdce"/>',f'<circle cx="{395+(z-1)*650}" cy="{y+6}" r="6" fill="#63cba8"/>',f'<text x="585" y="{y+11}" font-size="13">{z:.3f}× · steal {float(x["process_steal_pct"]):.1f}%</text>'])
svg+=['</g></svg>'];(r/"phase3-overview.svg").write_text("\n".join(svg))
