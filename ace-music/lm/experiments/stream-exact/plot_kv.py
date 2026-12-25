#!/usr/bin/env python3
"""SVG compact KV memory accounting and numerical-only performance data."""
import csv
from pathlib import Path
p=Path(__file__).resolve().parent/'results'
a=list(csv.DictReader((p/'kv-half-attention-summary.csv').open()))
b=list(csv.DictReader((p/'kv-half-paired-summary.csv').open()))
W,H=1000,580
s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fbfcff"/>',
   '<g font-family="system-ui, sans-serif" fill="#17243c">',
   '<text x="43" y="43" font-size="27" font-weight="700">Store existing FP16 cache bits, not rounded FP32</text>',
   '<text x="43" y="70" font-size="15" fill="#52627a">Target arithmetic unchanged · exact logits, hidden taps and KV/GDN rollback checks</text>',
   '<rect x="43" y="90" width="15" height="13" fill="#64748b"/><text x="65" y="102" font-size="14">Prior FP32 storage</text>',
   '<rect x="235" y="90" width="15" height="13" fill="#0e987f"/><text x="257" y="102" font-size="14">Exact compact FP16</text>',
   '<text x="43" y="145" font-size="18" font-weight="650">Logical KV cache storage (MiB)</text>',
   '<text x="535" y="145" font-size="18" font-weight="650">Attention-only median CPU time reduction</text>']
for i,(label,n) in enumerate([('~30 s',984),('~5 min',7734),('~10 min',15234)]):
 y=179+i*77;v=n/32;u=v/2
 s.append(f'<text x="43" y="{y}" font-size="15">{label} · {n:,} context tokens</text>')
 for off,x,col in [(8,v,'#64748b'),(29,u,'#0e987f')]:
  bw=340*x/476.0625
  s.append(f'<rect x="43" y="{y+off}" width="{bw:.2f}" height="15" rx="3" fill="{col}"/>')
  s.append(f'<text x="{50+bw:.2f}" y="{y+off+12}" font-size="13">{x:.2f} MiB</text>')
for i,r in enumerate(a):
 y=181+i*52;ratio=float(r['cpu_speedup']);red=100*(1-1/ratio);bw=260/35*red
 s.append(f'<text x="535" y="{y+16}" font-size="15">{int(r["context"]):,}</text><rect x="615" y="{y}" width="{max(0,bw):.2f}" height="22" rx="3" fill="#0e987f"/><text x="{625+max(0,bw):.2f}" y="{y+16}" font-size="14">{red:.1f}% ({ratio:.2f}×)</text>')
s.append('<text x="43" y="405" font-size="14" fill="#52627a">Estimates: 25 music tokens/s +234 prefix. Logical KV only; not peak RSS.</text>')
s.append('<text x="535" y="405" font-size="14" fill="#52627a">Repeated synthetic microbenchmark, not whole LM.</text>')
s.append('<line x1="43" y1="427" x2="957" y2="427" stroke="#d8e2ee"/>')
s.append('<text x="43" y="460" font-size="17" font-weight="650">Actual one-model paired target replay</text>')
for i,r in enumerate(b[:2]):
 s.append(f'<text x="43" y="{486+i*26}" font-size="15">P{r["prefix"]}+{r["steps"]} · {float(r["prior_tok_s"]):.2f} → {float(r["compact_tok_s"]):.2f} tok/s · KV {int(r["prior_kv_bytes"]):,} → {int(r["compact_kv_bytes"]):,} bytes</text>')
s.append('<text x="43" y="555" font-size="13" fill="#52627a">All comparisons exact. At 16k, synthetic wall time was slightly slower despite lower CPU time; no universal speedup claim.</text>')
s.append('</g></svg>');(p/'kv-half.svg').write_text('\n'.join(s)+'\n')
