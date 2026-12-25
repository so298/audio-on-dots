#!/usr/bin/env python3
"""SVG from numeric paired projection diagnostics. No model/token inputs."""
import json,html
from pathlib import Path
root=Path(__file__).resolve().parent/'results'
x=json.loads((root/'summary.json').read_text())
p=next(v for v in x['paired_replay']if v['label']=='paired-profile-dyn8')
stats=p['projection_profile']
rows=[
 ('Forward seconds per token',p['a_forward_s']/p['paired_tokens']*1000,p['b_forward_s']/p['paired_tokens']*1000,'ms'),
 ('Projection-region wall',stats['region_wall']['a_sum'],stats['region_wall']['b_sum'],'s total'),
 ('CPU while doing tasks',stats['work_cpu']['a_sum'],stats['work_cpu']['b_sum'],'CPU-s total'),
 ('Estimated wait to last finish',stats['idle_est']['a_sum'],stats['idle_est']['b_sum'],'thread-s total'),
 ('Worker finish-time spread',stats['finish_spread']['a_sum'],stats['finish_spread']['b_sum'],'s total'),
]
W,H=1000,520
s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fbfcff"/>',
   '<g font-family="system-ui, sans-serif" fill="#17243c">',
   '<text x="44" y="44" font-size="27" font-weight="700">Exact target LM: dynamic projection scheduling</text>',
   '<text x="44" y="72" font-size="15" fill="#52627a">One packed model · 64 paired forwards · same arithmetic and exact logits/cache path</text>',
   '<rect x="44" y="89" width="16" height="13" rx="2" fill="#64748b"/><text x="67" y="101" font-size="15">Original static</text>',
   '<rect x="230" y="89" width="16" height="13" rx="2" fill="#0e987f"/><text x="253" y="101" font-size="15">Dynamic, 8 tiles/chunk</text>',
   '<text x="730" y="101" font-size="14" fill="#52627a">Static normalized to 100%</text>']
for i,(label,a,b,unit) in enumerate(rows):
 y=132+i*61;ratio=b/a
 s.append(f'<text x="44" y="{y+20}" font-size="15" font-weight="600">{html.escape(label)}</text>')
 s.append(f'<rect x="335" y="{y}" width="430" height="14" rx="3" fill="#64748b"/>')
 s.append(f'<rect x="335" y="{y+19}" width="{430*ratio:.2f}" height="14" rx="3" fill="#0e987f"/>')
 s.append(f'<text x="776" y="{y+11}" font-size="13" fill="#475569">{a:.3f} {html.escape(unit)}</text>')
 s.append(f'<text x="{min(770,345+430*ratio):.1f}" y="{y+30}" font-size="13" fill="#0d7164">{b:.3f} {html.escape(unit)} ({(ratio-1)*100:+.1f}%)</text>')
s.append(f'<text x="44" y="455" font-size="15" font-weight="650">Observed throughput: {p["a_tok_s"]:.2f} → {p["b_tok_s"]:.2f} tok/s ({p["wall_speedup"]:.3f}×)</text>')
s.append(f'<text x="44" y="479" font-size="13" fill="#52627a">Exactly {int(stats["regions"]["a_sum"]):,} regions and {int(stats["tasks"]["a_sum"]):,} tiles per mode; shared guest steal {p["monitor"]["steal_pct"]:.2f}%.</text>')
s.append('<text x="44" y="500" font-size="13" fill="#52627a">Wait/spread are measured pre-barrier finish timestamp diagnostics, not physical host-stall counters.</text></g></svg>')
(root/'schedule-profile.svg').write_text('\n'.join(s)+'\n')

# Single-instance full replay ABBA, when all four trials complete.
long=[v for v in x['replay']if v['label'].startswith('sched-v1-long-')]
order=['sched-v1-long-a1','sched-v1-long-b1','sched-v1-long-b2','sched-v1-long-a2']
if {v['label']for v in long}==set(order):
    rr=[next(v for v in long if v['label']==k)for k in order]
    W,H=1000,550
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fbfcff"/>',
       '<g font-family="system-ui, sans-serif" fill="#17243c">',
       '<text x="43" y="44" font-size="27" font-weight="700">749-step target LM ABBA: static vs dynamic8</text>',
       '<text x="43" y="70" font-size="15" fill="#52627a">One model instance per run · same input, target precision and eight worker affinity · exact logits</text>',
       '<rect x="43" y="91" width="14" height="12" fill="#64748b"/><text x="64" y="102" font-size="14">Original static</text>',
       '<rect x="232" y="91" width="14" height="12" fill="#0e987f"/><text x="253" y="102" font-size="14">Dynamic,8</text>']
    kinds=[('Observed rate (tok/s)','throughput',1.0),('Process CPU per token (ms)','forward_cpu_per_token_s',1000.0),('Per-token p50 wall (ms)','forward_seconds_p50',1000.0)]
    for pi,(title,key,scale) in enumerate(kinds):
        y=144+pi*110;mx=max(v[key]*scale for v in rr)*1.18
        s.append(f'<text x="43" y="{y}" font-size="16" font-weight="600">{title}</text>')
        for j,v in enumerate(rr):
            xx=43+j*233;val=v[key]*scale;color="#0e987f" if '-b' in v['label'] else "#64748b";bw=185*val/mx
            s.append(f'<rect x="{xx}" y="{y+14}" width="{bw:.2f}" height="22" rx="3" fill="{color}"/>')
            s.append(f'<text x="{xx+bw+5:.2f}" y="{y+30}" font-size="15" font-weight="600">{val:.2f}</text>')
            if pi==0:s.append(f'<text x="{xx}" y="{y+55}" font-size="13" fill="#52627a">{v["label"][-2:].upper()} · steal {v["steal_pct"]:.1f}%</text>')
            if pi==2:s.append(f'<text x="{xx}" y="{y+55}" font-size="13" fill="#52627a">p95: {v["forward_seconds_p95"]*1000:.1f} ms</text>')
    a=[v for v in rr if '-a'in v['label']];b=[v for v in rr if '-b'in v['label']]
    am=sum(v['throughput']for v in a)/2;bm=sum(v['throughput']for v in b)/2
    s.append(f'<text x="43" y="493" font-size="16" font-weight="650">Arithmetic-mean rate: {am:.2f} → {bm:.2f} tok/s ({bm/am:.3f}×); separate host intervals.</text>')
    s.append('<text x="43" y="518" font-size="13" fill="#52627a">Compare p50/p95 and the preceding same-process paired diagnostic; do not attribute all cross-trial variance to scheduling.</text>')
    s.append('</g></svg>');(root/'schedule-long.svg').write_text('\n'.join(s)+'\n')
