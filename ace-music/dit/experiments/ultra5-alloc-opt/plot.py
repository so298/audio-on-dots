import csv,statistics as S
from pathlib import Path
r=Path("results");z=list(csv.DictReader(open(r/"velocity-summary.csv")));a=[x for x in z if x["label"].startswith("alloc5-zero-r")];b=[x for x in z if x["label"].startswith("alloc5-nozero-r")]
if len(a)!=2 or len(b)!=2:raise SystemExit("need ABBA")
m=lambda z,k:S.median(float(x[k])for x in z)
# Micro results from allocator-audit/ allocator-summary.csv (CPU milliseconds).
# Same startup-global allocator semantics; synthetic allocate+overwrite.
local=[("Standard vector",22.682),("Old guarded nozero",84.187),("Global-option nozero",11.644)]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="420" viewBox="0 0 950 420">','<rect width="950" height="420" fill="#101b29"/>','<g font-family="system-ui,sans-serif" fill="#edf2f8">','<text x="28" y="35" font-size="22" font-weight="700">Allocator audit: microkernel benefit vs full velocity</text>','<text x="28" y="59" font-size="13" fill="#a9bdce">Exact global-option allocator • same model • process-fixed flags</text>','<text x="28" y="88" font-size="15" font-weight="600">Synthetic allocations (CPU ms, lower is better)</text>']
for i,(l,v) in enumerate(local):
 y=103+i*39
 svg.extend([f'<text x="28" y="{y+15}" font-size="13">{l}</text>',f'<rect x="240" y="{y}" width="{4.5*v}" height="23" rx="4" fill="#{"69c9a6" if i==2 else "748bb8"}"/>',f'<text x="{248+4.5*v}" y="{y+15}" font-size="13">{v:.3f}ms</text>'])
svg+=['<path d="M28 226 H922" stroke="#344357"/>','<text x="28" y="250" font-size="15" font-weight="600">Actual ABBA full velocity (normalized median)</text>']
for i,(l,k) in enumerate([("Cold wall","cold_s"),("Warm wall","warm_median_s"),("Warm CPU","warm_cpu_median_s")]):
 x,y=m(a,k),m(b,k);v=266+i*40
 svg.extend([f'<text x="28" y="{v+14}" font-size="13">{l}</text>',f'<rect x="240" y="{v}" width="300" height="12" rx="3" fill="#748bb8"/>',f'<rect x="240" y="{v+14}" width="{300*y/x}" height="12" rx="3" fill="#69c9a6"/>',f'<text x="620" y="{v+16}" font-size="13">{x:.3f}s → {y:.3f}s</text>'])
svg+=['<text x="28" y="402" font-size="12" fill="#a9bdce">Blue=initialized baseline, green=write-first. Full output hashes equal in every trial.</text>','</g></svg>']
(r/"allocator-overview.svg").write_text("\n".join(svg))
