#!/usr/bin/env python3
"""Allowlist numeric per-step timing columns; no logits/token IDs."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parent/'results'
out=base/'timings';out.mkdir(exist_ok=True)
for f in sorted(list(base.glob('*.f32.csv'))+list(base.glob('*.steps.csv'))):
    label=f.name.removesuffix('.f32.csv').removesuffix('.steps.csv')
    rows=list(csv.DictReader(f.open()))
    if not rows:continue
    required={'offset','width','forward_seconds'}
    allowed=required|{'forward_cpu_seconds'}
    if not required.issubset(rows[0])or not set(rows[0]).issubset(allowed):raise SystemExit(f'unexpected columns {f}')
    for r in rows:
        for k,v in r.items():float(v)
    # Contains only positional offset, evaluation width, seconds, CPU seconds.
    (out/(label+'.steps.csv')).write_text(f.read_text())
print('numeric timing files',len(list(out.glob('*.steps.csv'))))
