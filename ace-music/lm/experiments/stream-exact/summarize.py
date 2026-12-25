#!/usr/bin/env python3
"""Numerical summaries of exact model replay; never publish logits/fixtures."""
import csv,json,re,statistics as st
from pathlib import Path
import sys
# The standalone GGUF inspect.py is not Python stdlib inspect.
sys.path=[x for x in sys.path if Path(x or ".").resolve()!=Path(__file__).resolve().parent]
import numpy as np
base=Path(__file__).resolve().parent/'results'
result={'stream':[],'stream_parity':[],'replay':[],'comparisons':[]}
def parse(line):
    d={}
    for k,v in re.findall(r'(\w+)=([^\s,]+)',line):
        try:d[k]=float(v[:-1] if v.endswith("s")else v)
        except ValueError:d[k]=v
    return d
def meta(f):
    m=json.loads(f.with_suffix('.json').read_text())
    return {k:m[k]for k in ['wall_s','child_user_cpu_s','child_system_cpu_s','accounted_cpu_equivalents','peak_child_rss_kib','exit_code']}|{'steal_pct':m['guest_cpu']['cpu']['steal_pct']}
sfile=base/'stream-pair.log'
if sfile.exists()and sfile.with_suffix('.json').exists():
    lines=sfile.read_text().splitlines()
    for l in lines:
        if l.startswith('unique_matrices='):result['stream_pack']=parse(l)
        elif l.startswith('parity '):result['stream_parity'].append(parse(l))
        elif l.startswith('stream '):result['stream'].append(parse(l))
    result['stream_monitor']=meta(sfile)
    for T in sorted({int(x['width'])for x in result['stream']}):
        a=[x for x in result['stream']if x['width']==T and x['mode']=='legacy'];b=[x for x in result['stream']if x['width']==T and x['mode']=='interleaved']
        if not a or not b:continue
        x={'label':f'stream-width{T}','legacy_wall_mean':st.mean(v['wall_s']for v in a),'interleaved_wall_mean':st.mean(v['wall_s']for v in b),'legacy_cpu_mean':st.mean(v['cpu_s']for v in a),'interleaved_cpu_mean':st.mean(v['cpu_s']for v in b),'legacy_GB_s_mean':st.mean(v['useful_weight_GB_s']for v in a),'interleaved_GB_s_mean':st.mean(v['useful_weight_GB_s']for v in b)}
        x['wall_speedup']=x['legacy_wall_mean']/x['interleaved_wall_mean'];x['cpu_speedup']=x['legacy_cpu_mean']/x['interleaved_cpu_mean'];result['comparisons'].append(x)
ref=base.parent.parent/'lm-native'/'long-replay'/'native-1.f32'
for f in sorted(base.glob('*.log')):
    if not f.with_suffix('.json').exists():continue
    line=next((v for v in f.read_text().splitlines()if v.startswith('teacher_forced_upper_bound')),None)
    if not line:continue
    x={'label':f.stem}|parse(line)|meta(f)
    # Monitor wall is whole process, decode is timed separately.
    m=re.search(r'prefill=\d+ ([0-9.]+)s',line)
    if m:x['prefill_s']=float(m[1])
    if 'forward_cpu_s'in x:x['forward_cpu_per_token_s']=x['forward_cpu_s']/x['steps']
    x['forward_per_token_s']=x['forward_only']/x['steps']
    p=f.with_suffix('.f32')
    if ref.exists()and p.exists():
        a=np.memmap(ref,dtype=np.float32,mode='r');b=np.memmap(p,dtype=np.float32,mode='r')
        if len(b)>len(a):raise RuntimeError('invalid reference size')
        x['checked_logits']=len(b);x['exact_vs_native']=bool(np.array_equal(a[:len(b)],b));x['max_abs_vs_native']=float(np.max(np.abs(a[:len(b)]-b)))
    timing=Path(str(p)+'.csv')
    if timing.exists():
        rows=list(csv.DictReader(timing.open()))
        for k in ['forward_seconds','forward_cpu_seconds']:
            if rows and k in rows[0]:
                v=np.array([float(r[k])for r in rows]);x[k+'_p50']=float(np.median(v));x[k+'_p95']=float(np.percentile(v,95));x[k+'_p99']=float(np.percentile(v,99))
    result['replay'].append(x)
for span in ['short','long']:
    a=[x for x in result['replay']if x['label'].startswith(span+'-a')];b=[x for x in result['replay']if x['label'].startswith(span+'-b')]
    if a and b:
        x={'label':span+'-sequential','legacy_trials':len(a),'stream_trials':len(b),'legacy_tok_s_mean':st.mean(v['throughput']for v in a),'stream_tok_s_mean':st.mean(v['throughput']for v in b),'legacy_tok_s_range':[min(v['throughput']for v in a),max(v['throughput']for v in a)],'stream_tok_s_range':[min(v['throughput']for v in b),max(v['throughput']for v in b)]}
        x['wall_speedup']=x['stream_tok_s_mean']/x['legacy_tok_s_mean']
        if all('forward_cpu_per_token_s'in v for v in a+b):
            x['legacy_forward_cpu_per_token_ms']=st.mean(v['forward_cpu_per_token_s']for v in a)*1000
            x['stream_forward_cpu_per_token_ms']=st.mean(v['forward_cpu_per_token_s']for v in b)*1000
            x['cpu_speedup']=x['legacy_forward_cpu_per_token_ms']/x['stream_forward_cpu_per_token_ms']
        result['comparisons'].append(x)
(base/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
keys=['label','width','steps','throughput','forward_only','decode','prefill_s','forward_cpu_per_token_s','forward_per_token_s','steal_pct','peak_child_rss_kib','exact_vs_native','max_abs_vs_native','decode_matvec_s','forward_seconds_p50','forward_seconds_p95']
with (base/'summary.csv').open('w',newline='')as f:
    wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader()
    for x in result['replay']:wr.writerow({k:x.get(k,'')for k in keys})
for x in result['comparisons']:print(x)
