#!/usr/bin/env python3
"""Numerical summaries of exact model replay; never publish logits/fixtures."""
import csv,json,re,statistics as st
from pathlib import Path
import sys
# The standalone GGUF inspect.py is not Python stdlib inspect.
sys.path=[x for x in sys.path if Path(x or ".").resolve()!=Path(__file__).resolve().parent]
import numpy as np
base=Path(__file__).resolve().parent/'results'
result={'stream':[],'stream_parity':[],'stream_experiments':[],'shape_experiments':[],'same_memory_tuning':[],'head_reuse':[],'bandwidth_scan':[],'replay':[],'paired_replay':[],'quant_micro':[],'quant_prefill':[],'kv_attention':[],'spec_audit':[],'comparisons':[]}
def parse(line):
    d={}
    for k,v in re.findall(r'(\w+)=([^\s,]+)',line):
        try:d[k]=float(v[:-1] if v.endswith("s")else v)
        except ValueError:d[k]=v
    return d
def meta(f):
    m=json.loads(f.with_suffix('.json').read_text())
    d={k:m[k]for k in ['wall_s','child_user_cpu_s','child_system_cpu_s','accounted_cpu_equivalents','peak_child_rss_kib','exit_code']}|{'steal_pct':m['guest_cpu']['cpu']['steal_pct'],'affinity':m.get('affinity',[])}
    cp=[m['guest_cpu'].get('cpu'+str(i)) for i in d['affinity']]
    cp=[v for v in cp if v and v.get('total_ticks',0)>0]
    if cp:
        d['assigned_vcpu_steal_pct']=100*sum(v['ticks'][7]for v in cp)/sum(v['total_ticks']for v in cp)
        d['assigned_vcpu_steal_min_pct']=min(v['steal_pct']for v in cp)
        d['assigned_vcpu_steal_max_pct']=max(v['steal_pct']for v in cp)
    return d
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
# Supplemental same-process paired stream comparisons.
for f in sorted(base.glob('stream-*.log')):
    if f==sfile or not f.with_suffix('.json').exists():continue
    rows=[];ps=[];pack={}
    for l in f.read_text().splitlines():
        if l.startswith('unique_matrices='):pack=parse(l)
        elif l.startswith('parity '):ps.append(parse(l))
        elif l.startswith('stream '):rows.append(parse(l))
    if not rows:continue
    x={'label':f.stem,'pack':pack,'parity':ps,'runs':rows,'monitor':meta(f),'paired':[]}
    for T in sorted({int(v['width'])for v in rows}):
        rr=[v for v in rows if int(v['width'])==T];m=list(dict.fromkeys(v['mode']for v in rr))
        if len(m)!=2:continue
        a=[v for v in rr if v['mode']==m[0]];b=[v for v in rr if v['mode']==m[1]]
        aa=st.mean(v['wall_s']for v in a);bb=st.mean(v['wall_s']for v in b)
        ac=st.mean(v['cpu_s']for v in a);bc=st.mean(v['cpu_s']for v in b)
        xx={'width':T,'baseline':m[0],'candidate':m[1],'baseline_wall_s':aa,'candidate_wall_s':bb,'baseline_cpu_s':ac,'candidate_cpu_s':bc,'wall_speedup':aa/bb,'cpu_speedup':ac/bc}
        x['paired'].append(xx)
    result['stream_experiments'].append(x)
# Actual individual weight-shape paired/aligned group tuning.
for f in sorted(base.glob('shape-*.log')):
    if not f.with_suffix('.json').exists():continue
    rows=[];ps=[]
    for l in f.read_text().splitlines():
        if l.startswith('shape_run '):rows.append(parse(l))
        elif l.startswith('shape_parity '):ps.append(parse(l))
    if not rows:continue
    x={'label':f.stem,'runs':rows,'parity':ps,'monitor':meta(f),'measures':[]}
    for shape in sorted({v['shape']for v in rows}):
     for T in sorted({int(v['width'])for v in rows if v['shape']==shape}):
      rr=[v for v in rows if v['shape']==shape and v['width']==T]
      base_rows=[v for v in rr if v['mode']=='legacy']
      if not base_rows:continue
      base_wall=st.mean(v['per_call_wall_s']for v in base_rows);base_cpu=st.mean(v['per_call_cpu_s']for v in base_rows)
      for mode in sorted({v['mode']for v in rr}):
        vv=[v for v in rr if v['mode']==mode];w=st.mean(v['per_call_wall_s']for v in vv);c=st.mean(v['per_call_cpu_s']for v in vv)
        x['measures'].append({'shape':shape,'width':T,'mode':mode,'wall_s':w,'cpu_s':c,'wall_speedup':base_wall/w,'cpu_speedup':base_cpu/c})
    result['shape_experiments'].append(x)
for f in sorted(base.glob('stream-*-tune.log')):
    if not f.with_suffix('.json').exists():continue
    rows=[parse(l)for l in f.read_text().splitlines()if l.startswith('tune_run ')]
    ps=[parse(l)for l in f.read_text().splitlines()if l.startswith('tune_parity ')]
    if not rows:continue
    x={'label':f.stem,'runs':rows,'parity':ps,'monitor':meta(f),'measures':[]}
    for T in sorted({int(v['width'])for v in rows}):
        rr=[v for v in rows if v['width']==T];a=[v for v in rr if v['mode']=='default']
        if not a:continue
        for mode in sorted({v['mode']for v in rr}):
            b=[v for v in rr if v['mode']==mode]
            x['measures'].append({'width':T,'mode':mode,'wall_mean_s':st.mean(v['wall_s']for v in b),'cpu_mean_s':st.mean(v['cpu_s']for v in b),
            'wall_speedup':st.mean(v['wall_s']for v in a)/st.mean(v['wall_s']for v in b),'cpu_speedup':st.mean(v['cpu_s']for v in a)/st.mean(v['cpu_s']for v in b),
            'median_cpu_speedup':st.median(v['cpu_s']for v in a)/st.median(v['cpu_s']for v in b)})
    result['same_memory_tuning'].append(x)
for f in sorted(base.glob('head-reuse-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines()
    x={'label':f.stem,'stages':[parse(l)for l in lines if l.startswith('stage=')],'checks':[parse(l)for l in lines if l.startswith(('head_prefix_exact','music_overlap_max_abs'))],'monitor':meta(f)}
    result['head_reuse'].append(x)
for f in sorted(base.glob('bandwidth-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines()
    x={'label':f.stem,'layout':next((parse(l)for l in lines if l.startswith('stream_layout=')),{}),'steps':[parse(l)for l in lines if l.startswith('step ')],'monitor':meta(f)}
    for mode in ('kernel','scan'):
        rr=[v for v in x['steps']if v['mode']==mode]
        if rr:x[mode+'_physical_GB_s_median']=st.median(v['physical_GB_s']for v in rr)
    result['bandwidth_scan'].append(x)
# Per-token interleaved A/B replay. Timing rows contain no IDs or logits;
# only offsets, timings and numerical mismatch counts.
for f in sorted(base.glob('paired-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines()
    z=next((parse(l)for l in lines if l.startswith('paired_tokens=')),None)
    if not z:continue
    rows=list(csv.DictReader([l for l in lines if l.startswith('offset,')or (l and l[0].isdigit() and ',' in l)]))
    if len(rows)!=int(z.get('rounds',z['paired_tokens'])):raise RuntimeError(f'paired timing length {f}')
    r={'label':f.stem,**z,'monitor':meta(f),'prefill':[parse(l)for l in lines if l.startswith('prefill mode=')]}
    for kind in ['wall','cpu']:
        a=np.array([float(v[f'a_{kind}_s'])for v in rows]);b=np.array([float(v[f'b_{kind}_s'])for v in rows])
        r[kind+'_a_p50_ms']=float(np.median(a)*1000);r[kind+'_b_p50_ms']=float(np.median(b)*1000)
        r[kind+'_a_p95_ms']=float(np.percentile(a,95)*1000);r[kind+'_b_p95_ms']=float(np.percentile(b,95)*1000)
        r[kind+'_ratio_p50']=float(np.median(a/b));r[kind+'_ratio_p10']=float(np.percentile(a/b,10));r[kind+'_ratio_p90']=float(np.percentile(a/b,90))
        for tag in ('A','B'):
            sel=np.array([v['first_mode']==tag for v in rows])
            if np.any(sel):r[kind+'_ratio_p50_'+tag+'_first']=float(np.median((a/b)[sel]))
    if rows and 'a_regions' in rows[0]:
        # Completion-spread diagnostic only. Estimated time spent waiting
        # for last finishing worker, not a hardware stall counter.
        r['projection_profile']={}
        for key in ('regions','tasks','region_wall','work_cpu','idle_est','finish_spread','task_span'):
            a=np.array([float(v['a_'+key])for v in rows]);b=np.array([float(v['b_'+key])for v in rows])
            r['projection_profile'][key]={'a_sum':float(a.sum()),'b_sum':float(b.sum()),'a_p50':float(np.median(a)),'b_p50':float(np.median(b))}
    result['paired_replay'].append(r)
for f in sorted(base.glob('quant-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines()
    rows=[parse(l)for l in lines if l.startswith('quant_run ')]
    if not rows:continue
    r={'label':f.stem,'runs':rows,'monitor':meta(f),'checks':[parse(l)for l in lines if l.startswith('quant_exact_blocks=')],'medians':[]}
    a=[v for v in rows if v['mode']==0];w0=st.median(v['wall_s']for v in a);c0=st.median(v['cpu_s']for v in a)
    for mode in sorted({int(v['mode'])for v in rows}):
        b=[v for v in rows if v['mode']==mode];w=st.median(v['wall_s']for v in b);c=st.median(v['cpu_s']for v in b)
        r['medians'].append({'mode':mode,'wall_s':w,'cpu_s':c,'wall_speedup':w0/w,'cpu_speedup':c0/c})
    result['quant_micro'].append(r)
# Same-model, warm prefills, activation quantizer A/B.
for f in sorted(base.glob('quant-prefill-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines();rows=[parse(l)for l in lines if l.startswith('quant_prefill ')]
    if not rows:continue
    a=[v for v in rows if v['mode']=='A'];b=[v for v in rows if v['mode']=='B'];
    result['quant_prefill'].append({'label':f.stem,'runs':rows,'monitor':meta(f),
       'wall_speedup':st.mean(v['wall_s']for v in a)/st.mean(v['wall_s']for v in b),
       'cpu_speedup':st.mean(v['cpu_s']for v in a)/st.mean(v['cpu_s']for v in b)})
for f in sorted(base.glob('kv-attention*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines();rows=[parse(l)for l in lines if l.startswith('kv_attention_run ')]
    if not rows:continue
    r={'label':f.stem,'checks':[parse(l)for l in lines if l.startswith('kv_attention_exact ')],'runs':rows,'monitor':meta(f),'comparisons':[]}
    for n in sorted({v['context']for v in rows}):
        a=[v for v in rows if v['context']==n and v['mode']=='f32'];b=[v for v in rows if v['context']==n and v['mode']=='f16']
        aw=st.median(v['wall_s']for v in a);bw=st.median(v['wall_s']for v in b);ac=st.median(v['cpu_s']for v in a);bc=st.median(v['cpu_s']for v in b)
        r['comparisons'].append({'context':int(n),'f32_wall_s_p50':aw,'f16_wall_s_p50':bw,'f32_cpu_s_p50':ac,'f16_cpu_s_p50':bc,'wall_speedup':aw/bw,'cpu_speedup':ac/bc})
    result['kv_attention'].append(r)
for f in sorted(base.glob('spec-v1-q8-*.log')):
    if not f.with_suffix('.json').exists():continue
    lines=f.read_text().splitlines();z=next((parse(l)for l in lines if l.startswith('actual_heldout_proposals=')),None)
    if not z:continue
    rows=list(csv.DictReader([l for l in lines if l.startswith('offset,proposed,')or (l and l[0].isdigit() and ',' in l)]))
    if len(rows)<2:continue
    rr=rows[1:];rounds=len(rr)
    stage=['proposal_s','verification_s','sample_s','rollback_s','append_s']
    times=[sum(float(v[k])for k in stage)for v in rr]
    emitted=sum(int(v['emitted'])for v in rr);accepted=sum(int(v['accepted'])for v in rr)
    r={'label':f.stem,**z,'monitor':meta(f),'warm_rounds':rounds,'warm_emitted_equiv':emitted,'warm_accept':accepted,
       'warm_equiv_tok_s':emitted/sum(times),'warm_round_ms_p50':float(np.median(times)*1000),'warm_round_ms_p95':float(np.percentile(times,95)*1000),
       'warm_cpu_ms_per_emitted':1000*sum(float(v['round_cpu_s'])for v in rr)/emitted,
       'zero_proposal_warm_tok_s':emitted/sum(sum(float(v[k])for k in stage[1:])for v in rr),
       'branch_checks':[parse(l)for l in lines if l.startswith('actual_branch_')]}
    for k in stage:r[k+'_warm_ms_mean']=1000*st.mean(float(v[k])for v in rr);r[k+'_warm_ms_p50']=1000*st.median(float(v[k])for v in rr)
    result['spec_audit'].append(r)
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
    timing=p.with_suffix('.steps.csv')
    if not timing.exists():timing=Path(str(p)+'.csv')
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
# Generic same-source variant ABBA trials (e.g. mask5-short, tune-long).
groups={}
for x in result['replay']:
    m=re.fullmatch(r'(.+)-(a1|a2|b1|b2)',x['label'])
    if m and m[1] not in ('short','long'):groups.setdefault(m[1],[]).append(x)
for grp,rr in sorted(groups.items()):
    a=[v for v in rr if v['label'].endswith(('-a1','-a2'))];b=[v for v in rr if v['label'].endswith(('-b1','-b2'))]
    if not a or not b:continue
    z={'label':grp,'legacy_trials':len(a),'stream_trials':len(b),'legacy_tok_s_mean':st.mean(v['throughput']for v in a),'stream_tok_s_mean':st.mean(v['throughput']for v in b)}
    z['wall_speedup']=z['stream_tok_s_mean']/z['legacy_tok_s_mean']
    if all('forward_cpu_per_token_s'in v for v in a+b):
        z['legacy_forward_cpu_per_token_ms']=st.mean(v['forward_cpu_per_token_s']for v in a)*1000;z['stream_forward_cpu_per_token_ms']=st.mean(v['forward_cpu_per_token_s']for v in b)*1000
        z['cpu_speedup']=z['legacy_forward_cpu_per_token_ms']/z['stream_forward_cpu_per_token_ms']
    z['legacy_p50_wall_ms']=1000*st.mean(v['forward_seconds_p50']for v in a);z['stream_p50_wall_ms']=1000*st.mean(v['forward_seconds_p50']for v in b)
    z['legacy_p95_wall_ms']=1000*st.mean(v['forward_seconds_p95']for v in a);z['stream_p95_wall_ms']=1000*st.mean(v['forward_seconds_p95']for v in b)
    z['legacy_p50_cpu_ms']=1000*st.mean(v.get('forward_cpu_seconds_p50',0)for v in a)
    z['stream_p50_cpu_ms']=1000*st.mean(v.get('forward_cpu_seconds_p50',0)for v in b)
    z['legacy_p95_cpu_ms']=1000*st.mean(v.get('forward_cpu_seconds_p95',0)for v in a)
    z['stream_p95_cpu_ms']=1000*st.mean(v.get('forward_cpu_seconds_p95',0)for v in b)
    z['all_exact']=all(v.get('exact_vs_native',False)for v in a+b);result['comparisons'].append(z)
(base/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
keys=['label','width','steps','throughput','forward_only','decode','prefill_s','forward_cpu_per_token_s','forward_per_token_s','steal_pct','assigned_vcpu_steal_pct','peak_child_rss_kib','exact_vs_native','max_abs_vs_native','decode_matvec_s','forward_seconds_p50','forward_seconds_p95']
with (base/'summary.csv').open('w',newline='')as f:
    wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader()
    for x in result['replay']:wr.writerow({k:x.get(k,'')for k in keys})
for x in result['comparisons']:print(x)
