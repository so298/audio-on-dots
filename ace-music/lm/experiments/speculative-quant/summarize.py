#!/usr/bin/env python3
"""Aggregate numeric-only CPU/model diagnostic results (not raw logits or tokens)."""
import csv,json,re,statistics as st
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent/'results'
summary={'controls':[],'target_verification':[],'audits':[],'branch_correctness':[]}
stages='proposal_s verification_s sample_s rollback_s append_s'.split()
def clean_meta(f):
    m=json.loads(f.with_suffix('.json').read_text())
    return {'wall_s':m['wall_s'],'child_user_cpu_s':m['child_user_cpu_s'],'child_system_cpu_s':m['child_system_cpu_s'],'cpu_equiv':m['accounted_cpu_equivalents'],'steal_pct':m['guest_cpu']['cpu']['steal_pct'],'peak_rss_kib':m['peak_child_rss_kib'],'exit_code':m['exit_code']}
def vals(line):
    return {k:float(v)for k,v in re.findall(r'(\w+)=([0-9.e+-]+)',line)if re.fullmatch(r'[+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?',v)}
for f in sorted(base.glob('*.log')):
 if not f.with_suffix('.json').exists():continue
 lines=f.read_text().splitlines()
 line=next((l for l in lines if l.startswith('teacher_forced_upper_bound')),None)
 if line:
    x={'label':f.stem};x.update(vals(line));x.update(clean_meta(f));ref=base.parent.parent/'lm-native'/'long-replay'/'native-1.f32';out=f.with_suffix('.f32')
    if ref.exists()and out.exists():
        a=np.memmap(ref,dtype=np.float32,mode='r');b=np.memmap(out,dtype=np.float32,mode='r')
        assert b.size<=a.size
        x['max_logit_abs_vs_previous_native']=float(np.max(np.abs(a[:b.size]-b)))
        x['exact_vs_previous_native']=bool(np.array_equal(a[:b.size],b))
    summary['controls'if f.stem.startswith('control')else 'target_verification'].append(x);continue
 header=next((l for l in lines if l.startswith('offset,proposed,')),None)
 if not header:continue
 rs=list(csv.DictReader([header]+[l for l in lines if re.match(r'^\d+,',l)]))
 if not rs:continue
 if f.stem=='combined-branch-check':
    row={'label':f.stem,'rounds':len(rs),'checked_branches':[vals(l)for l in lines if l.startswith('actual_branch_')]}
    row.update(clean_meta(f));summary['branch_correctness'].append(row);continue
 a={'label':f.stem,'rounds':len(rs),'draft_count':int(rs[0]['proposed']),'proposed':sum(int(r['proposed'])for r in rs),'accepted':sum(int(r['accepted'])for r in rs),'emitted':sum(int(r['emitted'])for r in rs),'first_overlap':st.mean(float(r['prob_overlap_first'])for r in rs),'first_greedy_matches':sum(int(r['greedy_first_match'])for r in rs)}
 a.update(clean_meta(f))
 for l in lines:
    if l.startswith(('draft_quant_bits=','draft_temperature=','mode=','actual_branch_','rejection_law_')):
        v=vals(l)
        if 'accepted'in v:v['checked_branch_accepted']=v.pop('accepted')
        a.update(v)
    if l.startswith('temp_scan '):a.setdefault('temp_scan_results',[]).append(vals(l))
 for name,rows in [('all',rs),('warm',rs[1:])]:
    if not rows:continue
    wall=[sum(float(r[k])for k in stages)for r in rows];out=sum(int(r['emitted'])for r in rows)
    b={'rounds':len(rows),'emitted':out,'accepted':sum(int(r['accepted'])for r in rows),'mean_emitted':out/len(rows),'equiv_tok_s':out/sum(wall),'mean_round_s':st.mean(wall),'median_round_s':st.median(wall),'p95_round_s':float(np.percentile(wall,95))}
    for k in stages+['block_s','trunk_s','head_s','markov_and_draw_s','proposal_cpu_s','verification_cpu_s','append_cpu_s','round_cpu_s','copy_s','fixture_update_s']:
        if k in rows[0]:
            arr=np.array([float(r[k])for r in rows]);b['mean_'+k]=float(np.mean(arr));b['median_'+k]=float(np.median(arr));b['p95_'+k]=float(np.percentile(arr,95))
    b['zero_proposal_ceiling_tok_s']=b['mean_emitted']/(b['mean_round_s']-b['mean_proposal_s'])
    b['zero_proposal_append_ceiling_tok_s']=b['mean_emitted']/(b['mean_round_s']-b['mean_proposal_s']-b['mean_append_s'])
    a[name]=b
 a['accepted_histogram']={str(k):sum(int(r['accepted'])==k for r in rs)for k in range(a['draft_count']+1)}
 summary['audits'].append(a)
controls=[x['throughput'] for x in summary['controls'] if x['label'] in ('control1','control2')]
combined_controls=[x['throughput'] for x in summary['controls'] if x['label'] in ('control3','control4')]
if controls:
    summary['sequential_tok_s_mean']=st.mean(controls);summary['sequential_tok_s_range']=[min(controls),max(controls)]
if combined_controls:
    summary['combined_sequential_tok_s_mean']=st.mean(combined_controls);summary['combined_sequential_tok_s_range']=[min(combined_controls),max(combined_controls)]
bf=[a['warm']['mean_emitted']for a in summary['audits']if a['label'].startswith('k1-bf16')]
for a in summary['audits']:
    chosen=combined_controls if 'combined' in a['label'] and combined_controls else controls
    if not chosen:continue
    seq=st.mean(chosen);a['matched_seq_tok_s_mean']=seq
    for phase in ('all','warm'):
        if phase not in a:continue
        b=a[phase];b['speedup_vs_seq_mean']=b['equiv_tok_s']/seq
        b['break_even_accepted']=seq*b['mean_round_s']-1
        b['proposal_budget_s']=b['mean_emitted']/seq-(b['mean_round_s']-b['mean_proposal_s'])
        if bf and a['draft_count']==1:b['fixed_bf16_acceptance_tok_s']=st.mean(bf)/b['mean_round_s']
(base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
keys=['label','draft_count','proposed','accepted','first_overlap','packed_bytes','draft_pack_s','steal_pct','peak_rss_kib']
warm=['equiv_tok_s','mean_emitted','mean_proposal_s','mean_trunk_s','mean_head_s','mean_markov_and_draw_s','mean_verification_s','mean_append_s','mean_proposal_cpu_s','mean_verification_cpu_s','mean_round_cpu_s','mean_round_s','p95_round_s','zero_proposal_ceiling_tok_s','fixed_bf16_acceptance_tok_s','speedup_vs_seq_mean','break_even_accepted','proposal_budget_s']
with (base/'summary.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=keys+['warm_'+x for x in warm]);w.writeheader()
    for a in summary['audits']:
        x={k:a.get(k,'')for k in keys};x.update({'warm_'+k:a.get('warm',{}).get(k,'')for k in warm});w.writerow(x)
for a in summary['audits']:
    b=a['warm'];print(a['label'],f"accepted={a['accepted']}/{a['proposed']} overlap={a['first_overlap']:.5f} warm={b['equiv_tok_s']:.3f} tok/s proposal={b['mean_proposal_s']*1000:.2f}ms verify={b['mean_verification_s']*1000:.2f}ms append={b['mean_append_s']*1000:.2f}ms steal={a['steal_pct']:.2f}% ceiling={b['zero_proposal_ceiling_tok_s']:.2f}")
