#!/usr/bin/env python3
"""Sanitize four real free-sampling stage trials: only counts, timings, booleans and resource metrics leave the VM."""
from pathlib import Path
import argparse, json, statistics as st, re
p=argparse.ArgumentParser()
p.add_argument('private_logdir', type=Path);p.add_argument('outdir',type=Path)
a=p.parse_args(); out=a.outdir
d={'checkpoints':'matching Q5_K_M quantized GGUF and native index; native reference differs vs GGML','order':['off','on','on','off'],'duration_requested_s':30,'stage_only':True,'teacher_forcing':False,'reference_after_generation':True,'runs':[]}
for i,mode in enumerate(d['order'],1):
 base=a.private_logdir/f'lm-only-{i}-{mode}'
 mon=json.loads(base.with_suffix('.json').read_text()); log=base.with_suffix('.log').read_text()
 assert mon['exit_code']==0
 proof=re.search(r'\[Actual LM\] sampled_codes=(\d+) reference_codes=(\d+) exact_plan=(\d) exact_codes=(\d)',log)
 assert proof and tuple(map(int,proof.groups()))==(727,727,1,1)
 safe={'trial':i,'mode':mode,'sampled_code_count':727,'exact_plan':True,'exact_all_codes':True,'wall_s':mon['wall_s'],'cpu_s':mon['child_user_cpu_s']+mon['child_system_cpu_s'],'rss_gib':mon['peak_child_rss_kib']/1048576,'vm_steal_pct':mon['guest_cpu']['cpu']['steal_pct'],'stages':{}}
 for n in ('Plan','Music'):
  stages=re.findall(r'\[E2E stage\] '+n+r' wall_s=([\d.]+) cpu_s=([\d.]+)',log)
  guest=re.findall(r'\[E2E guest\] '+n+r' total_ticks=(\d+) steal_ticks=(\d+)',log)
  detail=re.findall(r'\[E2E LM detail\] '+n+r' prefill_wall=([\d.]+) prefill_cpu=([\d.]+) eval_wall=([\d.]+) eval_cpu=([\d.]+) draw_wall=([\d.]+) draw_cpu=([\d.]+)',log)
  work=re.findall(r'\[LM\] '+n+r': \d+ tokens over \d+ songs, (\d+) steps,',log)
  assert len(stages)==len(guest)==len(detail)==len(work)>0
  b={k:sum(map(float,v)) for k,v in zip(['wall_s','cpu_s'],zip(*stages))}
  b.update({k:sum(map(float,v)) for k,v in zip(['prefill_wall','prefill_cpu','eval_wall','eval_cpu','draw_wall','draw_cpu'],zip(*detail))})
  b.update(steal_pct=100*sum(int(x[1]) for x in guest)/sum(int(x[0]) for x in guest),calls=len(stages),sample_steps_per_call=list(map(int,work)))
  safe['stages'][n]=b
 d['runs'].append(safe)
assert all(r['stages']['Music']['sample_steps_per_call']==d['runs'][0]['stages']['Music']['sample_steps_per_call'] for r in d['runs'])
d['notes']='Elapsed process includes command setup, request/model index checks, tokenizer/model loading, sampling, model release and equality check; no DiT or VAE. CPU is scheduled user+system, guest steal from /proc/stat is aggregate, not a per-CPU hardware counter.'
(out/'lm-only-abba.json').write_text(json.dumps(d,indent=2)+'\n')
rows=['# Native LM: real generation ABBA','',
'同じテキストとseed=42を入れ、毎回Planから書き直して音響コードを生成する。コードも計画も入力しない。前回の参照結果を開くのは生成終了後。4回とも参照nativeとPlanおよび全727コードが一致した。30秒の要求に対し29.08秒分で自発終了。DiT、VAE、音声出力を省いた**LM限定の実生成**で、teacher-forced replayや30秒E2Eではない。', '',
'|順|interleaved|Plan wall|Music wall|Music CPU秒|Music steal|LM全処理 wall|LM全処理 CPU秒|','|---:|---|---:|---:|---:|---:|---:|---:|']
for r in d['runs']:
 b=r['stages']['Music']; rows+=['|%d|%s|%.2f|%.2f|%.2f|%.2f%%|%.2f|%.2f|'%(r['trial'],r['mode'].upper(),r['stages']['Plan']['wall_s'],b['wall_s'],b['cpu_s'],b['steal_pct'],r['wall_s'],r['cpu_s'])]
rows+=['','OFF 2回平均 / ON 2回平均（1より大きければONが速い）：','','|範囲|wall比|CPU秒比|','|---|---:|---:|']
for n in ('Plan','Music','Music forward only','whole LM process'):
 def mean(m,key):
  vs=[]
  for z in d['runs']:
   if z['mode']!=m: continue
   if n=='whole LM process': v=z[key]
   elif n=='Music forward only': v=z['stages']['Music'][{'wall_s':'eval_wall','cpu_s':'eval_cpu'}[key]]
   else:v=z['stages'][n][key]
   vs.append(v)
  return st.mean(vs)
 rows += ['|%s|%.3f×|%.3f×|'%(n,mean('off','wall_s')/mean('on','wall_s'),mean('off','cpu_s')/mean('on','cpu_s'))]
rows+=['','OFF/ON/ON/OFFの順に別プロセスを起動し、各実行ごとに共有ロックを解放。他の実験やホストの負荷は間に変化し得る。各2回の記述統計で、比をハードウェア限界や一般的保証とは解釈しない。nativeとGGMLの数値差は別問題。[同じネイティブON/OFFの実E2E](native-results.md)と[全測定の数値](lm-only-abba.json)。','']
(out/'lm-only-results.md').write_text('\n'.join(rows))
# Per-trial samples (never a single bar labelled as an E2E speedup).
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 382" role="img" aria-label="Actual free-sampling LM ABBA: wall time and CPU per acoustic code for four equal-output runs">','<rect width="1000" height="382" fill="#f4f6fa"/>','<g fill="#102745" font-family="system-ui,sans-serif"><text x="28" y="39" font-size="24" font-weight="700">Native LM · four equal-output free generations</text><text x="28" y="64" font-size="14">727 sampled codes per run; native reference matched. Text → plan → codes; no DiT, VAE or teacher forcing.</text>']
es=[x['stages']['Music'] for x in d['runs']]; cmax=max(x['cpu_s']/727*1000 for x in es)
for idx,(xx,title,key) in enumerate(((150,'Music stage: wall seconds','wall_s'),(585,'Process CPU ms per acoustic code','cpu_s'))):
 vals=[x[key] if idx==0 else x[key]/727*1000 for x in es]; top=max(vals)*1.06
 svg.append(f'<text x="{xx}" y="104" font-size="16" font-weight="650">{title}</text>')
 for j,(r,v) in enumerate(zip(d['runs'],vals)):
  y=126+j*47; wid=280*v/top; color='#007c86' if r['mode']=='on' else '#7c91a9'
  if idx==0: svg.append(f'<text x="30" y="{y+15}" font-size="14">Run {j+1} · {r["mode"].upper()}</text>')
  svg.append(f'<rect x="{xx}" y="{y}" width="{wid:.2f}" height="22" rx="3" fill="{color}"/><text x="{xx+wid+8:.2f}" y="{y+16}" font-size="13">{v:.1f}</text>')
svg.append('<text x="28" y="340" font-size="14">Off / On / On / Off; one separate process and benchmark lock per run. CPU time includes runtime/synchronization.</text><text x="28" y="361" font-size="14">VM steal and other stages vary across runs. Four observations are not a hardware ceiling or a guaranteed speedup.</text></g></svg>')
(out/'lm-only-abba.svg').write_text('\n'.join(svg))
with (out/'lm-only-results.md').open('a') as f:f.write('\n![Actual LM measured ABBA](lm-only-abba.svg)\n')
