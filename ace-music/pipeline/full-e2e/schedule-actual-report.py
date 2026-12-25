#!/usr/bin/env python3
"""Real-sampler schedule ABBA; copy no text, code IDs, logit, audio or raw logs into reports."""
import argparse, json, re, statistics as st
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('private_dir',type=Path);p.add_argument('out_dir',type=Path);a=p.parse_args()
order=['static','dynamic8','dynamic8','static'];runs=[]
def total(pat,s): return [[float(y) for y in x] for x in re.findall(pat,s)]
for i,mode in enumerate(order,1):
 f=a.private_dir/f'{i}-{mode}'; m=json.loads(f.with_suffix('.json').read_text());s=f.with_suffix('.log').read_text(); assert m['exit_code']==0
 assert re.search(r'\[Actual LM\] sampled_codes=727 reference_codes=727 exact_plan=1 exact_codes=1',s)
 assert '[LM-native] experimental separated CPU bridge; 8 workers' in s
 r={'trial':i,'schedule':mode,'exact_reference_plan':True,'matched_reference_codes':727,'wall_s':m['wall_s'],'cpu_s':m['child_user_cpu_s']+m['child_system_cpu_s'],'guest_steal_pct':m['guest_cpu']['cpu']['steal_pct'],'peak_rss_kib':m['peak_child_rss_kib'],'stages':{}}
 for stage in ['Plan','Music']:
  v=total(r'\[E2E stage\] '+stage+r' wall_s=([\d.]+) cpu_s=([\d.]+)',s)
  g=total(r'\[E2E guest\] '+stage+r' total_ticks=(\d+) steal_ticks=(\d+)',s)
  h=total(r'\[E2E LM detail\] '+stage+r' prefill_wall=([\d.]+) prefill_cpu=([\d.]+) eval_wall=([\d.]+) eval_cpu=([\d.]+) draw_wall=([\d.]+) draw_cpu=([\d.]+)',s)
  assert v and len(g)==len(v)==len(h)
  r['stages'][stage]={'calls':len(v),'wall_s':sum(x[0] for x in v),'cpu_s':sum(x[1] for x in v),'guest_steal_pct':100*sum(x[1] for x in g)/sum(x[0] for x in g),**{k:sum(x[j] for x in h) for j,k in enumerate(['prefill_wall','prefill_cpu','eval_wall','eval_cpu','draw_wall','draw_cpu'])}}
 runs.append(r)
o=a.out_dir
cfg={'scope':'LM-only real free sampling; no DiT, VAE, teacher forcing, PCM or E2E audio generation','target_duration_s':30,'actual_code_duration_s':29.08,'order':order,'threads':8,'cpu_affinity':'VM default; no manual pinning','stream_layout_all_trials':True,'dynamic_arm':['LM_PROJECTION_SCHEDULE=1','OMP_SCHEDULE=dynamic,8'],'static_arm':'both unset, production direct schedule(static)','repeatable_sha256':{'binary':__import__('hashlib').sha256((a.private_dir/'lm-only').read_bytes()).hexdigest()},'runs':runs}
(o/'schedule-actual.json').write_text(json.dumps(cfg,indent=2)+'\n')
rows=['# Native LM: 生成時のOpenMPスケジューリング', '',
'両側ともインターリーブQ5/Q6を使用。計算の割当のみ、既存の静的配分と `dynamic,8` を同じバイナリで比較。入力は同じテキストで、毎回Planと音響コードを新しくサンプルした。終了後に検査し、4回とも参照nativeとPlan・全727コードが完全一致。要求30秒に対して自発終了29.08秒分で、ここではWAVを作らない。','',
'|順|割当|Plan wall秒|Music wall秒|Music CPU秒|Music VM steal|プロセスwall秒|プロセスCPU秒|','|---:|---|---:|---:|---:|---:|---:|---:|']
for r in runs:
 b=r['stages']['Music'];rows+=['|%d|%s|%.2f|%.2f|%.2f|%.2f%%|%.2f|%.2f|'%(r['trial'],r['schedule'],r['stages']['Plan']['wall_s'],b['wall_s'],b['cpu_s'],b['guest_steal_pct'],r['wall_s'],r['cpu_s'])]
rows+=['','旧staticの2回平均 ÷ dynamic,8の2回平均（1超ならdynamicが速い）。試行数2対2、ホストの負荷は完全には制御できない。','','|範囲|wall比|CPU秒比|','|---|---:|---:|']
for nm in ('Plan','Music','Music forward','全体（LMのみ）'):
 def metric(mode,key):
  x=[]
  for r in runs:
   if r['schedule']!=mode:continue
   if nm.startswith('全体'): v=r[key]
   elif nm=='Music forward':v=r['stages']['Music'][dict(wall_s='eval_wall',cpu_s='eval_cpu')[key]]
   else:v=r['stages'][nm][key]
   x.append(v)
  return st.mean(x)
 rows+=['|%s|%.3f×|%.3f×|'%(nm,metric('static','wall_s')/metric('dynamic8','wall_s'),metric('static','cpu_s')/metric('dynamic8','cpu_s'))]
rows+=['','設定はLM段階の専用プロセスでのみ有効化。OpenMPのランタイムスケジュールはプロセス全体に効き得るので、DiT/VAEまで同設定で速くなるとは結論しない。[観測ごとの全数値](schedule-actual.json) · [重みレイアウトの別ABBA](lm-only-results.md)。','']
(o/'schedule-actual-results.md').write_text('\n'.join(rows))
