#!/usr/bin/env python3
"""Report staged, full 30.00s free-generation results; abort if parity, fixture or build differs."""
from pathlib import Path
import argparse,json,statistics as st
p=argparse.ArgumentParser();p.add_argument('dir',type=Path);a=p.parse_args();d=a.dir
cases=[('baseline-fresh','GGML DiT + 128/16'),('strict-e2e-a','前候補 A'),('strict-e2e-b','前候補 B'),('final-30s-c','最終候補 C'),('final-30s-anchor','前候補 再測定'),('final-30s-d','最終候補 D')]
rs=[]
for key,label in cases:
 x=json.loads((d/(key+'.json')).read_text());q=x['quality_vs_original_ggml']; c=x['condition']
 assert q['plan_identical'] and q['latent_bit_exact'] and q['tokens_original']==q['tokens_generated']==q['tokens_equal_same_pos']==750
 assert c['lm']=='GGML Q5_K_M' and c['workers']==8 and c['dit_evaluations']==16
 assert x['technical_pcm_checks']['frames']==1440000
 if key!='baseline-fresh': assert x['same_tile_float_pcm']['bitwise_identical'] and x['same_tile_float_pcm']['bytes']==11520000
 rs.append(x)
assert len(set(r['condition']['request_sha256'] for r in rs))==1
for k in ('synth_binary_sha256','vae_binary_sha256','kernel_env'):
 assert rs[-1]['condition'][k]==rs[-3]['condition'][k] and rs[-2]['condition'][k]==rs[1]['condition'][k]
def sec(x):return f"{x:.2f}"
def g(x): return f"{x/1048576:.3f}"
def ratio(a,b):return f"{a/b:.3f}×"
rows=['# 30秒の統合推論: 詳細版','',
'同じテキストから自由サンプリングし、要求30.00秒・実出力30.00秒を全試行で確認。元GGMLとPlan、750個すべての音響コード、96,000個のfloat32 latentが一致。383/16間はステレオ波形の全11,520,000バイトが一致。元の128/16との既知のタイル境界差（PCM16最大7 LSB、SNR 95.48 dB）は引き続き区別する。','',
'|実行|全体 wall秒|全体 CPU秒|Plan|Music|DiT|VAE＋形式変換|残り|peak RSS GiB|steal|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
stages=['Plan','Music','DiT','VAE (process + format)','Process / load / other']
for (k,label),r in zip(cases,rs):
 e=r['e2e']; v=[label,sec(e['wall_s']),sec(e['cpu_s'])]+[sec(r['stage'][s]['wall_s']) for s in stages]+[g(e['peak_child_rss_kib']),f"{e['guest_steal_pct']:.2f}%"];rows+=['|'+'|'.join(v)+'|']
rows+=['','C→同日旧候補再測定→Dの順に1要求ずつ、計測ロックを毎回解放。C/Dはいずれも同じバイナリ・設定。下はC/D二回の平均を分母とする比較。1回の旧構成値に対する記述統計で、安定した改善率の保証ではない。','',
'|比較の範囲|旧GGML+128/16からのwall比|同日旧候補からのwall比|同日旧候補からのCPU秒比|','|---|---:|---:|---:|']
for nm in ['全体']+stages:
 def get(r,key): return r['e2e'][key] if nm=='全体' else r['stage'][nm][key]
 cw=st.mean(get(rs[i],'wall_s') for i in (-3,-1)); cc=st.mean(get(rs[i],'cpu_s') for i in (-3,-1))
 rows+=['|%s|%s|%s|%s|'%(nm,ratio(get(rs[0],'wall_s'),cw),ratio(get(rs[-2],'wall_s'),cw),ratio(get(rs[-2],'cpu_s'),cc))]
rows+=['','比較の読み方： LMは固定している。Plan/Musicまで変動した分をVAE/DiTカーネルの直接の改善とみなさない。CPU秒はスレッド総和（同期・spin・OS処理等を含む）。stealはVM全体のカウンタ差分であって、自プロセスが奪われた時間の直接計測ではない。','',
'## どの処理のメモリが減ったか','',
'Linux wait4が返した当該子プロセス系統のpeak RSS（子孫の同時RSS合計ではない）。全体の最大が変わらなくても、VAE系統のピーク・ページフォールトは下がり得る。旧A/Bには独立カウンタがないので復元しない。','',
'|試行|synth peak GiB|VAE系統 peak GiB|VAE minor fault|VAE major fault|VAE user CPU秒|VAE system CPU秒|','|---|---:|---:|---:|---:|---:|---:|']
for (_,label),r in zip(cases[-3:],rs[-3:]):
 s,v=r['synthesis_process'],r['vae_process'];rows+=['|%s|%s|%s|%s|%s|%s|%s|'%(label,g(s['peak_process_tree_rss_kib']),g(v['peak_process_tree_rss_kib']),v['minor_faults'],v['major_faults'],sec(v['user_cpu_s']),sec(v['system_cpu_s']))]
vold=rs[-2]['vae_process']; vv=[rs[-3]['vae_process'],rs[-1]['vae_process']]
vmean=lambda k:st.mean(v[k] for v in vv)
rows+=['','VAE+形式変換の旧anchor→C/D平均：minor faultは {:,} → {:,.0f} ({:.1f}分の1)、system CPUは {:.2f} → {:.2f}秒、ピークは {:.3f} → {:.3f}GiB。faultは普通のメモリ初回接触なども含み、ディスク読み込み回数ではない。arena・pack・分割方法・THP助言を同時に変えたため、差をTHP単独の効果とはしない。'.format(vold['minor_faults'],vmean('minor_faults'),vold['minor_faults']/vmean('minor_faults'),vold['system_cpu_s'],vmean('system_cpu_s'),vold['peak_process_tree_rss_kib']/1048576,vmean('peak_process_tree_rss_kib')/1048576)]
rows+=['','[Cの全数値](final-30s-c.json) · [同日旧候補](final-30s-anchor.json) · [Dの全数値](final-30s-d.json) · [LMの別実験（29.08秒相当）](lm-only-results.md)','']
(d/'final-results.md').write_text('\n'.join(rows))
# Per-case wall event durations. E2E total is the independently measured envelope.
parts=[('Plan','#7b62b0'),('Music','#365f95'),('DiT','#1596a2'),('VAE (process + format)','#d2933d'),('Process / load / other','#b3bdc8')]
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 496" role="img" aria-label="Six equal-work 30-second end-to-end runs, stacked by stage">','<rect width="1080" height="496" fill="#f5f7fb"/>','<g font-family="system-ui,sans-serif" fill="#142a47"><text x="26" y="37" font-size="24" font-weight="700">30.00 s: same plan, acoustic codes and latent</text><text x="26" y="65" font-size="15">Measured text-to-WAV wall time. Each bar is one full run; all matched 383/16 decoders emitted the same float PCM.</text>']
scale=730/max(r['e2e']['wall_s'] for r in rs)
names=['GGML DiT · 128/16','Native v1 · A','Native v1 · B','Final · C','Native v1 · fresh','Final · D']
for i,(label,r) in enumerate(zip(names,rs)):
 y=98+46*i;x=172;svg.append(f'<text x="26" y="{y+18}" font-size="15">{label}</text>')
 for k,color in parts:
  wid=r['stage'][k]['wall_s']*scale;svg.append(f'<rect x="{x:.2f}" y="{y}" width="{wid:.2f}" height="23" fill="{color}"/>');x+=wid
 svg.append(f'<text x="{x+9:.1f}" y="{y+18}" font-size="14">{r["e2e"]["wall_s"]:.1f} s</text>')
x=28
for (k,c),label,w in zip(parts,['Plan','Acoustic LM','DiT','VAE + output','Load / misc'],[98,157,91,165,150]):
 svg.append(f'<rect x="{x}" y="391" width="14" height="14" fill="{c}"/><text x="{x+22}" y="403" font-size="14">{label}</text>');x+=w
svg+=['<text x="27" y="444" font-size="14">Single-request CPU inference · 8 workers · 15 steps, AB3 16 evaluations · identical seeds and original text.</text>','<text x="27" y="468" font-size="14">Host scheduling varies. See the table for CPU seconds, guest steal and per-process memory. LM unchanged.</text></g></svg>']
(d/'final-e2e.svg').write_text('\n'.join(svg))
with (d/'final-results.md').open('a') as f:f.write('\n![Six full 30-second timings](final-e2e.svg)\n')
