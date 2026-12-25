#!/usr/bin/env python3
"""Numeric-only Japanese summary; recompute from local run JSONs, not timer estimates."""
from pathlib import Path
from statistics import median
import json,runpy,sys
repo=Path(sys.argv[1]);paths=list(map(Path,sys.argv[2:]));qs=[json.loads(p.read_text()) for p in paths]
assert qs
base=runpy.run_path(str(repo/'ace-music/profiles/e2e_30s.py'))['measurements']()
print('## 30秒・新規生成の実測\n')
print('|方式|E2E wall|LM plan|LM music|DiT|VAE→PCM|その他|CPU秒|平均CPU相当|peak GiB|guest steal|')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for name,q in zip(('元のGGML','GGML LM/DiT + native VAE'),base):
 print('|'+name+'|'+''.join(f'{q[k]:.2f}|' for k in ['total','plan','music','dit','decoder_stage','other'])+'n/a|n/a|'+f'{q["rss_gib"]:.2f}|n/a|')
keys=['Plan','Music','DiT','VAE (process + format)','Process / load / other']
for i,q in enumerate(qs):
 s=q['stage'];e=q['e2e'];c=q['condition'];ident=('native LM (非同等)' if c['lm']!='GGML Q5_K_M' else 'GGML LM')+' / '+('GGML DiT' if c['dit']=='GGML Q5_K_M' else 'native DiT')
 print(f'|試行 {i+1} ({ident}, VAE {c["vae_chunk"]}/{c["vae_overlap"]}; 出力{q.get("output_duration",{}).get("actual_s",30):.2f}秒)|{e["wall_s"]:.2f}|'+''.join(f'{s[k]["wall_s"]:.2f}|' for k in keys)+f'{e["cpu_s"]:.2f}|{e["cpu_equivalents"]:.2f}|{e["peak_child_rss_kib"]/1048576:.3f}|{e["guest_steal_pct"]:.2f}%|')
print('\n各値は個別の実行から計測。過去2条件は各1回で、マシンの割当やstealは揃っていない。')
print('\n|試行|Plan対元版|一致コード|latent max abs|同タイルfloat PCM exact|PCM16 SNR vs 元128/16|最大LSB差|')
print('|---|---|---:|---:|---|---:|---:|')
for i,q in enumerate(qs):
 v=q['quality_vs_original_ggml'];same=q.get('same_tile_float_pcm',{});snr=v['pcm16_snr_db']; n=q['condition']['lm']!='GGML Q5_K_M'
 print(f'|{i+1}|'+('一致' if v['plan_identical'] else '不一致')+f'|{v["tokens_equal_same_pos"]}/{v["tokens_original"]}|'+('n/a (長さ相違)' if v['latent_max_abs'] is None else f'{v["latent_max_abs"]:.6g}')+'|'+('n/a' if not same.get('same_input_as_reference') else '一致' if same.get('bitwise_identical') else '不一致')+'|'+('n/a (入力自体が変化)' if n and not v['latent_bit_exact'] else f'{snr:.2f} dB' if snr is not None else '∞')+('|n/a|' if n and not v['latent_bit_exact'] else f'|{v["pcm16_max_abs_lsb"]}|'))
if any(q.get('lm_detail_s') for q in qs):
 print('\n|試行/LM|Prefill wall|逐次forward wall|draw wall|実サンプルstep数|\n|---|---:|---:|---:|---|')
 for i,q in enumerate(qs):
  for k,v in q.get('lm_detail_s',{}).items():
   print(f'|{i+1} / {k}|{v["prefill_wall"]:.3f}|{v["eval_wall"]:.3f}|{v["draw_wall"]:.3f}|'+', '.join(map(str,q['stage'][k]['sample_steps_per_call']))+'|')
strict=[q for q in qs if q['condition']['lm']=='GGML Q5_K_M' and q['condition']['dit']!='GGML Q5_K_M']
if strict:
 c={json.dumps(q['condition'],sort_keys=True) for q in strict}
 if len(c)==1:
  a=[q['e2e']['wall_s'] for q in strict]
  print(f'\n本線（n={len(a)}）の実壁時計 {min(a):.2f}〜{max(a):.2f} 秒、中央値 {median(a):.2f} 秒。旧native VAE実測288.919秒との比 {base[1]["total"]/median(a):.2f}×（非同時・少数試行）。')

print('\n|試行|S (DiT)|音響forward tok/s|論理重み GB/s|backbone matrix GOP/s|\n|---|---:|---:|---:|---:|')
for i,q in enumerate(qs):
 v=q.get('derived_from_shape_not_hardware_counters');s=q.get('conditions_shape')
 if v and s: print(f'|{i+1}|{s["combined"]}|{v["lm_acoustic_forward_only_tok_s"]:.2f}|{v["lm_acoustic_forward_only_logical_weight_GB_s"]:.2f}|{v["dit_backbone_matrix_nominal_GOP_s"]:.0f}|')
print('\nGBは10⁹ bytes。音響forwardだけの実時間に、1コードあたりのGGUF論理重み1.342 GBを掛けた換算値。DiTは1.373 Gのbackbone射影重み × 2 × S × forward回数 / solve秒。どちらも[形状モデル](../../docs/performance-ceilings.md)による推定で、実DRAM帯域やCPU命令カウンタではない。VAEは帯を分けることでhaloの再計算と端部処理が変わるため、古いタイルのFLOP数を流用しない。')
print('\n|試行/段階|wall秒|プロセスCPU秒|平均CPU相当|ゲストsteal|\n|---|---:|---:|---:|---:|')
for i,q in enumerate(qs):
 for k in keys:
  v=q['stage'][k];g=v.get('guest_steal_pct')
  if g is None and k=='VAE (process + format)':g=q['vae_process']['guest_steal_pct']
  print(f'|{i+1} / {k}|{v["wall_s"]:.3f}|{v["cpu_s"]:.3f}|{v["cpu_s"]/v["wall_s"]:.2f}|'+(f'{g:.2f}%' if g is not None else '未計測')+'|')
print('\nプロセスCPU秒は全スレッドの合算。待機中スレッドのスピンも計上される。stealはゲスト全体の値で、このプロセスに固有ではない。旧計測器で未収集の個別ステージは推定せず「未計測」とした。')

fresh=[q for q in qs if q['condition']['lm']=='GGML Q5_K_M' and q['condition']['dit']=='GGML Q5_K_M']
if fresh and strict:
 ref=fresh[-1];c=ref['e2e']; w=median(q['e2e']['wall_s'] for q in strict); cpu=median(q['e2e']['cpu_s'] for q in strict)
 print('\n### 今回取り直した旧方式との比較')
 print(f'旧方式 {c["wall_s"]:.3f}秒 → 本線中央値 {w:.3f}秒（{c["wall_s"]/w:.3f}×、差 {c["wall_s"]-w:.3f}秒）。CPU秒 {c["cpu_s"]:.2f} → {cpu:.2f}（{100*(1-cpu/c["cpu_s"]):.1f}%減少）。')
 print('\n|対象|fresh旧方式 wall|本線 wall中央値|fresh / 本線|fresh CPU s|本線 CPU s|削減CPU s|\n|---|---:|---:|---:|---:|---:|---:|')
 for k in keys:
  v=ref['stage'][k]['wall_s'];u=median(q['stage'][k]['wall_s'] for q in strict)
  oldcpu=ref['stage'][k]['cpu_s'];newcpu=median(q['stage'][k]['cpu_s'] for q in strict)
  print(f'|{k}|{v:.3f}|{u:.3f}|{v/u:.3f}×|{oldcpu:.2f}|{newcpu:.2f}|{oldcpu-newcpu:+.2f}|')
 targeted=sum(ref['stage'][k]['cpu_s']-median(q['stage'][k]['cpu_s'] for q in strict) for k in ('DiT','VAE (process + format)'))
 if c['cpu_s']>cpu:print(f'\n変更したDiTとVAEで合わせて {targeted:.2f} CPU秒を節約。測定全体の差の約 {100*targeted/(c["cpu_s"]-cpu):.0f}%。これも今回の観測値で、物理コアの固定性能ではない。')
 print('\nA→B→freshの順に共有VMで個別に測定。真に変更した経路はDiTとVAEだけで、同じGGML LMにも時間差がある。上の壁時計比は今回の観測値であり、各カーネルがその倍率を保証するわけではない。')
