#!/usr/bin/env python3
"""Same DiT as the fresh old anchor, same VAE as final C/D: verify each independently."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('dd',type=Path);dd=p.parse_args().dd
read=lambda n:json.loads((dd/(n+'.json')).read_text())
h=read('hybrid-30s');a=read('final-30s-anchor');c=read('final-30s-c');d=read('final-30s-d')
def flags(q,p):return {k:v for k,v in q['condition']['kernel_env'].items() if k.startswith(p)}
assert h['condition']['synth_binary_sha256']==a['condition']['synth_binary_sha256'] and flags(h,'DIT_')==flags(a,'DIT_')
assert h['condition']['vae_binary_sha256']==c['condition']['vae_binary_sha256']==d['condition']['vae_binary_sha256'] and flags(h,'NATIVE_')==flags(c,'NATIVE_')==flags(d,'NATIVE_')
assert len({r['condition']['request_sha256'] for r in [a,c,d,h]})==1
for r in [a,h]:
 q=r['quality_vs_original_ggml'];assert q['plan_identical'] and q['latent_bit_exact'] and q['tokens_equal_same_pos']==q['tokens_generated']==750 and r['same_tile_float_pcm']['bitwise_identical']
 assert r['technical_pcm_checks']['frames']==1440000
tab=['# 実用構成の確認：DiTを前版に固定＋新VAE','',
'比較する両側のsynthバイナリとDiTカーネル設定は同一（数値JSONに指紋）。異なるのはVAEバイナリとVAE設定で、前版4帯から新しい二次元分割＋arenaへ。全テキスト→30.00秒WAVを各1本。両側とも元のPlan・750コード・96,000個のlatentを再現し、同383/16のfloat PCMも全バイト一致。', '',
'|範囲|旧anchor wall|hybrid wall|wall比（旧/新）|旧 CPU秒|新 CPU秒|','|---|---:|---:|---:|---:|---:|']
for n in ['全体','Plan','Music','DiT','VAE (process + format)','Process / load / other']:
 aa=a['e2e'] if n=='全体' else a['stage'][n]; hh=h['e2e'] if n=='全体' else h['stage'][n]
 tab+=['|%s|%.2f|%.2f|%.3f×|%.2f|%.2f|'%(n,aa['wall_s'],hh['wall_s'],aa['wall_s']/hh['wall_s'],aa['cpu_s'],hh['cpu_s'])]
tab+=['','|試行|全体guest steal|全体peak GiB|VAE peak GiB|VAE minor faults|VAE system CPU秒|','|---|---:|---:|---:|---:|---:|']
for lbl,r in [('旧anchor',a),('hybrid',h)]:
 v=r['vae_process'];e=r['e2e'];tab+=['|%s|%.2f%%|%.3f|%.3f|%s|%.2f|'%(lbl,e['guest_steal_pct'],e['peak_child_rss_kib']/1048576,v['peak_process_tree_rss_kib']/1048576,v['minor_faults'],v['system_cpu_s'])]
tab+=['','変えなかったLM/DiTのwallもVM負荷で動くので、全体の単発比をVAE改良の効果と断定しない。375KBのlatentが同じだけではなく、最終float PCMまで比較した。VAE出力の精度とメモリ削減を重視し、DiTの新しい分岐を採用する理由がない場合の再現構成。','',
'再現時は以前のall-on DiTソースと原GGML LMのアプリを使用し、公開スクリプトに `--verified-dit-v1 --verified-arena1280 --chunk 383 --head direct --trim off` と同タイル参照を指定。[実測JSON](hybrid-30s.json) · [C/anchor/Dの比較](final-results.md)。','']
(dd/'hybrid-results.md').write_text('\n'.join(tab))
