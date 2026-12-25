#!/usr/bin/env python3
"""Separate actual native LM on/off comparison; never pool it with the strict GGML 30s result.
python native-report.py off.json on.json parity.json out.md out.svg
"""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
paths=list(map(Path,sys.argv[1:6]));off,on,par=[json.loads(p.read_text()) for p in paths[:3]]
assert on['condition']['kernel_env'].get('LM_STREAM')=='1' and 'LM_STREAM' not in off['condition']['kernel_env']
assert off['condition']['synth_binary_sha256']==on['condition']['synth_binary_sha256']
assert off['condition']['vae_binary_sha256']==on['condition']['vae_binary_sha256']
ok=par['plan_exact'] and par['codes_a']==par['codes_b']==par['codes_equal_pos'] and par['latent_exact'] and par['float_pcm_exact'] and par['final_wav_exact']
qs=[off,on];keys=['Plan','Music','DiT','VAE (process + format)','Process / load / other'];labels=['Plan','Music codes','DiT','VAE→PCM','Other']
s=['# 実験: native LMの実生成でinterleaved Q5/Q6を比較','']
for m in qs:
 q=m['output_duration'];assert not q['returned_full_requested_duration']
s+=['同じテキスト・LM/DiT seed=42で**30秒を要求したが、どちらも自ら早く終了した。** 音響コードはそれぞれ '+str(off['output_duration']['generated_codes'])+' / '+str(on['output_duration']['generated_codes'])+' 個、出力は '+str(off['output_duration']['actual_s'])+' / '+str(on['output_duration']['actual_s'])+' 秒。延長・補完・リプレイはしていない。元GGML LMで得られた30.00秒曲とは別物。','']
s+=['同じnative LMのON/OFFでは'+('plan、全コード、latent、浮動小数ステレオPCM、最終WAVまで全バイト一致。' if ok else '出力が異なったため、同じ出力の高速化とは扱えない。')+'[出力一致検査](native-pair-parity.json)では重み・音声・コード自体を保存せず件数と真偽値だけを掲載。','']
s+=['|条件|出力長|総wall秒|CPU秒|平均CPU相当|peak GiB|guest steal|','|---|---:|---:|---:|---:|---:|---:|']
for n,q in zip(('stream OFF','stream ON'),qs):
 e=q['e2e'];s.append(f'|{n}|{q["output_duration"]["actual_s"]:.2f}s|{e["wall_s"]:.3f}|{e["cpu_s"]:.2f}|{e["cpu_equivalents"]:.2f}|{e["peak_child_rss_kib"]/1048576:.3f}|{e["guest_steal_pct"]:.2f}%|')
s+=['','|段階|OFF wall|ON wall|OFF / ON|OFF CPU s|ON CPU s|OFF/ON guest steal|','|---|---:|---:|---:|---:|---:|---:|']
for k in keys:
 a,b=[q['stage'][k] for q in qs]
 s.append(f'|{k}|{a["wall_s"]:.3f}|{b["wall_s"]:.3f}|{a["wall_s"]/b["wall_s"]:.3f}×|{a["cpu_s"]:.2f}|{b["cpu_s"]:.2f}|{a.get("guest_steal_pct",0):.2f}% / {b.get("guest_steal_pct",0):.2f}%|')
s+=['','|音響LM|Prefill wall|逐次forward wall|draw wall|forward-only tok/s|論理GB/s|','|---|---:|---:|---:|---:|---:|']
for n,q in zip(('OFF','ON'),qs):
 l=q['lm_detail_s']['Music'];d=q['derived_from_shape_not_hardware_counters']
 s.append(f'|{n}|{l["prefill_wall"]:.3f}|{l["eval_wall"]:.3f}|{l["draw_wall"]:.3f}|{d["lm_acoustic_forward_only_tok_s"]:.2f}|{d["lm_acoustic_forward_only_logical_weight_GB_s"]:.2f}|')
s+=['','論理GB/sは1 tokenの論理重み1.342 GBを用いた換算で、DRAM実測ではない。変更したのはLMの重みレイアウトと対応カーネルだけ。同一出力にもかかわらずDiTやVAEの時間も変動するので、全体wall比をLM単独の改善率にしない。',
    '','初回ONはWAVまで生成後、従来の厳密な750コードチェックに拒否された。初回の外側時間は検証込みのため、上の正規のON/OFF時間に混ぜない。[初回の記録](diagnostic-native-early-stop.json)。',
    '','![Native matched work](native-pair.svg)']
paths[3].write_text('\n'.join(s)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','svg.hashsalt':'native-e2e-matched','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False})
fig,axes=plt.subplots(1,2,figsize=(10,4.4));fig.subplots_adjust(top=.74,left=.12,right=.96,bottom=.2,wspace=.28)
colors=['#5676A3','#157A78']
for ax,metric,title in zip(axes,['wall_s','cpu_s'],['Elapsed seconds','Scheduled CPU seconds']):
 ymax=0
 for j,q in enumerate(qs):
  vals=[q['stage'][k][metric] for k in keys];ymax=max(ymax,max(vals))
  ax.barh([i+(-.17 if j==0 else .17) for i in range(len(keys))],vals,height=.30,color=colors[j],label='Stream '+('OFF' if j==0 else 'ON'))
 ax.set_yticks(range(len(keys)),labels);ax.invert_yaxis();ax.set_axisbelow(True);ax.grid(axis='x',alpha=.22);ax.tick_params(axis='y',length=0);ax.set_xlabel(title)
axes[0].legend(frameon=False,ncols=2,loc='lower left',bbox_to_anchor=(0,1.0));fig.suptitle('Native LM only | Same freely generated output, stream OFF vs ON',x=.025,y=.97,ha='left',fontsize=15,fontweight='bold')
fig.text(.025,.885,f'30 s requested; actual output {on["output_duration"]["actual_s"]:.2f} s. Same 8 workers, seed and executable. No replay, padding or added samples.',color='#405874')
fig.text(.025,.035,'Timing of unchanged DiT/VAE is also variable on this shared machine. Each complete condition is measured once here.',size=9,color='#405874')
fig.savefig(paths[4],format='svg',metadata={'Date':None})
