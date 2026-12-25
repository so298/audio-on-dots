"""Combine only same-length, same-token, same-latent 29.08s native runs. No cross-track ratios."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('dir',type=Path);d=p.parse_args().dir
rd=lambda n:json.loads((d/(n+'.json')).read_text())
f=rd('native-f4-29s');a=rd('native-on-e2e');o=rd('native-off-e2e')
q=f['same_native_f4_quality'];assert q['plan_exact'] and q['codes_all_equal'] and q['latent_bit_exact'] and q['current_codes']==q['reference_codes']==727 and q['latent_f32_elements']==93056
assert f['condition']['synth_binary_sha256']==a['condition']['synth_binary_sha256'] and f['condition']['lm']==a['condition']['lm']
for prefix in ('LM_','DIT_'):
 def flags(x):return {k:v for k,v in x['condition']['kernel_env'].items() if k.startswith(prefix)}
 assert flags(f)==flags(a)
assert f['output_duration']['actual_s']==29.08
r=['# 実験：native LM＋旧DiT＋近似F4の全工程','',
'**30秒を要求したが、元のnative版と同じ727コード（29.08秒）で自然終了した。** 750コードに延ばしていない。このページ内の3本は同じnativeのPlan・音響コード・latent。別の音を生成したGGML LMの30.00秒との速度倍率は計算しない。', '',
'|構成|出力秒|全体 wall|全体 CPU秒|Plan wall|Music wall|DiT wall|VAE+形式 wall|steal|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,x in [('native stream OFF・既存厳密VAE',o),('native stream ON・既存厳密VAE',a),('native stream ON・F4',f)]:
 e=x['e2e'];s=x['stage'];r+=['|%s|%.2f|%.2f|%.2f|%.2f|%.2f|%.2f|%.2f|%.2f%%|'%(name,29.08,e['wall_s'],e['cpu_s'],s['Plan']['wall_s'],s['Music']['wall_s'],s['DiT']['wall_s'],s['VAE (process + format)']['wall_s'],e['guest_steal_pct'])]
r+=['','前2本は以前の測定で、全体の単発比をカーネル固有の改善率にしない。厳密ONと今回のF4は同じnative LM実装・同じ静的スケジュール、同じ旧DiTコードと設定を用いた。差を許すのはデコードのみで、比較対象の波形を0–1サンプルずらす等の調整はしていない。', '',
'**受理した一致と不一致**','',
'- 計画、全727 acoustic codes、93,056個のlatent floatは以前のnativeと完全一致。float PCMは以前の厳密nativeと{}。'.format('一致' if q['float_bit_exact_vs_native_strict'] else '**非一致**'),
'- PCM16は{:,}中{:,}サンプル（{:.4f}%）が異なり、最大{} LSB、SNR {:.3f} dB（同じ727コードの厳密native基準）。'.format(q['pcm16_compared_samples'],q['pcm16_differing_samples'],q['pcm16_differing_samples']/q['pcm16_compared_samples']*100,q['pcm16_max_abs_lsb'],q['pcm16_snr_db']),
'- F4のVAE系統peak {:.3f} GiB。これはLMを含む全体peak {:.3f} GiBとは別。'.format(f['vae_process']['peak_process_tree_rss_kib']/1048576,f['e2e']['peak_child_rss_kib']/1048576),'',
'[この29.08秒の全数値](native-f4-29s.json) · [元のnativeペア](native-results.md) · [別のGGML 30秒トラックに対するF4測定](f4-application-results.md)。','']
(d/'native-f4-results.md').write_text('\n'.join(r))
