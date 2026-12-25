#!/usr/bin/env python3
"""Cross-check actual approximate solver output vs same-app strict hybrid and independently measured F4."""
from pathlib import Path
import argparse,json
p=argparse.ArgumentParser();p.add_argument('dir',type=Path);d=p.parse_args().dir
rd=lambda s:json.loads((d/(s+'.json')).read_text());h=rd('hybrid-30s');f=rd('f4-actual-30s')
def di(q):return {k:v for k,v in q['condition']['kernel_env'].items() if k.startswith('DIT_')}
assert di(h)==di(f) and h['condition']['synth_binary_sha256']==f['condition']['synth_binary_sha256'] and h['condition']['request_sha256']==f['condition']['request_sha256']
for q in (h,f):
 qq=q['quality_vs_original_ggml'];assert qq['plan_identical'] and qq['tokens_equal_same_pos']==750 and qq['latent_bit_exact']
 assert q['technical_pcm_checks']['frames']==1440000 and q['output_duration']['actual_s']==30
p=f['approximate_decoder_vs_strict']; assert not p['float_bit_identical_to_strict_383'] and p['float_bit_identical_to_same_F4_standalone'] and p['pcm16_max_abs_lsb']==1
q=f['quality_vs_original_ggml'];r=['# 近似許容：F(4,3) 2048タイル版を実アプリで生成','',
'30.00秒のフル生成、LMとDiTは直前の厳密hybridと同じバイナリ・設定。元GGMLのPlan、750コード、96,000個のlatentを維持。変更は最後のデコーダだけで、これはビット厳密版の結果ではない。','',
'|処理|strict hybrid wall秒|F4 wall秒|旧/新wall比|strict CPU秒|F4 CPU秒|','|---|---:|---:|---:|---:|---:|']
for n in ['全体','Plan','Music','DiT','VAE (process + format)','Process / load / other']:
 a=h['e2e'] if n=='全体' else h['stage'][n];b=f['e2e'] if n=='全体' else f['stage'][n]
 r+=['|%s|%.2f|%.2f|%.3f×|%.2f|%.2f|'%(n,a['wall_s'],b['wall_s'],a['wall_s']/b['wall_s'],a['cpu_s'],b['cpu_s'])]
r+=['','## 波形がどれだけ変わるか','',
'同じ383/16・同じlatentの厳密版と比較すると、PCM16の{:,}サンプル中{:,}個（{:.4f}%）が変わり、最大{} LSB、SNR {:.3f} dB。比較時に時間ずらし、音量合わせ、再サンプリングはしていない。float波形は厳密版と一致せず、独立した同F4実装の全11,520,000バイトとは一致した。'.format(p['pcm16_compared_samples'],p['pcm16_differing_samples'],100*p['pcm16_differing_samples']/p['pcm16_compared_samples'],p['pcm16_max_abs_lsb'],p['pcm16_snr_db']),
'別条件の元GGML128/16との比較は最大{} LSB、SNR {:.3f} dB。こちらにはもともとの区間分割差もある。主観的に「差が聞こえない」という聴取試験は行っていない。'.format(q['pcm16_max_abs_lsb'],q['pcm16_snr_db']),'',
'|構成|VAE peak GiB|VAE minor faults|VAE sys CPU秒|全体VM steal|','|---|---:|---:|---:|---:|']
for lab,q in [('strict hybrid',h),('F4 approximate',f)]:
 v=q['vae_process'];r+=['|%s|%.3f|%s|%.2f|%.2f%%|'%(lab,v['peak_process_tree_rss_kib']/1048576,v['minor_faults'],v['system_cpu_s'],q['e2e']['guest_steal_pct'])]
r+=['','上表は厳密1回とF4初回の比較。全体wallにはホストの変動が入るため、絶対速度の保証ではない。全サンプルの一致が必要ならstrict hybrid、1 LSBの差を許容してこの比較対象を再現する場合のみF4を選ぶ。[同日厳密hybrid](hybrid-results.md) · [F4実測JSON](f4-actual-30s.json)。','']
(d/'f4-application-results.md').write_text('\n'.join(r))

other=d/'f4-actual-repeat-30s.json'
if other.is_file():
 b=json.loads(other.read_text());qb=b['approximate_decoder_vs_strict']; assert qb==f['approximate_decoder_vs_strict']
 assert b['condition']==f['condition'] and b['quality_vs_original_ggml']==f['quality_vs_original_ggml'] and b['output_duration']==f['output_duration']
 es=['','## 同一F4設定の再測定','','両方のF4実生成が同じ独立F4参照の全float PCMと一致し、差分件数・SNR・元GGMLとの比較も同一だった。','',
 '|試行|全体wall秒|全体CPU秒|VAE wall秒|VAE CPU秒|VAE RSS GiB|VAE sys CPU秒|whole steal|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for lab,q in [('strict hybrid',h),('F4 A',f),('F4 B',b)]:
  e=q['e2e'];v=q['vae_process'];es+=['|%s|%.2f|%.2f|%.2f|%.2f|%.3f|%.2f|%.2f%%|'%(lab,e['wall_s'],e['cpu_s'],v['wall_s'],v['cpu_s'],v['peak_process_tree_rss_kib']/1048576,v['system_cpu_s'],e['guest_steal_pct'])]
 es+=['','厳密hybrid 1回 ÷ F4の2回平均：全工程 {:.3f}× wall / {:.3f}× CPU、デコーダ＋出力 {:.3f}× wall / {:.3f}× CPU。実行回数はまだ少ないので保証値ではない。[F4再測定JSON](f4-actual-repeat-30s.json)。'.format(*[h[scope][field]/((f[scope][field]+b[scope][field])/2) for scope in ['e2e','vae_process'] for field in ['wall_s','cpu_s']]),'']
 with (d/'f4-application-results.md').open('a') as w:w.write('\n'.join(es))
# Visually separate measured wall, decoder memory and numerical quality, not one score.
rr=[('Strict hybrid',h),('Approx. F4 A',f)]
if other.is_file():rr.append(('Approx. F4 B',b))
ys=range(142,142+len(rr)*68,68)
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 452" role="img" aria-label="Exact and approximate 30 second outputs measured separately: elapsed time, decoder time and memory">','<rect width="1120" height="452" fill="#f5f7fb"/>','<g font-family="system-ui,sans-serif" fill="#142a47"><text x="30" y="41" font-size="26" font-weight="700">Identical acoustic codes; different waveform arithmetic</text><text x="30" y="71" font-size="15">Real 30.00 s text-to-WAV generations · same GGML LM + native DiT, 8 CPU workers · no replay or truncation.</text><text x="180" y="112" font-size="16" font-weight="650">Full generation · seconds</text><text x="565" y="112" font-size="16" font-weight="650">Decoder + output · s</text><text x="851" y="112" font-size="16" font-weight="650">Decoder peak · GiB</text>']
for y,(lab,k) in zip(ys,rr):
 svg.append(f'<text x="28" y="{y+18}" font-size="15">{lab}</text>')
 for x,val,top,w in ((180,k['e2e']['wall_s'],max(z['e2e']['wall_s'] for _,z in rr)*1.05,259),(565,k['vae_process']['wall_s'],max(z['vae_process']['wall_s'] for _,z in rr)*1.05,170),(851,k['vae_process']['peak_process_tree_rss_kib']/1048576,3.3,140)):
  sw=w*val/top;c='#286a86' if lab.startswith('Strict') else '#a75d29';svg.append(f'<rect x="{x}" y="{y}" width="{sw:.2f}" height="24" fill="{c}" rx="3"/><text x="{x+sw+7:.2f}" y="{y+18}" font-size="14">{val:.2f}</text>')
svg+=['<text x="29" y="367" font-size="16" font-weight="650">Accuracy boundary</text>',f'<text x="29" y="392" font-size="14">Strict: exact 383/16 reference. F4: maximum {p["pcm16_max_abs_lsb"]} PCM16 LSB; {p["pcm16_differing_samples"]:,} of {p["pcm16_compared_samples"]:,} samples differ; SNR {p["pcm16_snr_db"]:.2f} dB versus strict.</text>','<text x="29" y="421" font-size="14">Each row is an observation, not a guaranteed speed. The unchanged LM/DiT times move with host load.</text></g></svg>']
(d/'f4-actual.svg').write_text('\n'.join(svg))
with (d/'f4-application-results.md').open('a') as w:w.write('\n![Actual time, RSS and quality comparison](f4-actual.svg)\n')
