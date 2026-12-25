#!/usr/bin/env python3
"""Report the same-latent F4 final-window crop experiment; no raw waveform data."""
import argparse,json,html
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
b=json.loads((d/'long90-f4.json').read_text());t=json.loads((d/'long90-tail.json').read_text())
orig=t['prior_f4_process'];new=t['candidate_process'];exact=t['exact_v2_process'];crop=t['crop'];quality=t['quality'];last=b['vae_partitions'][-1];part=t['partitions'][-1]
f=lambda v:f'{v:.2f}'
gi=lambda k:k/(1024*1024)
prefix=quality['unchanged_prefix']['vs_same_F4'];whole=quality['whole']['vs_same_F4'];vs_exact=quality['whole']['vs_exact_V2']
passed=prefix['float32_bitwise_identical'] and whole['max_abs_lsb']<=1 and vs_exact['max_abs_lsb']<=1
def snr(q):
 return '— (PCM16 exact)' if q['pcm16_snr_db'] is None else f'{q["pcm16_snr_db"]:.3f}'
lines=['# F4 VAE: 末尾の巨大な重複を削減する opt-in 実験','',
'90秒要求の実生成結果（89.24秒、2231 frames）を使った**同じlatentのdecoder replayのみ**。前の[長尺E2E](long90-results.md)自体を再実行した結果ではない。既存F4 cap2048の最終partitionを短縮し、他のpartitionの境界、所有区間、デコード計算は変えない。今までの通常のNATIVE_TRIMはoff、候補だけNATIVE_TAIL_ONLY_TRIM=1。既定off。','',
f'最終窓では383 frames全体を処理しつつ新規PCM生成は{crop["owned_latent_frames"]} latent frames（{crop["owned_latent_frames"]/25:.2f}秒）だけ。従来はstage1後の{crop["original_post_stride_rows"]} STFT時間行の全計算を行っていた。候補はprefix（stream1まで）をそのまま実行し、late stages（stream2〜6＋head＋iSTFT）の入力を [{crop["crop_origin"]},{crop["crop_end"]}) = {crop["kept_rows"]}行に切る。新規出力に相当する{crop["owned_rows"]}行＋left guard {crop["left_guard_rows"]}行。late入力行数は{100*(1-crop["kept_rows"]/crop["original_post_stride_rows"]):.2f}%減。これは演算量全体の削減率ではない。','',
'## 境界条件と安全性','',
'- Flashの音声は25Hz latent、1 latent当たり1920 PCM samples、STFT hop480なので、post-stride stream1後の時間格子は4行/latent。出力FFT4096のcentered iSTFTが必要とするhaloは片側5 STFT行。7-tap headのradius3、stage2〜6の各3-tap×2 convolutionのradius1を足すと数学的必要haloは18行。','- F4変換は4出力あたり6入力を使うため、丸め誤差は数学的tap範囲外の値にも依存する。保守的な変換上のradiusを最大4とすると10回の変換で40、iSTFTとheadを足し48行。cropを元の最終time slabのmod4位相と一致するよう下側に丸め、必要STFT出力が元の最終slab所有区間に収まる場合のみ実行する。','- prefixまでは元の383 window。後段で元の曲末尾境界をそのまま維持し、元のownershipを動かさない。短いshapeでoneDNNが選ぶmatmul/packingなどは変わりうるので、数学的等価性からbitwiseを保証せず測る。','',
'![Tail decoder comparison](long90-tail.svg)','',
'## 実測（8 CPU workers、各1回）','',
'| | Prior F4 | Last-suffix crop | Exact V2 (reference) |','|---|---:|---:|---:|',
f'| Decoder + format wall s | {f(orig["wall_s"])} | {f(new["wall_s"])} | {f(exact["wall_s"])} |',
f'| Decoder CPU s | {f(orig["cpu_s"])} | {f(new["cpu_s"])} | {f(exact["cpu_s"])} |',
f'| Last partition wall s | {f(last["wall_s"])} | {f(part["wall_s"])} | {f(json.loads((d/"long90-exact.json").read_text())["vae_partitions"][-1]["wall_s"])} |',
f'| Last partition CPU s | {f(last["cpu_s"])} | {f(part["cpu_s"])} | {f(json.loads((d/"long90-exact.json").read_text())["vae_partitions"][-1]["cpu_s"])} |',
f'| Guest steal % | {f(orig["guest_steal_pct"])} | {f(new["guest_steal_pct"])} | {f(exact["guest_steal_pct"])} |',
f'| Peak process RSS GiB | {gi(orig["peak_child_rss_kib"]):.3f} | {gi(new["peak_child_rss_kib"]):.3f} | {gi(exact["peak_child_rss_kib"]):.3f} |','',
f'対元F4: full decoder speedup wall {orig["wall_s"]/new["wall_s"]:.3f}×、CPU {orig["cpu_s"]/new["cpu_s"]:.3f}×。末尾partition単独 wall {last["wall_s"]/part["wall_s"]:.3f}×、CPU {last["cpu_s"]/part["cpu_s"]:.3f}×。同一latentの各1回の結果であり、他のdurationやVM負荷で常にこの比とは断定しない。','',
'## 数値品質','',
'PCM16サンプル単位、time/gain alignmentなし。seam bandは元last owner start前後20ms、wholeとprefixとlast_ownedは元窓の境界そのまま。','',
'| Scope | vs prior F4: Different / count | Max LSB | SNR dB | F32 bitwise | vs exact V2: Max LSB | SNR dB |','|---|---:|---:|---:|---:|---:|---:|']
for k,r in quality.items():
 q=r['vs_same_F4'];v=r['vs_exact_V2']
 lines.append(f'| {k} | {q["different_samples"]:,}/{q["compared_samples"]:,} | {q["max_abs_lsb"]} | {snr(q)} | {"yes" if q["float32_bitwise_identical"] else "no"} | {v["max_abs_lsb"]} | {snr(v)} |')
lines += ['',f'未変更prefix（最初の{len(t["partitions"])-1}区間）F32全サンプルbitwise: **{"一致" if prefix["float32_bitwise_identical"] else "不一致"}**。候補は元F4に対しwhole max {whole["max_abs_lsb"]} LSB、strict same-partition V2に対しwhole max {vs_exact["max_abs_lsb"]} LSB。品質ゲート {"通過。この条件限定で有望なopt-in、既定は変更しない。" if passed else "未達。自動採用しない。"} これは数値誤差のみ、聴感評価ではない。','',
'## Reproduction','',
'長尺の[計測ビルド](build-long.py)で作ったF4 source treeの別コピーを[build-tail.py](build-tail.py)で作り、[run-tail.py](run-tail.py)を使う。元のF4／exact両方の同一latent実行結果が必要。既存のoneDNN環境と協調benchmark lockを利用。','',
'    python3 "$MON" tail-build "$W/tail-build-mon" -- python3 "$HERE/build-tail.py" "$W/long-build/f4" "$W/long-build/f4-tail"',
'    python3 "$MON" tail-replay "$W/tail-replay-mon" -- timeout -k 20s 600s python3 "$HERE/run-tail.py" "$W/long-build/f4-tail/native-fast" "$REPO" "$UP" "$W/private-long90" "$W/long90-f4.json" "$W/long90-exact.json" "$W/long90-tail.json"',
'    python3 "$HERE/tail-report.py" "$W"','',
'公開可能な数値: [tail experiment](long90-tail.json), [build info](tail-build-info.json)。raw audio/latentは公開しない。','']
(d/'long90-tail-results.md').write_text('\n'.join(lines))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="625" viewBox="0 0 1070 625">','<rect width="1070" height="625" fill="#fff"/>','<style>text{font:16px system-ui,sans-serif;fill:#17344b}.title{font-size:24px;font-weight:bold}.small{font-size:12px}.head{font-size:18px;font-weight:bold}</style>']
def txt(x,y,s,cls=''):svg.append(f'<text x="{x}" y="{y}" class="{cls}">{html.escape(str(s))}</text>')
def rect(x,y,w,h,c):svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="3"/>')
txt(35,39,'VAE | Crop dependency cone of final window','title')
txt(35,67,f'89.24s actual latent | Original final window 383f; owns only {crop["owned_latent_frames"]}f ({crop["owned_latent_frames"]/25:.2f}s)','small')
txt(35,113,'Late graph rows (post stream1; same original input tile)','head')
scale=940/crop['original_post_stride_rows'];rect(35,130,940,34,'#dce5eb');rect(35+crop['crop_origin']*scale,130,crop['left_guard_rows']*scale,34,'#efbd6a');rect(35+(crop['crop_origin']+crop['left_guard_rows'])*scale,130,crop['owned_rows']*scale,34,'#038e91')
txt(35,183,f'Full original {crop["original_post_stride_rows"]} rows; late cropped graph keeps {crop["kept_rows"]} ({100*crop["kept_rows"]/crop["original_post_stride_rows"]:.1f}%)','small')
rect(35,199,12,12,'#dce5eb');txt(53,210,'Skipped late prefix','small');rect(215,199,12,12,'#efbd6a');txt(233,210,'Guard for F4 + ISTFT','small');rect(423,199,12,12,'#038e91');txt(441,210,'New owned rows','small')
for y,title,oldval,newval in [(254,'Full decoder replay wall (seconds)',orig['wall_s'],new['wall_s']),(408,'Final partition alone wall (seconds)',last['wall_s'],part['wall_s'])]:
 txt(35,y,title,'head');sc=750/max(oldval,newval)
 for i,(val,col,lab) in enumerate([(oldval,'#94a3b8','Prior F4'),(newval,'#038e91','Tail crop')]):
  Y=y+20+41*i;txt(35,Y+20,lab);rect(150,Y,val*sc,30,col);txt(160+val*sc,Y+20,f'{val:.2f}s')
txt(35,580,f'Original prefix F32 bitwise = {prefix["float32_bitwise_identical"]}; whole max PCM16 delta vs original F4 = {whole["max_abs_lsb"]} LSB','small')
txt(35,602,'Standalone same-latent decoder replay, not a re-measured E2E speedup. One run per route.','small')
(d/'long90-tail.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
