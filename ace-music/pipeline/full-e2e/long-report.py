#!/usr/bin/env python3
"""Aggregate long-window generation and exact same-latent replay. Numeric files only."""
import argparse,html,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
g=json.loads((d/'long90-f4.json').read_text());e=json.loads((d/'long90-exact.json').read_text())
assert g['output_duration']==e['output_duration']
assert g['dit_windows']==e['dit_windows']
assert [(x['start'],x['end'],x['owned_start'],x['owned_end']) for x in g['vae_partitions']]==[(x['start'],x['end'],x['owned_start'],x['owned_end']) for x in e['vae_partitions']]
q=e['same_latent_approximate_vs_exact'];assert q['latent_unchanged_during_replay']
n=g['output_duration']['generated_codes'];secs=g['output_duration']['actual_s']
W=g['dit_windows'];F=g['vae_partitions'];E=e['vae_partitions'];stage=g['stage']
frames=sum(x['frames'] for x in W);codec=sum(x['frames'] for x in F)
GiB=1024*1024
fmt=lambda s:f'{s:.2f}'
lines=['# 90-second request: windowed DiT + tiled decoder実測','',
'元のローカルオリジナルtext request、seed/LM seed=42、15 AB3 steps、8 CPU workers。今回は最大90秒の**新規実生成**であり、短い曲の繰り返しや音響コードの replay ではない。前の30秒テストは全フレームを一度に解く非streaming DiTだったため、長尺に合わせてupstreamの窓付きlatent生成経路を明示的に選択した。実際の音声streaming時の窓ごとのcrossfadeは使わず、完成latent全体を383/16タイルVAEでdecode。比較用exact V2はその同じlatentのみを独立replayした。','',
f'- 90秒要求 → **{secs:.2f} 秒 / {n:,} コード**。EOSログ: {"あり" if g["output_duration"]["acoustic_stop_logged"] else "なし"}、出力を強制延長していない。',
f'- 全処理 **{fmt(g["timing"]["wall_s"])}秒**、実音声長あたり {g["timing"]["wall_s"]/secs:.3f}× real-time factor、CPU合計 {fmt(g["timing"]["cpu_s"])}秒、peak child RSS {g["timing"]["peak_child_rss_kib"]/GiB:.3f} GiB。',
f'- 近似F4 VAEのprocess＋format {fmt(g["decoder_process"]["wall_s"])}秒、同latent exact V2 replay {fmt(e["decoder_process"]["wall_s"])}秒。比 {e["decoder_process"]["wall_s"]/g["decoder_process"]["wall_s"]:.3f}×（wall）、{e["decoder_process"]["cpu_s"]/g["decoder_process"]["cpu_s"]:.3f}×（CPU）。各1回の実測、VM負荷変動を含む。',
f'- 数値品質（同383/16 partition）: {q["differing_samples"]:,}/{q["compared_pcm16_samples"]:,} PCM16 samples ({100*q["differing_samples"]/q["compared_pcm16_samples"]:.4f}%) が異なる、最大 {q["max_abs_lsb"]} LSB、SNR {q["pcm16_snr_db"]:.3f} dB。F32 max abs {q["float32_max_abs"]:.3e}。「同一音声の近似演算差」の数値だけであり、聴感評価ではない。','',
'![90-second stage and window timing](long90.svg)','',
'## E2E内訳','',
'| Stage | Wall s | CPU s |','|---|---:|---:|']
for k,v in stage.items():lines.append(f'| {k} | {fmt(v["wall_s"])} | {fmt(v["cpu_s"])} |')
lines += ['',f'**DiT:** {len(W)}窓、各16 evaluation / 合計 {sum(x["evals"] for x in W)}。総solver入力 {frames:,} audio frames（{frames/25:.2f}秒相当）に対し確定出力 {n:,} frames（{secs:.2f}秒）、音声frame基準の新規出力効率 {100*n/frames:.2f}%。これは計算量や時間の厳密比ではなく、テキストprefixや最初のweight pack等を無視したframe数の比。90秒の新規shapeに対するupstream GGML DiTとの同一latent比較は今回行っていない。','',
'| Window | Range [start,end) | Frames | New | Redo / shared | Wall s | CPU s | Steal | Cum. peak RSS GiB |','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for i,x in enumerate(W,1):
 lines.append(f'| {i} | {x["start"]}–{x["end"]} | {x["frames"]} | {x["novel_frames"]} | {x["redo"]}/{x["overlap"]} | {fmt(x["wall_s"])} | {fmt(x["cpu_s"])} | {fmt(x["guest_steal_pct"])}% | {x["cumulative_peak_rss_kib"]/GiB:.3f} |')
lines += ['', 'ターゲット窓は768 frame、context256、stride512（25Hz）。solverは全窓の速度場を計算するが、共有区間で更新を許容するのは最後のredo framesだけで、旧latent→新latentを補間する。先行共有範囲は旧latentをlockして保持。第一窓のcold packと末尾窓の実サイズの差を含む。','',
f'**VAE:** {len(F)}パーティション、総デコード入力 {codec:,} frames（{codec/25:.2f}秒相当）、出力効率 {100*n/codec:.2f}%（frame数ベース）。末尾は固定383の窓をend-alignし、通常16の共有より大きく重複する場合がある。trim=offなので重複フレームも通常と同じ計算を行い、所有区間のみ書き出す。','',
'| Part | Range [start,end) | Owned [start,end) | F4 wall/CPU s | Exact wall/CPU s | F4/Exact steal | F4/Exact cum. RSS GiB |','|---:|---|---|---:|---:|---:|---:|']
for i,(f,x) in enumerate(zip(F,E),1):
 lines.append(f'| {i} | {f["start"]}–{f["end"]} | {f["owned_start"]}–{f["owned_end"]} | {fmt(f["wall_s"])}/{fmt(f["cpu_s"])} | {fmt(x["wall_s"])}/{fmt(x["cpu_s"])} | {fmt(f["guest_steal_pct"])}/{fmt(x["guest_steal_pct"])}% | {f["cumulative_peak_rss_kib"]/GiB:.3f}/{x["cumulative_peak_rss_kib"]/GiB:.3f} |')
lines += ['',f'F4 vs exactのprocess peak RSS {g["decoder_process"]["peak_child_rss_kib"]/GiB:.3f}/{e["decoder_process"]["peak_child_rss_kib"]/GiB:.3f} GiB、guest steal {fmt(g["decoder_process"]["guest_steal_pct"])}/{fmt(e["decoder_process"]["guest_steal_pct"])}%。窓ごとのRSSは累積process high-waterであり、その窓だけの独立ピークではない。同一VM内で測ったが、stealの異なる単発の比からCPU共有機構や一般的な速度を断定しない。','',
'## Reproduction','',
'1. [既存30秒のbuild.py](build.py)でultra2 exact DiTカーネル付きのapp treeを組む。元のモデル、GGML commit、request fixture等は[full-e2e README](README.md)と同じ。',
'2. source-onlyのexact V2 Nativeと、V2を元に[Winograd patch](../../benchmarks/vae-winograd-v2/README.md)を適用したcap2048 Native sourceを別ディレクトリへ復元する。今回の元snapshotは公開された同一アルゴリズムのformatting前のソースであるため、ソース/バイナリ指紋はコンパイラ・パス・書式が違う再ビルドの一致を保証するものではない。',
'3. 次を実行する。元のapp treeやVAE sourceを変更せず、別work treeに計測だけを追加する。','']
commands=['python3 "$MON" long-build "$W/long-build-mon" -- python3 "$HERE/build-long.py" "$OLD_DIT_APP_TREE" "$UP" "$VAE_V2_SOURCE" "$VAE_F4_SOURCE" "$W/long-build"',
'python3 "$MON" long90-f4 "$W/long-f4-mon" -- timeout -k 20s 1500s python3 "$HERE/run-long.py" "$W/long-build" "$REPO" "$UP" "$IDX" "$W/private-long90" "$W/long90-f4.json" --mode generate',
'python3 "$MON" long90-exact "$W/long-exact-mon" -- timeout -k 20s 900s python3 "$HERE/run-long.py" "$W/long-build" "$REPO" "$UP" "$IDX" "$W/private-long90" "$W/long90-exact.json" --mode replay',
'python3 "$HERE/long-report.py" "$W"']
lines += ['    '+cmd for cmd in commands]
lines += ['','既存のoneDNN環境（必要時DNNL_INCLUDE/DNNL_LIB指定）と協調benchmark lockを利用。作成したprivate-long90はモデル出力・生データでありgit addしない。レポートに含めるのは公開可能な数値・計測ソースだけ。','',
'生の数値データ: [actual F4](long90-f4.json), [exact replay](long90-exact.json), [build info](long-build-info.json)。','']
if (d/'long90-strict5-results.md').is_file():
 idx=lines.index('## Reproduction')
 lines[idx:idx]=['## 長尺strict5 DiTの追加検証','','[同じPlan・codesのDiT-only replay](long90-strict5-results.md)。長尺shapeでのlatent parityとsolver単独実測。','']
if (d/'long90-tail-results.md').is_file():
 idx=lines.index('## Reproduction')
 lines[idx:idx]=['## 末尾partitionの追試','','[末尾cropの同latent実験](long90-tail-results.md): 元のpartitionの所有区間を保つ末尾最適化の数値比較と再現方法。長尺E2Eとは独立のdecoder replay。','']
(d/'long90-results.md').write_text('\n'.join(lines))
# SVG: no waveform data. Present measured stage splits and per-window cost.
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="850" viewBox="0 0 1140 850">','<rect width="1140" height="850" fill="#fff"/>','<style>text{font:15px system-ui,sans-serif;fill:#18354c}.title{font-size:25px;font-weight:700}.head{font-size:17px;font-weight:700}.small{font-size:12px}.lab{font-size:13px}</style>']
def txt(x,y,s,cls=''):
 svg.append(f'<text x="{x}" y="{y}" class="{cls}">'+html.escape(str(s))+'</text>')
def rect(x,y,w,h,c):svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="2"/>')
txt(35,39,'Long-context ACE Music | Real generation & same-latent replay','title')
txt(35,67,f'90s request → {secs:.2f}s actual | {n} codes | {len(W)} DiT windows | {len(F)} decoder partitions | 8 CPU threads','small')
colors={'Plan':'#6ca0dc','Music':'#386cb0','DiT':'#8a67ae','Process / load / other':'#b8c6d9','VAE (process + format)':'#038e91'}
txt(35,107,'End-to-end wall split (seconds)','head');x=35;total=sum(v['wall_s'] for v in stage.values());scale=1060/total
for k,v in stage.items():
 w=v['wall_s']*scale;rect(x,124,w,40,colors[k]);
 if w>=56:txt(x+6,149,f'{v["wall_s"]:.1f}s','lab')
 x+=w
x=35
for k,v in stage.items():
 rect(x,180,11,11,colors[k]);txt(x+16,190,k+' '+fmt(v['wall_s'])+'s','small');x+=max(120,len(k)*7+90)
txt(35,233,'DiT windows: frame ranges & wall time','head')
for i,w in enumerate(W):
 y=255+32*i;txt(35,y+16,f'#{i+1}','lab');x=70+500*w['start']/n;width=500*w['frames']/n;rect(x,y,width,21,'#a69acb')
 rect(x,y,500*w['overlap']/n,21,'#e1d8f0')
 txt(595,y+16,f'{w["frames"]} frames | {w["wall_s"]:.1f}s wall / {w["cpu_s"]:.1f}s CPU','lab')
txt(35,255+32*len(W)+8,f'{frames:,} model audio frames for {n:,} output frames ({100*n/frames:.1f}% useful-frame efficiency)','small')
y0=255+32*len(W)+53;txt(35,y0,'VAE per-partition compare | F4 2048 vs exact V2','head')
rect(35,y0+15,13,13,'#038e91');txt(54,y0+26,'F4 approx','small');rect(170,y0+15,13,13,'#94a3b8');txt(189,y0+26,'Exact','small')
mv=max(max(z['wall_s'] for z in F),max(z['wall_s'] for z in E));scale=620/mv
for i,(f,z) in enumerate(zip(F,E)):
 y=y0+49+45*i;txt(35,y+17,f'#{i+1} {f["start"]}–{f["end"]}','lab')
 rect(180,y,f['wall_s']*scale,15,'#038e91');rect(180,y+19,z['wall_s']*scale,15,'#94a3b8')
 txt(185+f['wall_s']*scale,y+12,f'{f["wall_s"]:.2f}s','small');txt(185+z['wall_s']*scale,y+31,f'{z["wall_s"]:.2f}s','small')
 txt(870,y+18,f'owned {f["novel_frames"]}f','small')
end=y0+49+45*len(F)+25
txt(35,end,f'One run each: {g["decoder_process"]["wall_s"]:.2f}s F4 vs {e["decoder_process"]["wall_s"]:.2f}s exact; max {q["max_abs_lsb"]} LSB on the identical latent.','lab')
txt(35,end+26,'Guest load varies; timings are process measurements, not physical hardware counters. No waveform data shown.','small')
svg[0]=f'<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="{end+47}" viewBox="0 0 1140 {end+47}">'
svg[1]=f'<rect width="1140" height="{end+47}" fill="#fff"/>'
(d/'long90.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
