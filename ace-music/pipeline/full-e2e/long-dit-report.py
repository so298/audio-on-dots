#!/usr/bin/env python3
"""Summarize same-plan/codes long-shape DiT solver replay, independent from E2E."""
import argparse,json,html
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();d=a.directory
b=json.loads((d/'long90-f4.json').read_text());r=json.loads((d/'long90-strict5-dit.json').read_text())
W=b['dit_windows'];N=r['windows'];old=b['stage']['DiT'];new=r['solver'];q=r['quality']
assert len(W)==len(N)==4
f=lambda v:f'{v:.2f}';g=lambda v:f'{v/(1024*1024):.3f}'
lines=['# 89.24秒 latent: strict5 DiT-only replay','',
'同じ長尺[実生成](long90-results.md)から保存していたPlan＋2231 acoustic codesを入力し、元のAB3 solverの16 evaluation×4窓をもう一度実行した。**LMサンプリング・VAE・音声生成を行っていない**。生成済みPlanの書き直しが必要なら拒否する計測専用アプリ。新しいstrict5は従来のC/Dで使ったSIMD weight pack有効、Q5 FFN融合offの構成。','',
f'元の旧all-on DiT: wall {f(old["wall_s"])}秒 / CPU {f(old["cpu_s"])}秒。strict5 replay: wall {f(new["wall_s"])}秒 / CPU {f(new["cpu_s"])}秒。比 {old["wall_s"]/new["wall_s"]:.3f}× wall、{old["cpu_s"]/new["cpu_s"]:.3f}× CPU。実際の生成中に測った旧版と単独solver replayした新版の各1回比較なので、同一process条件のABBAではない。','',
f'**数値品質:** Plan {"一致" if q["same_plan"] else "不一致"}、全codes {"一致" if q["all_codes_equal"] else "不一致"}、最終latent {q["latent_f32_elements"]:,} float32 / {q["latent_f32_elements"]*4:,} bytes **{"bitwise一致" if q["bit_exact"] else "不一致"}**（max abs {q["max_abs"]:.3e}、差異要素 {q["differing_float32_elements"]:,}）。{"この長尺shapeに対するexact gate通過。" if q["same_plan"] and q["all_codes_equal"] and q["bit_exact"] else "exact gate未達。厳密ルートとして採用しない。"}','',
'![DiT long solver compare](long90-strict5.svg)','',
'| Window | Shape T/P/L | Old wall/CPU s | strict5 wall/CPU s | Old/strict5 steal % | Old/strict5 cum. RSS GiB |','|---:|---|---:|---:|---:|---:|']
for i,(x,y) in enumerate(zip(W,N),1):
 lines.append(f'| {i} | {x["frames"]}/{x["prompt_tokens"]}/{x["lyric_tokens"]} | {f(x["wall_s"])}/{f(x["cpu_s"])} | {f(y["wall_s"])}/{f(y["cpu_s"])} | {f(x["guest_steal_pct"])}/{f(y["guest_steal_pct"])} | {g(x["cumulative_peak_rss_kib"])}/{g(y["cumulative_peak_rss_kib"])} |')
pr=r['process']
lines+=['',f'単独strict5 DiT replay process全体 {f(pr["wall_s"])}秒（条件encoder {f(new["condition_encode_wall_s"])}秒を含む）、CPU {f(pr["cpu_s"])}秒、process peak {g(pr["peak_rss_kib"])} GiB。旧版の累積high-waterは先行LMも含みうるので、RSS差の全てをDiT実装に帰さない。壁時計の変動にはguest stealの差も含まれる。初回windowにはcold weight packing、後続にはwarm cache、最後は695 frame。','',
'## Reproduction','',
'長尺[計測ビルド](build-long.py)のapp-onlyオプションを、既存strict5ソースで作った独立app treeに適用する。以前の同token/latentの私的フィクスチャ以外は不要。元のソルバ算術を変更しない。','',
'    python3 "$MON" long-strict5-build "$W/strict5-build-mon" -- python3 "$HERE/build-long.py" "$STRICT5_APP_TREE" "$UP" "$VAE_V2_SOURCE" "$VAE_F4_SOURCE" "$W/long-strict5-app" --app-only',
'    python3 "$MON" long-strict5 "$W/strict5-mon" -- timeout -k 20s 900s python3 "$HERE/run-long-dit.py" "$W/long-strict5-app/app/am-synth" "$UP" "$IDX" "$W/private-long90" "$W/long90-f4.json" "$W/private-long-strict5" "$W/long90-strict5-dit.json"',
'    python3 "$HERE/long-dit-report.py" "$W"','',
'数値データ: [strict5 long replay](long90-strict5-dit.json), [instrumented build info](long-strict5-build-info.json)。生成済みPlan、音響コード、latent等は公開しない。','']
(d/'long90-strict5-results.md').write_text('\n'.join(lines))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="590" viewBox="0 0 1120 590">','<rect width="1120" height="590" fill="#fff"/>','<style>text{fill:#18354c;font:16px system-ui,sans-serif}.title{font-size:24px;font-weight:700}.head{font-size:18px;font-weight:700}.small{font-size:12px}</style>']
def txt(x,y,s,cls=''):svg.append(f'<text x="{x}" y="{y}" class="{cls}">{html.escape(str(s))}</text>')
def rect(x,y,w,h,c):svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="2"/>')
txt(35,40,'Long DiT solver | 4 windows, identical Plan & codes','title')
txt(35,68,f'2231 frames / 89.24s | 64 evaluations | final latent F32 bit exact: {q["bit_exact"]}','small')
txt(35,107,'Wall seconds per solver window','head');rect(35,122,12,12,'#94a3b8');txt(53,134,'Old ultra2 from actual E2E','small');rect(275,122,12,12,'#486fa8');txt(293,134,'Strict5 replay','small')
scale=680/max(max(x['wall_s'] for x in W),max(y['wall_s'] for y in N))
for i,(x,y) in enumerate(zip(W,N)):
 Y=157+68*i;txt(35,Y+23,f'#{i+1} T={x["frames"]}')
 rect(155,Y,x['wall_s']*scale,22,'#94a3b8');txt(165+x['wall_s']*scale,Y+16,f'{x["wall_s"]:.2f}s','small')
 rect(155,Y+28,y['wall_s']*scale,22,'#486fa8');txt(165+y['wall_s']*scale,Y+45,f'{y["wall_s"]:.2f}s','small')
 txt(965,Y+30,f'{x["cpu_s"]/y["cpu_s"]:.2f}x CPU','small')
txt(35,465,f'All solver: {old["wall_s"]:.2f} → {new["wall_s"]:.2f}s wall; {old["cpu_s"]:.2f} → {new["cpu_s"]:.2f} CPU seconds','head')
txt(35,502,'Old measured in actual text generation; strict5 measured as isolated DiT-only replay. Guest load differs.','small')
txt(35,527,'Do not infer an E2E speedup or independent per-window memory peak from these measurements.','small')
txt(35,550,'No audio was generated or redistributed for this replay.','small')
(d/'long90-strict5.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
