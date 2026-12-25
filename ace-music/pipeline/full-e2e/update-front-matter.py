#!/usr/bin/env python3
"""Refresh only the top of the full-pipeline guide from accepted final measurements."""
from pathlib import Path
import json,sys
d=Path(sys.argv[1]); rd=lambda n:json.loads((d/(n+'.json')).read_text())
h=rd('hybrid-30s'); f=rd('f4-actual-30s'); f2=rd('f4-actual-repeat-30s'); n=rd('native-f4-29s')
assert h['same_tile_float_pcm']['bitwise_identical'] and h['quality_vs_original_ggml']['latent_bit_exact']
assert f['approximate_decoder_vs_strict']==f2['approximate_decoder_vs_strict'] and f['approximate_decoder_vs_strict']['pcm16_max_abs_lsb']==1
assert n['same_native_f4_quality']['codes_all_equal'] and n['same_native_f4_quality']['latent_bit_exact']
p=d/'README.md';s=p.read_text();start=s.index('\n',s.index('# 30秒・'));end=s.index('これは **リプレイではない**')
banner=f'''
## どの構成を使うか

- **波形のビット一致を優先：** [旧DiT＋strict 383/16 arena VAE](hybrid-results.md)。30.00秒を実測 **{h['e2e']['wall_s']:.2f}秒**（1回）。同じ383/16の参照float PCM全11,520,000バイトと一致。元GGML 128/16との既知のタイル差は最大7 PCM16 LSB。
- **同じ曲をなるべく速く：** [近似F(4,3) cap2048](f4-application-results.md)。同じ30.00秒を **{f['e2e']['wall_s']:.2f}秒、{f2['e2e']['wall_s']:.2f}秒**。同じPlan・750コード・latentのまま、対strict 383/16でPCM16最大1 LSB。デコーダ系統peakは約{f['vae_process']['peak_process_tree_rss_kib']/1048576:.2f}GiB（strictでは約{h['vae_process']['peak_process_tree_rss_kib']/1048576:.2f}GiB）。全体の差をデコーダ単独の改善とはしない。
- **native LMも試す：** [interleaved static＋F4](native-f4-results.md) は **{n['e2e']['wall_s']:.2f}秒**、要求30秒に対し実出力は **{n['output_duration']['actual_s']:.2f}秒**。同じnativeで727コードを再現したが、元GGMLが出した曲とは別なので、上2行に対する速度比は出さない。

[同日C／旧版／Dの厳密比較](final-results.md) ・ [LM重みレイアウトの実サンプリング](lm-only-results.md) ・ [動的スケジュールの実サンプリング](schedule-actual-results.md) ・ [初期の厳密E2E](RESULTS.md)。共有VMのwallにはばらつきがあるため単発の最速値ではなく、CPU秒・steal・同じ出力かを併せて読む。

![Full application time, decoder memory and precision](f4-actual.svg)

'''
p.write_text(s[:start]+'\n'+banner+s[end:])
