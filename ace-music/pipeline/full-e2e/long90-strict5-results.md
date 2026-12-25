# 89.24秒 latent: strict5 DiT-only replay

同じ長尺[実生成](long90-results.md)から保存していたPlan＋2231 acoustic codesを入力し、元のAB3 solverの16 evaluation×4窓をもう一度実行した。**LMサンプリング・VAE・音声生成を行っていない**。生成済みPlanの書き直しが必要なら拒否する計測専用アプリ。新しいstrict5は従来のC/Dで使ったSIMD weight pack有効、Q5 FFN融合offの構成。

元の旧all-on DiT: wall 234.41秒 / CPU 1689.88秒。strict5 replay: wall 231.51秒 / CPU 1618.00秒。比 1.013× wall、1.044× CPU。実際の生成中に測った旧版と単独solver replayした新版の各1回比較なので、同一process条件のABBAではない。

**数値品質:** Plan 一致、全codes 一致、最終latent 285,568 float32 / 1,142,272 bytes **bitwise一致**（max abs 0.000e+00、差異要素 0）。この長尺shapeに対するexact gate通過。

![DiT long solver compare](long90-strict5.svg)

| Window | Shape T/P/L | Old wall/CPU s | strict5 wall/CPU s | Old/strict5 steal % | Old/strict5 cum. RSS GiB |
|---:|---|---:|---:|---:|---:|
| 1 | 768/166/12 | 73.27/474.80 | 71.29/456.43 | 8.48/9.28 | 3.685/3.703 |
| 2 | 768/166/12 | 55.04/417.83 | 59.35/419.61 | 7.08/8.87 | 3.689/3.707 |
| 3 | 768/166/12 | 56.06/421.54 | 52.29/385.76 | 6.84/6.51 | 3.689/3.707 |
| 4 | 695/166/12 | 50.05/375.78 | 48.59/356.27 | 6.75/7.07 | 3.689/3.707 |

単独strict5 DiT replay process全体 234.93秒（条件encoder 1.78秒を含む）、CPU 1630.23秒、process peak 3.707 GiB。旧版の累積high-waterは先行LMも含みうるので、RSS差の全てをDiT実装に帰さない。壁時計の変動にはguest stealの差も含まれる。初回windowにはcold weight packing、後続にはwarm cache、最後は695 frame。

## Reproduction

長尺[計測ビルド](build-long.py)のapp-onlyオプションを、既存strict5ソースで作った独立app treeに適用する。以前の同token/latentの私的フィクスチャ以外は不要。元のソルバ算術を変更しない。

    python3 "$MON" long-strict5-build "$W/strict5-build-mon" -- python3 "$HERE/build-long.py" "$STRICT5_APP_TREE" "$UP" "$VAE_V2_SOURCE" "$VAE_F4_SOURCE" "$W/long-strict5-app" --app-only
    python3 "$MON" long-strict5 "$W/strict5-mon" -- timeout -k 20s 900s python3 "$HERE/run-long-dit.py" "$W/long-strict5-app/app/am-synth" "$UP" "$IDX" "$W/private-long90" "$W/long90-f4.json" "$W/private-long-strict5" "$W/long90-strict5-dit.json"
    python3 "$HERE/long-dit-report.py" "$W"

数値データ: [strict5 long replay](long90-strict5-dit.json), [instrumented build info](long-strict5-build-info.json)。生成済みPlan、音響コード、latent等は公開しない。
