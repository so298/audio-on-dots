# F4 VAE: 末尾の巨大な重複を削減する opt-in 実験

90秒要求の実生成結果（89.24秒、2231 frames）を使った**同じlatentのdecoder replayのみ**。前の[長尺E2E](long90-results.md)自体を再実行した結果ではない。既存F4 cap2048の最終partitionを短縮し、他のpartitionの境界、所有区間、デコード計算は変えない。今までの通常のNATIVE_TRIMはoff、候補だけNATIVE_TAIL_ONLY_TRIM=1。既定off。

最終窓では383 frames全体を処理しつつ新規PCM生成は21 latent frames（0.84秒）だけ。従来はstage1後の1532 STFT時間行の全計算を行っていた。候補はprefix（stream1まで）をそのまま実行し、late stages（stream2〜6＋head＋iSTFT）の入力を [1400,1532) = 132行に切る。新規出力に相当する84行＋left guard 48行。late入力行数は91.38%減。これは演算量全体の削減率ではない。

## 境界条件と安全性

- Flashの音声は25Hz latent、1 latent当たり1920 PCM samples、STFT hop480なので、post-stride stream1後の時間格子は4行/latent。出力FFT4096のcentered iSTFTが必要とするhaloは片側5 STFT行。7-tap headのradius3、stage2〜6の各3-tap×2 convolutionのradius1を足すと数学的必要haloは18行。
- F4変換は4出力あたり6入力を使うため、丸め誤差は数学的tap範囲外の値にも依存する。保守的な変換上のradiusを最大4とすると10回の変換で40、iSTFTとheadを足し48行。cropを元の最終time slabのmod4位相と一致するよう下側に丸め、必要STFT出力が元の最終slab所有区間に収まる場合のみ実行する。
- prefixまでは元の383 window。後段で元の曲末尾境界をそのまま維持し、元のownershipを動かさない。短いshapeでoneDNNが選ぶmatmul/packingなどは変わりうるので、数学的等価性からbitwiseを保証せず測る。

![Tail decoder comparison](long90-tail.svg)

## 実測（8 CPU workers、各1回）

| | Prior F4 | Last-suffix crop | Exact V2 (reference) |
|---|---:|---:|---:|
| Decoder + format wall s | 118.53 | 108.73 | 203.96 |
| Decoder CPU s | 867.89 | 772.94 | 1425.56 |
| Last partition wall s | 16.82 | 3.99 | 30.88 |
| Last partition CPU s | 120.36 | 30.56 | 204.02 |
| Guest steal % | 6.16 | 6.63 | 5.47 |
| Peak process RSS GiB | 2.736 | 2.906 | 1.977 |

対元F4: full decoder speedup wall 1.090×、CPU 1.123×。末尾partition単独 wall 4.218×、CPU 3.938×。同一latentの各1回の結果であり、他のdurationやVM負荷で常にこの比とは断定しない。

## 数値品質

PCM16サンプル単位、time/gain alignmentなし。seam bandは元last owner start前後20ms、wholeとprefixとlast_ownedは元窓の境界そのまま。

| Scope | vs prior F4: Different / count | Max LSB | SNR dB | F32 bitwise | vs exact V2: Max LSB | SNR dB |
|---|---:|---:|---:|---:|---:|---:|
| whole | 0/8,567,040 | 0 | — (PCM16 exact) | yes | 1 | 94.169 |
| unchanged_prefix | 0/8,486,400 | 0 | — (PCM16 exact) | yes | 1 | 94.175 |
| last_owned | 0/80,640 | 0 | — (PCM16 exact) | yes | 1 | 92.044 |
| seam_pm20ms | 0/3,840 | 0 | — (PCM16 exact) | yes | 1 | 92.081 |

未変更prefix（最初の6区間）F32全サンプルbitwise: **一致**。候補は元F4に対しwhole max 0 LSB、strict same-partition V2に対しwhole max 1 LSB。品質ゲート 通過。この条件限定で有望なopt-in、既定は変更しない。 これは数値誤差のみ、聴感評価ではない。

## Reproduction

長尺の[計測ビルド](build-long.py)で作ったF4 source treeの別コピーを[build-tail.py](build-tail.py)で作り、[run-tail.py](run-tail.py)を使う。元のF4／exact両方の同一latent実行結果が必要。既存のoneDNN環境と協調benchmark lockを利用。

    python3 "$MON" tail-build "$W/tail-build-mon" -- python3 "$HERE/build-tail.py" "$W/long-build/f4" "$W/long-build/f4-tail"
    python3 "$MON" tail-replay "$W/tail-replay-mon" -- timeout -k 20s 600s python3 "$HERE/run-tail.py" "$W/long-build/f4-tail/native-fast" "$REPO" "$UP" "$W/private-long90" "$W/long90-f4.json" "$W/long90-exact.json" "$W/long90-tail.json"
    python3 "$HERE/tail-report.py" "$W"

公開可能な数値: [tail experiment](long90-tail.json), [build info](tail-build-info.json)。raw audio/latentは公開しない。
