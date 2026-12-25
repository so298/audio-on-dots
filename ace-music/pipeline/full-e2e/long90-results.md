# 90-second request: windowed DiT + tiled decoder実測

元のローカルオリジナルtext request、seed/LM seed=42、15 AB3 steps、8 CPU workers。今回は最大90秒の**新規実生成**であり、短い曲の繰り返しや音響コードの replay ではない。前の30秒テストは全フレームを一度に解く非streaming DiTだったため、長尺に合わせてupstreamの窓付きlatent生成経路を明示的に選択した。実際の音声streaming時の窓ごとのcrossfadeは使わず、完成latent全体を383/16タイルVAEでdecode。比較用exact V2はその同じlatentのみを独立replayした。

- 90秒要求 → **89.24 秒 / 2,231 コード**。EOSログ: あり、出力を強制延長していない。
- 全処理 **545.02秒**、実音声長あたり 6.107× real-time factor、CPU合計 3974.16秒、peak child RSS 3.689 GiB。
- 近似F4 VAEのprocess＋format 118.53秒、同latent exact V2 replay 203.96秒。比 1.721×（wall）、1.643×（CPU）。各1回の実測、VM負荷変動を含む。
- 数値品質（同383/16 partition）: 42,598/8,567,040 PCM16 samples (0.4972%) が異なる、最大 1 LSB、SNR 94.169 dB。F32 max abs 4.515e-06。「同一音声の近似演算差」の数値だけであり、聴感評価ではない。

![90-second stage and window timing](long90.svg)

## E2E内訳

| Stage | Wall s | CPU s |
|---|---:|---:|
| Plan | 17.57 | 137.08 |
| Music | 159.09 | 1252.04 |
| DiT | 234.41 | 1689.88 |
| Process / load / other | 15.40 | 27.26 |
| VAE (process + format) | 118.53 | 867.89 |

**DiT:** 4窓、各16 evaluation / 合計 64。総solver入力 2,999 audio frames（119.96秒相当）に対し確定出力 2,231 frames（89.24秒）、音声frame基準の新規出力効率 74.39%。これは計算量や時間の厳密比ではなく、テキストprefixや最初のweight pack等を無視したframe数の比。90秒の新規shapeに対するupstream GGML DiTとの同一latent比較は今回行っていない。

| Window | Range [start,end) | Frames | New | Redo / shared | Wall s | CPU s | Steal | Cum. peak RSS GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0–768 | 768 | 768 | 0/0 | 73.27 | 474.80 | 8.48% | 3.685 |
| 2 | 512–1280 | 768 | 512 | 16/256 | 55.04 | 417.83 | 7.08% | 3.689 |
| 3 | 1024–1792 | 768 | 512 | 16/256 | 56.06 | 421.54 | 6.84% | 3.689 |
| 4 | 1536–2231 | 695 | 439 | 16/256 | 50.05 | 375.78 | 6.75% | 3.689 |

ターゲット窓は768 frame、context256、stride512（25Hz）。solverは全窓の速度場を計算するが、共有区間で更新を許容するのは最後のredo framesだけで、旧latent→新latentを補間する。先行共有範囲は旧latentをlockして保持。第一窓のcold packと末尾窓の実サイズの差を含む。

**VAE:** 7パーティション、総デコード入力 2,681 frames（107.24秒相当）、出力効率 83.22%（frame数ベース）。末尾は固定383の窓をend-alignし、通常16の共有より大きく重複する場合がある。trim=offなので重複フレームも通常と同じ計算を行い、所有区間のみ書き出す。

| Part | Range [start,end) | Owned [start,end) | F4 wall/CPU s | Exact wall/CPU s | F4/Exact steal | F4/Exact cum. RSS GiB |
|---:|---|---|---:|---:|---:|---:|
| 1 | 0–383 | 0–375 | 17.24/122.43 | 29.61/207.73 | 5.88/5.06% | 2.736/1.977 |
| 2 | 367–750 | 375–742 | 16.97/125.19 | 28.92/207.45 | 6.26/5.50% | 2.736/1.977 |
| 3 | 734–1117 | 742–1109 | 16.60/123.69 | 29.26/212.97 | 5.95/5.88% | 2.736/1.977 |
| 4 | 1101–1484 | 1109–1476 | 16.44/125.09 | 28.85/202.54 | 5.82/5.27% | 2.736/1.977 |
| 5 | 1468–1851 | 1476–1843 | 16.94/126.09 | 27.53/193.79 | 6.47/4.56% | 2.736/1.977 |
| 6 | 1835–2218 | 1843–2210 | 16.95/124.46 | 28.19/196.37 | 6.10/4.78% | 2.736/1.977 |
| 7 | 1848–2231 | 2210–2231 | 16.82/120.36 | 30.88/204.02 | 6.81/7.16% | 2.736/1.977 |

F4 vs exactのprocess peak RSS 2.736/1.977 GiB、guest steal 6.16/5.47%。窓ごとのRSSは累積process high-waterであり、その窓だけの独立ピークではない。同一VM内で測ったが、stealの異なる単発の比からCPU共有機構や一般的な速度を断定しない。

## 長尺strict5 DiTの追加検証

[同じPlan・2231コードのDiT-only replay](long90-strict5-results.md) で231.51秒/1618.00 CPU秒、最終latent全285,568 float32 bitwise一致。旧実生成中234.41秒/1689.88 CPU秒との比較はprocess範囲が異なるので再現性・新shapeの検証と位置づける。VAEやLMは再実行していない。

## 末尾partitionの追試

[末尾cropの同latent実験](long90-tail-results.md): この実出力では最後の383-frame windowが21 frames (0.84秒)しか所有しない。後段の支持範囲を保ったcropにより16.82→3.99秒、全decoder118.53→108.73秒、元F4の全float PCMとbitwise一致。E2Eを再実行した結果ではない。

## Reproduction

1. [既存30秒のbuild.py](build.py)でultra2 exact DiTカーネル付きのapp treeを組む。元のモデル、GGML commit、request fixture等は[full-e2e README](README.md)と同じ。
2. source-onlyのexact V2 Nativeと、V2を元に[Winograd patch](../../benchmarks/vae-winograd-v2/README.md)を適用したcap2048 Native sourceを別ディレクトリへ復元する。今回の元snapshotは公開された同一アルゴリズムのformatting前のソースであるため、ソース/バイナリ指紋はコンパイラ・パス・書式が違う再ビルドの一致を保証するものではない。
3. 次を実行する。元のapp treeやVAE sourceを変更せず、別work treeに計測だけを追加する。

    python3 "$MON" long-build "$W/long-build-mon" -- python3 "$HERE/build-long.py" "$OLD_DIT_APP_TREE" "$UP" "$VAE_V2_SOURCE" "$VAE_F4_SOURCE" "$W/long-build"
    python3 "$MON" long90-f4 "$W/long-f4-mon" -- timeout -k 20s 1500s python3 "$HERE/run-long.py" "$W/long-build" "$REPO" "$UP" "$IDX" "$W/private-long90" "$W/long90-f4.json" --mode generate
    python3 "$MON" long90-exact "$W/long-exact-mon" -- timeout -k 20s 900s python3 "$HERE/run-long.py" "$W/long-build" "$REPO" "$UP" "$IDX" "$W/private-long90" "$W/long90-exact.json" --mode replay
    python3 "$HERE/long-report.py" "$W"

既存のoneDNN環境（必要時DNNL_INCLUDE/DNNL_LIB指定）と協調benchmark lockを利用。作成したprivate-long90はモデル出力・生データでありgit addしない。レポートに含めるのは公開可能な数値・計測ソースだけ。

生の数値データ: [actual F4](long90-f4.json), [exact replay](long90-exact.json), [build info](long-build-info.json)。
