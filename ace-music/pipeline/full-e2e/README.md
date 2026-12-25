# 30秒・実テキスト生成の統合ベンチマーク

## どの構成を使うか

- **波形のビット一致を優先：** [旧DiT＋strict 383/16 arena VAE](hybrid-results.md)。30.00秒を実測 **198.75秒**（1回）。同じ383/16の参照float PCM全11,520,000バイトと一致。元GGML 128/16との既知のタイル差は最大7 PCM16 LSB。
- **同じ曲をなるべく速く：** [近似F(4,3) cap2048](f4-application-results.md)。同じ30.00秒を **166.26秒、190.85秒**。同じPlan・750コード・latentのまま、対strict 383/16でPCM16最大1 LSB。デコーダ系統peakは約2.71GiB（strictでは約1.95GiB）。全体の差をデコーダ単独の改善とはしない。
- **native LMも試す：** [interleaved static＋F4](native-f4-results.md) は **181.32秒**、要求30秒に対し実出力は **29.08秒**。同じnativeで727コードを再現したが、元GGMLが出した曲とは別なので、上2行に対する速度比は出さない。

[同日C／旧版／Dの厳密比較](final-results.md) ・ [LM重みレイアウトの実サンプリング](lm-only-results.md) ・ [動的スケジュールの実サンプリング](schedule-actual-results.md) ・ [初期の厳密E2E](RESULTS.md)。共有VMのwallにはばらつきがあるため単発の最速値ではなく、CPU秒・steal・同じ出力かを併せて読む。

- **長尺実生成:** [90秒要求・89.24秒実出力](long90-results.md) は 4 DiT窓、7 VAEパーティションで **545.02秒**。同じlatentのexact V2 decode 203.96秒に対しF4 decode 118.53秒、PCM16最大1 LSB。30秒計測とは異なる窓付きlatent生成。
- **長尺末尾のみのcrop（実験）:** [最後の21 frameだけを所有する窓](long90-tail-results.md) の同latent decoder replayで、末尾16.82→3.99秒、全decoder118.53→108.73秒、元F4 float PCM全サンプルbitwise一致。peak RSS2.736→2.906GiB、既定off。
- **長尺strict5 DiT:** [2231コードのみのsolver replay](long90-strict5-results.md) で全285,568 float32 latent bitwise一致。旧実生成中234.41秒→単独strict5 replay231.51秒、CPU1689.88→1618.00秒。異なるprocessスコープ/VM負荷なので大きな速度向上とは主張しない。

![Full application time, decoder memory and precision](f4-actual.svg)

これは **リプレイではない**。同じチェックイン済みの短いテキスト要求から上流の実サンプラーを起動し、本線ではplan、750コード、DiTのlatent、30秒の48 kHzステレオPCM16 WAVまでを逐次生成する。native LMの実験版は終了トークンの位置が異なる場合があり、要求した長さと実際の長さを分けて記録する。CPUのみ、8スレッド、LM/flowのseed=42、15 steps / AB3 16 evaluations、非ストリーミング。元の成果物を読み戻すのは、計測終了後に参照値と照合する時だけ。

## 使い分け

1. **比較の本線**: 既存GGML LM（実サンプリング） + 新native DiT + native VAE。アプリ本体/AB3は元のgeneric x86-64 Release算術。AVX-512向けコンパイルはDiTブリッジだけ。ロールバックは `--ggml-dit`（環境変数インデックスを設けない）。VAEの直接ヘッドとcropも個別に解除可。`--chunk 128 --head default --trim off` と旧decoderバイナリが前回のnative VAE条件。
2. **実験のみ**: 別ビルドで任意のnative LMを有効化できる。汎用solver部までAVX用に再コンパイルしないよう、LMも独立した翻訳単位へ隔離。入力はテキストのみ、CPUデバイス固定、該当チェックポイントから生成した正しいサイドカーが必須。native LMはGGMLとはlogitが厳密一致しない。特に自由生成ではplan・音響コード自体が変わりうる。この場合の速度を同一出力の高速化と呼んではいけない。投機ドラフターや小型LMを使用した経路ではない。

## 再現

Linux x86-64、GCC、AVX-512 VNNI / BF16、Python 3.12+ と NumPy。対象は上流 `53bc029db12cd8568658e71c077afa3a62274df2` と既存のCPUビルド（GGML/yyjson）のみ。結果比較には同じ3チェックポイントに加え、以前の正規ベンチで得た30秒の `specialized-30s-15steps-128-16.wav` と同名JSON/latent、元リクエストが上流ディレクトリに必要。配布物に同梱しない。クロスコンパイルしたライブラリや異なるGGML実装を混ぜない。

```sh
# UP=upstream checkout; REPO=audio-on-dots; HERE=this directory; W=new private workdir
# VAE_BIN=selected built ACE native decoder; IDX=matching DiT sidecar
mkdir -p "$W"
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" compile "$W/build-metrics" -- \
  python3 "$HERE/build.py" "$UP" "$REPO" "$W/app"
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" full-30s "$W/vm" -- \
  python3 "$HERE/run.py" "$W/app/am-synth" "$REPO" "$UP" "$VAE_BIN" "$IDX" \
    "$W/private-out" "$W/measurements.json" --chunk 128 --head direct --trim owned
```

別の検証済みDiTカーネル候補ならbuildに `--dit-kernel-dir SOURCE_DIRECTORY` を指定。ヘッダとnative.cppのみをコピーし、データや重みは含めない。環境変数は誤って継承しないよう、実行時に許可リストから `--kernel-env KEY=VALUE` として毎回明示。比較条件（例: 383/16）、フラグ、CPUバイナリの指紋を数値JSONに記録する。オプションのLMビルドは `--lm-kernel-dir SOURCE_DIRECTORY`、実行時は `--experimental-lm-index MODEL_MATCHED_LM_INDEX --kernel-env LM_PACKED=1 --kernel-env LM_GROUPED=1 --kernel-env LM_NOZERO=1 --kernel-env LM_TILE=8`。インデックスなしではGGML LMのまま。

## 数値と計測範囲

- Plan / Music / DiT: 各ステージの元のタイマーと同じ範囲。wallは単調増加時計、CPUはLinux `CLOCK_PROCESS_CPUTIME_ID` で全ワーカースレッドを合計。Planはテンプレート制約による再試行も合計。
- Other: 合成プロセスから上記3段階を引いた値。チェックポイント・語彙ロード、条件エンコーダー、I/Oなど。VAEは別プロセス（重み索引、起動、タイルdecode、PCM16/RIFF書き出しを含む）。
- E2E: 2プロセスを通した実壁時計。CPU time・ピークRSSをwaitの子プロセス情報で取り、同期間のguest `/proc/stat` stealも記録。ゲストのstealはこのプロセス専用カウンターではない。ロック待ちと検証はE2E外。外側のmonitorには検証も含まれるので内側の値をE2Eとして使う。
- 新規生成したplan、全音響コード、FP32 latent（bitwise）、PCM16変換後の最大LSB差・SNRを**別々に**確認。タイル幅を変更した場合、元の128/16とのPCM差と新タイル内のbitwise比較を区別。同じseedだけを根拠に同一曲とは扱わない。
- 公開対象はこのディレクトリのソースと集計JSONのみ。私的なWAV、latent、モデルindex、コード列、plan、rawプロセスログは公開しない。

## 実アプリ統合の短尺受入試験

上のgeneric solver + native DiT版で、保存済み8秒のplanとコードをam-synth CLIに入力。旧GGMLアプリの出力とFP32 latent 25,600要素すべてがbitwise一致した。DiT 13.657秒（83.135 CPU秒）、プロセス18.156秒。この受入試験はLMもVAEも含まないためE2E値ではない。数値は [smoke-8s.json](smoke-8s.json)。

実験的native LMの別翻訳単位版もam-synthをリンク済み。3個の既存IDをteacher-forceした2スレッドの[キャッシュ試験](smoke-lm-bridge.json)では、prefixを複製した2系列のlogitの最大差0、リセット後の全prefill対増分処理の最大差0（各64行）。これはnative自身との照合だけで、GGMLとの数値一致、自由生成の安定性、音楽品質の証明ではない。

新規DiT（19フラグを明示）の統合実行でも同じ8秒参照latentと全バイト一致。DiT 10.360秒（71.515 CPU秒）、プロセス13.773秒。単発スモークであり、これを30秒の速度改善率とは扱わない。

### 今回採用したカーネル

- 19フラグのDiTは [ultra2](../../dit/experiments/ultra2/) のソース。 `build.py ... --dit-kernel-dir "$REPO/ace-music/dit/experiments/ultra2"` で組み込む。アプリ用のコンパイラ条件・ソース指紋は [build-info](e2e-build-info.json)。
- 4帯・時系列行を再利用するVAEのソースは [native](../../native/)（`make native-fast`）。[メモリ測定と出力一致の詳細](../../benchmarks/vae-memory/README.md)。383/16は基本のタイルと重複長、512は後段モジュールへ渡す行数の上限であり、同じ量ではない。
- [stream-exact](../../lm/experiments/stream-exact/) は追加のnative LM候補。旧GGML LMのままの本線と混同しない。

本線のプリセット再現（同タイル参照float PCMを保存してあれば厳密照合も可能）:

```sh
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" full "$W/monitor" -- \
  python3 "$HERE/run.py" "$W/app/am-synth" "$REPO" "$UP" "$VAE_BIN" "$IDX" \
  "$W/private-out" "$W/metrics.json" --verified-dit-v1 \
  --chunk 383 --head direct --trim off --verified-strip512 \
  --same-tile-planar-reference "$PRIVATE_383_REFERENCE"
```

このプリセットは新規入力からの生成に既存音響コードやlatentを渡さない。上の参照ファイルは実測後の判定にしか使わない。最後のオプションは参照未保存なら省略できるが、同タイル参照との一致はその場合「未検証」。

オプションのnative LM v1の再現時は、stream-exactの `bank.h native_lm.h packed.h write_first.h` を新規ディレクトリにコピーし、`packed_stream_v1.h → packed_stream.h`、`quant_v1.h → quant.h` として同じ場所に置く。この6ヘッダを `--lm-kernel-dir` に指定。`--experimental-lm-index "$LM_IDX" --verified-lm-stream` がinterleaved版、対照は同じビルド・packed/grouped/nozero/tile=8/tile2=1のままLM_STREAMを指定しない。LM_STREAM=0でも「設定あり」と読む版があるので未設定にする。

## native LMを既定にしない理由

ネイティブLMは30秒要求に対して今回727コードで終了し、出力は29.08秒。streamを有効・無効どちらにしても同じnative出力（plan、全727コード、全latent、最終WAVまで一致）だが、GGMLの元リクエストの750コードとは異なる。OFF/ONの単発の正規E2Eと、先に走ったONのMusic時間でも方向が安定しない。既定の推奨はGGML LM + native DiT + native VAEの本線で、native LMは明示的な実験オプション。


### LMだけを実サンプリングして交互測定する

[LM stage-only ABBAの数値と見方](lm-only-results.md)。元のテキストから通常のPlanとMusicを生成し、生成後にのみ既存native E2Eのリプレイを読み、一致を検査する。サンプル結果を再生するベンチとは異なる。DiTおよびVAEの処理は行わず、音声は生成しない。4回ごとではなく、**各1回**の測定が終わるたびに共有ロックを解放する。

```bash
# $W/lm-app: build.py --lm-kernel-dir ... で構築済みのnative LM有効ディレクトリ
# $LM_IDX: inspect.pyで得た同じLMのindex、$PRIOR: native版で先に実生成したリプレイJSON (非公開)
bash "$HERE/build-lm-only.sh" "$UP" "$W/lm-app" "$W/lm-only"
for trial in 1-off 2-on 3-on 4-off; do
  python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" "lm-only-$trial" "$W/lm-only-$trial" -- \
    python3 "$HERE/run-lm-only.py" "$W/lm-only" "$REPO" "$UP" "$LM_IDX" "$PRIOR" "${trial#*-}"
done
python3 "$HERE/lm-only-report.py" "$W" "$W"
```

既存の749トークンteacher-forced計測はCPU 0–7固定、今回の実生成は統合アプリと同じVM既定affinity（8ワーカー）で、実行経路・入力・計測範囲も異なる。両者の絶対差からstream単体の効果を逆算しない。

### 最終の厳密30秒再現（C/D）

- LMは**元GGMLのまま**。以前のnative LMは別実験で、元GGMLと同じ出力を要求する比較には使わない。
- DiTは [strict5のソース](../../dit/experiments/ultra5-strict/) で、新Q5 FFN融合・追加GDN融合・カスタムアロケータはOFF。既検証の設定に**cold weight packだけ**を採用。タイミングの近い候補を速いと決め打ちしない。
- VAEは [arena版nativeソース](https://github.com/so298/audio-on-dots/tree/f4f7b673/ace-music/native) と[その独立30秒検証](https://github.com/so298/audio-on-dots/tree/f4f7b673/ace-music/benchmarks/vae-exact-v2)。383/16、time strip 512、freq strip 80、1,280 MiB arena＋THP助言、direct/shared pack、final fuse 2。THP使用はOSへの助言で、全割当での物理large page成立を保証しない。
- 以下は**別の作業ディレクトリ**に構築する。元の計測で使った重みやPCMは公開していない。比較には同じ元のチェックポイント、ユーザーが正規に利用できる同一タイル参照のローカルファイルが必要。

```bash
python3 "$HERE/build.py" "$UP" "$REPO" "$W/strict-app" \
  --dit-kernel-dir "$REPO/ace-music/dit/experiments/ultra5-strict"
make -C "$REPO/ace-music/native" native-fast
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" strict30 "$W/strict-mon" -- \
  python3 "$HERE/run.py" "$W/strict-app/am-synth" "$REPO" "$UP" "$REPO/ace-music/native/native-fast" "$IDX" \
  "$W/private-30" "$W/strict-result.json" --chunk 383 --head direct --trim off \
  --final-stable-dit --verified-arena1280 --same-tile-planar-reference "$LOCAL_STRICT_383_FLOAT_REFERENCE"
python3 "$HERE/add-context.py" "$W/strict-result.json" "$W/private-30" "$W/strict-mon.json"
```

戻す場合は前の統合版に `--verified-dit-v1 --verified-strip512` と旧VAEバイナリを指定。元のGGML DiTの比較には `--ggml-dit` を使う。特にnativeカーネル実験の多くは環境変数について「有無」を見るため、OFFにしたい場合は値を0にするのではなく**指定しない**。ラッパーは親プロセスの `DIT_*`/`LM_*`/`NATIVE_*` を破棄して、この実験で明示したものだけを渡す。

### Native LMだけで動的スケジュールを試す

[実サンプリングABBAの結果](schedule-actual-results.md)。前節の `on/off` はインターリーブ有無の比較、こちらの `static/dynamic8` は両方ともインターリーブ有効で、OpenMPの作業割当だけを変える。元GGMLではなく、同じnative参照と全コード・計画が一致することを検査する。

```bash
SCHED="$REPO/ace-music/lm/experiments/stream-exact/schedule-v1"
(cd "$SCHED" && sha256sum -c SHA256SUMS)
python3 "$HERE/build.py" "$UP" "$REPO" "$W/sched-app" --lm-kernel-dir "$SCHED"
mkdir -p "$W/sched"
bash "$HERE/build-lm-only.sh" "$UP" "$W/sched-app" "$W/sched/lm-only"
for trial in 1-static 2-dynamic8 3-dynamic8 4-static; do
  python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" "schedule-$trial" "$W/sched/$trial" -- \
    python3 "$HERE/run-lm-only.py" "$W/sched/lm-only" "$REPO" "$UP" "$LM_IDX" "$PRIOR" "${trial#*-}"
done
python3 "$HERE/schedule-actual-report.py" "$W/sched" "$W"
```

ネイティブ側の[固定749ステップの検証とソース](../../lm/experiments/stream-exact/schedule-v1/)とは測定範囲を区別する。実コードではstopを含むサンプリングまで行い、既存のコードを入力には使わない。

### ビット厳密と近似許容を混ぜない

|目的|LM / 実出力|デコーダ|どの結果を見るか|
|---|---|---|---|
|元の曲を保持したまま軽量化|GGML・30.00秒|厳密383/16 arena|[strict hybrid](hybrid-results.md)|
|同じPlan・latentで微小な波形差を許容|GGML・30.00秒|近似F(4,3) cap2048|[F4実アプリ](f4-application-results.md)|
|全体にnative LMも使用|native V1 interleaved / static・このseedでは29.08秒|近似F(4,3) cap2048|[同じnative曲内だけの比較](native-f4-results.md)|

近似デコーダは[Winograd V2の別ビルド手順](../../benchmarks/vae-winograd-v2/README.md)で作り、[cap2048の復元レシピ](../../benchmarks/vae-winograd-v2/tilegroup-followup/tools/replay.sh)で確認する。元モデルの量子化を変更するのではなく、最後の畳み込みの計算順が異なる。下のローカル参照ファイルは**実生成後の数値検査**にだけ使われ、音響コードやlatentとして入力されることはない。

```bash
# GGML LM + かつてのall-on DiT構成の実アプリ; 用意済みのモデル重み・元の正規フィクスチャを使用
# $HYBRID_DIR: 同じテキストを厳密版で生成した作業用出力
# $F4_REFERENCE: 同じ元latentをcap2048のデコーダで独立処理した比較用planar float32
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" approx30 "$W/approx-mon" -- \
  python3 "$HERE/run.py" "$OLD_DIT_APP" "$REPO" "$UP" "$F4_NATIVE" "$IDX" "$W/private-f4" "$W/f4.json" \
  --verified-dit-v1 --chunk 383 --head direct --trim off \
  --experimental-f4-refs "$HYBRID_DIR/decode/decoded-planar.f32" "$F4_REFERENCE"
```

native版では同一native LMを使った前のフル生成結果 `$NATIVE_REF`（厳密383/16で自然に終了した同じ曲）を指定する。749 forced steps等の固定列を生成の入力にしない。この条件ではnativeと元GGMLでtrackが分岐するので、PCMの誤差は元GGMLではなく同じnativeの厳密出力に対し算出する。

```bash
python3 "$REPO/ace-music/profiles/vm-scaling/monitor.py" native-real "$W/native-f4-mon" -- \
  python3 "$HERE/run.py" "$NATIVE_LM_OLD_DIT_APP" "$REPO" "$UP" "$F4_NATIVE" "$IDX" "$W/private-native-f4" "$W/native-f4.json" \
  --verified-dit-v1 --experimental-lm-index "$LM_IDX" --verified-lm-stream --chunk 383 --head direct --trim off \
  --experimental-native-f4-reference "$NATIVE_REF"
```
