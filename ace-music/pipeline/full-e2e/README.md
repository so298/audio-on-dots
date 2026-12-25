# 30秒・実テキスト生成の統合ベンチマーク

**[最終の30秒 C／旧版再測定／D比較（全出力一致）](final-results.md)**

**30秒の新規生成:** 旧方式の再測定257.684秒、本線は238.062秒と243.204秒（中央値1.071×）。plan・750コード・96,000個のlatentは元と同一。新383/16のfloat PCMは同タイルの既存参照に全バイト一致し、元128/16のGGML PCM16とは最大7 LSB差。過去の288.919秒との比較だけで改善を大きく見積もらない。

**[30.00秒を再現した本線](RESULTS.md) · [実験的native LM同士の29.08秒比較](native-results.md) · [本線の比較図](e2e-chart.svg)**

![30s measured E2E](e2e-chart.svg)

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
