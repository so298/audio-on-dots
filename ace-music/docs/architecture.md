# ACE Music V1 Flash のアーキテクチャ

**2026-12-25 / CPU実装・性能解析向け**

ACE Music V1 Flashは、テキストから直接48 kHzの波形を生成する単一ネットワークではない。楽曲構成を決める自己回帰LM、連続的な音声潜在表現を作るDiT、潜在表現から実際の波形を復元する畳み込みデコーダの3段に分かれている。

本稿の対象は [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) と、このリポジトリで検証しているQ5_K_M GGUF版。公式仕様と、固定リビジョンの [acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp/tree/53bc029db12cd8568658e71c077afa3a62274df2)、実際のモデルメタデータ、および独自C++実装を区別して説明する。ACE-Stepなど別モデルにはそのまま当てはまらない。

## 1. システム全体

```mermaid
flowchart TD
    A["ユーザ入力: 曲調・歌詞・生成条件"] --> LM
    subgraph LM["LM: Looped Qwen3.5 2B"]
        P["Plan: BPM・キー・拍子・長さ"] --> C["任意の楽譜条件（ABCテキスト）"]
        C --> M["Music tokens: 25個/秒"]
    end
    A --> E["Prompt / Lyrics text encoders"]
    M --> D["DiT: flow matching"]
    P --> E
    E --> D
    N["正規分布ノイズ / flow time / mask"] --> D
    D --> Z["連続潜在表現 T × 128"]
    Z --> V["畳み込みデコーダ"]
    V --> S["左右の複素STFT: 4T × 2048 × 2 / ear"]
    S --> I["iSTFT・overlap-add"]
    I --> O["48 kHz stereo PCM: 1920T × 2"]
```

| 表現 | 1秒あたり | 30秒の場合 | データ型の例 |
|---|---:|---:|---|
| Music token | 25個 | 750 | 整数ID |
| DiT出力（latent） | 25×128 | 750×128 | FP32（実行系依存） |
| STFT | 100×2048 complex / ear | 3000×2048 complex / ear | real/imag FP32 |
| 波形 | 48,000 samples / ear | 1,440,000 samples / ear | PCM16またはFP32 |

潜在表現上の1フレームは40 ms、波形では1,920サンプルに相当する。音声1秒を48,000個の自己回帰トークンで書く必要がない点が重要。LMは音楽コードの時系列を扱い、DiTとデコーダに高い時間解像度の信号合成を任せる。

## 2. LM — 音楽コードを書く自己回帰モデル

### 2.1. テキストの段階と音楽トークン

LMはQwen3.5-2B由来のハイブリッドTransformer。入力条件に応じて、まず楽曲の属性を表すplanを生成し、任意の楽譜条件を挟んで音楽コード列を出力する。各段階で許されるトークンの種類は個別に制御される。

音楽コードは32,768種類の離散IDを25 Hzで出す。通常の文章トークンとは用途が異なり、音楽コード1個が楽譜上の単一音符に対応するわけではない。メロディ、リズム、歌唱、編曲の情報を集約した表現としてDiTに渡る。

実測のLM評価では、音楽生成用headの対象範囲を32,801行に限定した。これはモデルの音楽コードに加え制御用の追加語彙を含む実装上の範囲であり、音楽コード種類数32,768とは区別する。

### 2.2. Looped Transformer

```mermaid
flowchart LR
    I["Token embedding"] --> A["Prelude: layers 0–7"]
    A --> W["学習済み write projection"]
    X["初期loop状態"] --> J["状態を更新"]
    W --> J
    J --> B["Recurrent: layers 8–15"]
    B -->|"次のpass: 重み共有・状態は別"| J
    B -->|"最後のpass"| C["Coda: layers 16–23"]
    C --> O["RMSNorm + tied output head"]
```

| パラメータ | 対象モデル |
|---|---:|
| 物理レイヤ数 | 24 |
| hidden size | 2048 |
| MLP intermediate | 6144 |
| Loop対象 | layer 8–15 |
| Loop pass | 1 / 2 / 3（公式の既定値2） |
| 計算上のレイヤ訪問数 | 16 + 8×pass = 24 / 32 / 40 |
| GQA | query head 8、KV head 2、head dim 256 |
| GDN | 16 heads、key/value dim 128、depthwise Conv1d kernel 4 |
| RoPE | partial rotary factor 0.25（head dimの64次元） |

8層の中間ブロックを再利用して深く計算する。重みは増えないが、実行回数と各pass専用のキャッシュは増える。単純に同じTransformerを直列に2回通すだけではなく、preludeから作ったwriteベクトルと学習済み状態遷移により各passの入力を更新する。

独自LM実装では `NativeLM::forward` 内でloop開始時にwriteを計算し、各pass前に減衰、write方向の成分除去、write加算を行っている。現在の独自実装が明示的に検証済みなのはdepth 2のチェックポイント。

- [NativeLMの実装](../lm/native_lm.h)
- [LMのビルド・評価条件](../lm/README.md)
- [公式仕様: loop構造とdraft model](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/HOW_IT_WORKS.md#the-looped-transformer)

### 2.3. Gated Delta Network（GDN）とGQA

各4層のうち3層がGDN、残り1層がフルアテンション（GQA）。それぞれのブロックはpre-normalization、token mixing、残差接続、SwiGLU MLP、残差接続で構成される。

GDNは固定サイズの行列状態に過去の情報を蓄積する。1ヘッドあたりの概念式は、状態行列を `S`、正規化キー・クエリを `k,q`、値を `v`、減衰係数を `a`、更新ゲートを `β` とすると次の通り（行列の向きは実装の格納形式に合わせて簡略化）。

```text
S_decayed = a * S_prev
delta     = β * (v - S_decayed * k)
S         = S_decayed + delta * k^T
y         = S * q / sqrt(head_dim)
```

実際はこの前にQ/K/V射影と4タップのdepthwise causal convolution、後ろにRMSNorm・SiLUゲート・出力射影がある。各ヘッドの状態は128×128のFP32行列。次のトークンを計算するために全履歴を毎回走査する必要がない。一方GQAではKV cacheを保存し、現在のクエリは過去のキーとのアテンションを計算する。

depth 2ではGDNを24回、GQAを8回訪問するので、状態も訪問ごとに分ける。GDN状態だけで `24 × 16 × 128 × 128 × 4 bytes = 24 MiB`（1系列、畳み込みtailなどを除く）。GQAキャッシュは系列長とともに増える。GDNは長い曲の自己回帰に有利だが、FFNや量子化行列積の重み読み出しは毎トークン必要。

公式版にはDSparkによる投機的デコードもある。この仕組みは本リポジトリのLM teacher-forced測定には含めていない。

## 3. DiT — 離散コードから連続latentへ

### 3.1. 条件付けとテンソルの形

DiTはflow matchingに基づく2B級モデル。Music tokensだけではなく曲調テキスト・歌詞・時間情報を別経路から受け取る。ここでは30秒（T=750）の実測形状を使う：prompt P=166、lyrics L=12。

```mermaid
flowchart TD
    P["Prompt ids: P"] --> PE["24層 text tower: P × 1024"]
    L["Lyrics ids: L"] --> LE["24層 text tower: L × 1024"]
    PE --> PR["Projection: P × 2048"]
    LE --> LR["Projection: L × 2048"]
    X["Noisy latent: T × 128"] --> X2["target projection: T × 2048"]
    Y["Source latent: T × 128"] --> Y2["source projection: T × 2048"]
    MS["Mask / time mark"] --> MY["各 T × 2048"]
    X2 --> CAT["concat: T × 8192"]
    Y2 --> CAT
    MY --> CAT
    CAT --> Z["proj_in: T × 2048"]
    MC["Music token embedding"] --> Z
    PR --> SEQ["sequence: (P+L+2+T) × 2048"]
    LR --> SEQ
    Z --> SEQ
    NT["Null vocal-ref + flow-time embedding"] --> SEQ
    SEQ --> TOWER["DiT backbone 24 layers"]
    TOWER --> HEAD["音声位置だけ → proj_out → flow head"]
    HEAD --> V["velocity: T × 128"]
```

| モジュール | hidden | MLP intermediate | 層数 |
|---|---:|---:|---:|
| Prompt text tower | 1024 | 3584 | 24 |
| Lyrics text tower | 1024 | 3584 | 24 |
| DiT backbone | 2048 | 6144 | 24 |

各text towerは独立したテキストエンコーダとして動き、音声系列と同じhidden sizeに射影して前置される。さらに2個の条件トークン（vocal-ref null tokenとflow-time）を入れる。30秒の実測では総系列長 `S = 166 + 12 + 2 + 750 = 930`。

DiTにも3 GDN + 1 GQAの組み合わせがあるが、LMと違い、音声backboneでは全窓を一括で処理する。GQAは非因果的で窓内の前後を参照し、GDNは層ごとに順方向/逆方向を切り替える。最後の6層（18–23）には音声位置に対する学習済みrefiner K/Vの追加アテンションがある。音声以外の前置条件の位置は、最終のvelocity出力から取り除く。

上図の各射影と系列構築は [`Model::prepare_window` と `velocity`](../dit/native.cpp) に対応する。

### 3.2. Flow matchingと反復

概念的にはnoiseからlatentへ向かって学習された速度場 `vθ(x_t,t,condition)` に沿うODEを解く。ネットワーク1回の出力は最終音声でもlatent完成品でもなく、現在の状態を更新するためのvelocity。

固定済みのテキスト埋め込み・音楽コード・source/maskに対し、各flow timeでnoisy latentを変えながらDiTを繰り返す。対象C++実装では `t=1 → 0` のshift付き時間グリッドで、AB3（可変刻みAdams–Bashforth、初回midpoint補助）またはEulerを用いる。既定のAB3は15区間・16回のモデル評価、Eulerは16区間・16回。反復間でtext towerを再実行する必要はない。

独自版は固定条件を `Window` に保存し、`velocity` を個別に呼べるようにした。flow solverそのものと完全な生成への統合はまだ独自実装の検証範囲外。実測比較は既存latent・固定timeにおけるforwardの一致である。

- [上流のflow solver (dit-sample.h)](https://github.com/ServeurpersoCom/acemusic.cpp/blob/53bc029db12cd8568658e71c077afa3a62274df2/src/dit-sample.h)
- [独自DiTのREADME](../dit/README.md)

### 3.3. 長尺化とDiTの窓

通常のstreamingは最大768 latent frames（30.72秒）を一単位にする。次の窓は256 frames（10.24秒）を前の窓と共有し、512 frames（20.48秒）の新規範囲を進める。

```text
frame    0          512       768         1024      1280
window 0 |-----------+---------|
window 1            |----------+-----------|
window 2                                 …（同じstrideで前進）
           768 frames     256 overlap / 512 stride
```

重複があるN個のフル窓でカバーする長さは `768 + 512(N-1)` frames。窓評価時間が一定であれば、重複を無視した単純なフレーム効率は `(2N+1)/(3N)` で、長尺時は2/3に近付く（新規1秒あたり約1.5倍の演算）。最終窓が短い場合や実装によるpaddingは別。

継続窓では重なった既存latentの大部分をsolver途中から固定し、境界側の一部を再生成して連続性を確保する。上流のstreaming音声出力は保留したPCMを境界でcrossfadeする。後述するVAE単体の内部tileとは別の処理である。

非streamingのwhole-contextモードではT全体を一度にDiTへ流すこともできる。GQAの計算は系列長に対し概ね二次、GDNとMLPは概ね線形なので、長尺で固定窓を用いることにはメモリ・計算量両面の利点がある。

## 4. VAE decoder — latentから48 kHz stereo波形へ

ここでいうVAEは生成時に使うaudio decoderを指す（encoderを実行しているわけではない）。従来の波形を直接生成する畳み込みデコーダと違い、このモデルは複素時間周波数表現を予測し、明示的な逆STFTで波形に戻す。

### 4.1. latentから共通特徴、左右の分岐

```mermaid
flowchart TD
    I["Latent: T × 128"] --> B["bottleneck residual: T × 8192"]
    B --> R["reshape: T × 8 × 1024"]
    R --> P["pre_split block: T × 8 × 2048"]
    P --> L["Left: T × 8 × 1024"]
    P --> Q["Right: T × 8 × 1024"]
    L --> LS["7 blocks: decoder_stream.0–6"]
    Q --> RS["同じ7 blocksと重み"]
    LS --> LC["output Conv: 4T × 2048 × 2"]
    RS --> RC["output Conv: 4T × 2048 × 2"]
    LC --> LI["iSTFT"]
    RC --> RI["iSTFT"]
    LI --> O["1920T stereo samples"]
    RI --> O
```

bottleneckは1×1畳み込みのresidual MLPに近い処理で、128 → 8192チャネルへ展開する。8192を8周波数ビン×1024特徴チャネルに組み直し、pre_splitで両耳分の特徴を用意する。左右はそれぞれ同じネットワークと重みで処理する。独自版は片耳ずつ処理して中間活性のピークサイズを抑えている。

### 4.2. decoder_streamの形状

`decoder_stream` はストリーミング生成の窓ではなく、デコーダ内の**残差アップサンプリングブロックの名前**。テンソルを `[時間, 周波数, 特徴チャネル]`（NHWC的表示、batch=1）で示す。以下は片耳8秒分（T=200）の実モデル形状。

| ブロック出力 | T軸 | F軸 | C軸 | 一般形 |
|---|---:|---:|---:|---|
| latent | 200 | 1 | 128 | T × 1 × 128 |
| bottleneck（reshape後） | 200 | 8 | 1024 | T × 8 × 1024 |
| pre_split（両耳） | 200 | 8 | 2048 | T × 8 × 2048 |
| stream 0 | 400 | 16 | 1024 | 2T × 16 × 1024 |
| stream 1 | 800 | 32 | 512 | 4T × 32 × 512 |
| stream 2 | 800 | 64 | 512 | 4T × 64 × 512 |
| stream 3 | 800 | 128 | 512 | 4T × 128 × 512 |
| stream 4 | 800 | 512 | 256 | 4T × 512 × 256 |
| stream 5 | 800 | 1024 | 256 | 4T × 1024 × 256 |
| stream 6 | 800 | 2048 | 128 | 4T × 2048 × 128 |
| output_conv | 800 | 2048 | 2 | 4T × 2048 × 2 (real, imag) |

各streamブロックの主経路はSnake → Conv → Snake → transposed convolution。skip経路はチャネル射影とnearest upsamplingで、主経路に加算する。Snakeは学習済みパラメータを持つ周期的な非線形写像 `x + sin²(αx) × inverse_beta`。単独のConv層ではない。

```mermaid
flowchart LR
    X["Input feature"] --> A["Snake"]
    A --> C["3×3 Conv"]
    C --> B["Snake"]
    B --> U["Transposed Conv: scale time/frequency"]
    X --> K["1×1 projection"]
    K --> V["Nearest upsample"]
    U --> S["Residual add"]
    V --> S
```

例えばstream 6の出力だけでも8秒・片耳で `800×2048×128×4 bytes = 800 MiB`。このサイズの活性を複数同時に確保すればRAMを圧迫する。実装によってはパディングや一時領域も増えるため、ピークRSSはさらに大きくなる。

### 4.3. 逆STFTのサイズ

周波数表現は片耳ごとに2048周波数bin × 実部/虚部の2値。FFT sizeは4096、hopは480サンプル（48 kHzで10 ms）、Nyquist binをゼロとして扱う。

- 1 latentフレーム（40 ms）が4 STFTフレーム（各10 ms）へ展開される。
- 8秒: 200 latent frames → 800 STFT frames → 384,000 PCM samples/ear（800×480）。
- periodic Hann window・inverse real FFT・overlap-add・窓の包絡補正により復元する。

[独自デコーダの `Decoder::decode`](../native/native.cpp)、[逆STFT](../native/vendor/istft.h) を参照。

### 4.4. VAEの内部tileとDiTの窓は別

DiTの窓サイズは意味・音の連続性と自己回帰スケジュールに関係する。一方VAEのtileは既に完成したlatentを局所畳み込みで処理するときのメモリ制御。

| | DiT streaming window | VAE decode tile |
|---|---|---|
| 典型的な大きさ | 768 frames (30.72s) | 128 frames (5.12s) |
| 重複 | 256 frames (10.24s) | モデル既定32 frames (1.28s)、実測16 (0.64s) |
| 処理 | noise→latentの反復 | latent→spectrogram→PCM |
| 重複の目的 | 既存信号と新規区間の整合 | Convの境界条件 |
| 出力側の合成 | conditioning + PCM crossfade | 各tileで中央付近までを担当・境界切り替え |

VAEの独自版では `decode_owned` が固定幅tileを重ね、中点で出力を分担する。重複16なら通常stride112 frames。750 frame全体では末尾を合わせた7個の128-frame窓、合計896 frame分を評価した。タイルを小さくすると最大活性メモリが減る一方、重複・カーネル呼び出しの比率が高くなる。重複幅を減らすと境界の差が生じ得るため品質比較が必要。

## 5. CPU実装と計算特性

### 5.1. 量子化とメモリレイアウト

本リポジトリの実験用モデルは [GGUF変換版](https://huggingface.co/Serveurperso/ACE-Music-V1-Flash-GGUF)（固定リビジョンは[初期最適化](initial-optimization.md)）。公式PyTorch版一般のprecision設定と混同しない。

| ステージ | 重みファイル | 主な実行精度 | 実装 |
|---|---|---|---|
| LM | Q5_K_M | Q5/Q6重み × 動的Q8_K活性、int32 dot→float32 scale; 一部BF16/FP32 | 独自AVX-512 VNNI |
| DiT | Q5_K_M | 同上、正規化・状態更新などFP32 | 独自AVX-512 VNNI |
| VAE | F32 GGUF | 上流の重みstagingに合わせFP16丸め→FP32展開、FP32 Conv/Snake | oneDNN + 独自融合処理 |

Q5_K_Mはモデル全体を一律に5bitにするのではなく、異なる精度を混ぜたファイル。Q8_Kは行列積用の入力活性の一時量子化であり、すべての活性を常にINT8で保持する意味ではない。

VAEの独自実装は各畳み込みをNHWCで保持し、oneDNNが要求するweight packingとprimitiveを再利用する。transposed convolutionを位相別の通常Convとして表現、位相gatherとcrop・residual加算を融合する。Snakeはin-placeでSIMD化し、書き込み前のバッファ初期化を減らした。これはGGMLグラフを除いただけではなく、演算プリミティブ・データレイアウト・メモリアクセスの変更を含む。

### 5.2. 性能上の支配項

| | ボトルネック | 改善の方向 |
|---|---|---|
| LM decode | 量子化重みを1トークンずつ読むmatvec、KV/GDN state | 重みpack、VNNI、sibling projection融合、prefill batch化 |
| DiT | 長い系列の量子化行列積、GQA、GDN scan | matmul microtile、固定条件cache、attention最適化 |
| VAE | 高解像度2D Conv、活性メモリ、Snake/transpose | NHWC、oneDNN、専用output head、tile、融合 |

VAEのstream 5/6は8秒フルtileの推定密行列演算量の52.37%（計算上のFLOPs）。output_convは128→2チャネルだけだが、空間サイズが大きく実効演算性能が低い。DiTの測定ではGQA層の行列積以外の時間もGDNより長い。実装のプロファイルを見ながら最適化すべきで、量子化精度を一律に落とせば高速化するとは限らない。

![VAE block profile](../profiles/figures/vae-block-profile.svg)

![DiT layer profile](../profiles/figures/dit-profile.svg)

### 5.3. Dot VMの実測と境界

| 試験（8 worker threads） | GGML基準 | 独自版 |
|---|---:|---:|
| LM decode, 233-token prefix + 32 teacher-forced steps | 14.78 tok/s | 17.26 tok/s |
| DiT warm velocity, 750 latent frames / S=930 | 4.04–4.20 s | 4.67–5.00 s |
| VAE warm full 200-frame decode | 80.31 s | 21.04 s |
| VAE 750 frames, tile 128/16 | 279.76 s (SGEMM版) | 92.58 s (cold) |

LMはlogitが完全一致せず、32,801行の平均相関係数0.99928・argmax一致30/33。DiTは固定時間・条件で96,000出力要素および両text towerがビット一致。VAEは同一入力のPCM16出力との差が最大1 LSB。分離された比較結果であり、全段統合した新規楽曲生成の速度・知覚的品質を保証しない。

さらに詳しい検証条件・可視化は [profile gallery](../profiles/README.md) を参照。

追加の長尺LM比較では、既存の30秒fixtureを234-token prefill＋749-stepで両実装2回ずつABBA順に評価した。GGML平均44.52秒、native43.67秒（約1.02×、変動範囲が重なる）、peak RSS 2.721→2.103 GiB。短い32-step試験の1.17×は長尺の確定値ではない。[詳細とtoken単位タイミング](../lm/README.md#matched-30-second-music-token-replay-2026-12-25)。

### 5.4. 30秒のE2E推論時間（実測）

CPU-only、8 worker threads、同じリクエスト・LM/DiT seed=42、LM loop depth 2、DiT 15 steps / 16 evaluations、750 latent frames、VAE tile 128 / overlap 16。どちらもLMのplan生成から開始し、48 kHz・ステレオ・PCM16の30.000秒WAVを出力するまでを実行した。既存latentのみを使った再生試験ではない。

| 処理 | GGML + SGEMM VAE (s) | GGML + native-fast VAE (s) | 最適化後の構成比 |
|---|---:|---:|---:|
| LM plan（3回、prefill込み） | 48.4 | 16.8 | 5.8% |
| LM音楽token生成（750個、prefill込み） | 84.7 | 105.1 | 36.4% |
| DiT denoise（16 evaluations） | 70.812 | 63.835 | 22.1% |
| VAEステージ（準備・ロード込み） | 282.162 | 85.622 | 29.6% |
| その他（LM/DiTロード・テキスト条件・終了処理等） | 16.990 | 17.562 | 6.1% |
| **E2E wall time** | **503.064** | **288.919** | **100%** |
| Peak RSS | 3.664 GiB | 3.631 GiB | — |
| Real-time factor（wall / 30 s） | 16.77× | 9.63× | — |

![30-second end-to-end inference performance](../profiles/figures/e2e-30s.svg)

最適化後は upstream のLM/DiT + latent-only bridge + native-fast VAE を使用（GPUなし）。合計 **8分23.1秒 → 4分48.9秒（1.74×高速）**。VAEのデコーダ内部時間だけでは279.761 → 85.330秒（3.28×）。最適化前のVAEステージはデコーダロード + デコード、後者は別プロセスによるモデルindex・起動・重み準備・デコード・PCM変換までを含む。LM/DiTロード時間はその他に分類し、plan/music内のprefillを二重計上しない。その他はwall timeから各区分を引いた残差。

| その他の内訳 | GGML + SGEMM (s) | Native-fast VAE (s) |
|---|---:|---:|
| LMモデルロード | 10.973 | 10.677 |
| DiTモデルロード | 2.703 | 4.021 |
| DiTテキスト条件の準備 | 0.610 | 0.528 |
| 未分類（tokenizer、終了処理等、残差） | 2.704 | 2.336 |

比較結果：再生成した750×128 F32 latentは最適化前のlatentと**バイト一致**。WAVのPCM16差分はSNR 96.04 dB、最大1 LSB、RMSE 0.083 LSB。今回の音楽は同一入力であり、全曲に対する聴感品質の検証ではない。

両者は異なる時刻の単発計測。LM/DiT自体の実装は同じでも速度に変動があるので、タイミング差のすべてをVAE最適化の因果効果とはみなさない。最適化後の主なボトルネックはLMの音楽token生成（36.4%）、次いでVAE（29.6%）、DiT（22.1%）。独自LM・DiT実装を組み込んだE2Eはまだ未計測であり、5.3節の独立forward試験から合算した見積もりを実測値としない。

- [最適化前の実測ログ](../benchmarks/specialized-30s-15steps.log)
- [最適化後の実測ログ](../benchmarks/e2e-30s-native-vae.log)
- [再現手順](../pipeline/README.md#30-second-end-to-end-benchmark)
- [ログ集計スクリプト](../profiles/e2e_30s.py)

#### 追加の実生成E2E（12月25日 12時台）

GGML LM + 新native DiT + native VAE 383/16の実生成を2回、旧構成（GGML LM/DiT＋旧native VAE 128/16）を同じVMで再測定した。

| 段階 | 旧構成再測定 | 新構成 A | 新構成 B |
|---|---:|---:|---:|
| Plan | 19.623 | 17.150 | 20.037 |
| Music | 60.948 | 56.044 | 56.650 |
| DiT | 75.139 | 65.894 | 63.553 |
| VAE・PCM | 90.452 | 86.618 | 90.236 |
| その他 | 11.517 | 12.344 | 12.717 |
| **E2E秒** | **257.684** | **238.062** | **243.204** |

新構成平均240.633秒、CPU秒1831.34→1601.50（12.6%減）。同じリクエストとseedでplan・750コード・96,000 latentが完全一致。新383/16同partitionのPCMはbit一致、旧128/16からは最大7 LSB差。VM変動により未変更LMにも時間差が出ているため、観測比をカーネル単独の倍率に帰属させない。詳細・FLOPs/帯域換算・再現は[統合実測](../pipeline/full-e2e/RESULTS.md)。

#### 最終候補の実生成E2E（12月25日 13時台）

新候補C→旧候補再測定→新候補Dの順に計測。GGML LMは固定、DiTはstrict5、VAEはexact V2。30.00秒の自由サンプリングから実出力まで。

| 段階（wall 秒） | 旧候補再測定 | 新候補 C | 新候補 D | 新候補平均 |
|---|---:|---:|---:|---:|
| Plan | 19.77 | 18.98 | 19.78 | 19.38 |
| Music | 51.47 | 52.55 | 54.67 | 53.61 |
| DiT | 61.74 | 58.97 | 79.28 | 69.13 |
| VAE・PCM | 74.69 | 66.27 | 67.25 | 66.76 |
| その他 | 11.78 | 6.24 | 13.14 | 9.69 |
| **E2E** | **219.471** | **203.023** | **234.129** | **218.576** |

旧fresh基準257.684秒に対し新平均は1.179×、初期503.064秒に対し約2.30×（異なる時刻の歴史比較）。同日旧候補との全体差は1.004×で実質横ばい。VAEは1.119× wall/1.110× CPU、minor fault約44分の1、VAEピークRSS 2.617→1.954 GiB。全体ピークは約3.68 GiBのまま。DiTの追加改善はこの実solver比較で再現しなかった。元GGMLとPlan、750音響コード、96,000 latentが一致し、同一383/16 partitionのPCMは11,520,000バイト一致。旧128/16との既知の境界差は最大7 PCM16 LSB。

![Six-run full pipeline comparison](../pipeline/full-e2e/final-e2e.svg)

[全実測値・品質・再現条件](../pipeline/full-e2e/final-results.md)

#### 最新の用途別構成（同日実生成）

| 構成 | 実出力 | E2E wall | Plan | Music | DiT | VAE＋形式 | その他 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧DiT＋厳密V2 | 30.00秒 | 198.75 | 21.47 | 48.52 | 55.19 | 60.90 | 12.67 |
| 旧DiT＋F4 A | 30.00秒 | 166.26 | 15.11 | 44.88 | 57.01 | 34.85 | 14.40 |
| 旧DiT＋F4 B | 30.00秒 | 190.85 | 16.11 | 46.75 | 77.54 | 37.33 | 13.12 |
| native V1 LM＋旧DiT＋F4 | 29.08秒 | 181.32 | 28.08 | 43.51 | 64.11 | 41.88 | 3.74 |

F4平均178.56秒（同日厳密比1.113×、初期503.064秒比2.82×の歴史比較）。同じGGML LMとDiT、同じPlan/750コード/latentのままVAE＋形式変換1.687×、CPU秒1.625×、VAE peak RSS 1.955→2.715GiB。直接畳み込みとの同383/16比較は最大1 PCM16 LSB・95.416 dB、F4二回はfloat PCMも一致。native LMは同nativeの以前の727コード/latentと同一だが元GGMLとは違う曲。native LMの固定入力スケジュール試験で得た1.25×は、実サンプラーのMusic段では再現せず、静的を既定として維持する。

![F4 actual application](../pipeline/full-e2e/f4-actual.svg)

[厳密hybrid](../pipeline/full-e2e/hybrid-results.md) · [F4二回の実測・精度](../pipeline/full-e2e/f4-application-results.md) · [native別結果](../pipeline/full-e2e/native-f4-results.md) · [動的スケジュールの実サンプリング](../pipeline/full-e2e/schedule-actual-results.md)。

#### 90秒要求の長尺推論（実出力89.24秒）

自然EOSで2,231コード。768/256 overlap/512 hopのupstream窓付きlatent solverを明示的に利用（非streaming 30秒とは別経路。実際のstreaming音声crossfadeは未実装）。

| ステージ | wall 秒 | CPU 秒 |
|---|---:|---:|
| Plan | 17.57 | 137.08 |
| Music | 159.09 | 1252.04 |
| DiT 4窓 | 234.41 | 1689.88 |
| VAE F4・形式 | 118.53 | 867.89 |
| その他 | 15.40 | 27.26 |
| **合計** | **545.02** | **3974.16** |

DiT 768/768/768/695 frames（4×16 velocity calls）、入力フレーム総数2,999、新規2,231＝74.39%（frame基準、実計算量の厳密比ではない）。VAEは383/16の7窓、末尾383 framesが21 framesの新規出力（0.84秒）を担当。F4 exact-reference同latentの比較で203.96→118.53秒、最大1 LSB・SNR94.169 dB。末尾cropでは48行の保守的haloとmod4の位相保護を使い、後段1532→132行、末尾16.82→3.99秒、全decoder108.73秒。全34,268,160 byte F32 PCMは元F4と一致。最後の最適化はdecoder replayでありE2E再実測ではない。

![Measured long generation windows](../pipeline/full-e2e/long90.svg)

![Tail-only crop comparison](../pipeline/full-e2e/long90-tail.svg)

[実測・窓ごとのCPU/RSS](../pipeline/full-e2e/long90-results.md) · [cropの受容野・位相・数値品質](../pipeline/full-e2e/long90-tail-results.md)

### 5.5. FLOPs・メモリ帯域から見た性能

同じVM上で8 workersの合成性能を追加測定した。AVX-512 FP32 FMAは640.5 GFLOP/s、VNNI INT8 dotは2.785 TOP/s、512 MiB配列のreadは54.01 GB/s、triadは51.67 GB/s（5回の中央値）。これらはゲスト上の参照性能であり、モデルの実DRAM帯域・実行ユニット利用率ではない。

| ステージ | 30秒最適化後の公称性能 | 見通し |
|---|---:|---|
| LM music decode | 28.1 GOP/s、論理weight 9.90 GB/s | 1.342 GB/tokenのweight scan。独立nativeは23.17論理GB/s、合成read 54.01 GB/s。 |
| DiT backbone射影 | 640 GOP/s | 2.553 TOP/velocity、VNNI参照2.785 TOP/s。長い系列に対する行列積が中心。 |
| VAE Conv | 409.3 nominal GFLOP/s（decoder全体）、465.3（conv bucket） | 34.929 TFLOP/30秒、FP32 FMA参照640.5 GFLOP/s。 |

![Compute and bandwidth context](../profiles/figures/compute-bandwidth.svg)

**[演算量・帯域の導出、合成ベンチマーク、rooflineの見通し](performance-ceilings.md)** に詳細を記載した。FP32の実FLOP/sと量子化の公称GOP/sを混同しないこと、論理weight bytesをDRAMカウンタ値として扱わないことが重要。

### 5.6. 追加の1.5倍目標・Ultra最適化試験

LM・DiTをそれぞれ独立に最適化し、8 workers、同じQ5_K_Mと既存fixtureの数値精度を維持する条件で実験した。LMはbitstream再pack、VNNI dot、実際のHuge Pages、常駐worker等を試行したが、長尺ABBAで旧16.818→候補16.000 tok/s。DiTはQ5 gate/up融合、Q6 token-lane、cache blocking、厳密正規化等を追加し、初回warm中央値3.536秒（GGML比1.36×、先行native比1.49×）を記録したが、同一条件再計測では4.993秒（GGML 4.862秒、旧native 4.642秒）で再現しなかった。どちらも安定した1.5倍には達していないため、従来のデフォルトは維持。

[LM実験と全結果](../lm/experiments/ultra/README-ultra.md) · [DiT実験と全結果](../dit/experiments/ultra/README.md)

## 6. リポジトリの対応箇所

| 内容 | パス |
|---|---|
| LM独自アーキテクチャ・量子化 | [lm/native_lm.h](../lm/native_lm.h), [lm/quant.h](../lm/quant.h), [lm/packed.h](../lm/packed.h) |
| DiT条件付け・backbone・velocity | [dit/native.cpp](../dit/native.cpp), [dit/mat.hpp](../dit/mat.hpp) |
| VAE Decoderとtime/frequency block | [native/native.cpp](../native/native.cpp), [native/cpu_fast.h](../native/cpu_fast.h) |
| iSTFT | [native/vendor/istft.h](../native/vendor/istft.h) |
| 上流のDiT窓 / sampler | [render.h](https://github.com/ServeurpersoCom/acemusic.cpp/blob/53bc029db12cd8568658e71c077afa3a62274df2/src/render.h), [dit-sample.h](https://github.com/ServeurpersoCom/acemusic.cpp/blob/53bc029db12cd8568658e71c077afa3a62274df2/src/dit-sample.h) |
| 上流から独自VAEへの接続 | [pipeline/README.md](../pipeline/README.md) |
| Profile・性能評価 | [profiles/README.md](../profiles/README.md), [graph-cost.md](graph-cost.md) |

## 参考資料

- [ACE Music V1 Flash 公式モデルカード](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
- [公式 HOW_IT_WORKS](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/HOW_IT_WORKS.md)
- [公式バックエンド解説](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/acemusic/backend/README.md)
- [固定リビジョン acemusic.cpp](https://github.com/ServeurpersoCom/acemusic.cpp/tree/53bc029db12cd8568658e71c077afa3a62274df2)
- [ACE Music](https://acemusic.ai)（モデル開発元）。コード・モデルのライセンスは [第三者ライセンスの説明](../../THIRD_PARTY_NOTICES.md) を参照。
