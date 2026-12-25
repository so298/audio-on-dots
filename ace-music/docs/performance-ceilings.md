# ACE Music — FLOPs・メモリ帯域から見る性能

2026-12-25、Dot VM、CPU-only、8 worker threads。対象は [30秒E2Eの実測](architecture.md#54-30秒のe2e推論時間実測) と独立LM/DiT/VAE試験。

ここでは次の3種を区別する。

- **実測時間**：モデルを実行したwall time。
- **公称演算量・論理バイト数**：モデルの行列/Convの形状と精度から計算。FMAを2演算とする。量子化行列積の演算量は等価な密行列演算数（GOP/s）であり、実際に実行されたFP32 FLOP/sではない。
- **CPUの参照性能**：同じVMで合成マイクロベンチマークを実行した実測値。DRAMコントローラ、実行ポート等のハードウェアカウンタは取得していない。下記の比率は、厳密な実行ユニット利用率でもDRAM帯域使用率でもない。

![Compute and bandwidth context](../profiles/figures/compute-bandwidth.svg)

## 1. 同じVMの計算性能と帯域を測る

Xeon Platinum 8573C、報告周波数2.30 GHz、9 logical CPUs、AVX-512F/VNNI/BF16/FP16、AMXなし。1/8 workerでFP32 FMAの独立chain、VNNIの独立INT8 dot-product chain、大きな配列の走査を各5回測った。配列は各512 MiB（triadは3個、合計1.5 GiB）、事前書き込み済み。帯域は十進GB/s。

| 合成ベンチマーク | 1 worker 中央値 | 8 workers 中央値 (min–max) |
|---|---:|---:|
| AVX-512 FP32 FMA (2 FLOPs/要素) | 160.0 GFLOP/s | **640.5 GFLOP/s** (592.3–692.1) |
| AVX-512 VNNI INT8 dot (2 OPS/要素) | 458.1 GOP/s | **2,785 GOP/s** (1,474–2,812) |
| Sequential read + reduction | 13.27 GB/s | **54.01 GB/s** (52.67–58.30) |
| STREAM風 triad (2 read + 1 write) | 12.42 GB/s | **51.67 GB/s** (50.45–53.03) |

VNNIはINT8×INT8→INT32 dotで、Q5/Q6の復号・活性量子化・scale適用は含まない。FP32 FMAはレジスタ内の理想的な演算、readは1配列の読み出し、triadは論理バイト数（write allocate、cache writeback等を数えない）。したがって、実ワークロード向けの厳密なrooflineではなく、参考となるゲスト上の達成性能。

仮に8 workerが8つの独立した物理コアに対応し、2.30 GHzで1コアあたり毎cycleにAVX-512 FMAを2本発行できるなら、理論値は `8×2.30×2×16×2 = 1,177.6 GFLOP/s`。ただし仮想CPUの物理割当、実クロック、AVX時の周波数は未確認なので、これをVMの保証性能には使わない。以後は上の合成実測値を比較基準にする。

## 2. LM — weight bandwidthが第一の制約

GGUF tensor indexから各2D射影行列の要素数を数え、loop対象8–15層を2回、loop projectionを1回、tied output headを必要行数だけ加えた。Q5_Kは176 byte / 256 weights、Q6_Kは210 / 256、BF16は2 byte/weight（スケール等のblockメタデータ込み）。Conv1d・GDN状態更新・attention・正規化・samplingは算入しない。

| 1 decode tokenあたり | Music stage | Plan stage |
|---|---:|---:|
| 行列の延べ重み要素数（loop訪問込み） | 1.902 G | 2.343 G |
| 公称行列演算量 | 3.803 GOP | 4.685 GOP |
| GGUF形式での論理重み読出し量 | 1.342 GB | 1.704 GB |
| 行列演算の算術強度（重みのみ） | 2.83 OP/byte | 2.75 OP/byte |

Plan stageはheadが248,077行、music stageは32,801行なので、1 tokenあたりの重み読出し量も違う。これは各訪問で対応するシリアライズ済み重みを1回読むというモデル。実際にはcache、native pack表現、量子化用一時バッファ、GDN/KV状態の読み書き等があるため、DRAM実トラフィックではない。

| Music decode | tok/s | 公称行列GOP/s | 論理重みGB/s |
|---|---:|---:|---:|
| 30秒E2E、GGML + SGEMM VAE | 9.14 | 34.8 | 12.27 |
| 30秒E2E、GGML + native-fast VAE | 7.38 | 28.1 | 9.90 |
| 独立GGML fixture（32 step） | 14.78 | 56.2 | 19.83 |
| 独立native fixture（32 step、tile4） | **17.26** | **65.7** | **23.17** |

E2Eは750 music tokensのうち749回のdecode stepを、ログのmusic timerからprefillを引いた時間で割った。短いteacher-forced fixtureと同一条件ではなく、prepack/長いKV/cache/host contentionも異なるので、直接のspeedup比較には使わない。

Readベンチの54.01 GB/sを論理weight scanで全て活用できた場合、music stageの上限を単純化すると `54.01/1.342 ≈ 40.2 tok/s`。native短窓の17.26 tok/sはこの参照値の43%、今回E2Eは18%。VNNI演算能力より、1 tokenずつの重みアクセス・unpack/量子化とhead/samplingの最適化が優先。40 tok/sは目標の参考であり、実現可能と保証する値ではない。

追加検証：同一の234-token prefixと749-stepをABBA順にreplayした結果、GGML 16.68/16.97 tok/s、native 16.25/18.16 tok/s（平均17.20 tok/s、論理weight約23.09 GB/s）。decode平均は44.52→43.67秒で約1.9%高速だが変動範囲が重なる。長尺に短いfixtureの1.17×を適用するのは適切でない。nativeはpeak RSSを約22.7%減らした。詳細は [比較ログ・token別レイテンシ](../lm/README.md#matched-30-second-music-token-replay-2026-12-25)。

## 3. DiT — GEMMの演算効率が重要

30秒窓のS=930（audio750 + prompt166 + lyric12 + 条件2）について、24層backbone内の2D射影行列（refiner除外）を集計。

- 射影重み1.373 G要素、GGUF論理weight bytes 0.964 GB。
- 1 velocity forwardの公称matrix ops = `2×1.373G×930 ≈ 2.553 TOP`。別途、6 GQA層のQK・AVだけで約42.5 GOP（`4×6×8×930²×256`）。
- GDN recurrence、Conv1d、refiner、外側のproj_in/out、time embedding、softmax、量子化、flow solver等は上のmatrix opsの外。Text towersの一回のencodeも含まない。

| DiT測定 | 秒/velocity | Backbone matrix公称GOP/s |
|---|---:|---:|
| 歴史的30秒E2E（70.812s / 16） | 4.426 | 577 |
| 今回30秒E2E（63.835s / 16） | 3.990 | **640** |
| 独立native warm（最良実測） | 4.668 | 547 |

一つの窓で同じ重みを930位置に適用するため、理想的に重みを1回しか読まないなら算術強度は `2.553 TOP / 0.964 GB ≈ 2,648 OP/byte`。この値は重み再利用の潜在能力を示すだけで、実際はtileごとに読み直し、活性やpackも転送する。LM matvecに比べて典型的なGEMM寄りの処理。

VNNI合成参照値2,785 GOP/sに対して公称matrix 640 GOP/sは23%相当、ただし混合精度・unpack・活性量子化・状態計算・メモリ等も含むので、VNNI命令の稼働率とは言えない。独自DiTはまだGGMLより遅く、ブロック化GEMM・Q8量子化の共有・小さい行列の処理・GQA/GDNとの融合が改善対象となる。

## 4. VAE — Convの演算性能とデータレイアウト

VAEの既存 [graph cost計算](../native/graph_cost.py) はConvを密なFMAとして数える（paddingを含む、非Conv処理は除く）。128 latent framesの両耳で4.989896 TFLOP。30秒は7タイル（延べ896 frames、元750 frames）なので **34.9293 nominal TFLOP**。

| 同じlatent・tileの30秒デコード | 時間 | 公称GFLOP/s |
|---|---:|---:|
| GGML + SGEMM decoder | 279.761 s | 124.9 |
| Native-fast decoder（prepare込み） | 85.330 s | **409.3** |
| Native-fast convolution bucket | 75.076 s | **465.3** |

Conv bucketはkernel本体だけでなく割当・dispatchも含む。計算量はpaddingなどの公称値なので、oneDNNが実行したFLOP数とは一致しない場合がある。FP32 FMAの合成640.5 GFLOP/sに対しdecoder全体64%、Conv bucket73%に相当するスケール。この測定ではVAEの主要Conv kernelはかなり高い公称性能に達している一方、8秒profileのoutput_convは約58.4 nominal GFLOP/sに留まる。

メモリ面では128-frame tileでstream 5/6の片耳出力は各512 MiB（512×1024×256、512×2048×128、FP32）。この2ブロックだけで7 tiles×2 earsを全て書くと14 GiB。主経路・skip・一時バッファの読み書きや重みの再ロードはこれに加算される。これは論理materialization量であり、DRAMトラフィックではない。

合成ベンチの単純なFP32 rooflineの折れ点は `640.5 / 54.01 ≈ 11.9 FLOP/byte`（readのみを用いた参考）。例えば8秒output_convは82.2 nominal GFLOP、入力・出力をそれぞれ1度読む/書くだけなら両耳約1.70 GB、算術強度は約48 FLOP/byte。しかし実際にはkernelの形状（out channels=2）、再読出し、packやdispatch等が効くので平均性能が低い。**単に帯域が足りないというより、形状に合うkernelを使えるかが重要**。直接head kernelのoneDNN対照テストはまだ必要。

## 5. 今後の見通し

- **E2Eの最大項はLM**：musicだけで105秒、plan込み122秒。論理weight bandwidthの参照値まで余地があるが、実配列レイアウトとsampling、長い系列で測定を行うべき。
- **DiT**：約0.64 TOP/sの公称backbone行列性能。VNNI合成性能と差があるので、GEMMのタイル、重みpack、Q8変換/scale、GQA・GDNを分離して改善する余地がある。
- **VAE**：すでに約0.41 TFLOP/sの公称FP32性能。全Convの一律最適化より、後段の特定形状と一時活性の削減（実クロックやcacheの影響も含めて検証）を優先。次はoutput headのoneDNN vs direct kernel比較。
- 本当にハードウェアの利用率を確定するには、実CPU周波数、FP32/VNNI retire counts、LLC misses、メモリコントローラのread/write bytesを取る必要がある。VMでこれらは取得していない（perf CLIなし、perf_event_paranoid=2）。今回の論理推定をカウンタ値と混同しない。

## 再現

- [CPU合成マイクロベンチ](../profiles/cpu_ceiling.cpp)（GCC 14.2、8 workers）:
  ```sh
  g++ -O3 -march=native -mprefer-vector-width=512 -fopenmp cpu_ceiling.cpp -o cpu-ceiling
  OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE ./cpu-ceiling
  ```
- [実測CSV](../profiles/results/cpu-ceiling.csv)、[モデル集計JSON](../profiles/results/model-cost.json)、[モデルコスト計算](../profiles/model_cost.py)。既存の [LM index生成](../lm/inspect.py) と [DiT index生成](../dit/inspect.py) を使い、`python3 model_cost.py lm.idx dit.idx` で再計算可能。
- [30秒の実測ログ](../benchmarks/e2e-30s-native-vae.log)、[過去の30秒実測](../benchmarks/specialized-30s-15steps.log)、[性能可視化の再生成](../profiles/README.md#reproduce)。合成実測は個別の5回値を残した。モデル測定との同時計測ではない。

## 6. 追加のUltra実験結果

**LM:** 実際の各投影を順に走査した場合、量子化GEMVはrelease-format論理bytesで26.7–27.4 GB/s、同じpacked割当を単純scanする最良2パスは44.6–48.0 GB/s。1.5×目標25.8 tok/sには非GEMVコストを無視しても約34.6 GB/sが必要。Huge Pages・常駐pool・別形式でのlossless packingなどは安定した高速化をもたらさなかった。全749-stepの公平なABBAで16.818→16.000 tok/s。[詳細](../lm/experiments/ultra/README-ultra.md)。

**DiT:** 実モデルQ5 gate/upの融合では52.91→31.62ms（1.67×）。全体の最終hybridは初回3.536秒だったが、再計測4.993秒に対してGGML 4.862秒、旧native 4.642秒と改善が再現しなかった。コンパイラの強制vector widthによる精度劣化も検出・棄却し、通常flagsによる最終版はT750/T200双方bit一致。[詳細](../dit/experiments/ultra/README.md)。

これらは個別kernelの能力と全stageの速度を分けて評価する必要性を示している。いずれも従来版をデフォルトとして維持する。

### 6.1. 速度変動の内訳と次の打ち手

同じ最終DiT hybridの各windowにおけるwall中央値に対応するwarm callを選び、`mat` と残差を比較した（相互独立なmedianの合算ではない）。

| | 初回 warm #2 | 再計測 warm #3 | 変化 |
|---|---:|---:|---:|
| velocity wall | 3.53619 s | 4.99316 s | +1.457 s |
| matrix bucket | 2.36130 s | 3.41237 s | +1.051 s |
| その他（wall − mat） | 1.17489 s | 1.58079 s | +0.406 s |
| 24層 gate/up pair | 0.854 s | 1.210 s | +0.356 s |
| 24層 down projection | 0.549 s | 0.787 s | +0.238 s |
| 18層 GDN qkv projection | 0.350 s | 0.520 s | +0.170 s |

約72%のwall増加はmatrix bucketだった一方、非matrix部分も約35%遅くなった。再計測の旧native中央値に対応するwarm #3ではmatrix 3.48148 s、その他1.16086 s。hybridのmatrixはわずかに短い（3.41237 s）ものの、その他が0.420 s増え、全体では0.351 s遅い。bucketが純粋なkernel時間ではないことにも注意する。CPUのスケジューリング、周波数、cacheや競合の影響が疑われるが、実周波数・CPU割当・メモリカウンタを取得していないので因果関係は未確定。単体kernelの成功を本番全体の高速化とは同一視しない。

次の公平なDiT比較では順序を交互に入れ替え（例えばABC/CBA）、同じ条件・同数のwarm evaluationsで複数回試行し、各回のwall、可能ならthread CPU time、CPU quota/affinity、host contentionの指標も記録する。短いisolated GEMMと全graphの差を分離し、matrix外の活性量子化、allocation、normalization、attention/scanもタイマーを追加する。VMの制約下で物理カウンタが使えない場合はその限界を明記する。

LMの目標25.8 tok/sは単純に1 token約38.76ms。非GEMVコストを仮に5msと置いた場合、約1.393 GBのpacked重みを残り33.76msで処理する必要があり、packed形式で41.3 GB/sが必要になる。これはscanのみの最良44.6–48.0 GB/sに近い。従って同精度・単一系列の逐次decodeで1.5倍を達成することはかなり難しい。精度を落とさない投機的デコード等による重み再利用は次の別軸であり、実行・速度検証は未実施。teacher-forcedの既知トークンを単にbatch化して速度を報告することとは区別する。

出典: [最初のhybrid集計](../dit/experiments/ultra/results/final-first-summary.txt)、[再比較集計](../dit/experiments/ultra/results/paired-repeat-summary.txt)、[初回のレイヤ詳細](../dit/experiments/ultra/results/final-first-profile.txt)、[再計測のレイヤ詳細](../dit/experiments/ultra/results/paired-repeat-profile.txt)、[LM packed scan](../lm/experiments/ultra/ultra-results/stream-regular.txt)。

## 7. vCPUの割当変動を実測

10:13〜10:15 JST、同じVMで追加のCPU-only診断。予約された物理コア数を確認できる環境ではない。ユーザーの仮説「vCPUは9個見えているが実際に使える計算能力は共有されている」を調べた。

- `nproc=9`、affinity 0–8、ゲストのcore idは0–8。物理的なホストcore配置とは限らない。
- ゲストの`/proc/stat`はstealカウンタを提供。cgroupの`cpu.max`、`cpu.stat`、`cpuset.cpus.effective`、PSI `/proc/pressure/cpu` は環境内に公開されておらず、設定されたquotaは未確認。
- 2秒のbusy loopを各自CPU affinityで実行したところ、8 workerの4回はゲスト集計steal **6.696–19.802%**。thread CPU time合計 / wallは7.873–7.960。9 workerは8.034。これはゲスト集計とプロセスのCPU時計の観測値であり、実行された物理コア数の確定ではない。stealとCPU timeのカウンタには計数上の違いがあり、単純に足し引きしない。
- stealはゲストが実行できなかった時間のカウンタ。共有先が別ユーザーか、ホスト処理/リソース制限かの識別はできない。

固定FMA workを各workerに配った、独立8鎖のAVX-512 FP32 synthetic testの結果：

| Worker数 | GFLOP/s観測範囲 | サンプル数 |
|---|---:|---:|
| 1 | 158.4–165.9 | 2 |
| 2 | 166.3–314.0 | 2 |
| 4 | 324.6–630.6 | 2 |
| 6 | 470.2–482.3 | 2 |
| 8 | 449.3–653.6 | 3 |
| 9 | 455.7 | 1 |

![CPU fixed-work scaling and guest steal](../profiles/figures/cpu-scaling.svg)

8 workerで1 workerの中央値に対し2.8–4.0×程度。4 workerの速い回は8 workerに匹敵した。6/8/9 workerの差は単発タイミングの変動と混じるので、これだけで最適worker数を決定できない。CPU共有・時間割当の変動、実周波数、実コア/SMT構造の影響が候補。特に0.15–0.51秒のfixed-work試験は短く、長時間の保証性能を意味しない。

今後は固定worker数（4/6/8）ごとに短いFMA・帯域probeを複数回、モデルのA/B/C同時間帯比較を複数回、各回のguest steal差分とwall/CPU timeも記録する。これによりベンチ結果の変動から最適化をどこまで分離できるか検証する。

再現: [2秒worker診断](../profiles/cpu_entitlement.cpp)、[FMA work scaling](../profiles/cpu_scaling.cpp)、[steal/CPU time CSV](../profiles/results/cpu-entitlement.csv)、[FMA CSV](../profiles/results/cpu-scaling.csv)、[描画スクリプト](../profiles/plot_cpu_scaling.py)。GCC 14.2、`g++ -O2 -std=c++20 -pthread cpu_entitlement.cpp -o cpu-entitlement`、`g++ -O3 -march=native -mprefer-vector-width=512 -fopenmp cpu_scaling.cpp -o cpu-scaling`。後者は `OMP_NUM_THREADS=9 OMP_DYNAMIC=FALSE OMP_PROC_BIND=true ./cpu-scaling`。合成benchmarkのみで使ったコンパイラflagは、DiTの厳密出力を保つ本体のflagsと区別する。


## 8. Latest 30-second and long-window measurements

The [sprint summary](sprint-2026-12-25.md#更新後の性能上の見通し推定) updates the stage-specific logical bandwidth/nominal projection throughput using real 30-second and 89.24-second application timings. Do not use earlier 9.90 GB/s as the latest measured logical forward rate: newer two F4 application runs give 22.40–23.34 GB/s forward-only, with unchanged GGML LM. F4 changes the VAE arithmetic count; direct dense-equivalent FLOP/s is not executed FP32 throughput.
