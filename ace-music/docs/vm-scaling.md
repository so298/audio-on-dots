# 共有VMでの ACE Music 推論スレッド数比較

2026-12-25 (JST)。[vCPU診断](performance-ceilings.md#7-vcpuの割当変動を実測) で観測したsteal timeと性能変動を踏まえ、LM・DiT・VAEを個別に4/6/8 workerで反復した。Intel Xeon Platinum 8573C guest、9 visible vCPU、CPU-only。すべて同じモデル精度・同じ既存入力、共通の `flock /tmp/ace-bench.lock` でこちらのagent間の競合を排除する。ホスト側の負荷は制御不能であり、異なる時刻の比較を厳密な因果効果とはみなさない。

## 1. 結果概要

| Workload / backend | 4 worker | 6 worker | 8 worker | 推奨（観測範囲） |
|---|---:|---:|---:|---|
| LM GGML, 128回, tok/s | 12.17 | 15.31 | 15.51 | CPU節約:6 |
| LM native, 128回, tok/s | 12.53 | 11.71 | **18.55** | latency:8 |
| DiT GGML, S930, warm s | 6.829 | 5.156 | 4.150 | 8 |
| DiT strict native, S930, warm s | 7.713 | 5.906 | 4.925 | 8 |
| DiT Ultra hybrid, S930, warm s | 5.849 | 4.634 | **3.686** | 8 |
| VAE native-fast, 8 s process wall s | 26.303 | 23.341 | **20.127** | 8 |
| VAE native-fast, 30 s process wall s | — | 107.944 | **88.583** | 8 |

LMは128-step、各セル独立2 process、DiTは全18 process×各2 warm call（各セル4 warm latency）中央値、VAE8s各セル2 process、VAE30s各セル1 process。異なる処理の単位やsetup範囲に注意。いずれもモデル重みや歌唱品質を変更していない。

## 2. LM: 749-step実測でのtailとCPU時間

![Long LM replay scaling](../profiles/vm-scaling/lm/plots/lm-long-scaling.svg)

![Per-step long LM latency](../profiles/vm-scaling/lm/plots/lm-long-latency-traces.svg)

| Engine & workers | Decode tok/s median [min,max] | Whole wall s | p50/p95 forward ms | CPU s/forced step* |
|---|---:|---:|---:|---:|
| native 8 | **16.394** [15.072,17.716] | 48.57 | 55.8 / 89.5 | 0.509 |
| GGML 6 | 14.171 [14.140,14.201] | 58.90 | 65.5 / 96.7 | 0.440 |
| GGML 8 | 13.877 [12.837,14.916] | 60.36 | 59.3 / 142.7 | 0.587 |

*CPU timeにはload/prefill等を含む。GPU/DRAMカウンタではない。同一engine・長さでは4/6/8 workerでlogits byte一致。nativeはGGMLとの数値相関0.999355、argmax 703/750であり、両engineのサンプリング結果が同一になる保証はない。実際のsamplingを実行せず固定済みtoken IDを1つずつfeedした。

GGML8の2回のp50は59.2→59.5msとほぼ同じだったが、p95は108.9→174.7ms、遅い5%のstepが消費するforward時間は12.7→20.9%となり、guest全体のstealは8.38→11.38%だった。GGML6はp95 93.9/98.3msと安定。典型速度が優れていても尾の遅延で総時間が逆転する。OpenMPの同期相手が待たされる仮説と整合するが、各workerのscheduler traceがないため機構を断定しない。

GGML6はこの試験でGGML8のおよそ25%少ないCPU秒/tokenで同等以上の平均速度。native8は測定された最大throughput設定だが、まだ音楽コード25 token/sには届かない。LMの速度比較はこのような同一入力・長さ・複数回で行う。

[全ログ・コード・短尺/長尺比較](../profiles/vm-scaling/lm/README.md)

## 3. DiT: Ultraの改善は反復で支持された

![DiT VM worker comparison](../profiles/vm-scaling/dit/results/scaling.svg)

8 worker、各backend2独立process×2 warm call：

| Backend | Warm s median [min,max] | Warm accounted CPU-s median |
|---|---:|---:|
| GGML | 4.150 [3.968,5.627] | 32.615 |
| prior strict | 4.925 [4.466,5.479] | 36.430 |
| Ultra hybrid | **3.686** [3.359,4.051] | **27.915** |

UltraはGGML比1.13×、strict native比1.34×、warm CPU secondsも14.4%/23.4%減少。全18 processでprompt/lyric/velocity配列のhashとサイズ一致。strict→Ultraのmatrix bucket中央値3.670→2.522秒、非matrixは1.284→1.163秒（それぞれ独立中央値）。GPU等を使わず同一VMの同一fixtureで有用なkernel改善が再確認された。ただし当初目標1.5×の安定達成ではなく、flow solver/30秒E2Eへの接続は別途検証が必要。単独velocity測定のCPU秒は実instruction countではなく、周波数・memory stall・スケジューリングの影響を受ける。

GGML8の同一processの連続warm callで4.073→5.627秒と変動し、steal 6.65→15.10%、accounted CPU eq 7.93→7.30だけでなくCPU秒32.27→41.05も増えた。strict4ではstealほぼ同じにもかかわらず7.570→5.432秒に改善した。steal単独では性能予測できない。全warm intervalのguest vCPU別にCPU7の時間加重steal最大9.77%、個別interval最大37.87%。workerはpinしていないため特定vCPUを回避する最適化を測ったわけではない。

使用するならlatency優先の30秒窓はUltra8が有力。6 workerはCPU headroom確保または同時処理とのtradeoffとして候補。[全18 process、36 warm callと追加analysis](../profiles/vm-scaling/dit/README.md)

## 4. VAE: 30秒でも8 workerが優勢

![VAE VM worker comparison](../profiles/figures/vae-vm-scaling.svg)

8秒（200-frame full tile）のmedian 4/6/8=26.30/23.34/20.13秒。30秒（750 frames, tile128/16）6 vs8は107.94 vs88.58秒。8 workerでもstealは高めだったが、並列化の利得が勝った。各長さで全FP32 PCM配列がbyte一致。30秒1回ずつの比較なので再現性の限界がある。8 workersはlatencyに優れている一方、長尺process CPU-s 565.57 vs6 worker 509.54と、CPUリソース効率とのtradeoffがある。

[8/30秒の実測、全生ログと再現手順](../profiles/vm-scaling/vae/README.md)

## 5. 今後の測定

- 全stage一律で4/6に減らすのは不適切。latency重視のnative LM/Ultra DiT/native-fast VAEは8 workerを候補にする。GGML LMだけ6 workersのCPU効率・tailが良好だった。
- 4/6/8のパラメータ、同じプロセスaffinity、OpenMP wait policy、モデルのload/prefill/warm等を明示。LMのみtaskset 0–7、DiT/VAEは0–8 unpinnedであり、別stageのCPU秒を厳密に比較しない。
- Steal/cpu-timeは測定・計算の条件を記録するためで、実コア割当や他ユーザーのCPU使用を逆算するものではない。guest CPU busy ticksとprocess CPU timeは加算・減算できない場合がある。
- [共通monitor.py](../profiles/vm-scaling/monitor.py)は同じVMで重いjobを直列化し、process wall/CPU秒/guest & per-vCPU ticksを記録する。DiTは追加でwarm call境界の測定を実装した。
- 数値は個別stageについての実測。全段のoptimized E2Eではない。native DiTへのflow solver接続と品質確認、およびLMの投機的decodeなどは追加課題。
