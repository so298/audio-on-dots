# Native LM: real generation ABBA

同じテキストとseed=42を入れ、毎回Planから書き直して音響コードを生成する。コードも計画も入力しない。前回の参照結果を開くのは生成終了後。4回とも参照nativeとPlanおよび全727コードが一致した。30秒の要求に対し29.08秒分で自発終了。DiT、VAE、音声出力を省いた**LM限定の実生成**で、teacher-forced replayや30秒E2Eではない。

|順|interleaved|Plan wall|Music wall|Music CPU秒|Music steal|LM全処理 wall|LM全処理 CPU秒|
|---:|---|---:|---:|---:|---:|---:|---:|
|1|OFF|22.95|50.30|395.16|9.71%|74.93|572.24|
|2|ON|17.00|38.67|306.27|7.38%|57.51|441.21|
|3|ON|17.12|41.24|318.59|8.02%|59.86|453.45|
|4|OFF|19.38|51.62|400.99|9.18%|72.94|553.22|

OFF 2回平均 / ON 2回平均（1より大きければONが速い）：

|範囲|wall比|CPU秒比|
|---|---:|---:|
|Plan|1.241×|1.222×|
|Music|1.275×|1.274×|
|Music forward only|1.290×|1.288×|
|whole LM process|1.260×|1.258×|

OFF/ON/ON/OFFの順に別プロセスを起動し、各実行ごとに共有ロックを解放。他の実験やホストの負荷は間に変化し得る。各2回の記述統計で、比をハードウェア限界や一般的保証とは解釈しない。nativeとGGMLの数値差は別問題。[同じネイティブON/OFFの実E2E](native-results.md)と[全測定の数値](lm-only-abba.json)。

![Actual LM measured ABBA](lm-only-abba.svg)
