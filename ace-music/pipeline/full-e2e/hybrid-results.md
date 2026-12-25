# 実用構成の確認：DiTを前版に固定＋新VAE

比較する両側のsynthバイナリとDiTカーネル設定は同一（数値JSONに指紋）。異なるのはVAEバイナリとVAE設定で、前版4帯から新しい二次元分割＋arenaへ。全テキスト→30.00秒WAVを各1本。両側とも元のPlan・750コード・96,000個のlatentを再現し、同383/16のfloat PCMも全バイト一致。

|範囲|旧anchor wall|hybrid wall|wall比（旧/新）|旧 CPU秒|新 CPU秒|
|---|---:|---:|---:|---:|---:|
|全体|219.47|198.75|1.104×|1498.90|1395.17|
|Plan|19.77|21.47|0.921×|153.82|165.93|
|Music|51.47|48.52|1.061×|404.39|382.01|
|DiT|61.74|55.19|1.119×|438.34|398.39|
|VAE (process + format)|74.69|60.90|1.227×|477.34|424.34|
|Process / load / other|11.78|12.67|0.930×|25.01|24.49|

|試行|全体guest steal|全体peak GiB|VAE peak GiB|VAE minor faults|VAE system CPU秒|
|---|---:|---:|---:|---:|---:|
|旧anchor|9.21%|3.678|2.617|10072002|49.02|
|hybrid|7.06%|3.694|1.955|229341|2.41|

変えなかったLM/DiTのwallもVM負荷で動くので、全体の単発比をVAE改良の効果と断定しない。375KBのlatentが同じだけではなく、最終float PCMまで比較した。VAE出力の精度とメモリ削減を重視し、DiTの新しい分岐を採用する理由がない場合の再現構成。

再現時は以前のall-on DiTソースと原GGML LMのアプリを使用し、公開スクリプトに `--verified-dit-v1 --verified-arena1280 --chunk 383 --head direct --trim off` と同タイル参照を指定。[実測JSON](hybrid-30s.json) · [C/anchor/Dの比較](final-results.md)。
