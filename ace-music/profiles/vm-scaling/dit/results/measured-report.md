## Measured results

18 completed independent processes; 36 warm velocity evaluations. Exact matching output hashes for 18/18 processes. The counts in the table explicitly indicate the number of complete processes (an incomplete sweep is provisional).

| Backend | Workers | N processes | Warm median s (range) | Warm child CPU eq | Warm accounted CPU s | Warm guest steal % (range) | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref | 4 | 2 | 6.829 (6.513–7.014) | 3.93 | 26.39 | 4.7 (4.0–8.0) | 3.51 |
| ref | 6 | 2 | 5.156 (4.965–5.303) | 5.95 | 30.65 | 5.7 (4.3–6.4) | 3.51 |
| ref | 8 | 2 | 4.150 (3.968–5.627) | 7.87 | 32.62 | 7.2 (5.6–15.1) | 3.51 |
| strict | 4 | 2 | 7.713 (5.432–7.887) | 3.52 | 27.12 | 3.5 (3.1–3.8) | 3.40 |
| strict | 6 | 2 | 5.906 (5.837–6.095) | 5.55 | 33.28 | 6.2 (4.6–7.1) | 3.37 |
| strict | 8 | 2 | 4.925 (4.466–5.479) | 7.32 | 36.43 | 9.0 (6.5–11.3) | 3.38 |
| ultra | 4 | 2 | 5.849 (5.566–6.184) | 3.60 | 21.06 | 3.2 (2.5–3.8) | 3.54 |
| ultra | 6 | 2 | 4.634 (4.345–4.956) | 5.51 | 25.30 | 6.7 (5.6–8.4) | 3.53 |
| ultra | 8 | 2 | 3.686 (3.359–4.051) | 7.57 | 27.91 | 7.2 (6.2–8.6) | 3.54 |

### Native wall time composition

| Backend | Workers | Median mat s | Median non-mat s | Cold median s | Whole-process median s |
|---|---:|---:|---:|---:|---:|
| strict | 4 | 5.941 | 1.770 | 14.248 | 31.714 |
| strict | 6 | 4.397 | 1.540 | 10.053 | 24.100 |
| strict | 8 | 3.670 | 1.284 | 7.360 | 19.247 |
| ultra | 4 | 4.099 | 1.750 | 9.722 | 23.900 |
| ultra | 6 | 3.248 | 1.386 | 9.414 | 20.691 |
| ultra | 8 | 2.522 | 1.163 | 8.079 | 17.687 |

The mat and non-mat medians are computed independently; their sum need not equal the total median. Non-mat includes activation quantization/sharing and other graph work outside the mat timer, not just attention or thread overhead.

### Matched-worker backend comparisons

| Workers | GGML median s | Strict median s | Ultra median s | GGML / Ultra | Strict / Ultra |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 6.829 | 7.713 | 5.849 | 1.17× | 1.32× |
| 6 | 5.156 | 5.906 | 4.634 | 1.11× | 1.27× |
| 8 | 4.150 | 4.925 | 3.686 | 1.13× | 1.34× |

### Scaling within each implementation

| Backend | 4 → 6 speedup | 4 → 8 speedup | 6 → 8 speedup | 8/4 warm CPU-s ratio |
|---|---:|---:|---:|---:|
| ref | 1.32× | 1.65× | 1.24× | 1.24× |
| strict | 1.31× | 1.57× | 1.20× | 1.34× |
| ultra | 1.26× | 1.59× | 1.26× | 1.33× |

### Process and guest variation

Whole-process guest aggregate steal ranged 2.88–8.93%; warm intervals 2.47–15.10%. Median absolute difference between sampled boundary interval and command-reported warm time 1.29 ms; maximum 7.05 ms.

Per-vCPU guest steal can be inspected in the raw monitor and boundary JSON. Because workers are unpinned, aggregate steal cannot be attributed to individual requests. CPU-equivalent accounting and CPU-second totals give complementary evidence of active resource use, but do not measure instruction count or clock frequency.
