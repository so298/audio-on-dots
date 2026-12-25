# Exact tied-head prefix packing reuse

ACE Music https://acemusic.ai; experimental MIT code, model checkpoint
under separate official Community License. No weights/tokens/audio are
published. This is an optional patch on the immutable verified-v1
interleaved target (or preceding compatible native Packed implementation).

ACE music plan and ABC stages may request row0=0 with nearly equal
scored vocabulary prefix sizes (248,077 and 248,044 in the supported
checkpoint). Native LM previously keyed each packed head by (original
weight pointer, requested rows) and allocated two almost-identical
Q6_K matrices. Optional LM_HEAD_REUSE=1 searches for an already packed
superset with the same original head start pointer, only for row0=0.
The packed output kernel visits only ceil(requested_rows/16) tiles and
masks its final requested tile normally. No output row interacts with
another, and no model table or requested output head is changed.
Music stage row0=248044 retains a separate projection.

For reproduction copy immutable verified-v1 headers into a fresh
directory and apply both patches:

```sh
patch -p1 < head-reuse-packed.patch
patch -p1 < head-reuse-native.patch
cp head-reuse/head_reuse_test.cpp .
g++ -O3 -march=native -std=gnu++17 -fopenmp head_reuse_test.cpp -o head-reuse-test
# Use same exact authorized GGUF and model index.
env OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 \
  LM_TILE=8 LM_TILE2=1 LM_STREAM=1 ./head-reuse-test "$MODEL" model.idx
env OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE LM_PACKED=1 LM_GROUPED=1 LM_NOZERO=1 \
  LM_TILE=8 LM_TILE2=1 LM_STREAM=1 LM_HEAD_REUSE=1 ./head-reuse-test "$MODEL" model.idx
```
Our tests used a shared exclusive benchmark lock, 8 pinned workers,
actual Q6_K embedding projection, two synthetic hidden-state columns.
No generation or sampling.

| Stage | Packed bytes without reuse | Packed bytes with reuse | Pack seconds without / with |
|---|---:|---:|---:|
| plan | 420,743,680 | 420,743,680 | .35234 / .28651 |
| ABC | 841,433,088 | 420,743,680 | .22055 / 0 |
| music | 897,089,024 | 476,399,616 | .04113 / .01927 |

Total packed head memory reduction **420,689,408 bytes / 401.2 MiB**.
Peak process RSS 1,349,584→938,972 KiB (−401.0 MiB). ABC projection wall
0.23342→0.01110s; duplicate packing avoided, not a per-token projection
speedup. All 496,088 shared prefix FP32 outputs are bit-identical and the
33 control rows shared with music have max abs error 0, and plan/ABC/
music checksums agree across both tests.

This benefits requests that actually visit both plan and ABC stages,
not ABC-disabled requests. If a smaller prefix is packed before a
larger one, a larger pack is still created; this optional patch doesn't
evict the smaller pack. It leaves the default unchanged when the
environment flag is absent.
