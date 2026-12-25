# ACE Music DSpark CPU diagnostic (experimental)

ACE Music https://acemusic.ai. New code uses the host repository's MIT
license. The original model checkpoints have a separate community license;
see the [official checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
No model files or audio/latent/token fixtures are distributed here.

## Why DSpark

The official Flash release includes a 5-layer DSpark drafter which proposes
up to eight music-code tokens in one noncausal block, assisted by a low-rank
Markov head. The target consumes the anchor plus proposed block and returns
one logit row per position. A correct verifier accepts a prefix using
`min(1,p(d)/q(d))`, samples the residual `max(p-q,0)` on first rejection,
and otherwise samples a bonus token from the final target row. The anchor
and accepted prefix remain in the target cache. All later recurrent and
attention states must be discarded. The target's model precision is not
changed. The sampling law does not require the draft proposal q to match
the original BF16 model, only that it equals the distribution from which
the proposed token was actually drawn.

Primary references (release code at commit
`840c082d0f9c53a785735e54371d50db2eafe76a`):
- [DSpark checkpoint](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main/drafter)
- [draft architecture](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/acemusic/backend/pytorch/nanovllm/dspark.py)
- [rejection algorithm and feature taps](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/acemusic/backend/pytorch/nanovllm/speculative.py)
- [tied-table reduction](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/acemusic/backend/pytorch/lm_reduce_drafter.py)
- [release performance overview](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/840c082d0f9c53a785735e54371d50db2eafe76a/docs/HOW_IT_WORKS.md)

## Artifacts and experiment

The full drafter safetensors is 3,112,621,250 bytes. Most of it duplicates
the target input/output embedding tables; the release code explicitly
checks that they equal the tied target table. A CPU diagnostic can share
the existing Q5_K_M target table and keep only the BF16 trunk and
music-stage rows of the two rank-256 Markov tables. `fetch_draft.py`
downloads and checks each exact HTTP206 range, then creates a raw local
weight file plus an independent tensor index (GGML dimension order).
The selected payload is **557,930,496 bytes / 532.08 MiB**, reducing the
storage by ~82.1%. The local provenance file has a payload SHA256 and row
ranges. The source checkpoint is not modified.

The target is the existing 24-physical-layer, 32-visit looped Q5_K_M native
LM, with additional full batched logits, five post-residual taps at visits
1/6/23/26/29, and per-token causal GDN snapshots. Attention KV truncation,
GDN delta recurrence and depthwise-convolution tail restoration are
implemented. Snapshot rollback keeps exactly the anchor + accepted tokens.
The same target implementation and packed weights are used by the
sequential and verification modes.

The draft computes the real release checkpoint's 5 x 2048 feature
projection, five independent features-to-KV mappings, full-head RoPE and
grouped query attention over feature history plus the anchor key, SwiGLU
blocks, tied music head and Markov-conditioned proposal distributions.
AVX512 BF16 dot products accumulate FP32, then selected outputs are
BF16-rounded. Reuse of the *quantized* target table and native CPU
arithmetic means q is an approximation of official BF16 drafter q. It
must not be described as bit-identical official draft behavior.
No target weight precision is reduced.

The audit uses an existing 234-token prefix plus teacher-forced fixture
music-stage IDs. At each independent held-out context, it runs actual
draft candidate selection, target verification on the proposed branch,
effective rejection/correction, target cache rollback and draft feature
append. The sampled distribution is temperature=1, top-k=100,
top-p=.95, frequency-based repetition penalty=1.2 over 50 stage tokens;
allowed vocabulary consists of 32768 music tokens + EOS + IM_END.
Target/draft use the exact same recipe and history in the branch. RNG is
not the original Philox sequence; distributional equality is the goal,
not seed-stream equality. Greedy mode is a separate diagnostic.
We check the rejection law with a small finite example and verify target
rollback numerically. Actual proposals and residual draws are never
saved. Context progression uses only the existing fixture, not sampled
tokens; thus this is an **independent-context audit, not an end-to-end
free-running speedup measurement**. Production control flow, especially
EOS/turnover, is outside this audit.

## Running

Build on the same supported AVX512/VNNI/BF16 CPU:
```sh
g++ -O3 -march=native -std=gnu++17 -fopenmp target_verify.cpp -o target-verify
g++ -O3 -march=native -std=gnu++17 -fopenmp rollback_check.cpp -o rollback-check
g++ -O3 -march=native -std=gnu++17 -fopenmp draft_audit.cpp -o draft-audit
python fetch_draft.py draft-local
```
The script requires at least 1 GiB of spare disk beyond the selected
payload, validates all HTTP206 ranges, refuses an unexpectedly large
response and resumes only at completed range boundaries from this same
source. Do not copy download headers; they may contain temporary URLs.
Checkpoint/index/fixture files come from the existing native runtime
benchmark. `run_diagnostics.sh` sets the CPU worker and affinity policy,
uses the shared lock-aware `monitor.py`, and runs the rollback check,
64-step known-future batch upper-bound, and real 12-context sampled audits.
Its default paths are relative to the original research tree; override
TARGET/IDX/IDS/DRAFT/DIDX/MONITOR as necessary. The script stores private
logit arrays locally for parity tests, never add them to version control.
`summarize.py` emits numeric aggregate metrics only.

## Performance interpretation

For round cost `C=draft+verification+sampling+rollback+append` and native
sequential rate `R`, break-even requires mean accepted drafts
`E[A] > C*R-1`. Effective tokens per round is `A+1`, including the
bonus/correction. An independent fixture cache copy and advance overhead
is separately measured; neither is required by a genuine free-running
decoder with in-place rollback. Comparing a block of known future IDs to
sequential without paying the draft/rejection cost is only an optimistic
upper bound. VM steal and cache-warm variation are included in the
monitored logs. Do not use the official M5 Max reported speedup as
evidence for this CPU.

## Measured results (Dot CPU VM, 8 workers)

The selected 532 MiB payload was fetched and verified, official HF repository
commit `24af681c6be59f85cca8213a898de2e0b854ea04`, selected payload SHA256
`7c35c00e50c5b4fc807fc9adc4527e65fe3993cea3da1c2d4501aaa599f3fef9`.
The VM had 9.7 GiB RAM. All model inference and compilation used a shared
exclusive benchmark lock. Guest CPU steal was about 7–9% in these
initial trials, and repeated runs are not guaranteed to have the same
host CPU allocation.

Target known-future verification, 234-prefix + 64 held-out tokens,
32,801 scored rows, same Q5_K_M weights, 8 workers:

| Verification width | Decode time | Tokens/s | Relative | Max abs logit error vs sequential |
|---:|---:|---:|---:|---:|
| 1 | 4.025 s | 15.902 | 1.00× | 0 |
| 4 | 1.496 s | 42.783 | 2.69× | 0 |
| 8 | 1.176 s | 54.417 | 3.42× | 0 |

All 65 × 32,801 logits also match the old native sequential dump
bit-for-bit. Widths 4 and 8 additionally capture taps and rollback
snapshots. Peak RSS = 2.01, 2.10 and 2.20 GiB respectively. This is a
verification upper bound, not an actual speculative speedup.
Rollback check compared each commit boundary 1–4 after one batched
4-token block; all logits, five hidden taps, and each next-token logit
were exactly equal. On real drafted candidates (tiled variant K4), the
batched vs sequential logits/taps and rejection-corrected next-token
logits were also exact, including the rejected branch.

Real DSpark proposals with official release's shifted RMSNorm interpretation:

| Draft count | Recipe | Accepted draft tokens (prefix) / proposed tokens | Mean first p/q overlap | All equivalent tok/s | Warm equivalent tok/s* |
|---:|---|---:|---:|---:|---:|
| 2 | sampled | 1 / 24 | 0.16915 | 8.01 | 8.26 |
| 4 | sampled | 3 / 48 | 0.16915 | 6.08 | 9.08 |
| 8 | sampled | 3 / 96 | 0.16915 | 5.87 | 6.62 |
| 4 | greedy | 1 / 48 | 0.16915 | 6.45 | 7.15 |
| 4 | sampled, tiled BF16 | 3 / 48 | 0.16915 | 7.32 | 8.29 |

*Warm excludes the first round for every audit, not just slow rounds.
Each audit uses the same 12 independently evaluated fixture contexts
and seed 42. In K4 sampled, the warm mean round cost ≈0.140 s and
mean accepted count ≈0.273; break-even requires ≈1.23 accepted tokens
per round at 15.902 tok/s sequential. The first-round cold mmap and
weight packing make K4 overall worse. Peak RSS for all audits ~2.6–2.8 GiB.
The default drafter does run on this VM without full artifact duplication,
but it **does not accelerate this Q5_K_M target under these measured
contexts**. High batched verification throughput is necessary but not
sufficient: the low proposal agreement dominates. The sample is small
and only one music-stage fixture; acceptance cannot be generalized to
all tracks/stages.

Optional `DRAFT_TILE_BF16=1` reuses weight vectors across multiple
activation columns with AVX512 BF16. This variant reproduced the observed
first-step overlap and acceptance counts exactly, but warm full-round
performance did not improve reliably. Cold draft prefill in the two runs
differed (370 to 139 ms); the VM is variable, not a controlled speedup
claim. `AUDIT_CHECK=1` checks the first actual proposed branch and the
corrected next token against sequential evaluation. Its extra verification
is explicitly excluded from measured proposal-round stage times.

### Proposal-only RMSNorm convention experiment

The release drafter config calls its architecture `Qwen3DSparkModel`;
its serialized hidden/input/post-attention norm weights are near one (for
example means 0.9925/0.8944/0.7410 on selected tensors), while the official
nanovllm DSpark implementation imports a Qwen3.5 RMSNorm that adds one.
A numerical observation alone does not establish a release bug: it may
reflect the model's training, export, or backend choice. As a proposal-only
experiment, `DRAFT_UNSHIFTED_NORM=1` uses the stored weights directly.
This changes only q, not p or the target cache and is mathematically
allowed by rejection sampling. On the same initial 12 held-out contexts,
K4 sampled acceptance improved from 3/48 to 11/48, first-step p/q overlap
0.16915 to 0.62229, first-step argmax matches 1/12 to 4/12. Actual proposed
batch and rollback-corrected next logits were still bit-for-bit equal to
target sequential evaluation. The timed run had 12.63% guest steal and
large per-round wall-time outliers (several >0.5 s), so its measured 6.34
tok/s all / 6.67 warm is not a speedup and is not directly comparable to
the earlier 7–9% steal runs. Repeating on broader fixed contexts and
shorter blocks helps assess feasibility without overstating this result.

### Broader held-out follow-up and conclusion

A bounded second screen used 32 fixture contexts (stride 16, seed123,
same starting prefix), covering 496 positions after the existing prefix.
The proposal-only unshifted norm flag was enabled, tiled kernel disabled.
Two 128-step same-fixture sequential baselines bracketed the audits:
13.798 and 15.602 tok/s, arithmetic mean 14.700 tok/s. VM steal differed
(16.71% and 9.53%, respectively). Both repeated baseline logit outputs
match the previous native reference exactly.

| Unshifted draft count | Accepted / proposed | Mean accepted / round | First overlap | All equiv. tok/s | Warm equiv. tok/s | Median / p95 round (ms) | Guest steal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23 / 32 | 0.719 | 0.58078 | 11.48 | 12.17 | 116.7 / 257.5 | 9.77% |
| 2 | 36 / 64 | 1.125 | 0.58078 | 8.63 | 8.63 | 165.0 / 632.6 | 11.80% |
| 4 | 32 / 128 | 1.000 | 0.58078 | 9.22 | 10.24 | 172.2 / 349.8 | 13.73% |

Even with much better proposal agreement, none demonstrated a wall-time
speedup versus either matched control (the best audit warm rate is
12.17 tok/s, and matched sequential controls are 13.80–15.60 tok/s).
The K1 mean warm cost implies a required mean accepted count of 1.07
against the bracketed mean baseline; K1 can accept at most one token.
K2 and K4 need ≈2.63 and ≈1.87 accepted tokens per round under their
measured warm timing, compared to the observed warm prefix acceptance.
The wide audits had variable wall-time tails and are still only one
fixture, so this is not a universal limit or a controlled claim that
the official draft cannot help on faster hardware. It does justify
retaining sequential native decoding as the default on this VM for now.
The exact batched target verifier/rollback primitives are reusable and
worth keeping for future better drafters or more effective batching
kernels. The strongest empirical lesson is that the proposal's norm
convention can dominate the acceptance profile; changing q is safe
under correctly implemented rejection sampling, but it is not enough
by itself to overcome draft/verification overhead in these trials.
