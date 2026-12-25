# Exploratory FP32 Winograd and activation-buffer reuse

**Not the recommended default.** Apply the patch to a clean worktree of the original public native decoder at commit `2e7a7e4` (not over the newer standalone head or crop modifications). It includes an earlier experimental spelling `NATIVE_HEAD=1` instead of the recommended path's `NATIVE_HEAD=direct`. The other graph math, F32 oneDNN accumulation on ordinary ops, and FP16-roundtrip weight staging are unchanged. Existing model weights are required separately.

```sh
git apply winograd-v4.patch
cd ace-music/native && make native-fast
OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OPENBLAS_NUM_THREADS=1 \
NATIVE_CHUNK=200 NATIVE_OVERLAP=16 NATIVE_HEAD=1 NATIVE_WINO=23456 \
NATIVE_WINO_PHASE=23456 NATIVE_POOL_MIB=512 PROFILE_OPS=1 \
./native-fast "$MODEL" "$IDX" "$LATENT" /tmp/out.f32 200 1
```

Ordinary 3×3 convolution applies separable F(2×2,3×3) transforms before FP32 SGEMM, using 16 channel-matrix products per output tile instead of 36. The upsampling path's spatially reversed phase kernels are 3×2 correlations after packing. Their separable F(2,3)×F(2,2) transform needs 12 products instead of 24. The time-domain transforms, temporary reads/writes and GEMM packing are real costs. Weight transforms are cached, and the optional capped byte buffer pool targets activation allocation churn. Inputs and final outputs stay in NHWC layout.

The sum of all full-stage components was **30.00 s** on the 8 s existing latent; 2.58 s was lazy preparation; guest steal 17.56%. Compared to native oneDNN output, max 1 PCM16 LSB and SNR 98.07 dB. Distinct direct-head oneDNN-core trials varied widely with VM scheduling; the single transformed run does **not** establish a robust total speedup. The contributions of the pool, the two Winograd variations and scheduling are not separated. Do not promote on the basis of nominal FMA reductions.
