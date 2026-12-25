# Passive OpenMP worker wait (one trial)

The identical 200-frame input, eight workers, same `NATIVE_HEAD=direct`, FP32 arithmetic and single full window. This trial added `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`. It measured 37.81s, guest steal 21.50%, 4.98 accounted CPU equivalents. The other two direct runs at default wait policy took 32.09s (18.07% steal, 5.11 equivalents) and 42.49s (24.40%, 4.98). All three planar F32 outputs are byte-identical. These observations **do not isolate a benefit** from passive waits: guest availability changed substantially. No new default.
