These programs are optional measured experimental kernels. Run from the release root. Only the default in the root native runtime is the recommended graph.

- final-tune.cpp: exact output-lane vs token-lane group/tile sweeps; command takes model, model.idx, full matrix name, T, threads.
- pair-tune.cpp: exact fused gate/up M/K/T sweep; takes model, model.idx, T, threads.
- scan-test.cpp: exact old state-row vs new state-value scan with deterministic random tensors; T, threads.
- norm-test.cpp: F64 exact round-check vs scalar order, deterministic wide-range positive square sums.
- i16-test.cpp: pre-scaled signed int16 exact VNNI16 experiment; same model, index, matrix, T, threads as final-tune.
- tile4x4.cpp: exact 4 token × 4 output ZMM layout; same CLI.
- tune.cpp + variants/*.hpp: historical output-lane kernels before mixed orientation. Compile with -DDIT_MAT_HEADER='"variants/mat-opt1.hpp"' (or mat-opt2.hpp, mat-v3.hpp). Historical benchmark raw timing logs in results reflect their original sweep grids; this convenience sweep uses the latest reduced grid.

Build with g++ -O3 -march=native -std=c++17 -fopenmp experiments/PROGRAM.cpp -o PROGRAM. Set DIT_TURN=0 when comparing output-lane-only versions. All benchmark inputs are actual selected stored matrices and synthetic deterministic activation tensors, except scan/norm which use synthetic arrays only. No audio generation.
