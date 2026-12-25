# FP32 vector write-first allocator audit

A potential regression in phase4's optional F32 allocator: function-local
static environment flags inside `construct(U*)` require guard checks
per default-constructed element. The prior native binary has 244
disassembly references to these guards (not a dynamic instruction
count). Compare standard std::vector, previous guarded allocator, and
startup-global immutable options (same semantics, no per-element guard).

Synthetic allocate/overwrite only, no model data. Each call creates 32
vectors of 2,097,152 FP32 values and writes every element. Eight
rotating-order rounds, discard first, 7 measured calls/allocator.
One thread; process CPU time and wall, checksum checked (496). Default
zero and write-first modes are separate fresh processes; never read
uninitialized values. No music generation or output arrays.

| Mode | std::vector CPU | Guarded CPU | Startup options CPU |
|---|---:|---:|---:|
| Default zero | 22.470ms | 75.689ms | 22.823ms |
| Write-first | 22.682ms | 84.187ms | 11.644ms |

Guarded allocator is 3.37× slower than standard in zero mode and 3.71×
slower in write-first. Startup options restore near standard default
zero performance and actually skip initialization in write-first
(~1.95× vs standard allocation/overwrite). Guest steal 1.1–1.3%.
This is an isolated synthetic result, not proof of full DiT causality
or whole-graph speedup. The startup-global allocator still needs full
model NaN poison exactness and matched fresh inference performance
before production adoption. Optional pool settings unchanged.

Build GCC14.2 Linux x86-64:
```sh
flock /tmp/ace-bench.lock -c 'g++ -O3 -march=native -std=c++17 bench.cpp -o bench'
python monitor.py allocator-zero results/allocator-zero -- ./bench
python monitor.py allocator-nozero results/allocator-nozero -- env DIT_NOZERO_F32=1 ./bench
```
Each monitor acquires the shared lock individually. `bench.cpp` uses
synthetic finite buffers only; both headers are implementation variants.
The nozero flag is process-fixed and tested by presence; unset rather
than setting to 0.
