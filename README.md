# all-pairs-levenshtein

Exact all-pairs Levenshtein in CUDA and in x86-64 AVX2 assembly, on the [bddicken/languages](https://github.com/bddicken/languages) word list (72 words, 2,556 pairs).

## GPU

```
./run.sh [batches=64] [runs=10000]   # needs nvcc and curl
```

Median time per batch at 64 batches, RTX 4060 Ti, strings in host RAM to distances in host RAM:

| | |
|---|---|
| `lev_gpu.cu`, every cell computed | 5.08 µs |
| `lev_gpu_shortcuts.cu`, closed form for single-letter words, skips cells no best path can reach | 3.96 µs |

These are amortized: a single batch on its own takes far longer (about 170 and 190 µs). All batches in a call must have the same word lengths.

## CPU

```
./run_cpu.sh [batches=64] [runs=10000]   # needs g++ or clang++, python3, curl and an AVX2 CPU
```

Median time per batch, AMD EPYC 3151 (4 cores, Zen 1, shared VM):

| | 4 threads | 1 thread |
|---|---|---|
| `lev_cpu.cpp`, every cell computed | 168 µs | 559 µs |
| `lev_cpu.cpp` with `-DSHORTCUTS=1`, the same two shortcuts | 116 µs | 388 µs |
| [can1357's C++ vectors](https://gist.github.com/can1357/e3ed79b1e56221e1588f693117c8c3c9), as published | | 1,279 µs |
| the same, best lane settings found for this CPU | | 1,150 µs |

These are not amortized: each call handles one batch, with different text from the call before. The two machines differ, so this is not a like-for-like CPU against GPU comparison.

`gen_cpu_kernels.py` writes the inner loops as assembly, with 10 instructions per step instead of the 13 of textbook Myers. `./run_cpu.sh fuzz` checks random word lists against textbook Wagner-Fischer.
