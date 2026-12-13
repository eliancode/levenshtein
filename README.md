# gpu-levenshtein

Exact all-pairs Levenshtein in CUDA, on the [bddicken/languages](https://github.com/bddicken/languages) word list (72 words, 2,556 pairs).

```
./run.sh [batches=64] [runs=10000]   # needs nvcc and curl
```

Median time per batch at 64 batches, RTX 4060 Ti, strings in host RAM to distances in host RAM:

| | |
|---|---|
| `lev_gpu.cu`, every cell computed | 5.08 µs |
| `lev_gpu_shortcuts.cu`, closed form for single-letter words, skips cells no best path can reach | 3.96 µs |

These are amortized: a single batch on its own takes far longer (about 170 and 190 µs). All batches in a call must have the same word lengths.
