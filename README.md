# gpu-levenshtein

Exact all-pairs Levenshtein in CUDA, on the [bddicken/languages](https://github.com/bddicken/languages) word list (72 words, 2,556 pairs).

```
./run.sh [batches=64] [runs=10000]   # needs nvcc and curl
```

Median time per batch, RTX 4060 Ti, strings in host RAM to distances in host RAM:

| | 64 batches | 256 batches |
|---|---|---|
| `lev_gpu.cu`, every cell computed | 5.08 µs | 4.42 µs |
| `lev_gpu_striped.cu`, closed form for single-letter words | 4.23 µs | 3.49 µs |

These are amortized: a single batch on its own takes far longer (about 167 and 210 µs). All batches in a call must have the same word lengths.
