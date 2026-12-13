#!/bin/sh
# usage: ./run.sh [batches] [runs]
cd "$(dirname "$0")" || exit 1
[ -s words.txt ] || curl -fsSL -o words.txt https://raw.githubusercontent.com/bddicken/languages/48fce55eef1aab3d88cbc969ae0824d6fca31fcc/levenshtein/levenshtein-words.txt || exit 1
for v in full:lev_gpu.cu shortcuts:lev_gpu_shortcuts.cu; do
  nvcc -w -O3 -std=c++20 -arch=native "src/${v#*:}" src/bench_gpu.cpp -o "bench_${v%%:*}" || exit 1
  echo "== ${v%%:*}"; "./bench_${v%%:*}" words.txt "${1:-64}" "${2:-10000}" || exit 1
done
