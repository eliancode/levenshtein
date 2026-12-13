#!/bin/sh
# usage: ./run_cpu.sh [batches] [runs]      (LEV_THREADS=1 for one core)
#        ./run_cpu.sh fuzz [seed] [lists]   checks random word lists against textbook Wagner-Fischer
cd "$(dirname "$0")" || exit 1
CXX="${CXX:-g++}"; FLAGS="-O3 -std=c++20 -march=native -Isrc"
[ -s words.txt ] || curl -fsSL -o words.txt https://raw.githubusercontent.com/bddicken/languages/48fce55eef1aab3d88cbc969ae0824d6fca31fcc/levenshtein/levenshtein-words.txt || exit 1
python3 src/gen_cpu_kernels.py > cpu_kernels.S || exit 1
main=bench; [ "$1" = fuzz ] && main=fuzz && shift
for v in full:0 shortcuts:1; do
  bin="${main}_cpu_${v%%:*}"
  "$CXX" $FLAGS -DSHORTCUTS="${v#*:}" src/lev_cpu.cpp "src/${main}_cpu.cpp" cpu_kernels.S -pthread -o "$bin" || exit 1
  echo "== ${v%%:*}"
  if [ $main = fuzz ]; then "./$bin" "${1:-1}" "${2:-300}" || exit 1
  else "./$bin" words.txt "${1:-64}" "${2:-10000}" || exit 1; fi
done
