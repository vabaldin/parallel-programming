#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
solver=${1:-build/lab_3/lab3}
repeats=${2:-10}

{
  echo 'points,threads,b,iterations,residual,seconds,max_difference'
  for points in 400 1000 2000 4000; do
    for (( run=0; run<repeats; ++run )); do
      for threads in 0 1 2 3 4; do
        "$solver" "$points" "$threads" --check | tail -n +2
      done
    done
  done
} > lab_3/results/b1.csv

"$solver" 400 4 --values > lab_3/results/profiles.csv
