#!/bin/bash
cd "$(dirname "$0")/../../../.."
D=benchmarks/mv/results/e123_smoke
export MWFILTERS_DIR="$PWD/share/mwfilters" OMP_NUM_THREADS=4 RESULT_CSV="$PWD/$D/smoke.csv" REPEAT=1
r() { sys=$1; Z=$2; tag=$3; shift 3; mi=60; [ $sys = hlike ] && mi=40
  env "$@" E123_TRACE="$PWD/$D/trace_${sys}_Z${Z}_$tag.csv" RUN_KEY=smoke_${sys}_Z${Z}_$tag SYSTEM=$sys MAXIT=$mi tools/run_capped.sh -m 28 -t 900 -- build_omp/bin/b4c_cf $Z 1e-3 7 $mi < /dev/null > $D/${sys}_Z${Z}_$tag.log 2> $D/${sys}_Z${Z}_$tag.err; }
r hlike 1 CF-4c-E2 E2_WHOLE_NORM=2; r belike 10 CF-4c-E2 E2_WHOLE_NORM=2
echo ALLDONE > $D/done2.txt
