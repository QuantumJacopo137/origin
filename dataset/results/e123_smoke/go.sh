#!/bin/bash
cd "$(dirname "$0")/../../../.."
D=benchmarks/mv/results/e123_smoke
export MWFILTERS_DIR="$PWD/share/mwfilters" OMP_NUM_THREADS=4 RESULT_CSV="$PWD/$D/smoke.csv" REPEAT=1
run() { sys=$1; Z=$2; drv=$3; pk=$4; tag=$5; mi=60; [ $sys = hlike ] && mi=40
  E123_TRACE="$PWD/$D/trace_${sys}_Z${Z}_$tag.csv" RUN_KEY=smoke_${sys}_Z${Z}_$tag SYSTEM=$sys MAXIT=$mi PACKING=$pk \
   tools/run_capped.sh -m 28 -t 900 -- build_omp/bin/$drv $Z 1e-3 7 $mi < /dev/null > $D/${sys}_Z${Z}_$tag.log 2> $D/${sys}_Z${Z}_$tag.err; }
run hlike 1 b4c_cf "" CF-4c; run hlike 1 b_qq_gen "" 2q; run hlike 1 b_mv2_belike hestenes 1H
run belike 10 b4c_cf "" CF-4c; run belike 10 b_qq_gen "" 2q; run belike 10 b_mv2_belike hestenes 1H
echo ALLDONE > $D/done.txt
