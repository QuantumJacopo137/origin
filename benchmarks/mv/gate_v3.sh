#!/bin/bash
# Pre-run gate of the v3 campaign. Usage: benchmarks/mv/gate_v3.sh     (takes a few minutes; run it once after every rebuild)
# 1. builds every driver (build.sh)   2. runs the new Catch2 tests (six Phase B tests and the nine packing tests T-P1..T-P9)
# 3. runs the cross-type check: H-like Z=80, He-like Z=2, Be-like Z=4 at 1e-4, all five drivers, every row ok and every type within 1*prec*|E| of CF-4c (about 1 h)
# Only if all pass does it write results/v3_gate/PASSED (= the build stamp); run_v3.sh refuses to start without it.
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
MV=benchmarks/mv; G=$MV/results/v3_gate
mkdir -p "$G"; rm -f "$G/PASSED" "$G/gate.csv"
fail() { echo "gate_v3: FAILED: $1" >&2; exit 1; }
echo "gate_v3: 1/3 build drivers"
$MV/build.sh all || fail "driver build"
STAMP="$(cat build_omp/bin/BUILD_STAMP)"
echo "gate_v3: 2/3 unit tests"
cmake --build build -j --target mrcpp-tests || fail "mrcpp-tests build"
for t in mv_start_embedding mv_qq_parity mv_fierz_tree mv_beta_analytic mv_kramers_gauge mv_tree_saveload mv_cov_pack; do
  (cd build && ctest -R "^$t\$" --output-on-failure) || fail "test $t"
done
echo "gate_v3: 3/3 cross-type check"
export MWFILTERS_DIR="$R/share/mwfilters" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MAXIT=60 RESULT_CSV="$R/$G/gate.csv" REPEAT=1
for cell in "hlike 80" "helike 2" "belike 4"; do
  set -- $cell
  for t in CF-4c 2q 1B 1H 4T-4c; do
    case $t in CF-4c) d=b4c_cf;; 2q) d=b_qq_gen;; 1B|1H) d=b_mv2_belike;; 4T-4c) d=b0_$1;; esac
    mi=60; [ $1 = hlike ] || [ $1 = helike ] && mi=40
    pk=""; [ $t = 1B ] && pk=biquat; [ $t = 1H ] && pk=hestenes
    echo "  $1 Z=$2 $t"
    MAXIT=$mi SYSTEM=$1 PACKING=$pk tools/run_capped.sh -m 28 -t 3600 -- build_omp/bin/$d $2 1e-4 7 $mi < /dev/null > "$G/$1_$t.log" 2> "$G/$1_$t.err" || fail "run $1 $t (see $G/$1_$t.err)"
  done
done
# all rows ok, and every type within 1*prec*|E| of CF-4c in its cell (D5)
awk -F, 'NR>1 { key=$1 "_" $3; e[key, $4]=$12; st[key, $4]=$25; prec=$6; keys[key]=prec }
  END { bad=0
    for (k in keys) { ref=e[k, "CF-4c"]; tol=1*keys[k]*(ref<0?-ref:ref)
      split("CF-4c 2q 1B 1H 4T-4c", T, " ")
      for (i=1;i<=5;i++) { t=T[i]; if (st[k,t]!="ok") { print "not ok: " k " " t " " st[k,t]; bad=1; continue }
        d=e[k,t]-ref; if (d<0) d=-d; if (d>tol) { print "energy mismatch: " k " " t " diff " d " tol " tol; bad=1 } } }
    exit bad }' "$G/gate.csv" || fail "cross-type check (see $G/gate.csv)"
echo "$STAMP" > "$G/PASSED"
echo "gate_v3: PASSED for build $STAMP"
