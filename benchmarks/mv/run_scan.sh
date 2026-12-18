#!/bin/bash
# Run a list of jobs sequentially, each capped in memory (28 GB) and time. Usage: run_scan.sh jobs.txt [time_limit_s]
# jobs.txt lines:  <hlike|helike> <layouts: 4c,2q,1bq> <Z> <prec>      (comment lines start with #)
# Appends one row per run to benchmarks/mv/results/scan.csv (the drivers write it; failures are written here).
R="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$R" || exit 1
export MWFILTERS_DIR="$R/share/mwfilters" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" RESULT_CSV="${RESULT_CSV:-$R/benchmarks/mv/results/scan.csv}"
LIM="${2:-7200}"
binof() { case "$1_$2" in hlike_4c) echo b0_hlike;; hlike_2q) echo b_qq_hlike;; hlike_1bq) echo b_mv_hlike;; helike_4c) echo b0_helike;; helike_2q) echo b_qq_helike;; helike_1bq) echo b_mv_helike;; esac; }
while read -r sys lays Z prec; do
  case "$sys" in ''|\#*) continue;; esac
  for lay in ${lays//,/ }; do
    b=$(binof "$sys" "$lay")
    log="${LOGDIR:-benchmarks/mv/results/logs}/${sys}_${lay}_Z${Z}_p${prec}.log"
    if [ "$sys" = hlike ]; then args="$Z $prec 7"; else args="$Z $prec 7 30"; fi
    t0=$(date +%s)
    out=$( { caffeinate -i tools/run_capped.sh -m 28 -- perl -e 'alarm shift; exec @ARGV' "$LIM" build_omp/bin/$b $args < /dev/null > "$log" 2>"$log.err"; } 2>&1 ; tail -n 1 "$log.err")
    ec=$?
    peak=$(echo "$out" | sed -n 's/.*peak RSS \([0-9]*\) MB.*exit \([0-9]*\), killed=\([0-9]*\).*/\1 \2 \3/p')
    set -- $peak
    pk=${1:-0}; code=${2:-99}; kil=${3:-0}
    wall=$(( $(date +%s) - t0 ))
    if ! grep -q "^RESULT" "$log"; then
      st=crash; [ "$kil" = 1 ] && st=killed; [ "$code" = 142 ] && st=timeout
      [ ! -f "$RESULT_CSV" ] && echo "system,Z,layout,prec,k,iters,eps,etot,cpu_s,cpu_per_iter,wall_s,rss_mb,nodes,sizeKB,status,note" > "$RESULT_CSV"
      echo "$sys,$Z,$lay,$prec,7,0,0,0,0,0,$wall,$pk,0,0,$st,exit $code" >> "$RESULT_CSV"
    fi
    echo "$(date +%H:%M:%S) $sys $lay Z=$Z prec=$prec wall=${wall}s peak=${pk}MB exit=$code killed=$kil"
  done
done < "$1"
