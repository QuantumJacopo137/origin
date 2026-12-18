#!/bin/bash
# Self-restarting campaign: keeps calling the resumable runner until no job is left to plan (then one RETRY_FAILED sweep).
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4 ALLOW_DIRTY=1
L=benchmarks/mv/results/campaign.log
left() { DRYRUN=1 "$@" benchmarks/mv/run_v3.sh 2>&1 | grep -c '^plan'; }
for i in $(seq 1 400); do
  [ "$(left env)" = 0 ] && break
  rm -rf benchmarks/mv/results/v3_lock
  echo "$(date) full2 round $i" >> $L
  benchmarks/mv/run_v3.sh >> $L 2>&1
  sleep 20
done
echo "$(date) full2: sweep of failed jobs" >> $L
for i in 1 2 3; do
  rm -rf benchmarks/mv/results/v3_lock
  RETRY_FAILED=1 benchmarks/mv/run_v3.sh >> $L 2>&1
  [ "$(left env RETRY_FAILED=1)" = 0 ] && break
done
echo "$(date) full2: finished" >> $L
