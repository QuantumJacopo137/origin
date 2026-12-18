#!/bin/bash
# Unattended campaign: wait for the gate, then run the whole manifest, then retry failures once. Safe to relaunch (run_v3.sh resumes).
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
L=benchmarks/mv/results/campaign.log
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" ALLOW_DIRTY=1
echo "$(date) campaign start" >> $L
[ -f benchmarks/mv/results/v3_gate/PASSED ] || { echo "$(date) gate not passed: stop" >> $L; exit 2; }
benchmarks/mv/run_v3.sh >> $L 2>&1
echo "$(date) pass 1 done, retrying failures" >> $L
RETRY_FAILED=1 benchmarks/mv/run_v3.sh >> $L 2>&1
echo "$(date) campaign finished" >> $L
