#!/bin/bash
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4
[ -f benchmarks/mv/results/v3_gate/PASSED ] || benchmarks/mv/gate_v3.sh > benchmarks/mv/results/v3_gate/gate_run.log 2>&1
benchmarks/mv/campaign.sh
