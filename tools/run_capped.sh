#!/bin/bash
# Run a command, watch the RSS of the whole process tree, kill it above a memory cap or after a wall-time limit.
# Usage: tools/run_capped.sh [-m GB] [-t SECONDS] -- cmd args...   (default cap 50 GB, no time limit)
# Exit code: the command's, 137 if killed by the memory cap, 124 if killed by the time limit.
cap_gb=50
limit_s=0
while [ "$1" = "-m" ] || [ "$1" = "-t" ]; do
    if [ "$1" = "-m" ]; then cap_gb=$2; else limit_s=$2; fi
    shift 2
done
[ "$1" = "--" ] && shift
cap_kb=$((cap_gb * 1024 * 1024))
"$@" &
pid=$!
peak=0
killed=0
timed_out=0
t_start=$SECONDS
descendants() { local p; for p in $(pgrep -P "$1"); do echo "$p"; descendants "$p"; done; }
while kill -0 "$pid" 2>/dev/null; do
    pids="$pid $(descendants "$pid")"
    rss=$(ps -o rss= -p $(echo $pids | tr ' ' ',') 2>/dev/null | awk '{s+=$1} END {print s+0}')
    [ "$rss" -gt "$peak" ] && peak=$rss
    if [ "$rss" -gt "$cap_kb" ]; then
        echo "run_capped: RSS ${rss} kB > cap ${cap_gb} GB, killing" >&2
        kill -9 $pids 2>/dev/null; killed=1; break
    fi
    if [ "$limit_s" -gt 0 ] && [ $((SECONDS - t_start)) -gt "$limit_s" ]; then
        echo "run_capped: wall time above ${limit_s} s, killing" >&2
        kill -9 $pids 2>/dev/null; timed_out=1; break
    fi
    sleep 0.5
done
wait "$pid" 2>/dev/null; rc=$?
echo "run_capped: peak RSS $((peak / 1024)) MB (cap ${cap_gb} GB), exit ${rc}, killed=${killed}, timeout=${timed_out}" >&2
[ "$killed" = 1 ] && exit 137
[ "$timed_out" = 1 ] && exit 124
exit $rc
