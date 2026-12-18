#!/bin/bash
# Master runner of the v3 campaign. Resumable: a job whose marker in results/v3_done says ok/fail/killed/timeout is skipped.
# Usage:  benchmarks/mv/run_v3.sh [jobs file]        (default benchmarks/mv/jobs_v3.txt)
# Env:    MAXPRIO=P0..P4 (default P4: run only jobs up to this priority)   OMP_NUM_THREADS (default 4, recorded in every row)
#         DRYRUN=1 (print the plan, run nothing)   LIMIT_S (per-run wall limit, default 14400)   CAP_GB (per-run memory cap, default 28)
#         RETRY_FAILED=1 (re-run every job whose marker is not ok; a crash marker is always retried)   ALLOW_DIRTY=1 (accept a -dirty build)
# Refuses to start unless benchmarks/mv/gate_v3.sh has passed for the current build (marker results/v3_gate/PASSED), the build matches HEAD,
# and the build is not -dirty (unless ALLOW_DIRTY=1).
# A crash is retried once. The analysis keeps one row per key (system, type, Z, prec, repeat, c_light): the LAST one.
# Output: results/v3.csv (one row per run, median-ready), results/v3_logs/<key>.log/.err, results/v3_done/<key> (marker = status),
#         results/v3_trees/ (packed covariants and spinors, only where the job line asks for it with SAVE_PACKED / SAVE_TREES).
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
MV=benchmarks/mv; RES=$MV/results
JOBS="${1:-$MV/jobs_v3.txt}"
MAXPRIO="${MAXPRIO:-P4}"; LIMIT_S="${LIMIT_S:-14400}"; CAP_GB="${CAP_GB:-28}"
export MWFILTERS_DIR="$R/share/mwfilters" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export RESULT_CSV="$R/$RES/v3.csv"
mkdir -p "$RES/v3_logs" "$RES/v3_done" "$RES/v3_trees"

# ---- gate, build stamp, dirty check ----
STAMP="$(cat build_omp/bin/BUILD_STAMP 2>/dev/null)"
STAMP_HASH="${STAMP%% *}"; STAMP_BID="${STAMP##* }"
refuse() { echo "run_v3: $1" >&2; [ "$DRYRUN" = 1 ] && echo "run_v3: DRYRUN, continuing" >&2 || exit "$2"; }
if [ -z "$STAMP" ] || [ "$(cat $RES/v3_gate/PASSED 2>/dev/null)" != "$STAMP" ]; then
  refuse "gate not passed for the current build (stamp '$STAMP'). Run benchmarks/mv/build.sh and benchmarks/mv/gate_v3.sh first." 2
fi
case "$STAMP_HASH" in *-dirty) [ "$ALLOW_DIRTY" = 1 ] || refuse "the build is dirty ($STAMP_HASH): commit, rebuild and pass the gate, or set ALLOW_DIRTY=1" 4;; esac
HEAD_HASH="$(git rev-parse --short HEAD 2>/dev/null)"
[ "${STAMP_HASH%-dirty}" = "$HEAD_HASH" ] || refuse "the build ($STAMP_HASH) does not match HEAD ($HEAD_HASH): rebuild and pass the gate" 5
mkdir "$RES/v3_lock" 2>/dev/null || { [ "$DRYRUN" = 1 ] || { echo "run_v3: another runner holds $RES/v3_lock (remove it if none is running)" >&2; exit 3; }; }
[ "$DRYRUN" = 1 ] || trap 'rmdir "$R/$RES/v3_lock"' EXIT

prio_ok() { [ "${1#P}" -le "${MAXPRIO#P}" ]; }
driver_of() { # type system -> binary
  case "$1" in
    CF-4c) echo b4c_cf;; 2q) echo b_qq_gen;; 1B|1H) echo b_mv2_belike;;
    4T-4c) case "$2" in hlike) echo b0_hlike;; helike) echo b0_helike;; belike) echo b0_belike;; lih) echo b0_lih;; *) echo none;; esac;;
  esac
}
maxit_of() { case "$1" in hlike|helike|hgh1e) echo 40;; *) echo 60;; esac; }
charge_of() { awk -v s="$1" -v Z="$2" 'BEGIN { c = (s=="hlike")?Z-1:(s=="helike")?Z-2:(s=="belike")?Z-4:(s=="lih")?Z+1-4:(s=="hgh")?Z+1-4:Z+1-1; print c }'; }
# is there already an ok row for this key in the CSV? (numeric comparison: the drivers print prec with %g, e.g. 1e-05)
have_ok_row() { # system type Z prec rep c
  [ -f "$RESULT_CSV" ] && awk -F, -v s="$1" -v t="$2" -v z="$3" -v p="$4" -v r="$5" -v c="$6" \
    'NR>1 && $1==s && $4==t && $3+0==z+0 && $6+0==p+0 && $8+0==r+0 && ($31-c)^2 < 1e-6 && $25=="ok" { f=1 } END { exit !f }' "$RESULT_CSV"
}
HEADER="system,charge,Z,type,driver,prec,k,repeat,iters,eps_1,eps_2,etot,wall_s,cpu_s,wall_per_iter,cpu_per_iter,setup_wall_s,rss_peak_mb,rss_base_mb,rss_net_mb,stored_kb,stored_kb_per_pair,nodes,max_update_norm,status,note,git_hash,build_id,omp_threads,start_guess,c_light,date,ratio_ok"

n_run=0; n_skip=0; n_fail=0
while read -r prio sys type Z prec rep extra; do
  case "$prio" in ''|\#*) continue;; esac
  prio_ok "$prio" || continue
  cval="${CLIGHT:-137.035999084}"
  for e in $extra; do case "$e" in CLIGHT=*) cval="${e#CLIGHT=}";; esac; done
  key="${sys}_${type}_Z${Z}_p${prec}_r${rep}"; [ -n "$extra" ] && key="${key}_$(echo "$extra" | sed 's|@TREES||g' | tr -c 'A-Za-z0-9.=\n' '_')"
  marker="$RES/v3_done/$key"
  if [ -e "$marker" ]; then
    mst="$(cat "$marker")"
    case "$mst" in
      ok) n_skip=$((n_skip + 1)); continue;;
      crash) ;;                                              # transient: always retried
      *) [ "$RETRY_FAILED" = 1 ] || { n_skip=$((n_skip + 1)); continue; };;
    esac
  fi
  if have_ok_row "$sys" "$type" "$Z" "$prec" "$rep" "$cval"; then echo ok > "$marker"; n_skip=$((n_skip + 1)); continue; fi   # row written, marker lost
  drv="$(driver_of "$type" "$sys")"
  if [ "$drv" = none ] || [ ! -x "build_omp/bin/$drv" ]; then echo "$(date +%H:%M:%S) SKIP $key (no driver $drv)"; continue; fi
  if [ "$DRYRUN" = 1 ]; then echo "plan $prio $key -> $drv"; continue; fi
  log="$RES/v3_logs/$key.log"
  maxit="$(maxit_of "$sys")"
  envs=(REPEAT="$rep" MAXIT="$maxit" RUN_KEY="$key")
  if [ "$type" != 4T-4c ]; then envs+=(SYSTEM="$sys"); fi
  [ "$type" = 1B ] && envs+=(PACKING=biquat)
  [ "$type" = 1H ] && envs+=(PACKING=hestenes)
  for e in $extra; do envs+=("${e//@TREES/$R/$RES/v3_trees}"); done
  for attempt in 1 2; do
    rows0=$([ -f "$RESULT_CSV" ] && wc -l < "$RESULT_CSV" || echo 0)
    t0=$(date +%s)
    echo "$(date +%H:%M:%S) start $key ($prio, $drv, attempt $attempt)"
    out=$( { env "${envs[@]}" caffeinate -i tools/run_capped.sh -m "$CAP_GB" -- perl -e 'alarm shift; exec @ARGV' "$LIMIT_S" "build_omp/bin/$drv" "$Z" "$prec" 7 "$maxit" < /dev/null > "$log" 2> "$log.err"; } 2>&1; tail -n 1 "$log.err")
    wall=$(( $(date +%s) - t0 ))
    set -- $(echo "$out" | sed -n 's/.*peak RSS \([0-9]*\) MB.*exit \([0-9]*\), killed=\([0-9]*\).*/\1 \2 \3/p')
    pk=${1:-0}; code=${2:-99}; kil=${3:-0}
    rows1=$([ -f "$RESULT_CSV" ] && wc -l < "$RESULT_CSV" || echo 0)
    [ "$rows1" -gt "$rows0" ] && break                       # the driver wrote its row
    st=crash; [ "$kil" = 1 ] && st=killed; [ "$code" = 142 ] && st=timeout
    [ "$st" = crash ] && [ "$attempt" = 1 ] && { echo "$(date +%H:%M:%S) crash of $key (exit $code), retrying once"; continue; }
    break
  done
  if [ "$rows1" -le "$rows0" ]; then   # still no row: record the failure so that the cell is never a silent hole (true c, never 0)
    [ -f "$RESULT_CSV" ] || echo "$HEADER" > "$RESULT_CSV"
    rok=1; [ "$type" = 4T-4c ] && rok=0
    echo "$sys,$(charge_of "$sys" "$Z"),$Z,$type,$drv,$prec,7,$rep,0,0,0,0,$wall,0,0,0,0,$pk,0,$pk,0,0,0,0,$st,exit $code,$STAMP_HASH,$STAMP_BID,$OMP_NUM_THREADS,v3,$cval,$(date +%Y-%m-%dT%H:%M:%S),$rok" >> "$RESULT_CSV"
    echo "$st" > "$marker"
    n_fail=$((n_fail + 1))
  else
    echo "$(tail -n 1 "$RESULT_CSV" | awk -F, '{print $25}')" > "$marker"
  fi
  n_run=$((n_run + 1))
  echo "$(date +%H:%M:%S) done  $key wall=${wall}s peak=${pk}MB exit=$code killed=$kil | $(grep -h '^RESULT' "$log" | cut -c1-150)"
done < "$JOBS"
echo "run_v3: finished, ran $n_run (failures recorded: $n_fail), skipped $n_skip already done"
