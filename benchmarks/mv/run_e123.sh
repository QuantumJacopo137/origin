#!/bin/bash
# Runner of the referee measurements E1/E2-lite/E3 (see benchmarks/mv/E123_README.md). Same style as run_v3.sh, resumable:
# a job whose marker in results/e123_done says ok/fail/killed/timeout is skipped, a crash is retried once (and again on the next start).
# Usage:  benchmarks/mv/run_e123.sh [jobs file]        (default benchmarks/mv/jobs_e123.txt)
# Env:    MAXPRIO=P0..P4 (default P3: P4 = heavy optional jobs)   OMP_NUM_THREADS (default 4)   DRYRUN=1 (print the plan, run nothing)
#         LIMIT_S (per-run wall limit, default 14400)   CAP_GB (per-run memory cap, default 28)   RETRY_FAILED=1   ALLOW_DIRTY=1 (accept a -dirty build)
# Refuses to start if the build is -dirty (commit first, then benchmarks/mv/build.sh b4c_cf b_qq_gen b_mv2_belike) or does not match HEAD.
# The v3 gate is NOT required: the probe is off in v3 and only reads tree sizes and clocks; the smoke test checks that energies are identical.
# Output: results/e123.csv (one row per run, v3 header; note column carries E2_WHOLE_NORM=2 for the control), results/e123_trace/<key>.csv (probe: per-component
#         nodes, Poisson formation/solve), results/e123_logs/<key>.log/.err, results/e123_done/<key> (marker), results/e123_env.txt (threads, commit, dirty flag).
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
MV=benchmarks/mv; RES=$MV/results
JOBS="${1:-$MV/jobs_e123.txt}"
MAXPRIO="${MAXPRIO:-P3}"; LIMIT_S="${LIMIT_S:-14400}"; CAP_GB="${CAP_GB:-28}"
export MWFILTERS_DIR="$R/share/mwfilters" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export RESULT_CSV="$R/$RES/e123.csv"
mkdir -p "$RES/e123_logs" "$RES/e123_done" "$RES/e123_trace"

STAMP="$(cat build_omp/bin/BUILD_STAMP 2>/dev/null)"
STAMP_HASH="${STAMP%% *}"; STAMP_BID="${STAMP##* }"
refuse() { echo "run_e123: $1" >&2; [ "$DRYRUN" = 1 ] && echo "run_e123: DRYRUN, continuing" >&2 || exit "$2"; }
[ -n "$STAMP" ] || refuse "no build stamp: run benchmarks/mv/build.sh b4c_cf b_qq_gen b_mv2_belike" 2
case "$STAMP_HASH" in *-dirty) [ "$ALLOW_DIRTY" = 1 ] || refuse "the build is dirty ($STAMP_HASH): commit, rebuild, or set ALLOW_DIRTY=1" 4;; esac
HEAD_HASH="$(git rev-parse --short HEAD 2>/dev/null)"
[ "${STAMP_HASH%-dirty}" = "$HEAD_HASH" ] || refuse "the build ($STAMP_HASH) does not match HEAD ($HEAD_HASH): rebuild" 5
for d in b4c_cf b_qq_gen b_mv2_belike; do [ -x "build_omp/bin/$d" ] || refuse "build_omp/bin/$d missing" 6; done
[ "$DRYRUN" = 1 ] || { mkdir "$RES/e123_lock" 2>/dev/null || { echo "run_e123: another runner holds $RES/e123_lock (remove it if none is running)" >&2; exit 3; }; }
[ "$DRYRUN" = 1 ] || { trap 'rmdir "$R/$RES/e123_lock"' EXIT; echo "$(date +%Y-%m-%dT%H:%M:%S) OMP_NUM_THREADS=$OMP_NUM_THREADS commit=$STAMP_HASH build_id=$STAMP_BID dirty=$([[ $STAMP_HASH == *-dirty ]] && echo 1 || echo 0) maxprio=$MAXPRIO host=$(hostname -s)" >> "$RES/e123_env.txt"; }

prio_ok() { [ "${1#P}" -le "${MAXPRIO#P}" ]; }
driver_of() { case "$1" in CF-4c) echo b4c_cf;; 2q) echo b_qq_gen;; 1B|1H) echo b_mv2_belike;; *) echo none;; esac; }
maxit_of() { case "$1" in hlike|helike|hgh1e) echo 40;; *) echo 60;; esac; }
charge_of() { awk -v s="$1" -v Z="$2" 'BEGIN { c = (s=="hlike")?Z-1:(s=="helike")?Z-2:(s=="belike")?Z-4:(s=="lih")?Z+1-4:(s=="hgh")?Z+1-4:Z+1-1; print c }'; }
HEADER="system,charge,Z,type,driver,prec,k,repeat,iters,eps_1,eps_2,etot,wall_s,cpu_s,wall_per_iter,cpu_per_iter,setup_wall_s,rss_peak_mb,rss_base_mb,rss_net_mb,stored_kb,stored_kb_per_pair,nodes,max_update_norm,status,note,git_hash,build_id,omp_threads,start_guess,c_light,date,ratio_ok"

n_run=0; n_skip=0; n_fail=0
while read -r prio sys type Z prec rep extra; do
  case "$prio" in ''|\#*) continue;; esac
  prio_ok "$prio" || continue
  key="${sys}_${type}_Z${Z}_p${prec}_r${rep}"; [ -n "$extra" ] && key="${key}_$(echo "$extra" | tr -c 'A-Za-z0-9.=\n' '_')"
  marker="$RES/e123_done/$key"
  if [ -e "$marker" ]; then
    mst="$(cat "$marker")"
    case "$mst" in
      ok) n_skip=$((n_skip + 1)); continue;;
      crash) ;;
      *) [ "$RETRY_FAILED" = 1 ] || { n_skip=$((n_skip + 1)); continue; };;
    esac
  fi
  drv="$(driver_of "$type")"
  if [ "$drv" = none ]; then echo "$(date +%H:%M:%S) SKIP $key (no driver)"; continue; fi
  if [ "$DRYRUN" = 1 ]; then echo "plan $prio $key -> $drv"; continue; fi
  log="$RES/e123_logs/$key.log"; trace="$R/$RES/e123_trace/$key.csv"
  maxit="$(maxit_of "$sys")"
  envs=(REPEAT="$rep" MAXIT="$maxit" RUN_KEY="$key" SYSTEM="$sys" E123_TRACE="$trace")
  [ "$type" = 1H ] && envs+=(PACKING=hestenes)
  for e in $extra; do envs+=("$e"); done
  for attempt in 1 2; do
    rm -f "$trace"                                            # a retry must not append to a partial trace
    rows0=$([ -f "$RESULT_CSV" ] && wc -l < "$RESULT_CSV" || echo 0)
    t0=$(date +%s)
    echo "$(date +%H:%M:%S) start $key ($prio, $drv, attempt $attempt)"
    out=$( { env "${envs[@]}" caffeinate -i tools/run_capped.sh -m "$CAP_GB" -- perl -e 'alarm shift; exec @ARGV' "$LIMIT_S" "build_omp/bin/$drv" "$Z" "$prec" 7 "$maxit" < /dev/null > "$log" 2> "$log.err"; } 2>&1; tail -n 1 "$log.err")
    wall=$(( $(date +%s) - t0 ))
    set -- $(echo "$out" | sed -n 's/.*peak RSS \([0-9]*\) MB.*exit \([0-9]*\), killed=\([0-9]*\).*/\1 \2 \3/p')
    pk=${1:-0}; code=${2:-99}; kil=${3:-0}
    rows1=$([ -f "$RESULT_CSV" ] && wc -l < "$RESULT_CSV" || echo 0)
    [ "$rows1" -gt "$rows0" ] && break
    st=crash; [ "$kil" = 1 ] && st=killed; [ "$code" = 142 ] && st=timeout
    [ "$st" = crash ] && [ "$attempt" = 1 ] && { echo "$(date +%H:%M:%S) crash of $key (exit $code), retrying once"; continue; }
    break
  done
  if [ "$rows1" -le "$rows0" ]; then
    [ -f "$RESULT_CSV" ] || echo "$HEADER" > "$RESULT_CSV"
    cval="${CLIGHT:-137.035999084}"
    echo "$sys,$(charge_of "$sys" "$Z"),$Z,$type,$drv,$prec,7,$rep,0,0,0,0,$wall,0,0,0,0,$pk,0,$pk,0,0,0,0,$st,exit $code $extra,$STAMP_HASH,$STAMP_BID,$OMP_NUM_THREADS,e123,$cval,$(date +%Y-%m-%dT%H:%M:%S),1" >> "$RESULT_CSV"
    echo "$st" > "$marker"
    n_fail=$((n_fail + 1))
  else
    echo "$(tail -n 1 "$RESULT_CSV" | awk -F, '{print $25}')" > "$marker"
  fi
  n_run=$((n_run + 1))
  echo "$(date +%H:%M:%S) done  $key wall=${wall}s peak=${pk}MB exit=$code killed=$kil | $(grep -h '^RESULT\|^ITER' "$log" | tail -n 1 | cut -c1-150)"
done < "$JOBS"
echo "run_e123: finished, ran $n_run (failures recorded: $n_fail), skipped $n_skip already done"
