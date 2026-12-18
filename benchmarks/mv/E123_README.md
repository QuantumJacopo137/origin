# E123: referee measurements E1, E2-lite, E3

Three measurements that the v3 logs cannot answer (the logs hold only the node total over all trees of all orbitals and one "poisson" stage time that mixes density formation and solve).
All of it is off by default: the probe is switched on by the environment variable `E123_TRACE=<csv>` (set by `run_e123.sh`), the E2 control by `E2_WHOLE_NORM=2`. With both unset the drivers behave as before.

## What each job measures
| Measurement | Jobs | Output |
|---|---|---|
| E1 per-component nodes | `CF-4c` (4 complex trees per orbital: Lup, Ldn, Sup, Sdn), `2q` (L, S), `1H` (one tree), every SCF iteration, with the squared norm of each tree | `results/e123_trace/<key>.csv`, quantities `orb_nodes`, `orb_norm2` (index = orbital*10 + component) |
| E3 Poisson split | same runs: seconds forming the density / pair density (`t_form_s`) vs seconds inside `apply(Poisson)` (`t_solve_s`) per iteration; node counts of the density (`dens_nodes`), pair-density (`pd_nodes`; 4c also `pd_comp_nodes`, the four component products before the sum) and potential (`pot_nodes`) trees | same csv |
| E2-lite control | `CF-4c ... E2_WHOLE_NORM=2` | one row in `results/e123.csv` (note column) + trace |

E3 needs no extra runs: every four-electron job gives it. `t_form_s` covers `make_density`/`dot_density`/`pair_density` plus the component sum; `t_solve_s` only the Poisson `apply`. The remainder of the old "poisson" stage (conjugation of the transition potential, 4c) is not in either.

## E2-lite: what was done and what it is
`E2_WHOLE_NORM=2` (4c only, in `b4c_cf.cpp`): a component whose norm is below 0.1 prec times the norm of the whole orbital (a numerically vanishing component, e.g. L-down of an s state) is refined in the Helmholtz apply and cropped against the whole-orbital norm (absolute threshold) instead of its own norm; all other components are unchanged. This tests the hypothesis of the paper (a component of tiny norm is refined against its own norm, so noise is resolved).
Mode `E2_WHOLE_NORM=1` (all four components against the whole norm, exactly the 1H rule) was also implemented and does NOT work as a control: H-like Z=1 at 1e-3 converges to -0.6246 instead of -0.5089, because an absolute threshold on the small component is amplified by c in the large-component equation. It is kept in the code only to document this; it is not in the job list.
Limits: only the Helmholtz apply and the final crop are changed; the intermediate `linear_combination`s, products (`multiply`) and the Loewdin step of the CompFunction API have no absolute-precision option and stay relative to each tree's own norm. A full control would need an `absPrec` argument in `linear_combination` and the 4c exchange products (a change in `src/utils/CompFunction.cpp`, not done).

## Smoke tests (done, build_omp, 4 threads, prec 1e-3, k=7)
Energies with the probe on are identical to the v3 results to all printed digits (12 decimals), iterations identical: H-like Z=1 CF-4c -0.508865328793, 2q -0.508865334221, 1H -0.508864451822; Be-like Z=10 CF-4c -110.930772323419, 2q -110.930557445061, 1H -110.920537573370.
E1 result of the smoke (Ne6+ MW3, a growth cell): the growth sits entirely in the L-down trees, 8 -> 1992 (orbital 0) and 8 -> 2184 (orbital 1) nodes, whose squared norm is 7e-12 and 8e-13 (noise); L-up and S trees shrink (456 -> 392, 520 -> 456). Poisson formation is 19% of the Poisson stage in 4c.
E2 (mode 2) on the same cell: L-down stays at 8 nodes, total 2880 -> 2496 (no growth), energy -110.930579891 (difference to the reference 1.9e-4 = 1.7e-6 relative, inside the 1e-3 precision and next to the 2q value). H-like Z=1: unchanged (-0.508865328819, 3e-11 difference).
Smoke outputs: `results/e123_smoke/` (logs, `smoke.csv`, `trace_*.csv`), can be deleted.

## Jobs, estimated wall time (`jobs_e123.txt`, 63 runs; 4 threads; v3 medians of the same cell and type, E2 jobs counted like the reference)
| Prio | Content | Runs | Wall |
|---|---|---|---|
| P0 | H-like Z=1 MW3 (non-growth control) and Ne6+ MW3 (growth, cheapest four-electron), 4c/2q/1H, plus the two E2 controls | 8 | 0.2 h |
| P1 | E3 key cell Kr32+ MW4 (4c 1030 s, 2q 329, 1H 272) repeat 1; Be MW4 and Ne6+ MW4 (growth cells, four-electron); E2 on Kr32+ MW4 | 10 | 1.2 h |
| P2 | E1 growth cells Ar17+, Ne8+, Ar16+, Kr34+ (MW5), HgH77+ MW4, LiH MW5; the "exactly 4x" cells Hg79+ and Hg78+ MW5; He MW3; E2 on Ar17+ MW5 | 28 | 2.9 h |
| P3 | repeats 2 and 3 of Kr32+ MW4 and Ne6+ MW3 for the timing split | 12 | 1.2 h |
| P4 | heavy growth cells, 4c only: Xe53+, Kr32+ MW5, Xe52+, Hg76+ MW5, HgH77+ MW5 (0.6, 0.6, 0.8, 0.8, 1.8 h) | 5 | 4.6 h |

Default start (`MAXPRIO=P3`): P0..P3, 5.5 h; with P4 10 h. Timings in the smoke run were up to 1.4x slower than v3 on a busy laptop, so allow 8 h for P0..P3.
How the cells were chosen: the growth cells and "4x" cells of the SI table of the paper, taking the cheapest ones first (E1 needs one run per cell, the growth is reproducible in all repeats according to the SI); 2q and 1H are run in the same cell because the paper asks which of "the 2/1 trees" grow and because E3 compares 4c against 1H/2q; E3 uses Kr32+ MW4 (non-growth, the 704 s vs 68 s example) plus the cheap Be-like cells; only the E3 cells get 3 repeats (timings), the node counts are deterministic and need one. E2 is run in one growth cell (Ne6+ MW3, Ar17+ MW5) and non-growth cells (H-like Z=1 MW3, Kr32+ MW4).

## Start at night, resume, finish
Before: commit the changed files listed below, then `benchmarks/mv/build.sh b4c_cf b_qq_gen b_mv2_belike` (stamp must read `<hash>` without `-dirty` and match HEAD; the runner refuses otherwise, `ALLOW_DIRTY=1` overrides). The v3 gate is not required (the probe changes no number, see smoke test), but run `benchmarks/mv/gate_v3.sh` yourself if you want the v3 `PASSED` marker for the new hash: the rebuild changes the build stamp, so `run_v3.sh` would refuse to start until the gate has been re-run.
Plan: `DRYRUN=1 benchmarks/mv/run_e123.sh`. Start: `nohup benchmarks/mv/run_e123.sh > benchmarks/mv/results/e123_run.log 2>&1 &` (add `MAXPRIO=P2` to stop earlier, `MAXPRIO=P4` for everything; the machine should be otherwise idle). Memory cap 28 GB per run, 4 h wall limit per run, `caffeinate` as in v3.
Resume: start the same command again; jobs with a marker `ok/fail/killed/timeout` in `results/e123_done` are skipped (`RETRY_FAILED=1` repeats them), a crash is retried. If the runner was killed, remove the lock `results/e123_lock`.
Finished when the log ends with `run_e123: finished, ran N ... skipped M` and every job line has a marker: `ls results/e123_done | wc -l` equals the number of job lines up to MAXPRIO (58 for P0..P3); `awk -F, 'NR>1 && $25!="ok"' results/e123.csv` lists failures. Threads, commit and dirty flag of every start are appended to `results/e123_env.txt` and are also in the csv columns `omp_threads`, `git_hash`.

## Analysis
`python3 benchmarks/mv/analysis/summarise_e123.py benchmarks/mv/results/e123_trace` (add `-q` for end-of-run lines only): per run the nodes of every tree per iteration, growth factors, the component with the largest increase, final squared norms (E1), and per iteration the formation/solve times with the tree sizes, totals and the formation fraction (E3). For the timing split average the three repeats of the same cell (keys `..._r1`, `_r2`, `_r3`). The E2 rows are in `e123.csv` (note `E2_WHOLE_NORM=2`) and compare with the same cell without the suffix. Possible SI tables: per-component nodes of the growth cells (E1), a stage table form/solve per type for Kr32+ MW4 (E3), the E2 node total and energy next to the reference.

## Files changed in the source tree (commit before the night run)
Modified: `benchmarks/mv/b4c_cf.cpp` (probe, E2 control; untracked so far), `benchmarks/mv/b_qq_gen.cpp` (probe; untracked so far), `benchmarks/mv/b_mv2_belike.cpp` (probe).
New: `benchmarks/mv/E123Trace.h`, `benchmarks/mv/run_e123.sh`, `benchmarks/mv/jobs_e123.txt`, `benchmarks/mv/E123_README.md`, `benchmarks/mv/analysis/summarise_e123.py`.
Not in git terms: `benchmarks/mv/results/e123_smoke/` (smoke output, delete or keep). No change in `src/`, so `build_omp/lib` is not rebuilt. Only `build.sh` of the three drivers was run (build stamp `a735501-dirty 7314c377`, the same string as before).

## Submission core (what to run for a submittable paper)
1. `jobs_e123_core.txt` = P0..P2 of `jobs_e123.txt` (46 runs, about 4.3 h by v3 medians; allow 6 h): E1 node counts, E3 Poisson split, E2 control. Start: `benchmarks/mv/run_e123.sh benchmarks/mv/jobs_e123_core.txt`.
2. `jobs_clean_rerun.txt` (32 runs, about 2 h): 8 cells x 4 types, repeat 1, precision 1e-4, from the clean tagged commit, to show that the headline ratios reproduce. Run with the v3 runner after `gate_v3.sh`.
Skipped on purpose: P3 (extra repeats) and P4 (heavy 4c-only cells), not needed for the claims of a pilot paper.
