# MRCPP multiwavelet benchmark data (light copy)

Light copy of the calculation data behind the paper on the MRCPP multiwavelet
Dirac/STA solver. Files larger than 5 MB, and heavy binary tree files, are not
included. They are listed in `MANIFEST_heavy_files.txt`.

License / authors / DOI: to fill in

## Contents

- `results/`: benchmark outputs from `benchmarks/mv/results/` (CSV summaries,
  run logs `.log`/`.err`, JSON sidecars, stage timings, run scripts' markers).
- `figure_data/`: the tables used to draw the paper figures, from
  `paper/.../figures/data/`, including `v3/pgf/*.dat` (pgfplots input).
- `MANIFEST_heavy_files.txt`: the 38 files left out (path, size in MB).
  The main excluded items are the `.tree.tree` wavefunction trees (`results/v3_trees/`)
  and `figure_data/demo_covariants_lih_hgh.json` (15.6 MB, input of `fig_densities.py`).

## File names

Example: `lih_Z3_p1e-05_c137.036_1H_P0`
- `lih`: system (also `belike`, `helike`, `hlike`, `hgh`, `hgh1e`)
- `Z3`: nuclear charge
- `p1e-05`: precision (`prec` column)
- `c137.036`: speed of light used in the run (`c_light` column)
- `1H`: layout / representation tag (layout codes listed in `scripts/mvdata.py` of the paper:
  `4c`, `2q`, `1bqF`, `1bqO`, `1B`, `1H`)
- `P0`: Kramers pair index of a packed covariant tree (from `b_mv2_belike.cpp`).
  Only the `.tree` file carries this suffix. Its JSON sidecar has no suffix.
- `_r1`, `_r2`, `_r3`: repeat tags; `_E2_WHOLE_NORM=2`: run options in e123 names.

Note: some names use `c1370.36` instead of `c137.036` (e.g. `lih_Z3_p1e-05_c1370.36_1H.json`).
Treat these as a separate run setting, not a typo, until checked.

## Main CSV columns (from headers)

- `results/v3.csv`, `results/e123.csv`: `system, charge, Z, type, driver, prec, k, repeat, iters,
  eps_1, eps_2, etot, wall_s, cpu_s, wall_per_iter, cpu_per_iter, setup_wall_s, rss_peak_mb,
  rss_base_mb, rss_net_mb, stored_kb, stored_kb_per_pair, nodes, max_update_norm, status, note,
  git_hash, build_id, omp_threads, start_guess, c_light, date, ratio_ok`
- `results/{belike,lih,scan,*_opt,*_v2}.csv`: `system, Z, layout, prec, k, iters, eps, etot, cpu_s,
  cpu_per_iter, wall_s, rss_mb, nodes, sizeKB, status, note`
- `results/reference.csv`: `system, Z, eps_ref, eps_point`
- `figure_data/all_runs.csv`: `src, system, Z, layout, prec, k, iters, eps, etot, cpu_s,
  cpu_per_iter, wall_s, rss_mb, nodes, sizeKB, status, note` (`src` = source CSV file)
- `figure_data/validation_hlike.csv`: `Z, prec, layout, eps, eps_ref, err, rel_err, rel_err_over_prec`
- `figure_data/reference_radial_dirac.csv`: `system, Z, eps_ref, eps_point`
- `figure_data/speedup_per_case.csv`: `system, Z, prec, layout, cpu_per_iter_ratio_4c_over_layout, anomalous_4c_row`
- `figure_data/stage_times.csv`: `log_file, system, Z, layout, prec, stage, seconds, iterations, variant, status`
- `figure_data/stage_groups_1e-4.csv`: `system, layout, log_file, stage_group, seconds`
- `figure_data/ratio_summary.csv`: `field, layout, n_cases, gmean_all, gmean_without_anomalous, median, min, max, n_above_1`

Status values used by the scripts: `ok` rows are the ones kept (`mvdata.py`).
Rows with `status = fail` are kept in the raw files.

## Paper figures that use `figure_data/`

- `all_runs.csv` (via `scripts/mvdata.py`): `fig_grid.py`, `fig_timing.py`, `fig_validation.py`, `fig_si.py`
- `validation_hlike.csv`, `reference_radial_dirac.csv`: `fig_validation.py`, `fig_si.py`, `make_si_tables.py`
- `speedup_per_case.csv`: written by `fig_timing.py`
- `stage_times.csv` -> `stage_groups_1e-4.csv`: `fig_stages.py`
- `ratio_summary.csv`: written by `make_si_tables.py`
- `demo_covariants_lih_hgh.json`: `fig_densities.py` (not in this folder, see manifest)
- `v3/pgf/*.dat`: read by the pgfplots files `figures/pgf_*.tex` (`pgf_cov*.tex`, `pgf_stages.tex`,
  `pgf_agreement.tex`, `pgf_scf.tex`, `pgf_cost.tex`)

The generator scripts `make_v3_covdata.py`, `make_v3_pgfdata.py` and `make_v3_tables.py`
(named in the paper sources) are not in the paper folder, so `v3/pgf` cannot be regenerated from here.

## Other notes

- `results/logs/` and `results/*_logs/` hold the raw run logs; `results/e123_done/` and `results/v3_done/` are run-completion markers.
