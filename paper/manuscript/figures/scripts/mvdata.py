"""Shared loading and selection rules for the benchmark table (all_runs.csv).

Selection rules follow presentation_usecase/speed_data/opus_analysis.md, Appendix:
  - rows with status == ok only;
  - the collapsed 4c LiH 1e-4 row (etot = -37565.6) is dropped;
  - for duplicate cases the row with the lowest CPU per iteration is kept;
  - 'bq' rows are split by source file: *_opt.csv -> 1bqO (optimized), otherwise 1bqF (first version);
  - 'anomalous' 4c rows: peak RSS > 8000 MB and CPU per iteration > 150 s.
"""
import csv, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')

LAYOUTS = ['4c', '2q', '1bqF', '1bqO', '1B', '1H']
NUM = ['Z', 'prec', 'k', 'iters', 'eps', 'etot', 'cpu_s', 'cpu_per_iter', 'wall_s', 'rss_mb', 'nodes', 'sizeKB']


def load_all():
    rows = []
    with open(os.path.join(DATA, 'all_runs.csv')) as f:
        for r in csv.DictReader(f):
            for k in NUM:
                try:
                    r[k] = float(r[k])
                except ValueError:
                    r[k] = float('nan')
            r['Z'] = int(r['Z'])
            r['iters'] = int(r['iters'])
            r['nodes'] = int(r['nodes'])
            lay = r['layout']
            if lay == '1bq':
                lay = '1bqO' if r['src'].endswith('_opt.csv') else '1bqF'
            r['layout'] = lay
            rows.append(r)
    return rows


def selected(rows=None):
    """Best (lowest CPU/it) status-ok row per (system, Z, prec, layout)."""
    rows = rows or load_all()
    best = {}
    for r in rows:
        if r['status'] != 'ok' or r['layout'] == '1Hf':
            continue
        if r['system'] == 'lih' and r['layout'] == '4c' and r['etot'] < -1000:
            continue  # collapsed row
        key = (r['system'], r['Z'], r['prec'], r['layout'])
        if key not in best or r['cpu_per_iter'] < best[key]['cpu_per_iter']:
            best[key] = r
    return best


def is_anomalous_4c(r):
    return r['layout'] == '4c' and r['rss_mb'] > 8000 and r['cpu_per_iter'] > 150


def cases(best):
    """Case keys (system, Z, prec) that have a 4c row."""
    return sorted({k[:3] for k in best if k[3] == '4c'}, key=lambda c: (c[0], c[2], c[1]))


def gmean(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float('nan')


def ratio(best, case, lay, field):
    a = best.get(case + ('4c',))
    b = best.get(case + (lay,))
    if a is None or b is None:
        return None
    return a[field] / b[field]
