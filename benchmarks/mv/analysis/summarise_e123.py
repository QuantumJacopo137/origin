#!/usr/bin/env python3
"""Summarise the E123 probe output (E123_TRACE csv files written by b4c_cf, b_qq_gen, b_mv2_belike).

Usage: summarise_e123.py [-q] FILE_OR_DIR ...      (a directory means every trace_*.csv / *trace*.csv in it, recursively)
For every run_key prints
  E1: per iteration the node count of every orbital tree (orbital*10+component: 4c = L-up, L-down, S-up, S-down; 2q = L, S; 1H = one tree),
      the total, and at the end the growth factor (last / first iteration, and peak / first) of every component, which component carries the growth;
  E3: per iteration the time forming the (pair-)densities and in the Poisson solve, the node counts of the density, pair-density and potential trees,
      and the totals and the formation fraction.
-q prints only the end-of-run lines. Standard library only."""
import csv, os, sys
from collections import defaultdict

def files(args):
    out = []
    for a in args:
        if os.path.isdir(a):
            for r, _, fs in os.walk(a):
                out += [os.path.join(r, f) for f in sorted(fs) if f.endswith('.csv') and 'trace' in f]
        else:
            out.append(a)
    return out

def load(path):
    runs = defaultdict(lambda: defaultdict(dict))   # run_key -> (quantity, index) -> {iter: value}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            runs[r['run_key']][(r['quantity'], int(r['index']))][int(r['iter'])] = float(r['value'])
    return runs

NAMES4 = ['Lup', 'Ldn', 'Sup', 'Sdn']
def label(idx, ncomp):
    o, c = divmod(idx, 10)
    if ncomp == 4: return 'o%d.%s' % (o, NAMES4[c])
    if ncomp == 2: return 'o%d.%s' % (o, 'LS'[c])
    return 'o%d' % o

def report(key, d, quiet):
    its = sorted({i for v in d.values() for i in v})
    print('=' * 100); print(key, '(%d iterations)' % len(its))
    on = {i: v for (q, i), v in d.items() if q == 'orb_nodes'}
    if on:
        idxs = sorted(on); ncomp = 1 + max(i % 10 for i in idxs)
        print('E1 orbital tree nodes per iteration' + ('' if not quiet else ' (end-of-run summary only)'))
        if not quiet:
            print('  it ' + ' '.join('%9s' % label(i, ncomp) for i in idxs) + '     total')
            for it in its:
                row = [on[i].get(it, float('nan')) for i in idxs]
                print('  %2d ' % it + ' '.join('%9d' % x for x in row) + ' %9d' % sum(row))
        f, l = its[0], its[-1]
        print('  growth  last/first  peak/first  (nodes first -> last, peak at iteration)')
        tot = {it: sum(on[i].get(it, 0) for i in idxs) for it in its}
        for i in idxs + ['total']:
            s = tot if i == 'total' else on[i]
            a, b = s.get(f, 0), s.get(l, 0); pk_it = max(its, key=lambda t: s.get(t, 0)); pk = s.get(pk_it, 0)
            print('  %-8s %8.2f %10.2f   %9d -> %9d  (peak %d at it %d)' % ('total' if i == 'total' else label(i, ncomp), b / a if a else float('nan'), pk / a if a else float('nan'), a, b, pk, pk_it))
        inc = max((on[i].get(l, 0) - on[i].get(f, 0), label(i, ncomp)) for i in idxs)
        print('  component with the largest absolute increase first -> last: %s (+%d nodes)' % (inc[1], inc[0]))
        nm = {i: v for (q, i), v in d.items() if q == 'orb_norm2'}
        if nm:
            print('  squared norm of each tree at the last iteration: ' + ' '.join('%s=%.2e' % (label(i, ncomp), nm[i].get(l, float('nan'))) for i in idxs))
    tf, ts = d.get(('t_form_s', 0), {}), d.get(('t_solve_s', 0), {})
    if tf or ts:
        trees = sorted({k for k in d if k[0] in ('dens_nodes', 'pd_nodes', 'pot_nodes', 'pd_comp_nodes')})
        print('E3 Poisson stage: formation vs solve' )
        if not quiet:
            print('  it  t_form_s  t_solve_s  ' + ' '.join('%s[%d]' % (q.replace('_nodes', ''), i) for q, i in trees))
            for it in its:
                if it not in tf and it not in ts: continue
                print('  %2d %9.3f %10.3f  ' % (it, tf.get(it, 0.0), ts.get(it, 0.0)) + ' '.join('%d' % d[k].get(it, 0) for k in trees))
        F, S = sum(tf.values()), sum(ts.values())
        print('  total formation %.1f s, solve %.1f s, formation fraction %.1f%% (of formation + solve)' % (F, S, 100 * F / (F + S) if F + S else float('nan')))
        for q in ('dens_nodes', 'pd_nodes', 'pot_nodes'):
            ks = [k for k in trees if k[0] == q]
            if ks: print('  %s: peak total over trees of one iteration %d' % (q, max(sum(d[k].get(it, 0) for k in ks) for it in its)))

def main():
    a = sys.argv[1:]; quiet = '-q' in a; a = [x for x in a if x != '-q']
    if not a: print(__doc__); return 1
    for p in files(a):
        for key, d in sorted(load(p).items()): report(key, d, quiet)
    return 0

if __name__ == '__main__': sys.exit(main())
