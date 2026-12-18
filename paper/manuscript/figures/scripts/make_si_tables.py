"""Generate the SI table bodies (tabular environments, booktabs rules) in ../../si_tables/ from the CSV files in ../data/.
Selection rules for the benchmark rows: mvdata.py. Run after fig_timing.py. Prints a few headline numbers used in the text."""
import csv, math, os, statistics
from mvdata import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'si_tables')
os.makedirs(OUT, exist_ok=True)

SYSNAME = {'hlike': 'H-like', 'helike': 'He-like', 'belike': 'Be-like', 'lih': 'LiH'}
ELEM = {1: 'H', 2: 'He', 4: 'Be', 10: 'Ne', 18: 'Ar', 36: 'Kr', 54: 'Xe', 80: 'Hg'}
LAYS = ['4c', '2q', '1B', '1H']


def sci(x, d=1):
    s = '%.*e' % (d, x)
    m, e = s.split('e')
    return '%se%+03d' % (m, int(e))


def write(name, lines):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def tabular(spec, header, body, extra_rules=()):
    hl = header if isinstance(header, list) else [header + ' \\\\']
    L = ['\\begin{tabular}{%s}' % spec, '\\toprule'] + hl + ['\\midrule']
    for i, row in enumerate(body):
        if row == '--':
            L.append('\\midrule')
        else:
            L.append(row + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    return L


# ------------------------------------------------------------------ nuclear model (SpinorOps.h, nuclear_half_radius / nuclear_zeta)
FM = 1.8897261246e-5
HALF = {1: 1.3223400000e-5, 2: 2.6317156849e-5, 4: 3.0335594105e-5, 10: 5.589069419823e-5, 18: 6.883945959801e-5, 36: 9.1668391309e-5, 54: 1.0776168501e-4, 80: 1.243324938394e-4}
a_skin = 2.3 * FM / (4.0 * math.log(3.0))
body = []
for Z, c in HALF.items():
    r2 = 0.6 * c * c + 1.4 * math.pi ** 2 * a_skin ** 2
    zeta = 1.5 / r2
    body.append('%d & %s & %s & %.6f & %.6f & %s' % (Z, ELEM[Z], sci(c, 10), c / FM, math.sqrt(r2) / FM, sci(zeta, 8)))
rms_li = 2.444
zeta_li = 1.5 / (rms_li * FM) ** 2
body.append('3 & Li & --- & --- & %.3f & %s' % (rms_li, sci(zeta_li, 4)))
write('nuclear.tex', tabular('rlrrrr', '$Z$ & element & $c_{1/2}$ (bohr) & $c_{1/2}$ (fm) & $\\langle r^2\\rangle^{1/2}$ (fm) & $\\zeta$ (bohr$^{-2}$)', body))

# ------------------------------------------------------------------ validation table
val = list(csv.DictReader(open(os.path.join(DATA, 'validation_hlike.csv'))))
ref = {int(r['Z']): r for r in csv.DictReader(open(os.path.join(DATA, 'reference_radial_dirac.csv')))}
by = {}
for r in val:
    by.setdefault((float(r['prec']), int(r['Z'])), {})[r['layout']] = r
body = []
lastp = None
for (p, Z) in sorted(by, key=lambda k: (-k[0], k[1])):
    if lastp is not None and p != lastp:
        body.append('--')
    lastp = p
    d = by[(p, Z)]
    rr = ref[Z]
    cells = [('%s' % sci(float(d[l]['rel_err'])) if l in d else '---') for l in LAYS]
    ratio_1h = ('%.1f' % float(d['1H']['rel_err_over_prec'])) if '1H' in d else '---'
    body.append('%s & %d & %.8f & %.8f & %s & %s' % (sci(p, 0), Z, float(rr['eps_ref']), float(rr['eps_point']), ' & '.join(cells), ratio_1h))
write('validation.tex', tabular('rrrrrrrrr', [' &  &  &  & \\multicolumn{4}{c}{$|\\varepsilon-\\varepsilon_{\\rm ref}|/|\\varepsilon_{\\rm ref}|$} &  \\\\', '\\cmidrule(lr){5-8}', '$\\epsilon$ & $Z$ & $\\varepsilon_{\\rm ref}$ (Ha) & $\\varepsilon_{\\rm point}$ (Ha) & 4c & 2q & 1B & 1H & 1H / $\\epsilon$ \\\\'], body))

# ------------------------------------------------------------------ ratio summary
best = selected(); cs = cases(best)
anom = {c for c in cs if is_anomalous_4c(best[c + ('4c',)])}
FIELDS = [('cpu_per_iter', 'CPU time per iteration'), ('cpu_s', 'total CPU time'), ('rss_mb', 'peak memory'), ('nodes', 'stored nodes'), ('sizeKB', 'stored bytes')]
body = []
summ = []
for fld, lab in FIELDS:
    for lay in ('2q', '1B', '1H'):
        v = [(c, ratio(best, c, lay, fld)) for c in cs if ratio(best, c, lay, fld) is not None]
        va = [x for _, x in v]; vn = [x for c, x in v if c not in anom]
        row = [lab if lay == '2q' else '', lay, str(len(va)), '%.2f' % gmean(va), '%.2f' % gmean(vn), '%.2f' % statistics.median(va), '%.2f' % min(va), '%.2f' % max(va), '%d' % sum(x > 1 for x in va)]
        body.append(' & '.join(row))
        summ.append([fld, lay, len(va), '%.4f' % gmean(va), '%.4f' % gmean(vn), '%.4f' % statistics.median(va), '%.4f' % min(va), '%.4f' % max(va), sum(x > 1 for x in va)])
    if fld != FIELDS[-1][0]:
        body.append('--')
write('ratio_summary.tex', tabular('llrrrrrrr', 'quantity & layout & cases & g.m.\\ all & g.m.\\ w/o anom. & median & min & max & cases $>1$', body))
with open(os.path.join(DATA, 'ratio_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['field', 'layout', 'n_cases', 'gmean_all', 'gmean_without_anomalous', 'median', 'min', 'max', 'n_above_1']); w.writerows(summ)

# by system, CPU per iteration and peak memory, 1H and 2q
body = []
for sysn in ('hlike', 'helike', 'belike', 'lih'):
    cs_s = [c for c in cs if c[0] == sysn]
    for lay in ('2q', '1B', '1H'):
        cells = []
        for fld in ('cpu_per_iter', 'rss_mb', 'nodes'):
            v = [ratio(best, c, lay, fld) for c in cs_s if ratio(best, c, lay, fld) is not None]
            vn = [ratio(best, c, lay, fld) for c in cs_s if ratio(best, c, lay, fld) is not None and c not in anom]
            cells += ['%.2f' % gmean(v), '%.2f' % gmean(vn)]
        n = len([c for c in cs_s if ratio(best, c, lay, 'cpu_per_iter') is not None])
        body.append(' & '.join([SYSNAME[sysn] if lay == '2q' else '', lay, str(n)] + cells))
    body.append('--')
body.pop()
write('ratio_by_system.tex', tabular('llrrrrrrr', ['system & layout & cases & \\multicolumn{2}{c}{CPU per iteration} & \\multicolumn{2}{c}{peak memory} & \\multicolumn{2}{c}{stored nodes} \\\\', '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}', ' &  &  & all & w/o & all & w/o & all & w/o \\\\'], body))

# ------------------------------------------------------------------ complete run tables
for lay in LAYS:
    body = []
    last = None
    for c in sorted([k for k in best if k[3] == lay], key=lambda k: (['hlike', 'helike', 'belike', 'lih'].index(k[0]), -k[2], k[1])):
        r = best[c]
        if last is not None and last != (c[0], c[2]):
            pass
        last = (c[0], c[2])
        flag = '$^\\dagger$' if is_anomalous_4c(r) else ''
        etxt = '---' if c[0] == 'hlike' else '%.6f' % r['etot']
        body.append('%s & %d & %s & %d & %.6f & %s & %.1f%s & %.0f & %d & %d & %.1f' % (SYSNAME[c[0]], c[1], sci(c[2], 0), r['iters'], r['eps'], etxt, r['cpu_per_iter'], flag, r['wall_s'], r['rss_mb'], r['nodes'], r['sizeKB'] / 1024.0))
    write('runs_%s.tex' % lay, tabular('lrrrrrrrrrr', 'system & $Z$ & $\\epsilon$ & iter. & $\\varepsilon_1$ (Ha) & $E$ (Ha) & CPU/it (s) & wall (s) & peak (MB) & nodes & stored (MB)', body))

# ------------------------------------------------------------------ stage times
rows = list(csv.DictReader(open(os.path.join(DATA, 'stage_groups_1e-4.csv'))))
groups = []
for r in rows:
    if r['stage_group'] not in groups:
        groups.append(r['stage_group'])
body = []
for sysn in ('"He-like, Z=2"', 'x'):
    pass
systems = []
for r in rows:
    if r['system'] not in systems:
        systems.append(r['system'])
short = {'Helmholtz': 'Helmholtz applications', 'Poisson': 'Poisson applications', 'exchange, products, densities, Fock': 'exchange, products, densities, Fock', 'free Dirac operator (derivatives, $h_0$, linear combinations)': 'free Dirac operator and linear combinations', 'other (orthonormalisation, rotation, crop, projection)': 'orthonormalisation, rotation, other'}
for s in systems:
    sub = [r for r in rows if r['system'] == s]
    import re
    body.append('\\multicolumn{5}{l}{\\emph{%s}} \\\\' % re.sub(r'Z=(\d+)', r'$Z=\1$', s))
    for g in groups:
        cells = []
        for lay in LAYS:
            v = [float(r['seconds']) for r in sub if r['layout'] == lay and r['stage_group'] == g]
            cells.append('%.1f' % v[0] if v else '---')
        body.append(' & '.join([short.get(g, g)] + cells) + ' \\\\')
    tot = []
    for lay in LAYS:
        v = [float(r['seconds']) for r in sub if r['layout'] == lay]
        tot.append('%.1f' % sum(v) if v else '---')
    body.append(' & '.join(['sum of stages'] + tot) + ' \\\\')
    body.append('\\midrule')
body.pop()
L = ['\\begin{tabular}{lrrrr}', '\\toprule', 'stage group (s) & 4c & 2q & 1B & 1H \\\\', '\\midrule'] + body + ['\\bottomrule', '\\end{tabular}']
write('stages.tex', L)


# ------------------------------------------------------------------ main-text table: geometric-mean ratios 4c / layout
OUTM = os.path.join(HERE, '..', '..', 'tables')
os.makedirs(OUTM, exist_ok=True)
body = []
for lay in ('2q', '1B', '1H'):
    cells = []
    n = len([c for c in cs if ratio(best, c, lay, 'cpu_per_iter') is not None])
    for fld in ('cpu_per_iter', 'cpu_s', 'rss_mb', 'sizeKB'):
        va = [ratio(best, c, lay, fld) for c in cs if ratio(best, c, lay, fld) is not None]
        vn = [ratio(best, c, lay, fld) for c in cs if ratio(best, c, lay, fld) is not None and c not in anom]
        cells += ['%.2f' % gmean(va), '%.2f' % gmean(vn)]
    body.append(' & '.join([lay, str(n)] + cells))
L = tabular('lrrrrrrrrr', ['layout & cases & \\multicolumn{2}{c}{CPU per iteration} & \\multicolumn{2}{c}{total CPU} & \\multicolumn{2}{c}{peak memory} & \\multicolumn{2}{c}{stored bytes} \\\\', '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}', ' &  & all & w/o & all & w/o & all & w/o & all & w/o \\\\'], body)
open(os.path.join(OUTM, 'ratios.tex'), 'w').write('\n'.join(L) + '\n')

# ------------------------------------------------------------------ headline numbers
print('cases', len(cs), 'anomalous', sorted(anom))
for r in summ:
    print(r)
