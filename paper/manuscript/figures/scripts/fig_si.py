"""SI figures from data/all_runs.csv and data/validation_hlike.csv:
 si_precision.pdf  relative eigenvalue error versus requested precision (H-like, 4c and 1H);
 si_cpu.pdf        CPU time per iteration versus Z, 2 systems x 3 precisions, four layouts;
 si_rss.pdf        peak resident memory (same layout);
 si_nodes.pdf      stored nodes of the orbital trees (same layout);
 si_speedup_z.pdf  CPU speed-up 4c / 1H versus Z for every system and precision.
Selection rules: mvdata.py."""
from figstyle import *
from mvdata import *
import csv, os
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

def _lab(v, _):
    if v <= 0:
        return ''
    lead = round(v / 10 ** np.floor(np.log10(v)))
    return ('%g' % v) if lead in (1, 2, 3, 5) else ''

best = selected()
ZS = [1, 2, 10, 18, 36, 54, 80]
OFF = {'4c': -0.18, '2q': -0.06, '1B': 0.06, '1H': 0.18}

def grid_fig(field, ylabel, name, ylim=None, scale=1.0, yticks=None):
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.4), sharex=True, constrained_layout=True)
    for i, (sysn, zl, tag) in enumerate((('helike', [2, 10, 18, 36, 54, 80], 'He-like'), ('hlike', [1, 10, 18, 36, 54, 80], 'H-like'))):
        for j, p in enumerate((1e-3, 1e-4, 1e-5)):
            ax = axs[i][j]
            for lay in LAYOUTS4:
                xs, ys = [], []
                for k, Z in enumerate(zl):
                    r = best.get((sysn, Z, p, lay))
                    if r is None:
                        continue
                    xs.append(k + OFF[lay]); ys.append(r[field] * scale)
                if xs:
                    ax.plot(xs, ys, ls='-', lw=0.6, color=LAY_COLOR[lay], alpha=0.45)
                    ax.plot(xs, ys, ls='none', label=LAY_LABEL[lay], **style_for(lay, size=(5.6 if lay == '1B' else 4.2)))
            # mark the anomalous 4c runs
            for k, Z in enumerate(zl):
                r = best.get((sysn, Z, p, '4c'))
                if r is not None and is_anomalous_4c(r):
                    ax.plot(k + OFF['4c'], r[field] * scale, ls='none', marker='o', markersize=8, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8)
            ax.set_yscale('log'); ax.yaxis.set_major_formatter(FuncFormatter(_lab)); ax.yaxis.set_minor_formatter(FuncFormatter(_lab)); ax.set_xticks(range(len(zl))); ax.set_xticklabels([str(z) for z in zl])
            ax.set_title('%s, $\\epsilon_{\\rm req}=10^{%d}$' % (tag, int(round(np.log10(p)))), fontsize=8, pad=3)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel('nuclear charge $Z$')
            if ylim:
                ax.set_ylim(*ylim)
    h = [Line2D([], [], ls='none', **style_for(l, size=(5.6 if l == '1B' else 4.2))) for l in LAYOUTS4]
    h.append(Line2D([], [], ls='none', marker='o', markersize=8, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8))
    fig.legend(h, [LAY_LABEL[l] for l in LAYOUTS4] + ['anomalous 4c run'], loc='outside lower center', ncol=3, frameon=False, fontsize=7.5)
    print(save(fig, name))

grid_fig('cpu_per_iter', 'CPU time per iteration (s)', 'si_cpu')
grid_fig('rss_mb', 'peak resident memory (GB)', 'si_rss', scale=1e-3)
grid_fig('nodes', 'stored nodes (orbital trees)', 'si_nodes')

# ---- si_precision
rows = list(csv.DictReader(open(os.path.join(DATA, 'validation_hlike.csv'))))
zcol = {1: C['black'], 10: C['blue'], 18: C['sky'], 36: C['green'], 54: C['orange'], 80: C['vermillion']}
fig, ax = plt.subplots(figsize=(3.4, 3.2), constrained_layout=True)
for Z in (1, 10, 18, 36, 54, 80):
    for lay, mk, hol in (('4c', 'o', False), ('1H', 'D', True)):
        pts = sorted((float(r['prec']), float(r['rel_err'])) for r in rows if int(r['Z']) == Z and r['layout'] == lay)
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, ls='-' if lay == '4c' else (0, (3, 2)), lw=0.7, color=zcol[Z], alpha=0.6)
        ax.plot(x, y, ls='none', marker=mk, markersize=4.2 if lay == '4c' else 3.6, markerfacecolor='white' if hol else zcol[Z], markeredgecolor=zcol[Z], markeredgewidth=0.9)
lim = np.array([3e-7, 5e-2])
ax.plot(lim, lim, color='black', lw=0.7, ls=':')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*lim); ax.set_ylim(2e-7, 5e-2)
ax.set_xlabel('requested precision $\\epsilon_{\\rm req}$'); ax.set_ylabel(r'$|\varepsilon-\varepsilon_{\rm ref}|/|\varepsilon_{\rm ref}|$')
h = [Line2D([], [], color=zcol[Z], lw=1.2) for Z in zcol] + [Line2D([], [], color='black', marker='o', ls='-', markersize=4), Line2D([], [], color='black', marker='D', markerfacecolor='white', ls=(0, (3, 2)), markersize=3.6), Line2D([], [], color='black', ls=':')]
ax.legend(h, ['$Z=%d$' % z for z in zcol] + ['4c', '1H', 'error = $\\epsilon_{\\rm req}$'], fontsize=6.8, ncol=2, loc='upper left', frameon=False, handlelength=1.8)
print(save(fig, 'si_precision'))

# ---- si_speedup_z
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), constrained_layout=True)
pcol = {1e-3: C['sky'], 1e-4: C['blue'], 1e-5: C['vermillion']}
for ax, (sysn, zl, tag) in zip(axs[:2], (('helike', [2, 10, 18, 36, 54, 80], 'He-like'), ('hlike', [1, 10, 18, 36, 54, 80], 'H-like'))):
    for p, c in pcol.items():
        xs, ys = [], []
        for k, Z in enumerate(zl):
            r = ratio(best, (sysn, Z, p), '1H', 'cpu_per_iter')
            if r is not None:
                xs.append(k); ys.append(r)
        ax.plot(xs, ys, '-', lw=0.7, color=c, alpha=0.6)
        ax.plot(xs, ys, ls='none', marker='D', markersize=4, color=c, label='$10^{%d}$' % int(round(np.log10(p))))
        for k, Z in enumerate(zl):
            r4 = best.get((sysn, Z, p, '4c'))
            if r4 is not None and is_anomalous_4c(r4):
                rr = ratio(best, (sysn, Z, p), '1H', 'cpu_per_iter')
                ax.plot(k, rr, ls='none', marker='o', markersize=8, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8)
    ax.axhline(1, color='black', lw=0.6, ls=':')
    ax.set_xticks(range(len(zl))); ax.set_xticklabels([str(z) for z in zl]); ax.set_xlabel('nuclear charge $Z$'); ax.set_title(tag, fontsize=8, pad=3)
    ax.set_ylim(0.8, 20); ax.set_yscale('log'); ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(['1', '2', '5', '10', '20']); ax.minorticks_off()
axs[0].set_ylabel('CPU per iteration, 4c / 1H')
axs[0].legend(title='$\\epsilon_{\\rm req}$', fontsize=7, title_fontsize=7, frameon=False, loc='upper right')
ax = axs[2]
cs = [('belike', 4, 1e-4, 'Be-like\n$10^{-4}$'), ('belike', 4, 1e-5, 'Be-like\n$10^{-5}$'), ('lih', 4, 1e-4, 'LiH\n$10^{-4}$'), ('lih', 4, 1e-5, 'LiH\n$10^{-5}$')]
for k, (s_, Z, p, lab) in enumerate(cs):
    for lay, dx in (('2q', -0.2), ('1B', 0.0), ('1H', 0.2)):
        r = ratio(best, (s_, Z, p), lay, 'cpu_per_iter')
        if r is None:
            continue
        ax.plot(k + dx, r, ls='none', **style_for(lay, size=(5.6 if lay == '1B' else 4.4)))
        r4 = best.get((s_, Z, p, '4c'))
        if r4 is not None and is_anomalous_4c(r4):
            ax.plot(k + dx, r, ls='none', marker='o', markersize=8, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8)
ax.axhline(1, color='black', lw=0.6, ls=':')
ax.set_xticks(range(4)); ax.set_xticklabels([c[3] for c in cs], fontsize=6.8); ax.set_yscale('log'); ax.set_ylim(0.8, 20)
ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(['1', '2', '5', '10', '20']); ax.minorticks_off(); ax.set_title('4-electron systems', fontsize=8, pad=3)
h = [Line2D([], [], ls='none', **style_for(l, size=(5.6 if l == '1B' else 4.4))) for l in ('2q', '1B', '1H')]
ax.legend(h, ['2q', '1B', '1H'], fontsize=7, frameon=False, loc='upper left', ncol=3, handletextpad=0.2, columnspacing=0.8)
for ax, s_ in zip(axs, 'abc'):
    panel_label(ax, '(' + s_ + ')', dx=-0.22, dy=1.10)
print(save(fig, 'si_speedup_z'))
