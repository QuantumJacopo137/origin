"""Fig. timing: (a) CPU time per SCF iteration versus Z for He-like ions at 1e-4; (b) per-case speed-up 4c / layout; (c) per-case peak-RSS ratio 4c / layout.
Data: data/all_runs.csv (selection and anomalous-row rule in mvdata.py). Writes data/speedup_per_case.csv."""
from figstyle import *
from mvdata import *
import csv, os
import numpy as np

best = selected(); cs = cases(best)
anom = {c for c in cs if is_anomalous_4c(best[c + ('4c',)])}
rng = np.random.default_rng(7)

fig = plt.figure(figsize=(6.9, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1, 1], wspace=0.42)
axa = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1]); axc = fig.add_subplot(gs[2])

# (a)
Zs = [2, 10, 18, 36, 54, 80]
dxa = {'4c': -0.18, '2q': -0.06, '1B': 0.06, '1H': 0.18}
for lay in LAYOUTS4:
    xs = [i + dxa[lay] for i, Z in enumerate(Zs)]
    ys = [best[('helike', Z, 1e-4, lay)]['cpu_per_iter'] for Z in Zs]
    axa.plot(xs, ys, ls='-', lw=0.6, color=LAY_COLOR[lay], alpha=0.45)
    axa.plot(xs, ys, ls='none', label=LAY_LABEL[lay], **style_for(lay, size=(5.6 if lay == '1B' else 4.2)))
axa.set_yscale('log'); axa.set_xticks(range(len(Zs))); axa.set_xticklabels([str(z) for z in Zs])
axa.set_xlabel('nuclear charge $Z$ (He-like, $10^{-4}$)'); axa.set_ylabel('CPU time per iteration (s)')
axa.set_ylim(8, 150)
axa.set_yticks([10, 20, 50, 100]); axa.set_yticklabels(['10', '20', '50', '100']); axa.minorticks_off()

# (b), (c)
rows_out = []
lays = ['2q', '1B', '1H']
for ax, fld, ylab in ((axb, 'cpu_per_iter', 'CPU per iteration, 4c / layout'), (axc, 'rss_mb', 'peak memory, 4c / layout')):
    for j, lay in enumerate(lays):
        vals = []
        for c in cs:
            r = ratio(best, c, lay, fld)
            if r is None:
                continue
            x = j + rng.uniform(-0.22, 0.22)
            vals.append((c, r))
            if c in anom:
                ax.plot(x, r, ls='none', marker='o', markersize=7.5, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8)
            ax.plot(x, r, ls='none', marker=LAY_MARKER[lay], markersize=3.6, color=LAY_COLOR[lay], markeredgewidth=0.0, alpha=0.9)
            if fld == 'cpu_per_iter':
                rows_out.append([c[0], c[1], c[2], lay, '%.4f' % r, int(c in anom)])
        g_all = gmean([v for _, v in vals]); g_no = gmean([v for c, v in vals if c not in anom])
        ax.plot([j - 0.34, j + 0.34], [g_all, g_all], color='black', lw=1.4, solid_capstyle='butt')
        ax.plot([j - 0.34, j + 0.34], [g_no, g_no], color='black', lw=1.1, ls=(0, (2.2, 1.6)))
    ax.axhline(1.0, color=C['black'], lw=0.6, ls=':')
    ax.set_yscale('log'); ax.set_ylabel(ylab)
    ax.set_xticks(range(3)); ax.set_xticklabels(['2q', '1B', '1H']); ax.set_xlim(-0.55, 2.55)
    ax.minorticks_off()
axb.set_ylim(0.7, 20); axb.set_yticks([1, 2, 5, 10]); axb.set_yticklabels(['1', '2', '5', '10'])
axc.set_ylim(0.7, 6.5); axc.set_yticks([1, 2, 4]); axc.set_yticklabels(['1', '2', '4'])
# legend for (b)/(c) marks
from matplotlib.lines import Line2D
hs = [Line2D([], [], color='black', lw=1.4), Line2D([], [], color='black', lw=1.1, ls=(0, (2.2, 1.6))),
      Line2D([], [], ls='none', marker='o', markersize=7.5, markerfacecolor='none', markeredgecolor=C['grey'], markeredgewidth=0.8)]
ls_ = ['geometric mean, all cases', 'geometric mean without the five anomalous 4c runs', 'case with anomalous 4c run']
for ax, s_ in zip((axa, axb, axc), 'abc'):
    panel_label(ax, '(' + s_ + ')', dx=-0.02, dy=1.02)
h, l = axa.get_legend_handles_labels()
fig.legend(h, l, loc='lower left', ncol=2, frameon=False, bbox_to_anchor=(0.0, -0.20), handletextpad=0.3, columnspacing=1.0)
fig.legend(hs, ls_, loc='lower left', ncol=1, frameon=False, bbox_to_anchor=(0.56, -0.25), handletextpad=0.6)
print(save(fig, 'fig_timing'))
with open(os.path.join(DATA, 'speedup_per_case.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['system', 'Z', 'prec', 'layout', 'cpu_per_iter_ratio_4c_over_layout', 'anomalous_4c_row']); w.writerows(rows_out)
