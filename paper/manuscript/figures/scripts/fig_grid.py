"""Fig. grid: stored nodes and stored bytes of the converged orbital, 4c divided by layout, He-like ions at precision 1e-4 versus Z.
Data: data/all_runs.csv (columns nodes, sizeKB), selection in mvdata.py."""
from figstyle import *
from mvdata import *
import csv, os

best = selected()
Zs = [2, 10, 18, 36, 54, 80]
prec = 1e-4
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.7))
dx = {'2q': -0.12, '1B': 0.0, '1H': 0.12}
rows_out = []
for ax, fld, ttl in zip(axs, ['nodes', 'sizeKB'], ['stored nodes', 'stored bytes']):
    for lay in ['2q', '1B', '1H']:
        xs, ys = [], []
        for i, Z in enumerate(Zs):
            a = best[('helike', Z, prec, '4c')]; b = best[('helike', Z, prec, lay)]
            xs.append(i + dx[lay]); ys.append(a[fld] / b[fld])
            if fld == 'nodes':
                rows_out.append([Z, prec, lay, a['nodes'], b['nodes'], a['sizeKB'], b['sizeKB']])
        ax.plot(xs, ys, ls='-', lw=0.6, color=LAY_COLOR[lay], alpha=0.45)
        ax.plot(xs, ys, ls='none', label=LAY_LABEL[lay], **style_for(lay, size=(5.8 if lay == '1B' else 4.3)))
    ax.set_yscale('log')
    ax.set_xticks(range(len(Zs))); ax.set_xticklabels([str(z) for z in Zs])
    ax.set_xlim(-0.5, len(Zs) - 0.5)
    ax.set_xlabel('nuclear charge $Z$ (He-like ions, $10^{-4}$)')
    ax.set_ylabel('%s, 4c / layout' % ttl)
    ax.axhline(1.0, color=C['black'], lw=0.6, ls=':')
axs[0].axhline(3.0, color=C['grey'], lw=0.7, ls='--'); axs[0].axhline(1.5, color=C['grey'], lw=0.7, ls='--')
axs[0].text(5.45, 3.08, '3 live trees / 1 tree', ha='right', va='bottom', fontsize=6.8, color=C['grey'])
axs[0].text(5.45, 1.54, '3 live trees / 2 trees', ha='right', va='bottom', fontsize=6.8, color=C['grey'])
axs[0].set_ylim(0.9, 14)
axs[1].set_ylim(0.5, 3.0)
axs[1].set_yticks([0.5, 0.75, 1, 1.5, 2, 3]); axs[1].set_yticklabels(['0.5', '0.75', '1', '1.5', '2', '3']); axs[1].minorticks_off()
axs[0].set_yticks([1, 1.5, 2, 3, 5, 10]); axs[0].set_yticklabels(['1', '1.5', '2', '3', '5', '10']); axs[0].minorticks_off()
for ax, s_ in zip(axs, 'ab'):
    panel_label(ax, '(' + s_ + ')', dx=-0.02, dy=1.02)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17), handletextpad=0.3, columnspacing=1.4)
fig.subplots_adjust(wspace=0.28)
print(save(fig, 'fig_grid'))
