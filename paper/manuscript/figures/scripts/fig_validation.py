"""Fig. validation: error of the H-like 1s eigenvalue against the radial Dirac reference (same Gaussian nucleus), all layouts, versus Z.
Data: data/all_runs.csv (selection rules in mvdata.py) and data/reference_radial_dirac.csv. Also writes data/validation_hlike.csv."""
import csv, math, os
from figstyle import *
from mvdata import *

ref = {int(r['Z']): float(r['eps_ref']) for r in csv.DictReader(open(os.path.join(DATA, 'reference_radial_dirac.csv')))}
best = selected()
Zs = [1, 10, 18, 36, 54, 80]
precs = [1e-3, 1e-4, 1e-5]

with open(os.path.join(DATA, 'validation_hlike.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['Z', 'prec', 'layout', 'eps', 'eps_ref', 'err', 'rel_err', 'rel_err_over_prec'])
    for p in [1e-3, 1e-4, 1e-5, 1e-6]:
        for Z in Zs:
            for lay in LAYOUTS4:
                r = best.get(('hlike', Z, p, lay))
                if r:
                    err = r['eps'] - ref[Z]
                    w.writerow([Z, p, lay, '%.10f' % r['eps'], '%.10f' % ref[Z], '%.6e' % err, '%.6e' % (abs(err) / abs(ref[Z])), '%.4f' % (abs(err) / abs(ref[Z]) / p)])

fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
dx = {'4c': -0.24, '2q': -0.08, '1B': 0.08, '1H': 0.24}   # small horizontal offsets so that overlapping markers stay visible
for ax, p in zip(axs, precs):
    for lay in LAYOUTS4:
        xs, ys = [], []
        for i, Z in enumerate(Zs):
            r = best.get(('hlike', Z, p, lay))
            if r:
                xs.append(i + dx[lay]); ys.append(abs(r['eps'] - ref[Z]) / abs(ref[Z]))
        ax.plot(xs, ys, ls='none', label=LAY_LABEL[lay], **style_for(lay, size=(5.5 if lay == '1B' else 4.0)))
    ax.axhline(p, color=C['black'], ls='--', lw=0.8, label='requested precision')
    ax.set_yscale('log')
    ax.set_xticks(range(len(Zs))); ax.set_xticklabels([str(z) for z in Zs])
    ax.set_xlim(-0.6, len(Zs) - 0.4)
    ax.set_xlabel('nuclear charge $Z$')
    ax.set_title('requested precision $10^{%d}$' % int(round(math.log10(p))), fontsize=8.5, pad=14)
axs[0].set_ylim(5e-7, 6e-1)
axs[0].set_ylabel(r'$|\varepsilon-\varepsilon_{\rm ref}|\,/\,|\varepsilon_{\rm ref}|$')
for ax, s_ in zip(axs, 'abc'):
    panel_label(ax, '(' + s_ + ')', dx=-0.02, dy=1.0)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.30), handletextpad=0.3, columnspacing=1.4)
fig.subplots_adjust(wspace=0.08)
print(save(fig, 'fig_validation'))
