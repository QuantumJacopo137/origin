"""Fig. stages: wall time per stage of whole SCF runs (sum over iterations) for He-like Z=2, Be-like and LiH at 1e-4, layouts 4c, 2q, 1B, 1H.
Data: data/stage_times.csv (STAGE lines of the run logs, written by extract_stage_times.py). Stage names are grouped as in GROUPS below.
Logs used (relative to benchmarks/mv/results): see LOGS. Writes data/stage_groups_1e-4.csv."""
from figstyle import *
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, '..', 'data', 'stage_times.csv'))))
bylog = {}
for r in rows:
    bylog.setdefault(r['log_file'], {})[r['stage']] = float(r['seconds'])

GROUPS = [('Helmholtz', ['helmholtz'], '#332288'),
          ('Poisson', ['poisson'], '#88CCEE'),
          ('exchange, products, densities, Fock', ['exchange', 'product', 'density', 'transition', 'fock', 'fockpot'], '#DDCC77'),
          ('free Dirac operator (derivatives, $h_0$, linear combinations)', ['derivative', 'h0', 'add'], '#44AA99'),
          ('other (orthonormalisation, rotation, crop, projection)', ['orthonormalise', 'rotate', 'crop', 'project'], '#BBBBBB')]
LOGS = {
    'He-like, $Z=2$': [('4c', 'logs/helike_4c_Z2_p1e-4.log'), ('1B', 'v2_logs/scan_helike_1B_Z2_p1e-4.log'), ('1H', 'v2_logs/scan_helike_Z2_p1e-4.log')],
    'Be-like, $Z=4$': [('4c', 'belike_logs/4c_1e-4.log'), ('2q', 'belike_logs/2q_1e-4.log'), ('1B', 'v2_logs/belike_1B_1e-4.log'), ('1H', 'v2_logs/belike_1bq2_1e-4.log')],
    'LiH': [('4c', 'lih_logs/4c_1e-4.log'), ('2q', 'lih_logs/2q_1e-4.log'), ('1B', 'v2_logs/lih_1B_1e-4.log'), ('1H', 'v2_logs/lih_1H_1e-4.log')],
}
known = {s for _, ss, _ in GROUPS for s in ss}
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.9), gridspec_kw={'width_ratios': [3, 4, 4], 'wspace': 0.38})
out = []
for ax, (ttl, items) in zip(axs, LOGS.items()):
    for i, (lay, log) in enumerate(items):
        st = bylog[log]
        assert set(st) <= known, (log, set(st) - known)
        bottom = 0.0
        for gname, members, col in GROUPS:
            v = sum(st.get(m, 0.0) for m in members)
            ax.bar(i, v, bottom=bottom, width=0.62, color=col, edgecolor='white', linewidth=0.4, label=gname if i == 0 else None)
            bottom += v
            out.append([ttl.replace('$', ''), lay, log, gname, '%.3f' % v])
        ax.text(i, bottom * 1.01, '%.0f' % bottom, ha='center', va='bottom', fontsize=7.3)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items])
    for t, (l, _) in zip(ax.get_xticklabels(), items):
        t.set_color(LAY_COLOR[l])
    ax.set_title(ttl, fontsize=8.5, pad=4)
    ax.set_xlim(-0.55, len(items) - 0.45)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
axs[0].set_ylabel('sum of stage wall times (s)')
for ax, s_ in zip(axs, 'abc'):
    panel_label(ax, '(' + s_ + ')', dx=-0.02, dy=1.07)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.24), handletextpad=0.4, columnspacing=1.2)
print(save(fig, 'fig_stages'))
with open(os.path.join(HERE, '..', 'data', 'stage_groups_1e-4.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['system', 'layout', 'log_file', 'stage_group', 'seconds']); w.writerows(out)
