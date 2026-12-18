"""Fig. layouts: schematic of the four storage layouts of one Dirac orbital (no data; counts are those of the code, see Sec. Implementation)."""
from figstyle import *
from matplotlib.patches import Rectangle, FancyBboxPatch

fig, ax = plt.subplots(figsize=(6.9, 3.5))
ax.set_xlim(0, 4.0); ax.set_ylim(0, 3.55); ax.axis('off')
cell_h = 0.155
base = 1.38
specs = [
    ('4c', 4, 2, ['$\\psi_1$', '$\\psi_2$', '$\\psi_3$', '$\\psi_4$']),
    ('2q', 2, 4, ['$q_T$', '$q_B$']),
    ('1B', 1, 8, ['$X$']),
    ('1H', 1, 8, ['$X$']),
]
titles = {'4c': 'four complex\ntrees', '2q': 'two quaternion\ntrees', '1B': 'one biquaternion\ntree', '1H': 'one Dirac-Hestenes\ntree'}
chan_txt = {'4c': 'each tree: Re, Im\n(2 channels)', '2q': 'each tree: 4 channels', '1B': '8 channels', '1H': '8 channels'}
apply_txt = {'4c': '4 (3 for s)', '2q': '2', '1B': '1', '1H': '1'}
ops_txt = {'4c': 'complex coefficients', '2q': 'left/right quaternion\nmultiplication', '1B': 'signed permutations\nof the 8 channels', '1H': 'signed permutations\nof the 8 channels'}
for j, (lay, nt, nch, names) in enumerate(specs):
    x0 = j + 0.1
    W = 0.8
    w = W / nt
    col = LAY_COLOR[lay]
    for t in range(nt):
        xl = x0 + t * w + (0.015 if nt > 1 else 0)
        wt = w - (0.03 if nt > 1 else 0)
        for c in range(nch):
            ax.add_patch(Rectangle((xl, base + c * cell_h), wt, cell_h, facecolor=col, edgecolor='white', linewidth=0.6, alpha=0.9 if (c % 2 == 0) else 0.7))
        ax.text(xl + wt / 2, base - 0.07, names[t], ha='center', va='top', fontsize=7.5)
    ax.text(j + 0.5, 3.10, lay, ha='center', va='bottom', fontsize=10, fontweight='bold', color=col)
    ax.text(j + 0.5, 3.02, titles[lay], ha='center', va='top', fontsize=7.6, linespacing=1.1)
    ax.text(j + 0.5, 0.98, chan_txt[lay], ha='center', va='top', fontsize=7.2, color='#333333')
    # table of counts below
    ax.text(j + 0.5, 0.60, 'Helmholtz applications\nper iteration: %s' % apply_txt[lay], ha='center', va='top', fontsize=7.2)
    ax.text(j + 0.5, 0.20, ops_txt[lay], ha='center', va='top', fontsize=7.2, color='#333333')
    if j > 0:
        ax.plot([j, j], [0.0, 3.3], color='#dddddd', lw=0.6)
ax.text(0.0, 3.55, 'one orbital $=$ eight real numbers per grid point in every layout', fontsize=7.6, va='top', ha='left', color='#333333')
ax.text(-0.02, 0.60, '', fontsize=7)
print(save(fig, 'fig_layouts'))
