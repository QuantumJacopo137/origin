"""Common matplotlib style: colour-blind-safe (Okabe-Ito) palette, vector PDF output, fixed fonts."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..')

# Okabe-Ito colours
C = {'vermillion': '#D55E00', 'blue': '#0072B2', 'green': '#009E73', 'purple': '#CC79A7',
     'orange': '#E69F00', 'sky': '#56B4E9', 'yellow': '#F0E442', 'black': '#000000', 'grey': '#7f7f7f'}

# one colour and marker per layout (same in every figure)
LAY_COLOR = {'4c': C['vermillion'], '2q': C['blue'], '1B': C['green'], '1H': C['purple']}
LAY_MARKER = {'4c': 'o', '2q': 's', '1B': '^', '1H': 'D'}
LAY_LABEL = {'4c': '4c (four complex trees)', '2q': '2q (two quaternion trees)',
             '1B': '1B (one biquaternion tree)', '1H': '1H (one Dirac-Hestenes tree)'}
LAYOUTS4 = ['4c', '2q', '1B', '1H']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'dejavusans',
    'font.size': 8.5,
    'axes.labelsize': 8.5,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5,
    'lines.linewidth': 1.0,
    'lines.markersize': 4.5,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def style_for(lay, hollow=None, size=None):
    """kwargs for ax.plot / ax.scatter style of a layout. 1B is hollow, so that it stays visible under 1H."""
    hol = (lay == '1B') if hollow is None else hollow
    kw = dict(marker=LAY_MARKER[lay], color=LAY_COLOR[lay], markeredgecolor=LAY_COLOR[lay], markeredgewidth=1.0)
    kw['markerfacecolor'] = 'white' if hol else LAY_COLOR[lay]
    kw['markersize'] = size or (6.5 if lay == '1B' else 4.5)
    return kw


def panel_label(ax, s, dx=-0.0, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    path = os.path.join(OUT, name + '.pdf')
    fig.savefig(path, bbox_inches='tight', pad_inches=0.03)
    prev = os.path.join(OUT, '..', '_tmp', 'preview')   # PNG preview for visual checks, deleted at the end
    os.makedirs(prev, exist_ok=True)
    fig.savefig(os.path.join(prev, name + '.png'), dpi=130, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    return path
