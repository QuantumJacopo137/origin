"""Fig. densities: orbital-resolved covariants of converged LiH and HgH(77+) orbitals (1H layout, 1e-4, k = 7).
Data: data/demo_covariants_lih_hgh.json, the JSON that benchmarks/mv/cov_demo.cpp wrote and website/gen_demo.py embedded in website/index.html
(script id=demoData; extracted unchanged, values rounded to 3-4 significant digits by gen_demo.py). Arrays are x-fastest.
Row 1: LiH, orbitals 1 (Li 1s) and 2 (valence): xz slice (y = 0), colour log10 rho, arrows = spin density (s_x, s_z); xy slice of orbital 2 (z = 0.4 bohr), arrows = current (j_x, j_y).
Arrows are unit vectors (direction only), drawn where rho > 1e-3 of the orbital maximum on the plotted plane; every 4th grid point.
Row 2: small-component fraction (rho - psi^dagger beta psi)/(2 rho) in scaled coordinates u = x/R, R = mean radius of rho along x."""
import json, os
import numpy as np
from figstyle import *
from matplotlib.colors import LogNorm, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, '..', 'data', 'demo_covariants_lih_hgh.json')))
A = lambda v: np.array(v, dtype=float)

def slice2(o, key, g, a1, a2):
    n1 = len(g[a1]); n2 = len(g[a2])
    return {k: A(v).reshape(n2, n1) for k, v in o[key].items()}, A(g[a1]), A(g[a2])

lih = D['lih']; hgh = D['hgh']
fig = plt.figure(figsize=(6.9, 5.9), layout='constrained')
gs = fig.add_gridspec(2, 3)
axs = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

# ---- row 1
cm1 = 'viridis'
vmin, vmax = 1e-4, 10.0
def draw_rho(ax, S, x, z, xl, zl):
    rho = np.maximum(S['rho'], vmin)
    im = ax.pcolormesh(x, z, rho, norm=LogNorm(vmin=vmin, vmax=vmax), cmap=cm1, shading='nearest', rasterized=True)
    return im, rho

# (a), (b): xz slices, spin arrows
for ax, idx, ttl in ((axs[0][0], 0, 'LiH orbital 1 (Li 1s)\nspin density, $y=0$'), (axs[0][1], 1, 'LiH orbital 2 (valence)\nspin density, $y=0$')):
    S, x, z = slice2(lih['orbitals'][idx], 'xz', lih['grids']['xz'], 'x', 'z')
    im, rho = draw_rho(ax, S, x, z, 'x', 'z')
    sub = (slice(None, None, 4), slice(None, None, 4))
    X, Z = np.meshgrid(x, z)
    m = rho[sub] > 1e-3 * rho.max()
    sx, sz = S['sx'][sub], S['sz'][sub]
    nrm = np.hypot(sx, sz); nrm[nrm == 0] = 1
    ax.quiver(X[sub][m], Z[sub][m], (sx / nrm)[m], (sz / nrm)[m], color='white', scale=22, width=0.006, headwidth=4, headlength=4.5, pivot='mid')
    ax.set_aspect('equal'); ax.set_xlabel('$x$ (bohr)'); ax.set_ylabel('$z$ (bohr)')
    ax.set_title(ttl, fontsize=8, pad=3)
    for nm, zz in (('Li', 0.0), ('H', lih['zH'])):
        ax.plot(0, zz, marker='+', color='#E69F00', ms=7, mew=1.2)
        ax.text(0.25, zz + 0.12, nm, color='#E69F00', fontsize=7, va='bottom')
    ax.set_xlim(-3, 3); ax.set_ylim(-2.8, 5.8)
cb = fig.colorbar(im, ax=[axs[0][0], axs[0][1]], fraction=0.06, pad=0.02, location='bottom', aspect=35, shrink=0.9)
cb.set_label(r'electron density $\rho$ (bohr$^{-3}$), log scale', fontsize=8); cb.ax.tick_params(labelsize=7)

# (c): xy slice, current arrows, orbital 2
ax = axs[0][2]
S, x, y = slice2(lih['orbitals'][1], 'xy', lih['grids']['xy'], 'x', 'y')
rho = np.maximum(S['rho'], 1e-4)
imc = ax.pcolormesh(x, y, rho, norm=LogNorm(vmin=1e-3, vmax=0.2), cmap=cm1, shading='nearest', rasterized=True)
sub = (slice(None, None, 4), slice(None, None, 4))
X, Y = np.meshgrid(x, y)
m = rho[sub] > 1e-3 * rho.max()
jx, jy = S['jx'][sub], S['jy'][sub]
nrm = np.hypot(jx, jy); nrm[nrm == 0] = 1
ax.quiver(X[sub][m], Y[sub][m], (jx / nrm)[m], (jy / nrm)[m], color='white', scale=20, width=0.006, headwidth=4, headlength=4.5, pivot='mid')
ax.set_aspect('equal'); ax.set_xlabel('$x$ (bohr)'); ax.set_ylabel('$y$ (bohr)')
ax.set_title('LiH orbital 2 (valence)\ncurrent, $z=0.4$ bohr', fontsize=8, pad=3)
cb2 = fig.colorbar(imc, ax=axs[0][2], fraction=0.06, pad=0.02, location='bottom', aspect=18, shrink=0.9)
cb2.set_label(r'$\rho$ (bohr$^{-3}$)', fontsize=8); cb2.ax.tick_params(labelsize=7)

# ---- row 2: small-component fraction in scaled coordinates
cmf = 'magma'
items = ((lih, 0, 'Li 1s (LiH, orbital 1)'), (hgh, 0, 'Hg 1s (HgH$^{77+}$, orbital 1)'), (hgh, 1, 'Hg 2s (HgH$^{77+}$, orbital 2)'))
for ax, (sysd, idx, ttl) in zip(axs[1], items):
    o = sysd['orbitals'][idx]
    u = A(sysd['cmp_u'])
    C_ = {k: A(v).reshape(len(u), len(u)) for k, v in o['cxz'].items()}
    rho, beta = C_['rho'], C_['beta']
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(rho > 1e-6 * rho.max(), (rho - beta) / (2 * rho), np.nan) * 100.0
    imf = ax.pcolormesh(u, u, frac, cmap=cmf, vmin=0, vmax=10, shading='nearest', rasterized=True)
    ax.set_aspect('equal'); ax.set_xlabel('$x/R$'); ax.set_ylabel('$z/R$')
    ax.set_title('%s\n$R=%.4g$ bohr' % (ttl, o['R']), fontsize=8, pad=3)
cb3 = fig.colorbar(imf, ax=list(axs[1]), fraction=0.05, pad=0.02, location='bottom', aspect=50, shrink=0.8)
cb3.set_label(r'small-component fraction $(\rho-\psi^\dagger\beta\psi)/(2\rho)$ (%)', fontsize=8); cb3.ax.tick_params(labelsize=7)
for ax, s_ in zip([axs[0][0], axs[0][1], axs[0][2], axs[1][0], axs[1][1], axs[1][2]], 'abcdef'):
    panel_label(ax, '(' + s_ + ')', dx=-0.30, dy=1.10)
print(save(fig, 'fig_densities'))
