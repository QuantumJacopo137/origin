"""Fierz sphere of the packed covariants (Sec. 'Bilinear covariants').
Main figure fig_fierz.pdf: (a) the points on S^2 in (p,|J|,s)/J0, (b) their stereographic image w=(p+i|J|)/(1+s) from the pole s=-1,
SI figures: fig_fierz_flat.pdf (flat (p,|J|) projection), fig_fierz_stereo.pdf and fig_fierz_sigma.pdf (screening-like descriptor sigma).
Data: data/v3/pgf/cov_f10_*.dat (p, |J|/J0 per sample; s = +-sqrt(1-p^2-|J|^2), the sign of s is the file name for Hg 2s)."""
from figstyle import *
import numpy as np
from matplotlib.lines import Line2D

D = os.path.join(OUT, 'data', 'v3', 'pgf')
ld = lambda n: np.loadtxt(os.path.join(D, n), skiprows=1)
ALPHA = 1 / 137.036
hl = ld('cov_f10_hlike.dat')
hp = ld('cov_f10_hg2s.dat'); hn = ld('cov_f10_hg2s_neg.dat')
ZS = [10, 36, 54, 80]
ZC = {10: '#0072B2', 36: '#56B4E9', 54: '#E69F00', 80: '#D55E00'}
PUR, GRN = '#762A83', '#1B7837'

def s_of(p, j, sign=1.0):
    return sign * np.sqrt(np.clip(1 - p**2 - j**2, 0, None))

H = {Z: hl[hl[:, 0] == Z, 1:3] for Z in ZS}
Hs = {Z: s_of(H[Z][:, 0], H[Z][:, 1]) for Z in ZS}
Pp, Jp = hp[:, 0], hp[:, 1]; Sp = s_of(Pp, Jp)
Pn, Jn = hn[:, 0], hn[:, 1]; Sn = s_of(Pn, Jn, -1.0)

# check: |w| = tan(theta/2) = Z alpha/(1+lambda) = Q/P of a point-nucleus 1s orbital
for Z in ZS:
    w = np.hypot(*H[Z].T) / (1 + Hs[Z]); lam = np.sqrt(1 - (Z * ALPHA)**2)
    print('Z=%d  median |w| = %.5f   Z a/(1+lambda) = %.5f' % (Z, np.median(w), Z * ALPHA / (1 + lam)))

def stereo(p, j, s):
    d = 1 + s
    return p / d, j / d

def sig(name):
    a = ld('cov_f10_sig_%s.dat' % name); return np.atleast_2d(a)

def screening(ax):
    spec = [('hlike', 'H-like', dict(marker='o', ms=3.6, color='k', mfc='k')),
            ('helike', 'He-like', dict(marker='s', ms=4.2, color=PUR, mfc='none', mew=1.0)),
            ('belike', 'Be-like', dict(marker='^', ms=4.6, color=GRN, mfc='none', mew=1.0)),
            ('lih', 'Li 1s in LiH', dict(marker='x', ms=5, color='k', mew=1.1)),
            ('hgh', r'Hg 1s in HgH$^{77+}$', dict(marker='D', ms=4.6, color=PUR, mfc=PUR))]
    for n, lab, kw in spec:
        a = sig(n); ax.plot(a[:, 0], a[:, 1], ls='none', label=lab, **kw)
    ax.axhline(0, color='0.6', lw=0.6, zorder=0)
    ax.set_xscale('log'); ax.set_xlim(0.9, 100); ax.set_ylim(-0.04, 0.45)
    ax.set_xticks([1, 2, 4, 10, 18, 36, 54, 80]); ax.set_xticklabels(['1', '2', '4', '10', '18', '36', '54', '80']); ax.minorticks_off()
    ax.set_xlabel('nuclear charge $Z$'); ax.set_ylabel(r'$\sigma=Z-R/\alpha$')
    ax.legend(frameon=False, loc='center right', fontsize=6.8, handletextpad=0.3, borderaxespad=0.2)

# ------------------------------------------------------------------------------------------------ main figure
fig = plt.figure(figsize=(5.4, 3.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28, left=0.0, right=0.99, top=0.88, bottom=0.2)

# (a) S^2 : x=p, y=|J|, z=s (non-relativistic pole s=+1 up); |J|>=0 so only the half with y>=0 is occupied
ax = fig.add_subplot(gs[0], projection='3d')
u = np.linspace(0, np.pi, 41); v = np.linspace(0, np.pi, 41)         # half sphere y>=0
X = np.outer(np.cos(u), np.sin(v)); Y = np.outer(np.sin(u), np.sin(v)); Zs = np.outer(np.ones_like(u), np.cos(v))
ax.plot_surface(X, Y, Zs, color='0.93', alpha=0.35, linewidth=0, antialiased=True, shade=False, zorder=0)
for k in range(0, 41, 5):
    ax.plot(X[k], Y[k], Zs[k], color='0.72', lw=0.35, zorder=1)        # meridians
    ax.plot(X[:, k], Y[:, k], Zs[:, k], color='0.72', lw=0.35, zorder=1)  # parallels
t = np.linspace(0, np.pi, 200)
ax.plot(np.cos(t), np.sin(t), 0 * t, color='k', lw=1.0, zorder=2)      # equator s=0
ax.scatter(Pn, Jn, Sn, s=8, facecolors='none', edgecolors=GRN, linewidths=0.5, depthshade=False, zorder=3)
ax.scatter(Pp, Jp, Sp, s=7, color=PUR, linewidths=0, depthshade=False, zorder=4)
for Z in ZS:
    o = np.argsort(H[Z][:, 0]); ax.plot(H[Z][o, 0], H[Z][o, 1], Hs[Z][o], color=ZC[Z], lw=1.6, zorder=5)
ax.scatter([0], [0], [1], s=22, color='k', marker='*', zorder=6)
ax.text2D(0.5, 0.99, 'non-relativistic pole (star)', transform=ax.transAxes, fontsize=6.5, ha='center', va='bottom')
ax.set_xlabel(r'$p/J^0$', labelpad=-8, fontsize=8); ax.set_ylabel(r'$|\mathbf{J}|/J^0$', labelpad=-8, fontsize=8)
ax.zaxis.set_rotate_label(False); ax.set_zlabel(r'$s/J^0$', labelpad=-6, fontsize=8, rotation=90)
ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1]); ax.set_zticks([-1, 0, 1]); ax.tick_params(labelsize=6.5, pad=-3)
ax.set_box_aspect((1, 0.5, 1)); ax.set_xlim(-1, 1); ax.set_ylim(0, 1); ax.set_zlim(-1, 1)
ax.view_init(elev=28, azim=62)
for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
    a_.pane.set_edgecolor('none'); a_.pane.set_facecolor((1, 1, 1, 0)); a_._axinfo['grid']['linewidth'] = 0
ax.text2D(0.0, 0.98, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top')

# (b) stereographic image from the pole s=-1 of the H-like arcs: concentric circles of radius |w| = tan(theta/2) = Q/P
ax = fig.add_subplot(gs[1])
tt = np.linspace(0, np.pi, 200)
for Z in ZS:
    wx, wy = stereo(H[Z][:, 0], H[Z][:, 1], Hs[Z]); r = np.hypot(wx, wy).mean()
    ax.plot(r * np.cos(tt), r * np.sin(tt), color=ZC[Z], lw=0.9, zorder=2)
    ax.plot(wx, wy, 'o', ms=1.7, color=ZC[Z], mew=0, zorder=3, rasterized=True)
    ax.annotate(r'$Z{=}%d$' % Z, (0, r), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=6.8, color=ZC[Z], zorder=6,
                bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.85))
ax.plot([0], [0], '*', color='k', ms=6, zorder=7)
ax.set_xlim(-0.37, 0.37); ax.set_ylim(0, 0.39); ax.set_aspect('equal')
ax.set_xlabel(r'$\mathrm{Re}\,w$'); ax.set_ylabel(r'$\mathrm{Im}\,w$', labelpad=1)
ax.set_xticks([-0.3, 0, 0.3]); ax.set_yticks([0, 0.3])
ax.text(0.5, -0.43, r'$w=\dfrac{p+i|\mathbf{J}|}{J^0+s}$,  $|w|=\dfrac{Z\alpha}{1+\sqrt{1-Z^2\alpha^2}}$', transform=ax.transAxes, ha='center', va='top', fontsize=7.2)
panel_label(ax, '(b)', dx=-0.12)
leg = [Line2D([], [], color=ZC[36], lw=1.8, label='H-like 1s, one arc per $Z$ (b)'),
       Line2D([], [], ls='none', marker='o', ms=3.5, color=PUR, label='Hg 2s, $s>0$'),
       Line2D([], [], ls='none', marker='o', ms=3.5, mfc='none', mec=GRN, label='Hg 2s, $s<0$')]
fig.legend(handles=leg, loc='lower center', ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.03), columnspacing=1.2, handletextpad=0.2)

save(fig, 'fig_fierz')

# SI figure: the screening-like descriptor sigma
fig, ax = plt.subplots(figsize=(3.4, 2.6)); screening(ax); fig.tight_layout(); save(fig, 'fig_fierz_sigma')

# ------------------------------------------------------------------------------------------------ SI figure: flat projection
fig, axs = plt.subplots(3, 1, figsize=(3.4, 6.6), gridspec_kw=dict(hspace=0.5))
ax = axs[0]
for Z in ZS:
    ax.plot(H[Z][:, 0], H[Z][:, 1], '.', ms=1.8, color=ZC[Z], rasterized=True)
    ax.annotate(r'$Z{=}%d$' % Z, (0, Z * ALPHA), xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom', fontsize=6.5, color=ZC[Z],
                bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.8))
ax.set_xlim(-0.65, 0.65); ax.set_ylim(0, 0.65); ax.set_aspect('equal')
ax.set_xlabel(r'$p/J^0$'); ax.set_ylabel(r'$|\mathbf{J}|/J^0$'); panel_label(ax, '(a)', dx=-0.12)
ax = axs[1]
ax.plot(np.cos(tt), np.sin(tt), color='k', lw=0.8)
ax.plot(Pp, Jp, 'o', ms=2.0, color=PUR, mew=0); ax.plot(Pn, Jn, 'o', ms=2.0, mfc='none', mec=GRN, mew=0.4)
ax.set_xlim(-1.05, 1.05); ax.set_ylim(0, 1.05); ax.set_aspect('equal')
ax.set_xlabel(r'$p/J^0$'); ax.set_ylabel(r'$|\mathbf{J}|/J^0$'); panel_label(ax, '(b)', dx=-0.12)
ax = axs[2]; L = 2.5
ax.plot(np.cos(tt), np.sin(tt), color='k', lw=0.8, zorder=1)
for r in (2.0,):
    ax.plot(r * np.cos(tt), r * np.sin(tt), color='0.85', lw=0.5, zorder=0)
wpx, wpy = stereo(Pp, Jp, Sp); wnx, wny = stereo(Pn, Jn, Sn)
ax.plot(wpx, wpy, 'o', ms=2.4, color=PUR, mew=0, zorder=3); ax.plot(wnx, wny, 'o', ms=2.6, mfc='none', mec=GRN, mew=0.5, zorder=2)
out = int(np.sum(np.hypot(wnx, wny) > L) + np.sum(np.hypot(wpx, wpy) > L))
print('Hg 2s points outside |w|>%.1f: %d of %d' % (L, out, len(wpx) + len(wnx)))
ax.plot([0], [0], '*', color='k', ms=6, zorder=7)
ax.text(0.62, 0.74, r'$s=0$', fontsize=6.5, rotation=-45, ha='left', va='bottom')
ax.set_xlim(-L, L); ax.set_ylim(0, L); ax.set_aspect('equal')
ax.set_xlabel(r'$\mathrm{Re}\,w$'); ax.set_ylabel(r'$\mathrm{Im}\,w$'); panel_label(ax, '(c)', dx=-0.12)
save(fig, 'fig_fierz_flat')

# ------------------------------------------------------------------------------------------------ SI figure: the construction
# unit sphere centred at the origin (x=p, y=|J|, z=s); projection from the south pole S=(0,0,-1) onto the plane z=0, which contains the
# equator; the image of a point is w=(p+i|J|)/(1+s) in that plane. Left: seen from the open side of the half sphere (inside);
# right: from above, the plane with the images.
from mpl_toolkits.mplot3d.art3d import Line3DCollection
L = 2.0
def image(p, j, s_):
    d = 1 + s_; return p / d, j / d

from matplotlib.colors import to_rgb
def light(c, f=0.55):
    return tuple(1 - f * (1 - v) for v in to_rgb(c))

def construction(ax, elev, azim, rays=True):
    gx = np.linspace(-L, L, 9); gy = np.linspace(0, L, 5)
    for x0 in gx: ax.plot([x0, x0], [0, L], [0, 0], color='0.82', lw=0.4)
    for y0 in gy: ax.plot([-L, L], [y0, y0], [0, 0], color='0.82', lw=0.4)
    for k in range(0, 41, 5):
        ax.plot(X[k], Y[k], Zs[k], color='0.78', lw=0.3); ax.plot(X[:, k], Y[:, k], Zs[:, k], color='0.78', lw=0.3)
    ax.plot(np.cos(t), np.sin(t), 0 * t, color='k', lw=1.1)
    ax.plot([0, 0], [0, 0], [-1, 1], color='0.6', lw=0.5)
    ax.scatter(0, 0, -1, s=26, color='k', marker='v', depthshade=False)
    ax.scatter(0, 0, 1, s=22, color='k', marker='*', depthshade=False)
    ax.text(0.2, 0, -1.12, 'projection pole', fontsize=6.5, ha='left')
    ax.text(0.1, 0, 1.1, 'non-relativistic pole', fontsize=6.5, ha='left')
    sets = [(Pp, Jp, Sp, PUR, True), (Pn, Jn, Sn, GRN, False)] + [(H[Z][:, 0], H[Z][:, 1], Hs[Z], ZC[Z], True) for Z in ZS]
    segs = []
    for P_, J_, S_, col, filled in sets:
        wx, wy = image(P_, J_, S_); ok = np.hypot(wx, wy) < L - 0.05
        if rays:
            sub = np.arange(len(P_))[ok]
            for i_ in sub[::2 if col in (PUR, GRN) else 8]:
                segs.append([(0, 0, -1), (wx[i_], wy[i_], 0)])
    if rays:
        ax.add_collection3d(Line3DCollection(segs, colors=(0.25, 0.25, 0.25, 0.06), linewidths=0.3))
    for P_, J_, S_, col, filled in sets:
        wx, wy = image(P_, J_, S_); ok = np.hypot(wx, wy) < L - 0.05
        big = col in (PUR, GRN)
        kw = (dict(color=col, linewidths=0) if filled else dict(facecolors='none', edgecolors=col, linewidths=0.55))
        if big:
            ax.scatter(P_, J_, S_, s=7, depthshade=False, **kw)
            lc = light(col); kwl = (dict(color=lc, linewidths=0) if filled else dict(facecolors='none', edgecolors=lc, linewidths=0.55))
            ax.scatter(wx[ok], wy[ok], 0 * wx[ok], s=7, depthshade=False, **kwl)
        else:
            o = np.argsort(P_); ax.plot(P_[o], J_[o], S_[o], color=col, lw=1.7)
            o = np.argsort(wx); ax.plot(wx[o], wy[o], 0 * wx, color=light(col), lw=1.7)
    ax.set_xlabel(r'$p/J^0$, $\mathrm{Re}\,w$', labelpad=-7, fontsize=7.5); ax.set_ylabel(r'$|\mathbf{J}|/J^0$, $\mathrm{Im}\,w$', labelpad=-7, fontsize=7.5)
    ax.zaxis.set_rotate_label(False); ax.set_zlabel(r'$s/J^0$', labelpad=-7, fontsize=7.5, rotation=90)
    ax.set_xlim(-L, L); ax.set_ylim(0, L); ax.set_zlim(-1.1, 1.1); ax.set_box_aspect((2 * L, L, 2.2))
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([0, 1, 2]); ax.set_zticks([-1, 0, 1]); ax.tick_params(labelsize=6, pad=-4)
    ax.view_init(elev=elev, azim=azim)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.set_edgecolor('none'); a_.pane.set_facecolor((1, 1, 1, 0)); a_._axinfo['grid']['linewidth'] = 0

fig = plt.figure(figsize=(6.4, 4.2))
ax = fig.add_axes([-0.04, 0.07, 1.06, 1.0], projection='3d'); construction(ax, 20, -72)
leg = [Line2D([], [], color=ZC[36], lw=1.8, label='H-like 1s arcs and their images'),
       Line2D([], [], ls='none', marker='o', ms=3.5, color=PUR, label='Hg 2s, $s>0$'),
       Line2D([], [], ls='none', marker='o', ms=3.5, mfc='none', mec=GRN, label='Hg 2s, $s<0$'),
       Line2D([], [], color='0.4', lw=0.6, label='projection rays')]
fig.legend(handles=leg, loc='lower center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handletextpad=0.3)
save(fig, 'fig_fierz_stereo')
