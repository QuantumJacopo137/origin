"""Python port of src/mv/algebra.h (blade_product, left_mult, right_mult, sandwich, compose) and of the generator tables of
src/mv/hestenes.h (1H) and src/mv/biquat.h (1B). Writes ../../si_tables/perm_1H.tex and perm_1B.tex (signed permutations of the
eight channels) and checks the Dirac relations on the 8 x 8 real matrices. Prints a report; exits non-zero if a check fails."""
import os, sys
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'si_tables')
P_METRIC = 1  # Cl(1,3): generator 0 squares to +1, generators 1..3 to -1
BLADES = [0b0000, 0b0011, 0b0101, 0b1001, 0b0110, 0b1010, 0b1100, 0b1111]  # Even13: 1, g01, g02, g03, g12, g13, g23, I
NAMES = ['1', r'\gamma_{01}', r'\gamma_{02}', r'\gamma_{03}', r'\gamma_{12}', r'\gamma_{13}', r'\gamma_{23}', r'\gamma_{0123}']


def blade_product(a, b, P=P_METRIC):
    swaps = 0
    for i in range(32):
        if not (b >> i) & 1:
            continue
        higher = a >> (i + 1)
        while higher:
            swaps += 1
            higher &= higher - 1
    sign = 1 if swaps % 2 == 0 else -1
    common = a & b
    for i in range(32):
        if (common >> i) & 1 and i >= P:
            sign = -sign
    return sign, a ^ b


def index_of(mask):
    return BLADES.index(mask) if mask in BLADES else -1


def left_mult(m, s=1):
    idx, sg = [], []
    for bl in BLADES:
        sign, mask = blade_product(m, bl)
        idx.append(index_of(mask)); sg.append(s * sign)
    assert min(idx) >= 0
    return idx, sg


def right_mult(m, s=1):
    idx, sg = [], []
    for bl in BLADES:
        sign, mask = blade_product(bl, m)
        idx.append(index_of(mask)); sg.append(s * sign)
    assert min(idx) >= 0
    return idx, sg


def sandwich(a, b, s=1):
    idx, sg = [], []
    for bl in BLADES:
        s1, m1 = blade_product(a, bl)
        s2, m2 = blade_product(m1, b)
        idx.append(index_of(m2)); sg.append(s * s1 * s2)
    assert min(idx) >= 0
    return idx, sg


def compose(f, g):  # first f then g (algebra.h)
    return [g[0][f[0][i]] for i in range(8)], [f[1][i] * g[1][f[0][i]] for i in range(8)]


def matrix(p):
    M = np.zeros((8, 8))
    for i in range(8):
        M[p[0][i], i] += p[1][i]
    return M


ID = (list(range(8)), [1] * 8)
H = {'i': right_mult(0b0110, -1), 'beta': sandwich(0b0001, 0b0001),
     'alpha1': left_mult(0b0011), 'alpha2': left_mult(0b0101), 'alpha3': left_mult(0b1001), 'T': sandwich(0b0001, 0b1011)}
B = {'i': left_mult(0b1111), 'beta': right_mult(0b1001, -1),
     'alpha1': sandwich(0b0011, 0b0011), 'alpha2': sandwich(0b0101, 0b0011), 'alpha3': sandwich(0b1001, 0b0011), 'T': sandwich(0b0001, 0b1011)}


def checks(tab, label):
    res = []
    M = {k: matrix(v) for k, v in tab.items()}
    I8 = np.eye(8)
    ok = lambda name, cond: res.append((name, bool(cond)))
    for k, m in M.items():
        ok('%s is orthogonal' % k, np.allclose(m @ m.T, I8))
    ok('i^2 = -1', np.allclose(M['i'] @ M['i'], -I8))
    ok('beta^2 = 1', np.allclose(M['beta'] @ M['beta'], I8))
    for k in (1, 2, 3):
        a = M['alpha%d' % k]
        ok('alpha_%d^2 = 1' % k, np.allclose(a @ a, I8))
        ok('{alpha_%d, beta} = 0' % k, np.allclose(a @ M['beta'] + M['beta'] @ a, 0))
        ok('[i, alpha_%d] = 0' % k, np.allclose(M['i'] @ a - a @ M['i'], 0))
        ok('alpha_%d symmetric' % k, np.allclose(a, a.T))
        for j in range(k + 1, 4):
            b = M['alpha%d' % j]
            ok('{alpha_%d, alpha_%d} = 0' % (k, j), np.allclose(a @ b + b @ a, 0))
        ok('T alpha_%d = -alpha_%d T' % (k, k), np.allclose(M['T'] @ a + a @ M['T'], 0))
    ok('[i, beta] = 0', np.allclose(M['i'] @ M['beta'] - M['beta'] @ M['i'], 0))
    ok('beta symmetric', np.allclose(M['beta'], M['beta'].T))
    ok('i antisymmetric', np.allclose(M['i'], -M['i'].T))
    ok('T^2 = -1', np.allclose(M['T'] @ M['T'], -I8))
    ok('T i = -i T (antilinear)', np.allclose(M['T'] @ M['i'] + M['i'] @ M['T'], 0))
    ok('T beta = beta T', np.allclose(M['T'] @ M['beta'] - M['beta'] @ M['T'], 0))
    return res


def entry(p, j):
    s = '+' if p[1][j] > 0 else '-'
    return '$%s%s$' % ('+' if s == '+' else '-', NAMES[p[0][j]])


def write(tab, fname):
    lines = [r'\begin{tabular}{l' + 'c' * 8 + '}', r'\toprule',
             'map & ' + ' & '.join('$%s$' % n for n in NAMES) + r' \\', r'\midrule']
    labels = [('i', r'$i$'), ('beta', r'$\beta$'), ('alpha1', r'$\alpha_1$'), ('alpha2', r'$\alpha_2$'), ('alpha3', r'$\alpha_3$'), ('T', r'$T$')]
    for k, lab in labels:
        lines.append(lab + ' & ' + ' & '.join(entry(tab[k], j) for j in range(8)) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(OUT, fname), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    bad = 0
    for tab, lab, fn in ((H, '1H', 'perm_1H.tex'), (B, '1B', 'perm_1B.tex')):
        res = checks(tab, lab)
        nb = [n for n, c in res if not c]
        print('%s: %d checks, %d failed %s' % (lab, len(res), len(nb), nb))
        bad += len(nb)
        write(tab, fn)
    # the two packings share T and differ in the other tables
    print('T tables equal:', H['T'] == B['T'])
    sys.exit(1 if bad else 0)
