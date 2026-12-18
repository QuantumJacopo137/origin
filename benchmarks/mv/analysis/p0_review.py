#!/usr/bin/env python3
"""Review of a priority set of the v3 campaign (default P0). Read-only on results/.

Usage (from the repo root):  python3 -I benchmarks/mv/analysis/p0_review.py [PRIO]
Writes: benchmarks/mv/analysis/v3_clean.csv   (all v3 rows, deduplicated, plus prio and ratio columns)
        benchmarks/mv/analysis/<prio>_summary.txt
Dedup rule: key = (system, charge, Z, type, prec, repeat, c_light); the LAST row in v3.csv wins.
Ratios are CF-4c / type (>1 means the type is faster / smaller) on the same (system, Z, prec, repeat, c_light).
Only standard library (csv, math): no pandas needed.
Also writes v3_median.csv (median of ok repeats per (system, Z, prec, type, c_light)). Both tables carry growth_cell (1 = CF-4c grid-growth cell).
Section (8) of the summary: headline rule on medians over ALL real-c cells, with/without P4, with/without growth cells, and a 4T-4c false-ok check.
"""
import csv, math, os, sys
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MV = os.path.dirname(HERE)
CSV_IN = os.path.join(MV, "results", "v3.csv")
JOBS = os.path.join(MV, "jobs_v3.txt")
CSV_OUT = os.path.join(HERE, "v3_clean.csv")
PRIO = sys.argv[1] if len(sys.argv) > 1 else "P0"
TYPES = ["2q", "1B", "1H", "4T-4c"]
CLIGHT = 137.035999084
RATIO_COLS = ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb", "nodes"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def cellkey(r):
    return (r["system"], int(fnum(r["Z"])), "%g" % fnum(r["prec"]), int(fnum(r["repeat"])), round(fnum(r["c_light"]), 6))


def lab(k):
    """system label of a cell; '*' marks a non-standard c_light (V5 larger-c runs)"""
    return k[0] + ("" if abs(k[4] - CLIGHT) < 1e-6 else "*")


def gmean(v):
    v = [x for x in v if x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


# --- manifest: job -> priority
prio_of = {}
for line in open(JOBS):
    f = line.split()
    if not f or f[0].startswith("#"):
        continue
    pr, sysn, typ, Z, prec, rep = f[:6]
    c = CLIGHT
    for e in f[6:]:
        if e.startswith("CLIGHT="):
            c = float(e.split("=", 1)[1])
    k = (sysn, int(Z), "%g" % float(prec), int(rep), round(c, 6))
    prio_of.setdefault((k, typ), pr)  # first occurrence wins

# --- dedup: last row per key
rows = list(csv.DictReader(open(CSV_IN, newline="")))
header = list(rows[0].keys()) if rows else []
last = OrderedDict()
ndup = defaultdict(int)
nsynth = 0
for r in rows:
    k = (cellkey(r), r["charge"], r["type"])
    ndup[k] += 1
    # guard: a runner-written placeholder row (status crash/killed/timeout, note 'exit N', iters 0) never replaces a real driver row
    # (the OneDrive write race of section 4.1 can make the runner believe a finished run wrote nothing). No such row exists so far.
    if k in last and r["status"] in ("crash", "killed", "timeout") and r["note"].startswith("exit") and last[k]["status"] not in ("crash", "killed", "timeout"):
        nsynth += 1
        continue
    last.pop(k, None)
    last[k] = r
clean = list(last.values())

# --- per-run log: node count per ITER line (results/v3_logs/<sys>_<type>_Z<Z>_p1e-<n>_r<rep>[_ENV...].log). Read only.
LOGDIR = os.path.join(MV, "results", "v3_logs")
LOGS = sorted(f for f in os.listdir(LOGDIR) if f.endswith(".log")) if os.path.isdir(LOGDIR) else []


def log_nodes(r):
    """(list of node counts per ITER line, log name) for row r; [] if no log is found."""
    pre = "%s_%s_Z%d_p1e%d_r%d" % (r["system"], r["type"], int(fnum(r["Z"])), round(math.log10(fnum(r["prec"]))), int(fnum(r["repeat"])))
    realc = abs(fnum(r["c_light"]) - CLIGHT) < 1e-6
    cand = [f for f in LOGS if (f == pre + ".log" or f.startswith(pre + "_")) and (("CLIGHT=" in f) != realc)]
    if not cand:
        return [], ""
    nodes = []
    for line in open(os.path.join(LOGDIR, cand[0]), errors="replace"):
        if line.startswith("ITER") and " nodes " in line:
            f = line.split()
            nodes.append(int(f[f.index("nodes") + 1]))
    return nodes, cand[0]


# --- ratios vs CF-4c of the same cell
ref = {cellkey(r): r for r in clean if r["type"] == "CF-4c"}
extra = ["prio", "n_rows_key", "log_iter_lines", "nodes_growth", "dE_vs_4c", "rel_dE_vs_4c", "dE_over_precE", "d_iters_vs_4c"] + ["ratio_" + c for c in RATIO_COLS]
for r in clean:
    ck = cellkey(r)
    r["prio"] = prio_of.get((ck, r["type"]), "")
    r["n_rows_key"] = ndup[(ck, r["charge"], r["type"])]
    nl, _ = log_nodes(r)
    r["log_iter_lines"] = len(nl)
    # max node count over the run / node count of the first iterate (>2 = the grid grew strongly during the SCF); empty if the log is truncated
    r["nodes_growth"] = "%.3f" % (max(nl) / nl[0]) if len(nl) >= 2 and nl[0] > 0 else ""
    b = ref.get(ck)
    good = b is not None and b["status"] == "ok" and r["status"] == "ok" and r["type"] != "CF-4c"
    for c in extra[4:]:
        r[c] = ""
    if not good:
        continue
    E, E4 = fnum(r["etot"]), fnum(b["etot"])
    r["dE_vs_4c"] = "%.6e" % (E - E4)
    r["rel_dE_vs_4c"] = "%.6e" % ((E - E4) / abs(E4))
    r["dE_over_precE"] = "%.4f" % (abs(E - E4) / (fnum(r["prec"]) * abs(E4)))
    r["d_iters_vs_4c"] = "%d" % (int(fnum(r["iters"])) - int(fnum(b["iters"])))
    for c in RATIO_COLS:
        x, y = fnum(r[c]), fnum(b[c])
        r["ratio_" + c] = "%.4f" % (y / x) if x > 0 and y > 0 else ""

# CF-4c grid-growth cell flag (cell = system, Z, prec, c_light; any repeat): CF-4c log growth > 2, or stored ratio CF-4c/type > 2 (truncated log)
GROWTH = set()
for r in clean:
    if (r["type"] == "CF-4c" and fnum(r["nodes_growth"]) > 2) or (r["ratio_stored_kb"] and float(r["ratio_stored_kb"]) > 2):
        k_ = cellkey(r)
        GROWTH.add((k_[0], k_[1], k_[2], k_[4]))
extra.append("growth_cell")
for r in clean:
    k_ = cellkey(r)
    r["growth_cell"] = "1" if (k_[0], k_[1], k_[2], k_[4]) in GROWTH else "0"

os.makedirs(HERE, exist_ok=True)
with open(CSV_OUT, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=header + extra)
    w.writeheader()
    for r in clean:
        w.writerow({k: r.get(k, "") for k in header + extra})

# --- summary for the chosen priority
out = []
P = lambda s="": out.append(s)
sel = [r for r in clean if r["prio"] == PRIO]
cells = sorted({cellkey(r) for r in sel}, key=lambda k: (k[2], k[0], k[1]))
want = {}
for (k, typ), pr in prio_of.items():
    if pr == PRIO:
        want.setdefault(k, set()).add(typ)
P(f"Review of {PRIO}: {len(want)} cells in manifest, {len(cells)} with rows; clean rows {len(sel)}; v3.csv rows {len(rows)} -> {len(clean)} after dedup; runner placeholder rows ignored (real row kept): {nsynth}")
P("Duplicated keys: " + (", ".join("%s %s Z%d %s r%d" % (k[0][0], k[2], k[0][1], k[0][2], k[0][3]) for k, n in ndup.items() if n > 1) or "none"))
P()
P("(1) completeness / status")
holes = []
for k in sorted(want):
    for t in sorted(want[k]):
        r = next((x for x in clean if cellkey(x) == k and x["type"] == t), None)
        if r is None or r["status"] != "ok":
            holes.append(f"  {k} {t}: {'missing' if r is None else r['status']}")
P("\n".join(holes) if holes else "  all P-set jobs present with status ok")
P()
P("(2,3) energy and iterations vs CF-4c  |dE|/(prec|E|) (flag >1), d_iters (flag >2)")
P("%-7s %3s %6s | %-34s | %-26s | %s" % ("system", "Z", "prec", "dE/(prec|E|) 2q 1B 1H", "iters 4c/2q/1B/1H", "flags"))
eflags, iflags = [], []
for k in cells:
    b = ref.get(k)
    rs = {r["type"]: r for r in sel if cellkey(r) == k}
    es, its, fl = [], [b["iters"] if b else "-"], []
    for t in ["2q", "1B", "1H"]:
        r = rs.get(t)
        v = r["dE_over_precE"] if r else ""
        es.append(v or "-")
        its.append(r["iters"] if r else "-")
        if v and float(v) > 1:
            fl.append(f"E:{t}")
            eflags.append((k, t, v))
        if r and r["d_iters_vs_4c"] and abs(int(r["d_iters_vs_4c"])) > 2:
            fl.append(f"it:{t}{int(r['d_iters_vs_4c']):+d}")
            iflags.append((k, t, r["d_iters_vs_4c"]))
    P("%-7s %3d %6s r%d | %-34s | %-26s | %s" % (lab(k), k[1], k[2], k[3], " ".join(es), "/".join(its), " ".join(fl)))
P()
P("(4) ratios CF-4c/type per cell (T=wall_s, Ti=wall_per_iter, M=rss_peak, Mn=rss_net, S=stored_kb)")
names = [("T", "wall_s"), ("Ti", "wall_per_iter"), ("M", "rss_peak_mb"), ("Mn", "rss_net_mb"), ("S", "stored_kb")]
P("%-7s %3s %6s | " % ("system", "Z", "prec") + " | ".join("%-20s" % ("%s 2q/1B/1H" % n) for n, _ in names))
for k in cells:
    rs = {r["type"]: r for r in sel if cellkey(r) == k}
    parts = []
    for n, c in names:
        parts.append("%-20s" % "/".join(("%.2f" % float(rs[t]["ratio_" + c])) if t in rs and rs[t]["ratio_" + c] else "-" for t in ["2q", "1B", "1H"]))
    P("%-7s %3d %6s r%d | " % (lab(k), k[1], k[2], k[3]) + " | ".join(parts))
P()
P("Summary per type (gmean | median | min | max | fraction >1 | n)")
summ = {}
for t in TYPES:
    for n, c in names:
        v = [float(r["ratio_" + c]) for r in sel if r["type"] == t and r["ratio_" + c]]
        if not v:
            continue
        vs = sorted(v)
        med = vs[len(vs) // 2] if len(vs) % 2 else 0.5 * (vs[len(vs) // 2 - 1] + vs[len(vs) // 2])
        fr = sum(x > 1 for x in v) / len(v)
        summ[(t, n)] = (gmean(v), fr, len(v))
        P("  %-5s %-3s gmean %6.3f  median %6.3f  min %6.3f  max %6.3f  frac>1 %4.2f  n=%d" % (t, n, gmean(v), med, vs[0], vs[-1], fr, len(v)))
    for sub in sorted({"%g" % fnum(r["prec"]) for r in sel}, key=float):
        cond = lambda r, sub=sub: "%g" % fnum(r["prec"]) == sub
        v = [float(r["ratio_wall_s"]) for r in sel if r["type"] == t and r["ratio_wall_s"] and cond(r)]
        m = [float(r["ratio_rss_peak_mb"]) for r in sel if r["type"] == t and r["ratio_rss_peak_mb"] and cond(r)]
        if v:
            P("        subset prec %s: T gmean %.3f, M gmean %.3f (n=%d)" % (sub, gmean(v), gmean(m), len(v)))
P()
P("Headline rule (plan section 7) on PER-RUN rows of this set (no medians; for medians see (6b)), PRELIMINARY (gmean(2) = gmean(1))")
for t in ["2q", "1B", "1H"]:
    res = []
    for n in ["T", "M", "Mn"]:
        if (t, n) in summ:
            g, fr, nn = summ[(t, n)]
            res.append((n, g >= 1.2 and fr >= 0.8, g, fr))
    d = {n: (p, g, fr) for n, p, g, fr in res}
    if "T" in d and "M" in d:
        mpass = d["M"][0] and d.get("Mn", (False,))[0]
        P("  %-3s T: %s (gmean %.2f, frac %.2f)   M: %s (peak gmean %.2f frac %.2f; net gmean %.2f frac %.2f)" % (
            t, "PASS" if d["T"][0] else "fail", d["T"][1], d["T"][2], "PASS" if mpass else "fail",
            d["M"][1], d["M"][2], d["Mn"][1], d["Mn"][2]))
P()
# CF-4c grid growth: the reference's own trees grow > 2x during the SCF in some cells (logs), which inflates T, M and S of that cell
grow = {k: fnum(b["nodes_growth"]) for k, b in ref.items() if b["nodes_growth"]}
# fallback when the CF-4c log is truncated: the final CF-4c stored size exceeds 2x that of some type in the same cell
big_s = {cellkey(r) for r in sel if r["ratio_stored_kb"] and float(r["ratio_stored_kb"]) > 2.0}
gcells = sorted(k for k in cells if grow.get(k, 1.0) > 2.0 or (k not in grow and k in big_s))
P("CF-4c grid growth >2x during the SCF (max nodes / first-iterate nodes from v3_logs; 'S' = log truncated, flagged by stored ratio >2): " +
  (", ".join("%s Z%d %s (%s)" % (lab(k), k[1], k[2], ("%.1fx" % grow[k]) if k in grow else "S") for k in gcells) or "none"))
nolog = sorted(k for k in cells if k in ref and not ref[k]["nodes_growth"])
if nolog:
    P("  CF-4c log truncated or missing (growth unknown): " + ", ".join("%s Z%d %s" % (lab(k), k[1], k[2]) for k in nolog))
P("Ratio gmeans per precision / system, without the CF-4c grid-growth cells in brackets [..] (T | M | S):")
precs = sorted({k[2] for k in cells}, key=float)
for t in ["2q", "1B", "1H"]:
    for grp, f in [("prec " + p, lambda r, p=p: "%g" % fnum(r["prec"]) == p) for p in precs] + \
                  [("sys " + s_, lambda r, s_=s_: r["system"] == s_) for s_ in sorted({k[0] for k in cells})]:
        rr = [r for r in sel if r["type"] == t and r["ratio_wall_s"] and f(r)]
        if not rr:
            continue
        rk = [r for r in rr if cellkey(r) not in gcells]
        g = lambda L, c: gmean([float(r["ratio_" + c]) for r in L])
        P("  %-3s %-12s n=%2d  T %5.2f M %5.2f S %5.2f   [n=%2d  T %5.2f M %5.2f S %5.2f]" % (
            t, grp, len(rr), g(rr, "wall_s"), g(rr, "rss_peak_mb"), g(rr, "stored_kb"), len(rk), g(rk, "wall_s"), g(rk, "rss_peak_mb"), g(rk, "stored_kb")))
P("Headline rule without the CF-4c grid-growth cells (PRELIMINARY):")
for t in ["2q", "1B", "1H"]:
    rk = [r for r in sel if r["type"] == t and r["ratio_wall_s"] and cellkey(r) not in gcells]
    if not rk:
        continue
    o = []
    for n, c in [("T", "wall_s"), ("M", "rss_peak_mb"), ("Mn", "rss_net_mb")]:
        v = [float(r["ratio_" + c]) for r in rk]
        gm, fr = gmean(v), sum(x > 1 for x in v) / len(v)
        o.append("%s %s (gmean %.2f frac %.2f)" % (n, "PASS" if gm >= 1.2 and fr >= 0.8 else "fail", gm, fr))
    P("  %-3s n=%d  " % (t, len(rk)) + "   ".join(o))
P()
P("(4b) precision scans (all clean ok rows, repeat 1, real c; P0 gives 1e-4): slope = d log10(y) / d log10(1/prec), least squares")


def slope(pts):
    if len(pts) < 2:
        return float("nan")
    xs = [-math.log10(p) for p, _ in pts]
    ys = [math.log10(y) for _, y in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else float("nan")


scan = defaultdict(dict)
for r in clean:
    if r["status"] == "ok" and int(fnum(r["repeat"])) == 1 and abs(fnum(r["c_light"]) - CLIGHT) < 1e-6:
        scan[(r["system"], int(fnum(r["Z"])), r["type"])][fnum(r["prec"])] = r
scan_sys = sorted({(k[0], k[1]) for k in cells})
P("%-7s %3s %-6s | %-24s | %-24s | %-24s | slopes T/M/S" % ("system", "Z", "type", "wall_s 1e-3/1e-4/1e-5", "rss_peak_mb", "stored_kb"))
slopes = defaultdict(list)
for sz in scan_sys:
    for t in ["CF-4c", "2q", "1B", "1H"]:
        d = scan.get(sz + (t,), {})
        if len(d) < 2:
            continue
        cols, sl = [], []
        for c in ["wall_s", "rss_peak_mb", "stored_kb"]:
            cols.append("/".join(("%.0f" % fnum(d[p][c])) if p in d else "-" for p in [1e-3, 1e-4, 1e-5]))
            s_ = slope([(p, fnum(d[p][c])) for p in d if fnum(d[p][c]) > 0])
            sl.append(s_)
            if len(d) == 3:
                slopes[(t, c)].append(s_)
        P("%-7s %3d %-6s | %-24s | %-24s | %-24s | %5.2f %5.2f %5.2f" % (sz + (t,) + tuple(cols) + tuple(sl)))
P("Median slope per type over full 3-point scans (T / M / S):")
for t in ["CF-4c", "2q", "1B", "1H"]:
    v = [sorted(slopes[(t, c)]) for c in ["wall_s", "rss_peak_mb", "stored_kb"]]
    if v[0]:
        P("  %-6s n=%2d  %5.2f %5.2f %5.2f" % (t, len(v[0]), *[x[len(x) // 2] for x in v]))
# H-like: error against the radial Dirac reference (same Gaussian nucleus), results/reference.csv
REFCSV = os.path.join(MV, "results", "reference.csv")
if os.path.exists(REFCSV):
    eref = {int(x["Z"]): fnum(x["eps_ref"]) for x in csv.DictReader(open(REFCSV)) if x["system"] == "hlike"}
    P()
    P("H-like energy error vs radial Dirac reference (results/reference.csv): |E-Eref|/(prec|Eref|) at 1e-3/1e-4/1e-5, signed E-Eref (Ha) at 1e-5, order = d log|err| / d log prec")
    for Z in sorted(eref):
        for t in ["CF-4c", "2q", "1B", "1H"]:
            d = scan.get(("hlike", Z, t), {})
            if not d:
                continue
            err = {p: fnum(d[p]["etot"]) - eref[Z] for p in d}
            rel = "/".join(("%.2f" % (abs(err[p]) / (p * abs(eref[Z])))) if p in err else "-" for p in [1e-3, 1e-4, 1e-5])
            o = -slope([(p, abs(e)) for p, e in err.items() if abs(e) > 0])
            P("  Z=%2d %-6s %-20s  dE(1e-5) %+.3e  order %5.2f" % (Z, t, rel, err.get(1e-5, float("nan")), o))
P()
P("(5) anomalies")
for r in sel:
    note = []
    if fnum(r["rss_net_mb"]) <= 0 or fnum(r["rss_peak_mb"]) < fnum(r["rss_base_mb"]):
        note.append("rss_net<=0 or peak<base")
    if r["status"] == "ok" and fnum(r["max_update_norm"]) > 10 * fnum(r["prec"]):
        note.append("update_norm %.2e > 10 prec" % fnum(r["max_update_norm"]))
    if abs(fnum(r["c_light"]) - CLIGHT) > 1e-6:
        note.append("c_light %s (V5 larger-c run, expected)" % r["c_light"])
    if r["status"] == "ok" and int(r["log_iter_lines"]) < int(fnum(r["iters"])):
        note.append("log has %s ITER lines for %s iterations (truncated log; CSV row is fine)" % (r["log_iter_lines"], r["iters"]))
    if int(fnum(r["omp_threads"])) != 4:
        note.append("omp_threads %s" % r["omp_threads"])
    if r["ratio_ok"] != ("0" if r["type"] == "4T-4c" else "1"):
        note.append("ratio_ok %s" % r["ratio_ok"])
    if note:
        P("  %s %s Z%s %s: %s" % (r["system"], r["type"], r["Z"], r["prec"], "; ".join(note)))
# monotonic trends in Z for the iso-electronic series at fixed prec and type
for sysn in ["hlike", "helike", "belike"]:
    for t in ["CF-4c"] + TYPES:
        for prec in sorted({k[2] for k in cells}):
            for rep in sorted({k[3] for k in cells}):
                pts = sorted(((cellkey(r)[1], r) for r in sel if r["system"] == sysn and r["type"] == t and "%g" % fnum(r["prec"]) == prec
                              and int(fnum(r["repeat"])) == rep), key=lambda x: x[0])
                if len(pts) < 3:
                    continue
                for c in ["stored_kb", "rss_peak_mb"]:
                    v = [fnum(r[c]) for _, r in pts]
                    bad = [pts[i + 1][0] for i in range(len(v) - 1) if v[i + 1] < 0.9 * v[i]]
                    if bad:
                        P("  non-monotonic %s %s %s %s r%d: drops >10%% at Z=%s  (%s)" % (c, sysn, t, prec, rep, bad, ", ".join("%g" % x for x in v)))
P()

# ======================================================================================
# (6) medians over repeats (all sets): v3_median.csv. Group = (system, Z, prec, type, c_light), status ok rows only.
# Median of 3 = middle value, of 2 = mean. spread = (max - min) / median.
# 'abnormal' repeat (plan 5.2): wall_per_iter > 3x the median of its own repeats.
MED_OUT = os.path.join(HERE, "v3_median.csv")
MED_COLS = ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb", "iters", "etot"]


def median(v):
    v = sorted(v)
    n = len(v)
    return float("nan") if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def gkey(r):
    k = cellkey(r)
    return (k[0], k[1], k[2], k[4])  # cell without repeat


groups = defaultdict(lambda: defaultdict(list))  # gk -> type -> ok rows
nall = defaultdict(lambda: defaultdict(int))     # gk -> type -> rows of any status
for r in clean:
    nall[gkey(r)][r["type"]] += 1
    if r["status"] == "ok":
        groups[gkey(r)][r["type"]].append(r)
med = {}  # (gk, type) -> dict
for gk, bt in groups.items():
    for t, rr in bt.items():
        d = {"n_repeats": len(rr), "n_rows_any_status": nall[gk][t], "repeats": "/".join(sorted(r["repeat"] for r in rr))}
        for c in MED_COLS:
            v = [fnum(r[c]) for r in rr]
            m = median(v)
            d["med_" + c], d["min_" + c], d["max_" + c] = m, min(v), max(v)
            d["spread_" + c] = (max(v) - min(v)) / abs(m) if m else float("nan")
        wpi = d["med_wall_per_iter"]
        d["n_abnormal"] = sum(fnum(r["wall_per_iter"]) > 3 * wpi for r in rr)
        d["prio"] = "/".join(sorted({r["prio"] for r in rr if r["prio"]}))
        d["ratio_ok"] = rr[0]["ratio_ok"]
        d["charge"] = rr[0]["charge"]
        d["c_light_raw"] = rr[0]["c_light"]
        d["growth_cell"] = "1" if gk in GROWTH else "0"
        med[(gk, t)] = d
for (gk, t), d in med.items():
    b = med.get((gk, "CF-4c"))
    for c in ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb"]:
        d["mratio_" + c] = (b["med_" + c] / d["med_" + c]) if (b and t != "CF-4c" and d["med_" + c] > 0 and b["med_" + c] > 0) else float("nan")
    if b and t != "CF-4c":
        E4 = b["med_etot"]
        d["dE_med_vs_4c"] = d["med_etot"] - E4
        d["dE_med_over_precE"] = abs(d["med_etot"] - E4) / (float(gk[2]) * abs(E4))
    else:
        d["dE_med_vs_4c"] = d["dE_med_over_precE"] = float("nan")
mcols = ["system", "charge", "Z", "prec", "type", "c_light", "prio", "ratio_ok", "growth_cell", "n_repeats", "n_rows_any_status", "repeats", "n_abnormal"]
for c in MED_COLS:
    mcols += ["med_" + c, "min_" + c, "max_" + c, "spread_" + c]
mcols += ["dE_med_vs_4c", "dE_med_over_precE"] + ["mratio_" + c for c in ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb"]]


def fmt(x):
    if isinstance(x, float):
        return "" if not math.isfinite(x) else ("%.12g" % x)
    return x


with open(MED_OUT, "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(mcols)
    for (gk, t) in sorted(med, key=lambda x: (x[0][2], x[0][0], x[0][1], x[0][3], x[1])):
        d = med[(gk, t)]
        base = {"system": gk[0], "Z": gk[1], "prec": gk[2], "type": t, "c_light": d["c_light_raw"]}
        w.writerow([fmt(base.get(c, d.get(c, ""))) for c in mcols])

# cells of this set (without repeat), and whether the set has repeats > 1
setcells = sorted({gkey(r) for r in sel}, key=lambda k: (k[2], k[0], k[1]))
if any(int(fnum(r["repeat"])) > 1 for r in sel):
    P("(6) repeats: spread = (max-min)/median over ok repeats, per (cell, type); median wall_s; iters per repeat; etot range")
    P("%-7s %3s %6s %-6s | n | %-9s %-7s %-7s %-7s %-7s | %-9s | %s" % ("system", "Z", "prec", "type", "med T(s)", "sprT", "sprTi", "sprM", "sprS", "iters", "etot max-min (Ha) / (prec|E|)"))
    big, eid, eall, sp_all = [], 0, 0, defaultdict(list)
    for gk in setcells:
        for t in ["CF-4c", "2q", "1B", "1H"]:
            d = med.get((gk, t))
            if not d:
                continue
            rr = sorted(groups[gk][t], key=lambda r: r["repeat"])
            de = d["max_etot"] - d["min_etot"]
            eall += 1
            eid += de == 0
            its = "/".join(r["iters"] for r in rr)
            P("%-7s %3d %6s %-6s | %d | %9.1f %7.3f %7.3f %7.3f %7.3f | %-9s | %.2e / %.2e%s" % (
                gk[0], gk[1], gk[2], t, d["n_repeats"], d["med_wall_s"], d["spread_wall_s"], d["spread_wall_per_iter"], d["spread_rss_peak_mb"],
                d["spread_stored_kb"], its, de, de / (float(gk[2]) * abs(d["med_etot"])), "  ABNORMAL x%d" % d["n_abnormal"] if d["n_abnormal"] else ""))
            if d["n_repeats"] >= 2:
                sp_all[t].append(d["spread_wall_s"])
                if d["spread_wall_s"] > 0.10:
                    big.append("%s Z%d %s %s %.0f%%" % (gk[0], gk[1], gk[2], t, 100 * d["spread_wall_s"]))
    P("Time spread (wall_s) per type, median / max over cells with >=2 repeats: " + "; ".join(
        "%s %.3f / %.3f (n=%d)" % (t, median(v), max(v), len(v)) for t, v in sp_all.items()))
    P("Cells with wall_s spread > 10%%: %d: %s" % (len(big), ", ".join(big) or "none"))
    P("Energies bit-identical across repeats in %d of %d (cell, type) groups" % (eid, eall))
    # per-repeat ratio scatter: ratio of the same cell from each repeat, vs ratio of medians
    P("Per-repeat T ratio range (CF-4c r_i / type r_i, same repeat) vs ratio of medians, per type: max relative range (max-min)/median")
    for t in ["2q", "1B", "1H"]:
        rng = []
        for gk in setcells:
            byr = {r["repeat"]: fnum(r["wall_s"]) for r in groups[gk].get(t, [])}
            br = {r["repeat"]: fnum(r["wall_s"]) for r in groups[gk].get("CF-4c", [])}
            v = [br[x] / byr[x] for x in byr if x in br]
            if len(v) >= 2:
                rng.append(((max(v) - min(v)) / median(v), gk))
        if rng:
            rng.sort()
            P("  %-3s median %.3f, max %.3f (%s Z%d %s), n=%d" % (t, median([x for x, _ in rng]), rng[-1][0], rng[-1][1][0], rng[-1][1][1], rng[-1][1][2], len(rng)))
    P()

# (6b) median-based ratios and headline rule on the P0 cells (cells of P0, all repeats available)
p0cells = sorted({gkey(r) for r in clean if r["prio"] == "P0"}, key=lambda k: (k[2], k[0], k[1]))
if PRIO != "P0" and any(med.get((gk, "CF-4c"), {}).get("n_repeats", 0) > 1 for gk in p0cells):
    # CF-4c grid-growth cells (any repeat): log growth > 2 or stored ratio > 2
    gro = set()
    for r in clean:
        if gkey(r) in p0cells and ((r["type"] == "CF-4c" and fnum(r["nodes_growth"]) > 2) or (r["ratio_stored_kb"] and float(r["ratio_stored_kb"]) > 2)):
            gro.add(gkey(r))
    P("(6b) ratios of medians CF-4c/type on the %d P0 cells (n = repeats CF-4c/2q/1B/1H; T, Ti, M, Mn, S)" % len(p0cells))
    P("%-7s %3s %6s %-9s | %-17s | %-17s | %-17s | %-17s | %-17s" % ("system", "Z", "prec", "n", "T 2q/1B/1H", "Ti", "M", "Mn", "S"))
    for gk in p0cells:
        ns = "/".join(str(med.get((gk, t), {}).get("n_repeats", 0)) for t in ["CF-4c", "2q", "1B", "1H"])
        parts = []
        for c in ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb"]:
            parts.append("%-17s" % "/".join(("%.2f" % med[(gk, t)]["mratio_" + c]) if (gk, t) in med and math.isfinite(med[(gk, t)]["mratio_" + c]) else "-" for t in ["2q", "1B", "1H"]))
        P("%-7s %3d %6s %-9s | " % (gk[0], gk[1], gk[2], ns) + " | ".join(parts) + ("  [CF-4c grid growth]" if gk in gro else ""))
    abn = {gk for gk in p0cells for t in ["CF-4c", "2q", "1B", "1H"] if med.get((gk, t), {}).get("n_abnormal", 0)}
    P("Abnormal cells (a repeat with wall_per_iter > 3x its median, any type): " + (", ".join("%s Z%d %s" % (g[0], g[1], g[2]) for g in sorted(abn)) or "none"))
    P("CF-4c grid-growth cells (any repeat): " + (", ".join("%s Z%d %s" % (g[0], g[1], g[2]) for g in sorted(gro)) or "none"))
    P("Headline rule (plan 7) on MEDIANS, P0 cells, PRELIMINARY (1e-5 cells still have 1 repeat until P3):")
    for t in ["2q", "1B", "1H"]:
        o = []
        for lab_, sub in [("all", p0cells), ("no-growth", [g for g in p0cells if g not in gro])]:
            seg = []
            for n, c in [("T", "wall_s"), ("Ti", "wall_per_iter"), ("M", "rss_peak_mb"), ("Mn", "rss_net_mb"), ("S", "stored_kb")]:
                v = [med[(g, t)]["mratio_" + c] for g in sub if (g, t) in med and math.isfinite(med[(g, t)]["mratio_" + c])]
                v2 = [med[(g, t)]["mratio_" + c] for g in sub if g not in abn and (g, t) in med and math.isfinite(med[(g, t)]["mratio_" + c])]
                if not v:
                    continue
                g1, g2, fr = gmean(v), gmean(v2), sum(x > 1 for x in v) / len(v)
                ok = g1 >= 1.2 and g2 >= 1.2 and fr >= 0.8
                seg.append((n, ok, g1, g2, fr, len(v)))
            d = {s[0]: s for s in seg}
            txt_ = "  ".join("%s %.2f/%.2f f%.2f%s" % (s[0], s[2], s[3], s[4], "" if s[0] in ("Ti", "S") else (" P" if s[1] else " f")) for s in seg)
            tp = d["T"][1]
            mp = d["M"][1] and d["Mn"][1]
            o.append("%s n=%d: T %s, M %s | %s" % (lab_, d["T"][5], "PASS" if tp else "fail", "PASS" if mp else "fail", txt_))
        P("  %-3s %s" % (t, o[0]))
        P("      %s" % o[1])
    for t in ["2q", "1B", "1H"]:
        for p in sorted({g[2] for g in p0cells}, key=float):
            v = [med[(g, t)]["mratio_wall_s"] for g in p0cells if g[2] == p and (g, t) in med and math.isfinite(med[(g, t)]["mratio_wall_s"])]
            m = [med[(g, t)]["mratio_rss_peak_mb"] for g in p0cells if g[2] == p and (g, t) in med and math.isfinite(med[(g, t)]["mratio_rss_peak_mb"])]
            if v:
                P("    %-3s prec %s: T gmean %.3f (frac %.2f), M gmean %.3f, n=%d" % (t, p, gmean(v), sum(x > 1 for x in v) / len(v), gmean(m), len(v)))
    P()

# (7) 4T-4c cross-check (legacy four-tree drivers; energy cross-check; times/memory compared for information only)
t4 = [r for r in sel if r["type"] == "4T-4c"]
if t4:
    P("(7) 4T-4c vs CF-4c (CF-4c = median over its ok repeats). dE = E(4T) - E(CF-4c med); ratios CF-4c/4T (>1 = 4T-4c faster/smaller)")
    P("%-7s %3s %6s | %-6s %-11s %-9s | %-9s | %-6s %-6s %-6s %-6s %-6s | %s" % ("system", "Z", "prec", "status", "dE (Ha)", "dE/prE", "it 4T/4c", "T", "Ti", "M", "Mn", "S", "notes"))
    acc = defaultdict(list)
    for r in sorted(t4, key=lambda r: (gkey(r)[2], gkey(r)[0], gkey(r)[1])):
        gk = gkey(r)
        b = med.get((gk, "CF-4c"))
        if r["status"] != "ok" or not b:
            P("%-7s %3d %6s | %-6s (no CF-4c ok median or not ok)" % (gk[0], gk[1], gk[2], r["status"]))
            continue
        E, E4 = fnum(r["etot"]), b["med_etot"]
        rat = [b["med_" + c] / fnum(r[c]) if fnum(r[c]) > 0 else float("nan") for c in ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb"]]
        for n, x in zip(["T", "Ti", "M", "Mn", "S"], rat):
            acc[n].append(x)
        acc["dE"].append(abs(E - E4) / (float(gk[2]) * abs(E4)))
        nt = []
        if fnum(r["rss_base_mb"]) == 0:
            nt.append("rss_base=0")
        if r["start_guess"] != "v3":
            nt.append("guess=" + r["start_guess"])
        P("%-7s %3d %6s | %-6s %+.3e %9.3f | %3s/%-5s | %6.2f %6.2f %6.2f %6.2f %6.2f | %s" % (
            gk[0], gk[1], gk[2], r["status"], E - E4, abs(E - E4) / (float(gk[2]) * abs(E4)), r["iters"], "%g" % b["med_iters"], *rat, " ".join(nt)))
    P("  gmeans CF-4c/4T: " + "  ".join("%s %.2f (min %.2f max %.2f, frac>1 %.2f)" % (n, gmean(acc[n]), min(acc[n]), max(acc[n]), sum(x > 1 for x in acc[n]) / len(acc[n]))
                                         for n in ["T", "Ti", "M", "Mn", "S"] if acc[n]))
    if acc["dE"]:
        P("  |dE|/(prec|E|): max %.3f, median %.3f (gate limit 1)" % (max(acc["dE"]), median(acc["dE"])))
    P()
# (8) headline rule (plan 7) on MEDIANS over ALL real-c ratio cells (all priorities), with and without the P4 rows,
# with and without the CF-4c grid-growth cells, and per precision. Cell = (system, Z, prec); ratio = median CF-4c / median type.
def med_ratios(rows):
    """(gk, type) -> {metric: ratio of medians CF-4c/type}, from status-ok rows with ratio_ok=1 and real c"""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["status"] == "ok" and r["ratio_ok"] == "1" and abs(fnum(r["c_light"]) - CLIGHT) < 1e-6:
            g[gkey(r)][r["type"]].append(r)
    out_ = {}
    for gk, bt in g.items():
        if "CF-4c" not in bt:
            continue
        for t in ["2q", "1B", "1H"]:
            if t not in bt:
                continue
            d = {}
            for n, c in [("T", "wall_s"), ("Ti", "wall_per_iter"), ("M", "rss_peak_mb"), ("Mn", "rss_net_mb"), ("S", "stored_kb")]:
                a, b_ = median([fnum(r[c]) for r in bt["CF-4c"]]), median([fnum(r[c]) for r in bt[t]])
                d[n] = a / b_ if a > 0 and b_ > 0 else float("nan")
            d["n"] = (len(bt["CF-4c"]), len(bt[t]))
            out_[(gk, t)] = d
    return out_


gro_all = GROWTH
P("(8) headline rule (plan 7) on MEDIANS, ALL real-c cells of all priorities (gmean >= 1.2 and frac>1 >= 0.8; gmean(2) = gmean(1) when no abnormal repeat)")
P("CF-4c grid-growth cells (any repeat, any prio; log growth >2 or stored ratio >2): %d: %s" % (
    len(gro_all), ", ".join("%s Z%d %s" % (g[0], g[1], g[2]) for g in sorted(gro_all, key=lambda k: (k[2], k[0], k[1])))))
CORE = {"0.001", "0.0001", "1e-05"}
for lab_d, rows_ in [("with P4", clean), ("without P4", [r for r in clean if r["prio"] != "P4"])]:
    mr = med_ratios(rows_)
    for lab_p, pset in [("prec 1e-3..1e-5", CORE), ("prec 1e-3..1e-6", CORE | {"1e-06"})]:
        for lab_g, keepg in [("all", True), ("no growth", False)]:
            P("  [%s | %s | %s]" % (lab_d, lab_p, lab_g))
            for t in ["2q", "1B", "1H"]:
                cs = [d for (gk, tt), d in mr.items() if tt == t and gk[2] in pset and (keepg or gk not in gro_all)]
                if not cs:
                    continue
                seg, vd = [], {}
                for n in ["T", "Ti", "M", "Mn", "S"]:
                    v = [d[n] for d in cs if math.isfinite(d[n])]
                    g_, fr = gmean(v), sum(x > 1 for x in v) / len(v)
                    vd[n] = g_ >= 1.2 and fr >= 0.8
                    seg.append("%s %.2f (f%.2f)" % (n, g_, fr))
                P("    %-3s n=%2d  T %s  M %s | %s" % (t, len(cs), "PASS" if vd["T"] else "fail", "PASS" if vd["M"] and vd["Mn"] else "fail", "  ".join(seg)))
mr = med_ratios(clean)
P("  per precision (with P4, all cells): T gmean (frac) / M gmean (frac) / S gmean, n")
for t in ["2q", "1B", "1H"]:
    for p in sorted({gk[2] for (gk, tt) in mr if tt == t}, key=float):
        cs = [d for (gk, tt), d in mr.items() if tt == t and gk[2] == p]
        f_ = lambda n: (gmean([d[n] for d in cs]), sum(d[n] > 1 for d in cs) / len(cs))
        P("    %-3s %-7s T %.2f (%.2f)  M %.2f (%.2f)  S %.2f  n=%d" % (t, p, *f_("T"), *f_("M"), f_("S")[0], len(cs)))
# 4T-4c false-ok check: a 4T-4c ok row far from the 1B/CF-4c energy of the same cell (legacy energy-only stop on a wrong state)
P("  4T-4c 'false ok' check (|E(4T) - E(ref)| / (prec|E(ref)|) > 10, ref = CF-4c ok median, else 1B ok median, else CF-4c/1B ok median of the same system at any prec):")
nfo = 0
for r in clean:
    if r["type"] != "4T-4c" or r["status"] != "ok":
        continue
    gk = gkey(r)
    rr = [fnum(x["etot"]) for x in clean if gkey(x) == gk and x["type"] == "CF-4c" and x["status"] == "ok"] or \
         [fnum(x["etot"]) for x in clean if gkey(x) == gk and x["type"] == "1B" and x["status"] == "ok"] or \
         [fnum(x["etot"]) for x in clean if (x["system"], x["Z"]) == (r["system"], r["Z"]) and x["type"] in ("CF-4c", "1B") and x["status"] == "ok"]  # same system, any prec
    if rr:
        Er = median(rr)
        q = abs(fnum(r["etot"]) - Er) / (float(gk[2]) * abs(Er))
        if q > 10:
            nfo += 1
            P("    %s Z%d %s: E(4T) %.6f vs ref %.6f, ratio %.1f" % (gk[0], gk[1], gk[2], fnum(r["etot"]), Er, q))
if not nfo:
    P("    none")
P()
P("Builds/hashes in %s: %s" % (PRIO, sorted({(r["git_hash"], r["build_id"]) for r in sel})))
txt = "\n".join(out) + "\n"
open(os.path.join(HERE, f"{PRIO.lower()}_summary.txt"), "w").write(txt)
print(txt)
