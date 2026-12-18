#!/usr/bin/env python3
"""Build the paper CSV files of the v3 campaign (stdlib only, no pandas).

Inputs : benchmarks/mv/results/v3.csv      raw rows (append-only, may hold duplicates)
         benchmarks/mv/results/v3_logs/    per-run logs (ITER / it lines, STAGE lines)
         benchmarks/mv/jobs_v3.txt         priorities (P0..P4)
Outputs: paper/MRCPP_on_steroids/figures/data/v3/*.csv

Cleaning rule: key = (system, charge, Z, type, prec, repeat, c_light); the LAST row per key
wins; a runner placeholder row (status crash/killed/timeout, note 'exit N') never replaces a
real row. Rows with ratio_ok=0 (4T-4c) stay in the clean table and in the energy check, but
never enter a ratio or headline.

Run from anywhere:   python3 benchmarks/mv/analysis/make_paper_csv.py
"""
import collections
import csv
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MV = os.path.join(ROOT, "benchmarks", "mv")
RES = os.path.join(MV, "results")
LOGS = os.path.join(RES, "v3_logs")
TREES = os.path.join(RES, "v3_trees")
OUT = os.path.join(ROOT, "paper", "MRCPP_on_steroids", "figures", "data", "v3")

C_REAL = 137.035999          # real c, 6 decimals (137.035999084)
RATIO_TYPES = ("2q", "1B", "1H")
ALL_TYPES = ("CF-4c", "2q", "1B", "1H", "4T-4c")
SYS_ORDER = {"hlike": 0, "helike": 1, "belike": 2, "lih": 3, "hgh": 4, "hgh1e": 5}
TYPE_ORDER = {t: i for i, t in enumerate(ALL_TYPES)}

# The 14 CF-4c grid-growth cells (report section 4): (system, prec, Z), real c, all types.
GROWTH_CELLS = {
    ("belike", "0.001", 10),
    ("belike", "0.0001", 4), ("belike", "0.0001", 10), ("hgh", "0.0001", 80),
    ("belike", "1e-05", 36), ("belike", "1e-05", 80),
    ("helike", "1e-05", 10), ("helike", "1e-05", 18), ("helike", "1e-05", 36), ("helike", "1e-05", 54),
    ("hlike", "1e-05", 18), ("hlike", "1e-05", 54),
    ("hgh", "1e-05", 80), ("lih", "1e-05", 3),
}

GROWTH_TXT = ("CF-4c grid growth (3-3.7x nodes during SCF) in this cell: CF-4c time/memory "
              "inflated, ratios biased (report sec 4)")
ISSUE_B4_1E3 = "Be-like Z=4 at 1e-3: common SCF recipe does not converge (report sec 6)"
ISSUE_B4_1E5 = ("Be-like Z=4 at 1e-5: CF-4c hits maxit and 2q diverges; 1B/1H converge "
                "(report sec 6)")
ISSUE_B80_1E3_2Q = "Be-like Z=80 at 1e-3, 2q: limit cycle, maxit (report sec 6.1)"
ISSUE_HGH80_1E3_2Q = "HgH Z=80 at 1e-3, 2q: 7-iteration limit cycle, maxit (report sec 6.2)"
ISSUE_4T_B4_1E3 = ("4T-4c false convergence: status ok but E about -22.96 Ha vs about -14.58 "
                   "elsewhere, never use (report sec 4, 6)")
ISSUE_4T_B80_1E3 = ("4T-4c legacy driver fails at maxit, wrong energy -8742.4 vs CF-4c -8733.3 "
                    "(report sec 1.1, 4)")
ISSUE_4T_LIH_1E3 = ("4T-4c legacy driver fails at maxit, wrong energy -12.79 vs CF-4c -9.06 "
                    "(report sec 1.1, 4)")

LOGPAT = re.compile(r"^(.+?)_(.+?)_Z(\d+)_p([^_]+)_r(\d+)(?:_(.*))?\.log$")
# one-electron logs print one eps value, two-electron logs two: both are accepted
ITER_RE = re.compile(r"^ITER (\d+) eps (.+?) etot (\S+) dE (\S+) update (\S+) nodes (\d+) "
                     r"rss_now_mb (\S+) rss_peak_mb (\S+) wall_s (\S+)")
STAGE_RE = re.compile(r"^STAGE (\S+)\s+(\S+) s")
LEG_RE = re.compile(r"^it (\d+) .*nodes = (\d+)")

STAGE_GROUP = {
    "helmholtz": "Helmholtz apply",
    "poisson": "Poisson apply",
    "derivative": "Derivative",
    "product": "Multiplication",
    "add": "Addition",
    "exchange": "Exchange (products, densities, Poisson)",
    "fock": "Fock matrix (includes nested h0)",
    "fockpot": "Fock potential",
    "h0": "Core Hamiltonian apply",
    "density": "Density",
    "transition": "Transition density",
    "project": "Projection",
    "orthonormalise": "Orthonormalisation",
    "rotate": "Orbital rotation",
    "crop": "Cropping",
}

_log_cache = {}
NOTES = collections.Counter()   # counts of blank / NaN values, reported at the end


def prec_g(x):
    return "%g" % float(x)


def cflag_of(c):
    return "real" if abs(float(c) - C_REAL) < 1e-6 else "V5"


def is_placeholder(r):
    return r["status"] in ("crash", "killed", "timeout") and r["note"].startswith("exit")


def clean_key(r):
    return (r["system"], r["charge"], int(r["Z"]), r["type"], prec_g(r["prec"]),
            int(r["repeat"]), round(float(r["c_light"]), 6))


def fl(r, col):
    """float value of a raw/derived string field, None when blank or NaN."""
    v = r.get(col, "")
    if v in ("", None):
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def f(x, nd=6):
    """format a number with nd significant digits, blank for None/NaN."""
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return ""
        return "%.*g" % (nd, x)
    return str(x)


def ratio(num, den):
    if num is None or den is None or den == 0:
        return None
    return num / den


def parse_log(path):
    if path in _log_cache:
        return _log_cache[path]
    rec = {"iter": [], "legacy_lines": 0, "legacy_nodes": [], "stages": collections.OrderedDict()}
    with open(path, errors="replace") as fh:
        for line in fh:
            m = ITER_RE.match(line)
            if m:
                eps = m[2].split()
                rec["iter"].append({"n": int(m[1]), "eps1": eps[0], "eps2": eps[1] if len(eps) > 1 else "",
                                    "etot": m[3], "dE": m[4], "update": m[5], "nodes": int(m[6]),
                                    "rss_now": m[7], "rss_peak": m[8], "wall": m[9]})
                continue
            m = STAGE_RE.match(line)
            if m:
                rec["stages"][m[1]] = float(m[2])
                continue
            if line.startswith("it "):
                rec["legacy_lines"] += 1
                m = LEG_RE.match(line)
                if m:
                    rec["legacy_nodes"].append(int(m[2]))
    _log_cache[path] = rec
    return rec


def log_iter_count(rec):
    return len(rec["iter"]) if rec["iter"] else rec["legacy_lines"]


def log_nodes(rec):
    if rec["iter"]:
        return [x["nodes"] for x in rec["iter"]]
    return rec["legacy_nodes"]


def log_index():
    idx = collections.defaultdict(list)
    if not os.path.isdir(LOGS):
        return idx
    for name in sorted(os.listdir(LOGS)):
        m = LOGPAT.match(name)
        if not m:
            continue
        system, typ, Z, p, rep, env = m.groups()
        cf = "V5" if "CLIGHT=" in (env or "") else "real"
        idx[(system, typ, int(Z), prec_g(p), int(rep), cf)].append(os.path.join(LOGS, name))
    return idx


def pick_log(paths, iters):
    """several logs can share a key (env suffixes); prefer the one with the same iteration count."""
    if not paths:
        return None
    for p in paths:
        if str(log_iter_count(parse_log(p))) == str(iters):
            return p
    return max(paths, key=lambda p: log_iter_count(parse_log(p)))


def job_prio_map():
    m = collections.defaultdict(set)
    path = os.path.join(MV, "jobs_v3.txt")
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) < 6 or not t[0].startswith("P"):
                continue
            cf = "real"
            for tok in t[6:]:
                if tok.startswith("CLIGHT="):
                    cf = cflag_of(tok.split("=", 1)[1])
            m[(t[1], t[2], int(t[3]), prec_g(t[4]), int(t[5]), cf)].add(t[0])
    return m


def known_issue(system, Z, p, typ, cf):
    parts = []
    if cf == "real":
        if (system, Z, p) == ("belike", 4, "0.001"):
            parts.append(ISSUE_4T_B4_1E3 if typ == "4T-4c" else ISSUE_B4_1E3)
        elif (system, Z, p) == ("belike", 4, "1e-05"):
            parts.append(ISSUE_B4_1E5)
        elif (system, Z, p) == ("belike", 80, "0.001"):
            if typ == "2q":
                parts.append(ISSUE_B80_1E3_2Q)
            elif typ == "4T-4c":
                parts.append(ISSUE_4T_B80_1E3)
        elif (system, Z, p) == ("hgh", 80, "0.001") and typ == "2q":
            parts.append(ISSUE_HGH80_1E3_2Q)
        elif (system, Z, p) == ("lih", 3, "0.001") and typ == "4T-4c":
            parts.append(ISSUE_4T_LIH_1E3)
        if (system, p, Z) in GROWTH_CELLS:
            parts.append(GROWTH_TXT)
    return "; ".join(parts)


def read_raw():
    path = os.path.join(RES, "v3.csv")
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd.fieldnames), list(rd)


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in header})
    return path, len(rows)


def med_min_max(vals):
    if not vals:
        return None, None, None
    return statistics.median(vals), min(vals), max(vals)


def main():
    raw_header, raw = read_raw()
    n_raw = len(raw)

    # 1. cleaning: last row per key, placeholders never replace real rows
    last, nrow = {}, collections.Counter()
    for r in raw:
        k = clean_key(r)
        nrow[k] += 1
        if k in last and is_placeholder(r) and not is_placeholder(last[k]):
            continue
        last[k] = r
    byk = {}
    for k, r in last.items():
        byk[(k[0], k[2], k[4], k[5], k[6], k[3])] = r   # (system, Z, prec, repeat, c, type)

    prio = job_prio_map()
    logidx = log_index()

    # 2. clean rows with derived columns
    extra = ["prio", "n_rows_key", "log_iter_lines", "nodes_growth", "dE_vs_4c", "rel_dE_vs_4c",
             "dE_over_precE", "d_iters_vs_4c", "ratio_wall_s", "ratio_wall_per_iter",
             "ratio_rss_peak_mb", "ratio_rss_net_mb", "ratio_stored_kb", "ratio_nodes",
             "growth_cell", "converged", "known_issue", "c_light_flag"]
    clean_rows = []
    growth_check = collections.defaultdict(bool)
    for k in sorted(last, key=lambda k: (SYS_ORDER.get(k[0], 9), k[2], -float(k[4]),
                                         TYPE_ORDER.get(k[3], 9), k[5], k[6])):
        r = last[k]
        system, charge, Z, typ, p, rep, c6 = k
        cf = cflag_of(c6)
        out = {c: r[c] for c in raw_header}
        out["prec"] = p
        out["prio"] = "/".join(sorted(prio.get((system, typ, Z, p, rep, cf), []))) or ""
        out["n_rows_key"] = nrow[k]
        logs = logidx.get((system, typ, Z, p, rep, cf), [])
        lp = pick_log(logs, r["iters"])
        log_iters, growth = "", ""
        if lp:
            rec = parse_log(lp)
            log_iters = log_iter_count(rec)
            nodes = log_nodes(rec)
            if len(nodes) >= 2 and nodes[0] > 0:
                growth = f(max(nodes) / nodes[0], 4)
                if typ == "CF-4c" and max(nodes) / nodes[0] > 2:
                    growth_check[(system, Z, p, cf)] = True
        out["log_iter_lines"] = log_iters
        out["nodes_growth"] = growth
        out["growth_cell"] = "1" if (cf == "real" and (system, p, Z) in GROWTH_CELLS) else "0"
        out["c_light_flag"] = cf
        # derived ratios vs CF-4c, same cell and repeat
        cfr = byk.get((system, Z, p, rep, c6, "CF-4c")) if typ != "CF-4c" else None
        for c in ["dE_vs_4c", "rel_dE_vs_4c", "dE_over_precE", "d_iters_vs_4c", "ratio_wall_s",
                  "ratio_wall_per_iter", "ratio_rss_peak_mb", "ratio_rss_net_mb", "ratio_stored_kb",
                  "ratio_nodes"]:
            out[c] = ""
        if cfr is not None and cfr["status"] == "ok" and r["status"] == "ok":
            e_t, e_c = fl(r, "etot"), fl(cfr, "etot")
            if e_t is not None and e_c is not None:
                de = e_t - e_c
                out["dE_vs_4c"] = f(de, 8)
                out["rel_dE_vs_4c"] = f(de / abs(e_c), 6)
                out["dE_over_precE"] = f(abs(de) / (float(p) * abs(e_c)), 4)
            out["d_iters_vs_4c"] = str(int(r["iters"]) - int(cfr["iters"]))
            out["ratio_wall_s"] = f(ratio(fl(cfr, "wall_s"), fl(r, "wall_s")))
            out["ratio_wall_per_iter"] = f(ratio(fl(cfr, "wall_per_iter"), fl(r, "wall_per_iter")))
            out["ratio_rss_peak_mb"] = f(ratio(fl(cfr, "rss_peak_mb"), fl(r, "rss_peak_mb")))
            out["ratio_rss_net_mb"] = f(ratio(fl(cfr, "rss_net_mb"), fl(r, "rss_net_mb")))
            out["ratio_stored_kb"] = f(ratio(fl(cfr, "stored_kb"), fl(r, "stored_kb")))
            out["ratio_nodes"] = f(ratio(fl(cfr, "nodes"), fl(r, "nodes")))
        # converged: status ok, except the known false convergence (4T-4c Be-like Z=4 1e-3)
        ok = r["status"] == "ok"
        if typ == "4T-4c" and (system, Z, p) == ("belike", 4, "0.001"):
            ok = False
        out["converged"] = "1" if ok else "0"
        out["known_issue"] = known_issue(system, Z, p, typ, cf)
        if out["growth_cell"] == "1" and typ == "CF-4c":
            pass
        clean_rows.append(out)

    # growth consistency check (computed from logs/ratios vs the report list)
    for r in clean_rows:
        if r["c_light_flag"] != "real":
            continue
        if r["type"] != "CF-4c" and r["ratio_stored_kb"]:
            if float(r["ratio_stored_kb"]) > 2:
                growth_check[(r["system"], int(r["Z"]), r["prec"], "real")] = True
    mism = []
    for (system, p, Z) in GROWTH_CELLS:
        if not growth_check.get((system, Z, p, "real")):
            mism.append(("listed but not detected", system, Z, p))
    for (system, Z, p, cf), v in growth_check.items():
        if v and cf == "real" and (system, p, Z) not in GROWTH_CELLS:
            mism.append(("detected but not listed", system, Z, p))

    header_clean = raw_header + extra
    header_clean = [h for h in header_clean if h != "c_light_flag"] + ["c_light_flag"]
    p1, n1 = write_csv("runs_clean.csv", header_clean, clean_rows)

    # 3. medians over the converged repeats of each (system, charge, Z, type, prec, c)
    groups = collections.defaultdict(list)
    for r in clean_rows:
        groups[(r["system"], r["charge"], int(r["Z"]), r["type"], r["prec"], r["c_light_flag"])].append(r)
    med_rows, med = [], {}
    for g in sorted(groups, key=lambda g: (SYS_ORDER.get(g[0], 9), g[2], -float(g[4]),
                                           TYPE_ORDER.get(g[3], 9), g[5])):
        rows = groups[g]
        good = [r for r in rows if r["converged"] == "1"]
        n_any = len(rows)
        converged = 1 if (good and len(good) == n_any) else 0
        out = {"system": g[0], "charge": g[1], "Z": g[2], "type": g[3], "prec": g[4],
               "c_light": rows[0]["c_light"],
               "prio": "/".join(sorted({p for r in rows for p in r["prio"].split("/") if p})),
               "ratio_ok": rows[0]["ratio_ok"], "growth_cell": rows[0]["growth_cell"],
               "converged": str(converged), "n_repeats": len(good), "n_rows_any_status": n_any,
               "repeats": "/".join(sorted(r["repeat"] for r in good)),
               "known_issue": rows[0]["known_issue"]}
        for name, col in [("wall_s", "wall_s"), ("wall_per_iter", "wall_per_iter"),
                          ("rss_peak_mb", "rss_peak_mb"), ("rss_net_mb", "rss_net_mb"),
                          ("stored_kb", "stored_kb"), ("iters", "iters"), ("etot", "etot")]:
            vals = [fl(r, col) for r in good]
            vals = [v for v in vals if v is not None]
            m, lo, hi = med_min_max(vals)
            nd = 13 if name == "etot" else 6   # energies need ~13 digits for dE at 1e-6
            out[name + "_med"], out[name + "_min"], out[name + "_max"] = f(m, nd), f(lo, nd), f(hi, nd)
        out["n_repeats"] = len(good)
        med_rows.append(out)
        med[(g[0], g[2], g[4], g[3], g[5])] = out
    med_header = ["system", "charge", "Z", "type", "prec", "c_light", "prio", "ratio_ok", "growth_cell",
                  "converged", "n_repeats", "n_rows_any_status", "repeats"]
    for name in ["wall_s", "wall_per_iter", "rss_peak_mb", "rss_net_mb", "stored_kb", "iters", "etot"]:
        med_header += [name + "_med", name + "_min", name + "_max"]
    med_header += ["known_issue"]
    p2, n2 = write_csv("runs_median.csv", med_header, med_rows)

    # 4. ratios vs CF-4c (real c only), medians of converged repeats
    ratio_rows = []
    cells = sorted({(k[0], k[1], k[2]) for k in med if k[4] == "real"},
                   key=lambda c: (SYS_ORDER.get(c[0], 9), c[1], -float(c[2])))
    charge_of = {(r["system"], int(r["Z"]), r["prec"]): r["charge"] for r in clean_rows}
    for c in cells:
        system, Z, p = c
        charge = charge_of.get(c, "")
        cfm = med.get((system, Z, p, "CF-4c", "real"))
        for t in RATIO_TYPES:
            tm = med.get((system, Z, p, t, "real"))
            if cfm is None and tm is None:
                continue
            reason = "ok"
            if cfm is None:
                reason = "no CF-4c row"
            elif tm is None:
                reason = "no type row"
            elif cfm["converged"] != "1":
                reason = "CF-4c not converged"
            elif tm["converged"] != "1":
                reason = "type not converged"
            valid = reason == "ok"
            out = {"system": system, "charge": charge, "Z": Z, "prec": p, "type": t,
                   "growth_cell": "1" if (system, p, Z) in GROWTH_CELLS else "0",
                   "valid_ratio": "1" if valid else "0", "reason": reason,
                   "n_repeats_cf": cfm["n_repeats"] if cfm else 0,
                   "n_repeats_type": tm["n_repeats"] if tm else 0}
            if valid:
                out["time_ratio"] = f(ratio(fl(cfm, "wall_s_med"), fl(tm, "wall_s_med")))
                out["mem_ratio"] = f(ratio(fl(cfm, "rss_peak_mb_med"), fl(tm, "rss_peak_mb_med")))
                out["size_ratio"] = f(ratio(fl(cfm, "stored_kb_med"), fl(tm, "stored_kb_med")))
                out["iter_ratio"] = f(ratio(fl(cfm, "iters_med"), fl(tm, "iters_med")))
                e_c, e_t = fl(cfm, "etot_med"), fl(tm, "etot_med")
                de = e_t - e_c
                out["E_type_Ha"] = f(e_t, 12)
                out["E_4c_Ha"] = f(e_c, 12)
                out["dE_Ha"] = f(de, 6)
                out["abs_dE_Ha"] = f(abs(de), 6)
                out["abs_dE_over_prec"] = f(abs(de) / (float(p) * abs(e_c)), 4)
            else:
                for k_ in ["time_ratio", "mem_ratio", "size_ratio", "iter_ratio", "E_type_Ha",
                           "E_4c_Ha", "dE_Ha", "abs_dE_Ha", "abs_dE_over_prec"]:
                    out[k_] = ""
            out["known_issue"] = tm["known_issue"] if tm else ""
            ratio_rows.append(out)
    rat_header = ["system", "charge", "Z", "prec", "type", "growth_cell", "valid_ratio", "reason",
                  "n_repeats_cf", "n_repeats_type", "time_ratio", "mem_ratio", "size_ratio",
                  "iter_ratio", "E_type_Ha", "E_4c_Ha", "dE_Ha", "abs_dE_Ha", "abs_dE_over_prec",
                  "known_issue"]
    p3, n3 = write_csv("ratios_vs_4c.csv", rat_header, ratio_rows)

    # 5. headline: geometric mean, fraction beating 4c, pass rule
    head_rows = []
    for t in RATIO_TYPES:
        for metric, col in [("time", "time_ratio"), ("mem", "mem_ratio"), ("size", "size_ratio")]:
            for subset in ("all", "excl_growth"):
                vals = [float(r[col]) for r in ratio_rows
                        if r["type"] == t and r["valid_ratio"] == "1"
                        and (subset == "all" or r["growth_cell"] == "0")]
                if not vals:
                    continue
                gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
                frac = sum(1 for v in vals if v > 1.0) / len(vals)
                passed = gm >= 1.2 and frac >= 0.8
                head_rows.append({"type": t, "metric": metric, "subset": subset, "n_cells": len(vals),
                                  "geomean_ratio": f(gm, 4), "min_ratio": f(min(vals), 4),
                                  "max_ratio": f(max(vals), 4), "n_beating_4c": sum(1 for v in vals if v > 1.0),
                                  "frac_beating_4c": f(frac, 4), "geomean_threshold": 1.2,
                                  "frac_threshold": 0.8, "pass": "PASS" if passed else "FAIL"})
    head_header = ["type", "metric", "subset", "n_cells", "geomean_ratio", "min_ratio", "max_ratio",
                   "n_beating_4c", "frac_beating_4c", "geomean_threshold", "frac_threshold", "pass"]
    p4, n4 = write_csv("headline.csv", head_header, head_rows)

    # 6. energy agreement per cell and type (real c), plus per-prec summary
    en_rows = []
    ecells = sorted({(k[0], k[1], k[2]) for k in med if k[4] == "real"},
                    key=lambda c: (SYS_ORDER.get(c[0], 9), c[1], -float(c[2])))
    def energy_of(system, Z, p, t):
        m = med.get((system, Z, p, t, "real"))
        if m is None:
            return None, None, None
        if m["n_repeats"] > 0:
            return fl(m, "etot_med"), m["converged"], "converged_repeats_median"
        vals = [fl(r, "etot") for r in clean_rows
                if (r["system"], int(r["Z"]), r["prec"], r["type"], r["c_light_flag"]) == (system, Z, p, t, "real")
                and fl(r, "etot") is not None]
        return (statistics.median(vals) if vals else None), "0", "nonconverged_all_rows"
    for c in ecells:
        system, Z, p = c
        charge = charge_of.get(c, "")
        e_c, cc, src_c = energy_of(system, Z, p, "CF-4c")
        for t in ALL_TYPES:
            e_t, ct, src_t = energy_of(system, Z, p, t)
            if e_t is None:
                continue
            m = med.get((system, Z, p, t, "real"))
            de = e_t - e_c if e_c is not None else None
            dep = (de / (float(p) * abs(e_c))) if (de is not None and e_c) else None
            valid = cc == "1" and ct == "1"
            en_rows.append({"system": system, "charge": charge, "Z": Z, "prec": p, "type": t,
                            "ratio_ok": m["ratio_ok"], "converged": ct, "E_source": src_t,
                            "n_repeats": m["n_repeats"], "E_Ha": f(e_t, 12),
                            "E_4c_Ha": f(e_c, 12) if e_c is not None else "",
                            "dE_Ha": f(de, 6), "abs_dE_Ha": f(abs(de), 6) if de is not None else "",
                            "dE_over_prec": f(dep, 4), "abs_dE_over_prec": f(abs(dep), 4) if dep is not None else "",
                            "dE_valid": "1" if valid else "0",
                            "known_issue": m["known_issue"]})
    en_header = ["system", "charge", "Z", "prec", "type", "ratio_ok", "converged", "E_source",
                 "n_repeats", "E_Ha", "E_4c_Ha", "dE_Ha", "abs_dE_Ha", "dE_over_prec",
                 "abs_dE_over_prec", "dE_valid", "known_issue"]
    p5, n5 = write_csv("energy_agreement.csv", en_header, en_rows)

    sum_rows = []
    for p in ["0.001", "0.0001", "1e-05", "1e-06"]:
        for t in ("2q", "1B", "1H", "4T-4c"):
            sel = [r for r in en_rows if r["prec"] == p and r["type"] == t and r["dE_valid"] == "1"]
            ad = [float(r["abs_dE_Ha"]) for r in sel if r["abs_dE_Ha"] != ""]
            ar = [float(r["abs_dE_over_prec"]) for r in sel if r["abs_dE_over_prec"] != ""]
            if not sel:
                continue
            sum_rows.append({"prec": p, "type": t, "n_cells_dE_valid": len(sel),
                             "max_abs_dE_Ha": f(max(ad), 4), "median_abs_dE_Ha": f(statistics.median(ad), 4),
                             "max_abs_dE_over_prec": f(max(ar), 4),
                             "median_abs_dE_over_prec": f(statistics.median(ar), 4),
                             "n_abs_dE_over_prec_gt_1": sum(1 for v in ar if v > 1.0),
                             "note": "4T-4c Be-like Z=4 1e-3 excluded (converged=0)" if t == "4T-4c" else ""})
    sum_header = ["prec", "type", "n_cells_dE_valid", "max_abs_dE_Ha", "median_abs_dE_Ha",
                  "max_abs_dE_over_prec", "median_abs_dE_over_prec", "n_abs_dE_over_prec_gt_1", "note"]
    p6, n6 = write_csv("energy_agreement_summary.csv", sum_header, sum_rows)

    # 7. convergence profiles (ITER lines) for representative cells
    prof_cells = []
    for system in ["hlike", "helike", "belike", "lih", "hgh"]:
        cand = sorted({int(r["Z"]) for r in clean_rows
                       if r["system"] == system and r["prec"] == "0.0001" and r["c_light_flag"] == "real"})
        full = []
        for Z in cand:
            okall = True
            for t in ALL_TYPES[:4]:
                rs = [r for r in clean_rows if r["system"] == system and int(r["Z"]) == Z and r["prec"] == "0.0001"
                      and r["type"] == t and r["c_light_flag"] == "real" and r["repeat"] == "1" and r["converged"] == "1"]
                if not rs or rs[0]["log_iter_lines"] == "" or str(rs[0]["log_iter_lines"]) != str(rs[0]["iters"]):
                    okall = False
            if okall:
                full.append(Z)
        if full:
            prof_cells.append((system, full[len(full) // 2], "0.0001"))
        elif cand:
            prof_cells.append((system, cand[len(cand) // 2], "0.0001"))
    prof_cells.append(("hlike", 1, "1e-06"))
    prof_rows = []
    for system, Z, p in prof_cells:
        for t in ALL_TYPES[:4]:
            rs = [r for r in clean_rows if r["system"] == system and int(r["Z"]) == Z and r["prec"] == p
                  and r["type"] == t and r["c_light_flag"] == "real" and r["repeat"] == "1"]
            if not rs:
                continue
            r = rs[0]
            lp = pick_log(logidx.get((system, t, Z, p, 1, "real"), []), r["iters"])
            if not lp:
                continue
            rec = parse_log(lp)
            complete = str(log_iter_count(rec)) == str(r["iters"])
            prev = None
            for it in rec["iter"]:
                prof_rows.append({"system": system, "Z": Z, "prec": p, "repeat": 1, "type": t,
                                  "c_light": r["c_light"], "iter": it["n"], "eps1_Ha": it["eps1"],
                                  "eps2_Ha": it["eps2"], "etot_Ha": it["etot"], "dE_Ha": it["dE"],
                                  "update_norm": it["update"], "nodes": it["nodes"],
                                  "rss_peak_mb": it["rss_peak"], "wall_s": it["wall"],
                                  "run_iters": r["iters"], "run_status": r["status"],
                                  "log_complete": "1" if complete else "0",
                                  "source_log": os.path.relpath(lp, MV)})
    prof_header = ["system", "Z", "prec", "repeat", "type", "c_light", "iter", "eps1_Ha", "eps2_Ha",
                   "etot_Ha", "dE_Ha", "update_norm", "nodes", "rss_peak_mb", "wall_s", "run_iters",
                   "run_status", "log_complete", "source_log"]
    p7, n7 = write_csv("convergence_profiles.csv", prof_header, prof_rows)

    # 8. per-stage profile (only runs whose log carries STAGE lines)
    stage_rows, n_with, n_tot = [], 0, 0
    for r in clean_rows:
        if r["c_light_flag"] != "real" and r["type"] in ALL_TYPES:
            pass
        n_tot += 1
        lp = pick_log(logidx.get((r["system"], r["type"], int(r["Z"]), r["prec"], int(r["repeat"]), r["c_light_flag"]), []), r["iters"])
        if not lp:
            continue
        rec = parse_log(lp)
        if not rec["stages"]:
            continue
        n_with += 1
        wall = fl(r, "wall_s")
        ssum = sum(rec["stages"].values())
        for name, sec in rec["stages"].items():
            stage_rows.append({"system": r["system"], "charge": r["charge"], "Z": r["Z"], "prec": r["prec"],
                               "type": r["type"], "repeat": r["repeat"], "c_light": r["c_light"],
                               "ratio_ok": r["ratio_ok"], "converged": r["converged"], "stage": name,
                               "stage_group": STAGE_GROUP.get(name, name), "seconds": f(sec, 6),
                               "fraction_of_wall": f(sec / wall, 4) if wall else "",
                               "run_wall_s": r["wall_s"], "run_stage_sum_s": f(ssum, 6),
                               "stage_sum_over_wall": f(ssum / wall, 4) if wall else "",
                               "log_complete": "1" if str(log_iter_count(rec)) == str(r["iters"]) else "0",
                               "source_log": os.path.relpath(lp, MV)})
    st_header = ["system", "charge", "Z", "prec", "type", "repeat", "c_light", "ratio_ok", "converged",
                 "stage", "stage_group", "seconds", "fraction_of_wall", "run_wall_s", "run_stage_sum_s",
                 "stage_sum_over_wall", "log_complete", "source_log"]
    p8, n8 = write_csv("profiling_stages.csv", st_header, stage_rows)

    # 9. covariant inventory (existing outputs only; nothing new is computed here)
    inv = covariant_inventory()
    inv_header = ["item", "path", "kind", "exists", "system", "grid_shape", "columns", "scalar",
                  "pseudoscalar", "J_3D", "K_3D", "YT_angle", "size_bytes", "notes"]
    p9, n9 = write_csv("covariants_inventory.csv", inv_header, inv)

    # summary to stdout
    print("raw rows in v3.csv:", n_raw)
    print("clean keys (runs_clean rows):", n1)
    print("runs_median rows:", n2, "| ratio rows:", n3, "| headline rows:", n4)
    print("energy rows:", n5, "| energy summary rows:", n6, "| profile rows:", n7)
    print("stage rows:", n8, "| runs with STAGE lines:", n_with, "of", n_tot, "clean rows")
    print("inventory rows:", n9)
    print("growth-cell consistency mismatches:", mism if mism else "none")
    print("blank key values (count):", dict(NOTES))
    print("written to", OUT)


def covariant_inventory():
    import json
    rows = []
    def add(item, path, kind, exists, system="", grid="", columns="", scalar="", pseudo="",
            j3="", k3="", yt="", size="", notes=""):
        rows.append({"item": item, "path": path, "kind": kind, "exists": "1" if exists else "0",
                     "system": system, "grid_shape": grid, "columns": columns, "scalar": scalar,
                     "pseudoscalar": pseudo, "J_3D": j3, "K_3D": k3, "YT_angle": yt,
                     "size_bytes": size, "notes": notes})
    cov_cols = "x,y,z,J0,Jx,Jy,Jz,s,p,rho,beta,small_fraction,K0,Kx,Ky,Kz,fierz_J2_minus_rho2,fierz_K2_plus_rho2,fierz_JK,masked"
    cm = os.path.join(MV, "cov_maps.cpp")
    add("cov_maps program (source)", os.path.relpath(cm, ROOT), "source", os.path.exists(cm), "any saved spinor run",
        "set by --n / --n3 (sinh axes, --scale)", cov_cols, "J0, rho", "p", "Jx,Jy,Jz", "Kx,Ky,Kz (K0 scalar)",
        "beta (local Yvon-Takabayasi angle per source comment)", "",
        "modes: compute, diff, packed, packed-diff. Usage check run: exits with usage line (no calculation)")
    add("cov_maps CSV outputs (<stem>_orb<a>_{xz,xy,xyz}.csv, _gauge.csv)", "build_omp/bin (none written yet)",
        "CSV output", False, "", "", cov_cols, "J0, rho", "p", "Jx,Jy,Jz", "Kx,Ky,Kz", "beta", "",
        "no such CSV file exists under benchmarks/ or build_omp/ at the time of writing")
    cd = os.path.join(MV, "cov_demo.cpp")
    add("cov_demo program (source)", os.path.relpath(cd, ROOT), "source", os.path.exists(cd), "lih, hgh",
        "grids in JSON", "rho, j_k, beta, s_k (8 covariants of DiracSetA)", "rho", "none", "jx,jy,jz (and g3 j)",
        "none (K not in the demo)", "none (beta = psi^+ beta psi, a scalar, not an angle)", "",
        "usage: cov_demo <lih|hgh> <tree dir> <out.json> [prec] [k] [N]. Usage check run: no calculation")
    demo = os.path.join(ROOT, "paper", "MRCPP_on_steroids", "figures", "data", "demo_covariants_lih_hgh.json")
    if os.path.exists(demo):
        d = json.load(open(demo))
        for system in ("lih", "hgh"):
            s = d.get(system, {})
            g = s.get("grids", {})
            shapes = {}
            for name, axes in g.items():
                shapes[name] = "x".join(str(len(axes[a])) for a in axes if isinstance(axes[a], list) and a in ("x", "y", "z"))
            orbs = s.get("orbitals", [])
            notes = (f"prec {s.get('prec')}, zslice {s.get('zslice')}, orbitals {len(orbs)}, "
                     f"SCF status {s.get('scf', {}).get('status')}, E {s.get('scf', {}).get('E')}; "
                     f"planes xz/xy/hw/cxz/cxy and g3 box; hw, cxz, cxy are hw/cut planes (see json); "
                     f"cmp_u and hw_u are 1D arrays (not covariants)")
            add("demo covariant JSON", os.path.relpath(demo, ROOT), "JSON output", True, system,
                "xz " + shapes.get("xz", "") + "; xy " + shapes.get("xy", "") + "; g3 " + shapes.get("g3", ""),
                "rho, jx, jy, jz, beta, sx, sy, sz (planes); rho, j, s (g3)", "rho", "none", "jx,jy,jz (planes); j (g3)",
                "none", "none (beta is psi^+ beta psi)", str(os.path.getsize(demo)), notes)
    tm = os.path.join(TREES, "manifest.csv")
    njson = len([x for x in os.listdir(TREES) if x.endswith(".json")]) if os.path.isdir(TREES) else 0
    ntree = len([x for x in os.listdir(TREES) if x.endswith(".tree.tree") or x.endswith(".tree")]) if os.path.isdir(TREES) else 0
    add("saved trees and packed covariant trees (sidecars)", os.path.relpath(TREES, ROOT), "tree sidecar (binary + JSON)",
        os.path.isdir(TREES), "lih, hgh, hgh1e, belike, helike, hlike",
        "", "no CSV: read by cov_maps compute / packed", "", "", "", "", "",
        str(os.path.getsize(tm)) if os.path.exists(tm) else "",
        f"{njson} sidecar JSON, {ntree} binary tree files; manifest.csv lists stems, kind, prec, c, nodes, size_mb")
    for name, path in [("cov_maps binary", os.path.join(ROOT, "build_omp", "bin", "cov_maps")),
                       ("cov_demo binary", os.path.join(ROOT, "build_omp", "bin", "cov_demo"))]:
        add(name, os.path.relpath(path, ROOT), "binary", os.path.exists(path), "", "", "", "", "", "", "", "",
            str(os.path.getsize(path)) if os.path.exists(path) else "", "built with build_omp")
    add("covariant CSV grids under benchmarks/ and build_omp/", "benchmarks/, build_omp/", "search", False, "", "", "",
        "", "", "", "", "", "", "searched for cov/grid/demo *.csv and *.json: only the v3 bookkeeping CSVs and the paper JSON were found")
    return rows


if __name__ == "__main__":
    main()
