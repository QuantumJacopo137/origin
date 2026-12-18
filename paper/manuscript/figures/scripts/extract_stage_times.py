#!/usr/bin/env python3
"""Extract per-stage wall times from the multivector-tree benchmark logs.

Reads benchmarks/mv/results/{logs,belike_logs,lih_logs,opt_logs,v2_logs}/*.log
and writes figures/data/stage_times.csv with one row per (log, stage).
Only logs that contain a RESULT line are used (crashed or killed runs have none).
Standard library only. Paths are relative to the repository root, which is
derived from this file's location unless --root is given.

Run:  python3 -I paper/MRCPP_on_steroids/figures/scripts/extract_stage_times.py

Layout inference (no layout name is printed in the logs):
  logs/, belike_logs/, lih_logs/ : file token 4c -> 4c, 2q -> 2q, 1bq -> 1bqF (first version)
  opt_logs/                      : file token 1bq -> 1bqO (re-run after the Poisson optimisation)
  v2_logs/                       : RESULT tag MV2B-* -> 1B, MV2-* -> 1H
                                   (file names *_1B_* agree with MV2B-*)
  Two trailing columns are added: variant (fused / rot_test, from the file name) and
  status (converged / NOT converged, from the end of the RESULT line, empty if absent).
  iterations = number of "it N ..." lines in the log (empty if none).
  The RESULT tag is also checked against the file name (4c-*, Nc-* -> 4c; QQ* -> 2q;
  MV-*, MVTREE -> 1bq); a disagreement prints a warning on stderr.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

LOG_DIRS = ["logs", "belike_logs", "lih_logs", "opt_logs", "v2_logs"]
RESULTS_REL = Path("benchmarks/mv/results")
OUT_REL = Path("paper/MRCPP_on_steroids/figures/data/stage_times.csv")

STAGE_RE = re.compile(r"^STAGE\s+(\S+)\s+([0-9]+\.[0-9]+) s\s*$")
IT_RE = re.compile(r"^it\s+\d+\s")
RES_Z_RE = re.compile(r"\bZ=(\d+)\b")
RES_PREC_RE = re.compile(r"\bprec=(\S+)")
RES_TAG_RE = re.compile(r"^RESULT\s+(\S+)")

HEADER = ["log_file", "system", "Z", "layout", "prec", "stage", "seconds", "iterations", "variant", "status"]


def system_from_name(dirname, name):
    """belike_logs/ and lih_logs/ hold one system each; elsewhere the file name carries it."""
    if dirname in ("belike_logs", "lih_logs"):
        return dirname.split("_")[0]
    for key in ("helike", "hlike", "belike", "lih"):
        if re.search(r"(^|_)%s(_|\.|$)" % key, name):
            return key
    return None


def layout_from_name(dirname, name):
    """Layout from directory + file name (the drivers do not print it)."""
    m = re.search(r"(^|_)(4c|2q|1bq|1B|1bq2f|1bq2|1H)(_|\.)", name)
    tok = m.group(2) if m else None
    if dirname == "opt_logs":
        return "1bqO" if tok == "1bq" else None
    if dirname in ("logs", "belike_logs", "lih_logs"):
        return {"4c": "4c", "2q": "2q", "1bq": "1bqF"}.get(tok)
    return None  # v2_logs: decided by the RESULT tag


def variant_from_name(name):
    """Run variant of the 1H layout, read from the file name (driver switches are not echoed in the log)."""
    if "_rot_" in name:
        return "rot_test"  # ROT_TEST=<iteration>: random rotation of the pairs, see the .err file
    if "1bq2f" in name:
        return "fused"  # FUSED=1, labelled 1Hf in belike_v2.csv
    return ""


def status_from_result(result):
    """'converged' / 'NOT converged' when the RESULT line ends with it, else empty."""
    if result.rstrip().endswith("NOT converged"):
        return "NOT converged"
    if result.rstrip().endswith("converged"):
        return "converged"
    return ""


def layout_from_tag(tag):
    """Layout implied by the RESULT tag; None when the tag carries no layout."""
    if tag.startswith("MV2B-"):
        return "1B"
    if tag.startswith("MV2-"):
        return "1H"
    if tag.startswith("4c-"):
        return "4c"
    if tag.startswith("QQ"):
        return "2q"
    if tag.startswith("MV-") or tag == "MVTREE":
        return "1bq"
    return None  # e.g. the H-like 4c logs, whose RESULT line starts with "Z="


def parse_log(path):
    result, stages, n_it = None, [], 0
    n_result = 0
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("RESULT"):
                n_result += 1
                if result is None:
                    result = line.rstrip("\n")
            elif line.startswith("STAGE"):
                m = STAGE_RE.match(line)
                if not m:
                    raise ValueError("%s: unparsed STAGE line: %r" % (path, line))
                stages.append((m.group(1), m.group(2)))
            elif IT_RE.match(line):
                n_it += 1
    return result, n_result, stages, n_it


def main():
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=here.parents[4], help="repository root")
    ap.add_argument("--out", type=Path, default=None, help="output CSV (default: <root>/%s)" % OUT_REL)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out if args.out else root / OUT_REL
    res_dir = root / RESULTS_REL

    rows, skipped = [], []
    for d in LOG_DIRS:
        for path in sorted((res_dir / d).glob("*.log")):
            rel = "%s/%s" % (d, path.name)
            result, n_result, stages, n_it = parse_log(path)
            if result is None:
                skipped.append(rel)
                continue
            if n_result > 1:
                print("warning: %s has %d RESULT lines, using the first" % (rel, n_result), file=sys.stderr)
            system = system_from_name(d, path.name)
            z = RES_Z_RE.search(result)
            p = RES_PREC_RE.search(result)
            tag = RES_TAG_RE.match(result).group(1)
            layout = layout_from_name(d, path.name) or layout_from_tag(tag)
            tag_layout = layout_from_tag(tag)
            if layout is None or system is None or z is None or p is None:
                raise ValueError("%s: cannot infer system/layout/Z/prec (%r)" % (rel, result))
            if tag_layout is not None and not layout.startswith(tag_layout):
                print("warning: %s layout %s disagrees with RESULT tag %s" % (rel, layout, tag), file=sys.stderr)
            seen = set()
            for name, sec in stages:
                if name in seen:
                    raise ValueError("%s: stage %s appears twice" % (rel, name))
                seen.add(name)
                rows.append([rel, system, z.group(1), layout, repr(float(p.group(1))), name, sec, n_it if n_it else "",
                             variant_from_name(path.name), status_from_result(result)])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)
    logs_used = len({r[0] for r in rows})
    print("wrote %d rows from %d logs to %s" % (len(rows), logs_used, out))
    print("skipped %d logs without a RESULT line (crashed, killed or empty)" % len(skipped))


if __name__ == "__main__":
    main()
