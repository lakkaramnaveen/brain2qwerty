#!/usr/bin/env python3
"""Aggregate motor_operator_audit.py outputs over recordings into a small table.

Usage: python source_localization/summarize_audit.py AUDIT_DIR OUT_DIR
Writes OUT_DIR/audit_summary.json and OUT_DIR/audit_summary.md (median and
10th-90th percentile across recordings, per coregistration x noise model).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROWS = [
    ("subtract", "Branch: subtract forward-projected motor estimate (as applied)"),
    ("subtract_after_linear_undo", "Branch: same, after a decoder's best linear undo"),
    ("no_motor_sensors", "Our sensor ablation (drop 78 central sensors)"),
    ("project_10", "Project out top-10 motor lead-field directions"),
    ("project_20", "Project out top-20 motor directions"),
    ("project_40", "Project out top-40 motor directions"),
    ("control_project_20", "Control: project out top-20 visual-cortex directions"),
    ("control_project_40", "Control: project out top-40 visual-cortex directions"),
]


def stat(x):
    x = np.asarray(x, dtype=float)
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
            "p90": float(np.percentile(x, 90)), "n": int(len(x))}


def main():
    audit, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(audit.glob("*.json"))
    vals = defaultdict(lambda: defaultdict(list))
    coreg = defaultdict(lambda: defaultdict(list))
    failures = defaultdict(int)
    for f in files:
        r = json.loads(f.read_text())
        for cname, d in r["coreg"].items():
            for k in ("mean_mm", "scale"):
                coreg[cname][k].append(d[k])
        for setting, res in r["results"].items():
            if "error" in res:
                failures[setting] += 1
                continue
            for row, _ in ROWS:
                for m in ("motor_retained", "non_motor_retained"):
                    vals[setting][f"{row}/{m}"].append(res[row][m])
            vals[setting]["subtract/condition"].append(res["subtract"]["whitened_singular_values"]["condition"])
    summary = {"n_recordings": len(files), "failures": dict(failures),
               "coreg": {c: {k: stat(v) for k, v in d.items()} for c, d in coreg.items()},
               "results": {s: {k: stat(v) for k, v in d.items()} for s, d in vals.items()}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=1))

    pct = lambda s: f"{100 * s['median']:.0f}% ({100 * s['p10']:.0f}–{100 * s['p90']:.0f})"  # noqa: E731
    lines = [f"# Motor-removal audit ({len(files)} recordings)", ""]
    for c, d in summary["coreg"].items():
        lines.append(f"- Coregistration `{c}`: mean head-point distance "
                     f"{d['mean_mm']['median']:.1f} mm (median over recordings; "
                     f"p10–p90 {d['mean_mm']['p10']:.1f}–{d['mean_mm']['p90']:.1f}), "
                     f"template scale {d['scale']['median']:.2f}.")
    if failures:
        lines.append(f"- Forward model failed (sensors inside template scalp): {dict(failures)}.")
    for s, d in summary["results"].items():
        cond = d["subtract/condition"]
        lines += ["", f"## {s}", "",
                  f"Branch operator condition number (whitened): median {cond['median']:.1f} "
                  f"(max p90 {cond['p90']:.1f}); a well-conditioned map is invertible.", "",
                  "| Operator | Motor signal left (lower = better) | Non-motor signal kept (higher = better) |",
                  "|---|---|---|"]
        for row, label in ROWS:
            lines.append(f"| {label} | {pct(d[row + '/motor_retained'])} | {pct(d[row + '/non_motor_retained'])} |")
    lines += ["", "Median across recordings, 10th–90th percentile in brackets. Signal = "
              "noise-whitened lead-field energy of the motor (BA4/6/1/2/3 + 10 mm) or of all "
              "other cortical sources, assuming equal source power."]
    (out / "audit_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
