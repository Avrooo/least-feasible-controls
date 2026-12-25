"""Run every script of this repository and compare the results with the
reference values in results/ and in the paper.

Usage:  python run_all.py
New files are written to output/. The files in results/ are not changed.
"""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
failed = []


def run(name, *args):
    print(f"--- src/{name}", flush=True)
    p = subprocess.run([sys.executable, str(ROOT / "src" / name), *map(str, args)],
                       capture_output=True, text=True)
    print(p.stdout)
    if p.returncode:
        sys.exit(p.stderr)
    return p.stdout


def check(label, ok):
    print(("PASS  " if ok else "FAIL  ") + label)
    if not ok:
        failed.append(label)


def near(text, pattern, value, tol):
    m = re.search(pattern, text)
    return bool(m) and abs(float(m.group(1)) - value) <= tol


main = run("reproduce.py", OUT)
algebra = run("verify_identities.py")
minimum = run("minimum_example.py")

new, ref = (pd.read_csv(p / "table2.csv") for p in (OUT, ROOT / "results"))
cols = ["eps", "D", "Dlin_over_eps"]
check("Table 2 agrees with results/table2.csv",
      list(new.damping) == list(ref.damping) and np.allclose(new[cols], ref[cols], rtol=0, atol=1e-7))
check("limit x_1 <= 1 is respected on the output grid", new.max_x1_minus_1.max() <= 1e-9)
check("figures 1-6 were written", all((OUT / f"fig{i}.pdf").stat().st_size > 0 for i in range(1, 7)))
check("Example 3.4: m, t_1 and a", near(main, r"m=([\d.]+)", 0.7546, 1e-4)
      and near(main, r"t1=([\d.]+)", 0.3375, 1e-4) and near(main, r" a=([\d.]+)", 0.1344, 1e-4))
check("identities (4.5), (4.6), (4.13)", algebra.count("True") == 4 and "False" not in algebra)
check("Remark 4.6: minimum of two feasible controls is infeasible",
      "infeasible: True" in minimum and near(minimum, r"limit = ([\d.]+)", 1.4943, 1e-4)
      and near(minimum, r"Gamma\*\(T\) = ([\d.]+)", 0.0623, 1e-4))

print("\nAll checks passed." if not failed else f"\n{len(failed)} check(s) failed.")
sys.exit(bool(failed))
