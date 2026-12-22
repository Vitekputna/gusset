"""G3 demonstration: the *same* gusset problem definitions solved by CalculiX and by MYSTRAN.

    python examples/g3_nafems.py [outdir]

Prints a benchmark table (target, both solvers, deviation, solver-to-solver difference) and
writes it as Markdown next to the run directories.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_nafems_g3 import FV52, fv12, fv16, fv52, fv52_hss, le1, le10  # noqa: E402

SOLVERS = (("calculix", None), ("nastran", "mystran"))


def main(out: Path) -> str:
    rows = []
    for label, bench, names in (("LE1 σyy(D) [MPa]", le1, ["σyy"]), ("LE10 σyy(D) [MPa]", le10, ["σyy"]),
                                ("FV52 as specified [Hz]", fv52, [f"f{k}" for k in range(4, 11)]),
                                ("FV52 hard-SS [Hz]", fv52_hss, ["f(1,1)", "f(1,2)", "f(2,1)", "f(2,2)"]),
                                ("FV16 clamped shell [Hz]", fv16, [f"f{k}" for k in range(1, 7)]),
                                ("FV12 free shell [Hz]", fv12, [f"f{k}" for k in range(7, 13)])):
        got = {}
        for be, d in SOLVERS:
            p, evaluate, target, tol = bench(be) if bench in (fv16, fv12) else bench()
            if p.validate(be, d).errors:
                got[be] = None  # refused up front (e.g. MYSTRAN free-free)
                continue
            t0 = time.time()
            v = np.atleast_1d(evaluate(p.run(be, out / f"{bench.__name__}_{be}", dialect=d)))
            got[be] = ((v[3:10] if bench is fv52 else v[6:12] if bench is fv12 else v), time.time() - t0)
        target = np.atleast_1d(target)
        for k, n in enumerate(names):
            cells = []
            for be in ("calculix", "nastran"):
                if got[be] is None:
                    cells.append("refused by validate()")
                else:
                    v = got[be][0][k]
                    cells.append(f"{v:.5g} ({100 * (v / target[k] - 1):+.2f} %)")
            diff = (f"{abs(got['calculix'][0][k] / got['nastran'][0][k] - 1):.1e}"
                    if got["calculix"] and got["nastran"] else "—")
            note = " (tri6 vs tri3 mesh)" if bench is fv16 else ""
            rows.append(f"| {label} | {n} | {target[k]:.5g} | {cells[0]} | {cells[1]} | {diff}{note} |")
    head = ("| Benchmark | Quantity | NAFEMS target | CalculiX | MYSTRAN | CalculiX vs MYSTRAN |\n"
            "|---|---|---|---|---|---|")
    table = head + "\n" + "\n".join(rows)
    (out / "g3_nafems.md").write_text(table + "\n")
    return table


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "g3_out")
    out.mkdir(parents=True, exist_ok=True)
    print(main(out))
    _ = FV52
