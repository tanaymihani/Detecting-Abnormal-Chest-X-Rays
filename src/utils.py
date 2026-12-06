"""Shared helpers: the course's report() comparison printer, a LaTeX-macro writer (so that every
number in the report is produced by a script) and Hotelling's prediction of the false-alarm rate.
"""

import os
import numpy as np
from scipy import stats  # the F distribution only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
GEN = os.path.join(ROOT, "docs", "generated")
os.makedirs(FIG, exist_ok=True)
os.makedirs(GEN, exist_ok=True)


def report(name, mine, ref):
    """Print max |mine - ref| and the relative error ||mine - ref|| / ||ref||.
    (The course helper. We also return the two numbers so the scripts can write them
    to the report, and print 'rel = n/a' when the reference is exactly zero.)
    Input: name (str), mine and ref, arrays of the same shape.
    Output: (max |mine - ref|, ||mine - ref|| / ||ref||), two floats."""
    mine, ref = np.asarray(mine, float), np.asarray(ref, float)
    abs_err = np.abs(mine - ref).max()
    ref_norm = np.linalg.norm(ref)
    if ref_norm == 0:
        rel_err = float("nan")
        print(f"{name:32s} max|diff| = {abs_err:.2e}   rel = n/a (reference is 0)")
    else:
        rel_err = np.linalg.norm(mine - ref) / ref_norm
        print(f"{name:32s} max|diff| = {abs_err:.2e}   rel = {rel_err:.2e}")
    return abs_err, rel_err


def sci(x, digits=1):
    """LaTeX scientific notation, e.g. 3.2\\times10^{-15}; ordinary notation with 3 significant
    digits between 0.01 and 9999.  Input: x (float), digits after the point.  Output: a string."""
    x = float(x)
    if x == 0:
        return "0"
    if not np.isfinite(x):
        return r"\infty"
    e = int(np.floor(np.log10(abs(x))))
    if -2 <= e <= 3:  # ordinary range: 3 significant digits
        return f"{x:.{max(2 - e, 0)}f}"
    m = x / 10**e
    if round(abs(m), digits) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits}f}\\times10^{{{e}}}"


def fmt(x, d=3):
    """x with d decimals, as a string for the report macros.  Input: x (float), d (int).  Output: str."""
    return f"{float(x):.{d}f}"


# F = (n - k) d^2 / (k (n + 1)) ~ F(k, n - k)   (Remark R1; final report eq. (8))
def hotelling_far(tau, n, k):
    """Hotelling's prediction of the false-alarm rate: the chance that a NEW normal point has d^2 > tau
    when mu and Sigma are maximum-likelihood estimates from n points in k dimensions (the k directions
    treated as fixed).  Input: tau (float), n (int), k (int) with n > k.  Output: a float in [0, 1].
    """
    return stats.f.sf((n - k) * tau / (k * (n + 1)), k, n - k)


class Macros:
    """Collects \\def\\name{value} lines and writes them to docs/generated/<file>.tex."""

    def __init__(self, filename):
        """Start an empty list of macros for docs/generated/<filename>."""
        self.path = os.path.join(GEN, filename)
        self.lines = []

    def __setitem__(self, name, value):
        """M[name] = value adds \\def\\name{value}; names must be letters only (a LaTeX rule)."""
        assert name.isalpha(), f"macro names must be letters only: {name}"
        self.lines.append(f"\\def\\{name}{{{value}}}")

    def save(self):
        """Write all collected macros to the file and say how many."""
        with open(self.path, "w") as f:
            f.write("% AUTO-GENERATED - do not edit by hand\n")
            f.write("\n".join(self.lines) + "\n")
        print(f"[macros] wrote {len(self.lines)} values to {os.path.relpath(self.path, ROOT)}")
