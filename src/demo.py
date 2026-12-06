"""
Final presentation demo (about 7 seconds). It only prints; it writes no files.

Part 1 is the 4-point example of Iteration 3: two new points at the same Euclidean distance from
the mean, but with very different Mahalanobis distances, so only one of them is flagged.
Part 2 fits the detector on the normal training X-rays with our from-scratch functions
(src/methods.py) and prints, for a few values of k, the false-alarm rate on the 369 held-out normal
scans and the AUC on the test split. These are the same numbers as in docs/generated/real_k_table.tex,
which src/run_real.py writes.

Run from the repository root:
    python src/demo.py                    # alpha = 0.05 and k = 5, 20, 43, 100
    python src/demo.py --alpha 0.01       # a stricter threshold
    python src/demo.py --k 10 43 100      # other values of k
"""

import argparse
import time

import numpy as np
from scipy import stats  # the chi-squared quantile only

from methods import (
    my_flatten_scale,
    my_center,
    my_covariance,
    my_power_eigs,
    my_trace,
    my_project,
    my_mle,
    my_cholesky,
    my_mahalanobis2,
    my_auc,
)
from load_data import load_pneumoniamnist, DATA_PATH

ap = argparse.ArgumentParser(
    description="Final presentation demo: the 4-point example and the real X-rays."
)
ap.add_argument(
    "--alpha", type=float, default=0.05, help="false-alarm rate the threshold promises"
)
ap.add_argument(
    "--k", type=int, nargs="+", default=[5, 20, 43, 100], help="numbers of components to show"
)
ap.add_argument(
    "--data", default=DATA_PATH, help="path of pneumoniamnist.npz (downloaded if missing)"
)
args = ap.parse_args()
a = args.alpha

# ---- Part 1: the 4-point example ----------------------------------------------------------
print(f"=== Part 1: the 4-point example (alpha = {a}) ===")
X4 = np.array([[1, 1], [2, 3], [3, 2], [2, 2]], float)
Q = np.array([[3, 3], [3, 1]], float)  # two new points
mu4, S4 = my_mle(X4)
d2_4 = my_mahalanobis2(Q, mu4, my_cholesky(S4))
tau4 = stats.chi2.ppf(1 - a, df=2)
for q, d in zip(Q, d2_4):
    dist = np.sqrt(np.sum((q - mu4) ** 2))
    print(
        f"  point ({int(q[0])}, {int(q[1])}): Euclidean distance {dist:.3f}, d^2 = {d:.3f}"
        f" -> {'FLAGGED' if d > tau4 else 'normal'} (threshold {tau4:.2f})"
    )

# ---- Part 2: the real chest X-rays --------------------------------------------------------
print(f"\n=== Part 2: real chest X-rays (alpha = {a}) ===")
t0 = time.time()
data = load_pneumoniamnist(args.data)
X = {s: my_flatten_scale(data[s][0]) for s in data}
y = {s: data[s][1] for s in data}
Xn_raw = X["train"][y["train"] == 0]
_, first = np.unique(Xn_raw, axis=0, return_index=True)
Xn = Xn_raw[np.sort(first)]  # normal training scans, duplicates dropped
held_n = np.vstack([X["val"][y["val"] == 0], X["test"][y["test"] == 0]])
test_n, test_p = X["test"][y["test"] == 0], X["test"][y["test"] == 1]

xbar, Xc = my_center(Xn)
C = my_covariance(Xc)
kmax = max(args.k)
lam, W, _ = my_power_eigs(C, kmax)
trC = my_trace(C)
print(
    f"  fitted on {len(Xn)} normal training scans; {kmax} eigenpairs by power iteration"
    f" in {time.time() - t0:.0f} s"
)
print(f"  {'k':>4} {'variance kept':>14} {'false alarms':>13} {'promised':>9} {'AUC':>6}")
for k in args.k:
    Wk = W[:, :k]
    mu, S = my_mle(my_project(Xn, xbar, Wk))
    L = my_cholesky(S)
    tau = stats.chi2.ppf(1 - a, df=k)
    far = np.mean(my_mahalanobis2(my_project(held_n, xbar, Wk), mu, L) > tau)
    auc = my_auc(
        my_mahalanobis2(my_project(test_n, xbar, Wk), mu, L),
        my_mahalanobis2(my_project(test_p, xbar, Wk), mu, L),
    )
    print(f"  {k:>4} {lam[:k].sum() / trC:>14.3f} {far:>13.4f} {a:>9.2f} {auc:>6.3f}")
print(
    f"  false alarms: share of the {len(held_n)} held-out normal scans that get flagged;"
    f" AUC on the test split"
)
