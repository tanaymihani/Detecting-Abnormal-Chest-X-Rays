"""
Iteration 3 - Small worked example, step by step (exact fractions where possible).

Four points in R^2 (one row = one 'image' with p = 2 'pixels'):
    x1 = (1,1), x2 = (2,3), x3 = (3,2), x4 = (2,2)
Two new points to score:
    q1 = (3,3)  (along the correlation)      q2 = (3,1)  (against the correlation)
Both are at the same Euclidean distance sqrt(2) from the mean.

Run:  python src/small_example.py
"""

from fractions import Fraction as F
from math import isqrt, sqrt, log
import numpy as np

from methods import (
    my_center,
    my_covariance,
    my_power_eigs,
    my_project,
    my_mle,
    my_inverse,
    my_ldl,
    my_cholesky,
    my_mahalanobis2,
    my_mahalanobis2_ldl,
    my_reconstruction_error,
)
from utils import report, sci, Macros, GEN
from config import LIB_TOL


def show(title, M):
    """Print a matrix of exact fractions under a title, one row per line."""
    M = np.atleast_2d(np.asarray(M, dtype=object))
    print(f"\n{title}")
    for row in M:
        print("   [" + "  ".join(f"{str(v):>7s}" for v in row) + " ]")


def exact_sqrt(q):
    """sqrt of a Fraction if it is a perfect square, else None."""
    a, b = q.numerator, q.denominator
    ra, rb = isqrt(a), isqrt(b)
    return F(ra, rb) if ra * ra == a and rb * rb == b else None


fr = np.vectorize(F, otypes=[object])
X = fr(np.array([[1, 1], [2, 3], [3, 2], [2, 2]]))
Qnew = fr(np.array([[3, 3], [3, 1]]))
n, p = X.shape
print("=" * 70)
print("SMALL WORKED EXAMPLE  (n = 4 points, p = 2)")
print("=" * 70)
show("Step 1. Data matrix X (rows = observations)", X)

# Step 2-3: mean and centring --------------------------------------------------
xbar, Xc = my_center(X)
show("Step 2. Mean  xbar = (1/n) X^T 1", xbar)
show("Step 3. Centred  X_c = X - 1 xbar^T", Xc)
print("   check: column sums of X_c =", [str(a) for a in Xc.sum(axis=0)])

# Step 4: covariance -------------------------------------------------------------
C = my_covariance(Xc)
show("Step 4. X_c^T X_c", Xc.T @ Xc)
show("        C = X_c^T X_c / (n-1)", C)

# Step 5: eigen-decomposition by hand (2x2) --------------------------------------
tr, det = C[0, 0] + C[1, 1], C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
disc = tr * tr - 4 * det
r = exact_sqrt(disc)
lam = [(tr + r) / 2, (tr - r) / 2]
print(f"\nStep 5. Characteristic polynomial: lambda^2 - ({tr}) lambda + ({det}) = 0")
print(f"        discriminant = {disc} = ({r})^2  ->  lambda_1 = {lam[0]}, lambda_2 = {lam[1]}")
vecs = []
for l in lam:
    M = C - l * fr(np.eye(2))
    # first row of (C - lambda I) v = 0:  M00 v0 + M01 v1 = 0  ->  v = (-M01, M00)
    v = np.array([-M[0, 1], M[0, 0]], dtype=object)
    v = v / v[0] if v[0] != 0 else v
    vecs.append(v)
    print(
        f"        lambda = {l}: C - lambda I = {[[str(a) for a in row] for row in M]}"
        f"  ->  v = {[str(a) for a in v]} (normalise by sqrt({v @ v}))"
    )
print(f"        check C v = lambda v:", [list(C @ v) == list(l * v) for l, v in zip(lam, vecs)])
print(f"        check v1 . v2 = {vecs[0] @ vecs[1]} (orthogonal, D3)")
print(f"        check tr(C) = {tr} = lambda_1 + lambda_2 = {lam[0] + lam[1]} (D5)")
print(f"        explained-variance ratios: {lam[0] / tr}, {lam[1] / tr}")

# PC1 scores: z = X_c w1, w1 = v1/||v1||;  exact in units of 1/sqrt(2)
raw = Xc @ vecs[0]
print(
    f"\n        PC1 scores X_c v1 = {[str(a) for a in raw]}  ->  z_1 = these / sqrt({vecs[0] @ vecs[0]})"
)
print("        = ", [f"{float(a) / sqrt(2):+.4f}" for a in raw])


# SVD route (D4): eigenvalues of X_c^T X_c are sigma^2 and lambda = sigma^2/(n-1)
G = Xc.T @ Xc
trG, detG = G[0, 0] + G[1, 1], G[0, 0] * G[1, 1] - G[0, 1] ** 2
rG = exact_sqrt(trG * trG - 4 * detG)
sig2 = [(trG + rG) / 2, (trG - rG) / 2]
print(
    f"\nStep 5'. SVD route: s^2 = eig(X_c^T X_c) = {[str(s) for s in sig2]}; s^2/(n-1) = "
    f"{[str(s / (n - 1)) for s in sig2]}  (= lambda, D4)"
)
# left singular vectors u_j = X_c w_j / s_j  (exact up to the square roots)
for j, (v, s2_) in enumerate(zip(vecs, sig2)):
    Xv = Xc @ v  # = sqrt(2) s_j u_j, because w_j = v / sqrt(2)
    print(
        f"        s_{j+1} = sqrt({s2_}),  v_{j+1} = w_{j+1},  u_{j+1} = X_c w_{j+1} / s_{j+1} = "
        f"{[str(a) for a in Xv]} / sqrt({Xv @ Xv})"
    )

# Float versions with the from-scratch power iteration, vs library
lam_pw, W_pw, it = my_power_eigs(np.asarray(C, float), k=2)
lam_lib, V_lib = np.linalg.eigh(np.asarray(C, float))
a_lam_exact, _ = report("power-iteration lambda vs exact", lam_pw, [float(l) for l in lam])
a_lam, _ = report("power-iteration lambda vs eigh", lam_pw, lam_lib[::-1])
sgn = np.sign(np.sum(W_pw * V_lib[:, ::-1], axis=0))
a_vec, _ = report("power-iteration W vs eigh (sign)", W_pw * sgn, V_lib[:, ::-1])
s_lib = np.linalg.svd(np.asarray(Xc, float), compute_uv=False)
a_svd, _ = report("s^2/(n-1) vs lambda", s_lib**2 / (n - 1), [float(l) for l in lam])
# the full SVD from our components: s_j = ||X_c w_j||, u_j = X_c w_j / s_j, V = W
Xcf = np.asarray(Xc, float)
Wex = np.column_stack([np.asarray(v, float) / sqrt(float(v @ v)) for v in vecs])
s_our = np.linalg.norm(Xcf @ Wex, axis=0)
U_our = (Xcf @ Wex) / s_our
U_lib, s_l, Vt_lib = np.linalg.svd(Xcf, full_matrices=False)
sg = np.sign(np.sum(Wex * Vt_lib.T, axis=0))
a_sv, _ = report("singular values vs svd", s_our, s_l)
a_U, _ = report("U (signs aligned) vs svd", U_our * sg, U_lib)
a_V, _ = report("V (signs aligned) vs svd", Wex * sg, Vt_lib.T)
a_rec, _ = report("s1 u1 w1^T + s2 u2 w2^T vs X_c", (U_our * s_our) @ Wex.T, Xcf)
assert all(
    list(C @ v) == list(l * v) for l, v in zip(lam, vecs)
), "C v = lambda v must hold exactly"

# Step 6: explained-variance rule;  Step 7: scores on both components
cum1 = lam[0] / tr
k_ex = 1 if cum1 >= F(9, 10) else 2
print(
    f"\nStep 6. cumulative explained variance: k=1 -> {cum1}, k=2 -> {(lam[0] + lam[1]) / tr};"
    f" the 0.90 rule gives k = {k_ex} = p"
)
raw2 = Xc @ vecs[1]
print(
    f"Step 7. scores Z = X_c W: PC1 = {[str(a) for a in raw]} / sqrt(2), "
    f"PC2 = {[str(a) for a in raw2]} / sqrt(2)  (a rotation of X_c, since k = p)"
)

# Step 8: MLE of the multivariate normal -----------------------------------------
mu, S = my_mle(X)
show("Step 8. MLE  mu_hat = xbar", mu)
show("        Sigma_hat = (1/n) X_c^T X_c", S)
print("        check Sigma_hat = (n-1)/n C :", (S == C * F(n - 1, n)).all())

# Step 9: inverse by Gauss-Jordan, and LDL^T ---------------------------------------
print("\nStep 9a. Gauss-Jordan on [Sigma_hat | I]:")
Sinv = my_inverse(S, verbose=True, show=show)
show("        Sigma_hat^{-1}", Sinv)
show("        check Sigma_hat Sigma_hat^{-1} (must be I exactly)", S @ Sinv)
Lt, D = my_ldl(S)
show("Step 9b. Lt D Lt^T (Lt = L-tilde, unit lower-triangular):  Lt", Lt)
show("        D", D)
show("        check Lt D Lt^T (must equal Sigma_hat)", Lt @ np.diag(D) @ Lt.T)
print("        (Cholesky factor is L = Lt diag(sqrt(D)); sqrt(1/2), sqrt(3/8) are irrational)")

# Step 10: Mahalanobis distances ----------------------------------------------------
print("\nStep 10. Mahalanobis distances of the new points")
d2_ldl = my_mahalanobis2_ldl(Qnew, mu, Lt, D)
route_gap = F(0)  # largest difference between the exact routes
for qi, q in enumerate(Qnew):
    v = q - mu
    xi = [v[0], v[1] - Lt[1, 0] * v[0]]
    d2_inv = v @ Sinv @ v
    d2_eig = sum((v @ vec) ** 2 / (vec @ vec) / (l * F(n - 1, n)) for l, vec in zip(lam, vecs))
    route_gap = max(route_gap, abs(d2_inv - d2_ldl[qi]), abs(d2_eig - d2_ldl[qi]))
    print(
        f"   q{qi+1} = {list(map(str, q))}: v = q - mu = {list(map(str, v))}, "
        f"||v||^2 = {v @ v}"
    )
    print(
        f"        Lt xi = v -> xi = {list(map(str, xi))};  d^2 = xi1^2/D1 + xi2^2/D2 = {d2_ldl[qi]}"
    )
    print(
        f"        second way, v^T Sigma^-1 v = {d2_inv};  eigen route sum (v.w_j)^2/sigma_j^2 = {d2_eig}"
    )

# float version with Cholesky vs numpy
Sf = np.asarray(S, float)
Lf = my_cholesky(Sf)
a_chol, _ = report("my_cholesky vs numpy", Lf, np.linalg.cholesky(Sf))
d2f = my_mahalanobis2(np.asarray(Qnew, float), np.asarray(mu, float), Lf)
a_d2, _ = report("d^2 (Cholesky) vs exact", d2f, [float(x) for x in d2_ldl])

# exact checks (these must hold with no rounding at all)
eye = fr(np.eye(2))
inv_gap = max(abs(a) for a in (S @ Sinv - eye).ravel())
ldl_gap = max(abs(a) for a in (Lt @ np.diag(D) @ Lt.T - S).ravel())
assert inv_gap == 0 and ldl_gap == 0 and route_gap == 0, "exact checks failed"
assert d2_ldl[0] == F(8, 3) and d2_ldl[1] == 8, "unexpected Mahalanobis distances"
print(
    f"exact checks: S S^-1 - I = {inv_gap}, Lt D Lt^T - S = {ldl_gap}, "
    f"largest gap between the exact d^2 routes = {route_gap}"
)

# Step 11: threshold -------------------------------------------------------------------
tau = -2 * log(0.05)  # chi^2_2 quantile has the closed form -2 ln(alpha)
print(f"\nStep 11. tau_0.05 = chi2_(2, 0.95) = -2 ln 0.05 = {tau:.4f}")
for qi, d in enumerate(d2_ldl):
    print(f"   q{qi+1}: d^2 = {d} = {float(d):.4f} -> {'FLAG' if d > tau else 'normal'}")

# PCA truncation k = 1 --------------------------------------------------------------
w1 = np.asarray(vecs[0], float) / np.sqrt(2)
Z1 = my_project(np.asarray(Qnew, float), np.asarray(xbar, float), w1[:, None])
s1 = float(lam[0] * F(n - 1, n))
print("\nWith only k = 1 component (sigma_1^2 = 3/4):")
for qi in range(2):
    rec = my_reconstruction_error(
        np.asarray(Qnew, float)[qi : qi + 1], np.asarray(xbar, float), w1[:, None]
    )[0]
    print(
        f"   q{qi+1}: z1 = {Z1[qi,0]:+.4f}, d^2 = z1^2/sigma_1^2 = {Z1[qi,0]**2 / s1:.4f}, "
        f"reconstruction error = {rec:.4f}"
    )
print("   -> q2 is invisible to d^2 with k = 1 but has residual 2: see assumption A5.")

# numbers for the report (docs/generated/small_results.tex, verif_small.tex) ------------
M = Macros("small_results.tex")
M["smallLamExactDiff"], M["smallLamDiff"], M["smallVecDiff"] = (
    sci(a_lam_exact),
    sci(a_lam),
    sci(a_vec),
)
M["smallSvdDiff"], M["smallCholDiff"], M["smallDtwoDiff"] = sci(a_svd), sci(a_chol), sci(a_d2)
M["smallRouteGap"], M["smallInvGap"] = str(route_gap), str(inv_gap)
M["smallSvdSigDiff"], M["smallSvdUDiff"], M["smallSvdVDiff"], M["smallSvdRec"] = (
    sci(a_sv),
    sci(a_U),
    sci(a_V),
    sci(a_rec),
)
M.save()
ok = lambda x: r"\cmark" if x < LIB_TOL else r"\xmark"
rows = [
    rf"Small example & $\hat\Sigma^{{-1}}$, $d^2(q_1)$, $d^2(q_2)$ & exact fractions, 3 exact routes & ${route_gap}$ & {ok(float(route_gap))} \\",
    rf"Small example & $\hat\Sigma\hat\Sigma^{{-1}}$ & $I$ (exact) & ${inv_gap}$ & {ok(float(inv_gap))} \\",
    rf"Small example & $\hat\lambda_1,\hat\lambda_2$ (power iteration) & characteristic polynomial & max $={sci(a_lam_exact)}$ & {ok(a_lam_exact)} \\",
    rf"Small example & $\hat w_1,\hat w_2$ (signs aligned) & \texttt{{np.linalg.eigh}} & max $={sci(a_vec)}$ & {ok(a_vec)} \\",
    rf"Small example & Cholesky $L$ & \texttt{{np.linalg.cholesky}} & max $={sci(a_chol)}$ & {ok(a_chol)} \\",
    rf"Small example & $d^2(q_1)$, $d^2(q_2)$ in floating point & exact fractions & max $={sci(a_d2)}$ & {ok(a_d2)} \\",
    rf"Small example & $s_j$, $U$, $V$ from our components & \texttt{{np.linalg.svd}} & max $={sci(max(a_sv, a_U, a_V))}$ & {ok(max(a_sv, a_U, a_V))} \\",
]
open(f"{GEN}/verif_small.tex", "w").write("\n".join(rows) + "\n")
print(f"[rows] wrote {len(rows)} verification rows to docs/generated/verif_small.tex")
