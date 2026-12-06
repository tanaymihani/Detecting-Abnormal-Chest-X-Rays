"""
Iteration 2 simulation check + Iteration 3 simulation test.

Sim A  - the multivariate-normal step alone (course Project 9 model: d = 5, n = 5000,
         Sigma = B B^T + 5 I, seed 0, 50 attacks shifted by +4).
Sim B  - the full pipeline (PCA -> scores -> MVN -> chi-squared threshold) on
         synthetic 64-pixel 'images' with known principal directions and variances.

Every number used in the report is written to docs/generated/sim_results.tex,
every figure to figures/.      Run:  python src/check_simulation.py
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats  # quantiles + checks only

from methods import (
    my_center,
    my_covariance,
    my_power_eigs,
    my_trace,
    my_choose_k,
    my_project,
    my_mle,
    my_cholesky,
    my_inverse,
    my_mahalanobis2,
    my_rates,
    my_auc,
    my_roc,
    my_reconstruction_error,
)
from simulate import simulate_normal, simulate_attacks, simulate_t, simulate_images
from utils import report, sci, fmt, Macros, FIG, GEN, hotelling_far
from config import (
    ALPHAS,
    LIB_TOL,
    SIM_A,
    SIM_A_FRESH,
    SIM_A_ATTACKS,
    SIM_T,  # all parameters
    SWEEP_NS,
    SWEEP_A,
    SWEEP_B,
)

M = Macros("sim_results.tex")
VER = []  # rows of the verification table
# print quality: 300 dpi, TrueType fonts, sharp pixels
plt.rcParams.update(
    {
        "font.size": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "image.interpolation": "nearest",
    }
)


def ver(data, qty, ref, diff, ok):
    """Add one row to the verification table (docs/generated/verif_sim.tex): data set, quantity,
    reference, difference, and a check mark if ok, else a cross."""
    mark = r"\cmark" if ok else r"\xmark"
    VER.append(f"{data} & {qty} & {ref} & {diff} & {mark} " + r"\\")


# =============================================================================
# SIM A : multivariate normal step
# =============================================================================
print("=" * 70 + "\nSIM A  (d = 5, n = 5000, seed 0)\n" + "=" * 70)
d, n, alphas = SIM_A["d"], SIM_A["n"], ALPHAS
X, mu, Sigma = simulate_normal(d=d, n=n, seed=SIM_A["seed"])
mu_hat, S_hat = my_mle(X)  # Step 8

se_mu = np.sqrt(np.diag(Sigma) / n)
se_S = np.sqrt((np.outer(np.diag(Sigma), np.diag(Sigma)) + Sigma**2) / n)
z_mu = np.max(np.abs(mu_hat - mu) / se_mu)
z_S = np.max(np.abs(S_hat - Sigma) / se_S)
report("mu_hat vs true mu (= 0)", mu_hat, mu)
report("Sigma_hat vs true Sigma", S_hat, Sigma)
print(f"max |mu_hat - mu| / SE = {z_mu:.2f},  max |S_hat - Sigma| / SE = {z_S:.2f}")
M["simAmuErr"] = sci(np.linalg.norm(mu_hat - mu))
M["simAmuZ"] = fmt(z_mu, 2)
M["simASigRel"] = sci(np.linalg.norm(S_hat - Sigma) / np.linalg.norm(Sigma))
M["simASigZ"] = fmt(z_S, 2)
ver(
    "Sim A ($n=5000$)", r"$\hat\mu$", r"true $\mu$ (in SEs)", f"max $= {fmt(z_mu,2)}$ SE", z_mu < 3
)
ver(
    "Sim A ($n=5000$)",
    r"$\hat\Sigma$",
    r"true $\Sigma$ (in SEs)",
    f"max $= {fmt(z_S,2)}$ SE",
    z_S < 3,
)
# assumption A1 on the simulated data: independent draws, so no repeated rows
M["simAdup"] = str(len(X) - len(np.unique(X, axis=0)))

# table of true vs estimated values
rows = []
for i in range(d):
    nxt = f"${Sigma[i, i+1]:+.3f}$ & ${S_hat[i, i+1]:+.3f}$" if i + 1 < d else "-- & --"
    rows.append(
        f"{i+1} & ${mu[i]:.0f}$ & ${mu_hat[i]:+.3f}$ & ${Sigma[i,i]:.3f}$ & ${S_hat[i,i]:.3f}$"
        f" & {nxt} \\\\"
    )
open(f"{GEN}/simA_table.tex", "w").write("\n".join(rows) + "\n")

L = my_cholesky(S_hat)  # Step 9
a_L, _ = report("Cholesky vs numpy", L, np.linalg.cholesky(S_hat))
Sinv = my_inverse(S_hat)
a_inv, _ = report("Gauss-Jordan inverse vs numpy", Sinv, np.linalg.inv(S_hat))
d2 = my_mahalanobis2(X, mu_hat, L)  # Step 10
diff = X - mu_hat
d2_lib = np.sum(diff @ np.linalg.inv(S_hat) * diff, axis=1)
a_d2, r_d2 = report("d^2 vs numpy.inv", d2, d2_lib)
M["simALdiff"], M["simAinvdiff"], M["simAdiffdtwo"] = sci(a_L), sci(a_inv), sci(a_d2)
ver(
    "Sim A ($n=5000$)",
    "$L$ (Cholesky)",
    r"\texttt{np.linalg.cholesky}",
    f"max $={sci(a_L)}$",
    a_L < LIB_TOL,
)
ver(
    "Sim A ($n=5000$)",
    r"$\hat\Sigma^{-1}$",
    r"\texttt{np.linalg.inv}",
    f"max $={sci(a_inv)}$",
    a_inv < LIB_TOL,
)
ver(
    "Sim A ($n=5000$)",
    "$d^2$ (all points)",
    r"\texttt{inv}-based $d^2$",
    f"rel $={sci(r_d2)}$",
    r_d2 < LIB_TOL,
)

# in-sample identity: mean d^2 = k exactly when mu, Sigma are the MLEs (Remark R2)
M["simAmeandtwo"] = f"{d2.mean():.12f}"
M["simAmeanErr"] = sci(abs(d2.mean() - d))
print("mean d^2 (should be exactly d = 5):", d2.mean())

# whitening through the eigen-decomposition (Q4)
lamS, QS = my_power_eigs(S_hat, d)[:2]
S_inv_half = QS @ np.diag(lamS**-0.5) @ QS.T
Zw = (X - mu_hat) @ S_inv_half
covZ = my_mle(Zw)[1]
a_white, _ = report("Cov(Z_white) vs I", covZ, np.eye(d))
a_d2w, _ = report("d^2 whitening vs Cholesky", np.sum(Zw**2, axis=1), d2)
M["simAwhite"], M["simAdtwoWhite"] = sci(a_white), sci(a_d2w)
ver(
    "Sim A ($n=5000$)",
    r"$\mathrm{Cov}(\hat\Sigma^{-1/2}(x-\hat\mu))$",
    "$I_5$",
    f"max $={sci(a_white)}$",
    a_white < LIB_TOL,
)

# false-alarm rates: in-sample and on 20 000 fresh normal points from the same truth
X_fresh = np.random.default_rng(SIM_A_FRESH["seed"]).multivariate_normal(
    mu, Sigma, size=SIM_A_FRESH["size"]
)
d2_fresh = my_mahalanobis2(X_fresh, mu_hat, L)
attacks = simulate_attacks(mu, Sigma, **SIM_A_ATTACKS)
d2_att = my_mahalanobis2(attacks, mu_hat, L)
for a in alphas:
    tau = stats.chi2.ppf(1 - a, df=d)
    far_in = np.mean(d2 > tau)
    far_out, det, prec = my_rates(d2_fresh, d2_att, tau)
    se = np.sqrt(a * (1 - a) / n)
    tag = "one" if a == 0.01 else "five"
    M[f"simAtau{tag}"] = fmt(tau, 3)
    M[f"simAfarIn{tag}"] = fmt(far_in, 4)
    M[f"simAfarOut{tag}"] = fmt(far_out, 4)
    M[f"simAthreeSE{tag}"] = fmt(3 * se, 4)
    M[f"simAdet{tag}"] = fmt(det, 2)
    M[f"simAhot{tag}"] = fmt(hotelling_far(tau, n, d), 4)
    print(
        f"alpha={a}: tau={tau:.3f}  FAR in={far_in:.4f} fresh={far_out:.4f} "
        f"(alpha +- 3SE = {a} +- {3*se:.4f}),  attacks detected={det:.2f}"
    )
    ver(
        "Sim A ($n=5000$)",
        f"FAR, $\\alpha={a}$",
        r"$\alpha\pm3$\,SE",
        f"${fmt(far_in,4)}$ vs ${a}\\pm{fmt(3*se,4)}$",
        abs(far_in - a) < 3 * se,
    )
ks_p = stats.kstest(d2, "chi2", args=(d,)).pvalue
M["simAks"] = fmt(ks_p, 2)
print("KS p-value d^2 vs chi2_5:", ks_p)
ver(
    "Sim A ($n=5000$)",
    "$d^2$ distribution",
    r"$\chi^2_5$ (KS test)",
    f"$p={fmt(ks_p,2)}$",
    ks_p > 0.01,
)
# assumption A4 on the simulated data: training d^2 and fresh d^2 come from the same law
ks2_p = stats.ks_2samp(d2, d2_fresh).pvalue
M["simAksTwo"] = fmt(ks2_p, 2)
print("two-sample KS p-value, training d^2 vs fresh d^2:", ks2_p)

# figure: histogram + QQ plot of d^2
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
grid = np.linspace(0, 25, 300)
ax[0].hist(d2, bins=60, density=True, color="#9ecae1", edgecolor="white", label="$d^2$ (sim A)")
ax[0].plot(grid, stats.chi2.pdf(grid, d), "k-", lw=1.2, label=r"$\chi^2_5$ density")
ax[0].axvline(stats.chi2.ppf(0.99, d), color="#d62728", ls="--", lw=1, label=r"$\tau_{0.01}$")
ax[0].set_xlabel("$d^2$")
ax[0].set_ylabel("density")
ax[0].legend(frameon=False)
ax[0].set_title("Histogram of $d^2$")
pr = (np.arange(1, n + 1) - 0.5) / n
ax[1].plot(stats.chi2.ppf(pr, d), np.sort(d2), ".", ms=2, color="#3182bd")
ax[1].plot([0, 30], [0, 30], "k--", lw=1)
ax[1].set_xlabel(r"$\chi^2_5$ quantiles")
ax[1].set_ylabel("sorted $d^2$")
ax[1].set_title("QQ plot")
fig.tight_layout()
fig.savefig(f"{FIG}/simA_d2.pdf")
plt.close(fig)

# --- error and false-alarm rate against n (R replications per n, same truth) ----
ns, R = np.array(SWEEP_NS), SWEEP_A["reps"]
err_mu, err_S, far_n = [], [], []
for nn in ns:
    e1 = e2 = f = 0.0
    for r in range(R):
        rg = np.random.default_rng(SWEEP_A["seed0"] + r)
        Xr = rg.multivariate_normal(mu, Sigma, size=nn)
        m_r, S_r = my_mle(Xr)
        e1 += np.linalg.norm(m_r - mu)
        e2 += np.linalg.norm(S_r - Sigma) / np.linalg.norm(Sigma)
        Xt = rg.multivariate_normal(mu, Sigma, size=2000)
        f += np.mean(my_mahalanobis2(Xt, m_r, my_cholesky(S_r)) > stats.chi2.ppf(0.95, d))
    err_mu.append(e1 / R)
    err_S.append(e2 / R)
    far_n.append(f / R)
err_mu, err_S, far_n = map(np.array, (err_mu, err_S, far_n))
slope_mu = np.polyfit(np.log(ns), np.log(err_mu), 1)[0]
slope_S = np.polyfit(np.log(ns), np.log(err_S), 1)[0]
hot_n = np.array([hotelling_far(stats.chi2.ppf(0.95, d), nn, d) for nn in ns])
print(
    "n:",
    ns,
    "\n  ||mu_hat-mu||:",
    err_mu.round(4),
    " slope",
    round(slope_mu, 3),
    "\n  rel Sigma err:",
    err_S.round(4),
    " slope",
    round(slope_S, 3),
    "\n  FAR(0.05) fresh:",
    far_n.round(4),
    "\n  Hotelling pred:",
    hot_n.round(4),
)
M["simAslopeMu"], M["simAslopeSig"] = fmt(slope_mu, 3), fmt(slope_S, 3)
M["simAfarFifty"], M["simAhotFifty"] = fmt(far_n[0], 4), fmt(hot_n[0], 4)
M["simAfarFiveK"], M["simAhotFiveK"] = fmt(far_n[-1], 4), fmt(hot_n[-1], 4)
rows = [
    f"{nn} & {a:.4f} & {b:.4f} & {c:.4f} & {h:.4f} \\\\"
    for nn, a, b, c, h in zip(ns, err_mu, err_S, far_n, hot_n)
]
open(f"{GEN}/simA_n_table.tex", "w").write("\n".join(rows) + "\n")
ver(
    "Sim A ($n=50\\ldots5000$)",
    r"slope of $\|\hat\mu-\mu\|$ vs $n$",
    r"$-1/2$",
    f"${fmt(slope_mu,3)}$",
    abs(slope_mu + 0.5) < 0.05,
)

# --- stress tests -----------------------------------------------------------------
Xt3 = simulate_t(mu, Sigma, n=n, **SIM_T)
m3, S3 = my_mle(Xt3)
d2_t3 = my_mahalanobis2(Xt3, m3, my_cholesky(S3))
for a in alphas:
    tag = "one" if a == 0.01 else "five"
    M[f"simTfar{tag}"] = fmt(np.mean(d2_t3 > stats.chi2.ppf(1 - a, d)), 4)
print(
    "t3 stress: FAR at 0.01 / 0.05 =",
    M.lines[-2].split("{")[-1][:-1],
    M.lines[-1].split("{")[-1][:-1],
)
far_t3_1 = np.mean(d2_t3 > stats.chi2.ppf(0.99, d))
ver(
    "Sim A stress ($t_3$)",
    r"FAR, $\alpha=0.01$",
    r"expected $\neq\alpha$",
    f"${fmt(far_t3_1,4)}$ vs $0.01$",
    far_t3_1 > 0.01 + 3 * np.sqrt(0.01 * 0.99 / n),
)

X_dup = np.column_stack([X, X[:, 0]])  # exact copy of feature 1
S_dup = my_mle(X_dup)[1]
cond_dup = np.linalg.cond(S_dup)
try:
    my_cholesky(S_dup)
    chol_msg = "succeeded (unexpected)"
except ValueError as e:
    chol_msg = str(e)
X_near = np.column_stack([X, X[:, 0] + 1e-6 * np.random.default_rng(1).normal(size=n)])
S_near = my_mle(X_near)[1]
cond_near = np.linalg.cond(S_near)
try:
    my_cholesky(S_near)
    M["simAcholNear"] = "still runs"
except ValueError as e:
    M["simAcholNear"] = "also fails (" + str(e) + ")"
print(
    f"duplicate feature: cond = {cond_dup:.2e}, my_cholesky -> {chol_msg};"
    f" near-duplicate cond = {cond_near:.2e};  cond(S_hat) = {np.linalg.cond(S_hat):.2f}"
)
M["simAcond"] = fmt(np.linalg.cond(S_hat), 2)
M["simAcondDup"] = sci(cond_dup)
M["simAcondNear"] = sci(cond_near)
M["simAcholMsg"] = chol_msg.replace("_", r"\_")
ver(
    "Sim A stress (dup.\\ feature)",
    r"$\mathrm{cond}(\hat\Sigma)$",
    r"expected $\approx\infty$",
    f"${sci(cond_dup)}$; Cholesky fails",
    cond_dup > 1e12,
)

fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.8))
pr = (np.arange(1, n + 1) - 0.5) / n
ax.plot(stats.chi2.ppf(pr, d), np.sort(d2), ".", ms=2, label="normal data")
ax.plot(stats.chi2.ppf(pr, d), np.sort(d2_t3), ".", ms=2, color="#d62728", label="$t_3$ data")
ax.plot([0, 30], [0, 30], "k--", lw=1)
ax.set_xlim(0, 30)
ax.set_ylim(0, 60)
ax.set_xlabel(r"$\chi^2_5$ quantiles")
ax.set_ylabel("sorted $d^2$")
ax.legend(frameon=False)
ax.set_title("Stress test: heavy tails")
fig.tight_layout()
fig.savefig(f"{FIG}/simA_stress_t3.pdf")
plt.close(fig)

# =============================================================================
# SIM B : full pipeline on synthetic images
# =============================================================================
print("\n" + "=" * 70 + "\nSIM B  (p = 64 pixels, true k = 5, n = 2000)\n" + "=" * 70)
Xtr, Xte, Xan, T = simulate_images(seed=0)
nB, p = Xtr.shape
xbar, Xc = my_center(Xtr)  # Steps 2-3
C = my_covariance(Xc)  # Step 4
trC = my_trace(C)
K = 10
lam, W, its = my_power_eigs(C, K, tol=1e-12, max_iter=50000)  # Step 5
lam_lib, V_lib = np.linalg.eigh(C)
lam_lib, V_lib = lam_lib[::-1], V_lib[:, ::-1]
a_lam, _ = report("eigenvalues (top 10) vs eigh", lam, lam_lib[:K])
sgn = np.sign(np.sum(W * V_lib[:, :K], axis=0))
a_vec, _ = report("eigenvectors (top 5) vs eigh", (W * sgn)[:, :5], V_lib[:, :5])
s_svd = np.linalg.svd(Xc, compute_uv=False)
a_svd, _ = report("lambda vs sigma^2/(n-1)  (D4)", lam, s_svd[:K] ** 2 / (nB - 1))
a_tr, _ = report("tr(C) vs sum of eigenvalues (D5)", trC, lam_lib.sum())
print("iterations per component:", its)
# assumption A1 on the simulated data: independent draws, so no repeated rows
M["simBdup"] = str(nB - len(np.unique(Xtr, axis=0)))
M["simBits"] = ", ".join(str(i) for i in its[:6])
M["simBitsFive"] = ", ".join(str(i) for i in its[:5])
# D1: C symmetric with non-negative eigenvalues;  D2: variance along w_1 is lambda_1;  D3: W^T W = I
M["simBminEig"] = sci(lam_lib.min())
a_symC, _ = report("C^T vs C (D1)", C.T, C)
M["simBsymC"] = sci(a_symC)
a_var, _ = report("var(X_c w_1) vs lambda_1 (D2)", np.var(Xc @ W[:, 0], ddof=1), lam[0])
M["simBvarDiff"] = sci(a_var)
a_WtW, _ = report("W^T W vs I (D3)", W.T @ W, np.eye(K))
M["simBorthW"] = sci(a_WtW)
M["simBlamdiff"], M["simBvecdiff"], M["simBsvddiff"], M["simBtrdiff"] = map(
    sci, (a_lam, a_vec, a_svd, a_tr)
)
ver(
    "Sim B ($n=2000$)",
    r"$\hat\lambda_1,\dots,\hat\lambda_{10}$",
    r"\texttt{np.linalg.eigh}",
    f"max $={sci(a_lam)}$",
    a_lam < LIB_TOL,
)
ver(
    "Sim B ($n=2000$)",
    r"$\hat w_1,\dots,\hat w_5$ (signs aligned)",
    r"\texttt{np.linalg.eigh}",
    f"max $={sci(a_vec)}$",
    a_vec < LIB_TOL,
)
ver(
    "Sim B ($n=2000$)",
    r"$\hat\lambda_j$ vs $s_j^2/(n-1)$",
    r"\texttt{np.linalg.svd}",
    f"max $={sci(a_svd)}$",
    a_svd < LIB_TOL,
)

eig_true = T["eig"]
seB = eig_true[:5] * np.sqrt(2 / nB)
zB = np.abs(lam[:5] - eig_true[:5]) / seB
align = np.abs(W[:, :5].T @ T["W"])
report("lambda_hat 1..5 vs truth", lam[:5], eig_true[:5])
print("lambda_hat:", lam[:5].round(3), " true:", eig_true[:5], " |err|/SE:", zB.round(2))
print("|W_hat^T W_true|:\n", align.round(3))
rows = [
    f"{j+1} & {eig_true[j]:.2f} & {lam[j]:.3f} & {seB[j]:.3f} & {zB[j]:.2f} & {align[j,j]:.4f} \\\\"
    for j in range(5)
]
open(f"{GEN}/simB_table.tex", "w").write("\n".join(rows) + "\n")
M["simBmaxZ"] = fmt(zB.max(), 2)
M["simBminAlign"] = fmt(np.min(np.diag(align)), 4)
M["simBmaxOff"] = sci(np.max(align - np.diag(np.diag(align))))
ver(
    "Sim B ($n=2000$)",
    r"$\hat\lambda_1,\dots,\hat\lambda_5$",
    r"true $\lambda_j$ (in SEs)",
    f"max $={fmt(zB.max(),2)}$ SE",
    zB.max() < 3,
)
ver(
    "Sim B ($n=2000$)",
    r"$|\hat W_5^\top W^\star|$",
    "$I_5$",
    f"min diag $={fmt(np.min(np.diag(align)),4)}$",
    np.min(np.diag(align)) > 0.99,
)

k, ratio, cum = my_choose_k(lam, trC, target=0.80)  # Step 6
true_share = eig_true[:5].sum() / eig_true.sum()
print(
    f"tr(C) = {trC:.3f} (true {eig_true.sum():.2f});  chosen k = {k};  "
    f"cum. ratio = {cum[k-1]:.4f} (true {true_share:.4f})"
)
M["simBtrC"], M["simBtrTrue"] = fmt(trC, 3), fmt(eig_true.sum(), 2)
M["simBk"], M["simBcum"], M["simBcumTrue"] = str(k), fmt(cum[k - 1], 4), fmt(true_share, 4)
M["simBtarget"] = f"{0.80:.2f}"
# assumption A6 on the simulated data: largest ratio lambda_{j+1} / lambda_j for j <= k
M["simBratioMax"] = fmt(np.max(lam_lib[1 : k + 1] / lam_lib[:k]), 3)

Wk = W[:, :k]
Z = my_project(Xtr, xbar, Wk)  # Step 7
mu_z, S_z = my_mle(Z)  # Step 8
off = np.max(np.abs(S_z - np.diag(np.diag(S_z))))
a_diag = np.max(np.abs(np.diag(S_z) - (nB - 1) / nB * lam[:k]))
report("mu_z vs 0 (D6)", mu_z, np.zeros(k))
report("Sigma_z vs (n-1)/n lam (D6)", S_z, np.diag((nB - 1) / nB * lam[:k]))
M["simBmuz"], M["simBoff"], M["simBdiag"] = sci(np.abs(mu_z).max()), sci(off), sci(a_diag)
ver(
    "Sim B ($n=2000$)",
    r"off-diag.\ of $\hat\Sigma$ (D6)",
    "0",
    f"max $={sci(off)}$",
    off < LIB_TOL,
)

P = Wk @ Wk.T
a_idem, _ = report("P^2 vs P (D7)", P @ P, P)
a_sym, _ = report("P^T vs P (D7)", P.T, P)
resid = Xc - Xc @ P
a_orth, _ = report("W_k^T r vs 0 (D7)", Wk.T @ resid.T, np.zeros((k, nB)))
M["simBidem"], M["simBsym"], M["simBorth"] = sci(a_idem), sci(a_sym), sci(a_orth)
ver(
    "Sim B ($n=2000$)",
    r"$P^2-P$, $P-P^\top$ (D7)",
    "0",
    f"max $={sci(max(a_idem, a_sym))}$",
    max(a_idem, a_sym) < 1e-10,
)

Lz = my_cholesky(S_z)  # Step 9
d2_tr = my_mahalanobis2(Z, mu_z, Lz)
d2_te = my_mahalanobis2(my_project(Xte, xbar, Wk), mu_z, Lz)  # Step 10
d2_an = my_mahalanobis2(my_project(Xan, xbar, Wk), mu_z, Lz)
for a in alphas:  # Steps 11-12
    tau = stats.chi2.ppf(1 - a, df=k)
    far, sens, prec = my_rates(d2_te, d2_an, tau)
    se = np.sqrt(a * (1 - a) / len(d2_te))
    tag = "one" if a == 0.01 else "five"
    M[f"simBfar{tag}"], M[f"simBsens{tag}"], M[f"simBprec{tag}"] = (
        fmt(far, 4),
        fmt(sens, 3),
        fmt(prec, 3),
    )
    M[f"simBthreeSE{tag}"] = fmt(3 * se, 4)
    M[f"simBhot{tag}"] = fmt(hotelling_far(tau, nB, k), 4)
    print(
        f"alpha={a}: test FAR={far:.4f} (pred {a}, Hotelling {hotelling_far(tau, nB, k):.4f},"
        f" 3SE={3*se:.4f}); sensitivity={sens:.3f}; precision={prec:.3f}"
    )
    ver(
        "Sim B (test)",
        f"FAR, $\\alpha={a}$",
        r"$\alpha\pm3$\,SE",
        f"${fmt(far,4)}$ vs ${a}\\pm{fmt(3*se,4)}$",
        abs(far - a) < 3 * se,
    )
auc_d2 = my_auc(d2_te, d2_an)
rec_te = my_reconstruction_error(Xte, xbar, Wk)
rec_an = my_reconstruction_error(Xan, xbar, Wk)
auc_rec = my_auc(rec_te, rec_an)
M["simBauc"], M["simBaucRec"] = fmt(auc_d2, 3), fmt(auc_rec, 3)
print(f"AUC d^2 = {auc_d2:.3f};  AUC reconstruction error = {auc_rec:.3f}")

# D8: d^2 does not depend on the basis of the PCA subspace (library vectors, flipped signs)
W_lib = V_lib[:, :k] * -1
Zl = my_project(Xtr, xbar, W_lib)
m_l, S_l = my_mle(Zl)
d2_libbasis = my_mahalanobis2(Zl, m_l, my_cholesky(S_l))
a_rot, _ = report("d^2 library basis vs mine (D8)", d2_libbasis, d2_tr)
M["simBrot"] = sci(a_rot)
ver(
    "Sim B ($n=2000$)",
    "$d^2$ in library basis (D8)",
    "$d^2$ in our basis",
    f"max $={sci(a_rot)}$",
    a_rot < LIB_TOL,
)

# figure: scree + ROC
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
j = np.arange(1, K + 1)
ax[0].plot(j, lam, "o-", ms=4, label=r"$\hat\lambda_j$ (power iteration)")
ax[0].plot(j, eig_true[:K], "k_", ms=12, mew=1.5, label=r"true $\lambda_j$")
ax[0].set_xlabel("component $j$")
ax[0].set_ylabel("eigenvalue")
ax[0].legend(frameon=False)
ax[0].set_title("Scree plot (Sim B)")
f1, t1, _ = my_roc(d2_te, d2_an)
f2, t2, _ = my_roc(rec_te, rec_an)
ax[1].plot(f1, t1, label=f"$d^2$ (AUC {auc_d2:.3f})")
ax[1].plot(f2, t2, label=f"reconstr. error (AUC {auc_rec:.3f})")
ax[1].plot([0, 1], [0, 1], "k:", lw=0.8)
ax[1].set_xlabel("false-alarm rate")
ax[1].set_ylabel("sensitivity")
ax[1].legend(frameon=False, loc="lower right", fontsize=7)
ax[1].set_title("ROC (Sim B test set)")
fig.tight_layout()
fig.savefig(f"{FIG}/simB_scree_roc.pdf")
plt.close(fig)

# error against n for Sim B
nsB, RB = np.array(SWEEP_NS), SWEEP_B["reps"]
err_lam, err_sub = [], []
P_true = T["W"] @ T["W"].T
for nn in nsB:
    e1 = e2 = 0.0
    for r in range(RB):
        Xr = simulate_images(
            n_train=nn, n_test=1, n_anom=1, seed=0, data_seed=SWEEP_B["seed0"] + r
        )[0]
        Cr = my_covariance(my_center(Xr)[1])
        lr, Wr, _ = my_power_eigs(Cr, 5, tol=1e-10)
        e1 += np.max(np.abs(lr - eig_true[:5]) / eig_true[:5])
        e2 += np.linalg.norm(Wr @ Wr.T - P_true)
    err_lam.append(e1 / RB)
    err_sub.append(e2 / RB)
err_lam, err_sub = np.array(err_lam), np.array(err_sub)
slope_lam = np.polyfit(np.log(nsB), np.log(err_lam), 1)[0]
slope_sub = np.polyfit(np.log(nsB), np.log(err_sub), 1)[0]
print(
    "Sim B n-sweep: rel eig err",
    err_lam.round(4),
    "slope",
    round(slope_lam, 3),
    "; subspace err",
    err_sub.round(4),
    "slope",
    round(slope_sub, 3),
)
M["simBslopeLam"], M["simBslopeSub"] = fmt(slope_lam, 3), fmt(slope_sub, 3)
rows = [f"{nn} & {a:.4f} & {b:.4f} \\\\" for nn, a, b in zip(nsB, err_lam, err_sub)]
open(f"{GEN}/simB_n_table.tex", "w").write("\n".join(rows) + "\n")
ver(
    "Sim B ($n=50\\ldots5000$)",
    r"slope of eigenvalue error vs $n$",
    r"$-1/2$",
    f"${fmt(slope_lam,3)}$",
    abs(slope_lam + 0.5) < 0.1,
)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].loglog(ns, err_mu, "o-", label=r"Sim A: $\|\hat\mu-\mu\|_2$")
ax[0].loglog(ns, err_S, "s-", label=r"Sim A: $\|\hat\Sigma-\Sigma\|_F/\|\Sigma\|_F$")
ax[0].loglog(nsB, err_lam, "^-", label=r"Sim B: max$_j|\hat\lambda_j-\lambda_j|/\lambda_j$")
ax[0].loglog(nsB, err_sub, "v-", label=r"Sim B: $\|\hat P-P\|_F$")
ax[0].loglog(ns, 2 * err_mu[0] * np.sqrt(ns[0] / ns), "k:", lw=1, label=r"slope $-1/2$")
ax[0].set_ylim(
    bottom=min(err_mu.min(), err_S.min(), err_lam.min(), err_sub.min()) / 7
)  # room for the legend under the data
ax[0].set_xlabel("$n$")
ax[0].set_ylabel("mean error")
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
ax[0].set_title("Error against the truth")
ax[1].semilogx(ns, far_n, "o-", label="observed (fresh data)")
ax[1].semilogx(ns, hot_n, "s--", label="Hotelling prediction (R1)")
ax[1].axhline(0.05, color="k", ls=":", lw=1, label=r"$\alpha=0.05$")
ax[1].set_xlabel("$n$ (training size)")
ax[1].set_ylabel("false-alarm rate")
ax[1].legend(frameon=False)
ax[1].set_title(r"Sim A: false alarms at $\alpha=0.05$")
fig.tight_layout()
fig.savefig(f"{FIG}/sim_error_vs_n.pdf")
plt.close(fig)

# --- Sim B stress tests ----------------------------------------------------------------
# (1) two equal true variances: PC4, PC5 not well defined, but d^2 unchanged (D8)
Xe, _, _, Te = simulate_images(lam=(9.0, 6.0, 4.0, 2.0, 2.0), seed=0)
xe, Xce = my_center(Xe)
Ce = my_covariance(Xce)
le, We, ite = my_power_eigs(Ce, 5)
alignE = np.abs(We.T @ Te["W"])
le_lib, Ve_lib = np.linalg.eigh(Ce)
Ve5 = Ve_lib[:, ::-1][:, :5]
th = 0.7
Rot = np.eye(5)
Rot[3:, 3:] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
d2e = []
for Wb in (We, Ve5, We @ Rot):
    Zb = my_project(Xe, xe, Wb)
    mb, Sb = my_mle(Zb)
    d2e.append(my_mahalanobis2(Zb, mb, my_cholesky(Sb)))
a_e1, _ = report("d^2 eigh basis vs mine", d2e[1], d2e[0])
a_e2, _ = report("d^2 rotated basis vs mine", d2e[2], d2e[0])
a_e = max(a_e1, a_e2)
print(
    f"equal-eigenvalue stress: lambda_hat = {le.round(3)}, iterations = {ite},"
    f"\n  |W^T W_true| rows 4-5 = {alignE[3:, 3:].round(3).tolist()}, d^2 agreement = {a_e:.2e}"
)
M["simEgap"] = fmt(le[3] - le[4], 3)
M["simEits"] = str(ite[3])
M["simEalign"] = f"{alignE[3,3]:.2f}, {alignE[3,4]:.2f}; {alignE[4,3]:.2f}, {alignE[4,4]:.2f}"
M["simEdtwo"] = sci(a_e)
ver(
    "Sim B stress (equal $\\lambda_4=\\lambda_5$)",
    "$d^2$ under rotation of PC4/PC5",
    "$d^2$ in our basis",
    f"max $={sci(a_e)}$",
    a_e < LIB_TOL,
)

# (2) rescaling one pixel by 1000 (why we do not rescale individual pixels)
Xs = Xtr.copy()
Xs[:, 0] *= 1000
ls_, Ws_, _ = my_power_eigs(my_covariance(my_center(Xs)[1]), 1)
print(f"scale stress: lambda_1 = {ls_[0]:.1f}, |w_1[pixel 0]| = {abs(Ws_[0,0]):.6f}")
M["simSlam"], M["simSload"] = fmt(ls_[0], 1), fmt(abs(Ws_[0, 0]), 6)

open(f"{GEN}/verif_sim.tex", "w").write("\n".join(VER) + "\n")
M.save()
n_fail = sum(r"\xmark" in r for r in VER)
print(f"\nAll simulation checks written ({len(VER)} verification rows, {n_fail} not passing).")
