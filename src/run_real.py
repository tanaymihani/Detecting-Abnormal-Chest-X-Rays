"""
Iteration 3 - run the from-scratch pipeline on PneumoniaMNIST and verify it.

Protocol (fixed before looking at results):
  * fit PCA and the multivariate normal on the NORMAL images of the train split only;
  * k = smallest k whose cumulative explained variance >= TARGET (default 0.90),
    chosen from the training normals only (no labels of abnormal scans are used);
  * false-alarm rate measured on held-out normals (test split, and val+test pooled);
  * detection measured on test-split pneumonia images.

Writes docs/generated/real_results.tex (macros), docs/generated/real_*.tex (tables),
docs/generated/verif_real.tex (verification rows) and figures/real_*.pdf.

Run:  python src/run_real.py [--kmax 100] [--target 0.90] [--tol 1e-12] [--data path.npz]
"""

import argparse
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats  # quantiles + checks only

from methods import (
    my_flatten_scale,
    my_center,
    my_covariance,
    my_power_eigs,
    my_trace,
    my_choose_k,
    my_project,
    my_reconstruct,
    my_reconstruction_error,
    my_mle,
    my_cholesky,
    my_inverse,
    my_mahalanobis2,
    my_flag,
    my_rates,
    my_auc,
    my_roc,
    my_confusion_matrix,
    my_component_contributions,
)
from load_data import load_pneumoniamnist, DATA_PATH
from utils import report, sci, fmt, Macros, FIG, GEN, hotelling_far
from config import (
    TARGET,
    KMAX,
    TOL,
    MAX_ITER,
    POWER_SEED,
    ALPHAS,
    K_LIST,
    LIB_TOL,
)  # all parameters

ap = argparse.ArgumentParser()
ap.add_argument("--kmax", type=int, default=KMAX, help="eigenpairs computed by power iteration")
ap.add_argument("--target", type=float, default=TARGET, help="explained-variance target for k")
ap.add_argument("--data", default=DATA_PATH)
ap.add_argument("--max-iter", type=int, default=MAX_ITER, help="power-iteration cap per component")
ap.add_argument(
    "--tol", type=float, default=TOL, help="power-iteration stopping rule ||w_new - w|| < tol"
)
args = ap.parse_args()

M = Macros("real_results.tex")
VER = []
# print quality: 300 dpi for the image panels, TrueType fonts, sharp pixels
plt.rcParams.update(
    {
        "font.size": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "image.interpolation": "nearest",
    }
)
t0 = time.time()
M["realTol"] = sci(args.tol)


def ver(qty, ref, diff, ok):
    """Add one real-data row to the verification table (docs/generated/verif_real.tex)."""
    mark = r"\cmark" if ok else r"\xmark"
    VER.append(f"Real data & {qty} & {ref} & {diff} & {mark} " + r"\\")


def tag(a):
    """Macro-name suffix for a false-alarm level: 0.01 -> "one", 0.05 -> "five"."""
    return "one" if a == 0.01 else "five"


# =============================================================================
# 1. Load and clean
# =============================================================================
data = load_pneumoniamnist(args.data)
X = {s: my_flatten_scale(data[s][0]) for s in data}  # Step 1
y = {s: data[s][1] for s in data}
assert all(not np.isnan(X[s]).any() for s in X), "unexpected missing values"

Xn_raw = X["train"][y["train"] == 0]
_, first = np.unique(Xn_raw, axis=0, return_index=True)
first = np.sort(first)
Xn = Xn_raw[first]  # drop exact duplicates
M["realNtrainRaw"], M["realNtrain"] = str(len(Xn_raw)), str(len(Xn))
M["realDupRemoved"] = str(len(Xn_raw) - len(Xn))
Xte_n, Xte_p = X["test"][y["test"] == 0], X["test"][y["test"] == 1]
Xva_n, Xva_p = X["val"][y["val"] == 0], X["val"][y["val"] == 1]
Xho_n = np.vstack([Xva_n, Xte_n])  # all held-out normals
n, p = Xn.shape
print(
    f"training normals: {len(Xn_raw)} -> {n} after removing {len(Xn_raw) - n} duplicates; p = {p}"
)
print(
    f"test: {len(Xte_n)} normal, {len(Xte_p)} pneumonia; val: {len(Xva_n)} normal, {len(Xva_p)} pneumonia"
)
M["realTestNormalN"], M["realTestPneuN"] = str(len(Xte_n)), str(len(Xte_p))
M["realHeldNormalN"] = str(len(Xho_n))

# =============================================================================
# 2. PCA from scratch (Steps 2-6) and library checks
# =============================================================================
xbar, Xc = my_center(Xn)
C = my_covariance(Xc)
trC = my_trace(C)
kmax = min(args.kmax, p, n - 1)
t1 = time.time()
lam, W, its = my_power_eigs(C, kmax, tol=args.tol, max_iter=args.max_iter, seed=POWER_SEED)
assert its.max() < args.max_iter, "power iteration hit the iteration cap; raise --max-iter"
print(
    f"power iteration for {kmax} components: {time.time() - t1:.1f}s; "
    f"median iterations {int(np.median(its))}, max {its.max()}"
)
M["realKmax"], M["realItsMed"], M["realItsMax"] = (
    str(kmax),
    str(int(np.median(its))),
    str(its.max()),
)
M["realPowerSec"] = f"{time.time() - t1:.0f}"
M["realTrC"] = fmt(trC, 3)

lam_lib, V_lib = np.linalg.eigh(C)
lam_lib, V_lib = lam_lib[::-1], V_lib[:, ::-1]
s_svd = np.linalg.svd(Xc, compute_uv=False)
try:
    from sklearn.decomposition import PCA  # final comparison only

    # svd_solver="full": the exact LAPACK SVD. With the default ("auto") scikit-learn
    # switches to a randomized solver for data of this size, which is only approximate.
    sk = PCA(n_components=10, svd_solver="full").fit(Xn)
    a_sk, _ = report("eigenvalues 1..10 vs sklearn PCA", lam[:10], sk.explained_variance_)
    s2 = np.sign(np.sum(W[:, :10] * sk.components_.T, axis=0))
    a_sk2, _ = report("components 1..10 vs sklearn", W[:, :10] * s2, sk.components_.T)
    M["realSkDiff"] = sci(max(a_sk, a_sk2))
    M["realSkLamNorm"] = sci(np.linalg.norm(lam[:10] - sk.explained_variance_))
    M["realSkVecNorm"] = sci(np.linalg.norm(W[:, :10] * s2 - sk.components_.T))
    ver(
        r"PC1--PC10 and $\hat\lambda_1,\dots,\hat\lambda_{10}$",
        r"\texttt{sklearn PCA}",
        f"max $={sci(max(a_sk, a_sk2))}$",
        max(a_sk, a_sk2) < LIB_TOL,
    )
except ImportError:
    M["realSkDiff"] = M["realSkLamNorm"] = M["realSkVecNorm"] = "n/a"

# full-pixel covariance: conditioning (assumption A3, Iteration 3 Q5)
lam_pos = lam_lib[lam_lib > 0]
cond_full = lam_lib[0] / max(lam_lib[-1], np.finfo(float).tiny)
n_tiny = int(np.sum(lam_lib < 1e-10 * lam_lib[0]))
try:
    L_full = my_cholesky(my_mle(Xn)[1])
    chol_full = "succeeds"
    M["realCondL"] = sci(np.linalg.cond(L_full))  # cond(L) = sqrt(cond(Sigma_hat))
except ValueError as e:
    chol_full = "fails (" + str(e).replace("_", r"\_") + ")"
    M["realCondL"] = r"\infty"
print(
    f"full 784x784 covariance: lambda_max = {lam_lib[0]:.3e}, lambda_min = {lam_lib[-1]:.3e},"
    f" cond = {cond_full:.2e}; {n_tiny} eigenvalues below 1e-10 lambda_max; Cholesky {chol_full}"
)
M["realLamMax"], M["realLamMin"] = sci(lam_lib[0], 2), sci(lam_lib[-1], 2)
M["realCondFull"], M["realNtiny"], M["realCholFull"] = sci(cond_full), str(n_tiny), chol_full
M["realNtinyText"] = "no eigenvalue" if n_tiny == 0 else f"{n_tiny} eigenvalues"

# choose k (Step 6) -------------------------------------------------------------------
k, ratio, cum = my_choose_k(lam, trC, target=args.target)
if k is None:
    print(f"WARNING: {args.target:.0%} not reached with kmax = {kmax}; using k = kmax")
    k = kmax
M["realK"], M["realCumK"], M["realTarget"] = str(k), fmt(cum[k - 1], 4), f"{args.target:.2f}"
for j, word in ((1, "One"), (2, "Two"), (5, "Five"), (10, "Ten"), (20, "Twenty")):
    M["realCum" + word] = fmt(cum[j - 1], 3) if j <= kmax else "--"
print(f"k = {k} components explain {cum[k-1]:.4f} of tr(C) = {trC:.3f}")

# library checks on the k components the method uses (and, for information, all kmax)
_, r_all = report(f"eigenvalues 1..{kmax} vs eigh", lam, lam_lib[:kmax])
a_lam, r_lam = report(f"eigenvalues 1..{k} vs eigh", lam[:k], lam_lib[:k])
sgn = np.sign(np.sum(W * V_lib[:, :kmax], axis=0))
a_vec, _ = report("eigenvectors 1..10 vs eigh (signs)", (W * sgn)[:, :10], V_lib[:, :10])
a_vec_k, _ = report(f"eigenvectors 1..{k} vs eigh (signs)", (W * sgn)[:, :k], V_lib[:, :k])
report(f"subspace W_k W_k^T vs eigh (k={k})", W[:, :k] @ W[:, :k].T, V_lib[:, :k] @ V_lib[:, :k].T)
a_sub = np.linalg.norm(W[:, :k] @ W[:, :k].T - V_lib[:, :k] @ V_lib[:, :k].T)  # Frobenius norm
report(f"C w_j vs lambda_j w_j (j<={k})", C @ W[:, :k], W[:, :k] * lam[:k])
resid = np.max(np.linalg.norm(C @ W[:, :k] - W[:, :k] * lam[:k], axis=0)) / lam[0]
a_svd, _ = report(f"lambda 1..{k} vs sigma^2/(n-1)", lam[:k], s_svd[:k] ** 2 / (n - 1))
ratio_max = np.max(lam_lib[1 : k + 1] / lam_lib[:k])
j_worst = int(np.argmax(lam_lib[1 : k + 1] / lam_lib[:k])) + 1
print(
    f"subspace ||W W^T - V V^T||_F = {a_sub:.2e}; max residual ||Cw - lw||/l1 = {resid:.2e};"
    f" max ratio lambda_(j+1)/lambda_j (j<=k) = {ratio_max:.4f} at j = {j_worst}"
)
M["realLamDiff"], M["realLamRel"], M["realLamRelAll"] = sci(a_lam), sci(r_lam), sci(r_all)
M["realVecDiff"], M["realSvdDiff"], M["realSubDiff"] = sci(a_vec), sci(a_svd), sci(a_sub)
M["realVecDiffK"] = sci(a_vec_k)
M["realResid"], M["realRatioMax"], M["realRatioMaxJ"] = sci(resid), fmt(ratio_max, 4), str(j_worst)
# operation counts of Steps 4 and 5 (one operation = one multiply-add)
ops4 = n * p * p
ops5 = sum(int(its[j]) * (p * p + 2 * p * j) + 2 * p * p for j in range(kmax))
M["realItsSum"], M["realOpsFour"], M["realOpsFive"] = str(int(its.sum())), sci(ops4), sci(ops5)
# how many neighbouring eigenvalues are closer than one sampling SE (lambda_j sqrt(2/n))?
se_rel = np.sqrt(2 / n)
ratios_k = lam_lib[1 : k + 1] / lam_lib[:k]
M["realEigSE"] = fmt(se_rel, 3)
M["realNclose"] = str(int(np.sum(ratios_k > 1 - se_rel)))
M["realRatioKk"] = fmt(lam_lib[k] / lam_lib[k - 1], 4)
ver(
    rf"$\hat\lambda_1,\dots,\hat\lambda_{{{k}}}$",
    r"\texttt{np.linalg.eigh}",
    f"rel $={sci(r_lam)}$",
    r_lam < LIB_TOL,
)
ver(
    rf"$\hat w_1,\dots,\hat w_{{{k}}}$ (signs aligned)",
    r"\texttt{np.linalg.eigh}",
    f"max $={sci(a_vec_k)}$",
    a_vec_k < LIB_TOL,
)
ver(
    rf"subspace $\hat W_{{{k}}}\hat W_{{{k}}}^\top$",
    r"\texttt{np.linalg.eigh}",
    rf"$\|\cdot\|_F={sci(a_sub)}$",
    a_sub < LIB_TOL,
)
ver(
    r"$\hat\lambda_j$ vs $s_j^2/(n-1)$",
    r"\texttt{np.linalg.svd}",
    f"max $={sci(a_svd)}$",
    a_svd < LIB_TOL,
)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
jj = np.arange(1, kmax + 1)
ax[0].semilogy(jj, lam, ".-", ms=3)
ax[0].axvline(k, color="#d62728", ls="--", lw=1)
ax[0].set_xlabel("component $j$")
ax[0].set_ylabel(r"$\hat\lambda_j$ (log scale)")
ax[0].set_title("Scree plot")
ax[1].plot(jj, cum, ".-", ms=3)
ax[1].axhline(args.target, color="k", ls=":", lw=1)
ax[1].axvline(k, color="#d62728", ls="--", lw=1, label=f"k = {k}")
ax[1].set_xlabel("$k$")
ax[1].set_ylabel("cumulative explained variance")
ax[1].legend(frameon=False)
ax[1].set_title("Explained-variance ratio")
fig.tight_layout()
fig.savefig(f"{FIG}/real_scree.pdf")
plt.close(fig)

fig, ax = plt.subplots(1, 9, figsize=(7.2, 1.2))
ax[0].imshow(xbar.reshape(28, 28), cmap="gray")
ax[0].set_title("mean", fontsize=7)
for j in range(8):
    lim = np.abs(W[:, j]).max()
    ax[j + 1].imshow(W[:, j].reshape(28, 28), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[j + 1].set_title(f"PC{j+1}", fontsize=7)
for a in ax:
    a.axis("off")
fig.tight_layout()
fig.savefig(f"{FIG}/real_eigenimages.pdf")
plt.close(fig)


# =============================================================================
# 3. Multivariate normal on the scores (Steps 7-10) and checks
# =============================================================================
def fit(Wk):
    """Fit the normal model on the training scores for the directions Wk (p, k): final report eq. (4)
    and (5), then the Cholesky factor.  Output: Z (n, k), mu_hat (k,), Sigma_hat (k, k), L (k, k).
    """
    Z = my_project(Xn, xbar, Wk)
    mu, S = my_mle(Z)
    return Z, mu, S, my_cholesky(S)


def score(Xs, Wk, mu, L):
    """Squared Mahalanobis distance (final report eq. (6)) of every row of Xs (m, p) under the model
    (Wk, mu, L).  Output: (m,)."""
    return my_mahalanobis2(my_project(Xs, xbar, Wk), mu, L)


Wk = W[:, :k]
Z, mu_z, S_z, Lz = fit(Wk)
off = np.max(np.abs(S_z - np.diag(np.diag(S_z)))) / np.max(np.diag(S_z))  # relative
a_diag = np.max(np.abs(np.diag(S_z) - (n - 1) / n * lam[:k]))
cond_k = (
    np.diag(S_z).max() / np.diag(S_z).min()
)  # Sigma_z is diagonal (D6), so this is lambda_1 / lambda_k
report("Sigma_z vs (n-1)/n lam (D6)", S_z, np.diag((n - 1) / n * lam[:k]))
report("cond(Sigma_z) vs numpy cond", cond_k, np.linalg.cond(S_z))
print(f"D6: max off-diag Sigma_z / sigma_1^2 = {off:.2e}; cond(Sigma_z) = {cond_k:.1f}")
M["realOff"], M["realDiagDiff"], M["realCondK"] = sci(off), sci(a_diag), fmt(cond_k, 1)
ver(
    r"off-diag.\ of $\hat\Sigma$ / $\hat\sigma_1^2$ (D6)", "0", f"max $={sci(off)}$", off < LIB_TOL
)

a_L, _ = report("Cholesky vs numpy", Lz, np.linalg.cholesky(S_z))
a_inv, r_inv = report("Gauss-Jordan inverse vs numpy", my_inverse(S_z), np.linalg.inv(S_z))
d2 = {"train": my_mahalanobis2(Z, mu_z, Lz)}
d2["test_n"], d2["test_p"] = score(Xte_n, Wk, mu_z, Lz), score(Xte_p, Wk, mu_z, Lz)
d2["val_n"], d2["val_p"] = score(Xva_n, Wk, mu_z, Lz), score(Xva_p, Wk, mu_z, Lz)
d2["held_n"] = np.r_[d2["val_n"], d2["test_n"]]
Zt = my_project(X["test"], xbar, Wk) - mu_z
d2_lib = np.sum(Zt @ np.linalg.inv(S_z) * Zt, axis=1)
a_d2, r_d2 = report(
    "d^2 (test) vs numpy.inv",
    np.r_[d2["test_n"], d2["test_p"]],
    np.r_[d2_lib[y["test"] == 0], d2_lib[y["test"] == 1]],
)
M["realLdiff"], M["realInvRel"], M["realDtwoRel"] = sci(a_L), sci(r_inv), sci(r_d2)
ver("$L$ (Cholesky)", r"\texttt{np.linalg.cholesky}", f"max $={sci(a_L)}$", a_L < LIB_TOL)
ver(r"$\hat\Sigma^{-1}$", r"\texttt{np.linalg.inv}", f"rel $={sci(r_inv)}$", r_inv < LIB_TOL)
ver("$d^2$ (test set)", r"\texttt{inv}-based $d^2$", f"rel $={sci(r_d2)}$", r_d2 < LIB_TOL)
M["realMeanDtwoTrain"] = fmt(d2["train"].mean(), 6)
M["realMeanErr"] = sci(abs(d2["train"].mean() - k))

# =============================================================================
# 4. Thresholds: predicted vs observed false alarms, detection (Steps 11-12)
# =============================================================================
rows = []
for a in ALPHAS:
    tau = stats.chi2.ppf(1 - a, df=k)
    far_te, sens, prec = my_rates(d2["test_n"], d2["test_p"], tau)
    far_ho = np.mean(d2["held_n"] > tau)
    far_va = np.mean(d2["val_n"] > tau)
    far_tr = np.mean(d2["train"] > tau)
    hot = hotelling_far(tau, n, k)
    se_te, se_ho = np.sqrt(a * (1 - a) / len(d2["test_n"])), np.sqrt(
        a * (1 - a) / len(d2["held_n"])
    )
    yt = np.r_[np.zeros(len(d2["test_n"])), np.ones(len(d2["test_p"]))]
    cm = my_confusion_matrix(yt, my_flag(np.r_[d2["test_n"], d2["test_p"]], tau))
    assert cm[0, 1] == round(far_te * len(d2["test_n"])) and cm[1, 1] == round(
        sens * len(d2["test_p"])
    )
    t = tag(a)
    M[f"realTau{t}"], M[f"realHot{t}"] = fmt(tau, 2), fmt(hot, 4)
    M[f"realFarTrain{t}"], M[f"realFarTest{t}"], M[f"realFarHeld{t}"] = (
        fmt(far_tr, 4),
        fmt(far_te, 4),
        fmt(far_ho, 4),
    )
    M[f"realFarVal{t}"] = fmt(far_va, 4)
    M[f"realFarRatio{t}"] = f"{far_tr / a:.0f}"  # in-sample false alarms as a multiple of alpha
    M[f"realThreeSEtest{t}"], M[f"realThreeSEheld{t}"] = fmt(3 * se_te, 4), fmt(3 * se_ho, 4)
    M[f"realSens{t}"], M[f"realPrec{t}"] = fmt(sens, 3), fmt(prec, 3)
    M[f"realTN{t}"], M[f"realFP{t}"], M[f"realFN{t}"], M[f"realTP{t}"] = map(str, cm.ravel())
    print(
        f"alpha={a}: tau={tau:.2f}; FAR train={far_tr:.4f}, val={far_va:.4f}, test={far_te:.4f}, held-out={far_ho:.4f} "
        f"(pred {a}, Hotelling {hot:.4f}, 3SE test {3*se_te:.4f}); sens={sens:.3f}; prec={prec:.3f}; CM={cm.tolist()}"
    )
    ver(
        f"FAR held-out normals, $\\alpha={a}$",
        r"$\alpha\pm3$\,SE",
        f"${fmt(far_ho,4)}$ vs ${a}\\pm{fmt(3*se_ho,4)}$",
        abs(far_ho - a) < 3 * se_ho,
    )
    rows.append(
        f"{a} & {tau:.2f} & {a:.3f} & {hot:.4f} & {far_tr:.4f} & {far_va:.4f} & {far_te:.4f} & {far_ho:.4f} & "
        f"{sens:.3f} & {prec:.3f} \\\\"
    )
open(f"{GEN}/real_far_table.tex", "w").write("\n".join(rows) + "\n")

auc = my_auc(d2["test_n"], d2["test_p"])
rec_n = my_reconstruction_error(Xte_n, xbar, Wk)
rec_p = my_reconstruction_error(Xte_p, xbar, Wk)
auc_rec = my_auc(rec_n, rec_p)
M["realAuc"], M["realAucRec"] = fmt(auc, 3), fmt(auc_rec, 3)
print(f"AUC (test): d^2 = {auc:.3f}; reconstruction error = {auc_rec:.3f}")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
f1, t1_, _ = my_roc(d2["test_n"], d2["test_p"])
f2, t2_, _ = my_roc(rec_n, rec_p)
ax[0].plot(f1, t1_, label=f"$d^2$ (AUC {auc:.3f})")
ax[0].plot(f2, t2_, label=f"reconstr. error (AUC {auc_rec:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
for a in ALPHAS:
    fa, se_, _ = my_rates(d2["test_n"], d2["test_p"], stats.chi2.ppf(1 - a, k))
    ax[0].plot(fa, se_, "o", ms=4, color="k")
    ax[0].annotate(rf"$\alpha$={a}", (fa, se_), xytext=(4, -10), textcoords="offset points")
ax[0].set_xlabel("false-alarm rate")
ax[0].set_ylabel("sensitivity")
ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title("ROC on the test split")
bins = np.linspace(0, np.percentile(np.r_[d2["test_n"], d2["test_p"]], 99), 50)
ax[1].hist(d2["test_n"], bins, density=True, alpha=0.6, label="test normal")
ax[1].hist(d2["test_p"], bins, density=True, alpha=0.6, label="test pneumonia")
g = np.linspace(0.01, bins[-1], 300)
ax[1].plot(g, stats.chi2.pdf(g, k), "k-", lw=1, label=rf"$\chi^2_{{{k}}}$")
ax[1].axvline(stats.chi2.ppf(0.95, k), color="#d62728", ls="--", lw=1, label=r"$\tau_{0.05}$")
ax[1].set_xlabel("$d^2$")
ax[1].set_ylabel("density")
ax[1].legend(frameon=False)
ax[1].set_title("Anomaly scores")
fig.tight_layout()
fig.savefig(f"{FIG}/real_roc_scores.pdf")
plt.close(fig)

# =============================================================================
# 5. Assumption checks
# =============================================================================
ks_tr = stats.kstest(d2["train"], "chi2", args=(k,)).pvalue
ks_ho = stats.kstest(d2["held_n"], "chi2", args=(k,)).pvalue
ks_2 = stats.ks_2samp(d2["train"], d2["held_n"]).pvalue
ks_2val = stats.ks_2samp(d2["train"], d2["val_n"]).pvalue  # same source as the training split
ks_2test = stats.ks_2samp(d2["train"], d2["test_n"]).pvalue
print(
    f"two-sample KS of training d^2 against: val normals p = {ks_2val:.3g}, test normals p = {ks_2test:.3g}"
)
M["realKsTwoVal"], M["realKsTwoTest"] = sci(ks_2val, 1), sci(ks_2test, 1)
M["realMedTrain"], M["realMedVal"], M["realMedTest"] = (
    fmt(np.median(d2[s]), 1) for s in ("train", "val_n", "test_n")
)
sk_ = stats.skew(Z, axis=0)
ku_ = stats.kurtosis(Z, axis=0)
nt_p = stats.normaltest(Z, axis=0).pvalue
n_rej = int(np.sum(nt_p < 0.01))
worst = np.argsort(nt_p)[:3] + 1
print(
    f"KS d^2 vs chi2_k: train p = {ks_tr:.2e}, held-out p = {ks_ho:.2e}; train vs held-out p = {ks_2:.3f}"
)
print(
    f"normality of the {k} scores: {n_rej} rejected at 1%; |skew| max {np.abs(sk_).max():.2f}, "
    f"excess kurtosis max {ku_.max():.2f}; worst components {worst.tolist()}"
)
M["realKsTrain"], M["realKsHeld"], M["realKsTwo"] = sci(ks_tr, 1), sci(ks_ho, 1), sci(ks_2, 1)
M["realNormRej"], M["realSkewMax"], M["realKurtMax"] = (
    str(n_rej),
    fmt(np.abs(sk_).max(), 2),
    fmt(ku_.max(), 2),
)
M["realWorstPCs"] = ", ".join(map(str, worst))
M["realQnine"] = fmt(np.quantile(d2["train"], 0.99), 2)
nz = lambda v: 0.0 if abs(v) < 0.005 else v  # print +0.00 instead of -0.00
rows = [
    f"PC{j+1} & ${lam[j]:.4f}$ & ${nz(sk_[j]):+.2f}$ & ${nz(ku_[j]):+.2f}$ & ${sci(nt_p[j])}$ \\\\"
    for j in range(min(k, 10))
]
open(f"{GEN}/real_normality_table.tex", "w").write("\n".join(rows) + "\n")

fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.9))
for a_, d_, lab in ((ax[0], d2["train"], "train"), (ax[0], d2["held_n"], "held-out normal")):
    pr = (np.arange(1, len(d_) + 1) - 0.5) / len(d_)
    a_.plot(stats.chi2.ppf(pr, k), np.sort(d_), ".", ms=1.5, label=lab)
mx = stats.chi2.ppf(0.999, k)
lo = stats.chi2.ppf(0.0005, k)
ax[0].plot([lo, mx], [lo, mx], "k--", lw=0.8)
ax[0].set_title(rf"$d^2$ vs $\chi^2_{{{k}}}$ (log axes)", fontsize=7)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
from matplotlib.ticker import NullFormatter, ScalarFormatter

ax[0].set_xticks([20, 40, 80])
ax[0].xaxis.set_major_formatter(ScalarFormatter())
ax[0].xaxis.set_minor_formatter(NullFormatter())
ax[0].set_xlabel(rf"$\chi^2_{{{k}}}$ quantile", fontsize=6)
ax[0].set_ylabel("sorted $d^2$", fontsize=6)
ax[0].legend(frameon=False, fontsize=5)
for j in range(4):
    zj = np.sort((Z[:, j] - Z[:, j].mean()) / Z[:, j].std())
    pr = (np.arange(1, n + 1) - 0.5) / n
    ax[j + 1].plot(stats.norm.ppf(pr), zj, ".", ms=1.5)
    ax[j + 1].plot([-4, 4], [-4, 4], "k--", lw=0.8)
    ax[j + 1].set_title(f"PC{j+1} scores", fontsize=7)
    ax[j + 1].set_xlabel("normal quantile", fontsize=6)
ax[1].set_ylabel("standardised score", fontsize=6)
for a_ in ax:
    a_.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig(f"{FIG}/real_qq.pdf")
plt.close(fig)

# Iteration 3 Q4 asks for the normality of EACH feature: QQ plot of every one of the k scores.
# Panels whose D'Agostino test rejects at 1% are drawn in red AND marked with * in the title.
ncol = 10
nrow = int(np.ceil(k / ncol))
qn = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
fig, ax = plt.subplots(nrow, ncol, figsize=(7.2, 0.8 * nrow + 0.1), squeeze=False)
for j in range(nrow * ncol):
    a_ = ax[j // ncol, j % ncol]
    if j >= k:
        a_.axis("off")
        continue
    zj = np.sort((Z[:, j] - Z[:, j].mean()) / Z[:, j].std())
    bad = nt_p[j] < 0.01
    a_.plot(qn, zj, ".", ms=0.8, color="#d62728" if bad else "#3182bd")
    a_.plot([qn[0], qn[-1]], [qn[0], qn[-1]], "k--", lw=0.5)
    a_.set_xticks([])
    a_.set_yticks([])
    a_.set_title(f"PC{j+1}" + ("*" if bad else ""), fontsize=6, pad=1)
fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
fig.savefig(f"{FIG}/real_qq_all.pdf")
plt.close(fig)
M["realRejList"] = ", ".join(str(j + 1) for j in range(k) if nt_p[j] < 0.01) or "none"
M["realPassList"] = ", ".join(str(j + 1) for j in range(k) if nt_p[j] >= 0.01) or "none"
M["realChiMed"] = fmt(stats.chi2.median(k), 1)


# =============================================================================
# 6. Variant: per-image intensity normalisation (analogue of the log transform)
# =============================================================================
def per_image_norm(A):
    """Standardise each image (row of A, shape (m, p)) to mean 0 and standard deviation 1, the
    per-image transform of Section 5 of the final report.  Output: (m, p)."""
    m = A.mean(axis=1, keepdims=True)
    s = A.std(axis=1, keepdims=True)
    return (A - m) / np.where(s > 0, s, 1)


Xn2 = per_image_norm(Xn)
xb2, Xc2 = my_center(Xn2)
C2 = my_covariance(Xc2)
l2, W2, its2 = my_power_eigs(C2, kmax, tol=args.tol, max_iter=args.max_iter, seed=POWER_SEED)
assert its2.max() < args.max_iter, "power iteration (variant) hit the iteration cap"
k2 = my_choose_k(l2, my_trace(C2), args.target)[0] or kmax
Z2 = my_project(Xn2, xb2, W2[:, :k2])
m2, S2 = my_mle(Z2)
L2 = my_cholesky(S2)
sc2 = lambda A: my_mahalanobis2(my_project(per_image_norm(A), xb2, W2[:, :k2]), m2, L2)
d2n2, d2p2 = sc2(Xte_n), sc2(Xte_p)
d2h2 = sc2(Xho_n)
# does the normalisation make the scores more normal? (Iteration 3 Q4)
d2tr2 = my_mahalanobis2(Z2, m2, L2)
nt2 = stats.normaltest(Z2, axis=0).pvalue
n_rej2 = int(np.sum(nt2 < 0.01))
M["realNormRejNorm"] = str(n_rej2)
M["realSkewMaxNorm"] = fmt(np.abs(stats.skew(Z2, axis=0)).max(), 2)
M["realKurtMaxNorm"] = fmt(stats.kurtosis(Z2, axis=0).max(), 2)
M["realKsTrainNorm"] = sci(stats.kstest(d2tr2, "chi2", args=(k2,)).pvalue, 1)
M["realKsHeldNorm"] = sci(stats.kstest(d2h2, "chi2", args=(k2,)).pvalue, 1)
M["realQnineNorm"], M["realTauoneNorm"] = fmt(np.quantile(d2tr2, 0.99), 2), fmt(
    stats.chi2.ppf(0.99, k2), 2
)
print(f"variant normality: {n_rej2} of {k2} scores rejected at 1% (raw pixels: {n_rej} of {k})")
rows = []
for name, dn, dp, dh, kk in (
    ("raw pixels", d2["test_n"], d2["test_p"], d2["held_n"], k),
    ("per-image normalised", d2n2, d2p2, d2h2, k2),
):
    cells = [name, str(kk)]
    for a in ALPHAS:
        tau = stats.chi2.ppf(1 - a, kk)
        _, s_, _ = my_rates(dn, dp, tau)
        cells += [f"{np.mean(dh > tau):.4f}", f"{s_:.3f}"]
    cells.append(f"{my_auc(dn, dp):.3f}")
    rows.append(" & ".join(cells) + r" \\")
open(f"{GEN}/real_variant_table.tex", "w").write("\n".join(rows) + "\n")
M["realKnorm"], M["realAucNorm"] = str(k2), fmt(my_auc(d2n2, d2p2), 3)
print("variant table:\n" + "\n".join(rows))

# =============================================================================
# 7. Sensitivity to k
# =============================================================================
klist = sorted({kk for kk in (*K_LIST, k) if kk <= kmax})
rows, far_k, hot_k, sens_k, auc_k = [], [], [], [], []
for kk in klist:
    _, mk, Sk, Lk = fit(W[:, :kk])
    dn, dp = score(Xho_n, W[:, :kk], mk, Lk), score(Xte_p, W[:, :kk], mk, Lk)
    dtn = score(Xte_n, W[:, :kk], mk, Lk)
    tau = stats.chi2.ppf(0.95, kk)
    far_k.append(np.mean(dn > tau))
    hot_k.append(hotelling_far(tau, n, kk))
    sens_k.append(np.mean(dp > tau))
    auc_k.append(my_auc(dtn, dp))
    rows.append(
        f"{kk} & {cum[kk-1]:.3f} & {hot_k[-1]:.4f} & {far_k[-1]:.4f} & {sens_k[-1]:.3f} & {auc_k[-1]:.3f} \\\\"
    )
open(f"{GEN}/real_k_table.tex", "w").write("\n".join(rows) + "\n")
best = klist[int(np.argmax(auc_k))]
M["realBestKauc"], M["realBestAuc"] = str(best), fmt(max(auc_k), 3)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax[0].plot(klist, far_k, "o-", label="observed (held-out normals)")
ax[0].plot(klist, hot_k, "s--", label="Hotelling prediction")
ax[0].axhline(0.05, color="k", ls=":", lw=1, label=r"$\alpha = 0.05$")
ax[0].set_xlabel("$k$")
ax[0].set_ylabel("false-alarm rate")
ax[0].legend(frameon=False)
ax[0].set_title(r"False alarms at $\alpha=0.05$")
ax[1].plot(klist, sens_k, "o-", label=r"sensitivity ($\alpha=0.05$)")
ax[1].plot(klist, auc_k, "s-", label="AUC")
ax[1].axhline(0.5, color="k", ls=":", lw=1, label="AUC = 0.5 (guessing)")
ax[1].set_xlabel("$k$")
ax[1].set_ylabel("sensitivity or AUC")
ax[1].legend(frameon=False)
ax[1].set_title("Detection against $k$")
fig.tight_layout()
fig.savefig(f"{FIG}/real_k_sensitivity.pdf")
plt.close(fig)

# =============================================================================
# 8. Explainability: reconstructions and per-component contributions (D6)
# =============================================================================
sig2 = np.diag(S_z)
top = np.argsort(d2["test_p"])[::-1][:3]
fig, ax = plt.subplots(3, 4, figsize=(7.2, 5.0), gridspec_kw={"width_ratios": [1, 1, 1, 2.2]})
for r, i in enumerate(top):
    x = Xte_p[i]
    z = my_project(x[None, :], xbar, Wk)
    xh = my_reconstruct(z, xbar, Wk)[0]
    contrib = my_component_contributions(z, mu_z, sig2)[0]
    ax[r, 0].imshow(x.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    ax[r, 0].set_title(f"$d^2$={d2['test_p'][i]:.0f}", fontsize=7)
    ax[r, 1].imshow(xh.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    ax[r, 1].set_title(f"reconstr. k={k}", fontsize=7)
    res = x - xh
    lim = np.abs(res).max()
    ax[r, 2].imshow(res.reshape(28, 28), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[r, 2].set_title("residual", fontsize=7)
    for c in range(3):
        ax[r, c].axis("off")
    ax[r, 3].bar(np.arange(1, k + 1), contrib, color="#3182bd")
    ax[r, 3].set_title(r"contribution $(z_j-\hat\mu_j)^2/\hat\sigma_j^2$ by component", fontsize=7)
    ax[r, 3].tick_params(labelsize=6)
    ax[r, 3].set_ylabel("contribution", fontsize=6)
ax[2, 3].set_xlabel("component $j$", fontsize=6)
fig.tight_layout()
fig.savefig(f"{FIG}/real_explain.pdf")
plt.close(fig)
cont_all = my_component_contributions(my_project(Xte_p, xbar, Wk), mu_z, sig2)
share = cont_all.mean(axis=0) / cont_all.mean(axis=0).sum()
topc = np.argsort(share)[::-1][:3]
M["realTopContrib"] = ", ".join(f"PC{j+1} ({share[j]:.0%})".replace("%", r"\%") for j in topc)
low = [
    my_component_contributions(my_project(Xte_p[i][None, :], xbar, Wk), mu_z, sig2)[0] for i in top
]
low_share = [c[:3].sum() / c.sum() for c in low]
M["realExplainLowShare"] = (
    ", ".join(f"{v:.1%}".replace("%", r"\%") for v in low_share[:-1])
    + " and "
    + f"{low_share[-1]:.1%}".replace("%", r"\%")
)
M["realPneuShare"] = fmt(len(Xte_p) / (len(Xte_p) + len(Xte_n)), 3)

# Iteration 3 PCA Q4: rescale one pixel by 1000.  With D = diag(1, .., 1000, .., 1) the new
# covariance is C' = D C D: entry (a, a) is multiplied by 10^6, the rest of row/column a by 10^3.
cpix = 14 * 28 + 14
Xs = Xn.copy()
Xs[:, cpix] *= 1000
Cs = my_covariance(my_center(Xs)[1])
Dg = np.ones(p)
Dg[cpix] = 1000.0
a_sc, _ = report("C after scaling vs D C D", Cs, Dg[:, None] * C * Dg[None, :])
M["realScaleCheck"] = sci(a_sc / np.abs(Cs).max())
M["realCaaBefore"], M["realCaaAfter"] = sci(C[cpix, cpix], 2), sci(Cs[cpix, cpix], 2)
ls_, Ws_, _ = my_power_eigs(Cs, 1, tol=args.tol, max_iter=args.max_iter, seed=POWER_SEED)
M["realScaleLam"], M["realScaleLoad"] = sci(ls_[0], 2), fmt(abs(Ws_[cpix, 0]), 5)
M["realLamOne"] = fmt(lam[0], 3)
M["realLoadBefore"] = fmt(abs(W[cpix, 0]), 4)

# =============================================================================
open(f"{GEN}/verif_real.tex", "w").write("\n".join(VER) + "\n")
M["realNfail"] = str(sum(r"\xmark" in r for r in VER))
M["realRuntime"] = f"{time.time() - t0:.0f}"
M.save()
n_fail = sum(r"\xmark" in r for r in VER)
print(f"{len(VER)} verification rows, {n_fail} not passing")
print(f"done in {time.time() - t0:.0f}s")
