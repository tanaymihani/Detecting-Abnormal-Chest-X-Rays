"""
Final report, Section 6: the numbers behind the five questions our team was assigned.

It uses the same data, the same cleaning and the same from-scratch functions as src/run_real.py, and
the same fixed choices: PCA and the normal model are fitted on the normal training scans only, k comes
from the 90% explained-variance rule, and the threshold is the chi-squared quantile.

  Q1  Why reduce the dimension first? The same Gaussian fitted to all 784 pixels, for comparison.
  Q2  How was k chosen, and how does it affect the AUC? The AUC on the validation split for every k,
      and the test AUC of the k the validation split would choose (no test labels used to choose).
  Q3  Mahalanobis distance or reconstruction error? Each score gets the threshold that flags 5% of
      the training normals; then which test scans each one flags, and how the two scores rank them.
  Q4  Sensitivity and specificity at our threshold, and at a screening threshold chosen on the
      validation split to catch 90% of its pneumonia scans (raw pixels and per-image normalised).
  Q5  A confounding check: how strongly d^2 follows the brightness of normal test scans.

Writes docs/generated/final_questions.tex (macros), docs/generated/final_k_val_table.tex and
figures/final_score_overlap.pdf, and checks that every number it shares with src/run_real.py is the
same. As in the other scripts, scipy is used only for the chi-squared and F quantiles.

Run from the repository root, after src/run_real.py:  python src/report_questions.py
"""

import os
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats  # chi-squared and F quantiles only

from methods import (
    my_flatten_scale,
    my_center,
    my_covariance,
    my_power_eigs,
    my_trace,
    my_choose_k,
    my_project,
    my_reconstruction_error,
    my_mle,
    my_cholesky,
    my_mahalanobis2,
    my_auc,
)
from load_data import load_pneumoniamnist, DATA_PATH
from utils import Macros, FIG, GEN, fmt, sci, hotelling_far
from config import (
    TARGET,
    KMAX,
    TOL,
    MAX_ITER,
    POWER_SEED,
    ALPHAS,
    K_LIST,  # all parameters,
    REF_FAR,
    SCREEN_SENS,
)  # shared with run_real.py

M = Macros("final_questions.tex")
plt.rcParams.update({"font.size": 8, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42})


def per_image_norm(A):
    """Standardise each image (row) to mean 0 and standard deviation 1, as in src/run_real.py.
    Input: A (m, p).  Output: (m, p)."""
    m, s = A.mean(axis=1, keepdims=True), A.std(axis=1, keepdims=True)
    return (A - m) / np.where(s > 0, s, 1)


def ranks(v):
    """Ranks 1..m of the entries of v (the scores are continuous, so ties practically never occur).
    Input: v (m,).  Output: (m,) floats."""
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1)
    return r


def spearman(a, b):
    """Spearman's rank correlation: the Pearson correlation of the two rank vectors.
    Input: a (m,), b (m,).  Output: a float in [-1, 1]."""
    ra, rb = ranks(a) - (len(a) + 1) / 2, ranks(b) - (len(b) + 1) / 2
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def pct(x):
    """0.367 -> '36.7\\%' for the report.  Input: x (float).  Output: str."""
    return f"{100 * x:.1f}\\%"


class Model:
    """PCA (power iteration) + multivariate normal on the k scores, fitted on the rows of Xtrain (n, p).
    Attributes: xbar (p,), W (p, KMAX), k (from the 90% rule), cum (KMAX,), and for the k in use mu (k,)
    and L (k, k)."""

    def __init__(self, Xtrain):
        """PCA by power iteration and the 90% rule on the rows of Xtrain (m, p), then the normal model on
        the first k scores."""
        self.xbar, Xc = my_center(Xtrain)
        C = my_covariance(Xc)
        self.lam, self.W, its = my_power_eigs(C, KMAX, tol=TOL, max_iter=MAX_ITER, seed=POWER_SEED)
        assert its.max() < MAX_ITER, "power iteration hit the iteration cap"
        self.k, _, self.cum = my_choose_k(self.lam, my_trace(C), TARGET)
        self.Xtrain = Xtrain
        self.use(self.k)

    def use(self, k):
        """Fit the normal model on the first k scores (Steps 7-9; eq. (4), (5)).  Input: k.  Output: self."""
        self.kk = k
        self.mu, S = my_mle(my_project(self.Xtrain, self.xbar, self.W[:, :k]))
        self.L = my_cholesky(S)
        return self

    def d2(self, A):
        """Squared Mahalanobis distance, eq. (6), of every row of A (m, p).  Output: (m,)."""
        return my_mahalanobis2(my_project(A, self.xbar, self.W[:, : self.kk]), self.mu, self.L)

    def recon(self, A):
        """Reconstruction error e(x), eq. (9), of every row of A (m, p) with the same k components.
        Output: (m,)."""
        return my_reconstruction_error(A, self.xbar, self.W[:, : self.kk])


def read_table(name):
    """Rows of a table that src/run_real.py wrote (docs/generated/<name>), as lists of strings."""
    with open(os.path.join(GEN, name)) as f:
        return [[c.strip() for c in line.rstrip(" \\\n").split("&")] for line in f if line.strip()]


def read_macros(name):
    """The \\def\\name{value} lines that src/run_real.py wrote (docs/generated/<name>), as a dict."""
    with open(os.path.join(GEN, name)) as f:
        return dict(re.findall(r"^\\def\\([A-Za-z]+)\{(.*)\}\s*$", f.read(), flags=re.M))


# =============================================================================
# Data: the same splits and cleaning as src/run_real.py
# =============================================================================
data = load_pneumoniamnist(DATA_PATH)
X = {s: my_flatten_scale(data[s][0]) for s in data}
y = {s: data[s][1] for s in data}
Xn_raw = X["train"][y["train"] == 0]
_, first = np.unique(Xn_raw, axis=0, return_index=True)
Xn = Xn_raw[np.sort(first)]  # normal training scans, duplicates dropped
Xva_n, Xva_p = X["val"][y["val"] == 0], X["val"][y["val"] == 1]
Xte_n, Xte_p = X["test"][y["test"] == 0], X["test"][y["test"] == 1]
Xho_n = np.vstack([Xva_n, Xte_n])  # all held-out normal scans
n, p = Xn.shape
M["qValNormalN"], M["qValPneuN"] = str(len(Xva_n)), str(len(Xva_p))
print(
    f"{n} normal training scans, p = {p}; validation {len(Xva_n)} normal + {len(Xva_p)} pneumonia;"
    f" test {len(Xte_n)} normal + {len(Xte_p)} pneumonia"
)

raw = Model(Xn)
k = raw.k
d = {
    "train": raw.d2(Xn),
    "val_n": raw.d2(Xva_n),
    "val_p": raw.d2(Xva_p),
    "test_n": raw.d2(Xte_n),
    "test_p": raw.d2(Xte_p),
}
d["held_n"] = np.r_[d["val_n"], d["test_n"]]
far_table = {row[0]: row for row in read_table("real_far_table.tex")}
R = read_macros("real_results.tex")
assert R["realK"] == str(k), (R["realK"], k)  # the same k as src/run_real.py
print(f"k = {k} (90% explained-variance rule)")

# =============================================================================
# Q1: why reduce the dimension first? The Gaussian on all 784 pixels.
# =============================================================================
mu_full, S_full = my_mle(Xn)
L_full = my_cholesky(S_full)  # succeeds, but Sigma_hat is ill-conditioned
eig = np.linalg.eigvalsh(S_full)  # a check only, as in src/run_real.py
tau_full = stats.chi2.ppf(0.95, p)
dfull = {
    s: my_mahalanobis2(A, mu_full, L_full)
    for s, A in (("train", Xn), ("held_n", Xho_n), ("test_n", Xte_n), ("test_p", Xte_p))
}
far_full_tr, far_full_ho = np.mean(dfull["train"] > tau_full), np.mean(dfull["held_n"] > tau_full)
sens_full = np.mean(dfull["test_p"] > tau_full)
auc_full = my_auc(dfull["test_n"], dfull["test_p"])
n_par_full, n_par_k = p + p * (p + 1) // 2, k + k * (k + 1) // 2
M["qOneParams"], M["qOneParamsK"] = f"{n_par_full:,}".replace(",", "{,}"), f"{n_par_k:,}".replace(
    ",", "{,}"
)
M["qOneDataValues"] = f"{n * p:,}".replace(",", "{,}")
M["qOneCond"], M["qOneLamMin"] = sci(eig[-1] / eig[0]), sci(eig[0], 2)
M["qOneTau"], M["qOneHot"] = fmt(tau_full, 1), fmt(hotelling_far(tau_full, n, p), 4)
M["qOneFarTrain"], M["qOneFarHeld"] = fmt(far_full_tr, 4), fmt(far_full_ho, 4)
M["qOneSens"], M["qOneAuc"] = fmt(sens_full, 3), fmt(auc_full, 3)
M["qOneFarTest"] = fmt(np.mean(dfull["test_n"] > tau_full), 4)  # test normals only
M["qOneMedHeld"], M["qOneMedTrain"] = sci(np.median(dfull["held_n"])), sci(
    np.median(dfull["train"])
)
print(
    f"Q1 all {p} pixels: {n_par_full} parameters from {n} scans; cond(Sigma_hat) = {eig[-1] / eig[0]:.2e};"
    f" tau = {tau_full:.1f}; in-sample FAR {far_full_tr:.4f}, held-out FAR {far_full_ho:.4f}"
    f" (Hotelling {hotelling_far(tau_full, n, p):.4f}); sensitivity {sens_full:.3f}; AUC {auc_full:.3f};"
    f" median d^2 train {np.median(dfull['train']):.0f}, held-out {np.median(dfull['held_n']):.3g}"
)

# =============================================================================
# Q2: choosing k. The validation split picks k without touching the test labels.
# =============================================================================
k_rows = {int(r[0]): r for r in read_table("real_k_table.tex")}
val_auc, test_auc, rows = {}, {}, []
for kk in sorted(set(K_LIST) | {k}):
    raw.use(kk)
    val_auc[kk] = my_auc(raw.d2(Xva_n), raw.d2(Xva_p))
    test_auc[kk] = my_auc(raw.d2(Xte_n), raw.d2(Xte_p))
    assert f"{test_auc[kk]:.3f}" == k_rows[kk][5], (
        kk,
        test_auc[kk],
        k_rows[kk],
    )  # same as run_real.py
    rows.append(f"{kk} & {raw.cum[kk - 1]:.3f} & {val_auc[kk]:.3f} & {test_auc[kk]:.3f} \\\\")
open(os.path.join(GEN, "final_k_val_table.tex"), "w").write("\n".join(rows) + "\n")
k_val = max(val_auc, key=val_auc.get)
k_test = max(test_auc, key=test_auc.get)
raw.use(k_val)  # the validation choice, at alpha = 0.05
tau_v = stats.chi2.ppf(0.95, k_val)
far_v, sens_v = np.mean(raw.d2(Xho_n) > tau_v), np.mean(raw.d2(Xte_p) > tau_v)
M["qTwoFarTestKval"] = fmt(np.mean(raw.d2(Xte_n) > tau_v), 4)  # test normals only
assert f"{far_v:.4f}" == k_rows[k_val][3] and f"{sens_v:.3f}" == k_rows[k_val][4], k_rows[k_val]
M["qTwoFarKval"], M["qTwoSensKval"] = fmt(far_v, 4), fmt(sens_v, 3)
raw.use(k)
M["qTwoKval"], M["qTwoValAucBest"], M["qTwoTestAucKval"] = (
    str(k_val),
    fmt(val_auc[k_val], 3),
    fmt(test_auc[k_val], 3),
)
M["qTwoValAucK"] = fmt(val_auc[k], 3)
M["qTwoKtest"] = str(k_test)
print(
    f"Q2 validation AUC by k: "
    + ", ".join(f"{kk}: {val_auc[kk]:.3f}" for kk in val_auc)
    + f"; validation picks k = {k_val} (val AUC {val_auc[k_val]:.3f}, test AUC {test_auc[k_val]:.3f});"
    f" k = {k}: val AUC {val_auc[k]:.3f}, test AUC {test_auc[k]:.3f}"
)

# =============================================================================
# Q3: two scores, each with the threshold that flags 5% of the training normals
# =============================================================================
e = {
    "train": raw.recon(Xn),
    "held_n": raw.recon(Xho_n),
    "test_n": raw.recon(Xte_n),
    "test_p": raw.recon(Xte_p),
}
t_d, t_e = np.quantile(d["train"], 1 - REF_FAR), np.quantile(e["train"], 1 - REF_FAR)
fd, fe = d["test_p"] > t_d, e["test_p"] > t_e
both, d_only, e_only = int(np.sum(fd & fe)), int(np.sum(fd & ~fe)), int(np.sum(~fd & fe))
neither = len(fd) - both - d_only - e_only
fdn, fen = d["test_n"] > t_d, e["test_n"] > t_e
rho_all = spearman(np.r_[d["test_n"], d["test_p"]], np.r_[e["test_n"], e["test_p"]])
rho_p, rho_n = spearman(d["test_p"], e["test_p"]), spearman(d["test_n"], e["test_n"])
auc_e = my_auc(e["test_n"], e["test_p"])
assert R["realAucRec"] == fmt(auc_e, 3) and R["realAuc"] == fmt(test_auc[k], 3), (
    R["realAucRec"],
    auc_e,
)
M["qThreeTd"], M["qThreeTe"] = fmt(t_d, 1), fmt(t_e, 2)
M["qThreeSensD"], M["qThreeSensE"] = fmt(np.mean(fd), 3), fmt(np.mean(fe), 3)
M["qThreeFarD"], M["qThreeFarE"] = fmt(np.mean(d["held_n"] > t_d), 4), fmt(
    np.mean(e["held_n"] > t_e), 4
)
M["qThreeBoth"], M["qThreeDonly"], M["qThreeEonly"], M["qThreeNeither"] = map(
    str, (both, d_only, e_only, neither)
)
M["qThreeBothN"], M["qThreeDonlyN"], M["qThreeEonlyN"] = map(
    str, (int(np.sum(fdn & fen)), int(np.sum(fdn & ~fen)), int(np.sum(~fdn & fen)))
)
M["qThreeJaccard"] = fmt(both / max(both + d_only + e_only, 1), 2)
M["qThreeFarTestD"], M["qThreeFarTestE"] = fmt(np.mean(fdn), 4), fmt(np.mean(fen), 4)
M["qThreeEither"] = str(both + d_only + e_only)
M["qThreeRhoAll"], M["qThreeRhoP"], M["qThreeRhoN"] = fmt(rho_all, 2), fmt(rho_p, 2), fmt(rho_n, 2)
M["qThreeAucE"] = fmt(auc_e, 3)
print(
    f"Q3 thresholds (5% of training normals): d^2 > {t_d:.1f}, e(x) > {t_e:.2f}; test pneumonia flagged by"
    f" d^2 {np.mean(fd):.3f}, by e(x) {np.mean(fe):.3f}; both {both}, d^2 only {d_only}, e(x) only {e_only},"
    f" neither {neither}; held-out FAR d^2 {np.mean(d['held_n'] > t_d):.4f}, e(x) {np.mean(e['held_n'] > t_e):.4f};"
    f" Spearman(d^2, e) all test {rho_all:.2f}, pneumonia {rho_p:.2f}, normal {rho_n:.2f}; AUC e(x) {auc_e:.3f}"
)

fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.loglog(d["test_n"], e["test_n"], "o", ms=2.5, alpha=0.6, label=f"test normal ({len(Xte_n)})")
ax.loglog(d["test_p"], e["test_p"], "^", ms=2.5, alpha=0.6, label=f"test pneumonia ({len(Xte_p)})")
ax.axvline(t_d, color="k", ls="--", lw=0.8, label=r"$d^2$ threshold")
ax.axhline(t_e, color="k", ls=":", lw=0.8, label=r"$e(x)$ threshold")
ax.set_xlabel(r"$d^2$, Mahalanobis distance in PCA space (log scale)")
ax.set_ylabel(r"reconstruction error $e(x)$ (log scale)")
ax.set_title(
    "Two anomaly scores on the test split (thresholds flag 5% of training normals)", fontsize=7
)
ax.legend(frameon=False, loc="upper left", fontsize=6.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "final_score_overlap.pdf"))
plt.close(fig)

# =============================================================================
# Q4: sensitivity and specificity, at our threshold and at a screening threshold
# =============================================================================
for a in ALPHAS:
    t = "one" if a == 0.01 else "five"
    tau = stats.chi2.ppf(1 - a, k)
    sens, spec_te, spec_ho = (
        np.mean(d["test_p"] > tau),
        np.mean(d["test_n"] <= tau),
        np.mean(d["held_n"] <= tau),
    )
    row = far_table[str(a)]
    assert (
        f"{sens:.3f}" == row[8]
        and f"{1 - spec_te:.4f}" == row[6]
        and f"{1 - spec_ho:.4f}" == row[7]
    ), row
    M[f"qFourSens{t}"], M[f"qFourSpecTest{t}"], M[f"qFourSpecHeld{t}"] = (
        fmt(sens, 3),
        fmt(spec_te, 3),
        fmt(spec_ho, 3),
    )
    print(
        f"Q4 alpha = {a}: tau = {tau:.2f}; sensitivity {sens:.3f}, specificity test {spec_te:.3f},"
        f" all held-out normals {spec_ho:.3f}"
    )

norm = Model(per_image_norm(Xn))
dn = {
    "val_n": norm.d2(per_image_norm(Xva_n)),
    "val_p": norm.d2(per_image_norm(Xva_p)),
    "test_n": norm.d2(per_image_norm(Xte_n)),
    "test_p": norm.d2(per_image_norm(Xte_p)),
}
M["qFourKnorm"] = str(norm.k)
assert R["realKnorm"] == str(norm.k) and R["realAucNorm"] == fmt(
    my_auc(dn["test_n"], dn["test_p"]), 3
)
tau_n = stats.chi2.ppf(0.95, norm.k)  # the normalised model at alpha = 0.05
far_n5, sens_n5 = np.mean(norm.d2(per_image_norm(Xho_n)) > tau_n), np.mean(dn["test_p"] > tau_n)
var_row = [r for r in read_table("real_variant_table.tex") if r[0].startswith("per-image")][0]
assert f"{far_n5:.4f}" == var_row[4] and f"{sens_n5:.3f}" == var_row[5], var_row
M["qFourNormFarfive"], M["qFourNormSensfive"] = fmt(far_n5, 4), fmt(sens_n5, 3)
M["qFourNormFarTestfive"] = fmt(np.mean(dn["test_n"] > tau_n), 4)  # test normals only
for name, dd, kk in (("Raw", d, k), ("Norm", dn, norm.k)):
    tau_s = np.quantile(dd["val_p"], 1 - SCREEN_SENS)  # catches 90% of the validation pneumonia
    sens_s, spec_s = np.mean(dd["test_p"] > tau_s), np.mean(dd["test_n"] <= tau_s)
    sens_v, spec_v = np.mean(dd["val_p"] > tau_s), np.mean(dd["val_n"] <= tau_s)
    M[f"qFourScreenTau{name}"], M[f"qFourScreenSens{name}"] = fmt(tau_s, 2), fmt(sens_s, 3)
    M[f"qFourScreenSpec{name}"], M[f"qFourScreenSpecVal{name}"] = fmt(spec_s, 3), fmt(spec_v, 3)
    M[f"qFourScreenSensVal{name}"] = fmt(sens_v, 3)
    M[f"qFourScreenFP{name}"] = str(int(np.sum(dd["test_n"] > tau_s)))
    M[f"qFourScreenFN{name}"] = str(int(np.sum(dd["test_p"] <= tau_s)))
    print(
        f"Q4 screening ({name}, k = {kk}): tau = {tau_s:.1f} catches {sens_v:.3f} of validation pneumonia"
        f" (validation specificity {spec_v:.3f}); test sensitivity {sens_s:.3f}, specificity {spec_s:.3f}"
    )

# =============================================================================
# Q5: does d^2 follow image brightness (exposure) rather than disease?
# =============================================================================
bright = Xte_n.mean(axis=1)
rho_b = spearman(d["test_n"], bright)
rho_b_norm = spearman(dn["test_n"], bright)
rho_pc1 = spearman(my_project(Xn, raw.xbar, raw.W[:, :1])[:, 0], Xn.mean(axis=1))
M["qFiveRhoBright"], M["qFiveRhoBrightNorm"], M["qFiveRhoPCOne"] = (
    fmt(rho_b, 2),
    fmt(rho_b_norm, 2),
    fmt(rho_pc1, 2),
)
M["qFiveFarVal"], M["qFiveFarTest"] = far_table["0.05"][5], far_table["0.05"][6]
print(
    f"Q5 Spearman(d^2, brightness) on test normals: raw {rho_b:.2f}, normalised {rho_b_norm:.2f};"
    f" Spearman(PC1 score, brightness) on training normals {rho_pc1:.2f}"
)

M.save()
