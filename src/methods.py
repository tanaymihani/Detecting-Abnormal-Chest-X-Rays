"""
From-scratch implementation of the method (NumPy only).

Every function below implements ONE numbered step of the algorithm in the
Iteration 2 report (docs/iteration2_report.pdf, Section "Algorithm as Math") and
uses the same symbols. The equation each function computes is in the comment
above it, and its docstring gives the inputs, outputs and shapes and, where it
has one, the number of the equation in the final report (docs/final_report.pdf).
numpy.linalg / scipy / scikit-learn are NOT used here; they are used only in the
check scripts to verify these functions.

The functions are dtype-agnostic where possible: pass an object array of
fractions.Fraction to get exact arithmetic (used by src/small_example.py).
"""

import numpy as np


# helper (no equation): keep Fraction arrays exact, turn everything else into floats
def _arr(X):
    """Keep object (Fraction) arrays exact; convert everything else to float.
    Input: X, any array-like. Output: an ndarray of the same shape (dtype object or float)."""
    X = np.asarray(X)
    return X if X.dtype == object else X.astype(float)


# ||v||_2 = sqrt(v^T v)
def my_norm(v):
    """||v||_2 = sqrt(v^T v).  Input: v, any shape (it is flattened).  Output: a float."""
    v = np.ravel(v)
    return float(np.sqrt(v @ v))


# ---------------------------------------------------------------------------
# Step 1 (data):  X_ij = raw_ij / 255, one row per image (flattened row-major)
# ---------------------------------------------------------------------------
def my_flatten_scale(images):
    """Step 1: X_ij = raw_ij / 255, one row per image (row-major flattening).
    Input: images (n, 28, 28) uint8.  Output: X (n, p) float in [0, 1], p = 28 * 28 = 784."""
    images = np.asarray(images)
    n = images.shape[0]
    return images.reshape(n, -1).astype(float) / 255.0


# ---------------------------------------------------------------------------
# Step 2-3:  xbar = (1/n) X^T 1 ;   X_c = X - 1 xbar^T
# ---------------------------------------------------------------------------
def my_center(X):
    """Steps 2-3: mean image xbar = (1/n) X^T 1 and centred data X_c = X - 1 xbar^T
    (notation of Section 4.1 of the final report).
    Input: X (n, p).  Output: xbar (p,), Xc (n, p).  Fraction arrays stay exact."""
    X = _arr(X)
    n = X.shape[0]
    ones = np.ones(n, dtype=X.dtype)
    xbar = (X.T @ ones) / n
    Xc = X - np.outer(ones, xbar)
    return xbar, Xc


# ---------------------------------------------------------------------------
# Step 4:  C = X_c^T X_c / (n - 1)          (sample covariance, p x p)
# ---------------------------------------------------------------------------
def my_covariance(Xc):
    """Step 4: sample covariance C = X_c^T X_c / (n - 1), final report eq. (1); symmetric PSD (D1).
    Input: Xc (n, p) centred data.  Output: C (p, p)."""
    Xc = _arr(Xc)
    n = Xc.shape[0]
    return (Xc.T @ Xc) / (n - 1)


# ---------------------------------------------------------------------------
# Step 5:  power iteration with deflation
#   w <- C w / ||C w||,  lambda = w^T C w,  then  C <- C - lambda w w^T   (C^(j) in the report)
#   (re-orthogonalising against the vectors already found guards against
#    rounding drift; in exact arithmetic it changes nothing)
# ---------------------------------------------------------------------------
def my_power_eigs(C, k, tol=1e-12, max_iter=50000, seed=0):
    """Step 5: top-k eigenpairs of a symmetric PSD matrix C by power iteration with deflation
    (final report eq. (2) and Algorithm 1).
    Input: C (p, p); k, the number of eigenpairs; tol, stop when ||w_new - w|| < tol; max_iter, the
    cap per component; seed of the random start vectors.
    Output: lam (k,), the eigenvalues lambda_1 >= ... >= lambda_k as Rayleigh quotients w^T C w;
    W (p, k) with orthonormal columns, the eigenvectors; iters (k,), the steps each one took."""
    C = np.array(C, dtype=float, copy=True)
    p = C.shape[0]
    rng = np.random.default_rng(seed)
    lam, W, iters = np.zeros(k), np.zeros((p, k)), np.zeros(k, dtype=int)
    for j in range(k):
        Wj = W[:, :j]
        w = rng.normal(size=p)
        w -= Wj @ (Wj.T @ w)
        w /= my_norm(w)
        t = 0
        for t in range(1, max_iter + 1):
            v = C @ w
            v -= Wj @ (Wj.T @ v)
            nv = my_norm(v)
            if nv == 0.0:  # C is zero on the remaining space
                break
            w_new = v / nv
            done = my_norm(w_new - w) < tol
            w = w_new
            if done:
                break
        iters[j] = t
        lam[j] = w @ C @ w  # Rayleigh quotient
        W[:, j] = w
        C -= lam[j] * np.outer(w, w)  # deflation
    return lam, W, iters


# ---------------------------------------------------------------------------
# Step 6:  explained-variance ratio  r_j = lambda_j / tr(C);
#          k = min{ k : sum_{j<=k} r_j >= target }
# ---------------------------------------------------------------------------
# tr(C) = sum_a C_aa
def my_trace(C):
    """tr(C) = sum_j C_jj  (= total variance = sum of all eigenvalues, D5), the denominator of eq. (3).
    Input: C (p, p).  Output: a float."""
    return float(np.sum(np.diag(C)))


# r_j = lambda_j / tr(C),  k = min{ k : r_1 + ... + r_k >= target }
def my_choose_k(lam, total_var, target=0.90):
    """Step 6: explained-variance ratios and the rule k = min{k : r_1 + ... + r_k >= target},
    final report eq. (3).
    Input: lam (m,) eigenvalues in decreasing order; total_var = tr(C); target, e.g. 0.90.
    Output: k (int, or None if the target is not reached with m eigenvalues), ratio (m,), cum (m,).
    """
    ratio = np.asarray(lam, float) / total_var
    cum = np.cumsum(ratio)
    hit = np.nonzero(cum >= target)[0]
    k = int(hit[0] + 1) if hit.size else None
    return k, ratio, cum


# ---------------------------------------------------------------------------
# Step 7:  scores  Z = (X - 1 xbar^T) W_k        (n x k)
# ---------------------------------------------------------------------------
def my_project(X, xbar, W):
    """Step 7: scores Z = (X - 1 xbar^T) W_k, one row per image, final report eq. (4).
    Input: X (m, p), xbar (p,), W (p, k).  Output: Z (m, k)."""
    return (_arr(X) - xbar) @ W


# xhat = xbar + W_k z      (one row of Z at a time; D7)
def my_reconstruct(Z, xbar, W):
    """xhat = xbar + W_k z, the orthogonal projection onto the PCA subspace (D7), final report eq. (4).
    Input: Z (m, k), xbar (p,), W (p, k) with orthonormal columns.  Output: Xhat (m, p)."""
    return xbar + Z @ W.T


# e(x) = ||(I - W_k W_k^T)(x - xbar)||^2     (reconstruction error, assumption A5)
def my_reconstruction_error(X, xbar, W):
    """e(x) = ||(I - W W^T)(x - xbar)||^2 for every row of X, final report eq. (9) (assumption A5).
    Input: X (m, p), xbar (p,), W (p, k) with orthonormal columns.  Output: (m,)."""
    D = _arr(X) - xbar
    R = D - (D @ W) @ W.T
    return np.sum(R**2, axis=1)


# ---------------------------------------------------------------------------
# Step 8:  MLE   mu_hat = (1/n) Z^T 1,   Sigma_hat = (1/n)(Z - 1 mu^T)^T (Z - 1 mu^T)
# ---------------------------------------------------------------------------
def my_mle(Z):
    """Step 8: maximum-likelihood mean and covariance of the scores, final report eq. (5):
    mu_hat = (1/n) Z^T 1,  Sigma_hat = (1/n) (Z - 1 mu^T)^T (Z - 1 mu^T)  (divides by n, not n - 1).
    Input: Z (n, k).  Output: mu_hat (k,), Sigma_hat (k, k).  Fraction arrays stay exact."""
    Z = _arr(Z)
    n = Z.shape[0]
    ones = np.ones(n, dtype=Z.dtype)
    mu = (Z.T @ ones) / n
    D = Z - np.outer(ones, mu)
    return mu, (D.T @ D) / n


# ---------------------------------------------------------------------------
# Step 9:  Cholesky  Sigma_hat = L L^T
#   L_jj = sqrt(Sigma_hat_jj - sum_{m<j} L_jm^2),
#   L_ij = (Sigma_hat_ij - sum_{m<j} L_im L_jm) / L_jj   (i > j)
# ---------------------------------------------------------------------------
def my_cholesky(Sigma_hat):
    """Step 9: Cholesky factor, Sigma_hat = L L^T with L lower-triangular (formulas above); the detector
    uses L in eq. (6) of the final report instead of inverting Sigma_hat.
    Input: Sigma_hat (k, k) symmetric positive definite.  Output: L (k, k).
    Raises ValueError when a pivot is <= 0, i.e. Sigma_hat is not positive definite (assumption A3).
    """
    Sigma_hat = np.asarray(Sigma_hat, dtype=float)
    k = Sigma_hat.shape[0]
    L = np.zeros_like(Sigma_hat)
    for j in range(k):
        s = Sigma_hat[j, j] - L[j, :j] @ L[j, :j]
        if s <= 0:  # pivots are numbered from 1, as in the report
            raise ValueError(f"not positive definite: pivot {j + 1} = {s:.3e}")
        L[j, j] = np.sqrt(s)
        L[j + 1 :, j] = (Sigma_hat[j + 1 :, j] - L[j + 1 :, :j] @ L[j, :j]) / L[j, j]
    return L


# Sigma_hat = Lt D Lt^T with Lt (L-tilde) unit lower-triangular and D diagonal:
#   D_j = Sigma_hat_jj - sum_{m<j} Lt_jm^2 D_m,
#   Lt_ij = (Sigma_hat_ij - sum_{m<j} Lt_im Lt_jm D_m) / D_j   (i > j)
def my_ldl(Sigma_hat):
    """Square-root-free version  Sigma_hat = Lt D Lt^T  (Lt unit lower-triangular).
    Works with Fractions, so it gives exact answers in the small example.
    Input: Sigma_hat (k, k), floats or Fractions.  Output: Lt (k, k), D (k,)."""
    S = np.asarray(Sigma_hat)
    k = S.shape[0]
    Lt = np.zeros_like(S)
    D = np.zeros(k, dtype=S.dtype)
    for j in range(k):
        Lt[j, j] = S[j, j] * 0 + 1
        D[j] = S[j, j] - sum((Lt[j, m] ** 2 * D[m] for m in range(j)), S[j, j] * 0)
        for i in range(j + 1, k):
            Lt[i, j] = (
                S[i, j] - sum((Lt[i, m] * Lt[j, m] * D[m] for m in range(j)), S[i, j] * 0)
            ) / D[j]
    return Lt, D


# ---------------------------------------------------------------------------
# Step 10:  forward substitution  L xi = z - mu_hat,   d^2 = xi^T xi
# ---------------------------------------------------------------------------
# xi_i = (b_i - sum_{m<i} L_im xi_m) / L_ii ,  i = 1, ..., k     (solves L xi = b)
def my_forward_sub(L, B):
    """Step 10: solve L Xi = B by forward substitution (the formula for xi_i above).
    Input: L (k, k) lower-triangular with a nonzero diagonal; B (k,) or (k, m).
    Output: Xi with the shape of B (exact if L or B holds Fractions)."""
    L, B = np.asarray(L), np.asarray(B)
    dtype = object if (L.dtype == object or B.dtype == object) else float
    Xi = np.zeros(B.shape, dtype=dtype)
    for i in range(L.shape[0]):
        Xi[i] = (B[i] - L[i, :i] @ Xi[:i]) / L[i, i]
    return Xi


# d^2(z) = (z - mu_hat)^T Sigma_hat^{-1} (z - mu_hat) = xi^T xi,  where  L xi = z - mu_hat
def my_mahalanobis2(Z, mu, L):
    """Step 10: d^2(z) = (z - mu)^T Sigma^{-1} (z - mu) = ||L^{-1}(z - mu)||^2, row by row, final report
    eq. (6); Sigma^{-1} is never formed, L xi = z - mu is solved instead.
    Input: Z (m, k) or one score vector (k,); mu (k,); L (k, k), the Cholesky factor.  Output: d2 (m,).
    """
    Xi = my_forward_sub(L, (np.atleast_2d(_arr(Z)) - mu).T)
    return np.sum(Xi**2, axis=0)


# d^2(z) = sum_j xit_j^2 / D_j,  where  Lt xit = z - mu_hat  and  Sigma_hat = Lt D Lt^T  (xit: xi-tilde)
def my_mahalanobis2_ldl(Z, mu, Lt, D):
    """Same quantity with Sigma_hat = Lt D Lt^T:  d^2 = sum_j xit_j^2 / D_j,  Lt xit = z - mu.
    Input: Z (m, k), mu (k,), Lt (k, k), D (k,).  Output: (m,), exact with Fractions."""
    Xit = my_forward_sub(Lt, (np.atleast_2d(Z) - mu).T)
    return np.array(
        [sum(Xit[j, c] ** 2 / D[j] for j in range(len(D))) for c in range(Xit.shape[1])],
        dtype=Xit.dtype,
    )


# ---------------------------------------------------------------------------
# Gauss-Jordan inverse [Sigma_hat | I] -> [I | Sigma_hat^{-1}] with partial pivoting (Iter. 3, Q2)
# ---------------------------------------------------------------------------
def my_inverse(Sigma_hat, verbose=False, show=print):
    """Gauss-Jordan inverse with partial pivoting, [Sigma_hat | I] -> [I | Sigma_hat^{-1}] (Iteration 3, Q2).
    Used only to check the Cholesky route against NumPy; the detector never inverts Sigma_hat.
    Input: Sigma_hat (k, k), floats or Fractions; verbose=True passes every row operation to show.
    Output: (k, k), the inverse.  Raises ValueError if Sigma_hat is singular."""
    S = np.asarray(Sigma_hat)
    k = S.shape[0]
    if S.dtype == object:
        one = S[0, 0] * 0 + 1
        A = np.hstack(
            [
                S.astype(object),
                np.array(
                    [[one if i == j else one * 0 for j in range(k)] for i in range(k)],
                    dtype=object,
                ),
            ]
        )
    else:
        A = np.hstack([S.astype(float), np.eye(k)])
    for c in range(k):
        r = c + int(np.argmax([abs(a) for a in A[c:, c]]))
        if A[r, c] == 0:
            raise ValueError("matrix is singular")
        if r != c:
            A[[c, r]] = A[[r, c]]
            if verbose:
                show(f"swap R{c+1} <-> R{r+1}", A)
        piv = A[c, c]
        A[c] = A[c] / piv
        if verbose:
            show(f"R{c+1} <- R{c+1} / ({piv})", A)
        for i in range(k):
            if i != c and A[i, c] != 0:
                f = A[i, c]
                A[i] = A[i] - f * A[c]
                if verbose:
                    show(f"R{i+1} <- R{i+1} - ({f}) R{c+1}", A)
    return A[:, k:]


# ---------------------------------------------------------------------------
# Step 11:  flag x if d^2(x) > tau_alpha = F^{-1}_{chi2_k}(1 - alpha)
#   (the quantile itself is a table look-up: scipy.stats.chi2.ppf in the scripts)
# ---------------------------------------------------------------------------
def my_flag(d2, tau):
    """Step 11: flag a scan when d^2 > tau_alpha, final report eq. (7) (tau_alpha comes from a chi-squared table).
    Input: d2 (m,), tau (float).  Output: (m,) booleans."""
    return np.asarray(d2) > tau


# ---------------------------------------------------------------------------
# Step 12:  evaluation
# ---------------------------------------------------------------------------
# CM[a, b] = #{scans with true label y = a and flag = b}  ->  [[TN, FP], [FN, TP]]
def my_confusion_matrix(y_true, y_pred):
    """[[TN, FP], [FN, TP]] with label 1 = abnormal (pneumonia / attack).
    Input: y_true (m,) in {0, 1}; y_pred (m,) in {0, 1} or booleans.  Output: (2, 2) integers."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


# FAR = Pr(flag | y = 0) = FP / m_0,  sensitivity = Pr(flag | y = 1) = TP / m_1,
# precision = Pr(y = 1 | flag) = TP / (TP + FP)
def my_rates(d2_normal, d2_abnormal, tau):
    """False-alarm rate Pr(flag | normal), sensitivity Pr(flag | abnormal),
    precision Pr(abnormal | flag)  (Section 5.1 of the final report).
    Input: d2_normal (m0,), d2_abnormal (m1,), tau.  Output: (far, sensitivity, precision), floats.
    """
    fp = int(np.sum(my_flag(d2_normal, tau)))
    tp = int(np.sum(my_flag(d2_abnormal, tau)))
    far = fp / len(d2_normal)
    sens = tp / len(d2_abnormal)
    prec = tp / (tp + fp) if tp + fp > 0 else float("nan")
    return far, sens, prec


# AUC = (1 / (m_0 m_1)) sum_a sum_b [ I{s_b > s_a} + 0.5 * I{s_b = s_a} ]   (a normal, b abnormal)
def my_auc(s_normal, s_abnormal, chunk=2000):
    """AUC = Pr(S_abn > S_norm) + 0.5 Pr(S_abn = S_norm)  (Mann-Whitney form), final report eq. (10).
    The pairs are compared in chunks of `chunk` abnormal scores to save memory.
    Input: s_normal (m0,), s_abnormal (m1,).  Output: a float in [0, 1]."""
    s_normal, s_abnormal = np.asarray(s_normal, float), np.asarray(s_abnormal, float)
    gt = eq = 0.0
    for i in range(0, len(s_abnormal), chunk):
        a = s_abnormal[i : i + chunk, None]
        gt += np.sum(a > s_normal[None, :])
        eq += np.sum(a == s_normal[None, :])
    return float((gt + 0.5 * eq) / (len(s_normal) * len(s_abnormal)))


# for every threshold t:  FPR(t) = Pr(s >= t | normal),  TPR(t) = Pr(s >= t | abnormal)
def my_roc(s_normal, s_abnormal):
    """ROC curve: (FPR, TPR) for every threshold, from strictest to loosest.
    Input: s_normal (m0,), s_abnormal (m1,).
    Output: fpr (T + 1,), tpr (T + 1,), both starting at 0, and the thresholds (T,)."""
    s_normal, s_abnormal = np.asarray(s_normal, float), np.asarray(s_abnormal, float)
    thr = np.unique(np.r_[s_normal, s_abnormal])[::-1]
    fpr = np.array([np.mean(s_normal >= t) for t in thr])
    tpr = np.array([np.mean(s_abnormal >= t) for t in thr])
    return np.r_[0.0, fpr], np.r_[0.0, tpr], thr


# term_j = (z_j - mu_j)^2 / sigma_j^2,  so  d^2 = term_1 + ... + term_k  when Sigma_hat is diagonal (D6)
def my_component_contributions(Z, mu, sigma2):
    """With a diagonal Sigma_hat (Proposition D6), d^2 = sum_j (z_j - mu_j)^2 / sigma_j^2.
    Returns the k terms, i.e. how much each principal component contributes.
    Input: Z (m, k) or (k,), mu (k,), sigma2 (k,), the diagonal of Sigma_hat.  Output: (m, k)."""
    return (np.atleast_2d(np.asarray(Z, float)) - mu) ** 2 / sigma2
