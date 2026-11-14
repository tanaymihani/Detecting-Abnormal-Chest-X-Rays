"""Simulations with known truth (same models, parameters and seed as Iteration 2)."""
import numpy as np


def simulate_normal(d=5, n=5000, seed=0):
    """Sim A (course Project 9 model): Sigma = B B^T + d I, mu = 0, X ~ N(mu, Sigma).
    B is drawn first, so the true Sigma is the same for every n."""
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(d, d))
    Sigma = B @ B.T + d * np.eye(d)
    mu = np.zeros(d)
    X = rng.multivariate_normal(mu, Sigma, size=n)
    return X, mu, Sigma


def simulate_attacks(mu, Sigma, m=50, shift=4.0, seed=1):
    """Shifted 'attacks': N(mu + shift*1, Sigma)."""
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(np.asarray(mu) + shift, Sigma, size=m)


def simulate_t(mu, Sigma, n=5000, df=3, seed=2):
    """Stress test: multivariate t_df with scale matrix Sigma (heavy tails)."""
    rng = np.random.default_rng(seed)
    Y = rng.multivariate_normal(np.zeros(len(mu)), Sigma, size=n)
    w = rng.chisquare(df, size=n)
    return np.asarray(mu) + Y / np.sqrt(w / df)[:, None]


def simulate_images(n_train=2000, n_test=2000, n_anom=200, p=64,
                    lam=(9.0, 6.0, 4.0, 2.5, 1.5), noise=0.3,
                    anom_scale=2.5, seed=0, data_seed=None):
    """Sim B (full pipeline): 'images' x = mu_star + W_star h + eps with
       h ~ N(0, diag(lam)),  eps ~ N(0, noise^2 I_p),  W_star (p x k) orthonormal.
    True covariance  Sigma_x = W diag(lam) W^T + noise^2 I, so the true
    eigenvalues are lam_j + noise^2 (j <= k) and noise^2 otherwise, and the true
    principal directions are the columns of W.
    Abnormal images use latent scores h scaled by anom_scale.
    The truth is drawn first from `seed`, so it does not depend on n. If data_seed
    is given, the samples come from a separate generator (used for replications)."""
    rng = np.random.default_rng(seed)
    lam = np.asarray(lam, float)
    k = len(lam)
    W, _ = np.linalg.qr(rng.normal(size=(p, k)))     # builds the truth only
    m = np.linspace(0.2, 0.8, p)                      # a smooth 'mean image'
    if data_seed is not None:
        rng = np.random.default_rng(data_seed)

    def draw(n, scale=1.0):
        S = rng.normal(size=(n, k)) * np.sqrt(lam) * scale
        return m + S @ W.T + noise * rng.normal(size=(n, p))

    X_train, X_test, X_anom = draw(n_train), draw(n_test), draw(n_anom, anom_scale)
    eig_true = np.r_[lam + noise ** 2, np.full(p - k, noise ** 2)]
    truth = dict(mean=m, W=W, eig=eig_true, k=k,
                 Sigma=W @ np.diag(lam) @ W.T + noise ** 2 * np.eye(p))
    return X_train, X_test, X_anom, truth
