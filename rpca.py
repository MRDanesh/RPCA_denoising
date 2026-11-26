"""Robust principal component analysis (principal component pursuit) by inexact ALM.

Solves  min ||L||_* + lam0 ||S||_1  s.t.  L + S = X   (Candes et al. 2011),
following the setup used by Scherl et al., Phys. Rev. Fluids 5, 054401 (2020):
lam0 = lam / sqrt(max(n, m)), with lam = 1 the theoretical choice.
"""
import numpy as np


def shrink(M, tau):
    """Entry-wise soft thresholding (proximal operator of the l1 norm)."""
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0.0)


def svt(M, tau):
    """Singular value thresholding (proximal operator of the nuclear norm)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s = np.maximum(s - tau, 0.0)
    r = int((s > 0).sum())
    return (U[:, :r] * s[:r]) @ Vt[:r], r


def rpca(X, lam=1.0, tol=1e-7, max_iter=500, rho=1.5, verbose=False):
    """Return low-rank L, sparse S and a small history dict."""
    n, m = X.shape
    lam0 = lam / np.sqrt(max(n, m))
    norm_fro = np.linalg.norm(X, "fro")
    norm_two = np.linalg.norm(X, 2)
    Y = X / max(norm_two, np.abs(X).max() / lam0)       # dual variable initialisation
    mu, mu_max = 1.25 / norm_two, 1.25 / norm_two * 1e7
    L = np.zeros_like(X); S = np.zeros_like(X)
    hist = {"err": [], "rank": []}
    for k in range(max_iter):
        L, r = svt(X - S + Y / mu, 1.0 / mu)
        S = shrink(X - L + Y / mu, lam0 / mu)
        Z = X - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_max)
        err = np.linalg.norm(Z, "fro") / norm_fro
        hist["err"].append(err); hist["rank"].append(r)
        if verbose and k % 10 == 0:
            print(f"iter {k:4d}  rank {r:4d}  |X-L-S|/|X| {err:.2e}")
        if err < tol:
            break
    return L, S, hist
