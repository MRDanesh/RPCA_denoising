"""Reproduce the cylinder-wake RPCA study of Scherl et al. (2020) on the Re=100 cylinder data.

Data: cylinder_nektar_wake.mat (Re = 100, 100 x 50 grid behind the cylinder, 200 snapshots, dt = 0.1).
X stacks u and v: X = [u; v] in R^{10000 x 200}. The mean is kept (RPCA first, then POD).
"""
import time, numpy as np, scipy.io
from rpca import rpca

d = scipy.io.loadmat("data/cylinder_nektar_wake.mat")
U = d["U_star"]; u, v = U[:, 0, :], U[:, 1, :]; t = d["t"].ravel(); dt = t[1] - t[0]
NX, NY = 100, 50; N, m = u.shape
dx, dy = 7 / (NX - 1), 4 / (NY - 1)
X = np.vstack([u, v])

def vorticity(uu, vv):
    """omega = dv/dx - du/dy on the grid, for one or many snapshots (columns)."""
    uu = uu.reshape(NY, NX, -1); vv = vv.reshape(NY, NX, -1)
    w = np.gradient(vv, dx, axis=1) - np.gradient(uu, dy, axis=0)
    return w.reshape(N, -1)

W = vorticity(u, v)
SIG = u.std()

def corrupt(eta, mode, seed):
    """Salt-and-pepper corruption: at a fraction eta of space-time points both u and v are set to +-10 std(u)."""
    rng = np.random.default_rng(seed)
    k = int(round(eta * N * m))
    if mode == "uniform":
        p = None
    else:  # vorticity-biased: probability ~ alpha + |omega|
        a = np.abs(W).ravel(); p = 0.1 * a.mean() + a; p = p / p.sum()
    idx = rng.choice(N * m, size=k, replace=False, p=p)
    i, j = np.unravel_index(idx, (N, m))
    Xc = X.copy()
    Xc[i, j] = rng.choice([-10, 10], size=k) * SIG
    Xc[N + i, j] = rng.choice([-10, 10], size=k) * SIG
    return Xc

rel = lambda A: np.linalg.norm(A - X) / np.linalg.norm(X)

def dmd(Y, r):
    X1, X2 = Y[:, :-1], Y[:, 1:]
    Uu, s, Vt = np.linalg.svd(X1, full_matrices=False)
    Ur, Sr, Vr = Uu[:, :r], s[:r], Vt[:r].T
    At = Ur.T @ X2 @ Vr / Sr
    lam, _ = np.linalg.eig(At)
    return lam

out = {}
# 1) error vs corruption level (Fig. 6 of the paper)
etas = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
for mode in ["uniform", "vorticity"]:
    eL, eX = [], []
    for e in etas:
        Xc = corrupt(e, mode, seed=1)
        t0 = time.time(); L, S, h = rpca(Xc, lam=1.0)
        eL.append(rel(L)); eX.append(rel(Xc))
        print(f"{mode:9s} eta={e:5.3f}  |X-Xc|/|X|={eX[-1]:.3f}  |X-L|/|X|={eL[-1]:.2e}  iters={len(h['err'])}  rank={h['rank'][-1]}  {time.time()-t0:.1f}s", flush=True)
    out[f"err_L_{mode}"] = np.array(eL); out[f"err_X_{mode}"] = np.array(eX)
out["etas"] = etas

# 2) lambda sweep at 10% uniform corruption (Fig. 4 of the paper)
Xc = corrupt(0.10, "uniform", seed=2); out["Xc_u10"] = Xc
for lam in [0.1, 1.0, 10.0]:
    L, S, h = rpca(Xc, lam=lam)
    out[f"L_lam{lam}"] = L; out[f"S_lam{lam}"] = S
    print(f"lambda={lam:5.1f}  |X-L|/|X|={rel(L):.3e}  rank={h['rank'][-1]}", flush=True)

# 3) 10% vorticity-biased corruption: filtered field, PCA/RPCA modes, DMD (Figs. 5, 8, 11, 12)
Xc = corrupt(0.10, "vorticity", seed=3); L, S, h = rpca(Xc, lam=1.0)
out.update(Xc_v10=Xc, L_v10=L, S_v10=S, rpca_hist=np.array(h["err"]))
print(f"vorticity 10%: |X-Xc|/|X|={rel(Xc):.3f}  |X-L|/|X|={rel(L):.2e}  rank={h['rank'][-1]}")
for name, Y in [("clean", X), ("corrupt", Xc), ("rpca", L)]:
    Uu, s, _ = np.linalg.svd(Y, full_matrices=False)
    out[f"modes_{name}"] = Uu[:, :8]; out[f"sv_{name}"] = s
    out[f"dmd_{name}"] = dmd(Y, 21)
out.update(W=W, t=t, dt=dt)
np.savez_compressed("results.npz", **out)
print("saved results.npz")
