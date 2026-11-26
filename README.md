# Robust PCA for corrupted flow fields (cylinder wake)

Re-implementation of the cylinder-wake study in

> I. Scherl, B. Strom, J. K. Shang, O. Williams, B. L. Polagye and S. L. Brunton,
> *Robust principal component analysis for modal decomposition of corrupt fluid flows*,
> Phys. Rev. Fluids **5**, 054401 (2020). https://doi.org/10.1103/PhysRevFluids.5.054401

on the Re = 100 cylinder-wake data set `cylinder_nektar_wake.mat` (100 x 50 grid behind the cylinder, 200 snapshots, dt = 0.1).

- `rpca.py` - principal component pursuit, min ||L||_* + lam0 ||S||_1 s.t. L + S = X, solved by inexact ALM with lam0 = lam / sqrt(max(n, m)).
- `experiments.py` - salt-and-pepper corruption (both u and v set to +-10 std(u)) at a fraction eta of space-time points, chosen uniformly or with probability ~ alpha + |omega|; error of L against the clean data for eta = 0.5-50 %; lambda sweep (0.1, 1, 10); PCA/RPCA modes and DMD/RDMD eigenvalues at 10 % vorticity-biased corruption. Writes `results.npz`.
- `figures.py` - figures and videos in `figures/`.

Run: `python3 experiments.py && python3 figures.py`.

## Results (10 % vorticity-biased corruption)

| | Corrupted data | RPCA low-rank field |
|---|---|---|
| Relative error vs. clean data | 137 % | 0.4 % |
| DMD noise-damping coefficient | 0.052 | 0.00022 (same as clean data) |

![RPCA filtering](figures/rpca-filtering.png)
![POD modes](figures/rpca-modes.png)
![DMD eigenvalues](figures/rpca-dmd.png)

Project page: https://mrdanesh.github.io/research/rpca-denoising/

Requirements: Python 3 with numpy, scipy, matplotlib and opencv-python (for the videos).
