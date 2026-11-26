"""Figures and videos for the RPCA cylinder study (run experiments.py first)."""
import os, sys, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = sys.argv[1] if len(sys.argv) > 1 else "figures"; os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True, "font.size": 12, "axes.titlesize": 13, "axes.linewidth": 1.2,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "savefig.facecolor": "white"})
INK, ACC, BLUE = "#222", "#d9532c", "#1f77b4"
R = np.load("results.npz"); NX, NY, N = 100, 50, 5000; dx, dy = 7/99, 4/49
t = R["t"]; dt = float(R["dt"]); W = R["W"]
def vort(Y):
    uu = Y[:N].reshape(NY, NX, -1); vv = Y[N:].reshape(NY, NX, -1)
    return (np.gradient(vv, dx, axis=1) - np.gradient(uu, dy, axis=0)).reshape(N, -1)
WM = np.percentile(np.abs(W), 99.5)
def field(ax, F, title, vmax=WM, cmap="RdBu_r"):
    im = ax.imshow(F.reshape(NY, NX), origin="lower", extent=[1, 8, -2, 2], cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="bicubic", aspect="equal")
    if title: ax.set_title(title, color=INK, pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(INK); s.set_linewidth(1.4)
    return im
def cbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04, aspect=40)
    cb.set_label(label, color=INK); cb.outline.set_linewidth(1.0); cb.ax.tick_params(labelsize=10, width=0.9)
def clean(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
def grab(fig):
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]; return cv2.cvtColor(a[:a.shape[0]//2*2, :a.shape[1]//2*2], cv2.COLOR_RGB2BGR)
def write(frames, path, fps):
    h, w = frames[0].shape[:2]; vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    for f in frames: vw.write(f)
    vw.release()

Wc, WL, WS = vort(R["Xc_v10"]), vort(R["L_v10"]), vort(R["S_v10"])
# A) filtering snapshot + video
def frame_A(k, dpi):
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.5), dpi=dpi); fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.2, wspace=0.05)
    im = field(axs[0], Wc[:, k], r"Corrupted data, $\mathbf{X}$")
    field(axs[1], WL[:, k], r"Low-rank part, $\mathbf{L}$")
    field(axs[2], WS[:, k], r"Sparse part, $\mathbf{S}$")
    field(axs[3], W[:, k], "Clean ground truth")
    cbar(fig, im, axs, r"Vorticity $\omega_z$")
    fig.suptitle("10%% of velocity measurements corrupted (biased to vortex cores),  $t = %.1f$" % t[k], color=INK, x=0.01, ha="left", fontsize=14)
    return fig
f = frame_A(60, 200); f.savefig(f"{out}/rpca-filtering.png"); plt.close(f)
frames = []
for k in range(len(t)):
    f = frame_A(k, 90); frames.append(grab(f)); plt.close(f)
write(frames, f"{out}/rpca-filtering.mp4", 12)
# small two-panel clip for the topic page
frames = []
for k in range(len(t)):
    fig, axs = plt.subplots(2, 1, figsize=(3.2, 3.7), dpi=100); fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01, hspace=0.04)
    field(axs[0], Wc[:, k], ""); field(axs[1], WL[:, k], ""); frames.append(grab(fig)); plt.close(fig)
write(frames, f"{out}/rpca-topic.mp4", 12); cv2.imwrite(f"{out}/rpca-topic-poster.jpg", frames[60], [cv2.IMWRITE_JPEG_QUALITY, 90])

# B) lambda sweep
k = 60; Wcu = vort(R["Xc_u10"])
fig, axs = plt.subplots(2, 4, figsize=(14, 5.4), dpi=200); fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.12, wspace=0.05, hspace=0.25)
im = field(axs[0, 0], Wcu[:, k], r"Corrupted, $\mathbf{X}$"); axs[1, 0].axis("off")
axs[1, 0].text(0.5, 0.5, "10% uniform\ncorruption", ha="center", va="center", fontsize=14, color=INK, transform=axs[1, 0].transAxes)
for j, lam in enumerate([0.1, 1.0, 10.0]):
    field(axs[0, j+1], vort(R[f"L_lam{lam}"])[:, k], r"$\mathbf{L}$,  $\lambda = %g$" % lam)
    field(axs[1, j+1], vort(R[f"S_lam{lam}"])[:, k], r"$\mathbf{S}$,  $\lambda = %g$" % lam)
cbar(fig, im, axs, r"Vorticity $\omega_z$"); fig.savefig(f"{out}/rpca-lambda.png"); plt.close(fig)

# C) error vs corruption
e = 100 * R["etas"]
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
ax.loglog(e, 100*R["err_X_uniform"], "--", color="#999", lw=1.4, label="Corrupted data")
ax.loglog(e, 100*R["err_L_uniform"], "o-", color=ACC, lw=1.8, ms=5, label="RPCA, uniform corruption")
ax.loglog(e, 100*R["err_L_vorticity"], "s-", color=BLUE, lw=1.8, ms=5, label="RPCA, vorticity-biased")
ax.set_xlabel(r"Corrupted measurements, $\eta$ (%)"); ax.set_ylabel(r"$\|\mathbf{X}-\mathbf{L}\|_F / \|\mathbf{X}\|_F$ (%)")
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"]); ax.minorticks_off()
ax.set_yticks([0.1, 1, 10, 100, 300]); ax.set_yticklabels(["0.1", "1", "10", "100", "300"])
clean(ax); ax.legend(frameon=False, fontsize=10, loc="center left", bbox_to_anchor=(0.0, 0.55)); fig.tight_layout(); fig.savefig(f"{out}/rpca-error.png"); plt.close(fig)

# D) modes: odd modes u1 (mean), u3, u5, u7 as vorticity
fig, axs = plt.subplots(3, 4, figsize=(14, 6.2), dpi=200); fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.03, wspace=0.05, hspace=0.18)
Mc = R["modes_clean"]
for i, (name, lab) in enumerate([("clean", "Clean data"), ("corrupt", "PCA,\ncorrupted"), ("rpca", "RPCA,\ncorrupted")]):
    M = R[f"modes_{name}"]
    for j, q in enumerate([0, 2, 4, 6]):
        mq = M[:, q] * np.sign(M[:, q] @ Mc[:, q]); w = vort(mq[:, None])[:, 0]
        field(axs[i, j], w / np.abs(vort(Mc[:, q][:, None])).max(), (r"Mode $u_{%d}$" % (q+1)) if i == 0 else "", vmax=1)
    axs[i, 0].set_ylabel(lab, color=INK, fontsize=13, rotation=0, ha="right", va="center", labelpad=8)
fig.savefig(f"{out}/rpca-modes.png"); plt.close(fig)

# E) DMD eigenvalues
def ct(lam): return np.log(lam.astype(complex)) / dt
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200, gridspec_kw={"width_ratios": [1, 1.5]}); fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.14, wspace=0.25)
th = np.linspace(0, 2*np.pi, 400); axs[0].plot(np.cos(th), np.sin(th), color="#bbb", lw=1)
sty = {"clean": dict(marker="o", mfc="none", mec=INK, ms=9, mew=1.3, ls="", label="Clean data"),
       "corrupt": dict(marker="x", color="#999", ms=7, mew=1.4, ls="", label="DMD, corrupted"),
       "rpca": dict(marker="o", color=ACC, ms=4.5, ls="", label="RDMD (RPCA-filtered)")}
fits = {}
for name in ["clean", "corrupt", "rpca"]:
    lam = R[f"dmd_{name}"]; axs[0].plot(lam.real, lam.imag, **sty[name])
    w = ct(lam); axs[1].plot(w.imag, w.real, **sty[name])
    sel = np.argsort(np.abs(w.imag))[:15]; xs, ys = w.imag[sel], w.real[sel]
    c = -np.sum(ys * xs**2) / np.sum(xs**4); fits[name] = c
    if name != "clean":
        xx = np.linspace(-np.abs(xs).max(), np.abs(xs).max(), 200)
        axs[1].plot(xx, -c * xx**2, "--", color=sty[name].get("color", INK), lw=1)
axs[0].set_aspect("equal"); axs[0].set_xlabel(r"Re$(\gamma)$"); axs[0].set_ylabel(r"Im$(\gamma)$"); axs[0].set_title("Discrete-time eigenvalues", color=INK)
axs[1].set_xlabel(r"Frequency, Im$(\omega)$"); axs[1].set_ylabel(r"Growth rate, Re$(\omega)$"); axs[1].set_title("Continuous-time eigenvalues", color=INK)
for a in axs: clean(a)
axs[1].legend(frameon=False, fontsize=10, loc="lower center")
fig.savefig(f"{out}/rpca-dmd.png"); plt.close(fig)
print("parabola fit eps*C:", {k: round(float(v), 5) for k, v in fits.items()}, "ratio corrupt/rpca %.1f" % (fits["corrupt"]/fits["rpca"]))
