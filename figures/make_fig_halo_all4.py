"""Fig. 2: three example halo maps and the distance profile over all images.

(a) three VOC images (objects outlined) with their block-5 instability maps in DINOv2
    ViT-B/14 with registers, after removing the crop-position term (24 crops per image, 3x3
    display smoothing). Examples come from fig_code/examples_run.py, which ranks
    halo_visualisation.py's candidates by near-far effect; we show three of the top 16 with
    different object sizes and positions.
(b) block-5 instability relative to the dataset mean at the same image position, by distance
    from the nearest object, over all images of the main run (four crops each), as a percentage
    of the model's mean instability. Thin lines: single images (ViT-B/14 + reg). Bold lines:
    mean over images with a 95% image-level bootstrap band.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
PICK = [0, 3, 9]
MAIN = "dinov2_vitb14_reg"
GRID, PATCH = 32, 14
BINS = [0, 4, 8, 16, 32, 64, 128, 256]
E = np.load(os.path.join(RUNS, f"examples_{MAIN}.npz"))
ALL = json.load(open(os.path.join(RUNS, "depth_stats.json")))
prof = np.load(os.path.join(RUNS, f"profile_img_{MAIN}.npy"))


def smooth(m, k=1):
    out = np.full_like(m, np.nan)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            w = m[max(0, i - k):i + k + 1, max(0, j - k):j + k + 1]
            w = w[np.isfinite(w)]
            if w.size:
                out[i, j] = w.mean()
    return out


W, H = 7.0, 2.75
fig = plt.figure(figsize=(W, H))
s = 1.12                                   # panel side, inches
x0, gap, top, bot = 2.70, 0.07, 1.36, 0.17
LIM = 0.06
for c, k in enumerate(PICK):
    rgb, fg, bg, mp = E[f"{k}_rgb"], E[f"{k}_fg"], E[f"{k}_bg"], E[f"{k}_map"]
    fg_tok = (fg.reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, -1).mean(-1)) > 0.5
    ax = fig.add_axes([(x0 + c * (s + gap)) / W, top / H, s / W, s / H])
    ax.imshow(rgb); ax.contour(fg.astype(float), levels=[0.5], colors="#31d2e0", linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    if c == 0:
        ax.set_title("b", loc="left", fontweight="bold", fontsize=9, pad=2)
    ax = fig.add_axes([(x0 + c * (s + gap)) / W, bot / H, s / W, s / H])
    im = ax.imshow(smooth(np.where(bg, mp, np.nan)), cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    ax.contour(fg_tok.astype(float), levels=[0.5], colors="#111111", linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
cax = fig.add_axes([(x0 + 3 * (s + gap) - gap + 0.05) / W, bot / H, 0.07 / W, s / H])
cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6.5)
cb.set_label("instability above\ncrop-position baseline", fontsize=6.5, labelpad=2)

ax = fig.add_axes([0.42 / W, 0.62 / H, 1.98 / W, 1.86 / H])
xs = np.arange(1, len(BINS) - 1)          # skip the 0-4 px bin (too few majority-background patches)
rng = np.random.default_rng(0)
scale = 100.0 / ALL[MAIN]["mean_instability_block5"]
for name, lab, col, mk in [(MAIN, "ViT-B/14 + reg", "#d64a2a", "o"), ("dinov2_vits14_reg", "ViT-S/14 + reg", "#e8a03a", "s"),
                           ("dinov2_vitb14", "ViT-B/14", "#1f3f8a", "o"), ("dinov2_vits14", "ViT-S/14", "#5aa0e6", "s")]:
    sc = 100.0 / ALL[name]["mean_instability_block5"]
    m = np.array(ALL[name]["profile_img_mean"])[1:] * sc; ci = np.array(ALL[name]["profile_img_ci"])[1:] * sc
    ax.fill_between(xs, ci[:, 0], ci[:, 1], color=col, alpha=0.25, lw=0)
    ax.plot(xs, m, "-" + mk, color=col, lw=1.4, ms=2.8, label=lab)
ax.axhline(0, color="#666666", lw=0.7, ls="--")
ax.set_ylim(-10, 32)
ax.set_xticks(xs); ax.set_xticklabels([f"{lo}–{hi}" for lo, hi in zip(BINS[1:-1], BINS[2:])],
                                      rotation=35, ha="right", rotation_mode="anchor", fontsize=6.5)
ax.set_xlabel("distance from nearest object (px)", fontsize=7.5)
ax.set_ylabel("instability vs. same image position (%)", fontsize=7, labelpad=2)
ax.tick_params(axis="y", labelsize=6.5)
ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1.6)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("a", loc="left", fontweight="bold", fontsize=9, pad=2, x=-0.19)
fig.savefig(os.path.join(HERE, "fig_halo_all4.pdf"), dpi=300)
fig.savefig(os.path.join(HERE, "fig_halo_all4_preview.png"), dpi=200, facecolor="white")
print("ok")
