"""Fig. 1: depth profile of the halo for four DINOv2 backbones.
Top: image-level mean near-minus-far instability with 95% image-bootstrap bands.
Bottom: pooled token AUROC for ranking near above far background.
Reads fig_code/runs/depth_stats.json (written by fig_code/depth_stats.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "..", "runs", "depth_stats.json")))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
STYLE = [("dinov2_vits14", "ViT-S/14", "#2a78d6", "-", 1.8),
         ("dinov2_vits14_reg", "ViT-S/14 + reg", "#2a78d6", "--", 1.2),
         ("dinov2_vitb14", "ViT-B/14", "#e08a1e", "-", 1.2),
         ("dinov2_vitb14_reg", "ViT-B/14 + reg", "#e08a1e", "--", 1.2)]
fig, (a, b) = plt.subplots(2, 1, figsize=(3.33, 3.0), sharex=True,
                           gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
x = np.arange(1, 13)
for name, lab, col, ls, lw in STYLE:
    if name not in S:
        continue
    B = S[name]["blocks"]
    d = np.array([B[str(k)]["img_diff"] for k in x]); ci = np.array([B[str(k)]["img_diff_ci"] for k in x])
    a.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0)
    a.plot(x, d, ls, color=col, lw=lw, label=lab)
    b.plot(x, [B[str(k)]["auroc"] for k in x], ls, color=col, lw=lw)
a.axhline(0, color="black", lw=0.6, ls=":"); b.axhline(0.5, color="black", lw=0.6, ls=":")
a.set_ylabel("near $-$ far instability"); b.set_ylabel("AUROC, near vs far")
b.set_xlabel("block"); b.set_xticks(x)
a.legend(fontsize=6.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.2)
for ax in (a, b):
    ax.tick_params(labelsize=7)
fig.savefig(os.path.join(HERE, "fig_depth.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(HERE, "fig_depth_preview.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("ok")
