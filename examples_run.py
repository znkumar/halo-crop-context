"""Candidate example images for the halo figure. Runs halo_visualisation's 24-crop display
protocol unchanged on its 140 candidates, keeps the 16 with the largest near-far effect, and
saves their arrays plus a contact sheet to choose from."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_visualisation as hv

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = sys.argv[1] if len(sys.argv) > 1 else "dinov2_vits14"
import torch
hv._MODEL[0] = torch.hub.load("facebookresearch/dinov2", NAME, pretrained=True, verbose=False).to(hv.DEVICE).eval().half()
rng = np.random.default_rng(0)
recs = []
for iid in hv.val_ids():
    if len(recs) >= hv.N_CANDIDATES:
        break
    r = hv.measure(iid, rng)
    if r is not None:
        recs.append(r)
baseline = hv.crop_position_baseline(recs)
for r in recs:
    hv.condition(r, baseline)
ranked = sorted([r for r in recs if np.isfinite(r["effect"])], key=lambda r: -r["effect"])[:16]
out = {}
fig, axes = plt.subplots(4, 8, figsize=(20, 10))
for k, r in enumerate(ranked):
    ys, xs = np.nonzero(r["fg"])
    out[f"{k}_image"] = r["image"]
    for key in ("rgb", "fg", "bg", "map", "dist"):
        out[f"{k}_{key}"] = r[key]
    out[f"{k}_effect"] = r["effect"]
    a = axes[k // 4][2 * (k % 4)]; b = axes[k // 4][2 * (k % 4) + 1]
    a.imshow(r["rgb"]); a.contour(r["fg"].astype(float), levels=[0.5], colors="#31d2e0", linewidths=1)
    a.set_title(f"#{k} {r['image']} eff {r['effect']:+.3f}\narea {r['fg'].mean():.2f} c=({xs.mean()/448:.2f},{ys.mean()/448:.2f})", fontsize=8)
    cond = np.where(r["bg"], r["map"], np.nan); lim = np.nanpercentile(np.abs(cond), 96)
    b.imshow(hv.smooth(cond), cmap="RdBu_r", vmin=-lim, vmax=lim)
    for ax in (a, b):
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(os.path.join(HERE, "runs", f"examples_sheet_{NAME}.png"), dpi=60)
np.savez_compressed(os.path.join(HERE, "runs", f"examples_{NAME}.npz"), **out)
print("ok")
