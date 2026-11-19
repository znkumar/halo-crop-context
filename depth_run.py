"""Main crop-context experiment at every block, for one DINOv2 backbone.

Protocol (as in the paper): VOC 2012 val, 448x448, four random patch-aligned 280x280 crops per
image, instability s = 1 - cos(f(p|full), f(p|crop)) on final-norm patch tokens after each block.
Near background: 4-16 px from an object. Far background: >= 64 px.

Saves per-image near/far means at every block, pooled near/far token values (for AUROC), and the
block-5 instability maps with their crop anchors (for the distance profile).

Usage: python depth_run.py <hub_name> [n_images]
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halo_visualisation as hv

name = sys.argv[1]
N_IMG = int(sys.argv[2]) if len(sys.argv) > 2 else 900
N_CROPS = 4
DEV = "cuda"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
os.makedirs(OUT, exist_ok=True)

model = torch.hub.load("facebookresearch/dinov2", name, pretrained=True, verbose=False).to(DEV).eval().half()
NB = len(model.blocks)
G, C, P = hv.GRID, hv.CROP_TOK, hv.PATCH


@torch.no_grad()
def feats(batch, grid):
    """(B, NB, grid, grid, D) unit-norm patch tokens after every block, final norm applied."""
    outs = model.get_intermediate_layers(batch, n=list(range(NB)), reshape=False, norm=True)
    x = torch.stack(outs, 1).float()
    x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
    return x.reshape(batch.shape[0], NB, grid, grid, -1)


rng = np.random.default_rng(0)
ids, near_mean, far_mean, n_near, n_far = [], [], [], [], []
near_vals = [[] for _ in range(NB)]; far_vals = [[] for _ in range(NB)]
maps4, anchors_all, dists, bgs = [], [], [], []
n_valid_obs = 0
t0 = time.time()
for iid in hv.val_ids():
    if len(ids) >= N_IMG:
        break
    x, mask, _ = hv.load(iid)
    st = hv.token_stats(mask)
    if st is None:
        continue
    valid, background, dist, _fg = st
    bg = valid & background
    xg = x.to(DEV).half()
    full = feats(xg[None], G)[0]                                   # (NB, 32, 32, D)
    sel = rng.choice(len(hv.ANCHORS_PX), (N_CROPS, 2))
    anc = [(hv.ANCHORS_PX[a], hv.ANCHORS_PX[b]) for a, b in sel]
    crops = torch.stack([xg[:, ai:ai + hv.CROP_PX, aj:aj + hv.CROP_PX] for ai, aj in anc])
    cf = feats(crops, C)                                           # (4, NB, 20, 20, D)
    s = np.full((N_CROPS, NB, G, G), np.nan, np.float32)
    for k, (ai, aj) in enumerate(anc):
        ti, tj = ai // P, aj // P
        s[k, :, ti:ti + C, tj:tj + C] = (1 - (cf[k] * full[:, ti:ti + C, tj:tj + C]).sum(-1)).cpu().numpy()
    cov = np.isfinite(s[:, 0])                                     # (4, 32, 32) tokens inside each crop
    n_valid_obs += int((cov & valid[None]).sum())
    near = cov & (bg & (dist >= hv.NEAR_LO) & (dist <= hv.NEAR_HI))[None]
    far = cov & (bg & (dist >= hv.FAR_LO))[None]
    nm, fm = np.full(NB, np.nan), np.full(NB, np.nan)
    for b in range(NB):
        sb = s[:, b]
        if near.any():
            nm[b] = sb[near].mean(); near_vals[b].append(sb[near])
        if far.any():
            fm[b] = sb[far].mean(); far_vals[b].append(sb[far])
    ids.append(iid); near_mean.append(nm); far_mean.append(fm)
    n_near.append(int(near.sum())); n_far.append(int(far.sum()))
    maps4.append(s[:, 4].astype(np.float16))                       # index 4 = output of block 5
    anchors_all.append(np.array(anc, np.int16) // P)
    dists.append(dist.astype(np.float32)); bgs.append(bg)
    if len(ids) % 100 == 0:
        print(f"{name}: {len(ids)} images, {time.time() - t0:.0f}s", flush=True)

np.savez_compressed(
    os.path.join(OUT, f"depth_{name}.npz"), ids=np.array(ids), near_mean=np.array(near_mean),
    far_mean=np.array(far_mean), n_near=np.array(n_near), n_far=np.array(n_far),
    near_vals=np.stack([np.concatenate(v) for v in near_vals]).astype(np.float16),
    far_vals=np.stack([np.concatenate(v) for v in far_vals]).astype(np.float16),
    maps5=np.array(maps4), anchors=np.array(anchors_all), dist=np.array(dists), bg=np.array(bgs),
    n_valid_obs=n_valid_obs)
nv, fv = np.concatenate(near_vals[4]), np.concatenate(far_vals[4])
print(f"{name}: done {len(ids)} images | valid obs {n_valid_obs} | near {sum(n_near)} far {sum(n_far)} | "
      f"block 5 pooled near {nv.mean():.3f} far {fv.mean():.3f} ratio {nv.mean() / fv.mean():.2f}")
