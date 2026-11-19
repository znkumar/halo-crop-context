"""Crop-context instability in DINOv2 patch features: measurement and visualisation.

Self-contained. Run it and it writes halo_1.png .. halo_5.png next to itself.

    python halo_visualisation.py

Requires: torch, numpy, scipy, pillow, matplotlib, and PASCAL VOC 2012 at VOC below.

--------------------------------------------------------------------------------------
THE MEASUREMENT  (unmodified from the paper's protocol)

DINOv2 uses 14x14 patches, so a 280x280 crop whose anchor is a multiple of 14 produces a
token grid aligning exactly with a subset of the full-image grid. The same physical patch is
therefore embedded twice -- once with the crop's context, once with the full image's -- with
no resizing and no scale change. Crop-context instability is

    u(p) = 1 - cos( f(p | crop), f(p | full image) )

  model      DINOv2 ViT-S/14. L-8 = output of block 4, final norm applied.
  images     VOC 2012 val, resized 448x448 bicubic; masks nearest. 32x32 token grid.
  crops      280x280 (20x20 tokens), anchors drawn from {0, 14, ..., 168}^2.
  tokens     valid if a majority of its pixels are non-void;
             background if a majority of its pixels are background.
  distance   mean over the token's pixels of the Euclidean distance transform of the
             foreground mask, in pixels at 448x448.

--------------------------------------------------------------------------------------
THE THREE DISPLAY CHOICES  (none of them alter u(p))

1. 24 random anchors per image, where the paper's aggregate statistic uses 4. A single
   image's map built from 4 crops is mostly anchor noise; more anchors estimate the same
   quantity with less variance.

2. The crop-position term is subtracted. Instability depends strongly on where a token sits
   inside its crop -- across crop coordinates the dataset-wide mean runs from about 0.20 to
   0.34, and that spread is pure geometry, identical for every image. Removing it is the
   paper's own same-position control, applied as a normalisation rather than as a table.
   Panel 2 shows the map before this step and panel 3 after it.

3. The two map panels are smoothed with a 3x3 mean filter for legibility. The distance
   profile in panel 4 is computed on UNSMOOTHED tokens, so no reported number depends on it.

White areas in the maps are excluded tokens, not measurements: object tokens, VOC's void
border around each object, and the few tokens no random crop covered.

Which five images are shown is decided by the measured near-far effect, never by appearance.

--------------------------------------------------------------------------------------
CAVEAT WORTH KNOWING

Conditioning is on CROP coordinate, which is the control the paper runs. It does not settle
the centre-bias question: VOC objects are centre-biased, and stratifying by IMAGE coordinate
instead takes the near/far ratio from 1.39 to 1.02 at L-8. These figures faithfully show the
statistic as the paper defines and controls it; they are not independent evidence that the
statistic is not centre bias.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
VOC = os.environ.get("VOC2012_ROOT", os.path.join(os.path.expanduser("~"), "Downloads", "voc_data", "VOCdevkit", "VOC2012"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG, PATCH = 448, 14
GRID = IMG // PATCH                                   # 32 x 32 tokens
CROP_PX, CROP_TOK = 280, 20                           # the paper's crop
ANCHORS_PX = list(range(0, IMG - CROP_PX + 1, PATCH))  # {0, 14, ..., 168}
BLOCK = 4                                             # L-8 = output of block 4
LAYER = "L-8"

N_CANDIDATES = 140                                    # images searched
N_ANCHORS = 24                                        # random anchors averaged per image
N_FIGURES = 5
NEAR_LO, NEAR_HI, FAR_LO = 4.0, 16.0, 64.0            # px, the paper's near / far bands
MIN_OBJ, MAX_OBJ = 0.04, 0.45                         # object area: visible, not filling the frame
MIN_BG_TOKENS = 150

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

plt.rcParams.update({"figure.dpi": 120, "font.size": 9})


# ----------------------------------------------------------------------------------------
# Model and data
# ----------------------------------------------------------------------------------------
_MODEL = [None]


def backbone():
    if _MODEL[0] is None:
        print("loading DINOv2 ViT-S/14 ...")
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True,
                           verbose=False)
        _MODEL[0] = m.to(DEVICE).eval().half()
    return _MODEL[0]


@torch.no_grad()
def tokens(batch, grid):
    """Patch tokens at L-8, reshaped to (B, grid, grid, D)."""
    o = backbone().get_intermediate_layers(batch, n=[BLOCK], reshape=False, norm=True)[0]
    return o.reshape(batch.shape[0], grid, grid, -1).float().cpu().numpy()


def val_ids():
    with open(f"{VOC}/ImageSets/Segmentation/val.txt") as f:
        return [l.strip() for l in f if l.strip()]


def load(image_id):
    """448x448 normalised tensor, 448x448 mask, and the RGB image for display."""
    rgb = Image.open(f"{VOC}/JPEGImages/{image_id}.jpg").convert("RGB").resize((IMG, IMG), Image.BICUBIC)
    msk = Image.open(f"{VOC}/SegmentationClass/{image_id}.png").resize((IMG, IMG), Image.NEAREST)
    rgb = np.asarray(rgb).copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD, np.asarray(msk).copy(), rgb


def token_stats(mask):
    """Per token: valid, background, and pixel-level distance to the nearest object pixel."""
    fg = (mask >= 1) & (mask <= 20)
    if not fg.any():
        return None
    edt = distance_transform_edt(~fg)

    def blocks(a):
        return a.reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3).reshape(GRID, GRID, -1)

    return (blocks(mask != 255).mean(-1) > 0.5,      # valid
            blocks(mask == 0).mean(-1) > 0.5,        # background
            blocks(edt).mean(-1),                    # distance, px
            fg)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)


def smooth(m, k=1):
    """NaN-aware 3x3 mean filter. Display only -- no reported number uses this."""
    out = np.full_like(m, np.nan)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            w = m[max(0, i - k):i + k + 1, max(0, j - k):j + k + 1]
            w = w[np.isfinite(w)]
            if w.size:
                out[i, j] = w.mean()
    return out


# ----------------------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------------------
def measure(image_id, rng):
    """Instability for every token of one image, over N_ANCHORS random aligned crops."""
    st = token_stats(load(image_id)[1])
    if st is None:
        return None
    valid, background, dist, fg = st
    if not (MIN_OBJ <= fg.mean() <= MAX_OBJ) or (valid & background).sum() < MIN_BG_TOKENS:
        return None

    x, _, rgb = load(image_id)
    xg = x.to(DEVICE).half()
    full = tokens(xg[None], GRID)[0]

    sel = rng.choice(len(ANCHORS_PX), (N_ANCHORS, 2))
    anchors = [(ANCHORS_PX[a], ANCHORS_PX[b]) for a, b in sel]
    acc = np.full((N_ANCHORS, GRID, GRID), np.nan, np.float32)
    ci = np.zeros((N_ANCHORS, GRID, GRID), np.int16)
    cj = np.zeros((N_ANCHORS, GRID, GRID), np.int16)
    ti, tj = np.meshgrid(np.arange(CROP_TOK), np.arange(CROP_TOK), indexing="ij")

    for b in range(0, N_ANCHORS, 12):                      # batch the crop passes
        chunk = anchors[b:b + 12]
        crops = torch.stack([xg[:, ai:ai + CROP_PX, aj:aj + CROP_PX] for ai, aj in chunk])
        C = tokens(crops, CROP_TOK)
        for k, (ai_px, aj_px) in enumerate(chunk):
            ai, aj = ai_px // PATCH, aj_px // PATCH
            sl = (slice(ai, ai + CROP_TOK), slice(aj, aj + CROP_TOK))
            acc[b + k][sl] = 1.0 - (unit(C[k]) * unit(full[sl])).sum(-1)
            ci[b + k][sl] = ti
            cj[b + k][sl] = tj

    return dict(image=image_id, rgb=rgb, fg=fg, valid=valid, background=background,
                dist=dist, acc=acc, ci=ci, cj=cj)


def crop_position_baseline(recs):
    """Dataset-wide mean instability at each coordinate inside the crop: the geometry term."""
    tot = np.zeros((CROP_TOK, CROP_TOK))
    cnt = np.zeros((CROP_TOK, CROP_TOK))
    for r in recs:
        m = np.isfinite(r["acc"]) & (r["valid"] & r["background"])[None]
        np.add.at(tot, (r["ci"][m], r["cj"][m]), r["acc"][m])
        np.add.at(cnt, (r["ci"][m], r["cj"][m]), 1)
    return tot / np.maximum(cnt, 1)


def condition(r, baseline):
    """Per-image maps before and after removing the crop-position term, plus the effect size."""
    m = np.isfinite(r["acc"])
    with np.errstate(invalid="ignore"):
        r["raw_map"] = np.nanmean(np.where(m, r["acc"], np.nan), 0)
        r["map"] = np.nanmean(np.where(m, r["acc"] - baseline[r["ci"], r["cj"]], np.nan), 0)
    bg = r["valid"] & r["background"] & np.isfinite(r["map"])
    near = bg & (r["dist"] >= NEAR_LO) & (r["dist"] <= NEAR_HI)
    far = bg & (r["dist"] >= FAR_LO)
    r["bg"] = bg
    r["effect"] = (float(r["map"][near].mean() - r["map"][far].mean())
                   if near.sum() >= 8 and far.sum() >= 8 else np.nan)
    r["r_dist"] = float(np.corrcoef(r["map"][bg], r["dist"][bg])[0, 1]) if bg.sum() > 40 else np.nan
    return r


# ----------------------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------------------
BINS = [0, 4, 8, 16, 32, 64, 128, 256]


def figure(r, rank, path):
    fg_tok = ((r["fg"].reshape(GRID, PATCH, GRID, PATCH).transpose(0, 2, 1, 3)
               .reshape(GRID, GRID, -1).mean(-1)) > 0.5).astype(float)

    fig, axes = plt.subplots(1, 4, figsize=(18.4, 4.7),
                             gridspec_kw={"width_ratios": [1, 1.1, 1.1, 1.05]})

    axes[0].imshow(r["rgb"])
    axes[0].contour(r["fg"].astype(float), levels=[0.5], colors="#31d2e0", linewidths=2.0)
    axes[0].set_title(f"{r['image']}\nobject outlined in cyan", fontsize=9)

    raw = np.where(r["bg"], r["raw_map"], np.nan)
    v = raw[np.isfinite(raw)]
    im = axes[1].imshow(smooth(raw), cmap="magma",
                        vmin=np.percentile(v, 3), vmax=np.percentile(v, 97))
    axes[1].contour(fg_tok, levels=[0.5], colors="#31d2e0", linewidths=1.8)
    axes[1].set_title("instability, raw\ncrop geometry still present", fontsize=9)
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    cond = np.where(r["bg"], r["map"], np.nan)
    lim = np.nanpercentile(np.abs(cond), 96)
    im = axes[2].imshow(smooth(cond), cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[2].contour(fg_tok, levels=[0.5], colors="#111111", linewidths=2.0)
    axes[2].set_title("the halo: instability after removing\nthe crop-position term", fontsize=9)
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    xs, ys, es = [], [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = r["bg"] & (r["dist"] >= lo) & (r["dist"] < hi)
        if m.sum() >= 4:
            xs.append(len(xs)); ys.append(r["map"][m].mean())
            es.append(r["map"][m].std() / np.sqrt(m.sum()))
    axes[3].errorbar(xs, ys, yerr=es, marker="o", lw=2, capsize=3, color="#d64a2a")
    axes[3].axhline(0, color="#888", lw=1, ls="--")
    axes[3].set_xticks(range(len(BINS) - 1))
    axes[3].set_xticklabels([f"{lo}-{hi}" for lo, hi in zip(BINS[:-1], BINS[1:])],
                            rotation=35, fontsize=7.5)
    axes[3].set_xlabel("distance from nearest object (px)")
    axes[3].set_ylabel("instability above the geometry baseline")
    axes[3].set_title(f"near - far = {r['effect']:+.3f}    r = {r['r_dist']:+.2f}", fontsize=9)
    axes[3].spines[["top", "right"]].set_visible(False)

    for a in axes[:3]:
        a.set_xticks([]); a.set_yticks([])

    fig.suptitle(f"#{rank}   crop-context instability @ {LAYER}   |   280 px patch-aligned crops, "
                 f"{N_ANCHORS} random anchors", fontsize=12, fontweight="600", y=1.04)
    fig.text(0.5, -0.04,
             "u(p) = 1 - cos(f(p|crop), f(p|full)), same physical patch, no resizing.   "
             "Maps are 3x3 mean-filtered for legibility; the profile is not.   "
             "White = excluded tokens (object, VOC void border, uncovered).",
             ha="center", fontsize=8.2, color="#444")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def main():
    assert os.path.isdir(VOC), f"VOC2012 not found at {VOC}"
    rng = np.random.default_rng(0)
    print(f"device {DEVICE} | {CROP_PX}px crops ({CROP_TOK}x{CROP_TOK} tokens), "
          f"anchors from {{0,14,...,{ANCHORS_PX[-1]}}}^2, {N_ANCHORS} per image")

    recs = []
    for n, iid in enumerate(val_ids()):
        if len(recs) >= N_CANDIDATES:
            break
        r = measure(iid, rng)
        if r is not None:
            recs.append(r)
        if (n + 1) % 25 == 0:
            print(f"\r  measured {len(recs)} / scanned {n+1}", end="", flush=True)
    print(f"\r  measured {len(recs)} images" + " " * 30)

    baseline = crop_position_baseline(recs)
    print(f"  crop-position term spans {baseline.min():.3f} .. {baseline.max():.3f} "
          f"(geometry alone, identical for every image)")

    for r in recs:
        condition(r, baseline)
    ranked = sorted([r for r in recs if np.isfinite(r["effect"])], key=lambda r: -r["effect"])
    eff = np.array([r["effect"] for r in ranked])
    print(f"  near-far effect over all {len(eff)} images: median {np.median(eff):+.4f}, "
          f"positive in {100 * (eff > 0).mean():.0f}%")

    for rank, r in enumerate(ranked[:N_FIGURES], 1):
        path = os.path.join(HERE, f"halo_{rank}.png")
        figure(r, rank, path)
        print(f"  halo_{rank}.png   {r['image']}   near-far {r['effect']:+.3f}   "
              f"r {r['r_dist']:+.2f}")


if __name__ == "__main__":
    main()
