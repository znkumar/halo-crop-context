# Crop-context instability in DINOv2

Code for the paper "Object Context Leaves a Halo: Probing How DINOv2 Background Tokens Depend
on Nearby Objects". It measures how much a patch token changes when the same pixels are encoded
inside the full image and inside a patch-aligned crop, and relates that change to the distance
from the nearest object.

## What is here

| File | Purpose |
| --- | --- |
| `depth_run.py` | Main run. For one backbone, encodes each image and four patch-aligned crops and stores instability at all 12 blocks. |
| `depth_stats.py` | Turns the runs into the numbers in the paper: near/far means, ratios, AUROC, image-level bootstrap intervals, the crop-grid and image-grid matched comparisons, and the distance profiles. Writes `runs/depth_stats.json` and `runs/profile_img_*.npy`. |
| `examples_run.py` | 24-crop maps for the example images in Fig. 2a. |
| `halo_visualisation.py` | Shared data loading, cropping and feature extraction. |
| `figures/make_fig_depth.py` | Fig. 1 (depth profile, four backbones). |
| `figures/make_fig_halo.py` | Fig. 2 (example maps and distance profile). |
| `runs/` | Cached statistics, so both figures can be rebuilt without a GPU. |

## Setup

```bash
python -m pip install -r requirements.txt
export VOC2012_ROOT=/path/to/VOCdevkit/VOC2012
```

`VOC2012_ROOT` must contain `JPEGImages`, `SegmentationClass` and
`ImageSets/Segmentation/val.txt`. DINOv2 weights are downloaded from PyTorch Hub on first use.

## Rebuild the figures from the cached statistics

```bash
python figures/make_fig_depth.py
python figures/make_fig_halo.py
```

## Rerun everything

```bash
for m in dinov2_vits14 dinov2_vits14_reg dinov2_vitb14 dinov2_vitb14_reg; do
  python depth_run.py $m 900
done
python depth_stats.py
python examples_run.py dinov2_vitb14_reg
```

Each `depth_run.py` call takes roughly ten minutes on one consumer GPU.

## Scope

This code reproduces Fig. 1, Fig. 2 and the four-backbone table. The ViT-S/14 controls
(shifted masks, random initialisation, feature norms) and the attention-update analysis were
run from separate notebooks and are not included yet.
