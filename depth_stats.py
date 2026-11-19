"""Statistics from depth_run.py outputs. Writes runs/depth_stats.json and prints a summary."""
import json
import os

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
MODELS = ["dinov2_vits14", "dinov2_vits14_reg", "dinov2_vitb14", "dinov2_vitb14_reg"]
BINS = [0, 4, 8, 16, 32, 64, 128, 256]
C = 20


def auroc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


out = {}
for name in MODELS:
    p = os.path.join(RUNS, f"depth_{name}.npz")
    if not os.path.exists(p):
        continue
    d = np.load(p)
    nb = d["near_mean"].shape[1]
    both = np.isfinite(d["near_mean"][:, 0]) & np.isfinite(d["far_mean"][:, 0])
    diff = d["near_mean"][both] - d["far_mean"][both]                    # (n_img, nb)
    row = {"n_images": int(len(d["ids"])), "n_both": int(both.sum()), "n_valid_obs": int(d["n_valid_obs"]),
           "n_near": int(d["n_near"].sum()), "n_far": int(d["n_far"].sum()), "blocks": {}}
    for b in range(nb):
        nv, fv = d["near_vals"][b].astype(np.float32), d["far_vals"][b].astype(np.float32)
        row["blocks"][b + 1] = dict(near=float(nv.mean()), far=float(fv.mean()), ratio=float(nv.mean() / fv.mean()),
                                    auroc=auroc(nv, fv), img_diff=float(diff[:, b].mean()),
                                    img_diff_ci=boot_mean(diff[:, b]),
                                    img_near=float(d["near_mean"][both][:, b].mean()),
                                    img_far=float(d["far_mean"][both][:, b].mean()))
    # sign-flip test at block 5
    rng = np.random.default_rng(1); x = diff[:, 4]
    null = np.abs((x[None] * rng.choice([-1, 1], (10000, len(x)))).mean(1))
    row["signflip_p_block5"] = float((null >= abs(x.mean())).mean())

    if "maps5" not in d.files:
        out[name] = row
        print(name, "no block-5 maps; depth statistics only")
        for b in range(1, nb + 1):
            r = row["blocks"][b]
            print(f"  block {b:2d}: ratio {r['ratio']:.2f} auroc {r['auroc']:.3f} img diff {r['img_diff']:+.3f}")
        continue
    # block-5 maps: crop-position baseline, distance profiles, image-coordinate control
    maps, anc, dist, bg = d["maps5"].astype(np.float32), d["anchors"], d["dist"], d["bg"]
    n = len(maps)
    ci = np.zeros(maps.shape, np.int16); cj = np.zeros(maps.shape, np.int16)
    ti, tj = np.meshgrid(np.arange(C), np.arange(C), indexing="ij")
    for i in range(n):
        for k in range(4):
            fin = np.argwhere(np.isfinite(maps[i, k])); a, b_ = fin.min(0)   # crop anchor = top-left covered token
            ci[i, k, a:a + C, b_:b_ + C] = ti; cj[i, k, a:a + C, b_:b_ + C] = tj
    ok = np.isfinite(maps) & bg[:, None]
    tot = np.zeros((C, C)); cnt = np.zeros((C, C))
    np.add.at(tot, (ci[ok], cj[ok]), maps[ok]); np.add.at(cnt, (ci[ok], cj[ok]), 1)
    base = tot / np.maximum(cnt, 1)
    resid = np.where(ok, maps - base[ci, cj], np.nan)
    with np.errstate(invalid="ignore"):
        img_map = np.nanmean(resid, 1)                                    # (n, 32, 32)
    prof = np.full((n, len(BINS) - 1), np.nan)
    raw_tot = np.zeros(len(BINS) - 1); raw_cnt = np.zeros(len(BINS) - 1)
    for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        sel = (dist >= lo) & (dist < hi) & np.isfinite(img_map)
        for i in range(n):
            if sel[i].sum() >= 3:
                prof[i, j] = img_map[i][sel[i]].mean()
        m = ok & ((dist >= lo) & (dist < hi))[:, None]
        raw_tot[j] = maps[m].sum(); raw_cnt[j] = m.sum()
    row["profile_mean"] = [float(np.nanmean(prof[:, j])) for j in range(prof.shape[1])]
    row["profile_ci"] = [boot_mean(prof[np.isfinite(prof[:, j]), j]) if np.isfinite(prof[:, j]).any() else [float("nan")] * 2 for j in range(prof.shape[1])]
    row["profile_n"] = [int(np.isfinite(prof[:, j]).sum()) for j in range(prof.shape[1])]
    row["raw_profile"] = (raw_tot / raw_cnt).tolist()
    np.save(os.path.join(RUNS, f"profile_{name}.npy"), prof)
    # the same profile after removing a dataset-wide IMAGE-position term instead
    gi0, gj0 = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    GI0 = np.broadcast_to(gi0, maps.shape); GJ0 = np.broadcast_to(gj0, maps.shape)
    t2 = np.zeros((32, 32)); c2 = np.zeros((32, 32))
    np.add.at(t2, (GI0[ok], GJ0[ok]), maps[ok]); np.add.at(c2, (GI0[ok], GJ0[ok]), 1)
    with np.errstate(invalid="ignore"):
        img_map2 = np.nanmean(np.where(ok, maps - (t2 / np.maximum(c2, 1))[GI0, GJ0], np.nan), 1)
    prof2 = np.full((n, len(BINS) - 1), np.nan)
    for j, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:])):
        sel = (dist >= lo) & (dist < hi) & np.isfinite(img_map2)
        for i in range(n):
            if sel[i].sum() >= 3:
                prof2[i, j] = img_map2[i][sel[i]].mean()
    row["profile_img_mean"] = [float(np.nanmean(prof2[:, j])) for j in range(prof2.shape[1])]
    row["profile_img_ci"] = [boot_mean(prof2[np.isfinite(prof2[:, j]), j]) if np.isfinite(prof2[:, j]).any() else [float("nan")] * 2 for j in range(prof2.shape[1])]
    row["mean_instability_block5"] = float(maps[ok].mean())
    np.save(os.path.join(RUNS, f"profile_img_{name}.npy"), prof2)

    # near/far at identical IMAGE-grid coordinates (centre-bias check) and identical CROP coordinates
    near = (dist >= 4) & (dist <= 16); far = dist >= 64

    def matched(coord_i, coord_j, size):
        num = den = w = 0.0; pos = npos = 0
        nt = np.zeros((size, size)); nc = np.zeros((size, size)); ft = np.zeros((size, size)); fc = np.zeros((size, size))
        mn = ok & near[:, None]; mf = ok & far[:, None]
        np.add.at(nt, (coord_i[mn], coord_j[mn]), maps[mn]); np.add.at(nc, (coord_i[mn], coord_j[mn]), 1)
        np.add.at(ft, (coord_i[mf], coord_j[mf]), maps[mf]); np.add.at(fc, (coord_i[mf], coord_j[mf]), 1)
        el = (nc >= 20) & (fc >= 20)
        wgt = np.minimum(nc, fc)[el]
        nm, fm = (nt / np.maximum(nc, 1))[el], (ft / np.maximum(fc, 1))[el]
        return dict(ratio=float((wgt * nm).sum() / (wgt * fm).sum()), frac_positive=float((nm > fm).mean()),
                    n_coords=int(el.sum()))

    gi, gj = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    GI = np.broadcast_to(gi, maps.shape); GJ = np.broadcast_to(gj, maps.shape)
    row["matched_crop_coord"] = matched(ci, cj, C)
    row["matched_image_coord"] = matched(GI, GJ, 32)
    # image-level near-far difference after removing a dataset-wide position term
    def resid_diff(coord_i, coord_j, size):
        t = np.zeros((size, size)); c = np.zeros((size, size))
        np.add.at(t, (coord_i[ok], coord_j[ok]), maps[ok]); np.add.at(c, (coord_i[ok], coord_j[ok]), 1)
        res = np.where(ok, maps - (t / np.maximum(c, 1))[coord_i, coord_j], np.nan)
        dd = []
        for i in range(n):
            a = res[i][:, near[i]]; b2 = res[i][:, far[i]]
            a = a[np.isfinite(a)]; b2 = b2[np.isfinite(b2)]
            if len(a) and len(b2):
                dd.append(a.mean() - b2.mean())
        dd = np.array(dd)
        return dict(diff=float(dd.mean()), ci=boot_mean(dd), n=int(len(dd)))
    row["resid_crop_coord"] = resid_diff(ci, cj, C)
    row["resid_image_coord"] = resid_diff(GI, GJ, 32)
    out[name] = row
    b4 = row["blocks"][4]
    print(f"{name}: n={row['n_images']} both={row['n_both']} obs={row['n_valid_obs']} near={row['n_near']} far={row['n_far']}")
    for b in range(1, nb + 1):
        r = row["blocks"][b]
        print(f"  block {b:2d}: near {r['near']:.3f} far {r['far']:.3f} ratio {r['ratio']:.2f} auroc {r['auroc']:.3f} "
              f"img diff {r['img_diff']:+.3f} [{r['img_diff_ci'][0]:+.3f},{r['img_diff_ci'][1]:+.3f}]")
    print("  raw profile", np.round(row["raw_profile"], 3).tolist(), "| p", row["signflip_p_block5"])
    print("  matched crop coord", row["matched_crop_coord"], "| matched image coord", row["matched_image_coord"])
    print("  resid crop", row["resid_crop_coord"], "| resid image", row["resid_image_coord"])
    print("  profile", np.round(row["profile_mean"], 3).tolist(), row["profile_n"])
    print("  profile (image-position removed)", np.round(row["profile_img_mean"], 4).tolist(), "mean s", round(row["mean_instability_block5"], 3))
json.dump(out, open(os.path.join(RUNS, "depth_stats.json"), "w"), indent=1)
