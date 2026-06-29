"""Experiment R (block 2): mask-aware (lesion-mask-weighted) pooling vs
centroid-crop global pooling -- which recovers more size-independent signal?

ctfm_masked is CT-FM pooled with lesion-mask weighting into [avg|std|max]x512
= 1536 (see src/extract_masked.py). Key control (must match dimensionality):
masked_avg = ctfm_masked[:,0:512] vs the centroid-crop ctfm (512), with the
same PCA-k, same size baseline and same within-patient permutation null. This
cleanly answers whether focusing on the lesion itself (rather than averaging in
surrounding tissue) can beat the historical +0.0228 of centroid-crop avg.

Also reports masked_full (1536, incl. std/max) and the masked_std/max blocks to
see whether the heterogeneity/peak of mask weighting adds anything. The two
encoders are aligned element-wise (same manifest); pid+y+split are all checked
before concatenation/comparison. BL ROI only.
Usage: python -m cadre.experiments.masked_compare [pca_k]
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, _cv_macrof1
from cadre.experiments.spatial_discovery import increment_and_p


def main():
    pca_k = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_perm = int(os.environ.get("NPERM", "299"))
    rm, y, pid, split = load_bl_only("ctfm_masked")
    rc, y2, p2, s2 = load_bl_only("ctfm")
    assert (np.array_equal(pid, p2) and np.array_equal(y, y2) and np.array_equal(split, s2)), \
        "ctfm_masked not aligned with ctfm (pid/y/split)"
    dev = split != "test"
    rd = [rc[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    masked = np.stack([rm[i]["emb"].astype(np.float64) for i in range(len(rm))])[dev]  # 1536
    centroid_avg = np.stack([rc[i]["emb"].astype(np.float64) for i in range(len(rc))])[dev]  # 512
    base = _cv_macrof1(Xsize, yd, pdv)
    print(f"masked comparison dev={len(rd)} lesions/{len(set(pdv))} patients  pca_k={pca_k} NPERM={n_perm}")
    print(f"  size-only baseline = {base:.4f}  (centroid-crop avg historical increment = +0.0228)")

    blocks = {
        "centroid_avg(512)": centroid_avg,            # control: original ctfm
        "masked_avg(512)":   masked[:, 0:512],        # key: mask-weighted avg, same dimensionality
        "masked_std(512)":   masked[:, 512:1024],
        "masked_max(512)":   masked[:, 1024:1536],
        "masked_full(1536)": masked,
    }
    res = {}
    for name, Xb in blocks.items():
        r = increment_and_p(Xsize, np.asarray(Xb, np.float64), yd, pdv, pca_k, base, n_perm,
                            np.random.RandomState(0))
        res[name] = r
        star = "*" if r["perm_p"] < 0.05 else " "
        print(f"  {name:<18} inc={r['increment']:+.4f}{star}  p={r['perm_p']:.4f}  (null_mean={r['null_mean']:+.4f})")

    ca = res["centroid_avg(512)"]["increment"]; ma = res["masked_avg(512)"]["increment"]
    print(f"\n  key comparison: masked_avg {ma:+.4f} vs centroid_avg {ca:+.4f}  (same 512-dim/same k/same null)")
    verdict = ("mask-weighted avg clearly beats centroid-crop avg → focusing on the lesion recovers more signal"
               if ma > ca + 0.005 and res["masked_avg(512)"]["perm_p"] < 0.05
               else "mask-weighted avg does not clearly beat centroid-crop avg → focusing on the lesion recovers no extra signal")
    print(f"  → {verdict}")

    out = dict(pca_k=pca_k, n_perm=n_perm, size_only=round(base, 4),
               baseline_centroid_hist=0.0228, blocks=res, verdict=verdict)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"masked_compare_k{pca_k}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"saved: results/masked_compare_k{pca_k}.json")


if __name__ == "__main__":
    main()
