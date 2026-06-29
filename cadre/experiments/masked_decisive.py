"""Experiment R (block 2, decisive): does mask-aware avg add an increment on top
of size + standard ctfm (i.e. beyond the standard representation)?

masked_compare showed mask-weighted avg is more PCA-robust than centroid-crop
avg and has a larger increment at k>=16, but that is rank-dependent. This
experiment answers the decisive question (rank-free + paired, mirroring the
protocol of suprem_probe.py):

  masked_avg = ctfm_masked[:,0:512] (mask-weighted), centroid = ctfm (512,
  centroid-crop). Q: the paired increment of masked_avg on top of size+centroid
  (shuffle masked_avg within patient, hold size+centroid fixed):
     if significant -> mask weighting captures extra size-independent signal
       that standard ctfm misses (supports "better feature extraction helps")
     if not significant -> masked and centroid are the same signal (masked is
       only more PCA-robust, not new signal)

Two protocols: fixed-C LR (rank-free) + PCA-k=32. Same within-patient null.
BL ROI only.
Usage: python -m cadre.experiments.masked_decisive [pca_k]   (0 -> fixed-C LR)
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import (
    _size_matrix, _cv_macrof1, _cv_macrof1_with_pca, within_patient_shuffle_rows,
)
from cadre.experiments.paired_probe import cv_probe


def main():
    pca_k = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    C = float(os.environ.get("PROBE_C", "0.1"))
    n_perm = int(os.environ.get("NPERM", "299"))
    rm, y, pid, split = load_bl_only("ctfm_masked")
    rc, y2, p2, s2 = load_bl_only("ctfm")
    assert (np.array_equal(pid, p2) and np.array_equal(y, y2) and np.array_equal(split, s2)), \
        "ctfm_masked and ctfm are not aligned"
    dev = split != "test"
    rd = [rc[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    centroid = np.stack([rc[i]["emb"].astype(np.float64) for i in range(len(rc))])[dev]      # 512
    masked = np.stack([rm[i]["emb"].astype(np.float64) for i in range(len(rm))])[dev][:, 0:512]  # masked avg 512
    Xc = np.hstack([Xsize, centroid])   # size + standard ctfm
    print(f"masked decisive dev={len(rd)} lesions/{len(set(pdv))} patients  pca_k={pca_k}{' (→fixed-C)' if pca_k==0 else ''} C={C} NPERM={n_perm}")

    if pca_k > 0:
        base_size = _cv_macrof1(Xsize, yd, pdv)
        base_c = _cv_macrof1(Xc, yd, pdv)
        full = _cv_macrof1_with_pca(Xc, masked, yd, pdv, pca_k)
        aug_fn = lambda m: _cv_macrof1_with_pca(Xc, m, yd, pdv, pca_k)
    else:
        base_size = cv_probe(Xsize, yd, pdv, C)
        base_c = cv_probe(Xc, yd, pdv, C)
        full = cv_probe(np.hstack([Xc, masked]), yd, pdv, C)
        aug_fn = lambda m: cv_probe(np.hstack([Xc, m]), yd, pdv, C)

    print(f"  size                         macroF1 = {base_size:.4f}")
    print(f"  size+ctfm(centroid)          macroF1 = {base_c:.4f}  (increment {base_c-base_size:+.4f})")
    print(f"  size+ctfm+masked_avg         macroF1 = {full:.4f}  (increment {full-base_c:+.4f} over ctfm)")
    T_obs = full - base_c
    print(f"  T_obs = masked_avg gain over size+ctfm = {T_obs:+.4f}")

    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        m_shuf = within_patient_shuffle_rows(masked, pdv, rng)
        t = aug_fn(m_shuf) - base_c
        nd.append(t)
        if t >= T_obs:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(nd)
    print(f"  paired null: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  paired permutation p = {p:.4f}  → mask weighting {'**has**' if p<0.05 else 'has no'} extra signal over standard ctfm")
    verdict = ("Mask-weighted avg still adds significant signal over standard ctfm → better feature extraction (focusing on the lesion) recovers new signal"
               if p < 0.05 and T_obs > 0 else
               "Mask-weighted avg adds no extra signal over standard ctfm → same signal as centroid (only more PCA-robust)")
    print(f"  → {verdict}")

    out = dict(pca_k=pca_k, C=C, n_perm=n_perm, size=round(base_size, 4), size_ctfm=round(base_c, 4),
               size_ctfm_masked=round(full, 4), T_obs=round(T_obs, 4), paired_p=round(p, 4),
               null_mean=round(float(nd.mean()), 4), verdict=verdict)
    tag = f"pca{pca_k}" if pca_k > 0 else f"C{C}"
    json.dump(out, open(os.path.join(RESULTS_DIR, f"masked_decisive_{tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"Saved: results/masked_decisive_{tag}.json")


if __name__ == "__main__":
    main()
