"""Can SuPreM (supervised segmentation) multi-scale rich features add signal
on top of size + CT-FM avg?

CT-FM's 8x8x4 coarse spatial map showed no increment, but that does not rule
out supervised segmentation or finer spatial features. SuPreM is a supervised
pretrained SegResNet (25 organs + 7 tumors); 1120 dims are derived from its
multi-scale unpooled features (see src/extract_suprem_rich.py).

Design:
  - 3-step ladder: size / size+CTFM-avg(512) / size+CTFM-avg+SuPreM-rich(1120)
  - Paired null: shuffle the SuPreM block within patient
    (within_patient_shuffle_rows) while keeping size+CTFM-avg fixed
    -> tests whether SuPreM adds size-independent within-patient signal on top
    of the strongest baseline.
  - 1120 dims is wide for ~600 rows -> main analysis uses within-fold PCA-k=32
    (PCA on the SuPreM block only); a fixed-C LR provides a rank-free control.
  - ctfm and suprem_rich are joined in the same manifest order, with pid/y/split
    verified element-wise before concatenation to guard against silent misalignment.

Usage: python -m cadre.experiments.suprem_probe [pca_k]   (pca_k=0 -> fixed-C LR rank-free)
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


def join_ctfm_suprem():
    """Align ctfm(512 avg) and suprem_rich(1120) in the same manifest order,
    verify element-wise, and return the dev blocks."""
    rc, y, pid, split = load_bl_only("ctfm")
    rs, y2, p2, s2 = load_bl_only("suprem_rich")
    assert (np.array_equal(pid, p2) and np.array_equal(y, y2) and np.array_equal(split, s2)), \
        "ctfm and suprem_rich are not aligned (pid/y/split)"
    dev = split != "test"
    rd = [rc[i] for i in np.where(dev)[0]]
    ctfm = np.stack([rc[i]["emb"].astype(np.float64) for i in range(len(rc))])[dev]
    sup = np.stack([rs[i]["emb"].astype(np.float64) for i in range(len(rs))])[dev]
    return rd, y[dev], pid[dev], ctfm, sup


def main():
    pca_k = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    C = float(os.environ.get("PROBE_C", "0.1"))
    n_perm = int(os.environ.get("NPERM", "299"))
    rd, yd, pdv, ctfm, sup = join_ctfm_suprem()
    Xsize = _size_matrix(rd)
    Xc = np.hstack([Xsize, ctfm])            # strongest baseline block: size + CTFM-avg
    print(f"SuPreM probe dev={len(rd)} lesions/{len(set(pdv))} patients  SuPreM={sup.shape[1]} dims  "
          f"pca_k={pca_k}{' (→fixed-C LR)' if pca_k==0 else ''}  C={C}  NPERM={n_perm}")

    # 3-step ladder
    if pca_k > 0:
        base_size = _cv_macrof1(Xsize, yd, pdv)
        base_c = _cv_macrof1(Xc, yd, pdv)
        full = _cv_macrof1_with_pca(Xc, sup, yd, pdv, pca_k)   # PCA on the SuPreM block only
        def aug_fn(s):  # size + ctfm + PCA(SuPreM) for a given SuPreM block
            return _cv_macrof1_with_pca(Xc, s, yd, pdv, pca_k)
    else:
        base_size = cv_probe(Xsize, yd, pdv, C)
        base_c = cv_probe(Xc, yd, pdv, C)
        full = cv_probe(np.hstack([Xc, sup]), yd, pdv, C)
        def aug_fn(s):
            return cv_probe(np.hstack([Xc, s]), yd, pdv, C)

    print(f"  size                       macroF1 = {base_size:.4f}")
    print(f"  size+CTFM-avg(512)         macroF1 = {base_c:.4f}  (increment {base_c-base_size:+.4f})")
    print(f"  size+CTFM-avg+SuPreM(1120) macroF1 = {full:.4f}  (increment {full-base_c:+.4f} over CTFM)")
    T_obs = full - base_c
    print(f"  T_obs = SuPreM gain over size+CTFM = {T_obs:+.4f}")

    # paired null: shuffle SuPreM block within patient, size+CTFM fixed
    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        s_shuf = within_patient_shuffle_rows(sup, pdv, rng)
        t = aug_fn(s_shuf) - base_c
        nd.append(t)
        if t >= T_obs:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(nd)
    print(f"  paired null: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  paired permutation p = {p:.4f}  → SuPreM {'**has**' if p<0.05 else 'has no'} significant gain over size+CTFM-avg")
    verdict = ("Supervised segmentation multi-scale features add significant signal over the strongest baseline → supports the hypothesis that richer representations break the plateau"
               if p < 0.05 and T_obs > 0 else
               "Supervised segmentation multi-scale features add no significant gain over size+CTFM-avg → the information ceiling is robust on this data")
    print(f"  → {verdict}")

    out = dict(pca_k=pca_k, C=C, n_perm=n_perm, suprem_dim=int(sup.shape[1]),
               size=round(base_size, 4), size_ctfm=round(base_c, 4), size_ctfm_suprem=round(full, 4),
               T_obs=round(T_obs, 4), paired_p=round(p, 4), null_mean=round(float(nd.mean()), 4),
               verdict=verdict)
    tag = f"pca{pca_k}" if pca_k > 0 else f"C{C}"
    json.dump(out, open(os.path.join(RESULTS_DIR, f"suprem_probe_{tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"Saved: results/suprem_probe_{tag}.json")


if __name__ == "__main__":
    main()
