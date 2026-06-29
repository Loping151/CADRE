"""Size-independent increment from unpooled spatial CT-FM features, with
high-dimensional controls.

ctfm_spatial = 2048 dims derived from the pre-pooling (512,8,8,4) CT-FM map:
  cols   0:512  avg      global mean (= original ctfm after pooling)
  cols 512:1024 std      spatial heterogeneity (texture proxy)
  cols1024:1536 max      spatial peak (local strong response)
  cols1536:2048 rimcore  core-vs-rim contrast
Global pooling keeps only avg; std/max/rimcore are the spatial structure that
pooling discards. Do they carry fate signal beyond avg, on top of size?

Higher-dimensional inputs can gain spuriously from more variance directions
under within-fold PCA, so controls are required:
  - avg(512)        reference (same setup as the original increment)
  - spatial(1536)   pure spatial structure (std+max+rimcore), no avg
  - full(2048)      avg + spatial
  - rand-512/2048   same-dim random Gaussian (no signal) -> null baseline for
                    high-dim PCA chance gain
All share one k, one size baseline, one within-patient permutation null, and
are compared element-wise. BL ROI only (no FU/outcome).
Usage: python -m cadre.experiments.spatial_discovery 16
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import (
    _size_matrix, _cv_macrof1, _cv_macrof1_with_pca, within_patient_shuffle_rows,
)


def increment_and_p(Xsize, Xemb, y, pid, k, base, n_perm, rng):
    """Increment of a single representation over size, plus within-patient
    permutation p."""
    aug = _cv_macrof1_with_pca(Xsize, Xemb, y, pid, k)
    delta = aug - base
    ge = 0; nd = []
    for _ in range(n_perm):
        Xp = within_patient_shuffle_rows(Xemb, pid, rng)
        d = _cv_macrof1_with_pca(Xsize, Xp, y, pid, k) - base
        nd.append(d)
        if d >= delta:
            ge += 1
    return dict(aug=round(aug, 4), increment=round(delta, 4),
                perm_p=round((ge + 1) / (n_perm + 1), 4),
                null_mean=round(float(np.mean(nd)), 4))


def main():
    pca_k = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    n_perm = int(os.environ.get("NPERM", "299"))
    recs, y, pid, split = load_bl_only("ctfm_spatial")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    X = np.stack([recs[i]["emb"].astype(np.float64) for i in range(len(recs))])[dev]
    assert X.shape[1] == 2048, f"expected 2048-dim ctfm_spatial, got {X.shape[1]}"
    Xsize = _size_matrix(rd)
    base = _cv_macrof1(Xsize, yd, pdv)
    rng = np.random.RandomState(0)
    print(f"ctfm_spatial 2048-dim  dev={len(rd)} lesions/{len(set(pdv))} patients  pca_k={pca_k} NPERM={n_perm}")
    print(f"  size-only baseline macroF1 = {base:.4f}  (single 512-avg historical increment = +0.0228)")

    blocks = {
        "avg_512":     X[:, 0:512],
        "spatial_1536": X[:, 512:2048],          # std+max+rimcore, no avg
        "full_2048":   X,
        "rand_512":    np.random.RandomState(1).randn(len(rd), 512),
        "rand_2048":   np.random.RandomState(2).randn(len(rd), 2048),
    }
    res = {}
    for name, Xb in blocks.items():
        r = increment_and_p(Xsize, np.asarray(Xb, np.float64), yd, pdv, pca_k, base, n_perm,
                            np.random.RandomState(0))
        res[name] = r
        star = "*" if r["perm_p"] < 0.05 else " "
        print(f"  {name:<13} inc={r['increment']:+.4f}{star}  p={r['perm_p']:.4f}  (null_mean={r['null_mean']:+.4f})")

    sp = res["spatial_1536"]["increment"]; av = res["avg_512"]["increment"]
    rc = res["rand_2048"]["increment"]
    print(f"\n  Reading: pure spatial increment {sp:+.4f} vs avg {av:+.4f} vs same-dim random {rc:+.4f}")
    verdict = ("spatial structure above avg and beats random control → supports 'pooling washed out useful signal'"
               if (sp > av and res['spatial_1536']['perm_p'] < 0.05 and sp > rc + 0.005)
               else "spatial structure not clearly above avg / random control → does not support a representation bottleneck")
    print(f"  → {verdict}")

    out = dict(pca_k=pca_k, n_perm=n_perm, size_only=round(base, 4),
               baseline_512avg_hist=0.0228, blocks=res, verdict=verdict)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"spatial_discovery_k{pca_k}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"saved: results/spatial_discovery_k{pca_k}.json")


if __name__ == "__main__":
    main()
