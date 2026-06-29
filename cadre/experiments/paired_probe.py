"""Experiment P: full-vs-avg paired test (removes PCA-rank contamination).

spatial_discovery uses PCA-k, where which channel looks strongest flips with k
(rank contamination). This experiment instead uses a non-PCA linear probe with
fixed L2 regularization (no rank selection) and a paired null:

  Hold avg (global average pooling, cols 0:512) fixed and shuffle only the
  spatial channels (std/max/rimcore, cols 512:2048) within patients, testing
  whether size+full CV macro-F1 significantly exceeds size+avg.

  T_obs  = CV(size+full) - CV(size+avg)
           observed gain from the spatial channels
  T_null = CV(size + [avg, within-patient-shuffled spatial]) - CV(size+avg)
           null: spatial channels carry no within-patient signal
  p = (#{T_null >= T_obs} + 1) / (n + 1)

The fixed-C LR uses no PCA; the dimensionality difference is absorbed by the
paired null (full_shuf is also 2048-dim there). BL ROIs only.
Usage: python -m cadre.experiments.paired_probe [C]
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, within_patient_shuffle_rows


def cv_probe(X, y, groups, C, n_splits=5):
    """Fixed-L2 LR multi-feature probe, patient-grouped CV macro-F1, in-fold standardization (prevents leakage)."""
    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        m.fit(sc.transform(X[tr]), y[tr])
        yp = m.predict(sc.transform(X[te]))
        f1s.append(f1_score(y[te], yp, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    n_perm = int(os.environ.get("NPERM", "499"))
    recs, y, pid, split = load_bl_only("ctfm_spatial")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    E = np.stack([recs[i]["emb"].astype(np.float64) for i in range(len(recs))])[dev]
    avg, spatial = E[:, 0:512], E[:, 512:2048]
    print(f"ctfm_spatial paired probe dev={len(rd)} lesions/{len(set(pdv))} patients  C={C}  NPERM={n_perm}")

    base = cv_probe(Xsize, yd, pdv, C)
    cv_avg = cv_probe(np.hstack([Xsize, avg]), yd, pdv, C)
    cv_full = cv_probe(np.hstack([Xsize, avg, spatial]), yd, pdv, C)
    cv_spatial = cv_probe(np.hstack([Xsize, spatial]), yd, pdv, C)
    print(f"  size                 macroF1 = {base:.4f}")
    print(f"  size+avg(512)        macroF1 = {cv_avg:.4f}  (inc {cv_avg-base:+.4f})")
    print(f"  size+spatial(1536)   macroF1 = {cv_spatial:.4f}  (inc {cv_spatial-base:+.4f})")
    print(f"  size+full(2048)      macroF1 = {cv_full:.4f}  (inc {cv_full-base:+.4f})")
    T_obs = cv_full - cv_avg
    print(f"  T_obs = full − avg = {T_obs:+.4f}  (gain from spatial channels over avg)")

    # paired null: hold avg fixed, shuffle only spatial within patients
    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        sp_shuf = within_patient_shuffle_rows(spatial, pdv, rng)
        t = cv_probe(np.hstack([Xsize, avg, sp_shuf]), yd, pdv, C) - cv_avg
        nd.append(t)
        if t >= T_obs:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(nd)
    print(f"  paired null dist: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  paired permutation p = {p:.4f}  → spatial channels over avg {'**have**' if p<0.05 else 'have no'} significant gain")
    verdict = ("unpooled spatial channels add significant signal over avg → supports representation bottleneck (pooling erases recoverable signal)"
               if p < 0.05 and T_obs > 0 else
               "unpooled spatial channels add no significant gain over avg → does not support 'CT-FM coarse spatial beats avg'")
    print(f"  → {verdict}")

    out = dict(C=C, n_perm=n_perm, size=round(base, 4), size_avg=round(cv_avg, 4),
               size_spatial=round(cv_spatial, 4), size_full=round(cv_full, 4),
               T_obs=round(T_obs, 4), paired_p=round(p, 4), null_mean=round(float(nd.mean()), 4),
               verdict=verdict)
    json.dump(out, open(os.path.join(RESULTS_DIR, f"paired_probe_C{C}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"Saved: results/paired_probe_C{C}.json")


if __name__ == "__main__":
    main()
