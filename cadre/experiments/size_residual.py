"""Size-residualized embedding increment.

residual.py augments a size baseline by jointly fitting PCA(emb) on top of it,
but emb may encode volume-driven appearance (large lesions look different), so
even with the size scalar in the baseline the leading PCA directions can align
with size, leaving the increment potentially "size in disguise". This
experiment first regresses each emb dimension on [log_vol, log_diam] within the
fold and takes the residual (removing the linearly size-predictable part), then
runs PCA on the residual and measures its increment over the size baseline.
  - A residualized increment near zero confirms a size-in-disguise effect.
  - A still-significant increment is evidence of signal beyond linear size.

Same setup as residual.py (baseline/CV/within-patient null); the only
difference is that emb is residualized within the fold first. The residual
regression and PCA are fit on the training fold only to prevent leakage.
Usage: python -m cadre.experiments.size_residual ctfm 8
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import (
    _size_matrix, _emb_matrix, _cv_macrof1, within_patient_shuffle_rows,
)


def _residualize(Xsize_tr, Xemb_tr, Xsize_te, Xemb_te):
    """Within-fold multi-output linear regression of emb on size (fit on
    train); returns size-residualized emb for train and test."""
    lr = LinearRegression().fit(Xsize_tr, Xemb_tr)
    return Xemb_tr - lr.predict(Xsize_tr), Xemb_te - lr.predict(Xsize_te)


def _cv_resid_pca(Xsize, Xemb, y, groups, pca_k, n_splits=5):
    """Patient-grouped CV macro-F1 of size + PCA(size-residualized emb). The
    residual regression, PCA, and scaler are all fit within the fold."""
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(Xsize, y, groups):
        rtr, rte = _residualize(Xsize[tr], Xemb[tr], Xsize[te], Xemb[te])
        kk = min(pca_k, rtr.shape[1], len(tr) - 1)
        pca = PCA(n_components=kk, random_state=0).fit(rtr)
        Ztr = np.hstack([Xsize[tr], pca.transform(rtr)])
        Zte = np.hstack([Xsize[te], pca.transform(rte)])
        sc = StandardScaler().fit(Ztr)
        m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        m.fit(sc.transform(Ztr), y[tr])
        yp = m.predict(sc.transform(Zte))
        f1s.append(f1_score(y[te], yp, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_perm = int(os.environ.get("NPERM", "2000"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd); Xemb = _emb_matrix(rd)
    print(f"encoder={enc} pca_k={pca_k} dev={len(rd)} lesions/{len(set(pdv))} patients emb_dim={Xemb.shape[1]} NPERM={n_perm}")

    base = _cv_macrof1(Xsize, yd, pdv)
    aug = _cv_resid_pca(Xsize, Xemb, yd, pdv, pca_k)
    delta = aug - base
    print(f"  size-only                    macroF1 = {base:.4f}")
    print(f"  size + PCA{pca_k}(size-residualized emb)  macroF1 = {aug:.4f}")
    print(f"  RESIDUALIZED INCREMENT (aug-base) = {delta:+.4f}")

    rng = np.random.RandomState(0)
    ge = 0; null_deltas = []
    for _ in range(n_perm):
        Xperm = within_patient_shuffle_rows(Xemb, pdv, rng)
        d = _cv_resid_pca(Xsize, Xperm, yd, pdv, pca_k) - base
        null_deltas.append(d)
        if d >= delta:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(null_deltas)
    print(f"  null delta: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  residualized increment permutation p = {p:.4f}  → size-residual emb {'**still has**' if p<0.05 else 'has no'} significant increment over size")
    print(f"  interpretation: {'significant residual increment → not pure size in disguise; signal beyond linear size' if p<0.05 else 'non-significant residual increment → the original +0.0228 is most likely size in disguise (linear)'}")

    out = dict(encoder=enc, pca_k=pca_k, n_dev=len(rd), n_perm=n_perm,
               size_only=round(base, 4), size_plus_residemb=round(aug, 4),
               residualized_increment=round(delta, 4), perm_p=round(p, 4),
               null_mean=round(float(nd.mean()), 4))
    json.dump(out, open(os.path.join(RESULTS_DIR, f"size_residual_{enc}_pca{pca_k}.json"), "w"), indent=2)
    print(f"Saved: results/size_residual_{enc}_pca{pca_k}.json")


if __name__ == "__main__":
    main()
