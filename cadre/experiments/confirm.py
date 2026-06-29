"""Experiment A confirmation: (1) test whether the embedding increment survives
after explicitly residualizing size out of the embedding, distinguishing a size
proxy from a size-independent signal; (2) confirm the k=8 increment on the
held-out test set. Focused on pca_k=8 (the experiment-A peak).

Residualization (within-fold, leakage-safe):
  On the training fold, regress each PCA component on [log_vol, log_diam] via
  OLS and take the residual (the part of the embedding that size cannot
  explain). Residualize the test fold with the training-fold coefficients, then
  measure the increment of size + resid_emb vs size. If the increment collapses,
  the embedding fate signal is a size proxy; if it survives, the embedding
  carries size-independent signal.

The held-out test set has only 27 patients, so the increment is noisy and the
test serves only as a directional confirmation.
Usage: python discovery/exp_confirm.py [encoder] [pca_k]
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
from cadre.core.data import load_bl_only, FATES


def _size(recs):
    return np.array([[np.log1p(r["vol_ml"]), np.log1p(r["diam_mm"])] for r in recs], np.float64)

def _emb(recs):
    return np.stack([r["emb"].astype(np.float64) for r in recs])


def _lr_macrof1(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    m.fit(sc.transform(Xtr), ytr)
    yp = m.predict(sc.transform(Xte))
    return f1_score(yte, yp, labels=[0,1,2,3], average="macro", zero_division=0)


def cv_increment_residualized(Xsize, Xemb, y, groups, pca_k, residualize, n_splits=5):
    """CV macro-F1: baseline=size, aug=size+PCA(emb) (optionally with size
    residualization). Returns (base_f1, aug_f1). PCA, residual regression and
    scaler are all fit within each fold."""
    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k)
    bases, augs = [], []
    for tr, te in gkf.split(Xsize, y, groups):
        kk = min(pca_k, Xemb.shape[1], len(tr) - 1)
        pca = PCA(n_components=kk, random_state=0).fit(Xemb[tr])
        Ptr, Pte = pca.transform(Xemb[tr]), pca.transform(Xemb[te])
        if residualize:
            # Within-fold: regress each PCA component on size via OLS, take residual
            reg = LinearRegression().fit(Xsize[tr], Ptr)
            Ptr = Ptr - reg.predict(Xsize[tr])
            Pte = Pte - reg.predict(Xsize[te])
        bases.append(_lr_macrof1(Xsize[tr], y[tr], Xsize[te], y[te]))
        augs.append(_lr_macrof1(np.hstack([Xsize[tr], Ptr]), y[tr],
                                np.hstack([Xsize[te], Pte]), y[te]))
    return float(np.mean(bases)), float(np.mean(augs))


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_perm = int(os.environ.get("NPERM", "199"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]; yd, pdv = y[dev], pid[dev]
    rt = [recs[i] for i in np.where(~dev)[0]]; yt = y[~dev]
    Xs_d, Xe_d = _size(rd), _emb(rd)
    Xs_t, Xe_t = _size(rt), _emb(rt)
    print(f"encoder={enc} pca_k={pca_k} dev={len(rd)}/{len(set(pdv))} patients test={len(rt)}/{len(set(pid[~dev]))} patients\n")

    # (1a) raw increment (control) vs (1b) size-residualized increment
    b0, a0 = cv_increment_residualized(Xs_d, Xe_d, yd, pdv, pca_k, residualize=False)
    b1, a1 = cv_increment_residualized(Xs_d, Xe_d, yd, pdv, pca_k, residualize=True)
    print(f"[dev CV] raw              : size={b0:.4f} size+emb={a0:.4f} increment={a0-b0:+.4f}")
    print(f"[dev CV] size-residualized: size={b1:.4f} size+resid_emb={a1:.4f} increment={a1-b1:+.4f}")
    print(f"  → residualized increment {'**survives** (contains size-independent signal)' if (a1-b1)>0.005 else 'collapses (mainly a size proxy)'}\n")

    # (2) Held-out test confirmation: train baseline/aug on full dev, evaluate once on test
    def fit_full_eval(residualize):
        kk = min(pca_k, Xe_d.shape[1], len(rd)-1)
        pca = PCA(n_components=kk, random_state=0).fit(Xe_d)
        Pd, Pt = pca.transform(Xe_d), pca.transform(Xe_t)
        if residualize:
            reg = LinearRegression().fit(Xs_d, Pd)
            Pd = Pd - reg.predict(Xs_d); Pt = Pt - reg.predict(Xs_t)
        base = _lr_macrof1(Xs_d, yd, Xs_t, yt)
        aug = _lr_macrof1(np.hstack([Xs_d, Pd]), yd, np.hstack([Xs_t, Pt]), yt)
        return base, aug
    tb, ta = fit_full_eval(False)
    tb_r, ta_r = fit_full_eval(True)
    print(f"[held-out test, small N=27 patients, directional] raw              : size={tb:.4f} size+emb={ta:.4f} increment={ta-tb:+.4f}")
    print(f"[held-out test] size-residualized: size={tb_r:.4f} size+resid={ta_r:.4f} increment={ta_r-tb_r:+.4f}")

    out = dict(encoder=enc, pca_k=pca_k,
               dev_raw_increment=round(a0-b0,4), dev_resid_increment=round(a1-b1,4),
               test_raw_increment=round(ta-tb,4), test_resid_increment=round(ta_r-tb_r,4),
               dev_size=round(b0,4), dev_size_emb=round(a0,4))
    json.dump(out, open(os.path.join(RESULTS_DIR,f"confirm_{enc}_pca{pca_k}.json"),"w"), indent=2)
    print(f"\nsaved: results/confirm_{enc}_pca{pca_k}.json")


if __name__ == "__main__":
    main()
