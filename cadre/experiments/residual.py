"""Experiment A: test whether the embedding adds incremental prediction over
size (the caveat being "not no signal, but a single scalar is undetectable").

Design (nested increment + within-patient permutation null):
  baseline model  = LR on [log_vol, log_diam]              (size only)
  augmented model = LR on [log_vol, log_diam, PCA_k(emb)]  (size + reduced full embedding)
  metric = patient-grouped 5-fold CV macro-F1. delta = aug - base.
  null: shuffle emb rows within patients (breaks emb<->fate, keeps size<->fate),
    then recompute delta_null.
  If observed delta is not significantly > 0 -> the embedding adds no increment
  over size -> a strict version of the paradox (full embedding, not a single scalar).

This is stronger than run_discovery's single scalar: it uses the PCA_k-dim full
embedding to ask whether a multidimensional embedding carries fate signal beyond
size. PCA is fit within the training fold only (prevents leakage).
Usage: python discovery/exp_residual.py [encoder] [pca_k]
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only, FATES


def _size_matrix(recs):
    return np.array([[np.log1p(r["vol_ml"]), np.log1p(r["diam_mm"])] for r in recs], np.float64)


def _emb_matrix(recs):
    return np.stack([r["emb"].astype(np.float64) for r in recs])


def _cv_macrof1(X, y, groups, n_splits=5):
    """Multi-feature LR, patient-grouped CV, in-fold standardization. Returns mean macro-F1."""
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        m.fit(sc.transform(X[tr]), y[tr])
        yp = m.predict(sc.transform(X[te]))
        f1s.append(f1_score(y[te], yp, labels=[0,1,2,3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def _cv_macrof1_with_pca(Xsize, Xemb, y, groups, pca_k, n_splits=5):
    """CV for size + PCA(emb). Both PCA and scaler are fit within the training fold (prevents leakage)."""
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(Xsize, y, groups):
        # in-fold PCA(emb)
        kk = min(pca_k, Xemb.shape[1], len(tr) - 1)
        pca = PCA(n_components=kk, random_state=0).fit(Xemb[tr])
        Ztr = np.hstack([Xsize[tr], pca.transform(Xemb[tr])])
        Zte = np.hstack([Xsize[te], pca.transform(Xemb[te])])
        sc = StandardScaler().fit(Ztr)
        m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        m.fit(sc.transform(Ztr), y[tr])
        yp = m.predict(sc.transform(Zte))
        f1s.append(f1_score(y[te], yp, labels=[0,1,2,3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def within_patient_shuffle_rows(Xemb, groups, rng):
    """Shuffle emb rows within each patient: permute a patient's emb rows while leaving size/fate fixed."""
    out = Xemb.copy()
    for p in np.unique(groups):
        idx = np.where(groups == p)[0]
        out[idx] = Xemb[idx][rng.permutation(len(idx))]
    return out


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    n_perm = int(os.environ.get("NPERM", "300"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd); Xemb = _emb_matrix(rd)
    print(f"encoder={enc} pca_k={pca_k} dev={len(rd)} lesions/{len(set(pdv))} patients emb_dim={Xemb.shape[1]}")

    base = _cv_macrof1(Xsize, yd, pdv)
    aug = _cv_macrof1_with_pca(Xsize, Xemb, yd, pdv, pca_k)
    # emb-PCA only: empty size matrix + in-fold PCA(emb), no leakage
    emb_only = _cv_macrof1_with_pca(np.zeros((len(rd), 0)), Xemb, yd, pdv, pca_k)
    delta = aug - base
    print(f"  size-only         macroF1 = {base:.4f}")
    print(f"  size + PCA{pca_k}(emb)  macroF1 = {aug:.4f}")
    print(f"  emb-PCA only      macroF1 = {emb_only:.4f}")
    print(f"  INCREMENT (aug-base) = {delta:+.4f}")

    # null from shuffling emb rows within patients
    rng = np.random.RandomState(0)
    ge = 0; null_deltas = []
    for _ in range(n_perm):
        Xperm = within_patient_shuffle_rows(Xemb, pdv, rng)
        aug_n = _cv_macrof1_with_pca(Xsize, Xperm, yd, pdv, pca_k)
        d = aug_n - base
        null_deltas.append(d)
        if d >= delta:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(null_deltas)
    print(f"  null dist delta: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  increment permutation p = {p:.4f}  → embedding {'has **significant**' if p<0.05 else 'has no significant'} increment over size")

    out = dict(encoder=enc, pca_k=pca_k, n_dev=len(rd), n_perm=n_perm,
               size_only=round(base,4), size_plus_emb=round(aug,4),
               emb_pca_only=round(emb_only,4), increment=round(delta,4),
               perm_p=round(p,4), null_mean=round(float(nd.mean()),4))
    os.makedirs(os.path.join(RESULTS_DIR), exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS_DIR,f"residual_{enc}_pca{pca_k}.json"),"w"), indent=2)
    print(f"saved: results/residual_{enc}_pca{pca_k}.json")


if __name__ == "__main__":
    main()
