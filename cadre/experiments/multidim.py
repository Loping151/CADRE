"""Compare multi-dimensional embeddings vs a single scalar vs size for fate prediction.

Side-by-side macro-F1 for 4-class fate prediction under patient-grouped 5-fold CV:
  (1) majority             - lower-bound anchor
  (2) size [logvol, logdiam]
  (3) emb single scalar (L2 norm)
  (4) emb multi-dim PCA-k (in-fold)   - full embedding reduced
  (5) emb full (standardized, no PCA)
  (6) size + emb multi-dim
Tests whether going from a single scalar (3) to multi-dimensional (4/5)
substantially improves the embedding's fate-prediction power. If the
multi-dimensional variants only match the single scalar and both are far below
size, the embedding carries no fate signal (rather than the scalar being too weak).

PCA/scaler are fit in-fold to avoid leakage.
Usage: python -m cadre.experiments.multidim [encoder]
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


def cv_macrof1(make_Xtr_Xte, y, groups, n_splits=5):
    """Generic CV: make_Xtr_Xte(tr_idx, te_idx) -> (Xtr, Xte) builds features in-fold to avoid leakage."""
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(np.zeros(len(y)), y, groups):
        Xtr, Xte = make_Xtr_Xte(tr, te)
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        m.fit(sc.transform(Xtr), y[tr])
        yp = m.predict(sc.transform(Xte))
        f1s.append(f1_score(y[te], yp, labels=[0,1,2,3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    n = len(rd)
    Xsize = np.array([[np.log1p(r["vol_ml"]), np.log1p(r["diam_mm"])] for r in rd], np.float64)
    Xemb = np.stack([r["emb"].astype(np.float64) for r in rd])
    Xscalar = np.linalg.norm(Xemb, axis=1, keepdims=True)  # emb L2 norm (single scalar)
    print(f"encoder={enc} dev={n} lesions/{len(set(pdv))} patients emb_dim={Xemb.shape[1]}")

    maj = np.bincount(yd, minlength=4).argmax()
    maj_f1 = f1_score(yd, np.full_like(yd, maj), labels=[0,1,2,3], average="macro", zero_division=0)

    def mk_fixed(X):
        return lambda tr, te: (X[tr], X[te])
    def mk_pca(Xbase, Xe, k):
        def f(tr, te):
            kk = min(k, Xe.shape[1], len(tr)-1)
            pca = PCA(n_components=kk, random_state=0).fit(Xe[tr])
            Ztr = np.hstack([Xbase[tr], pca.transform(Xe[tr])]) if Xbase.shape[1] else pca.transform(Xe[tr])
            Zte = np.hstack([Xbase[te], pca.transform(Xe[te])]) if Xbase.shape[1] else pca.transform(Xe[te])
            return Ztr, Zte
        return f

    empty = np.zeros((n,0))
    configs = {
        "majority": None,
        "size(2d)": mk_fixed(Xsize),
        "emb_scalar(L2)": mk_fixed(Xscalar),
        "emb_pca8": mk_pca(empty, Xemb, 8),
        "emb_pca32": mk_pca(empty, Xemb, 32),
        "emb_full": mk_fixed(Xemb),
        "size+emb_pca32": mk_pca(Xsize, Xemb, 32),
    }
    res = {}
    print(f"  {'config':>16}  macroF1")
    print(f"  {'majority':>16}  {maj_f1:.4f}")
    res["majority"] = round(float(maj_f1),4)
    for name, mk in configs.items():
        if mk is None: continue
        f1 = cv_macrof1(mk, yd, pdv)
        res[name] = round(f1,4)
        print(f"  {name:>16}  {f1:.4f}")

    os.makedirs(os.path.join(RESULTS_DIR), exist_ok=True)
    json.dump(dict(encoder=enc, n_dev=n, results=res),
              open(os.path.join(RESULTS_DIR,f"multidim_{enc}.json"),"w"), indent=2)
    print(f"saved: results/multidim_{enc}.json")
    print("\nReading: if emb_pca/full ≈ emb_scalar and both << size → multi-dim also carries no fate signal (not the scalar's fault);"
          "\n      size+emb ≈ size → embedding adds no increment over size.")


if __name__ == "__main__":
    main()
