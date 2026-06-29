"""Patient-level bootstrap CI for the experiment-A k=8 increment.

Resamples patients (with relabeled group ids) and recomputes the
(size+emb) - size increment distribution to obtain a 95% CI. This is a
bootstrap-of-CV: the estimand is the variability of the increment under this CV
procedure.
Usage: python discovery/exp_increment_ci.py [encoder] [pca_k]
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
from cadre.core.data import load_bl_only


def _size(recs): return np.array([[np.log1p(r["vol_ml"]), np.log1p(r["diam_mm"])] for r in recs], np.float64)
def _emb(recs): return np.stack([r["emb"].astype(np.float64) for r in recs])


def _lr(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(sc.transform(Xtr), ytr)
    return f1_score(yte, m.predict(sc.transform(Xte)), labels=[0,1,2,3], average="macro", zero_division=0)


def increment(Xs, Xe, y, groups, pca_k):
    k = min(5, len(np.unique(groups)))
    if k < 2: return float("nan")
    gkf = GroupKFold(n_splits=k); bs, ag = [], []
    for tr, te in gkf.split(Xs, y, groups):
        kk = min(pca_k, Xe.shape[1], len(tr)-1)
        pca = PCA(n_components=kk, random_state=0).fit(Xe[tr])
        Pd, Pt = pca.transform(Xe[tr]), pca.transform(Xe[te])
        bs.append(_lr(Xs[tr], y[tr], Xs[te], y[te]))
        ag.append(_lr(np.hstack([Xs[tr],Pd]), y[tr], np.hstack([Xs[te],Pt]), y[te]))
    return float(np.mean(ag) - np.mean(bs))


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_boot = int(os.environ.get("NBOOT", "200"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]; yd, pdv = y[dev], pid[dev]
    Xs, Xe = _size(rd), _emb(rd)
    obs = increment(Xs, Xe, yd, pdv, pca_k)
    print(f"encoder={enc} pca_k={pca_k} observed increment={obs:+.4f}  bootstrap N={n_boot}")

    rng = np.random.RandomState(0)
    uniq = np.unique(pdv); by = {p: np.where(pdv==p)[0] for p in uniq}
    boots = []
    for b in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([by[p] for p in pick])
        gg = np.concatenate([np.full(len(by[p]), i) for i,p in enumerate(pick)])  # relabel group ids
        try:
            boots.append(increment(Xs[idx], Xe[idx], yd[idx], gg, pca_k))
        except Exception:
            pass
    boots = np.array([b for b in boots if np.isfinite(b)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    frac_pos = (boots > 0).mean()
    print(f"  increment 95% CI = [{lo:+.4f}, {hi:+.4f}]  mean={boots.mean():+.4f}")
    print(f"  fraction of bootstraps with increment>0 = {frac_pos:.3f}")
    print(f"  → increment {'CI excludes 0, robustly positive' if lo>0 else 'CI includes 0, borderline'}")
    json.dump(dict(encoder=enc, pca_k=pca_k, observed=round(obs,4),
                   ci_lo=round(float(lo),4), ci_hi=round(float(hi),4),
                   frac_positive=round(float(frac_pos),3), n_boot=len(boots)),
              open(os.path.join(RESULTS_DIR,f"increment_ci_{enc}_pca{pca_k}.json"),"w"), indent=2)
    print(f"Saved: results/increment_ci_{enc}_pca{pca_k}.json")


if __name__ == "__main__":
    main()
