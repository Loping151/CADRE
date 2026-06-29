"""Experiment H: what does the size-independent fate increment of the CT-FM
embedding encode? Is it organ information?

The embedding is known to strongly encode organ. Question: does the +0.0228
size-independent increment from experiment A disappear once organ is added?
- inc_size       = LR[size+PCA_k(emb)] - LR[size]              (baseline = size only)
- inc_size_organ = LR[size+organ+PCA_k(emb)] - LR[size+organ]  (baseline includes organ)
If inc_size_organ << inc_size, the size-independent signal is mostly organ.
If the increment survives, the embedding also encodes fate-relevant information
beyond organ. Within-patient permutation of the embedding rows builds the null
(as in experiment A). Leakage-free (all baseline variables).
Usage: python discovery/exp_decode.py [encoder] [pca_k]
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

_ORGANS = ["Others","Lung","Liver","Lymph node","Skeleton","Soft tissue / Skin",
           "Adrenals","Spleen","Kidney","CNS","Heart","unclear"]
_OIDX = {o:i for i,o in enumerate(_ORGANS)}

def _size(recs): return np.array([[np.log1p(r["vol_ml"]),np.log1p(r["diam_mm"])] for r in recs],np.float64)
def _organ_onehot(recs):
    M = np.zeros((len(recs), len(_ORGANS)+1), np.float64)
    for i,r in enumerate(recs): M[i, _OIDX.get(r["organ"], len(_ORGANS))] = 1.0
    return M
def _emb(recs): return np.stack([r["emb"].astype(np.float64) for r in recs])

def _lr(Xtr,ytr,Xte,yte):
    sc=StandardScaler().fit(Xtr)
    m=LogisticRegression(max_iter=1000,class_weight="balanced",C=1.0).fit(sc.transform(Xtr),ytr)
    return f1_score(yte,m.predict(sc.transform(Xte)),labels=[0,1,2,3],average="macro",zero_division=0)

def cv_increment(Xbase, Xemb, y, groups, pca_k):
    """Returns (base_f1, aug_f1): base=LR[Xbase], aug=LR[Xbase+PCA(emb)]. PCA fit within-fold."""
    k=min(5,len(np.unique(groups))); gkf=GroupKFold(n_splits=k); bs,ag=[],[]
    for tr,te in gkf.split(Xbase,y,groups):
        kk=min(pca_k,Xemb.shape[1],len(tr)-1)
        pca=PCA(n_components=kk,random_state=0).fit(Xemb[tr])
        Pd,Pt=pca.transform(Xemb[tr]),pca.transform(Xemb[te])
        bs.append(_lr(Xbase[tr],y[tr],Xbase[te],y[te]))
        ag.append(_lr(np.hstack([Xbase[tr],Pd]),y[tr],np.hstack([Xbase[te],Pt]),y[te]))
    return float(np.mean(bs)),float(np.mean(ag))

def perm_p(Xbase, Xemb, y, groups, pca_k, base, obs_inc, n_perm):
    rng=np.random.RandomState(0); uniq=np.unique(groups); by={p:np.where(groups==p)[0] for p in uniq}; ge=0
    for _ in range(n_perm):
        Xp=Xemb.copy()
        for p in uniq:
            idx=by[p]; Xp[idx]=Xemb[idx][rng.permutation(len(idx))]
        _,ag=cv_increment(Xbase,Xp,y,groups,pca_k)
        if ag-base>=obs_inc: ge+=1
    return (ge+1)/(n_perm+1)

def main():
    enc=sys.argv[1] if len(sys.argv)>1 else "ctfm"
    pca_k=int(sys.argv[2]) if len(sys.argv)>2 else 8
    n_perm=int(os.environ.get("NPERM","199"))
    recs,y,pid,split=load_bl_only(enc)
    dev=split!="test"; rd=[recs[i] for i in np.where(dev)[0]]; yd=y[dev]; pdv=pid[dev]
    Xs=_size(rd); Xo=_organ_onehot(rd); Xe=_emb(rd)
    print(f"encoder={enc} pca_k={pca_k} dev={len(rd)} lesions / {len(set(pdv))} patients")

    # baseline: size only
    b1,a1=cv_increment(Xs,Xe,yd,pdv,pca_k); inc1=a1-b1
    p1=perm_p(Xs,Xe,yd,pdv,pca_k,b1,inc1,n_perm)
    print(f"  [baseline=size]       base={b1:.4f} +emb={a1:.4f} inc={inc1:+.4f} p={p1:.4f}")
    # baseline: size+organ
    Xso=np.hstack([Xs,Xo])
    b2,a2=cv_increment(Xso,Xe,yd,pdv,pca_k); inc2=a2-b2
    p2=perm_p(Xso,Xe,yd,pdv,pca_k,b2,inc2,n_perm)
    print(f"  [baseline=size+organ] base={b2:.4f} +emb={a2:.4f} inc={inc2:+.4f} p={p2:.4f}")
    # Paired permutation: within a single permutation compute both increments and
    # test whether the attenuation Delta = inc1 - inc2 is itself significant.
    # Null: organ does not absorb embedding signal (Delta ~ 0). Delta significantly
    # > 0 means organ does absorb part of the embedding increment.
    obs_delta = inc1 - inc2
    rng2 = np.random.RandomState(1); uniq = np.unique(pdv); by = {p: np.where(pdv==p)[0] for p in uniq}
    ge_d = 0
    for _ in range(n_perm):
        Xp = Xe.copy()
        for p in uniq:
            idx = by[p]; Xp[idx] = Xe[idx][rng2.permutation(len(idx))]
        _, a1n = cv_increment(Xs, Xp, yd, pdv, pca_k)
        _, a2n = cv_increment(Xso, Xp, yd, pdv, pca_k)
        if (a1n - b1) - (a2n - b2) >= obs_delta:
            ge_d += 1
    p_delta = (ge_d + 1) / (n_perm + 1)
    print(f"\n  interpretation (paired permutation): increment {inc1:+.4f} (size) → {inc2:+.4f} (size+organ)")
    print(f"  attenuation Δ={obs_delta:+.4f} paired permutation p={p_delta:.4f}")
    print(f"  → organ {'significantly absorbs the embedding increment (Δ significant)' if p_delta<0.05 else 'absorption not significant (Δ n.s.; attenuation may be a baseline-complexity artifact)'}")

    json.dump(dict(encoder=enc,pca_k=pca_k,
                   inc_size_base=round(inc1,4),p_size=round(p1,4),
                   inc_sizeorgan_base=round(inc2,4),p_sizeorgan=round(p2,4),
                   base_size=round(b1,4),base_sizeorgan=round(b2,4),
                   delta=round(obs_delta,4),p_delta_paired=round(p_delta,4)),
              open(os.path.join(RESULTS_DIR,f"decode_{enc}_pca{pca_k}.json"),"w"),indent=2)
    print(f"saved: results/decode_{enc}_pca{pca_k}.json")

if __name__=="__main__":
    main()
