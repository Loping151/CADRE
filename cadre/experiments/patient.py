"""Experiment F: patient-level response prediction -- embedding aggregation vs
patient-level tumor burden (secondary endpoint).

Patient-level response (analogous to a patient endpoint in pathology biomarker
discovery):
  response = ttv_fu / ttv_bl (total tumor volume ratio), 3 classes:
  shrink (<0.7) / stable ([0.7, 1.3]) / grow (>1.3).
Aggregation: mean-pool a patient's BL lesion embeddings into a patient-level
embedding.
Test: baseline = LR[log_ttv_bl, n_bl] vs aug = LR[+PCA_k(patient embedding)],
  5-fold CV macro-F1, bootstrap CI (resampling patients). Asks whether the
  embedding adds increment over patient-level size/burden.
Note: N=273 dev patients is small, so conclusions are necessarily weak and
positioned as exploratory. Aggregation mean/max is toggled by AGG.
Usage: python discovery/exp_patient.py [encoder] [pca_k]
"""
from __future__ import annotations
import os, sys, json, csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR, CACHE_DIR
from cadre.core.data import load_bl_only

GROW, SHRINK = 1.3, 0.7


def patient_response_label(ttv_bl, ttv_fu):
    r = ttv_fu / max(ttv_bl, 1e-6)
    return 0 if r < SHRINK else (2 if r > GROW else 1)  # shrink/stable/grow


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    pca_k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    # patient-level metadata
    prows = {r["pid"]: r for r in csv.DictReader(open(os.path.join(CACHE_DIR,"patients.csv")))}
    # lesion embeddings (BL) -> mean-pool per patient
    recs, y, pid, split = load_bl_only(enc)
    emb_by_pid = {}
    for r, p in zip(recs, pid):
        emb_by_pid.setdefault(p, []).append(r["emb"].astype(np.float64))
    agg = os.environ.get("AGG", "mean")  # mean/max aggregation sensitivity (avoid concluding from mean-pool alone)
    def pool(embs):
        a = np.stack(embs)
        return a.max(0) if agg == "max" else a.mean(0)
    rows = []
    for p, embs in emb_by_pid.items():
        pr = prows.get(p)
        if pr is None or not pr["ttv_bl"] or not pr["ttv_fu"]: continue
        tb, tf = float(pr["ttv_bl"]), float(pr["ttv_fu"])
        if tb <= 0: continue
        rows.append(dict(pid=p, split=pr["split"],
                         meta=np.array([np.log1p(tb), float(pr["n_bl"])]),
                         emb=pool(embs), y=patient_response_label(tb, tf)))
    dev = [r for r in rows if r["split"] != "test"]
    Xm = np.stack([r["meta"] for r in dev]); Xe = np.stack([r["emb"] for r in dev])
    yy = np.array([r["y"] for r in dev])
    print(f"encoder={enc} pca_k={pca_k} dev patients={len(dev)} (small N!) emb_dim={Xe.shape[1]}")
    print(f"  response distribution: shrink={int((yy==0).sum())} stable={int((yy==1).sum())} grow={int((yy==2).sum())}")

    def cv(Xm_, Xe_, k, y_=None):
        """y_ follows the resampling (pass yy[idx] for bootstrap) instead of using the global yy."""
        yloc = yy if y_ is None else y_
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        f1s = []
        for tr, te in skf.split(Xm_, yloc):
            if Xe_ is None:
                Ztr, Zte = Xm_[tr], Xm_[te]
            else:
                kk = min(k, Xe_.shape[1], len(tr)-1)
                pca = PCA(n_components=kk, random_state=0).fit(Xe_[tr])
                Ztr = np.hstack([Xm_[tr], pca.transform(Xe_[tr])])
                Zte = np.hstack([Xm_[te], pca.transform(Xe_[te])])
            sc = StandardScaler().fit(Ztr)
            m = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0).fit(sc.transform(Ztr), yloc[tr])
            f1s.append(f1_score(yloc[te], m.predict(sc.transform(Zte)), labels=[0,1,2], average="macro", zero_division=0))
        return float(np.mean(f1s))

    maj = np.bincount(yy).argmax()
    maj_f1 = f1_score(yy, np.full_like(yy, maj), labels=[0,1,2], average="macro", zero_division=0)
    base = cv(Xm, None, 0)
    aug = cv(Xm, Xe, pca_k)
    obs_inc = aug - base
    print(f"  majority      macroF1 = {maj_f1:.4f}")
    print(f"  size/burden(2d) macroF1 = {base:.4f}")
    print(f"  +PCA{pca_k}(emb)   macroF1 = {aug:.4f}  increment={obs_inc:+.4f}")

    # permutation test: shuffle aggregated embedding <-> response at patient level (patients are independent units, freely exchangeable)
    n_perm = int(os.environ.get("NPERM", "499"))
    rng = np.random.RandomState(0); ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(Xe))
        if cv(Xm, Xe[perm], pca_k) - base >= obs_inc:
            ge += 1
    perm_p = (ge + 1) / (n_perm + 1)
    # bootstrap CI: resample patients (yy follows the resampling, yy[idx])
    n_boot = int(os.environ.get("NBOOT", "200")); boots = []
    for _ in range(n_boot):
        idx = rng.choice(len(Xe), len(Xe), replace=True)
        try:
            boots.append(cv(Xm[idx], Xe[idx], pca_k, y_=yy[idx]) - cv(Xm[idx], None, 0, y_=yy[idx]))
        except Exception:
            pass
    boots = np.array([b for b in boots if np.isfinite(b)])
    lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) else (float("nan"),)*2
    print(f"  increment permutation p = {perm_p:.4f}  95% CI = [{lo:+.4f},{hi:+.4f}]")
    print(f"  → patient-level N={len(dev)} is small, {'increment CI excludes 0' if lo>0 else 'CI includes 0/borderline'}, exploratory")

    json.dump(dict(encoder=enc, pca_k=pca_k, n_dev=len(dev), majority=round(float(maj_f1),4),
                   size_only=round(base,4), size_emb=round(aug,4), increment=round(obs_inc,4),
                   perm_p=round(perm_p,4), ci_lo=round(float(lo),4), ci_hi=round(float(hi),4)),
              open(os.path.join(RESULTS_DIR,f"patient_{enc}_pca{pca_k}.json"),"w"), indent=2)
    print(f"saved: results/patient_{enc}_pca{pca_k}.json")


if __name__ == "__main__":
    main()
