"""Rigorous statistics for the metadata pipeline: patient cluster-bootstrap CIs, paired comparison, and imaging-redundancy / reverse tests.

Estimand: when predicting a BL lesion's fate, all of that patient's BL lesions
are visible (used to compute patient-level meta). If a clinical setting requires
single-lesion independent prediction, patient-meta does not apply; this analysis
assumes all of a patient's BL lesions are visible.

Protocol: patient-grouped 5-fold OOF predictions -> macro-F1; patient
cluster-bootstrap (resampling patients) gives increment CIs and paired-difference
CIs; imaging redundancy = bootstrap CI of the ctfm increment over
size+organ+pmeta (checking whether it falls within [-0.01, 0.01]) plus a
within-patient permutation p; reverse = organ+pmeta increment over size+ctfm
(symmetric evidence). Fixed organ vocabulary to avoid fold leakage.
Usage: python -m cadre.experiments.meta_pipeline_stats
"""
from __future__ import annotations
import os, json
import numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, within_patient_shuffle_rows
from cadre.experiments.meta_discovery import onehot
from cadre.experiments.meta_pipeline import patient_meta

# fixed organ vocabulary (clinical taxonomy; prevents in-fold vocab leakage)
ORGAN_VOCAB = ["Lung", "Lymph node", "Soft tissue / Skin", "Liver", "Others",
               "Skeleton", "unclear", "Spleen", "Adrenals", "CNS", "__other__"]


def oof_preds(Xbase, y, pid, emb=None, pca_k=8, n_splits=5):
    """Per-lesion OOF predictions from patient-grouped CV; if emb is given, in-fold PCA features are appended."""
    preds = np.empty(len(y), int)
    for tr, ho in GroupKFold(n_splits).split(Xbase, y, pid):
        Xtr, Xho = Xbase[tr], Xbase[ho]
        if emb is not None:
            sce = StandardScaler().fit(emb[tr])
            pca = PCA(n_components=min(pca_k, emb.shape[1])).fit(sce.transform(emb[tr]))
            etr = pca.transform(sce.transform(emb[tr])); eho = pca.transform(sce.transform(emb[ho]))
            Xtr = np.hstack([Xtr, etr]); Xho = np.hstack([Xho, eho])
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), y[tr])
        preds[ho] = m.predict(sc.transform(Xho))
    return preds


def mf1(y, preds, idx=None):
    if idx is None:
        return f1_score(y, preds, labels=[0,1,2,3], average="macro", zero_division=0)
    return f1_score(y[idx], preds[idx], labels=[0,1,2,3], average="macro", zero_division=0)


def patient_boot_idx(pid, rng):
    """Resample patients and return the row indices of their lesions (cluster bootstrap)."""
    pats = np.unique(pid)
    by = {p: np.where(pid == p)[0] for p in pats}
    samp = rng.choice(pats, size=len(pats), replace=True)
    return np.concatenate([by[p] for p in samp])


def main():
    n_boot = int(os.environ.get("NBOOT", "1000"))
    n_perm = int(os.environ.get("NPERM", "499"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xs = _size_matrix(rd)
    Xo = onehot([r["organ"] for r in rd], ORGAN_VOCAB)
    Xp = patient_meta(rd, pdv)
    emb = np.stack([rd[i]["emb"].astype(np.float64) for i in range(len(rd))])
    Xom = np.hstack([Xs, Xo, Xp])  # size+organ+pmeta

    # OOF predictions per configuration
    P = {
        "size":             oof_preds(Xs, yd, pdv),
        "size+organ+pmeta": oof_preds(Xom, yd, pdv),
        "size+ctfm":        oof_preds(Xs, yd, pdv, emb=emb),
        "size+om+pmeta+ctfm": oof_preds(Xom, yd, pdv, emb=emb),
    }
    pt = {k: mf1(yd, v) for k, v in P.items()}
    print(f"meta pipeline stats dev={len(rd)} lesions/{len(set(pdv))} patients  NBOOT={n_boot} NPERM={n_perm}")
    for k in P:
        print(f"  {k:<20} OOF macroF1 = {pt[k]:.4f}  (increment {pt[k]-pt['size']:+.4f})")

    # patient cluster-bootstrap: increment CI + paired-difference CI
    rng = np.random.RandomState(0)
    inc_meta, inc_ctfm, paired = [], [], []
    red_inc = []  # ctfm over size+om+pmeta
    rev_inc = []  # om+pmeta over size+ctfm
    for _ in range(n_boot):
        bi = patient_boot_idx(pdv, rng)
        s = mf1(yd, P["size"], bi)
        m = mf1(yd, P["size+organ+pmeta"], bi)
        c = mf1(yd, P["size+ctfm"], bi)
        f = mf1(yd, P["size+om+pmeta+ctfm"], bi)
        inc_meta.append(m - s); inc_ctfm.append(c - s); paired.append((m - s) - (c - s))
        red_inc.append(f - m); rev_inc.append(f - c)
    def ci(a): return (round(float(np.percentile(a,2.5)),4), round(float(np.percentile(a,97.5)),4))
    print(f"\n  increment size+organ+pmeta: {pt['size+organ+pmeta']-pt['size']:+.4f}  95%CI {ci(inc_meta)}")
    print(f"  increment size+ctfm:        {pt['size+ctfm']-pt['size']:+.4f}  95%CI {ci(inc_ctfm)}")
    print(f"  paired diff (meta − ctfm):  {np.mean(paired):+.4f}  95%CI {ci(paired)}  "
          f"→ meta {'significantly stronger than' if np.percentile(paired,2.5)>0 else 'not significantly stronger than'} imaging")
    equiv_delta = 0.01
    red_lo, red_hi = float(np.percentile(red_inc, 2.5)), float(np.percentile(red_inc, 97.5))
    is_equiv = (red_lo > -equiv_delta) and (red_hi < equiv_delta)
    print(f"  redundancy: ctfm increment over size+organ+pmeta {np.mean(red_inc):+.4f}  95%CI {ci(red_inc)}  "
          f"→ {'within equivalence band [-0.01, 0.01] = imaging redundant' if is_equiv else 'outside equivalence band [-0.01, 0.01]'}")
    print(f"  reverse: organ+pmeta increment over size+ctfm {np.mean(rev_inc):+.4f}  95%CI {ci(rev_inc)}")

    # within-patient permutation p for redundancy (ctfm over size+organ+pmeta)
    base_om = mf1(yd, P["size+organ+pmeta"])
    obs_red = mf1(yd, P["size+om+pmeta+ctfm"]) - base_om
    ge = 0
    for _ in range(n_perm):
        embp = within_patient_shuffle_rows(emb, pdv, rng)
        pr = oof_preds(Xom, yd, pdv, emb=embp)
        if (mf1(yd, pr) - base_om) >= obs_red:
            ge += 1
    p_red = (ge + 1) / (n_perm + 1)
    print(f"  redundancy within-patient permutation p (imaging over meta) = {p_red:.4f}  "
          f"→ imaging {'still has' if p_red<0.05 else 'shows no statistically significant'} signal beyond meta")

    out = dict(n_boot=n_boot, n_perm=n_perm, point={k: round(pt[k],4) for k in pt},
               inc_meta_ci=ci(inc_meta), inc_ctfm_ci=ci(inc_ctfm),
               paired_meta_minus_ctfm=round(float(np.mean(paired)),4), paired_ci=ci(paired),
               redundancy_ctfm_over_meta=round(float(np.mean(red_inc)),4), redundancy_ci=ci(red_inc),
               redundancy_perm_p=round(p_red,4), reverse_inc=round(float(np.mean(rev_inc)),4), reverse_ci=ci(rev_inc))
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_pipeline_stats.json"), "w"), indent=2, ensure_ascii=False)
    print("Saved: results/meta_pipeline_stats.json")


if __name__ == "__main__":
    main()
