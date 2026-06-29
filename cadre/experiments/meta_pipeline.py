"""Strengthen the pipeline with metadata features (organ + patient-level context).

Adds organ (lesion-level) and patient-level context meta (imaging-derived).
Compares patient-grouped CV macro-F1 and locked held-out test to see how the
metadata enhancement improves over size / size+imaging:
  size                          baseline
  size+organ                    organ effect
  size+organ+pmeta              full metadata enhancement
  size+ctfm(PCA8)               imaging-embedding reference
  size+organ+pmeta+ctfm         whether metadata and imaging are complementary

Patient-level meta (computed from all of a patient's BL lesions, available at
inference time, no fate leakage):
  log total burden / log lesion count / organ diversity / log mean volume /
  log volume std (heterogeneity) / lesion's share of total burden / lesion vs the
  patient's largest lesion / within-patient volume rank (the last three vary
  within a patient).
BL ROI. Usage: python -m cadre.experiments.meta_pipeline
"""
from __future__ import annotations
import os, json
import numpy as np
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, _cv_macrof1, _cv_macrof1_with_pca
from cadre.experiments.meta_discovery import onehot


def patient_meta(recs, pid):
    by = defaultdict(list)
    for i in range(len(recs)):
        by[pid[i]].append(i)
    M = np.zeros((len(recs), 8), np.float64)
    for p, idxs in by.items():
        vols = np.array([recs[i]["vol_ml"] for i in idxs], float)
        orgs = set(recs[i]["organ"] for i in idxs)
        total = vols.sum(); n = len(idxs); vmax = vols.max()
        for i in idxs:
            v = recs[i]["vol_ml"]
            M[i] = [np.log1p(total), np.log1p(n), len(orgs), np.log1p(vols.mean()),
                    float(np.std(np.log1p(vols))), v / total if total > 0 else 0.0,
                    v / vmax if vmax > 0 else 0.0, float((vols < v).mean())]
    return M


def heldout_macrof1(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return f1_score(yte, m.predict(sc.transform(Xte)), labels=[0,1,2,3], average="macro", zero_division=0)


def main():
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"; te = split == "test"
    rd = [recs[i] for i in np.where(dev)[0]]; rt = [recs[i] for i in np.where(te)[0]]
    yd, pdv = y[dev], pid[dev]; yt, pdt = y[te], pid[te]

    Xs_d, Xs_t = _size_matrix(rd), _size_matrix(rt)
    org_top = [o for o, _ in Counter([r["organ"] for r in rd]).most_common(10)]
    vocab = org_top + ["__other__"]
    Xo_d = onehot([r["organ"] for r in rd], vocab); Xo_t = onehot([r["organ"] for r in rt], vocab)
    Xp_d = patient_meta(rd, pdv); Xp_t = patient_meta(rt, pdt)
    emb_d = np.stack([rd[i]["emb"].astype(np.float64) for i in range(len(rd))])

    base = _cv_macrof1(Xs_d, yd, pdv)
    print(f"meta pipeline dev={len(rd)} lesions/{len(set(pdv))} patients  test={len(rt)} lesions/{len(set(pdt))} patients")
    print(f"  {'feature':<26} {'dev CV macroF1':>14} {'inc':>9} {'held-out test':>14}")

    configs = [
        ("size",                      Xs_d, Xs_t, False),
        ("size+organ",                np.hstack([Xs_d, Xo_d]), np.hstack([Xs_t, Xo_t]), False),
        ("size+organ+pmeta",          np.hstack([Xs_d, Xo_d, Xp_d]), np.hstack([Xs_t, Xo_t, Xp_t]), False),
        ("size+pmeta",                np.hstack([Xs_d, Xp_d]), np.hstack([Xs_t, Xp_t]), False),
        ("size+ctfm(PCA8)",           Xs_d, Xs_t, True),
        ("size+organ+pmeta+ctfm",     np.hstack([Xs_d, Xo_d, Xp_d]), None, True),
    ]
    res = {}
    for name, Xd, Xt, pca in configs:
        if pca:
            cv = _cv_macrof1_with_pca(Xd, emb_d, yd, pdv, 8)
            ho = float("nan")
        else:
            cv = _cv_macrof1(Xd, yd, pdv); ho = heldout_macrof1(Xd, yd, Xt, yt)
        res[name] = dict(cv=round(cv, 4), inc=round(cv - base, 4), heldout=round(ho, 4) if ho == ho else None)
        print(f"  {name:<26} {cv:>14.4f} {cv-base:>+9.4f} {('  '+format(ho,'.4f')) if ho==ho else '      —':>14}")

    # held-out for size baseline ref
    ho_base = heldout_macrof1(Xs_d, yd, Xs_t, yt)
    print(f"\n  (held-out size baseline = {ho_base:.4f}; test is directional only; main conclusion relies on dev CV + patient bootstrap)")
    print(f"  → meta enhancement (size+organ+pmeta) dev increment {res['size+organ+pmeta']['inc']:+.4f}, "
          f"held-out {res['size+organ+pmeta']['heldout']} vs size {ho_base:.4f}")
    json.dump(dict(size_base=round(base,4), heldout_size=round(ho_base,4), configs=res),
              open(os.path.join(RESULTS_DIR, "meta_pipeline.json"), "w"), indent=2, ensure_ascii=False)
    print("Saved: results/meta_pipeline.json")


if __name__ == "__main__":
    main()
