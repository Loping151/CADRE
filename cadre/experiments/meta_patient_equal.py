"""Patient-equal sensitivity for the metadata increment (reviewer-requested).

Lesion-weighted macro-F1 can overweight high-burden patients, since patient-level
context features are appended to every lesion and high-burden patients contribute more
lesions. This recomputes the size+organ+pmeta increment over size under patient-equal
weighting (each patient weighted by 1/n_lesions so all patients count equally) and reports
both weightings with patient cluster-bootstrap CIs. Same feature construction and OOF
protocol as meta_pipeline_stats. Run: python -m cadre.experiments.meta_patient_equal
"""
from __future__ import annotations
import os, json
import numpy as np
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix
from cadre.experiments.meta_discovery import onehot
from cadre.experiments.meta_pipeline import patient_meta
from cadre.experiments.meta_pipeline_stats import oof_preds, ORGAN_VOCAB, patient_boot_idx

LBL = [0, 1, 2, 3]


def mf1(y, p, idx=None, w=None):
    if idx is not None:
        y, p = y[idx], p[idx]
        w = None if w is None else w[idx]
    return f1_score(y, p, labels=LBL, average="macro", sample_weight=w, zero_division=0)


def main():
    n_boot = int(os.environ.get("NBOOT", "1000"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xs = _size_matrix(rd)
    Xo = onehot([r["organ"] for r in rd], ORGAN_VOCAB)
    Xp = patient_meta(rd, pdv)
    Xom = np.hstack([Xs, Xo, Xp])
    # patient-equal weights: each patient contributes total weight 1 (1/n_lesions per lesion)
    up, cnt = np.unique(pdv, return_counts=True)
    cmap = dict(zip(up, cnt))
    w = np.array([1.0 / cmap[p] for p in pdv])

    Ps = oof_preds(Xs, yd, pdv)
    Pm = oof_preds(Xom, yd, pdv)
    lw = mf1(yd, Pm) - mf1(yd, Ps)
    pe = mf1(yd, Pm, w=w) - mf1(yd, Ps, w=w)
    print(f"dev={len(rd)} lesions / {len(up)} patients  NBOOT={n_boot}")
    print(f"  lesion-weighted increment (size -> size+organ+pmeta): {lw:+.4f}")
    print(f"  patient-equal  increment:                              {pe:+.4f}")

    rng = np.random.RandomState(0)
    lw_b, pe_b = [], []
    for _ in range(n_boot):
        bi = patient_boot_idx(pdv, rng)
        lw_b.append(mf1(yd, Pm, bi) - mf1(yd, Ps, bi))
        pe_b.append(mf1(yd, Pm, bi, w) - mf1(yd, Ps, bi, w))

    def ci(a):
        return (round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4))
    print(f"  lesion-weighted 95% CI {ci(lw_b)}")
    print(f"  patient-equal   95% CI {ci(pe_b)}  "
          f"-> {'excludes zero' if ci(pe_b)[0] > 0 else 'includes zero'}")

    out = dict(n_boot=n_boot, lesion_weighted_inc=round(float(lw), 4), lesion_weighted_ci=ci(lw_b),
               patient_equal_inc=round(float(pe), 4), patient_equal_ci=ci(pe_b))
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_patient_equal.json"), "w"), indent=2)
    print("Saved: results/meta_patient_equal.json")


if __name__ == "__main__":
    main()
