"""Validate organ as a genuine size-independent finding: held-out, imaging-independence, and per-organ effects.

Three tests:
  (1) Held-out: LRs fit on dev (size / size+organ) compared by macro-F1 on the
      locked test set, confirming generalization.
  (2) Beyond-embedding: whether organ still adds increment over size+CT-FM
      embedding (within-patient null), distinguishing "organ is information the
      imaging did not encode" from "organ is redundant with the embedding".
  (3) Per-organ effect: each organ's fate tendency relative to baseline in the
      (size+organ) multiclass LR, giving an interpretable direction (e.g.
      Skeleton rarely disappears, CNS almost always disappears).
BL ROI. Usage: python -m cadre.experiments.meta_validate
"""
from __future__ import annotations
import os, json
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, _cv_macrof1, within_patient_shuffle_rows
from cadre.experiments.meta_discovery import onehot, increment_p


def main():
    n_perm = int(os.environ.get("NPERM", "499"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"; te = split == "test"
    rd = [recs[i] for i in np.where(dev)[0]]; rt = [recs[i] for i in np.where(te)[0]]
    yd, pdv = y[dev], pid[dev]; yt = y[te]
    Xs_d = _size_matrix(rd); Xs_t = _size_matrix(rt)
    organs_d = [r["organ"] for r in rd]; organs_t = [r["organ"] for r in rt]
    top = [o for o, _ in Counter(organs_d).most_common(10)]
    vocab = top + ["__other__"]
    Xo_d = onehot(organs_d, vocab); Xo_t = onehot(organs_t, vocab)
    emb_d = np.stack([rd[i]["emb"].astype(np.float64) for i in range(len(rd))])

    # (1) held-out
    def heldout(Xtr, Xte):
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), yd)
        return f1_score(yt, m.predict(sc.transform(Xte)), labels=[0,1,2,3], average="macro", zero_division=0)
    ho_size = heldout(Xs_d, Xs_t)
    ho_org = heldout(np.hstack([Xs_d, Xo_d]), np.hstack([Xs_t, Xo_t]))
    print(f"(1) held-out(test={len(rt)} lesions): size={ho_size:.4f}  size+organ={ho_org:.4f}  Δ={ho_org-ho_size:+.4f}")

    # (2) beyond embedding (organ over size+ctfm, emb compressed to PCA8 to match the probe protocol)
    from cadre.experiments.residual import _cv_macrof1_with_pca
    base_se = _cv_macrof1_with_pca(Xs_d, emb_d, yd, pdv, 8)  # size + PCA8(ctfm)
    aug = _cv_macrof1_with_pca(np.hstack([Xs_d, Xo_d]), emb_d, yd, pdv, 8)  # + organ
    delta = aug - base_se
    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        Xp = within_patient_shuffle_rows(Xo_d, pdv, rng)
        d = _cv_macrof1_with_pca(np.hstack([Xs_d, Xp]), emb_d, yd, pdv, 8) - base_se
        nd.append(d)
        if d >= delta: ge += 1
    p_be = (ge + 1) / (n_perm + 1)
    print(f"(2) beyond-embedding: size+ctfm={base_se:.4f}  +organ={aug:.4f}  inc={delta:+.4f}  "
          f"within-patient p={p_be:.4f}  ({'has' if p_be<0.05 else 'no'} new signal independent of imaging)")

    # (3) per-organ fate tendency (read organ coefficient direction from the size+organ multiclass LR)
    sc = StandardScaler().fit(np.hstack([Xs_d, Xo_d]))
    m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(np.hstack([Xs_d, Xo_d])), yd)
    FATES = ["stable","shrink","grow","disappear"]
    coef = m.coef_  # (4 classes, 2+11)
    org_coef = coef[:, 2:]  # organ block
    print("(3) per-organ fate tendency (the fate each organ pushes up most, size controlled):")
    for j, org in enumerate(vocab):
        cls = int(np.argmax(org_coef[:, j]))
        print(f"    {org:>16}: leans {FATES[cls]}  (coef {org_coef[cls,j]:+.2f})")

    out = dict(n_perm=n_perm, heldout_size=round(ho_size,4), heldout_size_organ=round(ho_org,4),
               heldout_delta=round(ho_org-ho_size,4), beyond_emb_base=round(base_se,4),
               beyond_emb_aug=round(aug,4), beyond_emb_inc=round(delta,4), beyond_emb_p=round(p_be,4))
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_validate.json"), "w"), indent=2, ensure_ascii=False)
    print("saved: results/meta_validate.json")


if __name__ == "__main__":
    main()
