"""Experiment R: can a nonlinear downstream model (MLP) extract more
size-independent signal than a linear/PCA probe?

Earlier experiments used only linear LR or PCA+LR downstream models. This one
swaps in an MLP (sklearn MLPClassifier with in-fold standardization,
early_stopping, and L2 alpha) and re-measures the embedding's increment over
size under the same within-patient permutation null, testing whether a
nonlinear head squeezes more out of the same frozen features.

Protocol matches residual/paired_probe: baseline (BL) ROIs only, patient-grouped
CV macro-F1, baseline=size, null = within-patient shuffle of embedding rows
(keeping size fixed). For a given encoder:
  T_obs  = CV_mlp(size+emb) - CV_mlp(size)
  T_null = CV_mlp(size + within-patient-shuffled emb) - CV_mlp(size)
  p = (#{T_null >= T_obs} + 1) / (n + 1)

Usage: python -m cadre.experiments.nonlinear_probe <encoder> [hidden]  e.g. ctfm 32
Env: NPERM (default 99, MLP is expensive), MLP_ALPHA (default 1e-2)
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, within_patient_shuffle_rows


def cv_mlp(X, y, groups, hidden, alpha, n_splits=5):
    """In-fold standardization + MLP, patient-grouped CV macro-F1. Fixed random_state keeps permutations comparable."""
    k = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=k)
    f1s = []
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=300,
                          early_stopping=True, n_iter_no_change=12, random_state=0)
        m.fit(sc.transform(X[tr]), y[tr])
        yp = m.predict(sc.transform(X[te]))
        f1s.append(f1_score(y[te], yp, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    hidden = (int(sys.argv[2]),) if len(sys.argv) > 2 else (32,)
    alpha = float(os.environ.get("MLP_ALPHA", "1e-2"))
    n_perm = int(os.environ.get("NPERM", "99"))
    base_enc = os.environ.get("BASE_ENC", "")  # optional: measure increment over size+this encoder (test of exceeding a simpler representation)
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    E = np.stack([recs[i]["emb"].astype(np.float64) for i in range(len(recs))])[dev]
    # baseline block: size, or size+base_enc (element-wise alignment check)
    Xbase = Xsize
    if base_enc:
        rb, yb, pb, sb = load_bl_only(base_enc)
        assert (np.array_equal(pid, pb) and np.array_equal(y, yb) and np.array_equal(split, sb)), \
            f"{enc} and {base_enc} not aligned"
        Eb = np.stack([rb[i]["emb"].astype(np.float64) for i in range(len(rb))])[dev]
        Xbase = np.hstack([Xsize, Eb])
    blabel = f"size+{base_enc}" if base_enc else "size"
    print(f"nonlinear probe enc={enc} dim={E.shape[1]} baseline={blabel} dev={len(rd)} lesions/{len(set(pdv))} patients  "
          f"MLP hidden={hidden} alpha={alpha} NPERM={n_perm}")

    base = cv_mlp(Xbase, yd, pdv, hidden, alpha)
    aug = cv_mlp(np.hstack([Xbase, E]), yd, pdv, hidden, alpha)
    T_obs = aug - base
    print(f"  {blabel}(MLP)        macroF1 = {base:.4f}")
    print(f"  {blabel}+emb(MLP)    macroF1 = {aug:.4f}")
    print(f"  T_obs = nonlinear increment of emb over {blabel} = {T_obs:+.4f}  (vs linear ctfm +0.0228)")

    rng = np.random.RandomState(0); ge = 0; nd = []
    for _ in range(n_perm):
        Ep = within_patient_shuffle_rows(E, pdv, rng)
        t = cv_mlp(np.hstack([Xbase, Ep]), yd, pdv, hidden, alpha) - base
        nd.append(t)
        if t >= T_obs:
            ge += 1
    p = (ge + 1) / (n_perm + 1)
    nd = np.array(nd)
    print(f"  null dist: mean={nd.mean():+.4f} sd={nd.std():.4f} 95%up={np.percentile(nd,95):+.4f}")
    print(f"  permutation p = {p:.4f}  → nonlinear downstream over {blabel} {'**has**' if p<0.05 else 'has no'} significant increment")

    out = dict(encoder=enc, baseline=blabel, dim=int(E.shape[1]), hidden=list(hidden), alpha=alpha,
               n_perm=n_perm, base=round(base, 4), base_emb=round(aug, 4), T_obs=round(T_obs, 4),
               perm_p=round(p, 4), null_mean=round(float(nd.mean()), 4))
    tag = f"{enc}_over_{base_enc}" if base_enc else enc
    json.dump(out, open(os.path.join(RESULTS_DIR, f"nonlinear_probe_{tag}.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"Saved: results/nonlinear_probe_{enc}.json")


if __name__ == "__main__":
    main()
