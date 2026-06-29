"""Focused confirmatory analysis of the agent's lead interpretable hypothesis (llm_4).

llm_4 = is_visceral(Lung/Liver) * log1p(n_lesions) / (organ_diversity + 1): a
visceral-organ x multifocality interaction proposed by the LLM. The decisive test is
whether it adds signal OVER size AND organ (a genuine interaction), not merely re-encoding
the organ main effect. Reports increment, within-patient permutation p, patient-bootstrap
CI over the size baseline and the size+organ baseline, and a held-out directional check.
Run: python -m cadre.experiments.llm4_confirm
"""
from __future__ import annotations
import numpy as np
from cadre.core.data import load_bl_only
from cadre.core import validation as V


def llm4(r):
    is_visceral = 1.0 if r["organ"] in ("Lung", "Liver") else 0.0
    return float(is_visceral * np.log1p(r["patient"]["n_lesions"]) / (r["patient"]["organ_diversity"] + 1.0))


def main():
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]; yd = y[dev]; pdv = pid[dev]
    rt = [recs[i] for i in np.where(~dev)[0]]; yt = y[~dev]
    x = np.array([llm4(r) for r in rd])
    xt = np.array([llm4(r) for r in rt])
    print(f"dev={len(rd)} test={len(rt)}  llm_4 nonzero(visceral)={int((x>0).sum())}/{len(x)}")
    print(f"patient-constant? {V.is_patient_constant(x, pdv)}  (within-patient null applies if False)")

    for name, Xb, Xbt in [
        ("size", V.baseline_matrix(rd, "size"), V.baseline_matrix(rt, "size")),
        ("size+organ", np.hstack([V.baseline_matrix(rd, "size"), V._organ_onehot(rd)]),
                        np.hstack([V.baseline_matrix(rt, "size"), V._organ_onehot(rt)])),
    ]:
        delta, base, aug = V.grouped_cv_increment(x, Xb, yd, pdv)
        p = V.increment_permutation_p(x, Xb, yd, pdv, delta, n_perm=1999, seed=0)
        lo, hi = V.increment_bootstrap_ci(x, Xb, yd, pdv, n_boot=1000, seed=0)
        # held-out: dev-train, test-eval macro-F1 for base vs base+feature (multi-column)
        base_t = V._fit_eval_multi(Xb, yd, Xbt, yt)
        aug_t = V._fit_eval_multi(np.hstack([Xb, x.reshape(-1, 1)]), yd,
                                  np.hstack([Xbt, xt.reshape(-1, 1)]), yt)
        print(f"\n--- baseline = {name} ---")
        print(f"  dev increment      {delta:+.4f}  (base {base:.4f} -> aug {aug:.4f})")
        print(f"  within-patient p   {p:.4f}   (n_perm=1999)")
        print(f"  patient-bootstrap 95% CI  [{lo:+.4f}, {hi:+.4f}]   (n_boot=1000)")
        print(f"  held-out test      base {base_t:.4f} -> aug {aug_t:.4f}  (delta {aug_t-base_t:+.4f})")


if __name__ == "__main__":
    main()
