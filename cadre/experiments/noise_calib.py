"""Calibration check: across many pure-noise seeds, verify the within-patient
permutation p-value is approximately Uniform(0, 1).

If calibration is correct, p-values from pure noise should be uniform and the
false-positive rate (p < 0.05) should be roughly 5%. A single seed's p-value
(e.g. 0.025) cannot establish calibration; run K seeds and inspect the
distribution.

Usage: NSEED=20 python -m cadre.experiments.noise_calib [encoder]
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.core import validation as V

def free_permutation_p(x, y, groups, observed, n_perm, seed=0):
    rng = np.random.RandomState(seed); ge = 0
    for _ in range(n_perm):
        if V.grouped_cv_macrof1(x, rng.permutation(y), groups, seed=0) >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)

def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    n_perm = int(os.environ.get("NPERM", "199"))
    n_seed = int(os.environ.get("NSEED", "20"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"; yd = y[dev]; pdv = pid[dev]; n = len(yd)
    print(f"encoder={enc} dev={n} lesions/{len(set(pdv))} patients NPERM={n_perm} pure-noise seeds={n_seed}\n")
    within_ps, free_ps = [], []
    for s in range(n_seed):
        rng = np.random.RandomState(1000 + s)
        x = rng.normal(0, 1, n)  # pure noise
        f1 = V.grouped_cv_macrof1(x, yd, pdv)
        pw = V.grouped_permutation_p(x, yd, pdv, f1, n_perm=n_perm)
        pf = free_permutation_p(x, yd, pdv, f1, n_perm)
        within_ps.append(pw); free_ps.append(pf)
        print(f"  seed {s:2d}: CV={f1:.3f} within_p={pw:.4f} free_p={pf:.4f}")
    wp = np.array(within_ps); fp = np.array(free_ps)
    print(f"\n=== calibration ({n_seed} pure-noise seeds) ===")
    within_fpr = float((wp < 0.05).mean())
    print(f"  within-patient permutation: p mean={wp.mean():.3f}(expected ~0.5) false-positive rate p<0.05 = {within_fpr:.2%}(nominal 5%)")
    print(f"  free permutation:   p mean={fp.mean():.3f}            false-positive rate p<0.05 = {(fp<0.05).mean():.2%}")
    print(f"  → within-patient permutation {'within coarse sanity bounds (mean in (0.3,0.7), FPR<=10%)' if 0.3<wp.mean()<0.7 and within_fpr<=0.10 else 'outside coarse sanity bounds (watch: nominal FPR=5%)'}")
    json.dump(dict(encoder=enc, n_perm=n_perm, n_seed=n_seed,
                   within_p_mean=round(float(wp.mean()),4), within_fpr=round(float((wp<0.05).mean()),4),
                   free_p_mean=round(float(fp.mean()),4), free_fpr=round(float((fp<0.05).mean()),4),
                   within_ps=[round(float(p),4) for p in wp], free_ps=[round(float(p),4) for p in fp]),
              open(os.path.join(RESULTS_DIR,f"noise_calib_{enc}.json"),"w"), indent=2)
    print(f"Saved: results/noise_calib_{enc}.json")

if __name__ == "__main__":
    main()
