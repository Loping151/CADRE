"""Between-patient structure strength vs false positive rate (dose-response).
Synthetic feature feat = alpha * patient-level random constant (unrelated to
fate) + (1-alpha) * lesion-level noise.
alpha=0 pure noise; alpha=1 pure between-patient structure. The feature is
unrelated to fate, so any p<0.05 is a false positive. Tracks how free vs
within-patient permutation FPR changes with alpha:
  - If free FPR rises with alpha -> between-patient structure (even when
    unrelated to fate) makes free permutation anti-conservative.
  - If both stay at 5% -> only fate-related structure causes divergence.
Each alpha runs N_seed independent features.
Usage: NSEED=50 python discovery/exp_structure_fpr.py [encoder]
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
    n_perm = int(os.environ.get("NPERM", "149"))
    n_seed = int(os.environ.get("NSEED", "50"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"; yd = y[dev]; pdv = pid[dev]; n = len(yd)
    uniq = np.unique(pdv); pid_idx = {p: np.where(pdv==p)[0] for p in uniq}
    alphas = [0.0, 0.33, 0.66, 1.0]
    print(f"encoder={enc} dev={n} lesions/{len(uniq)} patients NPERM={n_perm} seed/α={n_seed}\n")
    print(f"{'α(structure)':>8} {'within_FPR':>11} {'free_FPR':>9}")
    out = {}
    for a in alphas:
        wsig = fsig = 0
        for s in range(n_seed):
            rng = np.random.RandomState(7000 + int(a*100) + s)
            # patient-level random constant (unrelated to fate)
            patient_val = {p: rng.normal() for p in uniq}
            pc = np.array([patient_val[p] for p in pdv])
            noise = rng.normal(0, 1, n)
            # standardize each component before mixing so alpha truly controls the structure share
            pc = (pc - pc.mean())/(pc.std()+1e-9); noise=(noise-noise.mean())/(noise.std()+1e-9)
            x = a*pc + (1-a)*noise
            f1 = V.grouped_cv_macrof1(x, yd, pdv)
            if V.grouped_permutation_p(x, yd, pdv, f1, n_perm=n_perm) < 0.05: wsig += 1
            if free_permutation_p(x, yd, pdv, f1, n_perm) < 0.05: fsig += 1
        wfpr = wsig/n_seed; ffpr = fsig/n_seed
        out[str(a)] = dict(within_fpr=round(wfpr,4), free_fpr=round(ffpr,4))
        print(f"{a:>8.2f} {wfpr:>11.2%} {ffpr:>9.2%}")
    print(f"\nReading: feature is unrelated to fate, so any significance = false positive.")
    print(f"  free FPR rising with α(structure) → between-patient structure itself makes free permutation anti-conservative; not rising → only fate-related structure causes divergence.")
    json.dump(dict(encoder=enc, n_perm=n_perm, n_seed=n_seed, alphas=alphas, results=out),
              open(os.path.join(RESULTS_DIR,f"structure_fpr_{enc}.json"),"w"), indent=2)
    print(f"saved: results/structure_fpr_{enc}.json")

if __name__ == "__main__":
    main()
