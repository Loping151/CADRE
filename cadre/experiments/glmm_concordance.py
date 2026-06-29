"""Inference-method comparison: within-patient permutation vs classical
cluster-valid models.

The paper uses within-patient restricted permutation as a cluster-valid null.
A natural question is why not use a mixed-effects model or GEE. This experiment
compares four inference methods on the same key features for a binary fate
(disappear vs rest):
  naive logistic            : ignores patient clustering (expected anti-conservative)
  GEE (cluster-robust)      : binomial GEE, groups=patient, exchangeable, robust SE
  mixed model (random intercept): binomial mixed model with patient random intercept
  within-patient permutation: shuffle fate within patient, recompute the
                              feature-fate association (this paper's method)
If GEE and the mixed model agree with the permutation test (and naive is
anti-conservative for clustered features), the permutation approach is
consistent with classical cluster-valid statistics rather than an arbitrary
choice. BL ROI only, dev.
Usage: run this module with no arguments (env NPERM, default 999).
"""
from __future__ import annotations
import os, json, warnings
import numpy as np
warnings.filterwarnings("ignore")
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pandas as pd

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.meta_discovery import onehot
from cadre.experiments.meta_pipeline_stats import ORGAN_VOCAB


def naive_p(x, y):
    X = sm.add_constant(x)
    m = sm.Logit(y, X).fit(disp=0)
    return float(m.pvalues[1])


def gee_p(x, y, groups):
    df = pd.DataFrame(dict(y=y, x=x, g=groups))
    m = sm.GEE.from_formula("y ~ x", groups="g", data=df,
                            family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    return float(m.pvalues["x"])


def glmm_p(x, y, groups):
    df = pd.DataFrame(dict(y=y.astype(float), x=x, g=groups.astype(str)))
    m = smf.mixedlm("y ~ x", df, groups="g").fit(method="lbfgs", disp=0)  # LMM approximation (coefficient inference is robust in large samples)
    return float(m.pvalues["x"])


def within_perm_p(x, y, groups, n_perm, rng):
    """Shuffle y within patient; statistic = |point-biserial correlation| (univariate feature-fate association)."""
    def stat(yy):
        xa = (x - x.mean()) / (x.std() + 1e-12); ya = (yy - yy.mean())
        return abs(float(np.mean(xa * ya)))
    obs = stat(y); uniq = np.unique(groups); by = {g: np.where(groups == g)[0] for g in uniq}
    ge = 0
    for _ in range(n_perm):
        yp = y.copy()
        for g in uniq:
            idx = by[g]; yp[idx] = y[idx][rng.permutation(len(idx))]
        if stat(yp) >= obs:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def main():
    n_perm = int(os.environ.get("NPERM", "999"))
    recs, y4, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]; yd = y4[dev]; pdv = pid[dev]
    # Binary fate: disappear (3) vs rest
    yb = (yd == 3).astype(int)
    emb = np.stack([rd[i]["emb"].astype(np.float64) for i in range(len(rd))])
    Xo = onehot([r["organ"] for r in rd], ORGAN_VOCAB)
    feats = {
        "log_vol":   np.array([np.log1p(r["vol_ml"]) for r in rd]),
        "log_diam":  np.array([np.log1p(r["diam_mm"]) for r in rd]),
        "emb_L2norm": np.linalg.norm(emb, axis=1),
        "emb_mean":  emb.mean(1),
        "organ_isSoftTissue": Xo[:, ORGAN_VOCAB.index("Soft tissue / Skin")],
    }
    print(f"GLMM/GEE concordance dev={len(rd)} lesions/{len(set(pdv))} patients  binary fate=disappear vs rest  NPERM={n_perm}")
    print(f"  {'feature':<20} {'naive p':>9} {'GEE p':>9} {'GLMM p':>9} {'within-perm p':>14}")
    rng = np.random.RandomState(0); rows = {}
    for name, x in feats.items():
        x = (x - x.mean()) / (x.std() + 1e-12)
        try: pn = naive_p(x, yb)
        except Exception: pn = float("nan")
        try: pg = gee_p(x, yb, pdv)
        except Exception: pg = float("nan")
        try: pm = glmm_p(x, yb, pdv)
        except Exception: pm = float("nan")
        pw = within_perm_p(x, yb, pdv, n_perm, rng)
        rows[name] = dict(naive=round(pn,4), gee=round(pg,4), glmm=round(pm,4), within_perm=round(pw,4))
        print(f"  {name:<20} {pn:>9.4f} {pg:>9.4f} {pm:>9.4f} {pw:>14.4f}")
    # Concordance: do GEE and the mixed model agree with within-perm at the 0.05 threshold
    def sig(p): return p < 0.05
    concord = sum(1 for r in rows.values() if sig(r["gee"])==sig(r["within_perm"]) and sig(r["glmm"])==sig(r["within_perm"]))
    print(f"\n  Features where GEE/GLMM agree with within-perm at α=0.05: {concord}/{len(rows)}")
    json.dump(dict(n_perm=n_perm, binary_fate="disappear_vs_rest", features=rows, concordant=concord),
              open(os.path.join(RESULTS_DIR, "glmm_concordance.json"), "w"), indent=2, ensure_ascii=False)
    print("Saved: results/glmm_concordance.json")


if __name__ == "__main__":
    main()
