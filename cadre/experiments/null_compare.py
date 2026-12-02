"""Experiment M: free vs within-patient null contrasted on the real locked
feature family.

Motivation: the Fig 2 dose-response uses synthetic features, with no direct
contrast against the real LLM features in Fig 3. The key figure that upgrades
the method finding from a demo into one that changes conclusions evaluates all
16 real features (9 seed + 7 LLM) under both nulls at once:
  - within-patient null (shuffle y within patients; see
    validation.grouped_permutation_p)
  - free null (global shuffle of y, lesion-exchangeable)
If any feature is non-significant under the within null yet "significant" under
the free null, that is a false discovery manufactured by the naive null, so the
method finding changes conclusions rather than restating common sense. emb_norm
(ICC=0.50) is the prime suspect.

Family source: 9 seed features (cadre.core.seeds) + 7 LLM features (the locked
src in discovery_ctfm_llm.json, compiled through the sandbox).
Usage: python -m cadre.experiments.null_compare ctfm
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.core.seeds import SEEDS
from cadre.core.sandbox import compile_feature
from cadre.core import validation as V


def _free_permutation_p(x, y, groups, observed, n_perm, seed=0):
    """Free (lesion-exchangeable) null: globally shuffle y, ignoring patient
    blocks. CV is still patient-grouped. For features with between-patient
    structure this is anti-conservative (overstates significance) -- which is
    exactly what we want to demonstrate."""
    rng = np.random.RandomState(seed)
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        if V.grouped_cv_macrof1(x, yp, groups, seed=0) >= observed:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def _icc_lesion_weighted(x, groups):
    """Lesion-weighted ICC: between-patient sum of squares / total sum of squares (strength of a feature's between-patient structure)."""
    x = np.asarray(x, float); gm = x.mean()
    ss_tot = float(np.sum((x - gm) ** 2)) + 1e-12
    ss_between = 0.0
    for p in np.unique(groups):
        xi = x[groups == p]
        ss_between += len(xi) * (xi.mean() - gm) ** 2
    return ss_between / ss_tot


def _load_llm_features(enc="ctfm"):
    """Load the locked LLM feature src and compile it through the sandbox. Prefer
    the encoder-specific file, falling back to the ctfm family if absent (LLM
    features are embedding statistics evaluable on any encoder's emb; the paper
    uses ctfm only)."""
    path = os.path.join(RESULTS_DIR, f"discovery_{enc}_llm.json")
    if not os.path.exists(path):
        print(f"  [note] no discovery_{enc}_llm.json, falling back to the ctfm locked family")
        path = os.path.join(RESULTS_DIR, "discovery_ctfm_llm.json")
    d = json.load(open(path))
    out = []
    for name, info in d.get("llm_features", {}).items():
        fn = compile_feature(info["src"])  # AST allowlist check + compile (same safety boundary as discovery)
        out.append((name, "llm", fn))
    return out


def main():
    enc = sys.argv[1] if len(sys.argv) > 1 else "ctfm"
    n_perm = int(os.environ.get("NPERM", "999"))
    recs, y, pid, split = load_bl_only(enc)
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]

    seed_feats = [(n, t, f) for (n, t, f) in SEEDS]
    llm_feats = _load_llm_features(enc)
    family = seed_feats + llm_feats
    print(f"encoder={enc} dev={len(rd)} lesions/{len(set(pdv))} patients family={len(family)} ({len(seed_feats)} seed+{len(llm_feats)} LLM) NPERM={n_perm}")
    print(f"{'feature':<22}{'tier':<10}{'macroF1':>8}{'ICC':>7}{'within_p':>10}{'free_p':>9}  flag")

    rows = []
    for name, tier, fn in family:
        x, status = V.featurize(rd, fn)
        if x is None:
            print(f"{name:<22}{tier:<10}  invalid({status})")
            continue
        obs = V.grouped_cv_macrof1(x, yd, pdv, seed=0)
        icc = _icc_lesion_weighted(x, pdv)
        wp = V.grouped_permutation_p(x, yd, pdv, obs, n_perm=n_perm, seed=0)
        fp = _free_permutation_p(x, yd, pdv, obs, n_perm=n_perm, seed=0)
        # key flag: non-significant within (>=0.05) but significant free (<0.05) -> false positive manufactured by the naive null
        flag = "FREE-ONLY-FP" if (wp >= 0.05 and fp < 0.05) else ("both" if fp < 0.05 else "")
        print(f"{name:<22}{tier:<10}{obs:>8.4f}{icc:>7.2f}{wp:>10.4f}{fp:>9.4f}  {flag}")
        rows.append(dict(name=name, tier=tier, macroF1=round(obs, 4), icc=round(icc, 3),
                         within_p=round(wp, 4), free_p=round(fp, 4), flag=flag))

    n_freeonly = sum(1 for r in rows if r["flag"] == "FREE-ONLY-FP")
    print(f"\n→ FREE-ONLY-FP (non-significant within but significant free) feature count = {n_freeonly} / {len(rows)}")
    print(f"  interpretation: {'present → naive null manufactures false discoveries; the method finding changes conclusions (non-trivial)' if n_freeonly>0 else 'absent → headline needs further softening (free does not manufacture extra false positives on real features)'}")

    json.dump(dict(encoder=enc, n_perm=n_perm, n_free_only_fp=n_freeonly, features=rows),
              open(os.path.join(RESULTS_DIR, f"null_compare_{enc}.json"), "w"), indent=2, ensure_ascii=False)
    print(f"Saved: results/null_compare_{enc}.json")


if __name__ == "__main__":
    main()
