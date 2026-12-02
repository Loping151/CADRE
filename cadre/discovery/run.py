"""CADRE main loop (seed hypotheses, no LLM).
Load BL-only -> for each seed feature compute grouped-CV macro-F1 + permutation p +
bootstrap CI -> BH-FDR -> one held-out confirmation on test -> emit the discovery table.

Usage: python -m cadre.discovery.run [encoder]   (default: ctfm)
Output: results/discovery_<encoder>.json plus a printed tiered table.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre.core.data import load_bl_only, FATES
from cadre.core import validation as V
from cadre.core.seeds import SEEDS
from cadre._paths import RESULTS_DIR


def eval_feature(name, tier, fn, recs, y, pid, n_perm, n_boot, Xbase=None):
    """Xbase=None: 1-D single-feature evaluation (original protocol).
    Xbase given: evaluate the increment over a baseline (so organ / patient-level metadata
    become discoverable); the null shuffles feature rows within patient and the CI is the
    patient-bootstrap of the increment."""
    x, status = V.featurize(recs, fn)
    if x is None:
        return dict(name=name, tier=tier, status=status)
    if Xbase is None:
        f1 = V.grouped_cv_macrof1(x, y, pid)
        p = V.grouped_permutation_p(x, y, pid, f1, n_perm=n_perm)
        lo, hi = V.bootstrap_ci_patient(x, y, pid, n_boot=n_boot)
        return dict(name=name, tier=tier, status="ok", cv_macroF1=round(f1, 4),
                    perm_p=round(p, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4))
    delta, base, aug = V.grouped_cv_increment(x, Xbase, y, pid)
    # Patient-level (systemic) features are constant within a patient, so the within-patient null is blind (p == 1); use the between-patient null instead.
    pat_const = V.is_patient_constant(x, pid)
    if pat_const:
        p = V.increment_permutation_p_between(x, Xbase, y, pid, delta, n_perm=n_perm)
        null = "between-patient"
    else:
        p = V.increment_permutation_p(x, Xbase, y, pid, delta, n_perm=n_perm)
        null = "within-patient"
    lo, hi = V.increment_bootstrap_ci(x, Xbase, y, pid, n_boot=n_boot)
    return dict(name=name, tier=tier, status="ok", cv_macroF1=round(aug, 4),
                increment=round(delta, 4), perm_p=round(p, 4), null=null,
                ci_lo=round(lo, 4), ci_hi=round(hi, 4))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("encoder", nargs="?", default="ctfm")
    ap.add_argument("--llm", action="store_true", help="enable LLM feature generation (automatic discovery)")
    ap.add_argument("--n-llm", type=int, default=8, help="number of LLM-generated features")
    ap.add_argument("--baseline", default="none", choices=["none", "size", "size_organ"],
                    help="increment-evaluation baseline (Part B): none=1-D single feature; size/size_organ=evaluate the increment over it")
    a = ap.parse_args()
    enc = a.encoder
    n_perm = int(os.environ.get("NPERM", "500"))
    n_boot = int(os.environ.get("NBOOT", "300"))
    recs, y, pid, split = load_bl_only(enc)

    # Discover/select on train+val; hold out test for confirmation (guards against post-selection optimism).
    dev = split != "test"
    rd, yd, pd_ = [recs[i] for i in np.where(dev)[0]], y[dev], pid[dev]
    rt, yt, pt = [recs[i] for i in np.where(~dev)[0]], y[~dev], pid[~dev]
    print(f"encoder={enc}  dev={len(rd)} lesions/{len(set(pd_))} patients  test={len(rt)} lesions/{len(set(pt))} patients")
    print(f"fate(dev): {dict(zip(FATES, np.bincount(yd, minlength=4)))}\n")

    maj = np.bincount(yd, minlength=4).argmax()
    from sklearn.metrics import f1_score
    maj_f1 = f1_score(yd, np.full_like(yd, maj), labels=[0,1,2,3], average="macro", zero_division=0)
    print(f"majority-class macroF1(dev) = {maj_f1:.4f}\n")

    # Build the feature family (fully locked before validation to stop adaptive fishing
    # from breaking the FDR). Seeds are always present; --llm appends sandboxed LLM
    # features. The canary uses dev records.
    feature_list = [(n, t, fn) for n, t, fn in SEEDS]
    llm_meta = {}  # name -> hypothesis
    if a.llm:
        from cadre.core.llm_backend import get_backend
        from cadre.discovery.generate import generate_features
        print(f"=== LLM feature generation (n={a.n_llm}, locked after sandbox) ===")
        audit = os.path.join(RESULTS_DIR, f"llm_audit_{enc}.json")  # persist the raw prompt + response (audit trail of the model call)
        with get_backend() as be:
            print(f"  LLM backend={be.name} model={be.model}", flush=True)
            gen = generate_features(be, rd, n=a.n_llm, audit_path=audit)
        for name, hyp, fn, src in gen:
            feature_list.append((name, "llm", fn))
            llm_meta[name] = dict(hypothesis=hyp, src=src)
        print(f"feature family locked: {len(SEEDS)} seed + {len(gen)} llm = {len(feature_list)}\n")

    Xbase = None
    if a.baseline != "none":
        Xbase = V.baseline_matrix(rd, kind=a.baseline)
        bf1 = V.grouped_cv_macrof1_multi(Xbase, yd, pd_)
        print(f"=== increment mode: baseline={a.baseline} (macroF1={bf1:.4f}); each feature reports its increment over it ===\n")

    rows = []
    for name, tier, fn in feature_list:
        r = eval_feature(name, tier, fn, rd, yd, pd_, n_perm, n_boot, Xbase=Xbase)
        if name in llm_meta:
            r["hypothesis"] = llm_meta[name]["hypothesis"]
        rows.append(r)
        if r["status"] == "ok":
            inc = f" Δ={r['increment']:+.4f}" if "increment" in r else ""
            nullt = f" [{r['null'][:3]}]" if "null" in r else ""
            print(f"  [{tier:>12}] {name:<22} CV-macroF1={r['cv_macroF1']:.3f}{inc} "
                  f"[{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}]  perm_p={r['perm_p']:.3f}{nullt}")
        else:
            print(f"  [{tier:>12}] {name:<22} INVALID({r['status']})")

    # BH-FDR over valid features (note: invalid features are excluded from the BH-FDR
    # denominator; both family_size and n_valid_features are recorded for transparency).
    ok = [r for r in rows if r["status"] == "ok"]
    if len(ok) < len(rows):
        print(f"  [note] BH-FDR computed over {len(ok)}/{len(rows)} valid features ({len(rows) - len(ok)} invalid excluded)")
    qs = V.bh_fdr([r["perm_p"] for r in ok])
    for r, q in zip(ok, qs):
        r["fdr_q"] = round(float(q), 4)

    # Held-out confirmation: train on the whole dev set, evaluate on test once (not test-internal CV).
    print(f"\n=== held-out (test) confirmation of features with FDR<0.05 ===")
    print(f"  (train single-feature LR on full dev → evaluate once on test; test={len(set(pt))} patients, small N → noisy, directional confirmation only)")
    sig = [r for r in ok if r["fdr_q"] < 0.05]
    fn_by_name = {n: f for n, t, f in feature_list}  # seed + llm combined
    Xbase_t = V.baseline_matrix(rt, kind=a.baseline) if a.baseline != "none" else None
    for r in sig:
        fn = fn_by_name[r["name"]]
        xd, _ = V.featurize(rd, fn)
        xt, _ = V.featurize(rt, fn)
        if xd is None or xt is None:
            r["test_macroF1"] = None
        elif Xbase is None:
            r["test_macroF1"] = round(V.fit_dev_eval_test(xd, yd, xt, yt), 4)
        else:  # increment mode: train baseline+feat on dev, evaluate on test
            aug = V._fit_eval_multi(np.hstack([Xbase, xd.reshape(-1,1)]), yd,
                                    np.hstack([Xbase_t, xt.reshape(-1,1)]), yt)
            r["test_macroF1"] = round(float(aug), 4)
        print(f"  {r['name']:<18} dev-CV={r['cv_macroF1']:.3f} → held-out test={r['test_macroF1']}")
    if not sig:
        print("  (no features with FDR<0.05)")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    # Increment / patient-context mode writes a separate tag so it does not overwrite the original single-feature discovery (the main family for Table I / Fig 3).
    suffix = "_llm" if a.llm else ""
    if a.baseline != "none":
        suffix += f"_incr_{a.baseline}"
    tag = f"{enc}{suffix}"
    out = os.path.join(RESULTS_DIR, f"discovery_{tag}.json")
    json.dump(dict(encoder=enc, mode="llm" if a.llm else "seed",
                   majority_macroF1=round(float(maj_f1),4),
                   n_dev=len(rd), n_test=len(rt),
                   n_perm=n_perm, family_size=len(rows),
                   n_valid_features=len(ok),
                   llm_features={n: m for n, m in llm_meta.items()},
                   features=rows), open(out, "w"), indent=2)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
