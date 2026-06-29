"""Test whether lesion fate clusters by patient (a systematic component).

If lesions from the same patient share fate far more than chance, fate has a
patient-level (systematic) component rather than being purely lesion-local
imaging, which helps explain why richer per-lesion imaging embeddings plateau.
This does not claim the patient level dominates.

Two tests:
  (1) Within-patient concordance: fraction of same-patient lesion pairs with the
      same fate vs a globally shuffled fate null. Reports pair-weighted and
      patient-equal-weighted estimates, a patient cluster-bootstrap 95% CI, and a
      leave-out-largest-patient sensitivity check.
  (2) Beyond organ+size: derive per-lesion error status (correct/incorrect) from
      out-of-fold (GroupKFold) predictions of a (size+organ) multiclass LR, then
      test whether error status still clusters by patient, i.e. whether
      patient-level structure remains beyond organ/size. This is error-status
      clustering, not clustering of the four-class fate.
BL ROI, dev split. Usage: python -m cadre.experiments.meta_concordance
"""
from __future__ import annotations
import os, json
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix
from cadre.experiments.meta_discovery import onehot


def _patient_pairs(f):
    """Per patient: (count of same-fate pairs, count of all pairs)."""
    n = len(f)
    if n < 2:
        return 0, 0
    cnt = Counter(f.tolist())
    same = sum(c * (c - 1) // 2 for c in cnt.values())
    return same, n * (n - 1) // 2


def within_patient_concordance(fate, pid):
    """Pair-weighted: fraction of same-fate pairs over all same-patient pairs."""
    same = tot = 0
    for p in np.unique(pid):
        s, t = _patient_pairs(fate[pid == p]); same += s; tot += t
    return same / tot if tot else float("nan")


def concordance_equal_weight(fate, pid):
    """Patient-equal-weighted: per-patient same-fate pair fraction, averaged over patients with >=2 lesions."""
    vals = []
    for p in np.unique(pid):
        s, t = _patient_pairs(fate[pid == p])
        if t > 0:
            vals.append(s / t)
    return float(np.mean(vals)) if vals else float("nan")


def cluster_bootstrap_ci(fate, pid, n_boot, rng):
    """95% CI of pair-weighted concordance via patient-level bootstrap (resampling patients)."""
    pats = np.unique(pid)
    by = {p: fate[pid == p] for p in pats}
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(pats, size=len(pats), replace=True)
        same = tot = 0
        for p in samp:
            s, t = _patient_pairs(by[p]); same += s; tot += t
        if tot:
            boots.append(same / tot)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    n_perm = int(os.environ.get("NPERM", "999"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    print(f"concordance dev={len(rd)} lesions/{len(set(pdv))} patients  NPERM={n_perm}")

    rng = np.random.RandomState(0)
    # (1) Within-patient concordance vs globally shuffled null; report pair-weighted, equal-weighted, cluster bootstrap, leave-out-largest
    obs = within_patient_concordance(yd, pdv)
    obs_eq = concordance_equal_weight(yd, pdv)
    ge = 0; nd = []
    for _ in range(n_perm):
        c = within_patient_concordance(rng.permutation(yd), pdv)  # global shuffle breaks patient structure
        nd.append(c)
        if c >= obs: ge += 1
    p1 = (ge + 1) / (n_perm + 1); nd = np.array(nd)
    lo, hi = cluster_bootstrap_ci(yd, pdv, 1000, np.random.RandomState(1))
    # leave out the largest patient
    big = max(np.unique(pdv), key=lambda p: (pdv == p).sum())
    keep = pdv != big
    obs_nobig = within_patient_concordance(yd[keep], pdv[keep])
    print(f"(1) within-patient same-fate pair fraction (pair-weighted) = {obs:.4f}  [patient cluster-bootstrap 95%CI {lo:.3f}-{hi:.3f}]")
    print(f"    patient-equal-weighted = {obs_eq:.4f}  | drop largest patient (n={int((pdv==big).sum())} lesions) = {obs_nobig:.4f}")
    print(f"    global shuffle null = {nd.mean():.4f}±{nd.std():.4f}  p={p1:.4f} (floor 1/{n_perm+1})")
    print(f"    → fate {'significantly patient-dependent (systematic component, not dominant)' if p1<0.05 else 'not patient-clustered'} (lift {obs-nd.mean():+.4f})")

    # (2) Beyond organ+size: does OOF-predicted error status still cluster by patient
    organs = [r["organ"] for r in rd]
    top = [o for o, _ in Counter(organs).most_common(10)]
    Xom = np.hstack([_size_matrix(rd), onehot(organs, top + ["__other__"])])
    pred = np.empty(len(yd), int)
    gkf = GroupKFold(n_splits=5)
    for tr, ho in gkf.split(Xom, yd, pdv):
        sc = StandardScaler().fit(Xom[tr])
        m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Xom[tr]), yd[tr])
        pred[ho] = m.predict(sc.transform(Xom[ho]))
    err = (yd != pred).astype(int)  # 1 = not explained by organ+size (OOF)
    obs_r = within_patient_concordance(err, pdv)
    ge = 0; ndr = []
    for _ in range(n_perm):
        c = within_patient_concordance(rng.permutation(err), pdv)
        ndr.append(c)
        if c >= obs_r: ge += 1
    p2 = (ge + 1) / (n_perm + 1); ndr = np.array(ndr)
    print(f"(2) OOF error-status (what organ+size got wrong) within-patient concordance = {obs_r:.4f} vs null {ndr.mean():.4f}  p={p2:.4f}")
    print(f"    → beyond organ/size {'patient-level structure remains (points to patient-level meta)' if p2<0.05 else 'no extra patient clustering'} (note: error-status clustering, not 4-class fate clustering)")

    out = dict(n_perm=n_perm, concordance_pairw=round(float(obs),4), concordance_equalw=round(float(obs_eq),4),
               boot_ci=[round(lo,4), round(hi,4)], conc_no_biggest=round(float(obs_nobig),4),
               conc_null=round(float(nd.mean()),4), conc_p=round(p1,4),
               oof_errstatus_concordance=round(float(obs_r),4), oof_errstatus_null=round(float(ndr.mean()),4),
               oof_errstatus_p=round(p2,4))
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_concordance.json"), "w"), indent=2, ensure_ascii=False)
    print("Saved: results/meta_concordance.json")


if __name__ == "__main__":
    main()
