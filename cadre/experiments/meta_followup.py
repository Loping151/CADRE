"""Decompose the meta signal with BH correction, within-patient permutation, and sub-block ablation.

Three parts:
(1) Within-patient-varying meta (lesion's share of patient burden / ratio to the
    patient's largest lesion / within-patient volume rank) is a lesion-level
    feature; test its increment over size with a within-patient permutation null,
    i.e. whether "dominant vs small lesions have different fates" is another
    lesion-level finding.
(2) pmeta sub-block ablation: patient-constant block (total burden / lesion count
    / organ diversity / mean volume / volume std) vs relative block (the three
    above), each measured as patient-grouped CV increment over size+organ, to see
    which patient-level information carries the signal.
(3) Per-organ BH: within-patient increment over size for each organ's own
    one-hot, with Benjamini-Hochberg correction, to identify which organs deviate.
Usage: python -m cadre.experiments.meta_followup
"""
from __future__ import annotations
import os, json
import numpy as np
from collections import Counter
from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, _cv_macrof1, within_patient_shuffle_rows
from cadre.experiments.meta_discovery import onehot
from cadre.experiments.meta_pipeline import patient_meta
from cadre.experiments.meta_pipeline_stats import ORGAN_VOCAB


def inc_p(Xbase, Xf, y, pid, base, n_perm, rng):
    aug = _cv_macrof1(np.hstack([Xbase, Xf]), y, pid)
    delta = aug - base
    ge = 0
    for _ in range(n_perm):
        Xp = within_patient_shuffle_rows(Xf, pid, rng)
        if (_cv_macrof1(np.hstack([Xbase, Xp]), y, pid) - base) >= delta:
            ge += 1
    return round(delta, 4), round((ge + 1) / (n_perm + 1), 4)


def bh(pvals):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(pvals); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k); q[i] = prev
    return q


def main():
    n_perm = int(os.environ.get("NPERM", "499"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xs = _size_matrix(rd)
    organs = [r["organ"] for r in rd]
    Xo = onehot(organs, ORGAN_VOCAB)
    Xpm = patient_meta(rd, pdv)
    base = _cv_macrof1(Xs, yd, pdv)
    base_so = _cv_macrof1(np.hstack([Xs, Xo]), yd, pdv)
    print(f"meta follow-up dev={len(rd)} lesions/{len(set(pdv))} patients NPERM={n_perm}")
    print(f"  base size={base:.4f}  size+organ={base_so:.4f}")

    # (1) within-patient-varying relative-size meta (cols 5,6,7) over size, within-patient null
    Xrel = Xpm[:, 5:8]  # share of burden / ratio to largest lesion / within-patient rank
    rel_d, rel_p = inc_p(Xs, Xrel, yd, pdv, base, n_perm, np.random.RandomState(0))
    print(f"(1) relative size (share of burden / ratio to largest / quantile) over size: inc={rel_d:+.4f} within-patient p={rel_p:.4f}")

    # (2) pmeta sub-block ablation (patient-grouped CV increment over size+organ; constant block has no within-patient null)
    blocks = {"patient-constant (burden/count/diversity/mean vol/std)": Xpm[:, 0:5], "relative (share/ratio to largest/quantile)": Xpm[:, 5:8],
              "full pmeta": Xpm}
    print("(2) pmeta sub-blocks over size+organ (patient-grouped CV increment):")
    abl = {}
    for nm, Xb in blocks.items():
        inc = round(_cv_macrof1(np.hstack([Xs, Xo, Xb]), yd, pdv) - base_so, 4)
        abl[nm] = inc
        print(f"    +{nm:<32} increment {inc:+.4f}")

    # (3) per-organ one-hot within-patient increment over size + BH
    print("(3) per-organ (single organ vs rest) within-patient increment over size + BH:")
    per = {}
    for org in ORGAN_VOCAB[:-1]:
        col = np.array([[1.0] if o == org else [0.0] for o in organs])
        d, p = inc_p(Xs, col, yd, pdv, base, n_perm, np.random.RandomState(0))
        per[org] = dict(inc=d, p=p, n=int(sum(o == org for o in organs)))
    qs = bh([per[o]["p"] for o in per])
    for (org, r), q in sorted(zip(per.items(), qs), key=lambda x: x[0][1]["p"]):
        r["q"] = round(float(q), 4)
        star = "*" if q < 0.05 else " "
        print(f"    {org:<18} n={r['n']:4d} inc={r['inc']:+.4f} p={r['p']:.4f} q={r['q']:.4f}{star}")

    out = dict(n_perm=n_perm, base=round(base,4), base_size_organ=round(base_so,4),
               relsize_inc=rel_d, relsize_p=rel_p, ablation=abl, per_organ=per)
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_followup.json"), "w"), indent=2, ensure_ascii=False)
    print("saved: results/meta_followup.json")


if __name__ == "__main__":
    main()
