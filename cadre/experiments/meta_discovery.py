"""Test whether metadata features carry size-independent fate signal beyond size.

Fate base rates differ sharply by organ (e.g. Skeleton 4% disappear vs CNS 79%),
yet the embedding-probe baseline only includes size and never tests metadata.
This experiment uses organ / location / within-patient context as features and
measures the increment with the same cluster-valid protocol as the embedding
probes: size baseline, patient-grouped CV macro-F1, within-patient permutation
null.

For organ, the within-patient null shuffles organ labels within each patient,
testing whether the organ a lesion sits in predicts its own fate once
patient-level/systematic confounds are removed (the LOCAL organ effect).
BL ROI. Usage: python -m cadre.experiments.meta_discovery
"""
from __future__ import annotations
import os, json
import numpy as np

from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix, _cv_macrof1, within_patient_shuffle_rows


def onehot(labels, vocab):
    idx = {v: i for i, v in enumerate(vocab)}
    M = np.zeros((len(labels), len(vocab)), np.float64)
    for i, l in enumerate(labels):
        M[i, idx.get(l, idx["__other__"])] = 1.0
    return M


def increment_p(Xsize, Xfeat, y, pid, base, n_perm, rng):
    """CV macro-F1 increment of Xfeat over size, with within-patient permutation p."""
    aug = _cv_macrof1(np.hstack([Xsize, Xfeat]), y, pid)
    delta = aug - base
    ge = 0; nd = []
    for _ in range(n_perm):
        Xp = within_patient_shuffle_rows(Xfeat, pid, rng)
        d = _cv_macrof1(np.hstack([Xsize, Xp]), y, pid) - base
        nd.append(d)
        if d >= delta:
            ge += 1
    return dict(aug=round(aug, 4), increment=round(delta, 4),
                perm_p=round((ge + 1) / (n_perm + 1), 4), null_mean=round(float(np.mean(nd)), 4))


def main():
    n_perm = int(os.environ.get("NPERM", "499"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xsize = _size_matrix(rd)
    base = _cv_macrof1(Xsize, yd, pdv)
    print(f"meta discovery dev={len(rd)} lesions/{len(set(pdv))} patients  NPERM={n_perm}")
    print(f"  size-only baseline macroF1 = {base:.4f}  (image embedding historical increment ≤ +0.0228)")

    # organ one-hot (top 10 + other)
    organs = [r["organ"] for r in rd]
    from collections import Counter
    top = [o for o, _ in Counter(organs).most_common(10)]
    vocab = top + ["__other__"]
    Xorg = onehot(organs, vocab)
    # location (centroid / 1000, 3 dims)
    Xloc = np.array([np.asarray(r["centroid"], float) / 1000.0 for r in rd], np.float64)

    feats = {
        "organ(11)":        Xorg,
        "location(3)":      Xloc,
        "organ+location":   np.hstack([Xorg, Xloc]),
    }
    res = {}
    for name, Xf in feats.items():
        r = increment_p(Xsize, Xf, yd, pdv, base, n_perm, np.random.RandomState(0))
        res[name] = r
        star = "*" if r["perm_p"] < 0.05 else " "
        print(f"  {name:<16} inc={r['increment']:+.4f}{star}  p={r['perm_p']:.4f}  "
              f"(aug={r['aug']:.4f}, null_mean={r['null_mean']:+.4f})")

    org = res["organ(11)"]
    verdict = (f"organ adds significant signal over size (inc={org['increment']:+.4f}, p={org['perm_p']}) "
               f"→ a valid metadata finding: fate has size-independent organ specificity"
               if org["perm_p"] < 0.05 and org["increment"] > 0.01
               else "organ does not significantly exceed size → this metadata carries no extra size-independent signal")
    print(f"  → {verdict}")
    json.dump(dict(n_perm=n_perm, size_only=round(base, 4), blocks=res, verdict=verdict),
              open(os.path.join(RESULTS_DIR, "meta_discovery.json"), "w"), indent=2, ensure_ascii=False)
    print("saved: results/meta_discovery.json")


if __name__ == "__main__":
    main()
