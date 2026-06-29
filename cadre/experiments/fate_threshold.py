"""Fate-threshold sensitivity: does "size dominance" change with the fate cutoff?

Fate is defined by a hard threshold on the FU/BL volume ratio (default
shrink<0.7, grow>1.3). A concern is that this creates a "size predicts size"
loop. This experiment recomputes fate under several thresholds and reruns the
size baseline + CT-FM increment + within-patient null, showing the conclusion
(size dominates; the embedding increment over size is small and unstable) does
not change with the threshold. BL ROI only, dev.
Usage: python -m cadre.experiments.fate_threshold
"""
from __future__ import annotations
import os, sys, json
import numpy as np

from cadre._paths import RESULTS_DIR, SRC_DIR
sys.path.insert(0, SRC_DIR)
from data.dataset import load_patients  # noqa: E402
from cadre.experiments.residual import (
    _size_matrix, _cv_macrof1, _cv_macrof1_with_pca, within_patient_shuffle_rows,
)

FATES = ["stable", "shrink", "grow", "disappear"]


def build(P, shrink_t, grow_t):
    recs, ys, pid, split = [], [], [], []
    for pidx, v in P.items():
        fu = {l["id"]: float(l["vol_ml"]) for l in v["fu"]}
        for bl in v["bl"]:
            if bl["emb"] is None:
                continue
            bid = bl["id"]; vbl = float(bl["vol_ml"])
            if bid not in fu:
                y = 3                                   # disappear
            else:
                r = fu[bid] / max(vbl, 1e-6)
                y = 1 if r < shrink_t else (2 if r > grow_t else 0)
            recs.append(dict(vol_ml=vbl, diam_mm=float(bl["diam_mm"]),
                             emb=np.asarray(bl["emb"], np.float64)))
            ys.append(y); pid.append(pidx); split.append(v["split"])
    return recs, np.array(ys), np.array(pid), np.array(split)


def main():
    n_perm = int(os.environ.get("NPERM", "499"))
    P = load_patients("ctfm")
    print(f"fate threshold sensitivity  NPERM={n_perm}")
    print(f"  {'(shrink,grow)':<16} {'fate dist':<28} {'size-only':>10} {'+PCA8 inc':>10} {'within-p':>9}")
    out = {}
    for st_, gt_ in [(0.5, 1.5), (0.7, 1.3), (0.8, 1.2)]:
        recs, y, pid, split = build(P, st_, gt_)
        dev = split != "test"
        rd = [recs[i] for i in np.where(dev)[0]]; yd = y[dev]; pdv = pid[dev]
        Xs = _size_matrix(rd); emb = np.stack([rd[i]["emb"] for i in range(len(rd))])
        base = _cv_macrof1(Xs, yd, pdv)
        aug = _cv_macrof1_with_pca(Xs, emb, yd, pdv, 8); inc = aug - base
        rng = np.random.RandomState(0); ge = 0
        for _ in range(n_perm):
            ep = within_patient_shuffle_rows(emb, pdv, rng)
            if (_cv_macrof1_with_pca(Xs, ep, yd, pdv, 8) - base) >= inc:
                ge += 1
        p = (ge + 1) / (n_perm + 1)
        dist = dict(zip(FATES, np.bincount(yd, minlength=4).tolist()))
        tag = f"({st_},{gt_})" + ("*default" if (st_, gt_) == (0.7, 1.3) else "")
        print(f"  {tag:<16} {str(dist):<28} {base:>10.4f} {inc:>+10.4f} {p:>9.4f}")
        out[f"{st_}_{gt_}"] = dict(fate_dist=dist, size_only=round(base, 4),
                                   pca8_increment=round(inc, 4), within_p=round(p, 4))
    print("  → whether size-baseline / small-embedding-increment conclusion is stable across thresholds = see above")
    json.dump(out, open(os.path.join(RESULTS_DIR, "fate_threshold.json"), "w"), indent=2)
    print("Saved: results/fate_threshold.json")


if __name__ == "__main__":
    main()
