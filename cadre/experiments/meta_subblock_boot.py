"""Confirm the patient-constant block (burden/count/diversity/size distribution) is the dominant metadata signal via patient cluster-bootstrap CIs.

meta_followup point estimates: over size+organ, the patient-constant block adds
+0.0359 vs +0.0029 for the relative block. This script computes patient
cluster-bootstrap 95% CIs for each sub-block increment plus the paired-difference
CI to confirm the mechanism claim.
Usage: python -m cadre.experiments.meta_subblock_boot
"""
from __future__ import annotations
import os, json
import numpy as np
from cadre._paths import RESULTS_DIR
from cadre.core.data import load_bl_only
from cadre.experiments.residual import _size_matrix
from cadre.experiments.meta_discovery import onehot
from cadre.experiments.meta_pipeline import patient_meta
from cadre.experiments.meta_pipeline_stats import ORGAN_VOCAB, oof_preds, mf1, patient_boot_idx


def main():
    n_boot = int(os.environ.get("NBOOT", "1000"))
    recs, y, pid, split = load_bl_only("ctfm")
    dev = split != "test"
    rd = [recs[i] for i in np.where(dev)[0]]
    yd, pdv = y[dev], pid[dev]
    Xs = _size_matrix(rd)
    Xo = onehot([r["organ"] for r in rd], ORGAN_VOCAB)
    Xpm = patient_meta(rd, pdv)
    SO = np.hstack([Xs, Xo])                       # size + organ
    P = {
        "size+organ":          oof_preds(SO, yd, pdv),
        "+const(0-4)":         oof_preds(np.hstack([SO, Xpm[:, 0:5]]), yd, pdv),
        "+relative(5-7)":      oof_preds(np.hstack([SO, Xpm[:, 5:8]]), yd, pdv),
    }
    pt = {k: mf1(yd, v) for k, v in P.items()}
    print(f"sub-block bootstrap dev={len(rd)} lesions/{len(set(pdv))} patients NBOOT={n_boot}")
    for k in P:
        print(f"  {k:<16} OOF macroF1={pt[k]:.4f}  increment(over size+organ) {pt[k]-pt['size+organ']:+.4f}")

    rng = np.random.RandomState(0)
    ic, ir, pair = [], [], []
    for _ in range(n_boot):
        bi = patient_boot_idx(pdv, rng)
        b = mf1(yd, P["size+organ"], bi)
        c = mf1(yd, P["+const(0-4)"], bi)
        r = mf1(yd, P["+relative(5-7)"], bi)
        ic.append(c - b); ir.append(r - b); pair.append((c - b) - (r - b))
    def ci(a): return (round(float(np.percentile(a,2.5)),4), round(float(np.percentile(a,97.5)),4))
    print(f"  patient-const block inc  {np.mean(ic):+.4f}  95%CI {ci(ic)}  {'(sig>0)' if np.percentile(ic,2.5)>0 else '(incl 0)'}")
    print(f"  relative block inc       {np.mean(ir):+.4f}  95%CI {ci(ir)}  {'(sig>0)' if np.percentile(ir,2.5)>0 else '(incl 0)'}")
    print(f"  paired diff(const-rel) {np.mean(pair):+.4f} 95%CI {ci(pair)}  "
          f"→ patient-const block {'significantly stronger than' if np.percentile(pair,2.5)>0 else 'not significantly stronger than'} relative block")
    out = dict(n_boot=n_boot, point={k: round(pt[k],4) for k in pt},
               const_inc=round(float(np.mean(ic)),4), const_ci=ci(ic),
               rel_inc=round(float(np.mean(ir)),4), rel_ci=ci(ir),
               paired=round(float(np.mean(pair)),4), paired_ci=ci(pair))
    json.dump(out, open(os.path.join(RESULTS_DIR, "meta_subblock_boot.json"), "w"), indent=2, ensure_ascii=False)
    print("saved: results/meta_subblock_boot.json")


if __name__ == "__main__":
    main()
