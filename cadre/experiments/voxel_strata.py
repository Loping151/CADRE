"""Acquisition-domain stratification (cf. SPARK): simulate multi-center
heterogeneity within a single center using voxel spacing (slice thickness).

There is no scanner ID, but the NIfTI header carries voxel spacing (in-plane x
slice thickness). Grouping by slice thickness tests whether "size dominates,
embedding has no robust increment over size" holds across acquisition domains
(a leave-one-group style grouped report). BL ROI only, dev.
Usage: python -m cadre.experiments.voxel_strata
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import nibabel as nib

from cadre._paths import RESULTS_DIR, SRC_DIR
sys.path.insert(0, SRC_DIR)
from data.dataset import load_patients  # noqa: E402
from extract import phase_files  # noqa: E402
from cadre.core.data import _fate_label
from cadre.experiments.residual import _size_matrix, _cv_macrof1, _cv_macrof1_with_pca


def main():
    P = load_patients("ctfm")
    # slice thickness (z spacing) per (pid,img_id), from the BL NIfTI header (header-only read, fast)
    spacing_of = {}
    for pid in P:
        for vv, ip, mp in phase_files(pid, "BL"):
            try:
                spacing_of[(pid, vv)] = float(nib.load(ip).header.get_zooms()[2])
            except Exception:
                pass
    recs, ys, pid_, split, thick = [], [], [], [], []
    for pidx, v in P.items():
        fu = {l["id"]: float(l["vol_ml"]) for l in v["fu"]}
        for bl in v["bl"]:
            if bl["emb"] is None:
                continue
            sp = spacing_of.get((pidx, bl.get("img_id")))
            if sp is None:
                continue
            recs.append(dict(vol_ml=float(bl["vol_ml"]), diam_mm=float(bl["diam_mm"]),
                             emb=np.asarray(bl["emb"], np.float64)))
            ys.append(_fate_label(bl["id"], float(bl["vol_ml"]), fu))
            pid_.append(pidx); split.append(v["split"]); thick.append(sp)
    ys = np.array(ys); pid_ = np.array(pid_); split = np.array(split); thick = np.array(thick)
    dev = split != "test"
    print(f"acquisition-domain stratification dev={dev.sum()} lesions/{len(set(pid_[dev]))} patients")
    print(f"  slice-thickness distribution(mm): {dict(zip(*np.unique(np.round(thick[dev],2), return_counts=True)))}")
    # split into 2 groups: thin vs thick (median cut)
    med = np.median(thick[dev])
    groups = {"thin(≤%.1fmm)" % med: thick <= med, "thick(>%.1fmm)" % med: thick > med}
    print(f"  {'group':<16} {'n':>6} {'size-only':>10} {'size+PCA8':>10} {'Δinc':>9}")
    out = {}
    for name, gm in groups.items():
        m = dev & gm
        rd = [recs[i] for i in np.where(m)[0]]; yd = ys[m]; pdv = pid_[m]
        Xs = _size_matrix(rd); emb = np.stack([rd[i]["emb"] for i in range(len(rd))])
        base = _cv_macrof1(Xs, yd, pdv)
        aug = _cv_macrof1_with_pca(Xs, emb, yd, pdv, 8)
        print(f"  {name:<16} {m.sum():>6} {base:>10.4f} {aug:>10.4f} {aug-base:>+9.4f}")
        out[name] = dict(n=int(m.sum()), size_only=round(base,4), size_pca8=round(aug,4), inc=round(aug-base,4))
    print("  → whether size baseline consistently dominates across thickness groups and embedding increments stay small = see above (acquisition-domain robustness)")
    json.dump(dict(median_thickness=float(med), groups=out),
              open(os.path.join(RESULTS_DIR, "voxel_strata.json"), "w"), indent=2, ensure_ascii=False)
    print("saved: results/voxel_strata.json")


if __name__ == "__main__":
    main()
