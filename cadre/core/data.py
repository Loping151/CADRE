"""CADRE data loading with baseline-only schema isolation.

Core invariant: feature functions only ever see whitelisted baseline (BL) fields
and are physically prevented from seeing any follow-up/outcome field (fate,
vol_ratio, follow-up volume, persist/disappear, ttv_fu). Labels are held
separately by this module and never enter a feature record.

Four-class fate computation (aligned with the project fate_label as the single
source of truth):
  disappear = a BL lesion_id with no follow-up match; otherwise
  r = vol_FU / vol_BL -> shrink (<0.7) / grow (>1.3) / stable.
Follow-up volume is used only here; the label is computed inside this module and
only the integer class is emitted, never the intermediate quantities.
"""
from __future__ import annotations
import os, sys
import numpy as np

from cadre._paths import SRC_DIR
sys.path.insert(0, SRC_DIR)
from data.dataset import load_patients  # noqa: E402

FATES = ["stable", "shrink", "grow", "disappear"]
SHRINK, GROW = 0.7, 1.3

# Baseline fields a feature function may see (whitelist). No FU/outcome field is listed.
# patient: patient-level baseline context (systemic / anatomical spread), computed only
# from the patient's own BL lesions; contains no FU/outcome. At prediction time all of a
# patient's BL lesions are visible.
BL_WHITELIST = ("vol_ml", "diam_mm", "organ", "centroid", "emb", "patient")


def _fate_label(bl_id, vol_bl, fu_by_id):
    """Single source of truth for labels. Uses FU info but returns only the class index, never intermediates."""
    if bl_id not in fu_by_id:
        return FATES.index("disappear")
    r = fu_by_id[bl_id] / max(vol_bl, 1e-6)
    if r < SHRINK:
        return FATES.index("shrink")
    if r > GROW:
        return FATES.index("grow")
    return FATES.index("stable")


def make_patient_context(bls):
    """Compute patient-level context from all of a patient's BL lesions (those with an
    emb); BL only, no FU/outcome. Exposes systemic/anatomical metadata to feature
    functions. Estimand: at prediction time all BL lesions of the same patient are
    visible (within-patient setting; see Methods)."""
    vols = np.array([float(b["vol_ml"]) for b in bls], np.float64)
    organs = [str(b["organ"]) for b in bls]
    logv = np.log1p(vols)
    return {
        "n_lesions": float(len(bls)),                       # lesion count (burden proxy)
        "total_burden_ml": float(vols.sum()),               # total tumor burden
        "log_total_burden": float(np.log1p(vols.sum())),
        "organ_diversity": float(len(set(organs))),         # number of involved organs
        "mean_log_vol": float(logv.mean()),                 # size distribution
        "std_log_vol": float(logv.std()),                   # size heterogeneity
        "max_vol_ml": float(vols.max()),
    }


def make_bl_record(bl, patient_ctx):
    """Build a whitelist-only BL feature record from an internal lesion dict.
    This is the only input a feature function receives; FU/outcome is physically isolated.
    patient_ctx: patient-level BL context (shared across the patient, from make_patient_context)."""
    return {
        "vol_ml": float(bl["vol_ml"]),
        "diam_mm": float(bl["diam_mm"]),
        "organ": str(bl["organ"]),
        "centroid": np.asarray(bl["centroid"], np.float32),  # (3,)
        "emb": None if bl["emb"] is None else np.asarray(bl["emb"], np.float32),
        "patient": patient_ctx,                              # patient-level BL context (read-only)
    }


def load_bl_only(encoder="ctfm"):
    """Return the BL-only discovery dataset.
    records: list[dict]   each a whitelist BL record (the only feature-function input)
    y:       np.ndarray   4-class fate integer labels (aligned with records; hidden from features)
    pid:     np.ndarray   patient id (for grouped CV / permutation)
    split:   np.ndarray   original split (train/val/test; test used for held-out confirmation)
    Only BL lesions that have an emb are kept (consistent with the main project).
    """
    P = load_patients(encoder=encoder)
    records, ys, pids, splits = [], [], [], []
    for pidx, v in P.items():
        fu_by_id = {l["id"]: float(l["vol_ml"]) for l in v["fu"]}  # label use only; never enters a record
        bls = [bl for bl in v["bl"] if bl["emb"] is not None]
        if not bls:
            continue
        ctx = make_patient_context(bls)  # patient-level BL context (BL only, no outcome)
        for bl in bls:
            records.append(make_bl_record(bl, ctx))
            ys.append(_fate_label(bl["id"], float(bl["vol_ml"]), fu_by_id))
            pids.append(pidx)
            splits.append(v["split"])
    return records, np.array(ys, np.int64), np.array(pids), np.array(splits)


if __name__ == "__main__":
    recs, y, pid, split = load_bl_only("ctfm")
    import collections
    print(f"BL records={len(recs)}  patients={len(set(pid))}")
    print(f"fate distribution: {dict(zip(FATES, np.bincount(y, minlength=4)))}")
    print(f"split: {dict(collections.Counter(split))}")
    print(f"record fields (whitelist): {list(recs[0].keys())}")
    print(f"emb dim: {recs[0]['emb'].shape}")
    # Leakage self-check: a record must contain no outcome field.
    forbidden = {"fate", "vol_ratio", "fu", "persist", "disappear", "ttv_fu", "y"}
    leaked = forbidden & set(recs[0].keys())
    print(f"leakage self-check: {'❌ leaked ' + str(leaked) if leaked else '✓ no outcome field'}")
