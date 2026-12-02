"""Regenerate the primary locked-family discovery record (Table I / Fig 3) from the
authoritative dual-null run, so the artifact is real and reproducible.

Background: an earlier `discovery_ctfm_llm.json` was a hand-reconstructed placeholder
(cv_macroF1=0 for all rows, perm_p==fdr_q, empty llm_features) and is not reproducible.
The authoritative per-feature statistics for the locked 16-member CT-FM family live in
`null_compare_ctfm.json` (macroF1, ICC, within-patient p, free-null p; n_perm=999). The
only quantity not stored there is the BH-FDR q-value, which is a deterministic function of
the within-patient p-values. This script recomputes it and writes a clean record, so the
file matches the within_p it reports and Fig 3 is drawn from real numbers.

Run: python -m cadre.experiments.regen_discovery_llm
"""
from __future__ import annotations
import json, os
from cadre._paths import RESULTS_DIR
from cadre.core.validation import bh_fdr

SRC = os.path.join(RESULTS_DIR, "null_compare_ctfm.json")
DST = os.path.join(RESULTS_DIR, "discovery_ctfm_llm.json")


def main():
    nc = json.load(open(SRC))
    feats = nc["features"]
    within_p = [float(f["within_p"]) for f in feats]
    q = bh_fdr(within_p)                      # deterministic BH-FDR over the locked family
    out_feats = []
    for f, qi in zip(feats, q):
        out_feats.append(dict(
            name=f["name"], tier=f["tier"],
            cv_macroF1=round(float(f["macroF1"]), 4),
            icc=round(float(f["icc"]), 4),
            perm_p=round(float(f["within_p"]), 4),     # within-patient null (cluster-valid)
            free_p=round(float(f["free_p"]), 4),       # lesion-exchangeable null (comparator)
            fdr_q=round(float(qi), 4),
            flag=f.get("flag", ""),
            status="ok",
        ))
    existing_llm_features = {}
    if os.path.exists(DST):
        try:
            with open(DST) as f:
                existing = json.load(f)
            if isinstance(existing.get("llm_features"), dict):
                existing_llm_features = existing["llm_features"]
        except (OSError, json.JSONDecodeError):
            pass

    record = dict(
        encoder="ctfm", mode="llm",
        note=("primary locked feature family (Table I / Fig 3). Per-feature dual-null "
              "statistics from null_compare_ctfm.json; fdr_q = BH-FDR over the "
              "locked family computed from perm_p (within-patient null). Regenerate with "
              "python -m cadre.experiments.regen_discovery_llm."),
        n_perm=int(nc.get("n_perm", 999)),
        family_size=len(out_feats),
        n_free_only_fp=int(nc.get("n_free_only_fp", sum(f["flag"] == "FREE-ONLY-FP" for f in feats))),
        llm_features=existing_llm_features,
        features=out_feats,
    )
    with open(DST, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    passed = [f["name"] for f in out_feats if f["fdr_q"] < 0.05]
    print(f"wrote {DST}")
    print(f"  family_size={len(out_feats)}  preserved_llm_features={len(existing_llm_features)}  pass FDR<0.05: {passed}")
    print(f"  min fdr_q={min(f['fdr_q'] for f in out_feats):.4f}  (recomputed from {SRC})")


if __name__ == "__main__":
    main()
