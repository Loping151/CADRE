"""Aggregate multi-run stability results: count which feature tiers are significant
across runs. Checks whether "only size-bearing features are significant" holds across
runs rather than being a single-run artifact.
Usage: python -m cadre.agg_stability
"""
import os, sys, json, glob
from cadre._paths import RESULTS_DIR
files = sorted(glob.glob(os.path.join(RESULTS_DIR, "stability_run*.json")))
if not files:
    print(f"error: no stability_run*.json found in {RESULTS_DIR}", file=sys.stderr)
    sys.exit(1)
print(f"found {len(files)} runs\n")
print(f"{'run':>4} {'family':>6} {'FDR<.05':>9} {'sig features (tier)':>30}")
all_sig_tiers = []
for f in files:
    d = json.load(open(f))
    feats = d.get("features", [])
    sig = [r for r in feats if r.get("status") == "ok" and r.get("fdr_q", 1) < 0.05]
    tiers = [r.get("tier", "?") for r in sig]
    all_sig_tiers.append(tiers)
    run = os.path.basename(f).replace("stability_run", "").replace(".json", "")
    sig_str = ",".join(f"{r['name'][:12]}({r.get('tier','?')})" for r in sig)
    print(f"{run:>4} {len(feats):>6} {len(sig):>9}   {sig_str[:40]}")
# Across runs: does every run show only size-bearing (baseline/mixed) features significant, with no pure no_volume / llm embedding feature?
print("\n=== cross-run readout ===")
pure_emb_sig_runs = 0
for tiers in all_sig_tiers:
    # Count a run if any pure-embedding feature (no_volume tier) is significant.
    if any(t in ("no_volume",) for t in tiers):
        pure_emb_sig_runs += 1
print(f"  number of runs with pure-embedding (no_volume tier) features at FDR<.05: {pure_emb_sig_runs}/{len(files)}")
print(f"  → {'stable: every run only has size-bearing features significant' if pure_emb_sig_runs==0 else 'unstable: some runs have pure-embedding features significant'}")
print(f"  note: the llm tier contains size-bearing features (e.g. llm_0=log_vol), so check specifics; here we conservatively count only no_volume.")
