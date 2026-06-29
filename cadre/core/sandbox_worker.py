"""Sandbox subprocess worker (resource-limited, isolated execution of untrusted LLM
feature code).

Invoked as a subprocess by sandbox.run_feature_isolated. Reads JSON {src, samples} from
stdin (samples are the plain-Python form of whitelist records), then inside the child:
AST-whitelist validation -> compile -> evaluate on each sample -> emit JSON
{ok, values|error} on stdout. CPU-time/memory limits are set by the parent via preexec,
and the parent also enforces a wall-clock timeout. This worker imports nothing dangerous,
only numpy/math plus the sandbox validator.
"""
import sys, json
import numpy as np

def main():
    payload = json.load(sys.stdin)
    src = payload["src"]
    samples = payload["samples"]
    # Reuse the main sandbox's AST validation + compilation (re-validated in the child; defense-in-depth).
    # Invariant: this file must sit in the same directory as sandbox.py (cadre/core/). The
    # worker is run directly via subprocess.run([python, <abs path>]); Python puts the script
    # directory at sys.path[0], so `from sandbox import` resolves to the sibling regardless of
    # the parent's CWD/sys.path. Moving this file breaks that silently.
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from sandbox import compile_feature, SandboxError
    try:
        fn = compile_feature(src)
    except SandboxError as e:
        print(json.dumps({"ok": False, "error": f"sandbox: {e}"})); return
    vals = []
    for s in samples:
        # Restore the plain-Python record to the form the feature function expects (centroid/emb -> np.array).
        r = dict(s)
        if "centroid" in r and r["centroid"] is not None:
            r["centroid"] = np.asarray(r["centroid"], np.float32)
        if "emb" in r and r["emb"] is not None:
            r["emb"] = np.asarray(r["emb"], np.float32)
        try:
            v = float(fn(r))
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"runtime: {type(e).__name__}: {e}"})); return
        if not np.isfinite(v):
            print(json.dumps({"ok": False, "error": "nonfinite"})); return
        vals.append(v)
    print(json.dumps({"ok": True, "values": vals}))

if __name__ == "__main__":
    main()
