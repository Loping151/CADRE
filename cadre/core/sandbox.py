"""CADRE feature-function sandbox: AST whitelist + leakage canary.

LLM-generated feature code is untrusted. This module applies two gates before
execution:
  1. Static AST whitelist: only pure expressions / simple control flow,
     whitelisted names, and a numpy/math subset; import, file, network, dunder,
     reflection, global assignment, and unauthorized calls are rejected.
  2. Dynamic canary: for each record, randomizing the forbidden fields (outcome
     proxies the feature must not see) must leave the output unchanged, proving
     the feature did not read anything off-limits.

A feature function takes one dict record (whitelisted baseline fields) and
returns a float. The LLM emits a pure `def feature(r): ...`. The source is parsed
to an AST, validated, then compiled and executed in a restricted namespace (no
__builtins__).

This is defense-in-depth, not absolute security. It pairs with the data loader's
schema-level isolation (the record simply has no outcome fields). For stronger
isolation the untrusted code can first run in a resource-limited subprocess (see
run_feature_isolated).
"""
from __future__ import annotations
import ast
import math
import numpy as np

# Keys a record may expose (matches the data loader baseline whitelist).
ALLOWED_KEYS = {"vol_ml", "diam_mm", "organ", "centroid", "emb", "patient"}
# Whitelisted subkeys of r["patient"] (matches data.make_patient_context); nested access is also checked.
PATIENT_SUBKEYS = {"n_lesions", "total_burden_ml", "log_total_burden",
                   "organ_diversity", "mean_log_vol", "std_log_vol", "max_vol_ml"}

# Callable functions (numpy/math subset + numeric builtins).
ALLOWED_CALLS = {
    "abs", "min", "max", "len", "sum", "float", "int", "round", "sorted",
    # numpy is reached via np. (see ALLOWED_ATTR_ROOT)
    # math is reached via math.
}
# Allowed attribute roots (np.* / math.*).
ALLOWED_ATTR_ROOT = {"np", "math"}
ALLOWED_NP_ATTR = {
    "mean", "std", "sum", "abs", "max", "min", "median", "percentile",
    "linalg", "norm", "log", "log1p", "exp", "sqrt", "clip", "dot",
    "argmax", "argmin", "array", "asarray", "concatenate", "var", "ptp",
    "pi", "e", "maximum", "minimum", "where", "sign", "tanh", "power",
}
ALLOWED_MATH_ATTR = {"log", "log1p", "exp", "sqrt", "sin", "cos", "pi", "e", "fabs"}
# The only methods allowed on record-derived objects (r / r["emb"] / r["patient"] ...):
# safe numeric reductions. Everything else (.get/.update/.tofile/.items/.values/.__*__)
# is rejected to block subscript-whitelist bypass and mutation/file-write surfaces.
ALLOWED_RECORD_METHODS = {"mean", "std", "sum", "max", "min", "var", "ptp",
                          "argmax", "argmin", "clip", "dot", "reshape", "flatten", "ravel"}

# Forbidden AST nodes (dangerous, abusable, or DoS-prone).
_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
    ast.Lambda, ast.ClassDef, ast.With, ast.AsyncWith,
    ast.Try, ast.Raise, ast.Delete, ast.Yield, ast.YieldFrom, ast.Await,
    # Loops are banned (prevent infinite/expensive loops; features are pure vectorized expressions).
    ast.For, ast.While, ast.AsyncFor,
    # Comprehensions/generators are banned (hidden loops + scope-escape surface).
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    # Other abusable constructs.
    ast.Starred, ast.NamedExpr,  # walrus
    ast.FormattedValue, ast.JoinedStr,  # f-string
)


class SandboxError(Exception):
    pass


def _value_root_name(node):
    """Return the Name id at the bottom of an attribute/subscript chain (used to
    test whether an expression is rooted in the record parameter).
    E.g. the root of r["patient"]["x"].mean is 'r'; of np.linalg.norm it is 'np'."""
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


class _Validator(ast.NodeVisitor):
    """AST whitelist validator. Any violation raises SandboxError."""

    def __init__(self):
        self.func_arg = None  # name of the feature function's record parameter

    def visit(self, node):
        if isinstance(node, _FORBIDDEN_NODES):
            raise SandboxError(f"forbidden syntax: {type(node).__name__}")
        return super().visit(node)

    def visit_Attribute(self, node):
        # Ban dunder / reflection.
        if node.attr.startswith("__"):
            raise SandboxError(f"forbidden dunder attribute: {node.attr}")
        # Methods on record-derived objects (chain rooted in the parameter):
        # allow only safe numeric reductions; block .get/.update/.tofile/.items/.values
        # (whitelist bypass / mutation / file write).
        if _value_root_name(node.value) == self.func_arg:
            if node.attr not in ALLOWED_RECORD_METHODS:
                raise SandboxError(f"forbidden method on record-derived object: {node.attr}"
                                   f" (only {sorted(ALLOWED_RECORD_METHODS)} allowed)")
        elif isinstance(node.value, ast.Name):
            root = node.value.id
            if root == "np" and node.attr not in ALLOWED_NP_ATTR:
                raise SandboxError(f"forbidden np attribute: {node.attr}")
            if root == "math" and node.attr not in ALLOWED_MATH_ATTR:
                raise SandboxError(f"forbidden math attribute: {node.attr}")
        elif isinstance(node.value, ast.Attribute):
            # Two-level attributes such as np.linalg.norm.
            if node.attr not in ALLOWED_NP_ATTR | {"norm"}:
                raise SandboxError(f"forbidden second-level attribute: {node.attr}")
        self.generic_visit(node)

    def visit_Assign(self, node):
        # Forbid assignment to record-derived objects (prevent mutating shared patient/emb).
        self._check_no_record_target(node.targets)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self._check_no_record_target([node.target])
        self.generic_visit(node)

    def _check_no_record_target(self, targets):
        for t in targets:
            if isinstance(t, (ast.Subscript, ast.Attribute)) and _value_root_name(t) == self.func_arg:
                raise SandboxError("assignment to record-derived object is forbidden (prevent mutation)")

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Name):
            if f.id not in ALLOWED_CALLS:
                raise SandboxError(f"forbidden call: {f.id}")
        elif isinstance(f, ast.Attribute):
            pass  # attribute calls are checked by visit_Attribute
        else:
            raise SandboxError("forbidden call form")
        self.generic_visit(node)

    def visit_Name(self, node):
        # Forbid access to suspicious global names.
        bad = {"__builtins__", "eval", "exec", "compile", "open", "globals",
               "locals", "vars", "getattr", "setattr", "delattr", "input",
               "__import__", "exit", "quit", "breakpoint"}
        if node.id in bad:
            raise SandboxError(f"forbidden name: {node.id}")
        self.generic_visit(node)

    def visit_Subscript(self, node):
        # Enforce the record-key whitelist: r["..."] keys must be constant strings in ALLOWED_KEYS.
        # (Only subscripts of the record parameter are enforced; numeric indexing like e[0] is allowed.)
        if (isinstance(node.value, ast.Name) and self.func_arg
                and node.value.id == self.func_arg):
            key = node.slice
            # py3.9+ exposes the slice as the value node directly
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value not in ALLOWED_KEYS:
                    raise SandboxError(f"forbidden record key access: {key.value!r} (only {sorted(ALLOWED_KEYS)} allowed)")
            else:
                raise SandboxError("record subscript must be a whitelisted string constant")
        # Nested r["patient"]["subkey"]: enforce the patient-subkey whitelist (defense-in-depth).
        elif (isinstance(node.value, ast.Subscript) and isinstance(node.value.value, ast.Name)
              and self.func_arg and node.value.value.id == self.func_arg
              and isinstance(node.value.slice, ast.Constant) and node.value.slice.value == "patient"):
            key = node.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value not in PATIENT_SUBKEYS:
                    raise SandboxError(f"forbidden patient subkey access: {key.value!r} (only {sorted(PATIENT_SUBKEYS)} allowed)")
            else:
                raise SandboxError("patient subkey subscript must be a whitelisted string constant")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.decorator_list:
            raise SandboxError("decorators are forbidden")
        if node.args.defaults or node.args.kw_defaults or node.args.kwarg or node.args.vararg:
            raise SandboxError("feature must not have defaults / variadic arguments")
        # Annotations are evaluated at compile/exec time in the parent process, an attack surface. Ban all annotations.
        if node.returns is not None or any(a.annotation is not None for a in node.args.args):
            raise SandboxError("type annotations are forbidden (annotations are evaluated at compile time, an attack surface)")
        self.generic_visit(node)


def _build_namespace():
    """Build the restricted execution namespace (minimal whitelist; the AST check is
    the primary gate, this is the second layer). Exposes only the builtins behind
    ALLOWED_CALLS plus a restricted __import__ that numpy needs to run."""
    import builtins as _b
    safe = {k: getattr(_b, k) for k in ALLOWED_CALLS if hasattr(_b, k)}
    # Under a restricted __builtins__, some numpy code paths look up __import__; provide a
    # restricted version that allows only numpy/math and rejects everything else.
    def _safe_import(name, *a, **k):
        if name.split(".")[0] in {"numpy", "math"}:
            import importlib
            return importlib.import_module(name)
        raise SandboxError(f"forbidden import: {name}")
    safe["__import__"] = _safe_import
    return {"__builtins__": safe, "np": np, "math": math}


def compile_feature(src: str):
    """Parse and validate LLM feature source, returning a callable feature(record)->float.
    src must define `def feature(r): ...` and return a single scalar."""
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise SandboxError(f"syntax error: {e}")
    # Only one top-level def feature is allowed.
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise SandboxError("must define exactly one function")
    fn = tree.body[0]
    if fn.name != "feature":
        raise SandboxError("the function must be named feature")
    if len(fn.args.args) != 1:
        raise SandboxError("feature must take exactly one argument (record)")
    v = _Validator()
    v.func_arg = fn.args.args[0].arg  # record parameter name, used by the key whitelist
    v.visit(tree)
    ns = _build_namespace()
    try:
        exec(compile(tree, "<feature>", "exec"), ns)  # restricted ns, already AST-whitelisted
    except Exception as e:
        raise SandboxError(f"compilation failed: {e}")
    return ns["feature"]


def leakage_canary(feature_fn, records, forbidden_probe_keys=None, n=64, seed=0):
    """Leakage canary: the record should contain no outcome field (the schema already
    isolates them), but additionally verify the feature is insensitive to injected
    fake outcome fields. Copy each record, inject random fake fields (simulated
    outcome proxies), and require the output to stay unchanged."""
    rng = np.random.RandomState(seed)
    # Broad set of fake outcome key names; also injected inside r["patient"] to catch nested reads.
    probe_keys = forbidden_probe_keys or ["fate", "vol_ratio", "fu_vol", "ttv_fu",
                                          "y", "label", "persist", "disappear", "fu", "outcome", "fu_vol_ml"]
    idx = rng.choice(len(records), size=min(n, len(records)), replace=False)
    for i in idx:
        r = records[i]
        base = float(feature_fn(dict(r)))
        r2 = dict(r)
        for k in probe_keys:
            r2[k] = float(rng.randn())  # inject random fake outcome (top level)
        if isinstance(r2.get("patient"), dict):  # also inject inside patient (nested)
            pc = dict(r2["patient"])
            for k in probe_keys:
                pc[k] = float(rng.randn())
            r2["patient"] = pc
        probed = float(feature_fn(r2))
        if not np.isclose(base, probed, equal_nan=True):
            raise SandboxError("leakage: feature is sensitive to injected outcome fields")
    return True


def _record_to_pure(r):
    """Convert a whitelisted record to plain JSON-serializable Python for the subprocess."""
    pure = {
        "vol_ml": float(r["vol_ml"]), "diam_mm": float(r["diam_mm"]),
        "organ": str(r["organ"]),
        "centroid": None if r.get("centroid") is None else [float(x) for x in r["centroid"]],
        "emb": None if r.get("emb") is None else [float(x) for x in r["emb"]],
    }
    # Forward patient-level baseline context to the isolated subprocess (otherwise
    # r["patient"][...] features would KeyError). Forward only whitelisted subkeys so no
    # extra patient-dict keys can leak into the worker (defense-in-depth).
    if r.get("patient") is not None:
        pure["patient"] = {k: float(r["patient"][k]) for k in PATIENT_SUBKEYS if k in r["patient"]}
    return pure


def run_feature_isolated(src: str, sample_records, cpu_sec=10, mem_mb=1024, timeout=20):
    """Run feature code in a resource-limited subprocess (defense-in-depth: the first
    execution of untrusted LLM code is jailed). Returns list[float] or raises
    SandboxError. The parent sets CPU/memory rlimits plus a wall-clock timeout."""
    import os, sys, json, subprocess, resource
    worker = os.path.join(os.path.dirname(__file__), "sandbox_worker.py")
    payload = json.dumps({"src": src, "samples": [_record_to_pure(r) for r in sample_records]})

    def _limit():
        # Self-limit inside the child: CPU seconds and address space (memory), to stop runaway loops/allocations.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        b = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (b, b))

    try:
        p = subprocess.run([sys.executable, worker], input=payload, capture_output=True,
                           text=True, timeout=timeout, preexec_fn=_limit,
                           env={"PATH": os.environ.get("PATH", ""), "OPENBLAS_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired:
        raise SandboxError(f"subprocess timeout (>{timeout}s): suspected infinite loop / resource abuse")
    if p.returncode != 0:
        raise SandboxError(f"subprocess exited abnormally rc={p.returncode}: {p.stderr[-200:]}")
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        raise SandboxError(f"could not parse subprocess output: {p.stdout[:200]}")
    if not out.get("ok"):
        raise SandboxError(f"rejected inside subprocess: {out.get('error')}")
    return out["values"]


def safe_make_feature(src: str, records, isolate=False, n_isolate=48):
    """Full flow: compile (AST whitelist) -> [optional subprocess first-run breaker]
    -> canary leakage check -> return the feature function.

    Security notes:
    - The real security boundary is the AST whitelist plus the restricted namespace
      (blocking import/file/network/dunder/dangerous builtins/loops).
    - The subprocess layer (isolate=True) is a DoS resource breaker and first-run
      crash isolator, not a full sandbox: it only matters when whitelisted code is
      too expensive (infinite loop / memory blow-up / native crash), and only for
      n_isolate samples. After it passes, the bulk runs in the main process without
      rlimits (a known limitation; since the AST whitelist already blocks
      file/network/import, the residual bulk risk is DoS only, which is low for the
      pure vectorized expressions this pipeline uses).
    - The consistency cross-check uses atol=1e-4 (worker emb is float32, main process
      is float64; tolerate the precision gap).
    """
    fn = compile_feature(src)
    if isolate:
        rng = np.random.RandomState(0)
        idx = rng.choice(len(records), size=min(n_isolate, len(records)), replace=False)
        iso_vals = run_feature_isolated(src, [records[i] for i in idx])  # first run inside the subprocess breaker
        for j, i in enumerate(idx):
            mv = float(fn(dict(records[i])))
            both_nan = np.isnan(mv) and np.isnan(iso_vals[j])
            # atol relaxed to 1e-4: worker emb is float32 vs main-process float64 (precision gap)
            if not both_nan and not np.isclose(mv, iso_vals[j], rtol=1e-3, atol=1e-4, equal_nan=True):
                raise SandboxError(f"isolated/main-process evaluation mismatch (possible environment dependency): {mv} vs {iso_vals[j]}")
    leakage_canary(fn, records)
    return fn
