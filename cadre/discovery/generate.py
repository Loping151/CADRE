"""CADRE LLM feature-generation loop: hypothesis -> feature code -> sandbox check.

An LLM proposes interpretable hypotheses and emits one scalar feature function
per hypothesis. The pipeline:
  1. Give the LLM a whitelist of available fields, the task, constraints, and a
     few examples, then ask it for N feature functions.
  2. Run every candidate through the sandbox (AST whitelist + leakage canary);
     keep only those that pass.
  3. Hand the surviving features to run_discovery for validation
     (patient-grouped CV + permutation + FDR + held-out confirmation).

Design constraints:
  - LLM-generated code is untrusted and must pass the sandbox.
  - The full hypothesis family is generated and locked before any validation, so
    adaptive fishing cannot inflate the FDR.
  - The LLM is told only the whitelisted baseline fields, never any outcome field.
"""
from __future__ import annotations
import os, sys, json, re

from cadre.core.sandbox import safe_make_feature, SandboxError

# Field spec shown to the LLM (baseline whitelist only; no outcome fields).
FIELD_SPEC = """\
你能用的 record 字段(每个病灶的**基线(baseline)**信息,只有这些):
  r["vol_ml"]    : float, 病灶体积(mL)
  r["diam_mm"]   : float, 病灶直径(mm)
  r["organ"]     : str,   器官名(如 "Lung","Liver","Lymph node","Skeleton","Soft tissue / Skin" 等)
  r["centroid"]  : np.ndarray shape (3,), 病灶质心体素坐标 [x,y,z]
  r["emb"]       : np.ndarray shape (D,), 冻结 CT 基础模型的病灶嵌入(D=512/128/768)
  r["patient"]   : dict, 该病灶所属**患者的基线整体上下文**(systemic / 解剖播散),子键:
        ["n_lesions"]         : float, 患者基线病灶总数(肿瘤负荷/播散代理)
        ["total_burden_ml"]   : float, 患者所有基线病灶体积之和
        ["log_total_burden"]  : float, log1p(总负荷)
        ["organ_diversity"]   : float, 患者累及的不同器官数
        ["mean_log_vol"]      : float, 患者病灶 log 体积均值
        ["std_log_vol"]       : float, 患者病灶 log 体积标准差(尺寸异质性)
        ["max_vol_ml"]        : float, 患者最大病灶体积
   (这些只由患者**自身基线病灶**算出, 不含任何随访/结局信息。病灶命运常呈患者级聚集,
    故"该病灶在其患者整体中的相对位置"或"患者系统性负荷"可能携带 size 之外的信号。)
"""

PROMPT_TEMPLATE = """\
你是医学影像特征发现助手。任务:为预测**纵向 CT 病灶的演化命运**,设计 {n} 个**单标量特征函数**。

{field_spec}

严格约束(违反则被自动丢弃):
1. 只定义一个函数,签名必须是 `def feature(r):`,返回一个 float。
2. 只能用上面列出的 r 字段、numpy(以 np. 调用)、math。禁止 import、文件、网络、任何其他东西。
3. 不要访问 r 里上面没列出的任何键(只有上面列出的字段存在;r["patient"] 的子键也只有上面那些)。
4. 每个特征应体现一个**可解释的生物学/影像学假设**(如"嵌入的某种范数反映病灶异质性",
   或"病灶体积占患者总负荷的比例反映其在系统性疾病中的相对主导地位")。
   评估标准是该特征在**病灶大小(size)基线之上**的增量,所以纯粹反映 size 的特征不会得分;
   有价值的是 size 之外的信号(器官特异性、患者系统性上下文、嵌入异质性等)。

输出格式:严格的 JSON 数组,每个元素是 {{"hypothesis": "一句话假设", "code": "def feature(r):\\n    return ..."}}。
只输出 JSON 数组,不要其他文字。生成 {n} 个,尽量多样(嵌入统计/几何/器官/患者系统性上下文/组合)。
"""


def build_prompt(n=8):
    return PROMPT_TEMPLATE.format(n=n, field_spec=FIELD_SPEC)


def _extract_json_array(text):
    """Extract a JSON array from LLM output, tolerating ```json fences and surrounding noise."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        i, j = text.find("["), text.rfind("]")
        if i >= 0 and j > i:
            text = text[i:j + 1]
    return json.loads(text)


def generate_features(backend, records, n=8, max_retry=1, isolate=True, audit_path=None):
    """Generate n candidate features via the LLM, filter them through the sandbox,
    and return [(name, hypothesis, fn, src), ...]. All generation and checking
    happens before validation, which locks the hypothesis family.
    isolate=True runs untrusted code first in a resource-limited subprocess.
    audit_path: if set, save the raw LLM output plus accept/reject details so the
    run is reproducible.
    """
    prompt = build_prompt(n)
    # Reasoning models can be slow when emitting many features; allow a generous timeout.
    raw = backend.complete(prompt, timeout=float(os.environ.get("LLM_GEN_TIMEOUT", "600")))
    audit = {"prompt": prompt, "raw_output": raw, "accepted": [], "rejected": []}
    try:
        items = _extract_json_array(raw)
    except Exception as e:
        print(f"  [gen] JSON parse failed: {e}\n  first 200 chars of raw output:\n{raw[:200]}")
        audit["parse_error"] = str(e)
        _save_audit(audit, audit_path)
        return []
    out, seen = [], set()
    for k, it in enumerate(items):
        hyp = str(it.get("hypothesis", f"hyp_{k}"))[:120]
        src = it.get("code", "")
        if src in seen:  # exact-string dedup; semantic dedup happens downstream in run_discovery
            audit["rejected"].append({"hyp": hyp, "src": src, "reason": "duplicate"})
            continue
        seen.add(src)
        try:
            fn = safe_make_feature(src, records, isolate=isolate)
        except SandboxError as e:
            print(f"  [reject] {hyp[:50]} :: {str(e)[:50]}")
            audit["rejected"].append({"hyp": hyp, "src": src, "reason": str(e)})
            continue
        name = f"llm_{k}_" + re.sub(r"[^a-zA-Z0-9]+", "_", hyp.lower())[:24]
        out.append((name, hyp, fn, src))
        audit["accepted"].append({"name": name, "hyp": hyp, "src": src})
        print(f"  [keep] {name}")
    print(f"  generated {len(items)} → passed sandbox {len(out)} (isolate={'on' if isolate else 'off'})")
    _save_audit(audit, audit_path)
    return out


def _save_audit(audit, path):
    if not path:
        return
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(audit, open(path, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Self-test: generate a batch from real data to exercise generation + sandbox only (no stats).
    from cadre.core.data import load_bl_only
    from cadre.core.llm_backend import get_backend
    recs, y, pid, split = load_bl_only("ctfm")
    print(f"records={len(recs)}")
    with get_backend() as be:
        feats = generate_features(be, recs, n=6)
    print(f"\nfinal usable features: {[f[0] for f in feats]}")
    for name, hyp, fn, src in feats[:3]:
        print(f"\n--- {name}\nhypothesis: {hyp}\n{src}\n→ sample value: {fn(recs[0]):.4f}")
