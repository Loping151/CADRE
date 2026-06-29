"""CADRE LLM backend (pluggable).

OpenAIBackend: talks to a standard OpenAI-compatible /v1/chat/completions endpoint
directly via urllib (no dependency on the openai package). The endpoint and key are
read from the OPENAI_BASE_URL / OPENAI_API_KEY environment variables, or from a local
(git-ignored) `.env`; the model is chosen by model= / OPENAI_MODEL / CADRE_MODEL. The
`complete(prompt) -> str` interface is decoupled from the backend.

Switching model/endpoint:
- Endpoint: OPENAI_BASE_URL (e.g. https://api.openai.com/v1 or any OpenAI-compatible gateway).
- Key:      OPENAI_API_KEY.
- Model:    OPENAI_MODEL / CADRE_MODEL, or get_backend(model=...).

Reproducibility: the locked hypothesis family (natural-language hypotheses + source
code) ships with the repository, and all downstream validation is independent of the
generator and reproducible on its own. The family reported in the paper was produced by
the model documented there. Generated code is never executed here directly (it must
first pass the AST-whitelist sandbox); the backend itself never touches data. The key is
used only for the Authorization header and is never printed or written to disk.
"""
from __future__ import annotations
import os


class LLMBackend:
    """Abstract interface: given a prompt, return text. close() is a no-op by default
    (subclasses with resources override it). Supports the with statement, releasing
    resources even on error."""
    name = "base"

    def complete(self, prompt: str, *, timeout: float = 180) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _load_dotenv(want=("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")):
    """Read selected keys from a local `.env` (local convenience only; the file is git-ignored).
    Lookup order: $CADRE_ENV, otherwise the repo-root .env. Values are used only for
    request headers, never printed or written to disk."""
    cfg = {}
    p = os.environ.get("CADRE_ENV") or os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, ".env")
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            k = k[7:].strip() if k.startswith("export ") else k
            if k not in want:
                continue
            v = v.partition(" #")[0].strip()              # strip inline comment
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]                                # strip matching quotes
            cfg[k] = v
    return cfg


class OpenAIBackend(LLMBackend):
    """Generic OpenAI-compatible backend: talks to standard /v1/chat/completions via
    urllib (no dependency on the openai package).
    Endpoint+key: OPENAI_BASE_URL / OPENAI_API_KEY (or a local .env).
    Model: model= / OPENAI_MODEL / CADRE_MODEL, in that order. Retries on 429/5xx/timeout
    with exponential backoff. The key is used only for the Authorization header and is
    never printed or written to disk."""
    name = "openai"

    def __init__(self, model: str | None = None):
        cfg = _load_dotenv()
        url = (os.environ.get("OPENAI_BASE_URL") or cfg.get("OPENAI_BASE_URL", "")).rstrip("/")
        self.base = url if url.endswith("/v1") else url + "/v1"
        self._key = os.environ.get("OPENAI_API_KEY") or cfg.get("OPENAI_API_KEY", "")
        self.model = (model or os.environ.get("OPENAI_MODEL")
                      or os.environ.get("CADRE_MODEL") or cfg.get("OPENAI_MODEL") or "gpt-4o-mini")
        if not url or not self._key:
            raise RuntimeError("OpenAIBackend: missing base_url/key"
                               " (set environment variables OPENAI_BASE_URL / OPENAI_API_KEY, or a local .env)")

    def complete(self, prompt: str, *, timeout: float = 180, _retries: int = 3) -> str:
        import json, time, urllib.request, urllib.error
        body = json.dumps({"model": self.model,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        last = None
        for attempt in range(_retries):
            req = urllib.request.Request(self.base + "/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {self._key}",
                                                  "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    d = json.loads(resp.read())
                if not d.get("choices"):
                    raise RuntimeError(f"chat/completions returned no choices: {str(d)[:200]}")
                return d["choices"][0].get("message", {}).get("content") or ""
            except urllib.error.HTTPError as e:
                last = RuntimeError(f"chat/completions HTTP {e.code}: "
                                    f"{e.read().decode('utf-8', 'replace')[:200]}")
                if e.code not in (429, 500, 502, 503, 504) or attempt == _retries - 1:
                    raise last
                time.sleep(2 ** attempt)  # exponential backoff for rate-limit / transient errors
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = RuntimeError(f"chat/completions network/timeout: {type(e).__name__}: {str(e)[:150]}")
                if attempt == _retries - 1:
                    raise last
                time.sleep(2 ** attempt)
        raise last


def get_backend(name: str | None = None, model: str | None = None) -> LLMBackend:
    """Factory. name currently supports only 'openai' (urllib direct to /v1/chat/completions). model optionally overrides."""
    name = name or os.environ.get("CADRE_BACKEND", "openai")
    if name == "openai":
        return OpenAIBackend(model=model)
    raise ValueError(f"unknown backend: {name}")


if __name__ == "__main__":
    # Self-test: run one prompt through the current backend to confirm the interface works.
    with get_backend() as be:
        print(f"backend={be.name} model={be.model}")
        out = be.complete("Reply with exactly: BACKEND_OK")
        print(f"reply: {out.strip()[:80]}")
