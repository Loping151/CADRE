"""Path anchors for CADRE.

In the standalone public repository layout:
  _PKG_DIR      = <repo>/cadre
  DISCOVERY_DIR = <repo>
  REPO_ROOT     = <repo> (or parent dir when nested under longct/discovery/)

Controlled-cohort data loaders (`src/`) and cached embeddings (`cache/`) are not
redistributed in the public repository. Override paths via environment variables:
  CADRE_RESULTS_DIR, CADRE_SRC_DIR, CADRE_CACHE_DIR
"""
import os

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
DISCOVERY_DIR = os.path.dirname(_PKG_DIR)
# Keep backward compatibility if nested under longct/discovery/cadre, otherwise anchor at repo root.
_PARENT = os.path.dirname(DISCOVERY_DIR)
REPO_ROOT = _PARENT if os.path.basename(DISCOVERY_DIR) == "discovery" else DISCOVERY_DIR

RESULTS_DIR = os.environ.get("CADRE_RESULTS_DIR") or os.path.join(DISCOVERY_DIR, "results")
SRC_DIR = os.environ.get("CADRE_SRC_DIR") or os.path.join(REPO_ROOT, "src")
CACHE_DIR = os.environ.get("CADRE_CACHE_DIR") or os.path.join(REPO_ROOT, "cache")
