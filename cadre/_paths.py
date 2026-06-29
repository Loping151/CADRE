"""Path anchors: define every filesystem path in one place, eliminating __file__
arithmetic so results/src/cache locations stay byte-for-byte stable across refactors.

Layout: longct/discovery/cadre/_paths.py
  _PKG_DIR      = longct/discovery/cadre
  DISCOVERY_DIR = longct/discovery
  REPO_ROOT     = longct
"""
import os

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))         # longct/discovery/cadre
DISCOVERY_DIR = os.path.dirname(_PKG_DIR)                     # longct/discovery
REPO_ROOT = os.path.dirname(DISCOVERY_DIR)                    # longct

RESULTS_DIR = os.path.join(DISCOVERY_DIR, "results")          # longct/discovery/results (stable location)
SRC_DIR = os.path.join(REPO_ROOT, "src")                      # longct/src
CACHE_DIR = os.path.join(REPO_ROOT, "cache")                  # longct/cache
