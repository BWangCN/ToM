"""YAML config, run directories and the seed rule."""
from __future__ import annotations

import copy
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from . import REPO_ROOT

DEFAULT = REPO_ROOT / "configs" / "selfplay" / "base.yaml"


def _update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load(path=None, overrides=None):
    """base.yaml, then `path` on top of it (if it is another file), then `overrides`."""
    cfg = yaml.safe_load(open(DEFAULT))
    if path is not None and Path(path).resolve() != DEFAULT.resolve():
        _update(cfg, yaml.safe_load(open(path)))
    return _update(cfg, overrides)


def resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def check_paths(cfg):
    """The brief's section 0 rule: stop if a path does not exist. Returns the resolved paths."""
    out, missing = {}, []
    for k, v in cfg["paths"].items():
        out[k] = resolve(v)
        if not out[k].exists():
            missing.append(f"{k} = {out[k]}")
    if missing:
        raise FileNotFoundError("missing paths from configs/selfplay: " + "; ".join(missing))
    return out


def git_state():
    def g(*a):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_selfplay": bool(g("status", "--porcelain", "--", "selfplay", "configs/selfplay", "tests/selfplay"))}


def start_run(name, cfg, seed, run=None):
    """OUTPUT_ROOT/runs/<time>-<name>/ (or `run`) with the resolved config, the seed and the git commit."""
    run = Path(run) if run else resolve(cfg["paths"]["output_root"]) / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    yaml.safe_dump(cfg, open(run / "config.yaml", "w"), sort_keys=False)
    json.dump({"name": name, "seed": seed, "git": git_state(), "argv": sys.argv, "host": socket.gethostname(),
               "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, open(run / "run.json", "w"), indent=1)
    return run


def check_seed(seed, kind, cfg):
    """kind = 'eval' (seeds.eval_min <= seed < seeds.eval_max) or 'train' (from seeds.train_min)."""
    s = cfg["seeds"]
    ok = s.get("eval_min", 0) <= seed < s["eval_max"] if kind == "eval" else seed >= s["train_min"]
    if kind not in ("eval", "train") or not ok:
        raise ValueError(f"seed {seed} is not a valid {kind} seed")
    return seed
