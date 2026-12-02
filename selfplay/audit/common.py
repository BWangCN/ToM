"""Shared helpers of the phase-0 audit scripts."""
from __future__ import annotations

import argparse
import json

from .. import config as C
from .. import gpu

ROLES = ("attacker", "defender")


def setup(name, need_mib=None, seed=0, argv=None, extra=None):
    """Parse --config / --seed, check the section-0 paths, open the run directory and (if need_mib) take a GPU."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=seed)
    for a, kw in (extra or {}).items():
        ap.add_argument(a, **kw)
    args = ap.parse_args(argv)
    cfg = C.load(args.config)
    paths = C.check_paths(cfg)
    run = C.start_run(name, cfg, args.seed)
    log = open(run / "log.txt", "a")

    def say(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say("run directory", run)
    if need_mib:
        i, gpus = gpu.pick(need_mib, cfg["machine"]["gpu_margin"], cfg["machine"]["gpus"], log=say)
        json.dump({"picked": i, "gpus": gpus, "need_mib": need_mib}, open(run / "gpu.json", "w"), indent=1)
    return args, cfg, paths, run, say


def val_examples(ds, n):
    """n examples spread evenly over a cached dataset."""
    step = max(1, len(ds) // n)
    return [ds[i] for i in range(0, step * n, step)][:n]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]
