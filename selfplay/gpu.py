"""Shared-GPU rule (brief section 15): run nvidia-smi before every job and take a GPU only if its free memory covers
the job's peak plus a margin. Call pick() before importing torch; it sets CUDA_VISIBLE_DEVICES."""
from __future__ import annotations

import os
import subprocess


def parse(csv):
    out = []
    for line in csv.strip().splitlines():
        i, used, total = (int(x) for x in line.replace("MiB", "").split(","))
        out.append({"index": i, "used_mib": used, "total_mib": total, "free_mib": total - used})
    return out


def query():
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    return parse(r.stdout)


def choose(gpus, need_mib, margin=0.2, allowed=None):
    """Index of the GPU with the most free memory among those that hold need * (1 + margin); None if none does."""
    ok = [g for g in gpus if (allowed is None or g["index"] in allowed) and g["free_mib"] >= need_mib * (1 + margin)]
    return max(ok, key=lambda g: g["free_mib"])["index"] if ok else None


def pick(need_mib, margin=0.2, allowed=None, log=print):
    gpus = query()
    i = choose(gpus, need_mib, margin, allowed)
    log(f"nvidia-smi: " + ", ".join(f"gpu{g['index']} free {g['free_mib']} MiB" for g in gpus)
        + f"; need {need_mib} MiB + {int(margin * 100)} % -> " + ("none" if i is None else f"gpu{i}"))
    if i is None:
        raise RuntimeError(f"no GPU has {int(need_mib * (1 + margin))} MiB free; not starting")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(i)
    return i, gpus
