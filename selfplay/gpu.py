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


def pick_two(need_main, need_side, margin=0.2, allowed=None, log=print):
    """A device for the learner and one for the frozen models (reference, opponent). Both go on one GPU if it holds
    both peaks plus the margin, otherwise on two. Sets CUDA_VISIBLE_DEVICES; -> ("cuda:0", "cuda:0" or "cuda:1")."""
    gpus = [g for g in query() if allowed is None or g["index"] in allowed]
    log("nvidia-smi: " + ", ".join(f"gpu{g['index']} free {g['free_mib']} MiB" for g in gpus)
        + f"; need {need_main} + {need_side} MiB + {int(margin * 100)} %")
    both = [g for g in gpus if g["free_mib"] >= (need_main + need_side) * (1 + margin)]
    if both:
        g = max(both, key=lambda g: g["free_mib"])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g["index"])
        log(f"-> gpu{g['index']} for both")
        return "cuda:0", "cuda:0"
    main = [g for g in gpus if g["free_mib"] >= need_main * (1 + margin)]
    if not main:
        raise RuntimeError(f"no GPU has {int(need_main * (1 + margin))} MiB free for the learner; not starting")
    m = max(main, key=lambda g: g["free_mib"])
    side = [g for g in gpus if g["index"] != m["index"] and g["free_mib"] >= need_side * (1 + margin)]
    if not side:
        raise RuntimeError(f"no second GPU has {int(need_side * (1 + margin))} MiB free for the frozen models; not starting")
    s = max(side, key=lambda g: g["free_mib"])
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{m['index']},{s['index']}"
    log(f"-> gpu{m['index']} for the learner, gpu{s['index']} for the frozen models")
    return "cuda:0", "cuda:1"
