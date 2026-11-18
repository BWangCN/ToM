"""Serve a pi0.5 policy over stdin/stdout JSON lines, so a process in another conda env (feint_def.duel in `cosmos`)
can use it as the attacker. One request per line: {"cmd": "reset"} or {"cmd": "act", "image": <base64 PNG>,
"instruction": str, "state": [5 floats]} -> {"action": [cx, cy]}.

~/miniconda3/envs/lerobot/bin/python -m feint_pi05.serve --checkpoint <dir> --n-action-steps 2
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys

import numpy as np
from PIL import Image

from .policy import load_policy


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-action-steps", type=int, default=2)
    a = ap.parse_args(argv)
    p = load_policy(a.checkpoint, n_action_steps=a.n_action_steps)
    out = sys.stdout
    out.write(json.dumps({"ready": True}) + "\n"); out.flush()
    for line in sys.stdin:
        req = json.loads(line)
        if req["cmd"] == "reset":
            p.reset(); out.write(json.dumps({"ok": True}) + "\n")
        elif req["cmd"] == "act":
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(req["image"]))).convert("RGB"), dtype=np.uint8)
            act = p.act({"image": img, "instruction": req["instruction"], "state": req["state"]})
            out.write(json.dumps({"action": [float(v) for v in np.asarray(act).reshape(-1)[:2]]}) + "\n")
        else:
            out.write(json.dumps({"error": "unknown cmd"}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
