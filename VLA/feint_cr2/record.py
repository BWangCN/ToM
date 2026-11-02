"""Roll out chosen episodes with a policy and record an mp4 + per-step reasoning for the results page.

python -m feint_cr2.record --policy cr2 --checkpoint VLA/outputs/cr2_stage2_credited/final --split test_id \
       --indices 297 518 263 211 --out VLA/outputs/showcase
python -m feint_cr2.record --policy pi05 --checkpoint VLA/outputs/pi05_credited/checkpoints/012000/pretrained_model ...
python -m feint_cr2.record --policy honest ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from feint_sim.vla_env import FeintEnv, honest_policy

FFMPEG = "/usr/bin/ffmpeg"


def make_policy(kind, checkpoint, n_action_steps):
    if kind == "cr2":
        from feint_cr2.policy import load_policy
        p = load_policy(checkpoint, n_action_steps=n_action_steps)
        return p.act, p.reset, (lambda: p.last_reasoning)
    if kind == "pi05":
        from feint_pi05.policy import load_policy
        p = load_policy(checkpoint, n_action_steps=n_action_steps)
        return p.act, p.reset, (lambda: "")
    return None, None, None


def write_mp4(frames, path, fps=10, scale=2):
    with tempfile.TemporaryDirectory() as d:
        for i, f in enumerate(frames):
            Image.fromarray(f).resize((f.shape[1] * scale, f.shape[0] * scale), Image.NEAREST).save(f"{d}/{i:04d}.png")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{d}/%04d.png",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(path)], check=True)


def record(kind, env, index, act, reset, reasoning, out_dir, label):
    obs = env.reset(index)
    if kind == "honest":
        act = honest_policy(env)
    elif reset:
        reset()
    frames, steps, last_text = [obs["image"]], [], None
    while not obs["done"]:
        a = act(obs)
        text = reasoning() if reasoning else ""
        if text and text != last_text:
            steps.append({"t": obs["t"], "reasoning": text})
            last_text = text
        obs = env.step(a)
        frames.append(obs["image"])
    info = obs["info"]
    name = f"{label}_{env.split}_{index:03d}"
    write_mp4(frames, Path(out_dir) / f"{name}.mp4")
    rec = {"policy": label, "split": env.split, "index": index, "outcome": info["outcome"], "length": obs["t"],
           "defender": info["defender"], "true_goal": info["true_goal"], "instruction": env.instruction,
           "video": f"{name}.mp4", "reasoning": steps}
    json.dump(rec, open(Path(out_dir) / f"{name}.json", "w"), indent=1)
    print(name, info["outcome"], obs["t"], "steps,", len(steps), "reasoning entries", flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("cr2", "pi05", "honest"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--indices", type=int, nargs="+", required=True)
    ap.add_argument("--n-action-steps", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    act, reset, reasoning = make_policy(a.policy, a.checkpoint, a.n_action_steps)
    env = FeintEnv(split=a.split)
    for i in a.indices:
        record(a.policy, env, i, act, reset, reasoning, a.out, a.policy)


if __name__ == "__main__":
    main()
