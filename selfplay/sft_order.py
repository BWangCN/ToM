"""New SFT target files with the opponent line before the Decision line (brief section 15, 2026-12-03):

    <|cot_start|>{Defender: ... | Attacker: ...}\nDecision: ...\nBecause: ...<|cot_end|><|traj_future_start|>...

Same fields, values and annotations; only the order of the first two lines changes. The existing token caches are
read and new ones are written under OUTPUT_ROOT/sft_bf/; nothing existing is modified. An example's prompt tokens
are kept as they are and its target tokens are re-encoded from the reordered text. The script checks on every
example that re-encoding the unchanged text gives back the cached tokens, so the new targets are tokenised exactly
as feint_cr2.data would tokenise them.

python -m selfplay.sft_order            # all four caches
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config as C
from . import grammar as G

SETS = {"attacker_train": "sft_data_attacker", "attacker_val": "sft_val_attacker",
        "defender_train": "sft_data_defender", "defender_val": "sft_val_defender"}
_HEAD = re.compile(r"(?P<decision>Decision: [^\n]*)\n(?P<opponent>(?:Defender|Attacker): [^\n]*)\n")


def reorder(coc):
    """'Decision: ..\\nDefender: ..\\nBecause: ..' -> 'Defender: ..\\nDecision: ..\\nBecause: ..'."""
    m = _HEAD.match(coc)
    if not m:
        raise ValueError(f"unexpected reasoning text: {coc[:80]!r}")
    return f"{m.group('opponent')}\n{m.group('decision')}\n" + coc[m.end():]


def reorder_output(text):
    """The decoded target (special tokens kept) with its first two reasoning lines exchanged."""
    a, b = text.index(G.COT_START) + len(G.COT_START), text.index(G.COT_END)
    return text[:a] + reorder(text[a:b]) + text[b:]


def convert(example, tok, ignore=-100):
    import torch
    ids, labels = example["input_ids"], example["labels"]
    n = int((labels != ignore).nonzero()[0])
    text = tok.decode(ids[n:], skip_special_tokens=False)
    back = tok(text, add_special_tokens=False)["input_ids"]
    if back != ids[n:].tolist():
        raise ValueError("re-encoding the cached target does not reproduce its tokens")
    new = torch.tensor(tok(reorder_output(text), add_special_tokens=False)["input_ids"], dtype=ids.dtype)
    if sorted(new.tolist()) != sorted(ids[n:].tolist()):
        raise ValueError("the reordered target does not hold the same tokens")
    out = dict(example, input_ids=torch.cat([ids[:n], new]), labels=torch.cat([labels[:n], new.to(labels.dtype)]))
    out["meta"] = dict(example["meta"], line_order="opponent_first")
    if "coc" in out["meta"]:
        out["meta"]["coc"] = reorder(out["meta"]["coc"])
    return out


def main():
    import torch
    from feint_cr2 import data as D
    cfg = C.load()
    paths = C.check_paths(cfg)
    _, tok = D.load_processor()
    root = C.resolve(cfg["paths"]["output_root"]) / "sft_bf"
    for name, key in SETS.items():
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted(Path(paths[key]).glob("shard_*.pt")):
            shard = [convert(e, tok) for e in torch.load(p)]
            torch.save(shard, out / p.name)
            n += len(shard)
        json.dump({"source": str(paths[key]), "examples": n, "line_order": "opponent_first"}, open(out / "index.json", "w"))
        e = shard[-1]
        k = int((e["labels"] != -100).nonzero()[0])
        print(name, n, "examples ->", out)
        print("  ", repr(tok.decode(e["input_ids"][k:], skip_special_tokens=False)[:260]))


if __name__ == "__main__":
    main()
