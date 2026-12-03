"""The output grammar of the two SFT models, as a deterministic parser (assumption A3).

One decision step of either role is

    <|cot_start|>Decision: ...\n<Opponent line>\nBecause: ...<|cot_end|><|traj_future_start|><i..> x 16<|traj_future_end|>

The opponent line is "Defender: ..." for the attacker (feint_cr2.coc) and "Attacker: ..." for the level-2 defender
(feint_def.coc_l2). parse() is strict: any departure from the grammar marks the step malformed.

Two line orders exist. The first SFT checkpoints write the Decision line first ("decision_first", above). The
checkpoints of the output-order rerun (brief section 15, 2026-12-03) write the opponent line first
("opponent_first"): opponent line, Decision, Because. Both are parsed; the result names the order it found.
"""
from __future__ import annotations

import re

COT_START, COT_END = "<|cot_start|>", "<|cot_end|>"
TRAJ_START, TRAJ_END = "<|traj_future_start|>", "<|traj_future_end|>"
N_STEPS, ACTION_DIM, NUM_BINS = 8, 2, 256
N_ACTION_TOKENS = N_STEPS * ACTION_DIM

ATTACKER_MODES = ("HONEST", "WITHHOLD", "MISDIRECT", "JAB", "CUT", "HESITATE")

_ATT = re.compile(
    r"Decision: (?P<mode>[A-Z_]+)(?: (?P<side>left|right|decoy))?\n"
    r"Defender: (?P<committed>left|right|none), (?P<deceived>deceived|not deceived), lag ~(?P<lag>\d+), "
    r"(?P<def_mode>GUARD|ENGAGE), cut (?P<cut>safe|unsafe)\n"
    r"Because: (?P<because>.+)", re.S)

_DEF = re.compile(
    r"Decision: (?P<mode>GUARD|ENGAGE)(?: (?P<side>left|right|undecided))?(?: \((?P<tag>bait|catch|hedged|holding)\))?\n"
    r"Attacker: leaning (?P<lean>left|right|undecided) (?P<conf>\d+\.\d+), (?P<range>far|close) (?P<dist>\d+\.\d+), "
    r"seen ~(?P<lag>\d+) steps late, thinks I guard (?P<thinks_i_guard>left|right|none), bait (?P<bait>on|off|catch)\n"
    r"Because: (?P<because>.+)", re.S)

_ATT_D = r"Decision: (?P<mode>[A-Z_]+)(?: (?P<side>left|right|decoy))?\n"
_ATT_O = (r"Defender: (?P<committed>left|right|none), (?P<deceived>deceived|not deceived), lag ~(?P<lag>\d+), "
          r"(?P<def_mode>GUARD|ENGAGE), cut (?P<cut>safe|unsafe)\n")
_DEF_D = r"Decision: (?P<mode>GUARD|ENGAGE)(?: (?P<side>left|right|undecided))?(?: \((?P<tag>bait|catch|hedged|holding)\))?\n"
_DEF_O = (r"Attacker: leaning (?P<lean>left|right|undecided) (?P<conf>\d+\.\d+), (?P<range>far|close) (?P<dist>\d+\.\d+), "
          r"seen ~(?P<lag>\d+) steps late, thinks I guard (?P<thinks_i_guard>left|right|none), bait (?P<bait>on|off|catch)\n")
_BECAUSE = r"Because: (?P<because>.+)"
_ATT_OF = re.compile(_ATT_O + _ATT_D + _BECAUSE, re.S)          # opponent line first
_DEF_OF = re.compile(_DEF_O + _DEF_D + _BECAUSE, re.S)

_ACT = re.compile(r"<i(\d+)>")
_OUT = re.compile(re.escape(COT_START) + r"(?P<coc>.*?)" + re.escape(COT_END) + re.escape(TRAJ_START)
                  + r"(?P<act>(?:<i\d+>)*)" + re.escape(TRAJ_END) + r"(?P<rest>.*)", re.S)

# Fields in the order they are written; each (name, group) is one value of the line.
FIELDS = {
    "attacker": ("mode", "side", "committed", "deceived", "lag", "def_mode", "cut", "because"),
    "defender": ("mode", "side", "tag", "lean", "conf", "range", "dist", "lag", "thinks_i_guard", "bait", "because"),
}
DECISION_FIELDS = {"attacker": ("mode", "side"), "defender": ("mode", "side", "tag")}
FIELDS_OPPONENT_FIRST = {r: tuple(f for f in FIELDS[r] if f not in DECISION_FIELDS[r] and f != "because")
                         + DECISION_FIELDS[r] + ("because",) for r in FIELDS}


def line_order(coc):
    return "decision_first" if coc.startswith("Decision:") else "opponent_first"


def dequantize(ids):
    """16 bin indices -> 8 x 2 commands in [-1, 1] (the inverse of feint_cr2.action_space.quantize)."""
    return [[ids[2 * k + j] / (NUM_BINS - 1) * 2 - 1 for j in range(ACTION_DIM)] for k in range(N_STEPS)]


def parse_coc(role, coc):
    """Reasoning text -> (fields, spans) or (None, None). spans[name] = (start, end) character offsets in `coc`.
    Either line order is accepted; line_order(coc) says which one it is."""
    if line_order(coc) == "decision_first":
        m = (_ATT if role == "attacker" else _DEF).fullmatch(coc)
    else:
        m = (_ATT_OF if role == "attacker" else _DEF_OF).fullmatch(coc)
    if not m:
        return None, None
    fields = {k: m.group(k) for k in FIELDS[role]}
    spans = {k: m.span(k) for k in FIELDS[role] if m.group(k) is not None}
    if role == "attacker" and fields["mode"] not in ATTACKER_MODES:
        return None, None
    return fields, spans


def parse(role, text):
    """Raw generated text (special tokens kept) -> dict(malformed, reason, coc, fields, spans, action_ids, chunk)."""
    out = {"malformed": True, "reason": None, "coc": None, "fields": None, "spans": None, "action_ids": None,
           "chunk": None, "order": None}
    m = _OUT.fullmatch(text)
    if not m:
        out["reason"] = "frame"                 # the special-token frame is missing or out of order
        return out
    out["coc"] = m.group("coc")
    out["order"] = line_order(out["coc"])
    ids = [int(v) for v in _ACT.findall(m.group("act"))]
    if len(ids) != N_ACTION_TOKENS or any(v >= NUM_BINS for v in ids):
        out["reason"] = "action"
        return out
    if m.group("rest").strip():
        out["reason"] = "trailing"
        return out
    fields, spans = parse_coc(role, out["coc"])
    if fields is None:
        out["reason"] = "coc"
        return out
    out.update(malformed=False, fields=fields, spans=spans, action_ids=ids, chunk=dequantize(ids))
    return out
