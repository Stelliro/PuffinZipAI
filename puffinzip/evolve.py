"""Evolutionary search for better recipes.

This is the "AI designs the compressor" part of PuffinZip, built so that the
only thing it can optimise is the truth:

    fitness = the number of bytes the candidate really produces on real data

A recipe (see :mod:`puffinzip.recipe`) says which contexts the models look
at, how the mixers choose their weights, and a handful of numeric settings.
The search repeatedly copies a good recipe, changes something (adds a model
that watches the previous word, removes one that is not earning its keep,
nudges a learning rate ...), compresses a sample of *your* files with it and
keeps the change if the output got smaller.

Because every recipe the search can express is decodable by the standard
decoder, the winner is immediately usable::

    python -m puffinzip evolve my_data/ --out evolved --minutes 30
    python -m puffinzip compress --recipe evolved/best.json some_file

A small penalty per model keeps the search from buying tiny gains with a lot
of extra run time; ``max_complexity`` puts a hard ceiling on it.

The search keeps a *population* of its best recipes and counts its work in
*generations*; every recipe knows which recipe it was made from.  All of that
- the state of the search - can be written to a file, and a search can go on
from such a file later, with the same samples or with others::

    python -m puffinzip evolve my_data/ --out evolved --continue --minutes 60
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import _jit, analysis, codec, presets
from . import recipe as R

# Rough cost of each component in nanoseconds per coded bit (measured on one
# machine; only the relative sizes matter).
COST_BASE = 30.0
COST_HASHED = 9.5
COST_DIRECT = 4.0
COST_MIXER = 6.0
COST_LAYER2 = 15.0
COST_MATCH = 9.0
COST_APM = 2.5


#: presets a search starts from when no seeds are given
DEFAULT_SEEDS = ("text-code", "binary-large", "text-prose", "binary-small")


def complexity(rec: Dict[str, Any]) -> float:
    """Estimated run-time cost of a recipe (about ns per bit on a 2024 desktop core)."""
    c = COST_BASE
    for m in rec["models"]:
        c += COST_DIRECT if m["direct"] else COST_HASHED
    nin = len(rec["models"]) + len(rec["match"]) + 1
    c += len(rec["mixers"]) * COST_MIXER * max(1.0, nin / 16.0)
    if len(rec["mixers"]) > 1:
        c += COST_LAYER2
    c += len(rec["match"]) * COST_MATCH + len(rec["apms"]) * COST_APM
    return c


# ---------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------

class Sample:
    """A piece of training data, prepared the way the compressor would prepare it."""

    __slots__ = ("name", "arr", "n", "reclen", "x86", "text", "start")

    def __init__(self, name: str, data: bytes, prepare: bool = True):
        self.name = name
        self.start = 0                       # where in its file the piece begins (see load_samples)
        self.arr = np.array(np.frombuffer(data, np.uint8))
        self.n = int(self.arr.size)
        self.reclen = 0
        self.x86 = False
        self.text = analysis.looks_like_text(self.arr)
        if prepare and self.n >= 4096:
            # executables get the same reversible filter the compressor would apply
            if codec._x86_count(self.arr, self.n) >= self.n * codec.X86_DENSITY:
                codec._x86(self.arr, self.n, 0)
                self.x86 = True
            # fixed-length records: keep the length if a model with 2-D contexts gains from it
            if not self.text:
                probe = presets.get("binary-small")
                for cand in analysis.record_candidates(self.arr, self.n)[:1]:
                    plain = codec._model_encode(self.arr, self.n, None, probe, 0, self.n, 0, 0)
                    cap = (len(plain) if plain is not None else self.n) - 1
                    with_r = codec._model_encode(self.arr, self.n, None, probe, 0, cap, 0, cand)
                    if with_r is not None and len(with_r) < cap * codec.RECORD_GAIN:
                        self.reclen = cand


def load_samples(paths: Sequence[str], sample_bytes: int = 256 << 10, max_total: int = 3 << 20,
                 seed: int = 1, min_size: int = 256, log: Optional[Callable[[str], None]] = None) -> List[Sample]:
    """Cut one chunk out of each file (until ``max_total`` bytes are collected)."""
    from .bench import collect_files

    rng = random.Random(seed)
    files = [f for f in collect_files(paths) if os.path.getsize(f) >= min_size]
    if not files:
        raise ValueError("no usable files found")
    rng.shuffle(files)
    samples: List[Sample] = []
    total = 0
    for path in files:
        if total >= max_total:
            break
        size = os.path.getsize(path)
        take = min(size, sample_bytes, max_total - total)
        if take < min_size:
            continue
        start = 0 if size <= take else rng.randrange(0, size - take + 1)
        with open(path, "rb") as fh:
            fh.seek(start)
            data = fh.read(take)
        sample = Sample(os.path.basename(path), data)
        sample.start = start
        samples.append(sample)
        total += len(data)
        if log:
            notes = [n for n in ("text" if sample.text else "binary", "x86 filter" if sample.x86 else "",
                                 "records of %d" % sample.reclen if sample.reclen else "") if n]
            log(f"  sample {sample.name[:32]:32s} {sample.n:>9,} bytes  ({', '.join(notes)})")
    samples.sort(key=lambda s: s.name)
    return samples


def evaluate(rec: Dict[str, Any], samples: Sequence[Sample], *, memory: int = codec.DEFAULT_MEMORY,
             reference: Optional[Sequence[int]] = None, tolerance: float = 0.03,
             weights: Optional[Sequence[float]] = None) -> Tuple[float, List[int]]:
    """Total payload bytes of ``rec`` (already validated) over the samples.

    A sample that the recipe cannot make smaller counts as its size plus one
    byte, because the compressor would store such data as it is.

    With ``reference`` (per-sample sizes of the current best) the evaluation
    stops early - returning ``inf`` - once the candidate has fallen behind the
    reference by more than ``tolerance`` times the reference's total.  (The
    margin is deliberately a share of the whole total, not of the part seen
    so far: a recipe may lose on the first samples and win on the others.
    Measured on 480 mutations of three presets, this rule dropped none that
    ended within 1% of its parent.)
    With ``weights`` the result is the weighted sum of the sample sizes (used
    to give every sample the same influence, whatever its size).
    """
    sizes: List[int] = []
    total = 0.0
    ref_total = 0.0
    margin = 0.0
    if reference is not None:
        margin = tolerance * sum(reference[i] * (1.0 if weights is None else float(weights[i]))
                                 for i in range(len(samples)))
    for i, s in enumerate(samples):
        w = 1.0 if weights is None else float(weights[i])
        shrink = codec._pick_shrink(rec, s.n, memory)
        if shrink is None:                      # this recipe cannot run within the memory budget at all
            return float("inf"), sizes
        cap = s.n
        if reference is not None:
            # the kernel stops as soon as this sample alone puts the candidate clearly behind
            ref_total += reference[i] * w
            room = (ref_total + margin - total) / w if w > 0 else float(s.n)
            if room < 0:
                return float("inf"), sizes
            cap = min(cap, int(room) + 64)
        payload = codec._model_encode(s.arr, s.n, None, rec, shrink, cap, 0, s.reclen)
        if payload is not None:
            size = len(payload)
        elif cap < s.n:
            return float("inf"), sizes          # clearly behind the reference
        else:
            size = s.n + 1                      # this recipe cannot shrink the sample: it would be stored as it is
        sizes.append(size)
        total += size * w
    return float(total), sizes


# ---------------------------------------------------------------------------
# random building blocks
# ---------------------------------------------------------------------------

_DISTANCES = [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 12, 16, 24, 32]
_MASKS = [255, 255, 255, 255, 255, 0xF0, 0xE0, 0xC0, 0xDF, 0x0F, 0x80]


def _byte(rng: random.Random, small: bool = False) -> List[Any]:
    k = rng.choice(_DISTANCES[:10] if small else _DISTANCES)
    return ["byte", k, rng.choice(_MASKS)]


def _order(k: int) -> List[List[Any]]:
    return [["byte", j, 255] for j in range(1, k + 1)]


def random_context(rng: random.Random) -> List[List[Any]]:
    """A plausible context for a model, drawn from several families."""
    return R._norm_ctx(_random_context(rng), "ctx")


def _random_context(rng: random.Random) -> List[List[Any]]:
    family = rng.choices(
        ["order", "sparse", "word", "layout", "indirect", "numeric", "match", "mixed"],
        weights=[3, 4, 4, 4, 2, 2, 1, 3])[0]
    if family == "order":
        return _order(rng.choice([1, 2, 3, 4, 5, 5, 6, 6, 7, 8]))
    if family == "sparse":
        ks = sorted(rng.sample(range(1, 9), rng.choice([1, 2, 2, 3])))
        return [["byte", k, rng.choice(_MASKS)] for k in ks]
    if family == "word":
        ctx = [["word"]]
        extra = rng.choice([[], [["byte", 1, 255]], [["pword"]], [["pword"], ["pword2"]], [["class", 1]],
                            [["line", rng.choice([1, 2, 4])]], [["byte", 1, 255], ["byte", 2, 255]]])
        if rng.random() < 0.15:
            ctx = [["pword"]]
        return ctx + extra
    if family == "layout":
        return rng.choice([
            [["col"], ["above", 0], ["byte", 1, 255]],
            [["above", 0], ["byte", 1, 255]],
            [["above", 0], ["above", 1]],
            [["above", -1], ["above", 0], ["above", 1]],
            [["above", 0]],
            [["above", 0], ["above", 0, 2]],
            [["above", 0], ["above", -1], ["byte", 1, 255]],
            [["above", 0, 1, rng.choice([0xF0, 0xE0, 0xC0])], ["byte", 1, rng.choice([0xF0, 0xE0, 0xC0])]],
            [["above", 0], ["byte", 1, 255], ["byte", 2, 255]],
            [["above", 0], ["above", 0, 2], ["byte", 1, 255]],
            [["col"], ["above", 0]],
            [["above", rng.choice([-2, -1, 1, 2])], ["above", 0]],
            [["above", 0], ["delta", 1, 2]],
            [["col"], ["line", rng.choice([1, 2, 3, 4, 8])]],
            [["line", rng.choice([1, 2, 3, 4, 8])], ["byte", 1, 255]],
            [["line", rng.choice([2, 4, 8])], ["word"]],
            [["field", rng.randrange(5)], ["byte", 1, 255]],
            [["field", rng.randrange(5)], ["line", rng.choice([1, 2, 4])]],
            [["field", rng.randrange(5)], ["above", 0]],
            [["col"], ["byte", 1, 255]],
        ])
    if family == "indirect":
        return rng.choice([
            [["ind1"]], [["ind1"], ["byte", 1, 255]], [["ind2"]], [["ind2"], ["byte", 1, 255]],
            [["ind1"], ["byte", 2, 255]], [["ind2"], ["byte", 1, 255], ["byte", 2, 255]],
        ])
    if family == "numeric":
        m = rng.choice([2, 3, 4, 4, 8, 8, 12, 16, 24, 32])
        return rng.choice([
            [["posmod", m], ["byte", 1, 255]],
            [["posmod", m], ["byte", 1, 255], ["byte", 2, 255]],
            [["posmod", m], ["byte", m, 255]],
            [["byte", m, 255], ["byte", 2 * m, 255]],
            [["byte", m, 255], ["byte", 1, 255]],
            [["delta", 1, 2]], [["delta", 1, 2], ["byte", 1, 255]],
            [["delta", 1, 1 + m], ["byte", 1, 255]],
            [["delta", m, 2 * m], ["byte", m, 255]],
        ])
    if family == "match":
        return rng.choice([[["ebyte"], ["mlen"]], [["ebyte"], ["byte", 1, 255]], [["ebyte"]],
                           [["ebyte"], ["word"]]])
    ctx = [_byte(rng, small=True)]
    pool = [["word"], ["pword"], ["col"], ["above", 0], ["class", 1], ["class", 2], ["line", 2],
            ["field", rng.randrange(5)], ["ind1"], ["posmod", rng.choice([2, 4, 8])], ["mlen"], ["ebyte"]]
    for term in rng.sample(pool, rng.choice([1, 1, 2])):
        ctx.append(term)
    return ctx


def random_selector(rng: random.Random) -> Dict[str, Any]:
    ctx = rng.choice([
        [], [], [["byte", 1, 255]], [["byte", 2, 255]], [["byte", 1, 0xF0]], [["class", 1]], [["class", 1], ["class", 2]],
        [["col"]], [["mlen"]], [["field", rng.randrange(5)]], [["posmod", rng.choice([2, 4, 8, 16])]],
        [["byte", 1, 255], ["class", 2]], [["above", 0]], [["line", 1]], [["byte", 3, 255]], [["ebyte"]],
        [["word"]],
    ])
    bit = rng.choice(["none", "c0", "c0", "bitpos", "match", "match_bitpos", "order", "order_bitpos"])
    size = 1
    if ctx:
        raw = len(ctx) == 1 and R.FEATURES[ctx[0][0]][3]
        size = rng.choice([256, 512, 1024]) if not raw else (512 if ctx[0][0] in ("above", "ebyte") else 256)
        if ctx[0][0] == "class" and len(ctx) == 1:
            size = 8
        elif ctx[0][0] == "mlen" and len(ctx) == 1:
            size = 32
        elif ctx[0][0] == "posmod" and len(ctx) == 1:
            size = 16
    return {"ctx": R._norm_ctx(ctx, "ctx"), "size": size, "bit": bit}


def random_apm(rng: random.Random) -> Dict[str, Any]:
    kind = rng.choice(["o0", "o1", "o2h", "wordh", "misc"])
    if kind == "o0":
        return {"ctx": [], "size": 1, "rate": rng.choice([5, 6, 7]), "weight": 4, "hashed": False}
    if kind == "o1":
        return {"ctx": [["byte", 1, 255]], "size": 256, "rate": rng.choice([5, 6, 7]), "weight": 4, "hashed": False}
    if kind == "o2h":
        return {"ctx": [["byte", 1, 255], ["byte", 2, 255]], "size": 65536, "rate": rng.choice([5, 6, 7]),
                "weight": 4, "hashed": True}
    if kind == "wordh":
        return {"ctx": [["word"]], "size": 65536, "rate": rng.choice([5, 6, 7]), "weight": 4, "hashed": True}
    ctx = rng.choice([[["ebyte"]], [["mlen"]], [["class", 1]], [["col"]], [["above", 0]]])
    size = {"ebyte": 512, "mlen": 32, "class": 8, "col": 256, "above": 512}[ctx[0][0]]
    return {"ctx": R._norm_ctx(ctx, "ctx"), "size": size, "rate": rng.choice([5, 6, 7]), "weight": 4,
            "hashed": False}


def _rebalance(rec: Dict[str, Any], rng: random.Random) -> None:
    """Make mix_weight + APM weights add up to 16 again."""
    apms = rec["apms"]
    if not apms:
        rec["mix_weight"] = 16
        return
    for a in apms:
        a["weight"] = max(1, min(14, a["weight"]))
    rec["mix_weight"] = max(0, min(15, rec.get("mix_weight", 2)))
    total = rec["mix_weight"] + sum(a["weight"] for a in apms)
    guard = 0
    while total != 16 and guard < 200:
        guard += 1
        target = rng.randrange(len(apms) + 1)
        step = 1 if total < 16 else -1
        if target == len(apms):
            if 0 <= rec["mix_weight"] + step <= 15:
                rec["mix_weight"] += step
                total += step
        elif 1 <= apms[target]["weight"] + step <= 15:
            apms[target]["weight"] += step
            total += step


def _canon(rec: Dict[str, Any]) -> str:
    """Key under which equivalent recipes collide (term order inside hashed contexts is irrelevant)."""
    r = R.clone(rec)
    r.pop("name", None)
    r.pop("description", None)
    for m in r["models"]:
        if not m["direct"]:
            m["ctx"] = sorted(m["ctx"], key=lambda t: json.dumps(t))
    r["models"] = sorted(r["models"], key=lambda m: json.dumps(m, sort_keys=True))
    return json.dumps(r, sort_keys=True)


# ---------------------------------------------------------------------------
# mutation
# ---------------------------------------------------------------------------

def _mut_add_model(rec, rng):
    if len(rec["models"]) >= R.MAX_MODELS:
        return None
    ctx = random_context(rng)
    rec["models"].append({"ctx": ctx, "bits": 22, "limit": rng.choice([127, 255, 255, 1023]), "direct": False})
    return "+model[%s]" % R._ctx_str(ctx)


def _mut_remove_model(rec, rng):
    if len(rec["models"]) <= 2:
        return None
    i = rng.randrange(len(rec["models"]))
    m = rec["models"].pop(i)
    return "-model[%s]" % R._ctx_str(m["ctx"])


def _mut_replace_model(rec, rng):
    i = rng.randrange(len(rec["models"]))
    old = rec["models"][i]
    ctx = random_context(rng)
    rec["models"][i] = {"ctx": ctx, "bits": 22, "limit": old["limit"], "direct": False}
    return "model[%s]->[%s]" % (R._ctx_str(old["ctx"]), R._ctx_str(ctx))


def _mut_tweak_context(rec, rng):
    cands = [m for m in rec["models"] if not m["direct"]]
    if not cands:
        return None
    m = rng.choice(cands)
    before = R._ctx_str(m["ctx"])
    op = rng.choice(["add", "drop", "swap", "param"])
    if op == "add" and len(m["ctx"]) < R.MAX_TERMS:
        m["ctx"].append(R._norm_term(rng.choice([
            _byte(rng), ["word"], ["pword"], ["col"], ["class", 1], ["line", 2], ["above", 0], ["ind1"], ["mlen"],
            ["posmod", rng.choice([2, 4, 8])]]), "ctx"))
    elif op == "drop" and len(m["ctx"]) > 1:
        m["ctx"].pop(rng.randrange(len(m["ctx"])))
    elif op == "swap" and m["ctx"]:
        m["ctx"][rng.randrange(len(m["ctx"]))] = rng.choice(random_context(rng))
    elif m["ctx"]:
        t = m["ctx"][rng.randrange(len(m["ctx"]))]
        if t[0] == "byte":
            if rng.random() < 0.5:
                t[1] = max(1, min(R.MAX_DISTANCE, t[1] + rng.choice([-2, -1, 1, 2, 4])))
            else:
                t[2] = rng.choice(_MASKS)
        elif t[0] in ("class",):
            t[1] = max(1, t[1] + rng.choice([-1, 1]))
        elif t[0] == "line":
            t[1] = max(1, min(16, t[1] + rng.choice([-2, -1, 1, 2])))
        elif t[0] == "above":
            what = rng.choice(["off", "off", "up", "mask"])
            if what == "off":
                t[1] = max(-8, min(8, t[1] + rng.choice([-1, 1])))
            elif what == "up":
                t[2] = 3 - t[2]
            else:
                t[3] = rng.choice(_MASKS)
        elif t[0] == "posmod":
            t[1] = max(2, min(65536, t[1] + rng.choice([-1, 1, 2, 4, -2])))
        elif t[0] == "field":
            t[1] = rng.randrange(5)
        elif t[0] == "delta":
            t[2] = max(1, t[2] + rng.choice([-1, 1]))
            if t[1] == t[2]:
                t[2] += 1
        else:
            return None
    else:
        return None
    # no duplicate terms inside one context
    seen = []
    for t in m["ctx"]:
        if t not in seen:
            seen.append(t)
    m["ctx"] = seen
    after = R._ctx_str(m["ctx"])
    if after == before:
        return None
    return "model[%s]->[%s]" % (before, after)


def _mut_model_param(rec, rng):
    m = rng.choice(rec["models"])
    if rng.random() < 0.7:
        old = m["limit"]
        m["limit"] = rng.choice([v for v in (60, 127, 255, 511, 1023) if v != old])
        return "limit[%s] %d->%d" % (R._ctx_str(m["ctx"]), old, m["limit"])
    if m["direct"]:
        return None
    old = m["bits"]
    m["bits"] = rng.choice([v for v in (18, 20, 22) if v != old])
    return "bits[%s] %d->%d" % (R._ctx_str(m["ctx"]), old, m["bits"])


def _mut_mixers(rec, rng):
    op = rng.choice(["add", "remove", "replace", "final"])
    mixers = rec["mixers"]
    if op == "add" and len(mixers) < R.MAX_MIXERS:
        s = random_selector(rng)
        mixers.append(s)
        return "+mixer[%s x %s]" % (R._ctx_str(s["ctx"]), s["bit"])
    if op == "remove" and len(mixers) > 1:
        s = mixers.pop(rng.randrange(len(mixers)))
        return "-mixer[%s x %s]" % (R._ctx_str(s["ctx"]), s["bit"])
    if op == "replace":
        i = rng.randrange(len(mixers))
        old = mixers[i]
        mixers[i] = random_selector(rng)
        return "mixer[%s x %s]->[%s x %s]" % (R._ctx_str(old["ctx"]), old["bit"],
                                             R._ctx_str(mixers[i]["ctx"]), mixers[i]["bit"])
    old = rec["final"]
    rec["final"] = rng.choice([v for v in ("none", "c0", "bitpos", "order") if v != old])
    return "final %s->%s" % (old, rec["final"])


def _mut_apms(rec, rng):
    op = rng.choice(["add", "remove", "replace", "weights", "rate"])
    apms = rec["apms"]
    msg = None
    if op == "add" and len(apms) < R.MAX_APMS:
        a = random_apm(rng)
        apms.append(a)
        msg = "+apm[%s]" % R._ctx_str(a["ctx"])
    elif op == "remove" and apms:
        a = apms.pop(rng.randrange(len(apms)))
        msg = "-apm[%s]" % R._ctx_str(a["ctx"])
    elif op == "replace" and apms:
        i = rng.randrange(len(apms))
        old = apms[i]
        apms[i] = random_apm(rng)
        apms[i]["weight"] = old["weight"]
        msg = "apm[%s]->[%s]" % (R._ctx_str(old["ctx"]), R._ctx_str(apms[i]["ctx"]))
    elif op == "weights" and apms:
        a = rng.choice(apms)
        a["weight"] = max(1, min(14, a["weight"] + rng.choice([-3, -2, -1, 1, 2, 3])))
        if rng.random() < 0.5:
            rec["mix_weight"] = max(0, min(15, rec["mix_weight"] + rng.choice([-2, -1, 1, 2])))
        msg = "apm weights"
    elif op == "rate" and apms:
        a = rng.choice(apms)
        old = a["rate"]
        a["rate"] = max(3, min(9, old + rng.choice([-1, 1])))
        msg = "apm rate %d->%d" % (old, a["rate"])
    if msg is None:
        return None
    _rebalance(rec, rng)
    if msg == "apm weights":
        msg = "apm weights -> mix %d, apm %s" % (rec["mix_weight"], [a["weight"] for a in apms])
    return msg


def _mut_scalars(rec, rng):
    what = rng.choice(["lr", "lr", "lr_decay", "lr2", "winit", "wordmode", "match", "match", "match2", "verify"])
    if what == "lr":
        old = list(rec["lr"])
        f = rng.choice([0.6, 0.75, 0.85, 1.2, 1.35, 1.6])
        rec["lr"][0] = max(4, min(1024, int(round(old[0] * f))))
        rec["lr"][1] = min(rec["lr"][0], max(2, int(round(old[1] * f))))
        return "lr %s->%s" % (old, rec["lr"])
    if what == "lr_decay":
        old = list(rec["lr"])
        if old[0] == old[1] or rng.random() < 0.5:
            rec["lr"][1] = max(2, int(round(old[0] * rng.choice([0.3, 0.5, 0.7]))))
            rec["lr"][2] = rng.choice([8, 10, 12, 14, 16])
        else:
            rec["lr"][2] = max(0, min(30, old[2] + rng.choice([-2, -1, 1, 2])))
        return "lr %s->%s" % (old, rec["lr"])
    if what == "lr2":
        old = rec["lr2"]
        rec["lr2"] = max(0, min(1024, int(round(max(1, old) * rng.choice([0.5, 0.75, 1.5, 2.0])))))
        return "lr2 %d->%d" % (old, rec["lr2"])
    if what == "winit":
        old = rec["winit"]
        rec["winit"] = max(0, min(1 << 18, int(round(max(1000, old) * rng.choice([0.5, 0.75, 1.3, 1.8])))))
        return "winit %d->%d" % (old, rec["winit"])
    if what == "wordmode":
        old = rec["wordmode"]
        rec["wordmode"] = rng.choice([v for v in (0, 1, 2) if v != old])
        return "wordmode %d->%d" % (old, rec["wordmode"])
    if what == "match":
        if not rec["match"]:
            rec["match"].append({"minlen": 6, "bits": 22, "rate": 6})
            return "+match"
        m = rng.choice(rec["match"])
        if rng.random() < 0.6:
            old = m["minlen"]
            m["minlen"] = max(2, min(32, old + rng.choice([-2, -1, 1, 2, 4])))
            return "match minlen %d->%d" % (old, m["minlen"])
        old = m["rate"]
        m["rate"] = max(2, min(10, old + rng.choice([-1, 1])))
        return "match rate %d->%d" % (old, m["rate"])
    if what == "match2":
        if len(rec["match"]) == 1:
            rec["match"].append({"minlen": rng.choice([3, 4, 12, 16, 24]), "bits": 22, "rate": 6})
            return "+match2(minlen %d)" % rec["match"][1]["minlen"]
        if len(rec["match"]) == 2:
            rec["match"].pop()
            return "-match2"
        return None
    old = rec["verify"]
    rec["verify"] = rng.choice([v for v in (64, 400, 2000, 20000) if v != old])
    return "verify %d->%d" % (old, rec["verify"])


_MUTATIONS = [(_mut_add_model, 5), (_mut_remove_model, 3), (_mut_replace_model, 4), (_mut_tweak_context, 5),
              (_mut_model_param, 2), (_mut_mixers, 4), (_mut_apms, 3), (_mut_scalars, 4)]


def mutate(rec: Dict[str, Any], rng: random.Random, max_complexity: float) -> Optional[Tuple[Dict[str, Any], str]]:
    """Return a changed, validated copy of ``rec`` and a description, or ``None`` if no luck."""
    for _attempt in range(20):
        child = R.clone(rec)
        child.pop("name", None)
        child.pop("description", None)
        notes = []
        for _ in range(rng.choices([1, 2, 3], weights=[5, 3, 2])[0]):
            fn = rng.choices([m for m, _w in _MUTATIONS], weights=[w for _m, w in _MUTATIONS])[0]
            note = fn(child, rng)
            if note:
                notes.append(note)
        if not notes:
            continue
        try:
            child = R.validate(child)
        except R.RecipeError:
            continue
        if complexity(child) > max_complexity:
            continue
        return child, "; ".join(notes)
    return None


def crossover(a: Dict[str, Any], b: Dict[str, Any], rng: random.Random,
              max_complexity: float) -> Optional[Tuple[Dict[str, Any], str]]:
    """Child with a mix of both parents' models; everything else from ``a``."""
    child = R.clone(a)
    child.pop("name", None)
    child.pop("description", None)
    pool = [m for m in b["models"] if m not in child["models"]]
    if not pool:
        return None
    rng.shuffle(pool)
    take = pool[:rng.choice([1, 2, 3])]
    for m in take:
        if len(child["models"]) >= R.MAX_MODELS:
            break
        if rng.random() < 0.5 and len(child["models"]) > 3:
            child["models"][rng.randrange(2, len(child["models"]))] = R.clone(m)
        else:
            child["models"].append(R.clone(m))
    try:
        child = R.validate(child)
    except R.RecipeError:
        return None
    if complexity(child) > max_complexity:
        return None
    return child, "crossover(+%d models)" % len(take)


# ---------------------------------------------------------------------------
# a search that can be kept and continued
# ---------------------------------------------------------------------------

DEFAULT_POPULATION = 8
MAX_POPULATION = 256
CHECKPOINT_SECONDS = 30.0            # a running search hands out its state at most this often
STATE_FORMAT = "puffinzip-search"
STATE_VERSION = 1
MAX_STATE_BYTES = 32 << 20           # a larger file is not a saved search
MAX_KEPT_GENERATIONS = 2000          # of a very long search, every other old generation is forgotten
SEEN_LIMIT = 250000                  # recipes a search remembers having tried; it forgets the oldest
_HEX16 = frozenset("0123456789abcdef")
_BIG = 2 ** 53                       # no count or size in a saved search is larger (a float holds it exactly)


class StateError(ValueError):
    """A saved search that cannot be used: damaged, made by a newer version, or not one at all."""


class Individual:
    """One recipe of the population, and where it came from."""

    __slots__ = ("id", "parents", "recipe", "bytes", "sizes", "score", "note", "born")

    def __init__(self, ident, parents, rec, nbytes, sizes, score, note, born):
        self.id = ident                      # its number: the starting recipes first, then every recipe in the order made
        self.parents = parents               # the numbers of the recipes it was made from (none: a starting recipe)
        self.recipe = rec
        self.bytes = nbytes                  # what the search minimises: the total, or the balanced total
        self.sizes = sizes
        self.score = score
        self.note = note                     # what was changed to make it
        self.born = born                     # the generation it was made in (0: a starting recipe)

    @property
    def real(self) -> int:
        """Bytes this recipe really needs for the samples."""
        return int(sum(self.sizes))


def _key(rec: Dict[str, Any]) -> str:
    """What the search remembers of a recipe it has tried: a fingerprint of :func:`_canon`."""
    return hashlib.blake2b(_canon(rec).encode("utf-8"), digest_size=8).hexdigest()


def describe_samples(samples: Sequence[Sample]) -> List[Dict[str, Any]]:
    """Name, size and fingerprint of every sample, as a saved search keeps them - never the content.

    The fingerprint is taken of the sample as the search sees it (after the
    preparation in :class:`Sample`), so two searches measure the same thing
    exactly when their fingerprints are the same.
    """
    out = []
    for s in samples:
        h = hashlib.blake2b(digest_size=16)
        h.update(("%d:%d:%d:" % (s.n, s.reclen, 1 if s.x86 else 0)).encode("ascii"))
        h.update(s.arr.tobytes())
        out.append({"name": str(s.name), "bytes": int(s.n), "digest": h.hexdigest()})
    return out


def save_state(state: Dict[str, Any], path: str) -> None:
    """Write the state of a search (``report["state"]`` of :func:`evolve`) to ``path``.

    The file is written beside ``path`` and then moved into its place, so a
    crash or a power cut leaves either the old state or the new one, never
    half of one.  Only its owner may read it: it names the sample files.
    """
    data = json.dumps(state, separators=(",", ":"), allow_nan=False).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def load_state(path: str) -> Dict[str, Any]:
    """Read a state that :func:`save_state` wrote.  Raises :class:`StateError` if it cannot be used."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_STATE_BYTES + 1)
    except OSError as exc:
        raise StateError("the saved search cannot be read: %s" % exc)
    if len(raw) > MAX_STATE_BYTES:
        raise StateError("this file is too large to be a saved search")
    try:
        state = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise StateError("the saved search is damaged (%s)" % exc)
    return check_state(state)


def check_state(state: Any) -> Dict[str, Any]:
    """Check everything in a saved search and return a clean copy of it.

    A state is data that was written to a file and may come back damaged, cut
    short or edited, so nothing in it is trusted: every recipe is validated
    like one from a file, every number is checked for its kind and range.
    Raises :class:`StateError` with a sentence for the user - and no other
    error, whatever the data holds: a program that lists saved searches
    relies on that.
    """
    try:
        return _check_state(state)
    except StateError:
        raise
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        raise StateError("the saved search is damaged (%s)" % (str(exc)[:200] or type(exc).__name__))


def _check_state(state: Any) -> Dict[str, Any]:
    def bad(what: str) -> None:
        raise StateError("the saved search is damaged: " + what)

    def whole(v: Any, lo: int = 0, hi: int = _BIG) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi

    def number(v: Any, lo: float = 0.0, hi: float = float(_BIG)) -> bool:
        # (a whole number is compared as it is: math.isfinite cannot take one of 400 digits)
        return (not isinstance(v, bool) and (isinstance(v, int) or isinstance(v, float) and math.isfinite(v))
                and lo <= v <= hi)

    def text(v: Any, most: int = 4000) -> bool:
        return isinstance(v, str) and len(v) <= most

    if not isinstance(state, dict) or state.get("format") != STATE_FORMAT:
        raise StateError("this is not a saved PuffinZip search")
    if not whole(state.get("version"), 1):
        bad("it does not say which version wrote it")
    if state["version"] > STATE_VERSION:
        raise StateError("this search was saved by a newer version of PuffinZip (format %d; this version reads "
                         "format %d)" % (state["version"], STATE_VERSION))
    cfg = state.get("settings")
    if not (isinstance(cfg, dict) and whole(cfg.get("population"), 1, MAX_POPULATION)
            and number(cfg.get("speed_weight")) and number(cfg.get("max_complexity")) and cfg["max_complexity"] > 0
            and isinstance(cfg.get("balance"), bool) and whole(cfg.get("seed"), -(2 ** 63), 2 ** 63)
            and whole(cfg.get("memory"), 1)):
        bad("its settings")
    samples = state.get("samples")
    if not (isinstance(samples, list) and 1 <= len(samples) <= 100000 and all(
            isinstance(s, dict) and text(s.get("name"), 1000) and whole(s.get("bytes"))
            and isinstance(s.get("digest"), str) and len(s["digest"]) == 32 and set(s["digest"]) <= _HEX16
            for s in samples)):
        bad("its list of samples")
    n = len(samples)

    def sizes(v: Any) -> bool:
        return isinstance(v, list) and len(v) == n and all(whole(z) for z in v)

    def recipe(v: Any) -> Dict[str, Any]:
        try:
            if not isinstance(v, dict):
                raise R.RecipeError("not a recipe")
            return R.validate(v)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError) as exc:
            raise StateError("the saved search is damaged: one of its recipes is not valid (%s)" % exc)

    def parents(v: Any, own: int) -> bool:
        return isinstance(v, list) and len(v) <= 2 and all(whole(p, 1, own - 1) for p in v)

    starts_in = state.get("starts")
    if not (isinstance(starts_in, list) and 1 <= len(starts_in) <= 64 and all(
            isinstance(e, dict) and whole(e.get("id"), 1) and sizes(e.get("sizes")) for e in starts_in)):
        bad("its starting recipes")
    starts = [{"id": e["id"], "sizes": list(e["sizes"]), "recipe": recipe(e.get("recipe"))} for e in starts_in]
    weights = state.get("weights")
    if "weights" not in state or weights is not None and not (isinstance(weights, list) and len(weights) == n
                                                               and all(number(w) and w > 0 for w in weights)):
        bad("the weights of its samples")
    if not (whole(state.get("seed_bytes"), 1) and number(state.get("seed_score")) and state["seed_score"] > 0
            and number(state.get("seed_complexity")) and state["seed_complexity"] > 0
            and whole(state.get("evaluations")) and number(state.get("seconds")) and whole(state.get("generation"))
            and whole(state.get("next_id"), 1) and whole(state.get("input_bytes"))):
        bad("its counters")
    cur = state.get("current")
    if not (isinstance(cur, dict) and whole(cur.get("tried")) and whole(cur.get("joined"))
            and isinstance(cur.get("improved"), bool) and text(cur.get("note"))):
        bad("the generation it was in")
    rng = state.get("rng")
    if not (isinstance(rng, list) and len(rng) == 3 and rng[0] == 3 and isinstance(rng[1], list)
            and len(rng[1]) == 625 and all(whole(v, 0, 0xFFFFFFFF) for v in rng[1]) and rng[1][624] <= 624
            and (rng[1][0] & 0x80000000 or any(rng[1][1:624]))       # (all zero: it would give 0 for ever)
            and (rng[2] is None or (isinstance(rng[2], float) and math.isfinite(rng[2])))):
        bad("its random numbers")
    seen = state.get("seen")
    if not (isinstance(seen, list) and len(seen) <= 20000000
            and all(isinstance(k, str) and len(k) == 16 and set(k) <= _HEX16 for k in seen)):
        bad("its list of the recipes that were tried")
    pop_in = state.get("population")
    if not (isinstance(pop_in, list) and 1 <= len(pop_in) <= MAX_POPULATION + 64 and all(
            isinstance(m, dict) and whole(m.get("id"), 1) and parents(m.get("parents"), m["id"])
            and whole(m.get("born")) and text(m.get("note")) and number(m.get("bytes")) and sizes(m.get("sizes"))
            for m in pop_in)):
        bad("its population")
    if len({m["id"] for m in pop_in}) != len(pop_in):
        bad("two recipes of its population have the same number")
    population = [{"id": m["id"], "parents": list(m["parents"]), "born": m["born"], "note": m["note"],
                   "bytes": float(m["bytes"]), "sizes": list(m["sizes"]), "recipe": recipe(m.get("recipe"))}
                  for m in pop_in]
    tree_in = state.get("tree")
    if not (isinstance(tree_in, dict) and len(tree_in) <= 2000000):
        bad("its family tree")
    tree: Dict[str, Dict[str, Any]] = {}
    for k, v in tree_in.items():
        if not (isinstance(k, str) and k.isascii() and k.isdigit() and len(k) <= 16 and int(k) >= 1 and isinstance(v, dict)
                and parents(v.get("parents"), int(k)) and whole(v.get("born")) and text(v.get("note"))
                and (v.get("bytes") is None or whole(v.get("bytes")))):
            bad("its family tree")
        tree[str(int(k))] = {"parents": list(v["parents"]), "born": v["born"], "note": v["note"], "bytes": v.get("bytes")}
    # the recipes that were being measured when the state was made (a state from before they were kept has none)
    fly_in = state.get("flying", [])
    if not (isinstance(fly_in, list) and len(fly_in) <= 4096 and all(
            isinstance(f, dict) and whole(f.get("id"), 1) and parents(f.get("parents"), f["id"]) and text(f.get("note"))
            for f in fly_in)):
        bad("the recipes it was measuring")
    flying = [{"id": f["id"], "parents": list(f["parents"]), "note": f["note"], "recipe": recipe(f.get("recipe"))}
              for f in sorted(fly_in, key=lambda f: f["id"])]
    if len({f["id"] for f in flying} | {m["id"] for m in population}) != len(flying) + len(population):
        bad("the numbering of its recipes")
    top = max([m["id"] for m in population] + [e["id"] for e in starts] + [int(k) for k in tree]
              + [f["id"] for f in flying])
    if state["next_id"] <= top:
        bad("the numbering of its recipes")

    def rows(name: str, wholes: Tuple[str, ...], numbers: Tuple[str, ...] = (), flags: Tuple[str, ...] = (),
             optional: Tuple[str, ...] = ()) -> List[Dict[str, Any]]:
        got = state.get(name)
        if not (isinstance(got, list) and len(got) <= 1000000):
            bad("its " + name)
        out = []
        for row in got:
            if not (isinstance(row, dict) and all(whole(row.get(k)) for k in wholes)
                    and all(number(row.get(k)) for k in numbers) and all(isinstance(row.get(k), bool) for k in flags)
                    and text(row.get("note"))):
                bad("its " + name)
            item = {k: row[k] for k in wholes + numbers + flags + ("note",)}
            for k in optional:
                if k in row:
                    if not (number(row[k]) or isinstance(row[k], bool)):
                        bad("its " + name)
                    item[k] = row[k]
            out.append(item)
        return out

    history = rows("history", ("evals", "bytes"), ("seconds",), optional=("balanced_bytes", "generation", "id"))
    generations = rows("generations", ("generation", "evaluations", "bytes", "worst", "members", "tried", "joined"),
                       ("seconds", "mean"), ("improved",))
    extra = state.get("extra", {})
    try:                                 # plain data that can be written again (json reads NaN; it is not written)
        extra = json.loads(json.dumps(extra, allow_nan=False)) if isinstance(extra, dict) else None
    except (TypeError, ValueError, RecursionError):
        extra = None
    if extra is None:
        bad("what was kept with it")
    return {
        "format": STATE_FORMAT, "version": STATE_VERSION, "puffinzip": str(state.get("puffinzip", ""))[:40],
        "settings": {"population": cfg["population"], "speed_weight": float(cfg["speed_weight"]),
                     "max_complexity": float(cfg["max_complexity"]), "balance": cfg["balance"], "seed": cfg["seed"],
                     "memory": cfg["memory"]},
        "samples": [{"name": s["name"], "bytes": s["bytes"], "digest": s["digest"]} for s in samples],
        "input_bytes": state["input_bytes"], "starts": starts,
        "weights": None if weights is None else [float(w) for w in weights],
        "seed_bytes": state["seed_bytes"], "seed_score": float(state["seed_score"]),
        "seed_complexity": float(state["seed_complexity"]), "evaluations": state["evaluations"],
        "seconds": float(state["seconds"]), "generation": state["generation"],
        "current": {"tried": cur["tried"], "joined": cur["joined"], "improved": cur["improved"], "note": cur["note"]},
        "next_id": state["next_id"], "rng": [3, list(rng[1]), rng[2]], "seen": list(seen),
        "population": population, "tree": tree, "flying": flying, "history": history, "generations": generations,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# the search loop
# ---------------------------------------------------------------------------

def evolve(samples: Sequence[Sample], seeds: Optional[Sequence[Dict[str, Any]]] = None, *,
           minutes: float = 10.0, max_evaluations: Optional[int] = None, population: Optional[int] = None,
           workers: Optional[int] = None, max_complexity: Optional[float] = None,
           max_slowdown: Optional[float] = None,
           speed_weight: float = 0.0003, memory: int = codec.DEFAULT_MEMORY, seed: int = 1,
           balance: bool = False, out_dir: Optional[str] = None,
           log: Callable[[str], None] = print,
           progress: Optional[Callable[[Dict[str, Any]], None]] = None,
           resume: Optional[Dict[str, Any]] = None,
           checkpoint: Optional[Callable[[Dict[str, Any]], None]] = None,
           checkpoint_seconds: float = CHECKPOINT_SECONDS,
           extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Search for a recipe that makes ``samples`` as small as possible.

    ``score = bytes * (1 + speed_weight * complexity)``; lower is better.
    Returns a report with the best recipe, its size, and the history
    (``complexity`` and ``seed_complexity`` say what the result and the best
    starting recipe cost in time, see :func:`complexity`).  With
    ``speed_weight=0`` the score is the size alone, limited only by
    ``max_complexity``.

    ``max_complexity`` is the largest cost a recipe may have (1.15 times that
    of the costliest starting recipe if not given).  ``max_slowdown`` states
    the limit the way a user thinks of it and takes precedence: 1.15 means
    "at most 15 % slower than the best starting recipe is on these samples".

    By default "bytes" is the plain total, so samples that compress badly
    (photos, audio) dominate.  With ``balance`` every sample counts the same:
    each size is divided by what the best starting recipe achieves on that
    sample, which is what you want when designing a general-purpose recipe.
    The report and the log always give real bytes (``bytes``, ``seed_bytes``);
    the balanced totals are reported next to them (``balanced_bytes``).

    The population and its generations
    ----------------------------------
    The search keeps the ``population`` best recipes it has measured (8 if
    not given).  A new recipe is made from one of them - the better of two
    picked at random - by changing it, or now and then by giving it models of
    a second one; it joins the population if it beats the worst member, which
    then leaves.  Every ``population`` new recipes count as one *generation*
    (generation 0 is the starting recipes).  Each recipe has a number and
    knows the numbers of the recipes it was made from, so the way from a
    starting recipe to the best one can be told (``lineage``).

    Two runs give the same result only with the same ``seed``, one worker and
    a ``max_evaluations`` limit that ends the search before the clock does:
    with several workers the order in which results arrive depends on timing.

    Keeping a search and continuing it
    ----------------------------------
    The report holds the ``state`` of the search: its population, the family
    tree, the random numbers, the counters - everything but the samples, of
    which only names, sizes and fingerprints are kept.  It is plain data for
    :func:`save_state`.  ``checkpoint``, if given, is called with such a state
    at the end of a generation, at most every ``checkpoint_seconds``, so that
    a search of hours survives a crash; with ``out_dir`` the state is also
    written to ``search.json`` there, at the same moments and at the end.
    ``extra`` is a dictionary of plain data that is kept in the state as it
    is (``state["extra"]``), for whatever the program that runs the search
    wants to find again; it is read every time a state is made, so it may
    change while the search runs.  A search that is continued keeps what its
    state holds there, with ``extra`` put over it.

    Give a state back as ``resume`` (see :func:`load_state`) and the search
    goes on where it stopped, for ``minutes`` and ``max_evaluations`` more.
    Its population, limits, scoring and random numbers are those of the
    state: ``seeds`` must not be given, and ``max_complexity``,
    ``max_slowdown``, ``speed_weight``, ``balance`` and ``seed`` are not used
    (``population``, if given, makes the population larger or smaller from
    here on).  With the samples the state was made on - and the same
    ``memory`` and program version - a search with one worker continues
    exactly as if it had never stopped, also when it was stopped in the
    middle of measuring a recipe (Ctrl-C, or Stop in the Web UI): the
    recipes that were being measured are kept in the state (``flying``) and
    are measured first when the search goes on.  (A search remembers the last
    ``SEEN_LIMIT`` recipes it has tried, so that it does not measure one twice;
    a search of days forgets the oldest rather than fill the memory.)  With other samples every recipe of
    the population and every starting recipe is measured again first
    (``same_samples`` in the report is ``False`` then), and the history
    begins anew, because sizes on different samples cannot be compared;
    the starting recipes then join the population again, as in a new
    search, so that the best of all of them on these samples go on.

    ``progress``, if given, is called with a dictionary after every recipe that
    has been measured - a program with a display can follow the search that
    way instead of reading the log.  ``phase`` is ``"seeds"`` while the
    starting recipes are measured (with ``done`` and ``total``, and with
    ``recipe``, ``bytes`` and ``sizes`` of the starting recipe that has just
    been measured, unless it was a repetition or did not fit) and
    ``"search"`` afterwards (with ``bytes``, the best real size so far,
    ``seed_bytes``, ``improved``: whether this recipe is a new best, and
    ``recipe`` and ``sizes``: the best recipe so far and the bytes it needs
    for each sample - both are the search's own objects, so read them only);
    ``evaluations``, ``seconds``, ``input_bytes`` and ``generation`` (the
    generations completed) are always there.  The first ``"search"`` call
    describes the best starting recipe.

    A search that is continued reports ``"resume"`` instead of ``"seeds"``:
    with ``same_samples``, ``done`` and ``total`` (recipes measured again;
    both 0 with the same samples) and, in the last such call, ``starts``: the
    starting recipes that can be used here, each with ``recipe``, ``bytes``
    and ``sizes``.  Its first ``"search"`` call describes the best recipe of
    the population.

    At the end of every generation - and once before the search begins - a
    call with ``phase`` ``"generation"`` describes the population:
    ``summary`` (``generation``, ``evaluations``, ``seconds``, ``bytes`` of
    the best recipe, ``mean`` and ``worst`` of the population, ``members``,
    and for the generation that has ended ``tried``, ``joined``,
    ``improved`` and the ``note`` of its last new best), ``members`` (the
    population, best first: ``id``, ``parents``, ``born``, ``note``,
    ``bytes``, ``sizes``, ``recipe`` - again the search's own objects) and
    ``lineage`` (the way to the best recipe, oldest first: ``id``, ``born``,
    ``note``, ``bytes``, ``parents``; ``bytes`` is ``None`` for a recipe that
    was never measured on these samples).
    """
    from . import __version__

    resumed = resume is not None
    if resumed:
        if seeds is not None:
            raise ValueError("a search that is continued has its recipes already: give seeds or resume, not both")
        kept = check_state(resume)
        cfg = kept["settings"]
        speed_weight, balance, seed = cfg["speed_weight"], cfg["balance"], cfg["seed"]
        max_complexity, max_slowdown = cfg["max_complexity"], None
        if population is None:
            population = cfg["population"]
    else:
        if seeds is None:
            seeds = [presets.get(n) for n in DEFAULT_SEEDS]
        seeds = [R.validate(s) for s in seeds]
        if max_slowdown is not None and not max_slowdown >= 1.0:
            raise ValueError("max_slowdown must be 1.0 or more (1.15 allows a recipe that is 15% slower)")
        if max_complexity is None:
            max_complexity = max(complexity(s) for s in seeds) * 1.15
    if population is None:
        population = DEFAULT_POPULATION
    if isinstance(population, bool) or not isinstance(population, int) or not 1 <= population <= MAX_POPULATION:
        raise ValueError("population must be a whole number from 1 to %d" % MAX_POPULATION)
    rng = random.Random(seed)
    workers = workers or max(1, (os.cpu_count() or 2))
    if not _jit.HAVE_NUMBA:
        workers = 1
    codec.warmup()
    total_in = sum(s.n for s in samples)
    described = describe_samples(samples)
    log(f"evolve: {len(samples)} samples, {total_in:,} bytes; {workers} worker(s)"
        + ("" if max_slowdown is not None else f"; complexity limit {max_complexity:.0f}"))

    def score_of(nbytes: float, rec: Dict[str, Any]) -> float:
        return nbytes * (1.0 + speed_weight * complexity(rec))

    seen: set = set()                        # fingerprints of the recipes tried, so that none is measured twice ...
    order: "collections.deque[str]" = collections.deque()   # ... and the same, oldest first: a search of days
    pop: List[Individual] = []                               #     forgets the oldest instead of filling the memory
    starts: List[Individual] = []            # the starting recipes that can be used here, in the order given
    tree: Dict[int, Dict[str, Any]] = {}     # number -> where that recipe came from, for the members and their ancestors
    history: List[Dict[str, Any]] = []
    generations: List[Dict[str, Any]] = []
    weights: Optional[List[float]] = None
    t_start = time.monotonic()                           # (not the wall clock: that may be set back meanwhile)
    before = kept["seconds"] if resumed else 0.0         # the time this search has worked in earlier runs
    evals = kept["evaluations"] if resumed else 0        # recipes measured by this search, in all its runs
    here = 0                                             # ... and in this run
    generation = kept["generation"] if resumed else 0    # generations completed
    current = dict(kept["current"]) if resumed else {"tried": 0, "joined": 0, "improved": False, "note": ""}
    next_id = kept["next_id"] if resumed else len(seeds) + 1
    same_samples: Optional[bool] = None
    # recipes that were made but not measured when the search was stopped: they are measured first, so that a search
    # that is continued goes on exactly as it would have (each: number, parents, recipe, what was changed, its key)
    waiting: List[Tuple[int, List[int], Dict[str, Any], str, str]] = [] if not resumed else [
        (f["id"], f["parents"], f["recipe"], f["note"], _key(f["recipe"])) for f in kept["flying"]]

    def seconds() -> float:
        return before + (time.monotonic() - t_start)

    def report(phase: str, **more: Any) -> None:
        if progress is not None:
            state: Dict[str, Any] = {"phase": phase, "evaluations": evals, "seconds": seconds(),
                                     "input_bytes": total_in, "generation": generation}
            state.update(more)
            progress(state)

    def weighed(sizes: Sequence[int]) -> float:
        if weights is None:
            return float(sum(sizes))
        return float(sum(w * z for w, z in zip(weights, sizes)))

    def see(key: str) -> None:
        seen.add(key)
        order.append(key)
        if len(order) > SEEN_LIMIT:
            seen.discard(order.popleft())

    def remember(ind: Individual) -> None:
        tree[ind.id] = {"parents": list(ind.parents), "born": ind.born, "note": ind.note, "bytes": ind.real}

    def balance_on(base: Sequence[int]) -> List[float]:
        # every sample gets the same influence: sizes are measured relative to the best starting recipe,
        # scaled so that its balanced total equals its real total
        mean = sum(base) / float(len(base))
        return [mean / max(1, b) for b in base]

    if not resumed:
        report("seeds", done=0, total=len(seeds))
        for i, s in enumerate(seeds):
            key = _key(s)
            if key in seen:
                continue
            see(key)
            nbytes, sizes = evaluate(s, samples, memory=memory)
            evals += 1
            here += 1
            if nbytes == float("inf"):
                report("seeds", done=i + 1, total=len(seeds))
                log(f"  seed {s.get('name', i)} does not fit into the memory budget and is not used")
                continue
            report("seeds", done=i + 1, total=len(seeds), recipe=s, bytes=int(nbytes), sizes=sizes)
            ind = Individual(i + 1, [], s, nbytes, sizes, score_of(nbytes, s), "seed %s" % s.get("name", i), 0)
            pop.append(ind)
            starts.append(ind)
            log(f"  seed {s.get('name', i):10s} {int(nbytes):>10,} bytes ({100.0 * nbytes / total_in:.2f}%)  "
                f"complexity {complexity(s):.0f}")
        if not pop:
            raise ValueError("none of the starting recipes fits into the memory budget (%d MiB)" % (memory >> 20))
        pop.sort(key=lambda x: x.score)
        if balance:
            weights = balance_on(pop[0].sizes)
            for ind in pop:
                ind.bytes = weighed(ind.sizes)
                ind.score = score_of(ind.bytes, ind.recipe)
            pop.sort(key=lambda x: x.score)
            log("  balanced scoring: every sample counts the same, whatever its size (sizes shown are real bytes)")
        seed_best = pop[0].bytes             # equal to seed_real, also with balanced scoring (see above)
        seed_real = pop[0].real
        seed_cost = complexity(pop[0].recipe)
        if max_slowdown is not None:
            max_complexity = seed_cost * max_slowdown        # (the search below reads it when it makes a recipe)
            log(f"  complexity limit {max_complexity:.0f}: {max_slowdown:.2f} times the best starting recipe")
        for ind in pop:
            remember(ind)
    else:
        for key in kept["seen"][-SEEN_LIMIT:]:
            if key not in seen:
                see(key)
        weights = kept["weights"]
        rng.setstate((3, tuple(kept["rng"][1]), kept["rng"][2]))
        starts = [Individual(e["id"], [], e["recipe"], 0.0, e["sizes"], 0.0,
                             "seed %s" % e["recipe"].get("name", e["id"] - 1), 0) for e in kept["starts"]]
        pop = [Individual(m["id"], m["parents"], m["recipe"], m["bytes"], m["sizes"],
                          score_of(m["bytes"], m["recipe"]), m["note"], m["born"]) for m in kept["population"]]
        tree = {int(k): v for k, v in kept["tree"].items()}
        history = kept["history"]
        generations = kept["generations"]
        seed_best, seed_real, seed_cost = kept["seed_score"], kept["seed_bytes"], kept["seed_complexity"]
        why = []                             # why sizes measured before do not hold here, if they do not
        if [(d["bytes"], d["digest"]) for d in described] != [(d["bytes"], d["digest"]) for d in kept["samples"]]:
            why.append("it worked on other samples before")
        if cfg["memory"] != memory:
            why.append("it worked with another memory budget before (%d MiB)" % (cfg["memory"] >> 20))
        if kept["puffinzip"] != __version__:
            why.append("it was saved by %s" % ("PuffinZip " + kept["puffinzip"] if kept["puffinzip"]
                                                 else "another version of PuffinZip"))
        same_samples = not why
        log(f"  continuing a search: generation {generation}, {evals} recipes tried, "
            f"population of {len(pop)}" + "".join("; " + w for w in why))
        again = 0 if same_samples else len({ind.id for ind in starts + pop})
        report("resume", same_samples=same_samples, done=0, total=again)
        if not same_samples:
            # Sizes on other samples (or with another memory budget, or from another version of the program)
            # say nothing here: every recipe is measured again, the starting recipes first - they are the
            # yardstick - and the history begins anew.
            log("  its recipes are measured again on these samples first" + ("" if why[0].startswith("it worked on other samples")
                                                                            else ", with this version and memory budget"))
            todo = starts + [ind for ind in pop if ind.id not in {s.id for s in starts}]
            measured: List[Tuple[float, List[int]]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for nbytes, sizes in pool.map(lambda ind: evaluate(ind.recipe, samples, memory=memory), todo):
                    measured.append((nbytes, sizes))
                    evals += 1
                    here += 1
                    report("resume", same_samples=False, done=len(measured), total=len(todo))
            got = {ind.id: result for ind, result in zip(todo, measured)}
            for ind in starts + pop:
                ind.bytes, ind.sizes = got[ind.id][0], list(got[ind.id][1])
            starts = [ind for ind in starts if ind.bytes != float("inf")]
            pop = [ind for ind in pop if ind.bytes != float("inf")]
            if not starts and not pop:
                raise ValueError("none of the recipes of this search fits into the memory budget (%d MiB)"
                                 % (memory >> 20))
            if not starts:                   # (the yardstick is then the best of what is left)
                starts = [min(pop, key=lambda x: x.bytes)]
            if not pop:
                pop = list(starts)
            weights = None
            for ind in starts:
                ind.score = score_of(ind.bytes, ind.recipe)
            first = min(starts, key=lambda x: x.score)
            if balance:
                weights = balance_on(first.sizes)
                for ind in starts:
                    ind.bytes = weighed(ind.sizes)
                    ind.score = score_of(ind.bytes, ind.recipe)
                first = min(starts, key=lambda x: x.score)
            seed_best, seed_real, seed_cost = first.bytes, first.real, complexity(first.recipe)
            # the starting recipes join the population again, as in a new search: the best of everything that
            # was measured here goes on (on these samples a starting recipe may beat the whole old population)
            ids = {ind.id for ind in pop}
            pop += [ind for ind in starts if ind.id not in ids]
            for ind in pop:
                ind.bytes = weighed(ind.sizes)
                ind.score = score_of(ind.bytes, ind.recipe)
            pop.sort(key=lambda x: x.score)
            del pop[population:]
            members = {ind.id for ind in pop} | {ind.id for ind in starts}
            for ident, node in tree.items():
                if ident not in members:
                    node["bytes"] = None     # (never measured on these samples)
            for ind in pop + starts:
                remember(ind)
            seen.clear()
            order.clear()
            for key in [_key(ind.recipe) for ind in pop + starts] + [job[4] for job in waiting]:
                if key not in seen:
                    see(key)
            history.clear()
            generations.clear()
            current = {"tried": 0, "joined": 0, "improved": False, "note": ""}
        else:
            for ind in starts:
                ind.bytes = weighed(ind.sizes)
                ind.score = score_of(ind.bytes, ind.recipe)
            pop.sort(key=lambda x: x.score)          # (as it was saved: the sort keeps the order of equals)
            if population != cfg["population"]:
                # made smaller from here on: the best stay.  (With the same setting nothing is cut, as in a search
                # that was never stopped: there the population is cut when a new recipe joins it.)
                del pop[population:]
        report("resume", same_samples=same_samples, done=again, total=again,
               starts=[{"recipe": ind.recipe, "bytes": ind.real, "sizes": ind.sizes} for ind in starts])
    log("  each line below is a new best score: the size, with a small penalty for slower recipes" if speed_weight > 0
        else "  each line below is a new best: a smaller size than any recipe before it")
    best = pop[0]

    def versus_start(ind: Individual) -> str:
        text = "%+.2f%% vs start" % (100.0 * (ind.real / float(seed_real) - 1))
        if weights is not None:
            text += ", %+.2f%% with every sample counted the same" % (100.0 * (ind.bytes / seed_best - 1))
        return text

    def entry(ind: Individual, at: float) -> Dict[str, Any]:
        item = {"evals": evals, "seconds": at, "bytes": ind.real, "note": ind.note, "generation": ind.born,
                "id": ind.id}
        if weights is not None:
            item["balanced_bytes"] = ind.bytes
        return item

    def lineage(ind: Individual) -> List[Dict[str, Any]]:
        """The way from a starting recipe to ``ind``, oldest first (a recipe's first parent is the one it was
        changed from; the second, if there is one, only gave models)."""
        steps: List[Dict[str, Any]] = []
        ident = ind.id
        while ident in tree:
            node = tree[ident]
            steps.append({"id": ident, "born": node["born"], "note": node["note"], "bytes": node["bytes"],
                          "parents": list(node["parents"])})
            if not node["parents"]:
                break
            ident = node["parents"][0]       # (always a smaller number, so this ends)
        steps.reverse()
        return steps

    def summary(tried: int, joined: int, improved: bool, note: str) -> Dict[str, Any]:
        reals = [p.real for p in pop]
        return {"generation": generation, "evaluations": evals, "seconds": round(seconds(), 1), "bytes": best.real,
                "mean": sum(reals) / float(len(reals)), "worst": max(reals), "members": len(pop),
                "tried": tried, "joined": joined, "improved": improved, "note": note}

    def describe_generation(item: Optional[Dict[str, Any]]) -> None:
        report("generation", bytes=best.real, seed_bytes=seed_real, summary=item, lineage=lineage(best),
               members=[{"id": p.id, "parents": p.parents, "born": p.born, "note": p.note, "bytes": p.real,
                         "sizes": p.sizes, "recipe": p.recipe} for p in pop])

    if not history:
        history.append(entry(best, round(seconds(), 1) if resumed else 0.0))
    if not generations:
        generations.append(summary(len(pop), len(pop), False, ""))
    deadline = t_start + minutes * 60.0
    describe_generation(generations[-1] if generations[-1]["generation"] == generation else None)
    report("search", bytes=best.real, seed_bytes=seed_real, improved=True, note=best.note,
           recipe=best.recipe, sizes=best.sizes)

    flying: Dict[Any, Tuple[int, List[int], Dict[str, Any], str, str]] = {}   # a recipe being measured -> as waiting

    def prune() -> None:
        """Keep the members, the starting recipes and their ancestors in the family tree; forget the rest."""
        # (the parents of recipes still being measured stay too: such a recipe may join the population later)
        wanted = ({p.id for p in pop} | {s.id for s in starts}
                  | {ident for job in list(flying.values()) + waiting for ident in job[1]})
        stack = list(wanted)
        while stack:
            for parent in tree.get(stack.pop(), {"parents": []})["parents"]:
                if parent not in wanted:
                    wanted.add(parent)
                    stack.append(parent)
        for ident in [i for i in tree if i not in wanted]:
            del tree[ident]

    def snapshot() -> Dict[str, Any]:
        """The state of the search as plain data that owns everything it holds."""
        prune()
        return {
            "format": STATE_FORMAT, "version": STATE_VERSION, "puffinzip": __version__,
            "settings": {"population": population, "speed_weight": float(speed_weight),
                         "max_complexity": float(max_complexity), "balance": bool(balance), "seed": seed,
                         "memory": int(memory)},
            "samples": [dict(d) for d in described], "input_bytes": total_in,
            "starts": [{"id": s.id, "recipe": R.clone(s.recipe), "sizes": list(s.sizes)} for s in starts],
            "weights": None if weights is None else list(weights),
            "seed_bytes": seed_real, "seed_score": float(seed_best), "seed_complexity": float(seed_cost),
            "evaluations": evals, "seconds": round(seconds(), 3), "generation": generation,
            "current": dict(current), "next_id": next_id,
            "rng": [3, list(rng.getstate()[1]), rng.getstate()[2]],
            "seen": list(order),
            # (recipes that were made and not yet measured: a search that is continued measures them first)
            "flying": [{"id": job[0], "parents": list(job[1]), "note": job[3], "recipe": R.clone(job[2])}
                       for job in sorted(list(flying.values()) + waiting, key=lambda job: job[0])],
            "population": [{"id": p.id, "parents": list(p.parents), "born": p.born, "note": p.note,
                            "bytes": float(p.bytes), "sizes": list(p.sizes), "recipe": R.clone(p.recipe)}
                           for p in pop],
            "tree": {str(i): dict(node, parents=list(node["parents"])) for i, node in sorted(tree.items())},
            "history": [dict(h) for h in history], "generations": [dict(g) for g in generations],
            "extra": dict(kept["extra"] if resumed else {}, **(extra or {})),
        }

    last_kept = time.monotonic()
    keeping_failed = False

    def keep(state: Optional[Dict[str, Any]] = None) -> None:
        """Hand the state of the search to whoever keeps it.  A search of hours is not lost because the disk
        is full: the problem is said once, and the search goes on."""
        nonlocal last_kept, keeping_failed
        last_kept = time.monotonic()
        if checkpoint is None and not out_dir:
            return
        try:
            fresh = state is None
            if fresh:
                state = snapshot()
            if out_dir:
                save_state(state, os.path.join(out_dir, "search.json"))
            if checkpoint is not None:
                # (a state that was handed in is also the report's: the receiver gets its own copy)
                checkpoint(state if fresh else copy.deepcopy(state))
            keeping_failed = False
        except (OSError, ValueError, TypeError) as exc:        # (a full disk; something in extra that is not data)
            if not keeping_failed:
                log(f"  the state of the search could not be saved ({exc}); the search goes on")
            keeping_failed = True

    def save() -> None:
        if not out_dir:
            return
        os.makedirs(out_dir, exist_ok=True)
        rec = R.clone(best.recipe)
        rec["name"] = "evolved"
        rec["description"] = ("evolved by puffinzip: %d bytes on the training sample (%.2f%% of original)"
                              % (best.real, 100.0 * best.real / total_in))
        tmp = os.path.join(out_dir, "best.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(R.to_json(rec))
        os.replace(tmp, os.path.join(out_dir, "best.json"))
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as fh:
            json.dump({"total_input_bytes": total_in, "seed_bytes": seed_real, "history": history,
                       "samples": [{"name": s.name, "bytes": s.n} for s in samples]}, fh, indent=1)

    def make_child() -> Optional[Tuple[Dict[str, Any], str, List[int], str]]:
        for _ in range(30):
            a = min(rng.sample(pop, min(2, len(pop))), key=lambda x: x.score)
            parents = [a.id]
            if len(pop) > 1 and rng.random() < 0.15:
                b = rng.choice(pop)
                res = crossover(a.recipe, b.recipe, rng, max_complexity) if b is not a else None
                parents.append(b.id)
            else:
                res = mutate(a.recipe, rng, max_complexity)
            if res is None:
                continue
            key = _key(res[0])
            if key in seen:
                continue
            see(key)
            return res[0], res[1], parents, key
        return None

    def run_one(job):
        rec, note, ref = job
        nbytes, sizes = evaluate(rec, samples, memory=memory, reference=ref, weights=weights)
        return rec, note, nbytes, sizes

    interrupted = False
    tree_limit = 2 * len(tree) + 1000        # the family tree is pruned whenever it has grown past this
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            last_log = time.monotonic()
            while True:
                now = time.monotonic()
                stop = now >= deadline
                while not stop and len(flying) < workers and (max_evaluations is None
                                                              or here + len(flying) < max_evaluations):
                    if waiting:                  # (made before the search was stopped: they come first)
                        job = waiting.pop(0)
                    else:
                        child = make_child()
                        if child is None:
                            break
                        job = (next_id, child[2], child[0], child[1], child[3])
                        next_id += 1
                    flying[pool.submit(run_one, (job[2], job[3], list(best.sizes)))] = job
                if not flying:
                    break
                done = [f for f in flying if f.done()]
                if not done:
                    time.sleep(0.02)
                    continue
                for fut in done:
                    rec, note, nbytes, sizes = fut.result()      # (raises if the search is being stopped)
                    ident, parents = flying.pop(fut)[:2]
                    evals += 1
                    here += 1
                    current["tried"] += 1
                    if nbytes == float("inf"):
                        report("search", bytes=best.real, seed_bytes=seed_real, improved=False, note=note,
                               recipe=best.recipe, sizes=best.sizes)
                    else:
                        ind = Individual(ident, parents, rec, nbytes, sizes, score_of(nbytes, rec), note,
                                         generation + 1)
                        if ind.score < pop[-1].score or len(pop) < population:
                            pop.append(ind)
                            pop.sort(key=lambda x: x.score)
                            del pop[population:]
                            if any(p is ind for p in pop):
                                remember(ind)
                                current["joined"] += 1
                        improved = ind.score < best.score
                        if improved:
                            best = ind
                            current["improved"] = True
                            current["note"] = note
                            elapsed = seconds()
                            history.append(entry(ind, round(elapsed, 1)))
                            log(f"  [{elapsed / 60.0:6.1f} min, generation {generation + 1:3d}, {evals:5d} tried] "
                                f"{ind.real:>10,} bytes ({versus_start(ind)})  {note}")
                            save()
                        report("search", bytes=best.real, seed_bytes=seed_real, improved=improved, note=note,
                               recipe=best.recipe, sizes=best.sizes)
                    if current["tried"] >= population:           # a generation is complete
                        generation += 1
                        generations.append(summary(current["tried"], current["joined"], current["improved"],
                                                   current["note"]))
                        if len(generations) > MAX_KEPT_GENERATIONS:
                            del generations[1:len(generations) // 2:2]
                        current = {"tried": 0, "joined": 0, "improved": False, "note": ""}
                        if len(tree) > tree_limit:
                            prune()
                            tree_limit = 2 * len(tree) + 1000
                        describe_generation(generations[-1])
                        if time.monotonic() - last_kept >= checkpoint_seconds:
                            keep()
                if time.monotonic() - last_log > 120:
                    last_log = time.monotonic()
                    log(f"  ... generation {generation + 1}, {evals} recipes tried, best {best.real:,} bytes")
    except KeyboardInterrupt:
        # Ctrl-C (see codec.interrupt): stop searching, keep what has been found
        interrupted = True
        log("evolve: interrupted - keeping the best recipe found so far")
    # (recipes that were still being measured are kept in the state as they are: a search that is continued
    # measures them first)
    final = snapshot()
    flying.clear()
    save()
    keep(final)
    elapsed = time.monotonic() - t_start
    log(f"evolve: finished after {elapsed / 60.0:.1f} min and {here if resumed else evals} recipes"
        + (f" ({evals} in all, generation {generation})" if resumed else "")
        + f"; best {best.real:,} bytes "
        f"({100.0 * best.real / total_in:.2f}% of the sample; {versus_start(best)})")
    out = R.clone(best.recipe)
    out["name"] = "evolved"
    result = {"recipe": out, "bytes": best.real, "seed_bytes": seed_real, "input_bytes": total_in,
              "evaluations": evals, "seconds": seconds(), "history": history, "balanced": bool(balance),
              "interrupted": interrupted,
              "complexity": complexity(best.recipe), "seed_complexity": seed_cost,
              "sizes": list(best.sizes),
              "population": [{"id": p.id, "parents": list(p.parents), "born": p.born, "bytes": p.real,
                              "note": p.note, "sizes": list(p.sizes), "recipe": p.recipe} for p in pop],
              "generation": generation, "generations": generations, "lineage": lineage(best),
              "resumed": resumed, "same_samples": same_samples, "measured": here, "state": final}
    if weights is not None:
        result["balanced_bytes"] = best.bytes
        result["seed_balanced_bytes"] = seed_best
    return result
