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
"""
from __future__ import annotations

import json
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
# the search loop
# ---------------------------------------------------------------------------

class Individual:
    __slots__ = ("recipe", "bytes", "sizes", "score", "note", "born")

    def __init__(self, rec, nbytes, sizes, score, note, born):
        self.recipe = rec
        self.bytes = nbytes                  # what the search minimises: the total, or the balanced total
        self.sizes = sizes
        self.score = score
        self.note = note
        self.born = born

    @property
    def real(self) -> int:
        """Bytes this recipe really needs for the samples."""
        return int(sum(self.sizes))


def evolve(samples: Sequence[Sample], seeds: Optional[Sequence[Dict[str, Any]]] = None, *,
           minutes: float = 10.0, max_evaluations: Optional[int] = None, population: int = 8,
           workers: Optional[int] = None, max_complexity: Optional[float] = None,
           max_slowdown: Optional[float] = None,
           speed_weight: float = 0.0003, memory: int = codec.DEFAULT_MEMORY, seed: int = 1,
           balance: bool = False, out_dir: Optional[str] = None,
           log: Callable[[str], None] = print,
           progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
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

    Two runs give the same result only with the same ``seed``, one worker and
    a ``max_evaluations`` limit that ends the search before the clock does:
    with several workers the order in which results arrive depends on timing.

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
    ``evaluations``, ``seconds`` and ``input_bytes`` are always there.  The
    first ``"search"`` call describes the best starting recipe.
    """
    rng = random.Random(seed)
    if seeds is None:
        seeds = [presets.get(n) for n in DEFAULT_SEEDS]
    seeds = [R.validate(s) for s in seeds]
    if max_slowdown is not None and not max_slowdown >= 1.0:
        raise ValueError("max_slowdown must be 1.0 or more (1.15 allows a recipe that is 15% slower)")
    if max_complexity is None:
        max_complexity = max(complexity(s) for s in seeds) * 1.15
    workers = workers or max(1, (os.cpu_count() or 2))
    if not _jit.HAVE_NUMBA:
        workers = 1
    codec.warmup()
    total_in = sum(s.n for s in samples)
    log(f"evolve: {len(samples)} samples, {total_in:,} bytes; {workers} worker(s)"
        + ("" if max_slowdown is not None else f"; complexity limit {max_complexity:.0f}"))

    def score_of(nbytes: float, rec: Dict[str, Any]) -> float:
        return nbytes * (1.0 + speed_weight * complexity(rec))

    seen = set()
    pop: List[Individual] = []
    history: List[Dict[str, Any]] = []
    t_start = time.time()
    evals = 0

    def report(phase: str, **more: Any) -> None:
        if progress is not None:
            state: Dict[str, Any] = {"phase": phase, "evaluations": evals, "seconds": time.time() - t_start,
                                     "input_bytes": total_in}
            state.update(more)
            progress(state)

    report("seeds", done=0, total=len(seeds))
    for i, s in enumerate(seeds):
        key = _canon(s)
        if key in seen:
            continue
        seen.add(key)
        nbytes, sizes = evaluate(s, samples, memory=memory)
        evals += 1
        if nbytes == float("inf"):
            report("seeds", done=i + 1, total=len(seeds))
            log(f"  seed {s.get('name', i)} does not fit into the memory budget and is not used")
            continue
        report("seeds", done=i + 1, total=len(seeds), recipe=s, bytes=int(nbytes), sizes=sizes)
        pop.append(Individual(s, nbytes, sizes, score_of(nbytes, s), "seed %s" % s.get("name", i), 0))
        log(f"  seed {s.get('name', i):10s} {int(nbytes):>10,} bytes ({100.0 * nbytes / total_in:.2f}%)  "
            f"complexity {complexity(s):.0f}")
    if not pop:
        raise ValueError("none of the starting recipes fits into the memory budget (%d MiB)" % (memory >> 20))
    pop.sort(key=lambda x: x.score)
    weights: Optional[List[float]] = None
    if balance and pop:
        # every sample gets the same influence: sizes are measured relative to the best seed,
        # scaled so that the best seed's balanced total equals its real total
        base = pop[0].sizes
        mean = sum(base) / float(len(base))
        weights = [mean / max(1, b) for b in base]
        for ind in pop:
            ind.bytes = float(sum(w * z for w, z in zip(weights, ind.sizes)))
            ind.score = score_of(ind.bytes, ind.recipe)
        pop.sort(key=lambda x: x.score)
        log("  balanced scoring: every sample counts the same, whatever its size (sizes shown are real bytes)")
    log("  each line below is a new best score: the size, with a small penalty for slower recipes" if speed_weight > 0
        else "  each line below is a new best: a smaller size than any recipe before it")
    seed_best = pop[0].bytes                 # equal to seed_real, also with balanced scoring (see above)
    seed_real = pop[0].real
    seed_cost = complexity(pop[0].recipe)
    if max_slowdown is not None:
        max_complexity = seed_cost * max_slowdown        # (the search below reads it when it makes a recipe)
        log(f"  complexity limit {max_complexity:.0f}: {max_slowdown:.2f} times the best starting recipe")
    best = pop[0]

    def versus_start(ind: Individual) -> str:
        text = "%+.2f%% vs start" % (100.0 * (ind.real / float(seed_real) - 1))
        if weights is not None:
            text += ", %+.2f%% with every sample counted the same" % (100.0 * (ind.bytes / seed_best - 1))
        return text

    def entry(ind: Individual, seconds: float) -> Dict[str, Any]:
        item = {"evals": evals, "seconds": seconds, "bytes": ind.real, "note": ind.note}
        if weights is not None:
            item["balanced_bytes"] = ind.bytes
        return item

    history.append(entry(best, 0.0))
    deadline = t_start + minutes * 60.0
    report("search", bytes=best.real, seed_bytes=seed_real, improved=True, note=best.note,
           recipe=best.recipe, sizes=best.sizes)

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

    def make_child() -> Optional[Tuple[Dict[str, Any], str]]:
        for _ in range(30):
            a = min(rng.sample(pop, min(2, len(pop))), key=lambda x: x.score)
            if len(pop) > 1 and rng.random() < 0.15:
                b = rng.choice(pop)
                res = crossover(a.recipe, b.recipe, rng, max_complexity) if b is not a else None
            else:
                res = mutate(a.recipe, rng, max_complexity)
            if res is None:
                continue
            key = _canon(res[0])
            if key in seen:
                continue
            seen.add(key)
            return res
        return None

    def run_one(job):
        rec, note, ref = job
        nbytes, sizes = evaluate(rec, samples, memory=memory, reference=ref, weights=weights)
        return rec, note, nbytes, sizes

    interrupted = False
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = set()
            last_log = time.time()
            while True:
                now = time.time()
                stop = now >= deadline
                while not stop and len(pending) < workers and (max_evaluations is None
                                                               or evals + len(pending) < max_evaluations):
                    child = make_child()
                    if child is None:
                        break
                    pending.add(pool.submit(run_one, (child[0], child[1], list(best.sizes))))
                if not pending:
                    break
                done = [f for f in pending if f.done()]
                if not done:
                    time.sleep(0.02)
                    continue
                for fut in done:
                    pending.discard(fut)
                    rec, note, nbytes, sizes = fut.result()
                    evals += 1
                    if nbytes == float("inf"):
                        report("search", bytes=best.real, seed_bytes=seed_real, improved=False, note=note,
                               recipe=best.recipe, sizes=best.sizes)
                        continue
                    ind = Individual(rec, nbytes, sizes, score_of(nbytes, rec), note, evals)
                    if ind.score < pop[-1].score or len(pop) < population:
                        pop.append(ind)
                        pop.sort(key=lambda x: x.score)
                        del pop[population:]
                    improved = ind.score < best.score
                    if improved:
                        best = ind
                        elapsed = time.time() - t_start
                        history.append(entry(ind, round(elapsed, 1)))
                        log(f"  [{elapsed / 60.0:6.1f} min, {evals:5d} tried] {ind.real:>10,} bytes "
                            f"({versus_start(ind)})  {note}")
                        save()
                    report("search", bytes=best.real, seed_bytes=seed_real, improved=improved, note=note,
                           recipe=best.recipe, sizes=best.sizes)
                if time.time() - last_log > 120:
                    last_log = time.time()
                    log(f"  ... {evals} recipes tried, best {best.real:,} bytes")
    except KeyboardInterrupt:
        # Ctrl-C (see codec.interrupt): stop searching, keep what has been found
        interrupted = True
        log("evolve: interrupted - keeping the best recipe found so far")
    save()
    elapsed = time.time() - t_start
    log(f"evolve: finished after {elapsed / 60.0:.1f} min and {evals} recipes; best {best.real:,} bytes "
        f"({100.0 * best.real / total_in:.2f}% of the sample; {versus_start(best)})")
    out = R.clone(best.recipe)
    out["name"] = "evolved"
    report = {"recipe": out, "bytes": best.real, "seed_bytes": seed_real, "input_bytes": total_in,
              "evaluations": evals, "seconds": elapsed, "history": history, "balanced": bool(balance),
              "interrupted": interrupted,
              "complexity": complexity(best.recipe), "seed_complexity": seed_cost,
              "sizes": list(best.sizes),
              "population": [{"bytes": p.real, "note": p.note} for p in pop]}
    if weights is not None:
        report["balanced_bytes"] = best.bytes
        report["seed_balanced_bytes"] = seed_best
    return report
