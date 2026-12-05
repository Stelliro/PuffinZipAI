"""Random recipes drawn from the full range that ``recipe.validate`` accepts.

The evolution search only produces sensible recipes.  A compressed file can
carry *any* valid recipe, so the tests also need recipes nobody would write:
maximal distances, tiny tables, extreme learning rates, 32 models, ...
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from puffinzip import recipe as R

import pz_samples as S

_NAMES = list(R.FEATURES)


def _dist(rng: random.Random) -> int:
    return rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 8, 16, 255, 256, 4096, 65535, rng.randint(1, 65535)])


def _term(rng: random.Random) -> List[Any]:
    name = rng.choice(_NAMES)
    if name == "byte":
        return ["byte", _dist(rng), rng.choice([255, 255, 1, 128, 15, 240, rng.randint(1, 255)])]
    if name == "above":
        return ["above", rng.randint(-8, 8), rng.randint(1, 2), rng.choice([255, 255, 1, 192, rng.randint(1, 255)])]
    if name == "posmod":
        return ["posmod", rng.choice([2, 3, 4, 8, 65536, rng.randint(2, 65536)])]
    if name == "const":
        return ["const", rng.choice([0, 1, 0xFFFFFF, rng.randint(0, 0xFFFFFF)])]
    if name == "class":
        return ["class", _dist(rng)]
    if name == "field":
        return ["field", rng.randint(0, 4)]
    if name == "line":
        return ["line", rng.randint(1, 16)]
    if name == "delta":
        a = _dist(rng)
        b = _dist(rng)
        while b == a:
            b = _dist(rng)
        return ["delta", a, b]
    return [name]


def _ctx(rng: random.Random, maxterms: int = 8) -> List[List[Any]]:
    return [_term(rng) for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4, maxterms]))]


def _raw(rng: random.Random) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"models": []}
    for _ in range(rng.choice([1, 2, 3, 5, 8, 12, 20, 32])):
        m: Dict[str, Any] = {"ctx": _ctx(rng)}
        if rng.random() < 0.25:
            m["direct"] = True
            m["ctx"] = [t for t in m["ctx"] if R.FEATURES[t[0]][2]][:2]
        if rng.random() < 0.6:
            m["bits"] = rng.choice([6, 7, 10, 12, 16, 18, 22, 24])
        if rng.random() < 0.5:
            m["limit"] = rng.choice([1, 2, 30, 127, 255, 1023, rng.randint(1, 1023)])
        rec["models"].append(m)
    if rng.random() < 0.8:
        rec["match"] = [{"minlen": rng.randint(2, 32), "bits": rng.choice([8, 10, 16, 22, 24]),
                         "rate": rng.randint(2, 10)} for _ in range(rng.randint(0, 2))]
    if rng.random() < 0.8:
        rec["mixers"] = [{"ctx": _ctx(rng, 3), "size": 1 << rng.randint(0, 16), "bit": rng.choice(list(R.BIT_KINDS))}
                         for _ in range(rng.randint(1, 8))]
    if rng.random() < 0.7:
        rec["final"] = rng.choice(list(R.FINAL_KINDS))
    if rng.random() < 0.8:
        apms = []
        for _ in range(rng.randint(0, 4)):
            a: Dict[str, Any] = {"ctx": _ctx(rng, 3), "rate": rng.randint(3, 9), "weight": 0}
            if rng.random() < 0.5:
                a["hashed"] = True
                a["size"] = 1 << rng.randint(8, rng.choice([8, 12, 16, 20]))
            else:
                a["size"] = 1 << rng.randint(0, 10)
            apms.append(a)
        left = 16
        for a in apms:
            a["weight"] = rng.randint(0, left)
            left -= a["weight"]
        rec["apms"] = apms
        rec["mix_weight"] = left
    if rng.random() < 0.6:
        s = rng.choice([1, 2, 50, 112, 400, 1024])
        e = rng.choice([1, 2, 50, 112, 400, 1024])
        rec["lr"] = [max(s, e), min(s, e), rng.choice([0, 0, 1, 10, 14, 20, 30])]
    if rng.random() < 0.5:
        rec["lr2"] = rng.choice([0, 1, 8, 100, 1024])
    if rng.random() < 0.5:
        rec["winit"] = rng.choice([0, 1, 9830, 65536, 1 << 18])
    if rng.random() < 0.5:
        rec["wordmode"] = rng.randint(0, 2)
    if rng.random() < 0.5:
        rec["verify"] = rng.choice([32, 33, 400, 65535])
    if rng.random() < 0.4:
        rec["states"] = {"cap": [rng.choice([1, 2, 5, 30, 255]) for _ in range(rng.randint(1, 16))],
                         "lb_total": rng.randint(0, 32), "seq_len": rng.randint(0, 4)}
    return rec


def random_recipe(rng: random.Random, max_memory: int = 200 << 20, data_len: int = 4096) -> Dict[str, Any]:
    """A validated recipe using extreme but legal settings."""
    while True:
        raw = _raw(rng)
        rec = None
        for attempt in range(12):
            try:
                rec = R.validate(raw)
                break
            except R.RecipeError as exc:
                msg = str(exc)
                if msg.startswith("mixers["):                 # too many weight sets: shrink the selectors
                    for mx in raw.get("mixers", []):
                        mx["size"] = max(1, mx["size"] >> 3)
                        if rng.random() < 0.3:
                            mx["ctx"] = mx["ctx"][:1]
                elif msg.startswith("state machine"):
                    raw["states"] = {"cap": [rng.choice([3, 5, 9, 12, 30, 50]) for _ in range(rng.randint(2, 8))],
                                     "lb_total": rng.randint(0, 12), "seq_len": rng.randint(0, 4)}
                    if attempt > 6:
                        raw.pop("states", None)
                elif msg.startswith("models["):
                    i = int(msg[7:msg.index("]")])
                    raw["models"][i] = {"ctx": _ctx(rng)}
                else:
                    break
        if rec is not None and R.memory_estimate(rec, data_len, R.MAX_SHRINK, validated=True) <= max_memory:
            return rec


def random_data(rng: random.Random, i: int, maxlen: int) -> bytes:
    n = rng.choice([1, 2, 3, 5, 17, 100, 257, 1000, maxlen, rng.randint(1, maxlen)])
    k = rng.randrange(7)
    if k == 0:
        return S.text(n, i)
    if k == 1:
        return S.records(n, rng.choice([2, 3, 12, 24, 100]), i)
    if k == 2:
        return S.noise(n, i)
    if k == 3:
        return S.mixed(n, i)
    if k == 4:
        return (b"abc" * n)[:n]
    if k == 5:
        return bytes((j * j + i) & 255 for j in range(n))
    return bytes(rng.choice(b"\n\t ,;|ab\x00\xff") for _ in range(n))


def cases(seed: int, count: int, maxlen: int):
    """Deterministic list of (name, data, recipe, record length, memory budget)."""
    rng = random.Random(seed)
    out = []
    for i in range(count):
        rec = random_recipe(rng, data_len=maxlen)
        data = random_data(rng, i, maxlen)
        reclen = rng.choice([0, 0, 0, 2, 3, 7, 24, 4096, 65535])
        memory = rng.choice([512 << 20, tight_memory(rec, len(data), rng.choice([2, 4, 16]))])
        out.append((f"fuzz{seed}-{i}", data, rec, reclen, memory))
    return out


def tight_memory(rec, n: int, divisor: int = 1 << 20) -> int:
    """A memory budget that ``rec`` can just meet for ``n`` bytes (with or without the primer).

    The larger ``divisor``, the closer to the smallest possible model, i.e. the
    more the tables have to shrink.
    """
    from puffinzip import primer, recipe
    rec = recipe.validate(rec)
    total = n + primer.length(1)
    floor = recipe.memory_estimate(rec, total, recipe.MAX_SHRINK, validated=True)
    full = recipe.memory_estimate(rec, total, 0, validated=True)
    return max(1 << 20, floor + (full - floor) // divisor)
