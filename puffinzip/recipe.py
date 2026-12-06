"""Recipes: declarative descriptions of a compression model.

A *recipe* is plain data (a JSON-compatible ``dict``) that says which context
models, match models, mixers and refinement stages the kernel should run.
Because a recipe is data rather than code it can be

* stored inside a compressed file, so any future recipe stays decodable,
* mutated, crossed over and scored by the evolutionary search
  (:mod:`puffinzip.evolve`), with the score being real compressed bytes.

Schema (all keys optional except ``models``)::

    {
      "models": [                      # context models, 1..32
        {"ctx": [["byte", 1], ["byte", 2]],   # what the model looks at
         "bits": 22,                   # log2 of hash buckets (upper bound)
         "limit": 255,                 # adaptation limit of its probability map
         "direct": false}              # true: exact table instead of hashing
      ],
      "match": [{"minlen": 6, "bits": 22, "rate": 6}],     # 0..2
      "mixers": [{"ctx": [], "size": 1, "bit": "c0"}],     # 1..8 weight-set selectors
      "final": "none",                 # selector of the 2nd layer: none | c0 | bitpos | order
      "apms": [{"ctx": [], "size": 1, "rate": 6, "weight": 4, "hashed": false}],
      "mix_weight": 2,                 # mix_weight + sum(apm weights) must be 16
      "lr": [112, 112, 0],             # learning rate: start, end, decay shift
      "lr2": 8, "winit": 9830, "wordmode": 0, "verify": 400,
      "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3}
    }

Context terms
-------------
``["byte", k]`` or ``["byte", k, mask]``  the k-th previous byte (k >= 1), optionally masked
``["word"]`` ``["pword"]`` ``["pword2"]``  hash of the current / previous / second previous word
``["col"]``                              column within the current line
``["above", off]``                       byte of the previous line at column ``col + off``;
``["above", off, up, mask]``             ``up`` = 2 looks two lines up, ``mask`` keeps some bits
``["line", k]``                          hash of the first ``k`` bytes of the current line
``["field", d]``                         number of delimiters seen in this line
                                         (d: 0 ``,`` 1 TAB 2 space 3 ``;`` 4 ``|``)
``["class", k]``                         character class of the k-th previous byte
``["posmod", m]``                        file position modulo ``m`` (fixed-width records)
``["delta", a, b]``                      difference between the a-th and b-th previous bytes
``["ind1"]`` ``["ind2"]``                what followed the last occurrences of the previous
                                         byte / the previous two bytes ("indirect" context)
``["ebyte"]`` ``["mlen"]``               byte predicted by the match model / its length class
``["const", a]``                         a constant (decorrelates otherwise equal contexts)

A "line" normally ends at a newline.  When the encoder finds that the data
consists of fixed-length records (a bitmap, a table of structs, ...) it stores
the record length in the frame, and ``col``, ``above``, ``line`` and ``field``
then refer to records instead - the same recipe becomes a 2-D model.

Mixer selectors combine a context with one per-bit quantity (``"bit"``):
``none``, ``c0`` (the bits of the current byte so far), ``bitpos``, ``match``
(state of the match model), ``match_bitpos``, ``order`` (how many models
have seen their current context before - a confidence signal) and
``order_bitpos``.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import kernel as K
from . import tables

RECIPE_FORMAT = 1

# name -> (feature id, number of parameters, byte_valued, raw)
#   byte_valued: the low 8 bits are meaningful on their own (allowed in direct models)
#   raw:         small values that can select a table row without hashing
FEATURES: Dict[str, Tuple[int, int, bool, bool]] = {
    "byte": (K.F_BYTE, 2, True, True),
    "word": (K.F_WORD, 0, False, False),
    "pword": (K.F_PWORD, 0, False, False),
    "col": (K.F_COL, 0, True, True),
    "above": (K.F_ABOVE, 3, True, True),
    "posmod": (K.F_POSMOD, 1, False, True),
    "ebyte": (K.F_EBYTE, 0, False, True),
    "mlen": (K.F_MLEN, 0, True, True),
    "const": (K.F_CONST, 1, False, False),
    "class": (K.F_CLASS, 1, True, True),
    "field": (K.F_FIELD, 1, True, True),
    "pword2": (K.F_PWORD2, 0, False, False),
    "line": (K.F_LINE, 1, False, False),
    "ind1": (K.F_IND1, 0, False, False),
    "ind2": (K.F_IND2, 0, False, False),
    "delta": (K.F_DELTA, 2, True, True),
}
_FEATURE_BY_ID = {v[0]: k for k, v in FEATURES.items()}

BIT_KINDS = {"none": 0, "c0": 1, "bitpos": 2, "match": 3, "match_bitpos": 4, "order": 5, "order_bitpos": 6}
_BIT_KIND_NAMES = {v: k for k, v in BIT_KINDS.items()}
_BIT_MULT = {0: 1, 1: 256, 2: 8, 3: 33, 4: 264, 5: 32, 6: 256}
FINAL_KINDS = {"none": 0, "c0": 1, "bitpos": 2, "order": 3}
_FINAL_NAMES = {v: k for k, v in FINAL_KINDS.items()}

MAX_MODELS = 32
MAX_TERMS = 8
MAX_MATCH = 2
MAX_MIXERS = 8
MAX_APMS = 4
MAX_DISTINCT_FEATURES = 200
MIN_HASH_BITS = 6
MAX_HASH_BITS = 24
MAX_DISTANCE = 65535
MAX_SELECTOR_SETS = 1 << 20          # weight sets per mixer
MAX_APM_DIRECT = 1024
DEFAULT_MEMORY_LIMIT = 2 << 30       # refuse to build models larger than this unless told otherwise

SIZE_SLACK = 1                       # buckets = input length / 2 unless the recipe asks for fewer
MAX_SHRINK = 15


class RecipeError(ValueError):
    """Raised for a malformed or out-of-range recipe."""


# ---------------------------------------------------------------------------
# Validation / normalisation
# ---------------------------------------------------------------------------

def _int(v: Any, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise RecipeError(f"{what}: expected an integer, got {v!r}")
    v = int(v)
    if v < lo or v > hi:
        raise RecipeError(f"{what}: {v} outside [{lo}, {hi}]")
    return v


def _pow2(v: int, what: str) -> int:
    if v & (v - 1):
        raise RecipeError(f"{what}: {v} is not a power of two")
    return v


def _norm_term(term: Any, what: str) -> List[Any]:
    if isinstance(term, str):
        term = [term]
    if not isinstance(term, (list, tuple)) or not term or not isinstance(term[0], str):
        raise RecipeError(f"{what}: a context term must look like ['byte', 1]")
    name = term[0]
    if name not in FEATURES:
        raise RecipeError(f"{what}: unknown context feature {name!r}")
    npar = FEATURES[name][1]
    args = list(term[1:])
    if name == "byte":
        if len(args) == 1:
            args.append(255)
        if len(args) != 2:
            raise RecipeError(f"{what}: 'byte' takes a distance and an optional mask")
        k = _int(args[0], 1, MAX_DISTANCE, f"{what}: byte distance")
        mask = _int(args[1], 1, 255, f"{what}: byte mask")
        return [name, k, mask]
    if name == "above":
        if len(args) == 1:
            args.append(1)
        if len(args) == 2:
            args.append(255)
        if len(args) != 3:
            raise RecipeError(f"{what}: 'above' takes an offset and optionally lines-up and a mask")
        return [name, _int(args[0], -8, 8, f"{what}: above offset"), _int(args[1], 1, 2, f"{what}: above lines up"),
                _int(args[2], 1, 255, f"{what}: above mask")]
    if len(args) != npar:
        raise RecipeError(f"{what}: {name!r} takes {npar} parameter(s)")
    if name == "posmod":
        return [name, _int(args[0], 2, 65536, f"{what}: posmod modulus")]
    if name == "const":
        return [name, _int(args[0], 0, 0xFFFFFF, f"{what}: const")]
    if name == "class":
        return [name, _int(args[0], 1, MAX_DISTANCE, f"{what}: class distance")]
    if name == "field":
        return [name, _int(args[0], 0, 4, f"{what}: field delimiter")]
    if name == "line":
        return [name, _int(args[0], 1, 16, f"{what}: line prefix length")]
    if name == "delta":
        a = _int(args[0], 1, MAX_DISTANCE, f"{what}: delta distance")
        b = _int(args[1], 1, MAX_DISTANCE, f"{what}: delta distance")
        if a == b:
            raise RecipeError(f"{what}: delta needs two different distances")
        return [name, a, b]
    return [name]


def _norm_ctx(ctx: Any, what: str) -> List[List[Any]]:
    if ctx is None:
        ctx = []
    if not isinstance(ctx, (list, tuple)):
        raise RecipeError(f"{what}: 'ctx' must be a list of terms")
    if len(ctx) > MAX_TERMS:
        raise RecipeError(f"{what}: more than {MAX_TERMS} context terms")
    return [_norm_term(t, what) for t in ctx]


def _byte_valued(ctx: List[List[Any]]) -> bool:
    return all(FEATURES[t[0]][2] for t in ctx)


#: A recipe may say what it is called and what it is; longer texts are cut to these lengths.  (Neither is
#: part of a compressed file.)
MAX_NAME = 64
MAX_DESCRIPTION = 400


def _keys(d: Any, allowed: set, what: str) -> None:
    if not isinstance(d, dict):
        raise RecipeError(f"{what}: must be a dict")
    extra = set(d) - allowed
    if extra:
        raise RecipeError(f"{what}: unknown key(s) {sorted(extra)}")


def validate(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Check a recipe and return a normalised deep copy with all defaults filled in."""
    _keys(recipe, {"name", "description", "models", "match", "mixers", "final", "apms", "mix_weight",
                   "lr", "lr2", "winit", "wordmode", "verify", "states"}, "recipe")
    out: Dict[str, Any] = {}
    if "name" in recipe:
        out["name"] = str(recipe["name"])[:MAX_NAME]
    if "description" in recipe:
        out["description"] = str(recipe["description"])[:MAX_DESCRIPTION]

    models = recipe.get("models")
    if not isinstance(models, (list, tuple)) or not (1 <= len(models) <= MAX_MODELS):
        raise RecipeError(f"'models' must be a list of 1..{MAX_MODELS} entries")
    nm = []
    for i, m in enumerate(models):
        what = f"models[{i}]"
        _keys(m, {"ctx", "bits", "limit", "direct"}, what)
        ctx = _norm_ctx(m.get("ctx"), what)
        direct = bool(m.get("direct", False))
        if direct and (len(ctx) > 2 or not _byte_valued(ctx)):
            raise RecipeError(f"{what}: a direct model needs at most two byte-valued terms")
        bits = _int(m.get("bits", 22), MIN_HASH_BITS, MAX_HASH_BITS, f"{what}: bits")
        limit = _int(m.get("limit", 255), 1, tables.RECIP_SIZE - 1, f"{what}: limit")
        nm.append({"ctx": ctx, "bits": bits, "limit": limit, "direct": direct})
    out["models"] = nm

    match = recipe.get("match", [{"minlen": 6, "bits": 22, "rate": 6}])
    if not isinstance(match, (list, tuple)) or len(match) > MAX_MATCH:
        raise RecipeError(f"'match' must be a list of at most {MAX_MATCH} entries")
    mm = []
    for i, m in enumerate(match):
        what = f"match[{i}]"
        _keys(m, {"minlen", "bits", "rate"}, what)
        mm.append({"minlen": _int(m.get("minlen", 6), 2, 32, f"{what}: minlen"),
                   "bits": _int(m.get("bits", 22), 8, MAX_HASH_BITS, f"{what}: bits"),
                   "rate": _int(m.get("rate", 6), 2, 10, f"{what}: rate")})
    out["match"] = mm

    mixers = recipe.get("mixers", [{"ctx": [], "size": 1, "bit": "c0"}])
    if not isinstance(mixers, (list, tuple)) or not (1 <= len(mixers) <= MAX_MIXERS):
        raise RecipeError(f"'mixers' must be a list of 1..{MAX_MIXERS} entries")
    ns = []
    for i, s in enumerate(mixers):
        what = f"mixers[{i}]"
        _keys(s, {"ctx", "size", "bit"}, what)
        ctx = _norm_ctx(s.get("ctx"), what)
        bit = s.get("bit", "c0")
        if not isinstance(bit, str) or bit not in BIT_KINDS:
            raise RecipeError(f"{what}: 'bit' must be one of {sorted(BIT_KINDS)}")
        size = _pow2(_int(s.get("size", 256 if ctx else 1), 1, 65536, f"{what}: size"), f"{what}: size")
        if not ctx:
            size = 1
        if size * _BIT_MULT[BIT_KINDS[bit]] > MAX_SELECTOR_SETS:
            raise RecipeError(f"{what}: too many weight sets")
        ns.append({"ctx": ctx, "size": size, "bit": bit})
    out["mixers"] = ns

    final = recipe.get("final", "none")
    if not isinstance(final, str) or final not in FINAL_KINDS:
        raise RecipeError(f"'final' must be one of {sorted(FINAL_KINDS)}")
    out["final"] = final

    apms = recipe.get("apms", [])
    if not isinstance(apms, (list, tuple)) or len(apms) > MAX_APMS:
        raise RecipeError(f"'apms' must be a list of at most {MAX_APMS} entries")
    na = []
    for i, a in enumerate(apms):
        what = f"apms[{i}]"
        _keys(a, {"ctx", "size", "rate", "weight", "hashed"}, what)
        ctx = _norm_ctx(a.get("ctx"), what)
        hashed = bool(a.get("hashed", False))
        if hashed:
            size = _pow2(_int(a.get("size", 65536), 256, 1 << 22, f"{what}: size"), f"{what}: size")
        else:
            size = _pow2(_int(a.get("size", 256 if ctx else 1), 1, MAX_APM_DIRECT, f"{what}: size"),
                         f"{what}: size")
            if not ctx:
                size = 1
        na.append({"ctx": ctx, "size": size,
                   "rate": _int(a.get("rate", 6), 3, 9, f"{what}: rate"),
                   "weight": _int(a.get("weight", 4), 0, 16, f"{what}: weight"),
                   "hashed": hashed})
    out["apms"] = na
    default_mix = 16 - sum(a["weight"] for a in na)
    mix_weight = _int(recipe.get("mix_weight", default_mix), 0, 16, "mix_weight")
    if mix_weight + sum(a["weight"] for a in na) != 16:
        raise RecipeError("mix_weight plus the APM weights must add up to 16")
    out["mix_weight"] = mix_weight

    lr = recipe.get("lr", [112, 112, 0])
    if not isinstance(lr, (list, tuple)) or len(lr) != 3:
        raise RecipeError("'lr' must be [start, end, shift]")
    lr_start = _int(lr[0], 1, 1024, "lr start")
    lr_end = _int(lr[1], 1, 1024, "lr end")
    if lr_end > lr_start:
        raise RecipeError("lr end must not exceed lr start")
    out["lr"] = [lr_start, lr_end, _int(lr[2], 0, 30, "lr shift")]
    out["lr2"] = _int(recipe.get("lr2", 8), 0, 1024, "lr2")
    out["winit"] = _int(recipe.get("winit", 9830), 0, 1 << 18, "winit")
    out["wordmode"] = _int(recipe.get("wordmode", 0), 0, 2, "wordmode")
    out["verify"] = _int(recipe.get("verify", 400), 32, 65535, "verify")

    st = recipe.get("states", {})
    _keys(st, {"cap", "lb_total", "seq_len"}, "states")
    cap = st.get("cap", list(tables.DEFAULT_STATE_PARAMS[0]))
    if not isinstance(cap, (list, tuple)) or not (1 <= len(cap) <= 16):
        raise RecipeError("states.cap must be a list of 1..16 integers")
    cap = [_int(c, 1, 255, "states.cap entry") for c in cap]
    lb_total = _int(st.get("lb_total", tables.DEFAULT_STATE_PARAMS[1]), 0, 32, "states.lb_total")
    seq_len = _int(st.get("seq_len", tables.DEFAULT_STATE_PARAMS[2]), 0, 4, "states.seq_len")
    try:
        tables.state_machine(tuple(cap), lb_total, seq_len)
    except ValueError as exc:
        raise RecipeError(str(exc)) from None
    out["states"] = {"cap": cap, "lb_total": lb_total, "seq_len": seq_len}

    if len(_distinct_features(out)) > MAX_DISTINCT_FEATURES:
        raise RecipeError(f"more than {MAX_DISTINCT_FEATURES} distinct context terms")
    return out


def _all_contexts(r: Dict[str, Any]) -> List[List[List[Any]]]:
    return [m["ctx"] for m in r["models"]] + [s["ctx"] for s in r["mixers"]] + [a["ctx"] for a in r["apms"]]


def _term_key(term: List[Any]) -> Tuple[int, int, int]:
    fid = FEATURES[term[0]][0]
    if term[0] == "above":
        return fid, (term[1] + 8) | ((term[2] - 1) << 8), term[3]
    a = term[1] if len(term) > 1 else 0
    b = term[2] if len(term) > 2 else 0
    return fid, a, b


def _distinct_features(r: Dict[str, Any]) -> Dict[Tuple[int, int, int], int]:
    """Every distinct context term of a recipe -> its slot in the feature table."""
    seen: Dict[Tuple[int, int, int], int] = {}
    for ctx in _all_contexts(r):
        for term in ctx:
            key = _term_key(term)
            if key not in seen:
                seen[key] = len(seen)
    return seen


# ---------------------------------------------------------------------------
# Compact binary form (stored in the header of files using a custom recipe)
# ---------------------------------------------------------------------------

def _put_varint(buf: bytearray, v: int) -> None:
    if v < 0:
        raise RecipeError("negative value in recipe")
    while v >= 0x80:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


def _get_varint(data: bytes, pos: int) -> Tuple[int, int]:
    v = 0
    shift = 0
    while True:
        if pos >= len(data) or shift > 28:
            raise RecipeError("truncated or malformed recipe")
        b = data[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            return v, pos
        shift += 7


def _put_ctx(buf: bytearray, ctx: List[List[Any]]) -> None:
    buf.append(len(ctx))
    for t in ctx:
        buf.append(FEATURES[t[0]][0])
        if t[0] == "above":
            _put_varint(buf, t[1] + 8)
            _put_varint(buf, t[2])
            _put_varint(buf, t[3])
        else:
            for a in t[1:]:
                _put_varint(buf, a)


def _get_ctx(data: bytes, pos: int) -> Tuple[List[List[Any]], int]:
    if pos >= len(data):
        raise RecipeError("truncated recipe")
    nt = data[pos]
    pos += 1
    ctx = []
    for _ in range(nt):
        if pos >= len(data):
            raise RecipeError("truncated recipe")
        fid = data[pos]
        pos += 1
        name = _FEATURE_BY_ID.get(fid)
        if name is None:
            raise RecipeError(f"unknown feature id {fid} in recipe")
        npar = FEATURES[name][1]
        args = []
        for _i in range(npar):
            a, pos = _get_varint(data, pos)
            args.append(a)
        if name == "above":
            args[0] -= 8
        ctx.append([name] + args)
    return ctx, pos


def to_bytes(recipe: Dict[str, Any]) -> bytes:
    """Serialise a recipe compactly (typically 60-150 bytes)."""
    r = validate(recipe)
    buf = bytearray([RECIPE_FORMAT])
    buf.append(len(r["models"]))
    for m in r["models"]:
        buf.append((1 if m["direct"] else 0))
        buf.append(m["bits"])
        _put_varint(buf, m["limit"])
        _put_ctx(buf, m["ctx"])
    buf.append(len(r["match"]))
    for m in r["match"]:
        buf.extend((m["minlen"], m["bits"], m["rate"]))
    buf.append(len(r["mixers"]))
    for s in r["mixers"]:
        buf.append(BIT_KINDS[s["bit"]])
        _put_varint(buf, s["size"])
        _put_ctx(buf, s["ctx"])
    buf.append(FINAL_KINDS[r["final"]])
    buf.append(len(r["apms"]))
    for a in r["apms"]:
        buf.append((1 if a["hashed"] else 0))
        _put_varint(buf, a["size"])
        buf.extend((a["rate"], a["weight"]))
        _put_ctx(buf, a["ctx"])
    buf.append(r["mix_weight"])
    for v in (r["lr"][0], r["lr"][1], r["lr"][2], r["lr2"], r["winit"], r["wordmode"], r["verify"]):
        _put_varint(buf, v)
    st = r["states"]
    buf.append(len(st["cap"]))
    buf.extend(st["cap"])
    buf.extend((st["lb_total"], st["seq_len"]))
    return bytes(buf)


def from_bytes(data: bytes) -> Dict[str, Any]:
    """Inverse of :func:`to_bytes`; validates everything it reads."""
    data = bytes(data)
    if not data or data[0] != RECIPE_FORMAT:
        raise RecipeError("unsupported recipe format")
    pos = 1
    r: Dict[str, Any] = {}

    def byte() -> int:
        nonlocal pos
        if pos >= len(data):
            raise RecipeError("truncated recipe")
        pos += 1
        return data[pos - 1]

    def flag() -> bool:
        v = byte()
        if v > 1:
            raise RecipeError("bad flag in recipe")
        return bool(v)

    models = []
    for _ in range(byte()):
        direct = flag()
        bits = byte()
        limit, pos = _get_varint(data, pos)
        ctx, pos = _get_ctx(data, pos)
        models.append({"ctx": ctx, "bits": bits, "limit": limit, "direct": direct})
    r["models"] = models
    match = []
    for _ in range(byte()):
        match.append({"minlen": byte(), "bits": byte(), "rate": byte()})
    r["match"] = match
    mixers = []
    for _ in range(byte()):
        bit = byte()
        size, pos = _get_varint(data, pos)
        ctx, pos = _get_ctx(data, pos)
        if bit not in _BIT_KIND_NAMES:
            raise RecipeError("bad mixer bit kind")
        mixers.append({"ctx": ctx, "size": size, "bit": _BIT_KIND_NAMES[bit]})
    r["mixers"] = mixers
    final = byte()
    if final not in _FINAL_NAMES:
        raise RecipeError("bad final selector")
    r["final"] = _FINAL_NAMES[final]
    apms = []
    for _ in range(byte()):
        hashed = flag()
        size, pos = _get_varint(data, pos)
        rate = byte()
        weight = byte()
        ctx, pos = _get_ctx(data, pos)
        apms.append({"ctx": ctx, "size": size, "rate": rate, "weight": weight, "hashed": hashed})
    r["apms"] = apms
    r["mix_weight"] = byte()
    vals = []
    for _ in range(7):
        v, pos = _get_varint(data, pos)
        vals.append(v)
    r["lr"] = vals[0:3]
    r["lr2"], r["winit"], r["wordmode"], r["verify"] = vals[3:7]
    ncap = byte()
    cap = [byte() for _ in range(ncap)]
    r["states"] = {"cap": cap, "lb_total": byte(), "seq_len": byte()}
    if pos != len(data):
        raise RecipeError("trailing bytes after recipe")
    out = validate(r)
    if to_bytes(out) != data:
        raise RecipeError("recipe is not in canonical form")
    return out


def to_json(recipe: Dict[str, Any], indent: int = 2) -> str:
    return json.dumps(validate(recipe), indent=indent)


def from_json(text: str) -> Dict[str, Any]:
    return validate(json.loads(text))


def _ctx_str(ctx: List[List[Any]]) -> str:
    if not ctx:
        return "-"
    def one(t: List[Any]) -> str:
        t = _norm_term(t, "ctx")
        args = list(t[1:])
        if t[0] == "byte" and args[1] == 255:
            args = args[:1]
        elif t[0] == "above":
            if args[2] == 255:
                args = args[:2]
                if args[1] == 1:
                    args = args[:1]
        return t[0] + ("(" + ",".join(str(a) for a in args) + ")" if args else "")

    return " ".join(one(t) for t in ctx)


def describe(recipe: Dict[str, Any]) -> str:
    """One line per component - handy for logs and for the evolution report."""
    r = validate(recipe)
    lines = []
    for i, m in enumerate(r["models"]):
        kind = "direct" if m["direct"] else f"hash 2^{m['bits']}"
        lines.append(f"model {i:2d}: {_ctx_str(m['ctx']):44s} [{kind}, limit {m['limit']}]")
    for i, m in enumerate(r["match"]):
        lines.append(f"match {i}: minlen {m['minlen']}, 2^{m['bits']} slots, rate {m['rate']}")
    for i, s in enumerate(r["mixers"]):
        lines.append(f"mixer {i}: weights chosen by {_ctx_str(s['ctx'])} x {s['bit']} ({s['size']} sets)")
    lines.append(f"final mixer selector: {r['final']}")
    for i, a in enumerate(r["apms"]):
        lines.append(f"apm {i}: {_ctx_str(a['ctx'])} ({'hashed ' if a['hashed'] else ''}{a['size']}), "
                     f"rate {a['rate']}, weight {a['weight']}/16")
    lines.append(f"mixer output weight {r['mix_weight']}/16; lr {r['lr']}, lr2 {r['lr2']}, winit {r['winit']}, "
                 f"wordmode {r['wordmode']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compilation: recipe + input size -> the arrays the kernel runs on
# ---------------------------------------------------------------------------

def _ceil_log2(n: int) -> int:
    return max(0, (max(1, n) - 1).bit_length())


def hash_bits_for(max_bits: int, n: int, shrink: int = 0) -> int:
    """log2 of the number of hash buckets actually used for an ``n``-byte input.

    Small inputs do not need (and should not pay for) large tables.  Encoder
    and decoder both derive the size from the recipe, the stored length and
    the stored ``shrink`` value (each step of ``shrink`` halves every table,
    trading a little compression for half the memory).
    """
    return max(MIN_HASH_BITS, min(int(max_bits), _ceil_log2(n) - SIZE_SLACK) - int(shrink))


def match_bits_for(max_bits: int, n: int, shrink: int = 0) -> int:
    return max(8, min(int(max_bits), _ceil_log2(n)) - int(shrink))


def _uses_ind(r: Dict[str, Any]) -> bool:
    return any(t[0] in ("ind1", "ind2") for ctx in _all_contexts(r) for t in ctx)


def memory_estimate(recipe: Dict[str, Any], n: int, shrink: int = 0, *, validated: bool = False) -> int:
    """Bytes of model state needed to code ``n`` bytes with ``recipe``."""
    r = recipe if validated else validate(recipe)
    total = 0
    for m in r["models"]:
        if m["direct"]:
            total += (1 << (8 * len(m["ctx"]))) * 256
        else:
            total += (1 << hash_bits_for(m["bits"], n, shrink)) * 16
    for m in r["match"]:
        total += (1 << match_bits_for(m["bits"], n, shrink)) * 4
    ninp = (len(r["models"]) + len(r["match"]) + 1 + 7) & ~7
    for s in r["mixers"]:
        total += s["size"] * _BIT_MULT[BIT_KINDS[s["bit"]]] * ninp * 4
    for a in r["apms"]:
        total += (a["size"] if a["hashed"] else a["size"] * 256) * 33 * 2
    if _uses_ind(r):
        total += K.IND_SIZE * 4
    return total


# Positions (in ``Compiled.args``) of the arrays that change while the kernel
# runs and that together are the complete model state:
#   ind, T, smt, MT, mm_p, mm_st, W, W2, A, fs
STATE_INDEX = (2, 3, 9, 16, 18, 19, 20, 27, 28, 48)


class Compiled:
    """A recipe instantiated for one input length: configuration + fresh model state."""

    __slots__ = ("P", "args", "memory")

    def __init__(self, P, args, memory):
        self.P = P
        self.args = args
        self.memory = memory

    def state(self) -> List[np.ndarray]:
        """The arrays that make up the learned state (see ``STATE_INDEX``)."""
        return [self.args[i] for i in STATE_INDEX]


def _aligned_zeros(size: int) -> np.ndarray:
    """A zeroed uint8 array whose start is 64-byte aligned (buckets then share cache lines)."""
    base = np.zeros(size + 64, np.uint8)
    shift = (-base.ctypes.data) % 64
    return base[shift:shift + size]


def _term_table(ctxs: List[List[List[Any]]], slots: Dict[Tuple[int, int, int], int]):
    nt = np.zeros(max(1, len(ctxs)), np.int64)
    raw = np.zeros(max(1, len(ctxs)), np.int64)
    terms = np.zeros((max(1, len(ctxs)), max([1] + [len(c) for c in ctxs])), np.int64)
    for i, ctx in enumerate(ctxs):
        nt[i] = len(ctx)
        raw[i] = 1 if len(ctx) == 1 and FEATURES[ctx[0][0]][3] else 0
        for t, term in enumerate(ctx):
            terms[i, t] = slots[_term_key(term)]
    return nt, raw, terms


def compile_recipe(recipe: Dict[str, Any], n: int, shrink: int = 0, *, validated: bool = False,
                   memory_limit: Optional[int] = DEFAULT_MEMORY_LIMIT) -> Compiled:
    """Build the kernel arguments (and zeroed model state) for an ``n``-byte input."""
    r = recipe if validated else validate(recipe)
    if not (0 <= int(shrink) <= MAX_SHRINK):
        raise RecipeError("shrink must be in 0..%d" % MAX_SHRINK)
    need = memory_estimate(r, n, shrink, validated=True)
    if memory_limit is not None and need > memory_limit:
        raise RecipeError(f"recipe needs about {need >> 20} MiB of model memory "
                          f"(limit {memory_limit >> 20} MiB)")

    sm = tables.state_machine(tuple(r["states"]["cap"]), r["states"]["lb_total"], r["states"]["seq_len"])

    # direct models first: the kernel indexes them differently
    models = [m for m in r["models"] if m["direct"]] + [m for m in r["models"] if not m["direct"]]
    mixers = r["mixers"]
    apms = r["apms"]
    slots = _distinct_features({"models": models, "mixers": mixers, "apms": apms})
    nf = len(slots)
    fdef = np.zeros((max(1, nf), 3), np.int64)
    for key, idx in slots.items():
        fdef[idx] = key
    fv = np.zeros(max(1, nf), np.int64)
    use_ind = _uses_ind(r)
    ind = np.zeros(K.IND_SIZE if use_ind else 1, np.int32)

    nd = sum(1 for m in models if m["direct"])
    nmod = len(models)
    m_mask = np.zeros(nmod, np.int64)
    m_off = np.zeros(nmod, np.int64)
    m_lim = np.array([m["limit"] for m in models], np.int64)
    off = 0
    for i, m in enumerate(models):
        m_off[i] = off
        if m["direct"]:
            bits = 8 * len(m["ctx"])
            off += (1 << bits) * 256
        else:
            bits = hash_bits_for(m["bits"], n, shrink)
            off += (1 << bits) * 16
        m_mask[i] = (1 << bits) - 1
    T = _aligned_zeros(off)
    m_nt, _unused, m_terms = _term_table([m["ctx"] for m in models], slots)
    smt = (np.tile(sm.init_p, nmod).astype(np.uint32) << np.uint32(10))

    nmm = len(r["match"])
    mm_cfg = np.zeros((max(1, nmm), 4), np.int64)
    off = 0
    for q, m in enumerate(r["match"]):
        bits = match_bits_for(m["bits"], n, shrink)
        mm_cfg[q] = (m["minlen"], bits, off, m["rate"])
        off += 1 << bits
    MT = np.zeros(max(1, off), np.int32)
    mm_p = np.zeros((max(1, nmm), 256), np.int32)
    for lq in range(32):
        mm_p[:, lq * 8:lq * 8 + 8] = (1 << 22) - ((1 << 22) * 2) // (2 * lq + 5)
    mm_st = np.zeros((max(1, nmm), 6), np.int64)

    nin = nmod + nmm + 1
    ninp = (nin + 7) & ~7           # weight sets are padded to a multiple of 8 inputs
    nk = len(mixers)
    s_nt, s_raw, s_terms = _term_table([s["ctx"] for s in mixers], slots)
    s_mask = np.array([s["size"] - 1 for s in mixers], np.int64)
    s_bk = np.array([BIT_KINDS[s["bit"]] for s in mixers], np.int64)
    s_off = np.zeros(nk, np.int64)
    off = 0
    for k, s in enumerate(mixers):
        s_off[k] = off
        off += s["size"] * _BIT_MULT[BIT_KINDS[s["bit"]]] * ninp
    W = np.full(off, r["winit"], np.int32)
    W2 = np.full(256 * nk, 65536 // nk, np.int32)

    na = len(apms)
    a_nt, a_raw, a_terms = _term_table([a["ctx"] for a in apms], slots)
    a_mask = np.zeros(max(1, na), np.int64)
    a_kind = np.zeros(max(1, na), np.int64)
    a_rate = np.zeros(max(1, na), np.int64)
    a_wt = np.zeros(max(1, na), np.int64)
    a_off = np.zeros(max(1, na), np.int64)
    sq = tables.squash()
    base = np.array([int(sq[min(4095, max(1, j * 128))]) for j in range(33)], np.uint16)
    off = 0
    for k, a in enumerate(apms):
        a_mask[k] = a["size"] - 1
        a_kind[k] = 1 if a["hashed"] else 0
        a_rate[k] = a["rate"]
        a_wt[k] = a["weight"]
        a_off[k] = off
        off += (a["size"] if a["hashed"] else a["size"] * 256) * 33
    A = np.tile(base, max(1, off // 33))          # (uint16 like ``base``: no second copy)

    P = np.zeros(K.P_SIZE, np.int64)
    P[K.P_ND] = nd
    P[K.P_NM] = nmod
    P[K.P_NMM] = nmm
    P[K.P_K] = nk
    P[K.P_NA] = na
    P[K.P_NIN] = nin
    P[K.P_LR_START], P[K.P_LR_END], P[K.P_LR_SHIFT] = r["lr"]
    P[K.P_LR2] = r["lr2"]
    P[K.P_FINAL_SEL] = FINAL_KINDS[r["final"]]
    P[K.P_W_MIX] = r["mix_weight"]
    P[K.P_VERIFY] = r["verify"]
    P[K.P_WORDMODE] = r["wordmode"]
    P[K.P_NF] = nf
    P[K.P_USE_IND] = 1 if use_ind else 0
    P[K.P_NINP] = ninp

    scratch = (np.zeros(nmod, np.int64), np.zeros(nmod, np.int64), np.zeros(nmod, np.int64),
               np.zeros(nmod, np.int64), np.zeros(ninp, np.int32), np.zeros(nk, np.int64), np.zeros(nk, np.int64),
               np.zeros(nk, np.int32), np.zeros(nk, np.int64),
               np.zeros(max(1, na), np.int64), np.zeros(max(1, na), np.int64),
               np.zeros(K.FS_SIZE, np.int64))
    args = (fdef, fv, ind,
            T, m_mask, m_off, m_nt, m_lim, m_terms, smt,
            np.ascontiguousarray(sm.nex.reshape(-1)), sm.prio, tables.stretch(), sq, tables.recip(),
            tables.byte_classes(),
            MT, mm_cfg, mm_p, mm_st,
            W, s_nt, s_raw, s_terms, s_mask, s_bk, s_off, W2,
            A, a_nt, a_raw, a_terms, a_mask, a_kind, a_rate, a_wt, a_off) + scratch
    return Compiled(P, args, need)


def clone(recipe: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(recipe)
