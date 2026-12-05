"""Built-in recipes ("presets").

A compressed frame that uses a preset stores only its one-byte id, so the
definitions below are part of the file format:

    **Never change a preset that has been released - add a new id instead.**

``tests/test_pz_stability.py`` pins a checksum of every preset so that an
accidental edit is caught immediately.

The presets
-----------
Four presets were produced by the evolution search (:mod:`puffinzip.evolve`)
from hand-written starting points; ``docs/RESULTS.md`` describes how, and how
they were checked on files the search never saw.  They form two families:

``text-code``     source code, markup, configuration and other structured
                  text; the best single text model at every size
``text-prose``    natural-language text: books, articles, notes

``binary-large``  executables, images, tables of records
``binary-small``  small binary files (up to about 100 KiB)

Which members of a family are tried on an input, and in which order, is
decided by :func:`candidates`.  The names ``text`` and ``binary`` are
accepted wherever a preset name is expected and stand for "the suitable
members of that family".

Hashed tables may use up to 2^22 buckets in all four; how many they really
get depends on the size of the input and on the memory budget
(:func:`puffinzip.recipe.hash_bits_for`).

Two small hand-written presets are kept for special purposes and are never
chosen automatically, unless nothing else fits into the memory budget:

``fast``   six models: roughly twice the speed, a few percent larger output
``tiny``   needs only a few MiB of memory
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import recipe as _recipe

#: binary inputs up to this many bytes try ``binary-small`` first ...
SMALL_BINARY_LIMIT = 96 << 10
#: ... and above this many bytes do not try it at all (see :func:`candidates`).
#: On held-out 1 MiB pieces it was never the best model, yet a trial on a
#: sample picked it five times out of thirteen.
TIER_LIMIT = 256 << 10


def _order(k: int) -> List[List[Any]]:
    return [["byte", j] for j in range(1, k + 1)]


def _m(ctx, bits=22, limit=255, direct=False) -> Dict[str, Any]:
    return {"ctx": ctx, "bits": bits, "limit": limit, "direct": direct}


def _tiny() -> Dict[str, Any]:
    return {
        "models": [
            _m([], direct=True),
            _m(_order(1), direct=True),
            _m(_order(2), 16),
            _m(_order(3), 16),
            _m(_order(4), 16),
            _m([["word"], ["byte", 1]], 16),
        ],
        "match": [{"minlen": 5, "bits": 16, "rate": 5}],
        "mixers": [{"ctx": [], "size": 1, "bit": "bitpos"},
                   {"ctx": [], "size": 1, "bit": "match"}],
        "final": "none",
        "apms": [{"ctx": [], "size": 1, "rate": 5, "weight": 8}],
        "mix_weight": 8,
        "lr": [160, 96, 3], "lr2": 16, "winit": 14000,
    }


def _fast() -> Dict[str, Any]:
    return {
        "models": [
            _m(_order(1), direct=True),
            _m(_order(2)),
            _m(_order(3)),
            _m(_order(4)),
            _m(_order(6)),
            _m([["word"], ["byte", 1]]),
        ],
        "match": [{"minlen": 6, "bits": 22, "rate": 6}],
        "mixers": [{"ctx": [], "size": 1, "bit": "c0"},
                   {"ctx": [], "size": 1, "bit": "match_bitpos"}],
        "final": "none",
        "apms": [{"ctx": [], "size": 1, "rate": 6, "weight": 4},
                 {"ctx": [["byte", 1]], "size": 256, "rate": 6, "weight": 10}],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830,
    }


# BEGIN EVOLVED RECIPES (generated - do not edit by hand)
_EVOLVED: Dict[str, Dict[str, Any]] = {
    "text-code":
    {
        "models": [
            _m([], 22, 511, True),
            _m(_order(2), 22, 511),
            _m(_order(4), 22, 511),
            _m([["line", 4], ["class", 2], ["ind1"]], 22, 127),
            _m([["byte", 1], ["ebyte"], ["field", 1]], 22, 255),
            _m([["pword"], ["class", 1]], 22, 60),
            _m([["line", 8], ["word"]], 22, 1023),
            _m([["above", 0], ["above", 1], ["mlen"]], 22, 127),
            _m([["word"]], 22, 1023),
            _m(_order(8), 22, 1023),
            _m([["byte", 2], ["pword"], ["col"]], 22, 1023),
            _m([["byte", 2], ["byte", 4]], 22, 127),
            _m([["ind2"], ["byte", 1], ["class", 1]], 22, 255),
        ],
        "match": [{"minlen": 3, "bits": 22, "rate": 6}, {"minlen": 12, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "match"},
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "c0"},
            {"ctx": [["byte", 1], ["class", 2]], "size": 512, "bit": "order_bitpos"},
            {"ctx": [["ebyte"]], "size": 512, "bit": "match_bitpos"},
        ],
        "final": "order",
        "apms": [
            {"ctx": [], "size": 1, "rate": 6, "weight": 5, "hashed": False},
            {"ctx": _order(1), "size": 256, "rate": 7, "weight": 7, "hashed": False},
            {"ctx": _order(2), "size": 65536, "rate": 5, "weight": 4, "hashed": True},
        ],
        "mix_weight": 0,
        "lr": [387, 270, 7], "lr2": 18, "winit": 7372, "wordmode": 2, "verify": 64,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "text-prose":
    {
        "models": [
            _m([], 22, 127, True),
            _m(_order(2), 22, 511),
            _m(_order(4), 22, 60),
            _m([["class", 1], ["class", 2], ["ind1"]], 22, 127),
            _m([["byte", 1], ["ebyte"], ["field", 1]], 22, 255),
            _m([["word"], ["pword"], ["class", 1]], 22, 60),
            _m(_order(3), 22, 1023),
            _m([["byte", 2], ["byte", 3], ["above", 0]], 22, 1023),
            _m([["col"]], 22, 127),
            _m([["word"]], 22, 1023),
            _m(_order(7), 22, 127),
            _m([], 22, 511, True),
        ],
        "match": [{"minlen": 5, "bits": 22, "rate": 5}],
        "mixers": [
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "match"},
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "c0"},
            {"ctx": [["byte", 1], ["class", 2]], "size": 512, "bit": "order_bitpos"},
        ],
        "final": "order",
        "apms": [
            {"ctx": _order(2), "size": 65536, "rate": 7, "weight": 14, "hashed": True},
        ],
        "mix_weight": 2,
        "lr": [242, 169, 7], "lr2": 18, "winit": 9830, "wordmode": 2, "verify": 20000,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "binary-small":
    {
        "models": [
            _m([], 22, 1023, True),
            _m(_order(1), 22, 255, True),
            _m(_order(2), 22, 255),
            _m([["byte", 2], ["byte", 4], ["class", 1]], 22, 1023),
            _m([["byte", 2], ["byte", 4, 192]], 22, 255),
            _m([["byte", 3]], 22, 511),
            _m([["byte", 4], ["byte", 8]], 22, 60),
            _m([["byte", 1], ["byte", 6], ["class", 1]], 22, 1023),
            _m([["above", 0]], 22, 255),
            _m([["above", 0, 1, 240], ["byte", 1, 224]], 22, 255),
            _m([["above", 0], ["above", 0, 2]], 22, 255),
            _m([["byte", 1, 240], ["byte", 2, 224]], 22, 1023),
            _m([["byte", 1, 192], ["col"], ["byte", 3, 128]], 22, 127),
            _m([["ebyte"], ["byte", 1]], 22, 1023),
        ],
        "match": [{"minlen": 3, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [["byte", 2]], "size": 256, "bit": "bitpos"},
            {"ctx": [], "size": 1, "bit": "match_bitpos"},
            {"ctx": [["class", 1], ["class", 2]], "size": 1024, "bit": "none"},
            {"ctx": [["col"]], "size": 256, "bit": "order"},
        ],
        "final": "none",
        "apms": [
            {"ctx": [], "size": 1, "rate": 5, "weight": 4, "hashed": False},
            {"ctx": _order(1), "size": 256, "rate": 6, "weight": 10, "hashed": False},
        ],
        "mix_weight": 2,
        "lr": [215, 215, 0], "lr2": 24, "winit": 7372, "wordmode": 0, "verify": 2000,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "binary-large":
    {
        "models": [
            _m([], 22, 1023, True),
            _m(_order(1), 22, 255, True),
            _m(_order(2), 22, 255),
            _m([["byte", 2, 15], ["byte", 4], ["class", 1]], 22, 1023),
            _m([["byte", 2], ["byte", 4, 192], ["ind1"]], 22, 255),
            _m([["byte", 3], ["byte", 4, 192]], 22, 60),
            _m([["byte", 4], ["byte", 8]], 22, 60),
            _m([["col"], ["line", 2]], 22, 1023),
            _m([["above", 0, 1, 240], ["byte", 1, 224]], 22, 255),
            _m([["above", 0], ["above", 0, 2]], 22, 255),
            _m([["byte", 1, 240], ["byte", 2, 224]], 22, 1023),
            _m([["ebyte"], ["byte", 1], ["mlen"]], 22, 1023),
            _m(_order(8), 22, 255),
            _m([["col"], ["above", 0], ["byte", 1]], 22, 255),
        ],
        "match": [{"minlen": 3, "bits": 22, "rate": 6}, {"minlen": 16, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [["byte", 2]], "size": 256, "bit": "bitpos"},
            {"ctx": [], "size": 1, "bit": "match_bitpos"},
            {"ctx": [["byte", 3]], "size": 256, "bit": "none"},
            {"ctx": [["col"]], "size": 256, "bit": "order"},
        ],
        "final": "bitpos",
        "apms": [
            {"ctx": _order(1), "size": 256, "rate": 6, "weight": 9, "hashed": False},
            {"ctx": [["mlen"]], "size": 32, "rate": 7, "weight": 3, "hashed": False},
        ],
        "mix_weight": 4,
        "lr": [129, 129, 0], "lr2": 24, "winit": 7372, "wordmode": 0, "verify": 2000,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
}
# END EVOLVED RECIPES

_DESCRIPTIONS = {
    "tiny": "Six small models; needs only a few MiB of memory.",
    "fast": "Six models and two mixers: the quickest preset, a few percent larger output.",
    "text-code": "Source code, markup, structured text; the all-round text model (evolved).",
    "text-prose": "Natural-language text: books, articles, notes (evolved).",
    "binary-small": "Small binary files (evolved).",
    "binary-large": "Executables, images, tables of records (evolved).",
}

# id -> name.  Ids are permanent.
_NAMES = {1: "tiny", 2: "fast", 3: "text-code", 4: "text-prose", 5: "binary-small", 6: "binary-large"}


def _build(name: str) -> Dict[str, Any]:
    raw = {"tiny": _tiny, "fast": _fast}[name]() if name in ("tiny", "fast") else dict(_EVOLVED[name])
    raw["name"] = name
    raw["description"] = _DESCRIPTIONS[name]
    return _recipe.validate(raw)


PRESETS: Dict[int, Dict[str, Any]] = {i: _build(name) for i, name in _NAMES.items()}
PRESET_IDS: Dict[str, int] = {name: i for i, name in _NAMES.items()}
PRESET_NAMES: Dict[int, str] = dict(_NAMES)

#: family name -> all of its members
FAMILIES: Dict[str, Tuple[str, ...]] = {"text": ("text-code", "text-prose"),
                                        "binary": ("binary-large", "binary-small")}

#: every name accepted where a preset is expected
ALL_NAMES: List[str] = sorted(PRESET_IDS) + sorted(FAMILIES)


def candidates(family: str, n: Optional[int] = None) -> List[str]:
    """The members of ``family`` worth trying on an ``n``-byte input, the most likely winner first.

    The lists come from measurements on held-out files (``docs/RESULTS.md``):
    with these candidates the result is within about 0.1 % of trying every
    recipe that was considered.  Without ``n`` the answer is the one for
    large inputs.
    """
    if family == "text":
        return ["text-code", "text-prose"]
    if family == "binary":
        if n is not None and n <= SMALL_BINARY_LIMIT:
            return ["binary-small", "binary-large"]
        if n is not None and n <= TIER_LIMIT:
            return ["binary-large", "binary-small"]
        return ["binary-large"]
    raise KeyError(f"unknown preset family {family!r}; available: {sorted(FAMILIES)}")


def resolve(name: str, n: Optional[int] = None) -> int:
    """Preset id for a preset name; a family name gives its first candidate for an ``n``-byte input."""
    if name in FAMILIES:
        name = candidates(name, n)[0]
    if name not in PRESET_IDS:
        raise KeyError(f"unknown preset {name!r}; available: {ALL_NAMES}")
    return PRESET_IDS[name]


def get(name_or_id, n: Optional[int] = None) -> Dict[str, Any]:
    """The (validated) recipe of a preset, given its name or numeric id.

    A family name (``"text"``, ``"binary"``) returns its first candidate for
    an input of ``n`` bytes (for a large input when ``n`` is not given).
    """
    if isinstance(name_or_id, str):
        return PRESETS[resolve(name_or_id, n)]
    if isinstance(name_or_id, bool) or name_or_id not in PRESETS:
        raise KeyError(f"unknown preset id {name_or_id!r}")
    return PRESETS[name_or_id]
