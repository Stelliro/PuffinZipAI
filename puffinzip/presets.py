"""Built-in recipes ("presets").

A compressed frame that uses a preset stores only its one-byte id, so the
definitions below are part of the file format:

    **Never change a preset that has been released - add a new id instead.**

``tests/test_format_stability.py`` pins a checksum of every preset so that an
accidental edit is caught immediately.

The presets differ in *which contexts they look at*:

``tiny``       few models, few weights: learns fast, for inputs of a few KB
``fast``       a small general model, roughly twice the speed of the others
``text``       word-aware contexts for natural language, source code, markup
``binary``     sparse and positional contexts for executables and binary records
``universal``  a mixture of both worlds; the safe default for unknown data
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import recipe as _recipe


def _order(k: int) -> List[List[Any]]:
    return [["byte", j] for j in range(1, k + 1)]


def _m(ctx, bits=22, limit=255, direct=False) -> Dict[str, Any]:
    return {"ctx": ctx, "bits": bits, "limit": limit, "direct": direct}


def _tiny() -> Dict[str, Any]:
    return {
        "name": "tiny",
        "description": "Small inputs: few models and few weights so learning converges quickly.",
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
        "name": "fast",
        "description": "Six models and two mixers: the quickest preset.",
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


_STD_MIXERS = [{"ctx": [], "size": 1, "bit": "c0"},
               {"ctx": [["byte", 1]], "size": 256, "bit": "none"},
               {"ctx": [], "size": 1, "bit": "match_bitpos"},
               {"ctx": [["byte", 2]], "size": 256, "bit": "none"}]

_STD_APMS = [{"ctx": [], "size": 1, "rate": 6, "weight": 4},
             {"ctx": [["byte", 1]], "size": 256, "rate": 6, "weight": 10}]


def _universal() -> Dict[str, Any]:
    return {
        "name": "universal",
        "description": "Thirteen models covering text, tables and binary structure.",
        "models": [
            _m([], direct=True),
            _m(_order(1), direct=True),
            _m(_order(2)),
            _m(_order(3)),
            _m(_order(4)),
            _m(_order(6)),
            _m([["word"], ["byte", 1]]),
            _m([["byte", 2]], 18),
            _m([["byte", 3]], 18),
            _m([["byte", 1], ["byte", 3]]),
            _m([["byte", 2], ["byte", 3]]),
            _m([["word"], ["pword"]]),
            _m([["col"], ["above", 0], ["byte", 1]]),
        ],
        "match": [{"minlen": 6, "bits": 22, "rate": 6}],
        "mixers": [dict(m) for m in _STD_MIXERS],
        "final": "none",
        "apms": [dict(a) for a in _STD_APMS],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830,
    }


def _text() -> Dict[str, Any]:
    return {
        "name": "text",
        "description": "Natural language, source code and markup: long orders and word contexts.",
        "models": [
            _m([], direct=True),
            _m(_order(1), direct=True),
            _m(_order(2)),
            _m(_order(3)),
            _m(_order(4)),
            _m(_order(5)),
            _m(_order(6)),
            _m(_order(8)),
            _m([["word"], ["byte", 1]]),
            _m([["word"], ["pword"]]),
            _m([["word"], ["pword"], ["pword2"]]),
            _m([["col"], ["above", 0], ["byte", 1]]),
            _m([["byte", 1], ["byte", 3]]),
        ],
        "match": [{"minlen": 7, "bits": 22, "rate": 6}],
        "mixers": [dict(m) for m in _STD_MIXERS],
        "final": "none",
        "apms": [dict(a) for a in _STD_APMS],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830, "wordmode": 0,
    }


def _binary() -> Dict[str, Any]:
    return {
        "name": "binary",
        "description": "Executables and binary records: sparse and positional contexts.",
        "models": [
            _m([], direct=True),
            _m(_order(1), direct=True),
            _m(_order(2)),
            _m(_order(3)),
            _m(_order(4)),
            _m(_order(6)),
            _m([["byte", 2]], 18),
            _m([["byte", 3]], 18),
            _m([["byte", 4]], 18),
            _m([["byte", 1], ["byte", 3]]),
            _m([["byte", 2], ["byte", 3]]),
            _m([["byte", 1], ["byte", 4]]),
            _m([["byte", 2], ["byte", 4]]),
            _m([["byte", 4], ["byte", 8]]),
            _m([["byte", 1], ["posmod", 4]]),
            _m([["byte", 1], ["byte", 2], ["posmod", 4]]),
        ],
        "match": [{"minlen": 5, "bits": 22, "rate": 6}],
        "mixers": [dict(m) for m in _STD_MIXERS],
        "final": "none",
        "apms": [dict(a) for a in _STD_APMS],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830,
    }


# id -> validated recipe.  Ids are permanent.
_BUILDERS = {
    1: _tiny,
    2: _fast,
    3: _text,
    4: _binary,
    5: _universal,
}

PRESETS: Dict[int, Dict[str, Any]] = {i: _recipe.validate(b()) for i, b in _BUILDERS.items()}
PRESET_IDS: Dict[str, int] = {r["name"]: i for i, r in PRESETS.items()}
PRESET_NAMES: Dict[int, str] = {i: r["name"] for i, r in PRESETS.items()}


def get(name_or_id) -> Dict[str, Any]:
    """Return the (validated) recipe of a preset given its name or numeric id."""
    if isinstance(name_or_id, str):
        if name_or_id not in PRESET_IDS:
            raise KeyError(f"unknown preset {name_or_id!r}; available: {sorted(PRESET_IDS)}")
        return PRESETS[PRESET_IDS[name_or_id]]
    if name_or_id not in PRESETS:
        raise KeyError(f"unknown preset id {name_or_id!r}")
    return PRESETS[name_or_id]
