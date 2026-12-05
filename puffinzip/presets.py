"""Built-in recipes ("presets").

A compressed frame that uses a preset stores only its one-byte id, so the
definitions below are part of the file format:

    **Never change a preset that has been released - add a new id instead.**

``tests/test_pz_stability.py`` pins a checksum of every preset so that an
accidental edit is caught immediately.

Families and sizes
------------------
The two main families differ in *which contexts they look at*:

``text``     word-aware contexts for natural language, source code, markup
``binary``   sparse, positional and two-dimensional contexts for executables,
             tables of records and images

What works best also depends on how much data there is.  A model for a
20 KB file should learn quickly from little evidence; a model for 20 MB can
afford long contexts that only pay off after megabytes.  Each family
therefore has two members:

``text-s``, ``binary-s``   tuned on inputs up to about 1 MiB
``text-l``, ``binary-l``   tuned on larger inputs

The names ``text`` and ``binary`` are accepted wherever a preset name is
expected and stand for the member that fits the input size.

All four were produced by the evolution search (:mod:`puffinzip.evolve`),
starting from hand-written recipes; ``docs/RESULTS.md`` describes how.

Two small hand-written presets are kept for special purposes and are never
chosen automatically:

``fast``   six models: roughly twice the speed, a few percent larger output
``tiny``   needs only about 4 MiB of memory
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import recipe as _recipe

#: inputs up to this many bytes use the ``-s`` member of a family
TIER_LIMIT = 1 << 20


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
    "text-l":
    {
        "models": [
            _m([], 22, 255, True),
            _m([["byte", 1, 255]], 22, 255, True),
            _m([["byte", 1, 255], ["byte", 2, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255], ["byte", 5, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255], ["byte", 5, 255], ["byte", 6, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255], ["byte", 5, 255], ["byte", 6, 255], ["byte", 7, 255], ["byte", 8, 255]], 22, 255),
            _m([["word"], ["byte", 1, 255]], 22, 255),
            _m([["word"], ["pword"]], 22, 255),
            _m([["word"], ["pword"], ["pword2"]], 22, 255),
            _m([["col"], ["above", 0, 1, 255], ["byte", 1, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 3, 255]], 22, 255),
        ],
        "match": [{"minlen": 7, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [], "size": 1, "bit": "c0"},
            {"ctx": [["byte", 1, 255]], "size": 256, "bit": "none"},
            {"ctx": [], "size": 1, "bit": "match_bitpos"},
            {"ctx": [["byte", 2, 255]], "size": 256, "bit": "none"},
        ],
        "final": "none",
        "apms": [
            {"ctx": [], "size": 1, "rate": 6, "weight": 4, "hashed": False},
            {"ctx": [["byte", 1, 255]], "size": 256, "rate": 6, "weight": 10, "hashed": False},
        ],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830, "wordmode": 0, "verify": 400,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "binary-l":
    {
        "models": [
            _m([], 22, 255, True),
            _m([["byte", 1, 255]], 22, 255, True),
            _m([["byte", 1, 255], ["byte", 2, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255], ["byte", 5, 255], ["byte", 6, 255]], 22, 255),
            _m([["byte", 2, 255]], 18, 255),
            _m([["byte", 3, 255]], 18, 255),
            _m([["byte", 1, 255], ["byte", 3, 255]], 22, 255),
            _m([["byte", 2, 255], ["byte", 3, 255]], 22, 255),
            _m([["byte", 4, 255], ["byte", 8, 255]], 22, 255),
            _m([["byte", 1, 255], ["posmod", 4]], 22, 255),
            _m([["above", 0, 1, 255]], 22, 255),
            _m([["above", 0, 1, 255], ["byte", 1, 255]], 22, 255),
            _m([["col"], ["above", 0, 1, 255]], 22, 255),
            _m([["above", 0, 1, 255], ["above", 0, 2, 255]], 22, 255),
        ],
        "match": [{"minlen": 5, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [], "size": 1, "bit": "c0"},
            {"ctx": [["byte", 1, 255]], "size": 256, "bit": "none"},
            {"ctx": [], "size": 1, "bit": "match_bitpos"},
            {"ctx": [["byte", 2, 255]], "size": 256, "bit": "none"},
        ],
        "final": "none",
        "apms": [
            {"ctx": [], "size": 1, "rate": 6, "weight": 4, "hashed": False},
            {"ctx": [["byte", 1, 255]], "size": 256, "rate": 6, "weight": 10, "hashed": False},
        ],
        "mix_weight": 2,
        "lr": [112, 112, 0], "lr2": 8, "winit": 9830, "wordmode": 0, "verify": 400,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "text-s":
    {
        "models": [
            _m([], 22, 127, True),
            _m([["byte", 1, 255], ["byte", 2, 255]], 22, 511),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255], ["byte", 4, 255]], 22, 60),
            _m([["class", 1], ["class", 2], ["ind1"]], 22, 127),
            _m([["byte", 1, 255], ["ebyte"], ["field", 1]], 18, 255),
            _m([["word"], ["pword"], ["class", 1]], 18, 60),
            _m([["col"], ["above", 0, 1, 255], ["byte", 1, 255]], 22, 255),
            _m([["byte", 1, 255], ["byte", 2, 255], ["byte", 3, 255]], 22, 1023),
            _m([["col"]], 22, 127),
            _m([["word"]], 22, 1023),
        ],
        "match": [{"minlen": 5, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "match"},
            {"ctx": [["class", 1], ["class", 2]], "size": 256, "bit": "c0"},
        ],
        "final": "order",
        "apms": [
            {"ctx": [], "size": 1, "rate": 6, "weight": 5, "hashed": False},
            {"ctx": [["byte", 1, 255]], "size": 256, "rate": 6, "weight": 10, "hashed": False},
        ],
        "mix_weight": 1,
        "lr": [242, 169, 7], "lr2": 18, "winit": 9830, "wordmode": 0, "verify": 20000,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
    "binary-s":
    {
        "models": [
            _m([], 22, 1023, True),
            _m([["byte", 1, 255]], 22, 255, True),
            _m([["byte", 1, 255], ["byte", 2, 255]], 18, 255),
            _m([["byte", 2, 255], ["byte", 4, 255], ["class", 1]], 18, 1023),
            _m([["byte", 2, 255], ["byte", 4, 192]], 18, 255),
            _m([["byte", 3, 255]], 20, 511),
            _m([["byte", 4, 255], ["byte", 8, 255]], 22, 60),
            _m([["byte", 1, 255], ["byte", 6, 255], ["class", 1]], 22, 1023),
            _m([["above", 0, 1, 255]], 22, 255),
            _m([["above", 0, 1, 240], ["byte", 1, 224]], 22, 255),
            _m([["above", 0, 1, 255], ["above", 0, 2, 255]], 22, 255),
            _m([["byte", 1, 240], ["byte", 2, 224]], 22, 1023),
            _m([["byte", 2, 192], ["col"], ["byte", 3, 128]], 22, 127),
            _m([["ebyte"], ["byte", 1, 255]], 22, 1023),
        ],
        "match": [{"minlen": 3, "bits": 22, "rate": 6}],
        "mixers": [
            {"ctx": [["byte", 2, 255]], "size": 256, "bit": "bitpos"},
            {"ctx": [["byte", 1, 255]], "size": 256, "bit": "none"},
            {"ctx": [], "size": 1, "bit": "match_bitpos"},
            {"ctx": [["class", 1], ["class", 2]], "size": 1024, "bit": "none"},
            {"ctx": [["col"]], "size": 256, "bit": "order"},
        ],
        "final": "none",
        "apms": [
            {"ctx": [], "size": 1, "rate": 5, "weight": 4, "hashed": False},
            {"ctx": [["byte", 1, 255]], "size": 256, "rate": 6, "weight": 10, "hashed": False},
        ],
        "mix_weight": 2,
        "lr": [215, 215, 0], "lr2": 24, "winit": 7372, "wordmode": 0, "verify": 400,
        "states": {"cap": [50, 30, 18, 12, 9, 7, 6], "lb_total": 8, "seq_len": 3},
    },
}
# END EVOLVED RECIPES

_DESCRIPTIONS = {
    "tiny": "Six small models; needs only about 4 MiB of memory.",
    "fast": "Six models and two mixers: the quickest preset, a few percent larger output.",
    "text-l": "Text and source code, large inputs (evolved).",
    "binary-l": "Executables, records and images, large inputs (evolved).",
    "text-s": "Text and source code, inputs up to about 1 MiB (evolved).",
    "binary-s": "Executables, records and images, inputs up to about 1 MiB (evolved).",
}

# id -> name.  Ids are permanent.
_NAMES = {1: "tiny", 2: "fast", 3: "text-l", 4: "binary-l", 5: "text-s", 6: "binary-s"}


def _build(name: str) -> Dict[str, Any]:
    raw = {"tiny": _tiny, "fast": _fast}[name]() if name in ("tiny", "fast") else dict(_EVOLVED[name])
    raw["name"] = name
    raw["description"] = _DESCRIPTIONS[name]
    return _recipe.validate(raw)


PRESETS: Dict[int, Dict[str, Any]] = {i: _build(name) for i, name in _NAMES.items()}
PRESET_IDS: Dict[str, int] = {name: i for i, name in _NAMES.items()}
PRESET_NAMES: Dict[int, str] = dict(_NAMES)

#: family name -> (member for small inputs, member for large inputs)
FAMILIES: Dict[str, Tuple[str, str]] = {"text": ("text-s", "text-l"), "binary": ("binary-s", "binary-l")}

#: every name accepted where a preset is expected
ALL_NAMES: List[str] = sorted(PRESET_IDS) + sorted(FAMILIES)


def resolve(name: str, n: Optional[int] = None) -> int:
    """Preset id for a preset or family name; a family picks its member by the input size ``n``."""
    if name in FAMILIES:
        small, large = FAMILIES[name]
        name = small if (n is not None and n <= TIER_LIMIT) else large
    if name not in PRESET_IDS:
        raise KeyError(f"unknown preset {name!r}; available: {ALL_NAMES}")
    return PRESET_IDS[name]


def get(name_or_id, n: Optional[int] = None) -> Dict[str, Any]:
    """The (validated) recipe of a preset, given its name or numeric id.

    A family name (``"text"``, ``"binary"``) returns the member for an input
    of ``n`` bytes, or the large-input member when ``n`` is not given.
    """
    if isinstance(name_or_id, str):
        return PRESETS[resolve(name_or_id, n)]
    if isinstance(name_or_id, bool) or name_or_id not in PRESETS:
        raise KeyError(f"unknown preset id {name_or_id!r}")
    return PRESETS[name_or_id]
