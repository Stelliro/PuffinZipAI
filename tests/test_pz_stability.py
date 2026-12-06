"""Format stability: a file written by one version must be readable by every later one.

The decoder rebuilds the model from three things that are *not* stored in a
compressed file: the fixed tables, the built-in presets and the primer text.
If any of them changes by a single bit, old files decode to garbage (and are
then rejected by their checksum).  This module pins all three, and keeps a set
of small reference files ("golden files") that must decode to known contents
forever.

The pinned values live in ``pz_golden.py``.  They were written by

    python tests/test_pz_stability.py --regenerate

which must only be run when the format is changed *on purpose* (new format
version, new preset id, new primer id).  Never run it to make a failing test
pass: a failure here means that existing ``.pz`` files have become unreadable.
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np
import pytest

import puffinzip
from puffinzip import presets, primer, recipe, tables

try:
    import pz_golden as G
except ImportError:                                            # only while regenerating for the first time
    G = None


# ---------------------------------------------------------------------------
# deterministic inputs (no use of the 'random' module: its algorithms are not
# guaranteed to stay the same between Python versions)
# ---------------------------------------------------------------------------

def _lcg(seed: int):
    x = seed & 0x7FFFFFFF
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield x >> 16


_WORDS = ("the of and to a in is that it was for on are as with his they at be this from have or by one had "
          "not but what all were when we there can an your which their said if do will each about how up out "
          "them then she many some so these would other into has more her two like him see time could no make "
          "than first been its who now people my made over did down only way find use may water long little "
          "very after words called just where most know").split()


def prose(n: int, seed: int) -> bytes:
    g = _lcg(seed)
    out, line = [], 0
    while sum(len(w) + 1 for w in out) < n + 16:
        w = _WORDS[next(g) % len(_WORDS)]
        r = next(g) % 23
        if r == 0:
            w = w.capitalize()
        elif r == 1:
            w += ","
        elif r == 2:
            w += ".\n" if line % 3 == 2 else "."
            line += 1
        out.append(w)
    return " ".join(out).encode("ascii")[:n]


def table(n: int, reclen: int, seed: int) -> bytes:
    g = _lcg(seed)
    out = bytearray()
    row = 0
    level = 100
    while len(out) < n:
        level = (level + next(g) % 5 - 2) & 0xFFFF
        rec = bytearray(reclen)
        rec[0:4] = row.to_bytes(4, "little")
        rec[4:6] = level.to_bytes(2, "little")
        rec[6] = next(g) % 3
        for i in range(7, reclen):
            rec[i] = (i * 17 + (row >> 3)) & 255
        out += rec
        row += 1
    return bytes(out[:n])


def calls(n: int, seed: int) -> bytes:
    """Something like machine code: short instructions with many relative CALLs to few targets."""
    g = _lcg(seed)
    targets = [0x1000 + 64 * (next(g) % 40) for _ in range(12)]
    out = bytearray()
    while len(out) < n:
        k = next(g) % 6
        if k < 2:
            rel = (targets[next(g) % len(targets)] - (len(out) + 5)) & 0xFFFFFFFF
            out += b"\xe8" + rel.to_bytes(4, "little")
        elif k == 2:
            out += bytes([0x48, 0x89, 0xC0 + next(g) % 8])
        elif k == 3:
            out += bytes([0x48, 0x8B, 0x45, (next(g) % 16) * 8])
        elif k == 4:
            out += bytes([0x55, 0x48, 0x89, 0xE5])
        else:
            out += bytes([0x83, 0xC0 + next(g) % 4, next(g) % 32])
    return bytes(out[:n])


def noise(n: int, seed: int) -> bytes:
    g = _lcg(seed)
    return bytes(next(g) & 255 for _ in range(n))


_CUSTOM = {
    "models": [{"ctx": [], "direct": True},
               {"ctx": [["byte", 1]], "direct": True},
               {"ctx": [["byte", 1], ["byte", 2]], "bits": 16},
               {"ctx": [["word"], ["byte", 1]], "bits": 16, "limit": 127},
               {"ctx": [["col"], ["above", 0]], "bits": 14}],
    "match": [{"minlen": 4, "bits": 14, "rate": 5}],
    "mixers": [{"ctx": [], "bit": "c0"}, {"ctx": [["byte", 1]], "bit": "none"}],
    "final": "c0",
    "apms": [{"ctx": [["byte", 1]], "weight": 4}],
    "mix_weight": 12,
}

def _options(opts: dict) -> dict:
    """The options a golden file is written with.

    The first golden files were made when the size-scaled check ("auto": 1 or 2
    bytes for small inputs) was the default.  They keep that setting, so that
    their bytes never change; "default" and "default-tiny" pin today's default.
    """
    return dict({"checksum": "auto"}, **opts)


# name -> (function building the input, compress() options, expected info() of the first frame)
CASES = {
    "empty": (lambda: b"", {}, {"method": "stored", "original_size": 0}),
    "fill": (lambda: b"\x00" * 1000, {}, {"method": "fill"}),
    "stored": (lambda: noise(64, 1), {}, {"method": "stored"}),
    "tiny": (lambda: prose(900, 2), {"preset": "tiny", "primer": False}, {"preset": "tiny", "primer": False}),
    "fast": (lambda: prose(900, 3), {"preset": "fast", "primer": False}, {"preset": "fast"}),
    "text-prose": (lambda: prose(1200, 4), {"preset": "text-prose", "primer": False}, {"preset": "text-prose"}),
    "text-code": (lambda: prose(600, 21) + table(600, 8, 22), {"preset": "text-code", "primer": False, "records": 0},
                  {"preset": "text-code"}),
    "binary-large": (lambda: table(1200, 20, 5) + noise(40, 6), {"preset": "binary-large", "primer": False, "records": 0},
                 {"preset": "binary-large", "record_length": 0}),
    "binary-small": (lambda: calls(1500, 8), {"preset": "binary-small", "primer": False, "filter": "none"},
                 {"preset": "binary-small", "filter": "none"}),
    "primer": (lambda: prose(300, 9), {"preset": "text-prose", "primer": True}, {"preset": "text-prose", "primer": True}),
    "primer-binary": (lambda: table(480, 12, 10), {"preset": "binary-small", "primer": True, "records": 12},
                      {"preset": "binary-small", "primer": True, "record_length": 12}),
    "records": (lambda: table(2400, 24, 11), {"preset": "binary-large", "primer": False, "records": 24},
                {"record_length": 24, "preset": "binary-large"}),
    "x86": (lambda: calls(3000, 12), {"preset": "binary-large", "primer": False, "filter": "x86"}, {"filter": "x86"}),
    "shrink": (lambda: table(24000, 16, 13), {"preset": "binary-large", "primer": False, "memory": 7 << 20, "records": 0},
               {"preset": "binary-large", "table_shrink": None}),
    "recipe": (lambda: prose(700, 14) + table(500, 10, 15), {"recipe": _CUSTOM, "primer": False, "records": 0},
               {"method": "model+recipe"}),
    "checksum-none": (lambda: prose(500, 16), {"preset": "fast", "primer": False, "checksum": 0}, {"check_bytes": 0}),
    "checksum-4": (lambda: prose(500, 17), {"preset": "fast", "primer": False, "checksum": 4}, {"check_bytes": 4}),
    "frames": (lambda: table(4096, 16, 18) + prose(4096, 19) + noise(300, 20),
               {"preset": "fast", "primer": False, "block_size": 4096, "threads": 1}, {"original_size": 4096}),
    "default": (lambda: prose(700, 23), {"checksum": 4, "preset": "fast", "primer": False}, {"check_bytes": 4}),
    "default-tiny": (lambda: prose(60, 24), {"checksum": 4, "preset": "tiny", "primer": False}, {"check_bytes": 4}),
}


def _crc(arr) -> int:
    return zlib.crc32(np.ascontiguousarray(arr).tobytes()) & 0xFFFFFFFF


def current_table_crcs() -> dict:
    sm = tables.state_machine()
    return {
        "squash": _crc(tables.squash()), "stretch": _crc(tables.stretch()), "recip": _crc(tables.recip()),
        "byte_classes": _crc(tables.byte_classes()),
        "state_nex": _crc(sm.nex), "state_n0": _crc(sm.n0), "state_n1": _crc(sm.n1), "state_prio": _crc(sm.prio),
        "state_count": sm.nstates,
    }


def current_preset_crcs() -> dict:
    return {pid: zlib.crc32(recipe.to_bytes(rec)) & 0xFFFFFFFF for pid, rec in sorted(presets.PRESETS.items())}


def current_primers() -> dict:
    return {pid: (len(data), zlib.crc32(data) & 0xFFFFFFFF) for pid, data in sorted(primer.PRIMERS.items())}


needs_golden = pytest.mark.skipif(G is None, reason="tests/pz_golden.py is missing")
needs_numba = pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="too slow without the compiled kernel")


@needs_golden
def test_fixed_tables_have_not_changed():
    assert current_table_crcs() == G.TABLE_CRCS


@needs_golden
def test_primer_has_not_changed():
    assert current_primers() == G.PRIMERS


@needs_golden
def test_presets_have_not_changed():
    assert presets.PRESET_NAMES == G.PRESET_NAMES          # an id never changes its meaning
    assert current_preset_crcs() == G.PRESET_CRCS


@needs_golden
def test_every_case_has_a_golden_file():
    assert sorted(G.BLOBS) == sorted(CASES)


@needs_golden
@needs_numba
@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_files_still_decode(name):
    """The one test in this project that must never be 'fixed' by changing the expected value."""
    build, _, expect = CASES[name]
    blob = bytes.fromhex(G.BLOBS[name])
    assert puffinzip.decompress(blob, min_check=0) == build()
    frame = puffinzip.info(blob)[0]
    for key, value in expect.items():
        if value is None:
            assert frame[key] > 0
        else:
            assert frame[key] == value, (key, frame)


@needs_golden
@needs_numba
@pytest.mark.parametrize("name", sorted(CASES))
def test_encoder_output_is_unchanged(name):
    """Today's encoder writes the same bytes as when the golden files were made.

    Unlike the decoding test this one may be updated deliberately, if the
    encoder learns to make better choices - as long as the old golden files
    stay in the list and keep decoding.
    """
    build, opts, _ = CASES[name]
    assert puffinzip.compress(build(), **_options(opts)).hex() == G.BLOBS[name]


def test_golden_inputs_are_what_they_should_be():
    """The generators above are part of the pinned data, so pin them too."""
    made = {name: zlib.crc32(build()) & 0xFFFFFFFF for name, (build, _, _) in CASES.items()}
    if G is not None:
        assert made == G.INPUT_CRCS


def _regenerate(path: str) -> None:
    lines = ['"""Pinned values for test_pz_stability.py.  Generated - see that file before touching this one."""',
             "", "TABLE_CRCS = {"]
    lines += ["    %r: 0x%08X," % (k, v) if k != "state_count" else "    %r: %d," % (k, v)
              for k, v in current_table_crcs().items()]
    lines += ["}", "", "PRIMERS = {" + ", ".join("%d: (%d, 0x%08X)" % (k, n, c) for k, (n, c) in current_primers().items()) + "}",
              "", "PRESET_NAMES = {" + ", ".join("%d: %r" % kv for kv in sorted(presets.PRESET_NAMES.items())) + "}",
              "", "PRESET_CRCS = {"]
    lines += ["    %d: 0x%08X,    # %s" % (pid, crc, presets.PRESET_NAMES[pid]) for pid, crc in current_preset_crcs().items()]
    lines += ["}", "", "INPUT_CRCS = {"]
    lines += ["    %r: 0x%08X," % (name, zlib.crc32(build()) & 0xFFFFFFFF) for name, (build, _, _) in CASES.items()]
    lines += ["}", "", "BLOBS = {"]
    for name, (build, opts, _) in CASES.items():
        data = build()
        blob = puffinzip.compress(data, **_options(opts))
        assert puffinzip.decompress(blob, min_check=0) == data
        hexed = blob.hex()
        lines.append("    %r: (" % name)
        for i in range(0, max(len(hexed), 1), 100):
            lines.append("        %r" % hexed[i:i + 100])
        lines.append("    ),")
        print("%-14s %6d -> %5d bytes" % (name, len(data), len(blob)))
    lines += ["}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print("wrote", path)


def _regenerate_reference() -> None:
    """Rewrite the frames that ``python -m puffinzip selftest`` checks (puffinzip/_reference.py)."""
    from puffinzip import _reference as ref

    lines = []
    for name, kind, n, seed, opts, needs_primer, _old in ref.FRAMES:
        data = ref.sample(kind, n, seed)
        blob = puffinzip.compress(data, **opts)
        assert puffinzip.decompress(blob, min_check=0) == data and puffinzip.info(blob)[0]["method"] == "model"
        hexed = blob.hex()
        lines.append("    (%r, %r, %d, %d, %r, %r,\n" % (name, kind, n, seed, opts, needs_primer)
                     + "\n".join('     "%s"' % hexed[i:i + 96] for i in range(0, len(hexed), 96)) + "),")
    path = ref.__file__
    with open(path) as fh:
        src = fh.read()
    begin, end = "    # BEGIN REFERENCE FRAMES (generated)\n", "    # END REFERENCE FRAMES\n"
    i, j = src.index(begin) + len(begin), src.index(end)
    with open(path, "w") as fh:
        fh.write(src[:i] + "\n".join(lines) + "\n" + src[j:])
    print("wrote", path)


if __name__ == "__main__":
    if sys.argv[1:] != ["--regenerate"]:
        sys.exit(__doc__)
    if not puffinzip.HAVE_NUMBA:
        sys.exit("regenerate with Numba installed (the pure-Python kernel gives the same bytes, but takes very long)")
    _regenerate(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pz_golden.py"))
    _regenerate_reference()
