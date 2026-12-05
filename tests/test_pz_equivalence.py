"""The compiled kernel and the pure-Python kernel must produce identical bytes.

A file compressed on a machine with Numba has to decompress on a machine
without it (and the other way round).  The kernel uses integer arithmetic
only, so the two are the *same* program; this test proves it by running the
pure-Python version in a separate process and comparing the output byte for
byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

import puffinzip

from pz_samples import code, mixed, records, text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CUSTOM = {
    "models": [
        {"ctx": [], "direct": True},
        {"ctx": [["byte", 1]], "direct": True},
        {"ctx": [["byte", 1], ["byte", 2]], "bits": 16},
        {"ctx": [["word"], ["byte", 1, 223]], "bits": 16},
        {"ctx": [["above", 0, 2, 240], ["col"]], "bits": 16},
        {"ctx": [["line", 2], ["class", 1]], "bits": 16},
        {"ctx": [["field", 1], ["pword"], ["ebyte"]], "bits": 16},
        {"ctx": [["ind1"], ["mlen"]], "bits": 16},
        {"ctx": [["ind2"], ["pword2"], ["const", 7]], "bits": 16},
        {"ctx": [["delta", 1, 4], ["posmod", 4]], "bits": 16},
    ],
    "match": [{"minlen": 3, "bits": 14}, {"minlen": 6, "bits": 14}],
    "mixers": [{"ctx": [["byte", 1]], "bit": "order"}, {"ctx": [], "bit": "order_bitpos"},
               {"ctx": [["class", 1]], "bit": "match_bitpos"}],
    "final": "order",
    "apms": [{"ctx": [["byte", 1]], "weight": 2}, {"ctx": [["byte", 1], ["byte", 2]], "hashed": True, "size": 4096}],
    "mix_weight": 10,
}

# name, data, compress options.  Sizes are small because the pure-Python kernel
# codes only a few thousand bytes per second.
CASES = [
    ("tiny-text", text(700, 1), {"preset": "tiny", "primer": False}),
    ("fast-text", text(1500, 2), {"preset": "fast", "primer": False}),
    ("text-prose", text(1500, 3), {"preset": "text-prose", "primer": False}),
    ("text-prose-mixed", mixed(1500, 4), {"preset": "text-prose", "primer": False}),
    ("text-code", text(1300, 11), {"preset": "text-code", "primer": False}),
    ("binary-small-records", records(1600, 16, 5), {"preset": "binary-small", "primer": False, "records": 16}),
    ("binary-large-code-x86", code(1500), {"preset": "binary-large", "primer": False, "filter": "x86"}),
    ("family-text", text(1200, 10), {"preset": "text", "primer": False}),
    ("custom-recipe", text(900, 6) + records(600, 12, 7), {"recipe": CUSTOM, "primer": False, "records": 12}),
    ("auto-small", text(300, 8), {"primer": False}),
    ("one-byte", b"x", {"primer": False}),
    ("tiny-primer", text(200, 9), {"preset": "tiny", "primer": True}),
]

# recipes nobody would write, to catch arithmetic that only agrees for sensible settings
import pz_recipegen  # noqa: E402

for _name, _data, _rec, _reclen, _memory in pz_recipegen.cases(21, 24, 700):
    CASES.append((_name, _data, {"recipe": _rec, "primer": False, "records": _reclen, "memory": _memory,
                                 "checksum": 4}))

CHILD = r"""
import json, sys, hashlib
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import puffinzip
import test_pz_equivalence as T
assert not puffinzip.HAVE_NUMBA
blobs = json.load(open(sys.argv[3]))
out = {}
for name, data, opts in T.CASES:
    mine = puffinzip.compress(data, **opts)
    theirs = bytes.fromhex(blobs[name])
    back = puffinzip.decompress(theirs)
    out[name] = {"sha": hashlib.sha256(mine).hexdigest(), "size": len(mine), "decoded_ok": back == data,
                 "raw": T.raw_model_output(data, opts)}
print(json.dumps(out))
"""


def raw_model_output(data, opts):
    """Hash of what the model itself produces (the frame may have fallen back to 'stored')."""
    import numpy as np
    from puffinzip import codec, presets, recipe

    if "recipe" in opts:
        rec = recipe.validate(opts["recipe"])
    elif opts.get("preset"):
        rec = presets.get(opts["preset"], len(data))
    else:
        return ""
    arr = np.array(np.frombuffer(data, np.uint8))
    shrink = codec._pick_shrink(rec, len(data), opts.get("memory", codec.DEFAULT_MEMORY))
    reclen = opts.get("records", 0) if isinstance(opts.get("records", 0), int) else 0
    payload = codec._model_encode(arr, len(data), None, rec, shrink, 16 * len(data) + 64, 0, reclen)
    return "none" if payload is None else hashlib.sha256(bytes(payload)).hexdigest()


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="Numba is not installed: there is only one kernel to test")
def test_compiled_and_pure_python_kernels_agree(tmp_path):
    blobs = {}
    for name, data, opts in CASES:
        blob = puffinzip.compress(data, **opts)
        assert puffinzip.decompress(blob) == data
        blobs[name] = blob
    path = tmp_path / "blobs.json"
    path.write_text(json.dumps({k: v.hex() for k, v in blobs.items()}))
    env = dict(os.environ, PUFFINZIP_NO_JIT="1")
    proc = subprocess.run([sys.executable, "-c", CHILD, ROOT, os.path.join(ROOT, "tests"), str(path)],
                          env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    for name, data, opts in CASES:
        r = result[name]
        assert r["decoded_ok"], f"{name}: the pure-Python decoder could not read the compiled encoder's output"
        assert r["size"] == len(blobs[name]) and r["sha"] == hashlib.sha256(blobs[name]).hexdigest(), \
            f"{name}: the two kernels produced different bytes"
        assert r["raw"] == raw_model_output(data, opts), f"{name}: the two kernels' model output differs"


def test_no_jit_switch_is_respected():
    env = dict(os.environ, PUFFINZIP_NO_JIT="1")
    proc = subprocess.run([sys.executable, "-c",
                           "import sys; sys.path.insert(0, sys.argv[1]); import puffinzip; "
                           "print(puffinzip.HAVE_NUMBA); "
                           "b = puffinzip.compress(b'hello hello hello hello', primer=False); "
                           "print(puffinzip.decompress(b) == b'hello hello hello hello')", ROOT],
                          env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.split() == ["False", "True"]
