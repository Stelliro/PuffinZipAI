"""The kernel's arithmetic must fit into 64-bit integers, and must not use anything but integers.

The compiled kernel calculates with signed 64-bit machine integers, the
plain-Python kernel with Python's unlimited integers.  ``test_pz_equivalence``
compares their output; the tests here check the *reason* they agree, so a
future change to the kernel that only overflows on rare data is caught too:

* every arithmetic step of the plain-Python kernel is watched while it
  compresses hard inputs with the built-in and with extreme recipes;
* the compiler is asked which machine type it gave every value.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys

import pytest

import puffinzip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_no_value_leaves_the_64_bit_range():
    env = dict(os.environ, PUFFINZIP_NO_JIT="1", PYTHONPATH=ROOT)
    # every built-in preset and 12 extreme recipes, each on a hard input of up to 400 bytes
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pz_instrument.py"), "7", "12", "400"],
                          env=env, capture_output=True, timeout=900)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    seen = json.loads(proc.stdout.decode("utf-8"))
    assert seen["jobs"] == 18 and seen["failures"] == []
    assert seen["odd"] == {}, "arithmetic produced something that is not a plain integer"
    assert seen["negative_shifted"] == [], "a negative number was shifted left"
    assert len(seen["maxabs"]) > 120                    # the run really went through the kernel
    for line, value in seen["maxabs"].items():
        value, text = int(value), seen["source"][line]
        assert value < 2 ** 63, "line %s can overflow: %s" % (line, text)
        if value >= 2 ** 56:
            # only the hash multiplications get this large; they are cut back to 32 bits at once, and for
            # those a wrap-around would not even matter (the low bits of a product do not depend on it)
            assert "& 0xFFFFFFFF" in text, "line %s comes close to the limit: %s" % (line, text)
    for line, (low, high) in seen["shift"].items():
        assert 0 <= low and high <= 47, "line %s shifts by %d..%d" % (line, low, high)


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="needs the compiler")
def test_the_compiler_uses_integers_only():
    """No floating point anywhere in the compiled kernel (it would round differently on other machines)."""
    import numba

    import numpy as np

    from puffinzip import codec, filters, kernel

    puffinzip.decompress(puffinzip.compress(b"compile the kernel for the usual argument types " * 40))
    code = np.frombuffer(bytes([0xE8, 1, 2, 0, 0, 0x90, 0x90, 0x90]) * 8, np.uint8).copy()
    assert codec._x86_count(code, code.size) == 8 and codec._x86(code, code.size, 0) == 8
    checked = 0
    for func in (kernel.cm_run, filters.x86_transform, filters.x86_candidates):
        assert func.signatures, "not compiled"
        for sig in func.signatures:
            fresh = numba.njit(nogil=True)(func.py_func)          # a cached kernel has lost its type report
            fresh.compile(sig)
            report = io.StringIO()
            fresh.inspect_types(file=report)
            types = set(re.findall(r"::\s*([A-Za-z_0-9]+)", report.getvalue()))
            assert types, "empty type report"
            bad = sorted(t for t in types if "float" in t or "complex" in t or t in ("pyobject", "double"))
            assert not bad, "%s uses %s" % (func.py_func.__name__, bad)
            checked += 1
    assert checked >= 3
