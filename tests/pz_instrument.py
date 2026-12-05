"""Run the plain-Python kernel with every arithmetic operation watched.

The compiled kernel computes in signed 64-bit integers, the plain-Python
kernel in Python's unlimited integers.  They are the same program only as
long as no value leaves the 64-bit range and no shift amount is negative or
too large.  This script rewrites ``puffinzip/kernel.py`` so that every
arithmetic (sub-)expression reports its result, runs a few compressions and
prints, as JSON, per source line: the largest absolute value seen, the range
of shift amounts, and any result that was not a plain integer.

Run it with ``PUFFINZIP_NO_JIT=1`` (``tests/test_pz_ranges.py`` does).

    PUFFINZIP_NO_JIT=1 python tests/pz_instrument.py SEED RECIPES MAXLEN
"""
from __future__ import annotations

import ast
import copy
import json
import os
import random
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

MAXABS = {}        # line -> largest |value|
SHIFT = {}         # line -> [smallest, largest] shift amount
ODD = {}           # line -> names of result types other than int / bool
NEGATIVE_SHIFTED = set()   # lines on which a negative number was shifted left


def _chk(v, line):
    t = type(v)
    if t is not int and t is not bool:
        ODD.setdefault(line, set()).add(t.__name__)
        return v
    a = v if v >= 0 else -v
    if a > MAXABS.get(line, -1):
        MAXABS[line] = a
    return v


def _sh(amount, line):
    r = SHIFT.get(line)
    if r is None:
        SHIFT[line] = [amount, amount]
    else:
        r[0] = min(r[0], amount)
        r[1] = max(r[1], amount)
    return amount


def _lhs(v, line):
    if v < 0:
        NEGATIVE_SHIFTED.add(line)
    return v


class _Instrument(ast.NodeTransformer):
    @staticmethod
    def _call(name, node, line):
        return ast.copy_location(ast.Call(func=ast.Name(name, ast.Load()), args=[node, ast.Constant(line)],
                                          keywords=[]), node)

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            node.right = self._call("_sh", node.right, node.lineno)
            if isinstance(node.op, ast.LShift):
                node.left = self._call("_lhs", node.left, node.lineno)
        return self._call("_chk", node, node.lineno)

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        return self._call("_chk", node, node.lineno)

    def visit_AugAssign(self, node):          # x op= e   ->   x = _chk(x op e)
        self.generic_visit(node)
        load = copy.deepcopy(node.target)
        load.ctx = ast.Load()
        right = node.value
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            right = self._call("_sh", right, node.lineno)
        binop = ast.copy_location(ast.BinOp(left=load, op=node.op, right=right), node)
        return ast.copy_location(ast.Assign(targets=[node.target], value=self._call("_chk", binop, node.lineno)),
                                 node)


def install():
    """Replace ``puffinzip.kernel.cm_run`` by the watched version; returns the kernel's source lines."""
    from puffinzip import _jit, kernel

    if _jit.HAVE_NUMBA:
        raise SystemExit("run with PUFFINZIP_NO_JIT=1: only the plain-Python kernel can be watched")
    path = os.path.join(ROOT, "puffinzip", "kernel.py")
    with open(path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = _Instrument().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    mod = types.ModuleType("puffinzip._kernel_watched")
    mod.__package__ = "puffinzip"
    mod.__dict__.update(_chk=_chk, _sh=_sh, _lhs=_lhs)
    exec(compile(tree, path, "exec"), mod.__dict__)
    kernel.cm_run = mod.cm_run                  # the codec looks the function up at call time
    return source.splitlines()


def hard_input(rng: random.Random, n: int) -> bytes:
    """Data chosen to drive counters, weights and the coder to their limits."""
    kind = rng.randrange(8)
    if kind == 0:
        return bytes([rng.randrange(256)]) * n                           # one long run
    if kind == 1:
        return bytes(rng.randrange(256) for _ in range(n))               # noise
    if kind == 2:
        return (bytes([0, 255]) * n)[:n]                                 # alternating extremes
    if kind == 3:
        unit = bytes(rng.randrange(256) for _ in range(rng.randint(2, 40)))
        return (unit * (n // len(unit) + 1))[:n]                         # exact repeats: long matches
    if kind == 4:
        return (b"word Word WORD 12345 under_score\n" * n)[:n]          # the text features
    if kind == 5:
        return bytes([255]) * (n // 2) + bytes([0]) * (n - n // 2)       # saturate, then contradict
    if kind == 6:
        return (b"a,b;c|d\te f\n" * n)[:n]                               # the field counters
    half = bytes([rng.randrange(256)]) * (n // 2)
    return half + bytes(rng.randrange(256) for _ in range(n - len(half)))


def main(argv):
    seed, count, maxlen = int(argv[0]), int(argv[1]), int(argv[2])
    names = argv[3].split(",") if len(argv) > 3 else None
    source = install()
    import puffinzip
    from puffinzip import presets
    import pz_recipegen

    rng = random.Random(seed)
    jobs = []
    for name in (names if names is not None else [n for n in presets.ALL_NAMES if n not in presets.FAMILIES]):
        jobs.append(("preset " + name, {"preset": name}))
    for i in range(count):
        jobs.append(("recipe %d" % i, {"recipe": pz_recipegen.random_recipe(rng, data_len=maxlen)}))
    failures = []
    for label, opts in jobs:
        data = hard_input(rng, rng.randint(max(8, maxlen // 3), maxlen))
        reclen = rng.choice([0, 0, 0, 2, 3, 7, 16, 64])
        try:
            blob = puffinzip.compress(data, primer=False, records=reclen, filter="none", **opts)
            if puffinzip.decompress(blob) != data:
                failures.append([label, "round trip failed"])
        except Exception as exc:        # e.g. a value that does not fit the array it is stored in
            failures.append([label, "%s: %s" % (type(exc).__name__, exc)])
    json.dump({"jobs": len(jobs), "failures": failures,
               "maxabs": {str(k): str(v) for k, v in MAXABS.items()},
               "shift": {str(k): v for k, v in SHIFT.items()},
               "odd": {str(k): sorted(v) for k, v in ODD.items()},
               "negative_shifted": sorted(NEGATIVE_SHIFTED),
               "source": {str(k): source[k - 1].strip() for k in MAXABS}}, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1:])
