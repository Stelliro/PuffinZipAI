"""The reversible x86 filter."""
from __future__ import annotations

import random

import numpy as np

import puffinzip
from puffinzip import codec, filters

from pz_samples import code, noise


def _apply(data: bytes, decode: int):
    arr = np.array(np.frombuffer(data, np.uint8))
    cnt = filters.x86_transform(arr, arr.size, decode)
    return arr.tobytes(), int(cnt)


def test_x86_filter_is_exactly_reversible_on_anything():
    rng = random.Random(1)
    samples = [b"", b"\xe8", b"\xe8\x00\x00\x00", b"\xe8\x01\x02\x03\x00", b"\xe9\xff\xff\xff\xff" * 40,
               b"\xe8" * 300, bytes(range(256)) * 4, noise(5000, 2), code(60000)]
    for _ in range(40):
        n = rng.randint(1, 400)
        samples.append(bytes(rng.choice((0xE8, 0xE9, 0x00, 0xFF, rng.randrange(256))) for _ in range(n)))
    for data in samples:
        enc, c1 = _apply(data, 0)
        dec, c2 = _apply(enc, 1)
        assert dec == data
        assert c1 == c2
        assert len(enc) == len(data)


def test_x86_filter_turns_relative_calls_into_equal_bytes():
    # three calls to the same absolute address 0x1000 from different places
    parts = []
    pos = 0
    for gap in (10, 33, 200):
        filler = bytes([0x90]) * gap
        pos += gap
        rel = (0x1000 - pos) & 0xFFFFFFFF
        parts.append(filler + b"\xe8" + rel.to_bytes(4, "little"))
        pos += 5
    data = b"".join(parts) + bytes(8)
    enc, cnt = _apply(data, 0)
    assert cnt == 3
    calls = [enc[i + 1:i + 4] for i in range(len(enc) - 4) if enc[i] == 0xE8]
    assert len(set(calls)) == 1


def test_filter_is_chosen_for_machine_code_only():
    exe = code(120000)
    blob = puffinzip.compress(exe)
    assert puffinzip.decompress(blob) == exe
    arr = np.frombuffer(exe, np.uint8)
    dense = codec._x86_count(np.array(arr), arr.size) >= arr.size * codec.X86_DENSITY
    kinds = {f["filter"] for f in puffinzip.info(blob)}
    assert kinds <= {"none", "x86"}
    if not dense:
        assert kinds == {"none"}
    plain = puffinzip.compress(b"plain words, no machine code here. " * 300)
    assert {f["filter"] for f in puffinzip.info(plain)} == {"none"}
    forced_off = puffinzip.compress(exe, filter="none")
    assert {f["filter"] for f in puffinzip.info(forced_off)} == {"none"}
    assert puffinzip.decompress(forced_off) == exe
    assert len(blob) <= len(forced_off)
