"""Deterministic sample data shared by the PuffinZip tests."""
from __future__ import annotations

import random
import struct
import sys

_WORDS = ("the of and to in is that it was for on are as with his they at be this have from or one had by word "
          "but not what all were we when your can said there use an each which she do how their if will up other "
          "about out many then them these so some her would make like him into time has look two more write go "
          "see number no way could people my than first water been call who oil its now find long down day did "
          "get come made may part compress model predict context mixer puffin data file byte").split()


def text(n: int, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    out = []
    size = 0
    while size < n:
        words = [rng.choice(_WORDS) for _ in range(rng.randint(4, 14))]
        line = " ".join(words).capitalize() + rng.choice([".", ".", "?", "!", ","]) + rng.choice([" ", " ", "\n"])
        out.append(line)
        size += len(line)
    return "".join(out).encode()[:n]


def records(n: int, reclen: int = 24, seed: int = 0) -> bytes:
    """Fixed-length binary records with slowly changing fields."""
    rng = random.Random(seed)
    out = bytearray()
    a, b = 1000, 5
    while len(out) < n:
        a += rng.randint(0, 3)
        b = (b + rng.randint(-1, 1)) & 0xFF
        rec = struct.pack("<IHBB", a, a & 0x3FF, b, rng.randint(0, 3))
        rec += bytes((i * 7 + b) & 0xFF for i in range(reclen - len(rec) - 2)) + b"\x00\xff"
        out += rec[:reclen]
    return bytes(out[:n])


def randbytes(rng: random.Random, n: int) -> bytes:
    """``rng.randbytes(n)``, which Python 3.8 does not have yet (the same bytes on every version)."""
    return rng.getrandbits(n * 8).to_bytes(n, "little") if n > 0 else b""


def noise(n: int, seed: int = 0) -> bytes:
    return randbytes(random.Random(seed), n)


def code(n: int = 200000) -> bytes:
    """Real machine code or interpreter data: the first bytes of the running Python binary."""
    try:
        with open(sys.executable, "rb") as fh:
            data = fh.read(n)
    except OSError:
        data = b""
    return data if len(data) >= 4096 else noise(n, 99)


def mixed(n: int, seed: int = 0) -> bytes:
    rng = random.Random(seed)
    parts = []
    size = 0
    while size < n:
        kind = rng.randrange(4)
        k = rng.randint(50, 1500)
        if kind == 0:
            p = text(k, rng.random())
        elif kind == 1:
            p = records(k, rng.choice([4, 8, 12, 24]), rng.random())
        elif kind == 2:
            p = noise(k, rng.random())
        else:
            p = bytes([rng.randrange(256)]) * k
        parts.append(p)
        size += len(p)
    return b"".join(parts)[:n]
