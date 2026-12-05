"""Encoder-side analysis: text detection and record-length detection."""
from __future__ import annotations

import random

import numpy as np
import pytest

from puffinzip import analysis

from pz_samples import noise, records, text


def _arr(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint8)


def test_looks_like_text():
    assert analysis.looks_like_text(_arr(b""))
    assert analysis.looks_like_text(_arr(text(5000, 1)))
    assert analysis.looks_like_text(_arr("Größe und Maß, déjà vu, señor: mostly ASCII with accents.\n".encode("utf-8") * 50))
    # mostly non-ASCII text may be classified either way (the encoder then tries more models)
    assert analysis.looks_like_text(_arr("日本語のテキストです。\n".encode("utf-8") * 50)) in (True, False)
    assert analysis.looks_like_text(_arr(b"a,b,c\n1,2,3\n" * 100))
    assert not analysis.looks_like_text(_arr(noise(5000, 2)))
    assert not analysis.looks_like_text(_arr(bytes(5000)))
    assert not analysis.looks_like_text(_arr(records(5000, 16, 3)))
    # "printable" pixel values without any white space are not text
    rng = random.Random(4)
    assert not analysis.looks_like_text(_arr(bytes(rng.randrange(40, 120) for _ in range(5000))))


@pytest.mark.parametrize("reclen", [2, 5, 24, 216])
def test_record_length_is_found(reclen):
    data = records(max(40 * reclen, 6000), reclen, 10 + reclen)
    found = analysis.record_candidates(_arr(data), len(data))
    assert found and found[0] == reclen


@pytest.mark.parametrize("width,height", [(317, 120), (1000, 60), (4096, 40)])
def test_image_rows_are_found(width, height):
    # a smooth 2-D picture: every row resembles the row above
    rng = random.Random(width)
    row = [rng.randrange(256) for _ in range(width)]
    out = bytearray()
    for _ in range(height):
        row = [(v + rng.choice((-1, 0, 0, 0, 1))) & 255 for v in row]
        out += bytes(row)
    found = analysis.record_candidates(_arr(bytes(out)), len(out))
    assert found and found[0] == width


def test_no_records_in_noise_or_tiny_input():
    assert analysis.record_candidates(_arr(noise(60000, 7)), 60000) == []
    assert analysis.record_candidates(_arr(noise(100, 8)), 100) == []
    assert analysis.record_candidates(_arr(records(200, 8, 9)), 200) == []
    assert analysis.record_candidates(_arr(bytes(70000)), 70000) == []


def test_candidates_are_plausible_lengths():
    rng = random.Random(11)
    for trial in range(30):
        n = rng.randint(256, 9000)
        kind = rng.randrange(3)
        data = (noise(n, trial) if kind == 0 else text(n, trial) if kind == 1 else
                records(n, rng.randint(2, 300), trial))
        for cand in analysis.record_candidates(_arr(data), n, limit=3):
            assert 2 <= cand <= min(analysis.MAX_RECORD_LENGTH, n // 4)
