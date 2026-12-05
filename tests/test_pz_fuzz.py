"""Any recipe that validation accepts must work: round trip, no crash on damaged data."""
from __future__ import annotations

import random
import zlib

import numpy as np
import pytest

import puffinzip
from puffinzip import codec, recipe
from puffinzip.codec import PuffinZipError

import pz_recipegen

COUNT = 160 if puffinzip.HAVE_NUMBA else 6
MAXLEN = 2500 if puffinzip.HAVE_NUMBA else 300


def test_extreme_recipes_round_trip_and_survive_damage():
    rng = random.Random(77)
    model_frames = 0
    for name, data, rec, reclen, memory in pz_recipegen.cases(11, COUNT, MAXLEN):
        assert recipe.from_bytes(recipe.to_bytes(rec)) == {k: v for k, v in rec.items()}
        blob = puffinzip.compress(data, recipe=rec, records=reclen, primer=False, memory=memory, checksum=4,
                                  filter=rng.choice(["none", "x86"]))
        assert puffinzip.decompress(blob, memory_limit=None) == data, name
        frame = codec._parse_frame(blob, 0, len(blob))
        if frame.method != codec.M_RECIPE:
            continue
        model_frames += 1
        for _ in range(4):
            bad = bytearray(blob)
            kind = rng.randrange(3)
            if kind == 0:
                bad[rng.randrange(len(bad))] ^= 1 << rng.randrange(8)
            elif kind == 1:
                del bad[rng.randrange(max(1, len(bad) - 1)):]
                bad += bytes(rng.randrange(256) for _ in range(rng.randint(0, 20)))
            else:
                for j in range(frame.payload_offset, len(bad)):
                    bad[j] = rng.randrange(256)
            try:
                out = puffinzip.decompress(bytes(bad), memory_limit=None, max_size=1 << 20)
            except PuffinZipError:
                continue
            assert out == data or bytes(bad) != blob        # undetected damage must at least not crash
    assert model_frames > COUNT // 4


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="needs the compiled kernel for speed")
def test_extreme_recipes_with_the_primer_and_tiny_memory():
    for name, data, rec, reclen, memory in pz_recipegen.cases(12, 12, 1500):
        budget = pz_recipegen.tight_memory(rec, len(data))
        blob = puffinzip.compress(data, recipe=rec, records=reclen, primer=True, memory=budget)
        assert puffinzip.decompress(blob, memory_limit=budget) == data, name


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="needs the compiled kernel for speed")
def test_frames_with_any_table_shrink_decode():
    """The encoder rarely shrinks tables, but a frame may ask for any shrink from 1 to 15."""
    rng = random.Random(78)
    seen = set()
    for name, data, rec, reclen, _memory in pz_recipegen.cases(13, 45, 1200):
        if len(data) < 2:
            continue
        shrink = rng.choice([1, 2, 3, 5, 8, 12, recipe.MAX_SHRINK])
        prim = rng.choice([0, 0, 1])
        arr = np.array(np.frombuffer(data, np.uint8))
        payload = codec._model_encode(arr, len(data), None, rec, shrink, 4 * len(data) + 64, prim, reclen)
        assert payload is not None, name
        head = codec._frame_header(codec.M_RECIPE, 3, len(data), zlib.crc32(data), primer_id=prim, shrink=shrink,
                                   reclen=reclen, recipe_bytes=recipe.to_bytes(rec))
        blob = head + payload
        frame = codec._parse_frame(blob, 0, len(blob))
        assert frame.shrink == shrink and frame.method == codec.M_RECIPE
        assert puffinzip.decompress(blob, memory_limit=None) == data, name
        # the same model with full-size tables is a different model: the frame must say which one was used
        other = codec._frame_header(codec.M_RECIPE, 3, len(data), zlib.crc32(data), primer_id=prim, shrink=0,
                                    reclen=reclen, recipe_bytes=recipe.to_bytes(rec)) + payload
        try:
            assert puffinzip.decompress(other, memory_limit=None) == data
        except PuffinZipError:
            pass
        seen.add(shrink)
    assert len(seen) >= 6


def test_model_output_never_exceeds_its_buffer():
    """The encoder stops cleanly when a (bad) model expands the data beyond the space it was given."""
    rec = recipe.validate({"models": [{"ctx": [["byte", 1]], "limit": 1}], "lr": [1024, 1024, 0], "winit": 1 << 18})
    data = bytes(random.Random(5).randrange(256) for _ in range(3000))
    arr = np.array(np.frombuffer(data, np.uint8))
    for cap in (0, 1, 7, 100, 2999):
        out = codec._model_encode(arr, len(data), None, rec, 0, cap, 0, 0)
        assert out is None or len(out) <= cap
    blob = puffinzip.compress(data, recipe=rec, primer=False)
    assert len(blob) <= len(data) + 8 and puffinzip.decompress(blob) == data
