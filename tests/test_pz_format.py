"""The container format: strict parsing, damage detection, hostile input."""
from __future__ import annotations

import os
import random

import pytest

import puffinzip
from puffinzip import codec, presets, recipe
from puffinzip.codec import CorruptDataError, MemoryLimitError, PuffinZipError

from pz_samples import noise, randbytes, records, text

DATA = text(2500, 31)


def _blob(**kw):
    kw.setdefault("checksum", 4)
    return puffinzip.compress(DATA, **kw)


def _decode_or_error(blob, **kw):
    """Decode; damaged input must either fail cleanly or (rarely) still give the right answer."""
    try:
        return puffinzip.decompress(blob, max_size=1 << 20, memory_limit=256 << 20, **kw)
    except PuffinZipError:
        return None


def test_empty_and_garbage_input():
    for bad in (b"", b"\x00", b"hello world", b"\xd7", b"\xd7\x00", noise(100, 1)):
        with pytest.raises(CorruptDataError):
            puffinzip.decompress(bad)
        with pytest.raises(CorruptDataError):
            puffinzip.info(bad)


@pytest.mark.parametrize("opts", [{}, {"preset": "tiny", "primer": False}, {"preset": "binary", "records": 5},
                                  {"block_size": 4096}])
def test_every_truncation_is_detected(opts):
    blob = _blob(**opts)
    for cut in list(range(0, 40)) + list(range(40, len(blob), 37)):
        out = _decode_or_error(blob[:cut])
        assert out is None, f"truncation at {cut} of {len(blob)} went unnoticed"


def test_bit_flips_are_detected():
    blob = bytearray(_blob(preset="fast", primer=False))
    rng = random.Random(5)
    positions = list(range(0, 12 * 8)) + [rng.randrange(len(blob) * 8) for _ in range(400)]
    for bit in positions:
        blob[bit >> 3] ^= 1 << (bit & 7)
        out = _decode_or_error(bytes(blob))
        assert out is None or out == DATA
        blob[bit >> 3] ^= 1 << (bit & 7)
    assert puffinzip.decompress(bytes(blob)) == DATA


def test_trailing_garbage_is_rejected():
    for opts in ({}, {"block_size": 4096}):
        blob = _blob(**opts)
        for extra in (b"\x00", b"\xd7", b"garbage!", blob[:5]):
            assert _decode_or_error(blob + extra) is None


def test_concatenating_streams():
    """A frame that does not store its payload length runs to the end of the stream.

    Single-frame output omits the length (it saves bytes on small files), so gluing
    something behind it is an error - never silently wrong data.  Frames of multi-block
    output all store their length, so such streams can be joined.
    """
    a = puffinzip.compress(DATA, block_size=4096)
    b = puffinzip.compress(DATA[::-1], block_size=4096)
    assert len(puffinzip.info(a)) == 1 and puffinzip.info(a)[0]["payload_size"] > 0
    assert _decode_or_error(a + b) is None
    assert _decode_or_error(a + a) is None
    multi = puffinzip.compress(DATA * 4, block_size=4096)
    assert len(puffinzip.info(multi)) == 3
    assert puffinzip.decompress(multi + multi) == DATA * 8
    assert puffinzip.decompress(multi + a) == DATA * 5
    assert _decode_or_error(a + multi) is None


def test_header_field_validation():
    good = _blob(preset="text", primer=False)
    assert good[0] == codec.MAGIC

    def expect_bad(b):
        with pytest.raises(PuffinZipError):
            puffinzip.decompress(bytes(b), max_size=1 << 20)

    b = bytearray(good); b[0] ^= 0xFF; expect_bad(b)                 # magic
    b = bytearray(good); b[1] |= 0x40; expect_bad(b)                 # format version
    b = bytearray(good); b[1] |= 0x80; expect_bad(b)
    n_len = len(codec._varint(len(DATA)))
    pos_preset = 2 + n_len
    b = bytearray(good); b[pos_preset] = 0; expect_bad(b)            # preset id 0 does not exist
    b = bytearray(good); b[pos_preset] = 200; expect_bad(b)
    # options byte: zero, reserved bits, unknown filter / primer
    for options in (0x00, 0x40, 0x80, 0x02, 0x03, 0x08, 0x0C):
        b = bytearray(good)
        b[1] |= 0x10
        b[pos_preset:pos_preset] = bytes([options])
        expect_bad(b)
    # shrink out of range, record length out of range
    for tail in (bytes([0x10, 0]), bytes([0x10, 16]), bytes([0x20, 0]), bytes([0x20, 1]),
                 bytes([0x20]) + codec._varint(65536), bytes([0x20, 0x80, 0x00])):
        b = bytearray(good)
        b[1] |= 0x10
        b[pos_preset:pos_preset] = tail
        expect_bad(b)
    # a length field longer than five bytes
    b = bytearray(good)
    b[2:2 + n_len] = bytes([0x80, 0x80, 0x80, 0x80, 0x80, 0x01])
    expect_bad(b)
    # non-canonical length varint
    b = bytearray(good)
    b[2:2 + n_len] = codec._varint(len(DATA))[:-1] + bytes([good[2 + n_len - 1] | 0x80, 0x00])
    expect_bad(b)


def test_stored_and_fill_frames_are_validated():
    stored = puffinzip.compress(noise(300, 2), checksum=4)
    assert puffinzip.info(stored)[0]["method"] == "stored"
    assert _decode_or_error(stored[:-1]) is None
    assert _decode_or_error(stored + b"x") is None
    b = bytearray(stored); b[1] |= 0x10; assert _decode_or_error(bytes(b)) is None       # options on a stored frame
    fill = puffinzip.compress(b"q" * 5000, checksum=4)
    assert puffinzip.info(fill)[0]["method"] == "fill"
    assert _decode_or_error(fill[:-1]) is None and _decode_or_error(fill + b"q") is None
    b = bytearray(fill); b[-1] ^= 1; assert _decode_or_error(bytes(b)) is None            # checksum catches it


def test_size_bombs_are_refused():
    # a model frame that claims far more output than its payload could ever describe
    hdr = bytes([codec.MAGIC, codec.M_PRESET]) + codec._varint(1 << 30) + bytes([presets.PRESET_IDS["tiny"]])
    with pytest.raises(CorruptDataError):
        puffinzip.decompress(hdr + b"\x00" * 10)
    with pytest.raises(CorruptDataError):
        puffinzip.decompress(bytes([codec.MAGIC, codec.M_FILL]) + codec._varint((1 << 30) + 1) + b"x")
    # a legitimate highly compressible stream still honours max_size
    big = puffinzip.compress(b"ab" * 50000)
    with pytest.raises(MemoryLimitError):
        puffinzip.decompress(big, max_size=1000)
    assert len(puffinzip.decompress(big, max_size=100000)) == 100000
    fill = puffinzip.compress(b"\x00" * (1 << 20), block_size=1 << 18)
    with pytest.raises(MemoryLimitError):
        puffinzip.decompress(fill, max_size=(1 << 20) - 1)


def test_the_number_of_frames_is_limited(tmp_path):
    # An empty frame is 8 bytes long, so a small file can claim millions of them, and every frame costs the
    # reader time and memory before a single byte is decoded.  The decoder stops counting at a limit.
    frame = bytes.fromhex("d72c000000000000")            # empty, with its length and the full check
    assert puffinzip.decompress(frame) == b""
    limit = codec.DEFAULT_MAX_FRAMES
    assert limit == 65536
    most = frame * limit
    assert puffinzip.decompress(most) == b"" and len(puffinzip.info(most)) == limit
    path = tmp_path / "many.pz"
    path.write_bytes(most + frame)
    for call in (lambda: puffinzip.decompress(most + frame), lambda: puffinzip.info(most + frame),
                 lambda: puffinzip.info_file(str(path)),
                 lambda: puffinzip.decompress_file(str(path), str(tmp_path / "out")),
                 lambda: puffinzip.info(bytes.fromhex("d7200000") * 3000000)):      # 12 MB, quickly refused
        with pytest.raises(MemoryLimitError, match="more than 65536 frames"):
            call()
    # the limit is the caller's to set
    assert puffinzip.decompress(most + frame, max_frames=None) == b""
    assert len(puffinzip.info_file(str(path), max_frames=limit + 1)) == limit + 1
    with pytest.raises(MemoryLimitError, match="more than 2 frames"):
        puffinzip.decompress(frame * 3, max_frames=2)
    assert puffinzip.decompress(frame * 2, max_frames=2) == b""
    for bad in (0, -1, True, 2.5, "3"):
        with pytest.raises(ValueError, match="max_frames"):
            puffinzip.decompress(frame, max_frames=bad)
        with pytest.raises(ValueError, match="max_frames"):
            puffinzip.info(frame, max_frames=bad)


def test_the_encoder_never_writes_more_frames_than_a_decoder_accepts(tmp_path):
    data = b"\x00" * (4096 * 65536)                    # exactly as many blocks as a stream may have frames
    packed = puffinzip.compress(data, block_size=4096, effort=0, preset="tiny")
    assert len(puffinzip.info(packed)) == 65536
    assert puffinzip.decompress(packed) == data
    src = tmp_path / "big.bin"
    src.write_bytes(data + b"\x00")
    with pytest.raises(ValueError, match="at least 4097"):
        puffinzip.compress(data + b"\x00", block_size=4096)
    with pytest.raises(ValueError, match="65537 frames"):
        puffinzip.compress_file(str(src), str(tmp_path / "big.pz"), block_size=4096)
    assert not (tmp_path / "big.pz").exists()
    # ... and with the block size that the message suggests it works
    packed = puffinzip.compress(data + b"\x00", block_size=4097, effort=0, preset="tiny")
    assert len(puffinzip.info(packed)) <= codec.DEFAULT_MAX_FRAMES and puffinzip.decompress(packed) == data + b"\x00"


def test_memory_limit_is_enforced():
    blob = puffinzip.compress(text(200000, 3), "text-prose", primer=False)
    with pytest.raises(MemoryLimitError):
        puffinzip.decompress(blob, memory_limit=1 << 20)
    assert len(puffinzip.decompress(blob, memory_limit=None)) == 200000
    # an embedded recipe asking for absurd tables is stopped by the same limit
    rec = {"models": [{"ctx": [["byte", 1], ["byte", 2]], "bits": 24}] * 30,
           "apms": [{"ctx": [["byte", 1]], "size": 1 << 22, "hashed": True, "weight": 4}], "mix_weight": 12}
    huge = puffinzip.compress(text(4000, 4), recipe=rec, memory=8 << 30)
    assert puffinzip.info(huge)[0]["method"] == "model+recipe"
    with pytest.raises(MemoryLimitError):
        puffinzip.decompress(huge, memory_limit=64 << 20)


def _many_recipes(count):
    """``count`` valid recipes that differ from each other, as the bytes a frame holds."""
    out = []
    for i in range(count):
        rec = recipe.clone(presets.get("tiny"))          # (a copy: the built-in model itself stays as it is)
        rec["verify"] = 400 + i
        out.append(recipe.to_bytes(recipe.validate(rec)))
    assert len(set(out)) == count
    return out


def test_the_number_of_different_embedded_recipes_is_limited(tmp_path):
    # Reading an embedded recipe costs far more than reading the rest of a header (it is checked part by
    # part), so a file of small frames, each with a recipe of its own, could keep the reader busy for a
    # minute and fill gigabytes before a byte is decoded.  PuffinZip writes one recipe into a file.
    limit = codec.MAX_STREAM_RECIPES
    assert limit == 64
    raws = _many_recipes(limit + 1)

    def frame(raw):                                          # a header as the encoder writes it; never decoded here
        return codec._frame_header(codec.M_RECIPE, 3, 50, 0, recipe_bytes=raw, payload_len=10) + bytes(10)

    most = b"".join(frame(raw) for raw in raws[:limit]) * 3  # the same recipes again and again: no problem
    assert len(puffinzip.info(most)) == 3 * limit
    walked = codec._walk(most, None)
    assert walked[0].recipe is walked[limit].recipe is walked[2 * limit].recipe      # read once, then shared
    assert walked[0].recipe is not walked[1].recipe
    over = most + frame(raws[limit])
    path = tmp_path / "recipes.pz"
    path.write_bytes(over)
    for call in (lambda: puffinzip.info(over), lambda: puffinzip.decompress(over),
                 lambda: puffinzip.info_file(str(path)),
                 lambda: puffinzip.decompress_file(str(path), str(tmp_path / "out"))):
        with pytest.raises(MemoryLimitError, match="more than 64 different models"):
            call()
    # whoever joined files made with many different models lifts this limit together with the other one
    assert len(puffinzip.info(over, max_frames=None)) == 3 * limit + 1
    assert len(puffinzip.info_file(str(path), max_frames=None)) == 3 * limit + 1
    # ... and real frames that share a recipe unpack as before
    data = DATA * 2
    packed = puffinzip.compress(data, recipe=recipe.from_bytes(raws[0]), block_size=4096, primer=False)
    assert [f["method"] for f in puffinzip.info(packed)] == ["model+recipe"] * 2
    assert puffinzip.decompress(packed) == data
    # a damaged recipe is still named as what it is, also when it is not the first one
    bad = frame(raws[0]) + frame(raws[1][:-1] + b"\xff")
    with pytest.raises(CorruptDataError):
        puffinzip.info(bad)


def test_a_memory_budget_for_everything_decoded_at_once(tmp_path, monkeypatch):
    # Every frame may ask for memory_limit, and with several threads several frames are decoded at once:
    # a hostile file could ask for threads x memory_limit.  memory_total bounds the sum.
    import threading
    import time

    # what a frame needs is known before it is decoded: the model's tables and its data, twice
    frame = codec._walk(_blob(preset="tiny", primer=False), None)[0]
    tables = recipe.memory_estimate(frame.recipe, frame.n, frame.shrink, validated=True)
    assert tables > 20 * frame.n and codec._frame_memory(frame) == tables + 2 * (frame.n + frame.payload_len)
    plain = codec._walk(puffinzip.compress(noise(3000, 5)), None)[0]
    fill = codec._walk(puffinzip.compress(b"\x07" * 3000), None)[0]
    assert (plain.method, fill.method) == (codec.M_STORED, codec.M_FILL)
    assert codec._frame_memory(plain) == codec._frame_memory(fill) == 3000

    # ten frames (runs of one byte, so that this test is quick without the compiled kernel too)
    data = b"".join(bytes([i]) * 4096 for i in range(10))
    src, packed, out = (str(tmp_path / name) for name in ("in", "in.pz", "out"))
    with open(src, "wb") as fh:
        fh.write(data)
    puffinzip.compress_file(src, packed, block_size=4096)
    frames = codec._walk(open(packed, "rb").read(), None)
    assert [f.method for f in frames] == [codec.M_FILL] * 10
    need = codec._frame_memory(frames[0])
    assert need == 4096

    real = codec._decode_frame
    lock = threading.Lock()
    seen = {"now": 0, "most": 0}

    def watched(*args):
        with lock:
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        try:
            time.sleep(0.03)
            return real(*args)
        finally:
            with lock:
                seen["now"] -= 1

    monkeypatch.setattr(codec, "_decode_frame", watched)

    def run(**kw):
        seen["most"] = 0
        assert puffinzip.decompress_file(packed, out, **kw) == (os.path.getsize(packed), len(data))
        with open(out, "rb") as fh:
            assert fh.read() == data
        return seen["most"]

    threads = 4 if puffinzip.HAVE_NUMBA else 1               # (without the compiled kernel one frame at a time)
    assert run(threads=4) == threads                         # no budget: as many frames as threads
    assert run(threads=4, memory_total=need) == 1            # room for one frame
    assert run(threads=4, memory_total=1) == 1               # ... and one frame is always decoded
    assert run(threads=4, memory_total=2 * need) == min(2, threads)
    assert run(threads=4, memory_total=3 * need + need // 2) == min(3, threads)
    assert run(threads=4, memory_total=100 * need) == threads
    assert run(threads=1, memory_total=100 * need) == 1
    for bad in (0, -1, True, 2.5, "3"):
        with pytest.raises(ValueError, match="memory_total"):
            puffinzip.decompress_file(packed, out, memory_total=bad)

    # a frame that fails does not leave the others running or the budget wrong: the error comes out as it is
    broken = bytearray(open(packed, "rb").read())
    broken[frames[4].end - 1] ^= 0xFF                        # the check value of the fifth frame
    with open(packed, "wb") as fh:
        fh.write(bytes(broken))
    with pytest.raises(CorruptDataError):
        puffinzip.decompress_file(packed, out, threads=4, memory_total=2 * need)
    assert seen["now"] == 0


def test_info_reports_frames():
    blob = puffinzip.compress(records(30000, 16, 7), "binary", records=16, block_size=8192, primer=True)
    frames = puffinzip.info(blob)
    assert len(frames) == 4 and sum(f["original_size"] for f in frames) == 30000
    assert frames[0]["offset"] == 0 and frames[-1]["offset"] + frames[-1]["frame_size"] == len(blob)
    assert all(f["record_length"] == 16 and f["primer"] for f in frames if f["method"] == "model")


def test_embedded_recipe_bytes_are_validated():
    rng = random.Random(8)
    good = recipe.to_bytes(presets.get("fast"))
    for _ in range(300):
        raw = bytearray(good)
        for _k in range(rng.randint(1, 4)):
            raw[rng.randrange(len(raw))] = rng.randrange(256)
        hdr = bytes([codec.MAGIC, codec.M_RECIPE]) + codec._varint(50) + codec._varint(len(raw)) + bytes(raw)
        try:
            puffinzip.decompress(hdr + noise(40, rng.random()), max_size=4096, memory_limit=64 << 20)
        except PuffinZipError:
            pass


def test_random_streams_never_crash():
    rng = random.Random(9)
    base = puffinzip.compress(text(600, 10), "tiny", primer=False)
    for i in range(1500):
        if i % 3 == 0:
            blob = bytes([codec.MAGIC]) + randbytes(rng, rng.randint(1, 60))
        elif i % 3 == 1:
            b = bytearray(base)
            for _k in range(rng.randint(1, 5)):
                b[rng.randrange(min(len(b), 12))] = rng.randrange(256)
            blob = bytes(b)
        else:
            b = bytearray(base)
            del b[rng.randrange(len(b)):][: rng.randint(1, 9)]
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
            blob = bytes(b)
        try:
            puffinzip.decompress(blob, max_size=1 << 16, memory_limit=32 << 20)
        except PuffinZipError:
            pass


def test_structured_damage_is_never_unpacked_to_wrong_data():
    """With default settings a damaged stream gives an error (or, rarely, still the right data): never other data.

    The damage is aimed at the places where it hurts: the header, the size fields, the check value and its
    length.  (A campaign of 187,000 such streams, with array bounds checks compiled in, found nothing either.)
    """
    rng = random.Random(21)
    sources = [text(700, 51), records(960, 12, 52), noise(120, 53), b"", b"\0" * 500, text(50, 54)]
    cases = []
    for data in sources:
        cases.append((data, puffinzip.compress(data, primer=False)))
        cases.append((data, puffinzip.compress(data, "tiny", primer=False)))
    big = text(5000, 55) + records(5000, 16, 56)
    cases.append((big, puffinzip.compress(big, "fast", primer=False, block_size=4096)))
    rounds = 1200 if puffinzip.HAVE_NUMBA else 60
    survived = 0
    for _ in range(rounds):
        data, blob = cases[rng.randrange(len(cases))]
        bad = bytearray(blob)
        for _step in range(rng.choice([1, 1, 2, 4])):
            kind = rng.randrange(8)
            pos = rng.randrange(len(bad)) if bad else 0
            head = rng.randrange(min(len(bad), 12)) if bad else 0
            if not bad:
                bad += bytes([rng.randrange(256)])
            elif kind == 0:
                bad[pos] ^= 1 << rng.randrange(8)
            elif kind == 1:
                bad[head] ^= 1 << rng.randrange(8)
            elif kind == 2:
                bad[head] = rng.choice([0, 1, 0x7F, 0x80, 0xFF, rng.randrange(256)])
            elif kind == 3:
                del bad[pos:pos + rng.choice([1, 2, 30])]
            elif kind == 4:
                bad[pos:pos] = randbytes(rng, rng.choice([1, 2, 8]))
            elif kind == 5:
                del bad[max(pos, 1):]
            elif kind == 6 and len(bad) > 1:
                bad[1] = (bad[1] & ~0x0C) | (rng.randrange(4) << 2)        # the length of the check value
            else:
                bad[2:3] = codec._varint(rng.choice([0, 1, 255, 65535, 1 << 20, 1 << 30, rng.randrange(1 << 31)]))
        bad = bytes(bad)
        if bad == blob:
            continue
        frames = codec._walk(blob, None)
        if len(frames) > 1 and any(bad == blob[:f.end] for f in frames[:-1]):
            continue                    # cut exactly between two frames: a valid shorter stream (see FORMAT.md)
        out = _decode_or_error(bad)
        assert out is None or out == data
        survived += out is not None
    assert survived < rounds // 20
