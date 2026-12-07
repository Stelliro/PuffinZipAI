"""Round trips: whatever goes in must come out, for every option."""
from __future__ import annotations

import os

import numpy as np
import pytest

import puffinzip
from puffinzip import codec, presets, primer, recipe

from pz_samples import code, mixed, noise, records, text

SMALL = [
    b"", b"\x00", b"a", b"ab", b"\xff" * 2, b"\x00" * 1000, b"abc" * 500, bytes(range(256)),
    text(1), text(17), text(300), text(5000), records(999, 12), noise(1), noise(64), noise(3000),
    mixed(7000, 3), b"\n" * 300, b"line one\nline two\n" * 40, ("naïve café – ¿qué? 日本語のテキスト " * 20).encode(),
]


@pytest.mark.parametrize("i", range(len(SMALL)))
def test_auto_roundtrip_small(i):
    data = SMALL[i]
    blob = puffinzip.compress(data)
    assert puffinzip.decompress(blob) == data
    assert len(blob) <= len(data) + 8          # never noticeably larger than the input


@pytest.mark.parametrize("preset", sorted(presets.PRESET_IDS))
@pytest.mark.parametrize("kind", ["text", "records", "mixed", "noise"])
def test_every_preset(preset, kind):
    data = {"text": text(6000, 1), "records": records(6000, 16, 2), "mixed": mixed(6000, 3),
            "noise": noise(2000, 4)}[kind]
    for prim in (False, True):
        blob = puffinzip.compress(data, preset, primer=prim)
        assert puffinzip.decompress(blob) == data
        info = puffinzip.info(blob)[0]
        if info["method"] == "model":
            assert info["preset"] == preset and info["primer"] is prim


@pytest.mark.parametrize("effort", [0, 1, 2])
def test_effort_levels(effort):
    for data in (text(20000, 5), records(20000, 20, 6), code(60000)):
        blob = puffinzip.compress(data, effort=effort)
        assert puffinzip.decompress(blob) == data


@pytest.mark.parametrize("checksum", ["auto", 0, 1, 2, 4, True, False, None])
def test_checksum_options(checksum):
    data = text(3000, 7)
    blob = puffinzip.compress(data, checksum=checksum)
    if checksum == "auto":
        expect = 2
    elif checksum is True:
        expect = 4
    elif not checksum:
        expect = 0
    else:
        expect = checksum
    assert puffinzip.info(blob)[0]["check_bytes"] == expect
    # the decompressor accepts a check value of this length only if it was told to expect no more
    for min_check in (0, 1, 2, 4):
        if min_check <= expect:
            assert puffinzip.decompress(blob, min_check=min_check) == data
        else:
            with pytest.raises(puffinzip.CorruptDataError, match="min_check=%d" % expect):
                puffinzip.decompress(blob, min_check=min_check)
    if expect == 4:
        assert puffinzip.decompress(blob) == data               # the default on both sides
    for bad in (3, -1, 8, "auto", True, None):
        with pytest.raises(ValueError):
            puffinzip.decompress(blob, min_check=bad)


def test_damage_to_the_header_cannot_switch_the_check_off():
    """The length of the check value is itself stored in the (unprotected) header."""
    data = text(120, 43)
    blob = puffinzip.compress(data, primer=False)
    assert puffinzip.info(blob)[0]["check_bytes"] == 4
    accepted = 0
    for code in (0, 1, 2):                                      # 0, 1 or 2 bytes instead of 4
        bad = bytearray(blob)
        bad[1] = (bad[1] & ~0x0C) | (code << 2)
        assert puffinzip.info(bytes(bad))[0]["check_bytes"] == (0, 1, 2)[code]
        with pytest.raises(puffinzip.CorruptDataError):
            puffinzip.decompress(bytes(bad))
        try:                                                    # ... which is what makes the default necessary:
            accepted += puffinzip.decompress(bytes(bad), min_check=0) != data
        except puffinzip.CorruptDataError:
            pass
    assert accepted <= 3


def test_the_default_is_the_full_check_for_every_size(tmp_path):
    for n in (0, 1, 40, 255, 256, 5000, 70000):
        data = text(n, 9)
        assert puffinzip.info(puffinzip.compress(data))[0]["check_bytes"] == 4
        assert puffinzip.info(puffinzip.compress(data, checksum="auto"))[0]["check_bytes"] == (
            0 if n == 0 else 1 if n < 256 else 2 if n < 65536 else 4)
    src = tmp_path / "in.txt"
    src.write_bytes(text(9000, 10))
    puffinzip.compress_file(str(src), str(tmp_path / "out.pz"), block_size=4096)
    assert {f["check_bytes"] for f in puffinzip.info_file(str(tmp_path / "out.pz"))} == {4}


def test_text_compresses_well():
    data = text(60000, 8)
    blob = puffinzip.compress(data)
    import zlib
    assert len(blob) < len(zlib.compress(data, 9))


def test_fill_and_stored_frames():
    blob = puffinzip.compress(b"z" * 100000)
    assert len(blob) <= 10 and puffinzip.info(blob)[0]["method"] == "fill"
    rnd = noise(5000, 9)
    blob = puffinzip.compress(rnd)
    assert puffinzip.info(blob)[0]["method"] == "stored" and len(blob) <= len(rnd) + 8
    assert puffinzip.decompress(blob) == rnd


def test_x86_filter_roundtrip():
    data = code(150000)
    for flt in ("auto", "none", "x86"):
        blob = puffinzip.compress(data, "fast", filter=flt, primer=False)
        assert puffinzip.decompress(blob) == data
        if flt != "auto" and puffinzip.info(blob)[0]["method"] == "model":
            assert puffinzip.info(blob)[0]["filter"] == flt


def test_record_mode_detected_and_forced():
    data = records(120000, 24, 11)
    auto = puffinzip.compress(data)
    assert puffinzip.decompress(auto) == data
    assert puffinzip.info(auto)[0]["record_length"] == 24
    off = puffinzip.compress(data, records=0)
    assert puffinzip.info(off)[0]["record_length"] == 0
    assert len(auto) < len(off)
    for r in (2, 7, 24, 4096, 65535):
        blob = puffinzip.compress(data[:20000], "binary", records=r, primer=False)
        assert puffinzip.info(blob)[0]["record_length"] == r
        assert puffinzip.decompress(blob) == data[:20000]
        blob = puffinzip.compress(data[:20000], "binary", records=r, primer=True)
        assert puffinzip.decompress(blob) == data[:20000]


def test_primer_helps_small_text():
    data = b"Thank you for your message. I will get back to you as soon as possible.\n"
    with_p = puffinzip.compress(data, primer=True)
    without = puffinzip.compress(data, primer=False)
    assert puffinzip.decompress(with_p) == data and puffinzip.decompress(without) == data
    assert len(with_p) < len(without) - 10


def test_blocks_and_threads_give_identical_output():
    data = mixed(70000, 12) + text(60000, 13)
    one = puffinzip.compress(data, block_size=16384, threads=1)
    many = puffinzip.compress(data, block_size=16384, threads=4)
    assert one == many
    assert len(puffinzip.info(one)) == (len(data) + 16383) // 16384
    assert puffinzip.decompress(one) == data
    assert puffinzip.decompress(one, threads=3) == data


def test_deterministic_output():
    data = text(30000, 14)
    assert puffinzip.compress(data) == puffinzip.compress(data)


def test_input_types():
    data = text(4000, 15)
    ref = puffinzip.compress(data)
    assert puffinzip.compress(bytearray(data)) == ref
    assert puffinzip.compress(memoryview(data)) == ref
    assert puffinzip.compress(np.frombuffer(data, np.uint8)) == ref
    assert puffinzip.decompress(bytearray(ref)) == data
    assert puffinzip.decompress(memoryview(ref)) == data
    words = np.arange(1000, dtype=np.uint32)
    assert puffinzip.decompress(puffinzip.compress(words)) == words.tobytes()


def test_custom_recipe_is_embedded():
    rec = {"models": [{"ctx": [["byte", 1]]}, {"ctx": [["byte", 1], ["byte", 2]]},
                      {"ctx": [["above", 0, 2, 240], ["col"]]}, {"ctx": [["word"], ["line", 3]]}],
           "mixers": [{"ctx": [], "bit": "order"}, {"ctx": [["byte", 1]], "size": 256, "bit": "order_bitpos"}],
           "final": "order", "match": [{"minlen": 4, "bits": 16, "rate": 5}, {"minlen": 12, "bits": 16, "rate": 6}]}
    data = text(9000, 16)
    blob = puffinzip.compress(data, recipe=rec)
    info = puffinzip.info(blob)[0]
    assert info["method"] == "model+recipe" and info["preset"] == "custom recipe"
    assert puffinzip.decompress(blob) == data


def _model_memory(blob):
    f = codec._parse_frame(blob, 0, len(blob))
    return recipe.memory_estimate(f.recipe, f.n + primer.length(f.primer), f.shrink, validated=True)


def test_memory_option_shrinks_tables():
    data = text(300000, 17)
    roomy = puffinzip.compress(data, "text-prose")
    for preset in ("text-prose", "text-code", "binary-large", "fast", "tiny"):
        budget = int(codec._memory_floor(presets.get(preset), len(data) + primer.length(1)) * 1.3) + (1 << 20)
        blob = puffinzip.compress(data, preset, memory=budget)
        assert puffinzip.info(blob)[0]["table_shrink"] > 0 or preset == "tiny"
        assert _model_memory(blob) <= budget                      # the budget is kept ...
        assert puffinzip.decompress(blob, memory_limit=budget) == data      # ... so the same limit decodes it
        if preset == "text-prose":
            assert len(blob) < 1.25 * len(roomy)                    # smaller tables may cost something, not everything


def test_memory_budget_is_never_exceeded_silently():
    data = text(300000, 18)
    # a preset that cannot fit is refused with a message that says what it would need
    for preset in ("text-code", "text-prose", "binary-small", "binary-large", "fast", "text", "binary"):
        with pytest.raises(puffinzip.MemoryLimitError, match="MiB"):
            puffinzip.compress(data, preset, memory=1 << 20)
    # so is a recipe
    with pytest.raises(puffinzip.MemoryLimitError):
        puffinzip.compress(data, recipe=presets.get("text-prose"), memory=1 << 20)
    # automatic selection falls back to the model made for little memory instead
    for budget in (1 << 20, 4 << 20):
        blob = puffinzip.compress(data, memory=budget)
        assert puffinzip.info(blob)[0]["preset"] == "tiny"
        assert _model_memory(blob) <= budget
        assert puffinzip.decompress(blob, memory_limit=budget) == data
        assert len(blob) < len(data) // 3
    # several frames, several threads: the error still reaches the caller
    with pytest.raises(puffinzip.MemoryLimitError):
        puffinzip.compress(data, "text-prose", memory=1 << 20, block_size=1 << 16, threads=3)


def test_bad_arguments():
    for kwargs in ({"preset": "nope"}, {"effort": 5}, {"checksum": 3}, {"filter": "arm"}, {"records": 1},
                   {"records": 70000}, {"primer": "yes"}, {"block_size": 10}, {"memory": 5}, {"preset": 99}):
        with pytest.raises((ValueError, KeyError)):
            puffinzip.compress(b"data" * 100, **kwargs)


def test_file_api(tmp_path):
    data = mixed(90000, 18) + text(50000, 19)
    src = tmp_path / "in.bin"
    src.write_bytes(data)
    for threads, block in ((1, 1 << 20), (3, 32768)):
        dst = tmp_path / f"out{threads}.pz"
        back = tmp_path / f"back{threads}.bin"
        calls = []
        n, c = puffinzip.compress_file(str(src), str(dst), block_size=block, threads=threads,
                                       progress=lambda a, b: calls.append((a, b)))
        assert n == len(data) and c == os.path.getsize(dst) and calls and calls[-1] == (n, n)
        c2, n2 = puffinzip.decompress_file(str(dst), str(back), threads=threads)
        assert (c2, n2) == (c, n) and back.read_bytes() == data
        assert puffinzip.decompress(dst.read_bytes()) == data
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    puffinzip.compress_file(str(empty), str(tmp_path / "empty.pz"))
    puffinzip.decompress_file(str(tmp_path / "empty.pz"), str(tmp_path / "empty.back"))
    assert (tmp_path / "empty.back").read_bytes() == b""
    with pytest.raises(puffinzip.CorruptDataError):
        puffinzip.decompress_file(str(empty), str(tmp_path / "x"))


def test_file_headers_are_read_without_loading_the_file(tmp_path):
    data = mixed(60000, 21) + noise(30000, 22) + text(40000, 23)
    src = tmp_path / "in.bin"
    src.write_bytes(data)
    packed = tmp_path / "in.pz"
    puffinzip.compress_file(str(src), str(packed), block_size=8192)
    frames = puffinzip.info_file(str(packed))
    assert frames == puffinzip.info(packed.read_bytes()) and len(frames) == 16
    assert sum(f["frame_size"] for f in frames) == os.path.getsize(packed)
    with open(str(packed), "rb") as fh:
        view = codec._FileView(fh)
        blob = packed.read_bytes()
        assert len(view) == len(blob) and view[5:5] == b"" and view[len(blob) - 3:] == blob[-3:]
        for pos in (0, 1, 4095, 4096, 4097, 20000, 3, len(blob) - 1):
            assert view[pos] == blob[pos] and view[pos:pos + 5000] == blob[pos:pos + 5000]
        with pytest.raises(IndexError):
            view[len(blob)]


def test_a_file_that_shrinks_while_it_is_read_is_an_error_not_a_crash(tmp_path, monkeypatch):
    data = text(40000, 24)
    src = tmp_path / "in.txt"
    src.write_bytes(data)
    packed = tmp_path / "in.pz"
    puffinzip.compress_file(str(src), str(packed), block_size=8192)
    size = os.path.getsize(packed)
    decode = codec._decode_frame

    def cut_then_decode(buf, frame, memory_limit):
        if os.path.getsize(packed) == size:
            os.truncate(str(packed), size // 2)             # as if a drive failed in the middle of the work
        return decode(buf, frame, memory_limit)

    monkeypatch.setattr(codec, "_decode_frame", cut_then_decode)
    with pytest.raises(puffinzip.CorruptDataError, match="ended early"):
        puffinzip.decompress_file(str(packed), str(tmp_path / "back.txt"))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_the_input_may_be_a_pipe(tmp_path):
    import threading
    data = text(9000, 25)
    blob = puffinzip.compress(data)
    pipe = tmp_path / "pipe"
    os.mkfifo(str(pipe))
    writer = threading.Thread(target=lambda: pipe.write_bytes(blob))
    writer.start()
    try:
        assert puffinzip.decompress_file(str(pipe), str(tmp_path / "back.txt")) == (len(blob), len(data))
    finally:
        writer.join()
    assert (tmp_path / "back.txt").read_bytes() == data


def test_priming_in_two_steps_equals_one_pass():
    """The cached 'primed' model state must be exactly the state a single pass would reach."""
    from puffinzip import kernel, primer, recipe
    data = np.array(np.frombuffer(text(3000, 20), np.uint8))
    prim = primer.get(1)
    skip = int(prim.size)
    for name in ("tiny", "text-prose", "binary-large"):
        rec = presets.get(name)
        comp = recipe.compile_recipe(rec, data.size + skip, 0, validated=True)
        comp.P[kernel.P_SKIP] = skip
        dst = np.zeros(data.size + 64, np.uint8)
        used = codec._run(0, np.concatenate((prim, data)), data.size + skip, dst, comp, 0, dst.size)
        single = dst[:used].tobytes()
        codec._SNAPSHOTS.clear()
        fresh = codec._model_encode(data, data.size, ("p", presets.PRESET_IDS[name]), rec, 0, data.size + 64, 1, 0)
        cached = codec._model_encode(data, data.size, ("p", presets.PRESET_IDS[name]), rec, 0, data.size + 64, 1, 0)
        assert single == fresh == cached


def test_cached_primer_state_is_valid_for_other_lengths():
    """The primed model is cached per size class, not per exact length.

    A state primed while compressing one input must give byte-identical output
    for an input of another length in the same size class.
    """
    from puffinzip import codec

    for preset in ("tiny", "text-prose", "binary-large", "binary"):
        a, b = text(3000, 41), text(9000, 42)           # with the primer: 39,480 and 45,480 bytes
        codec._SNAPSHOTS.clear()
        cold = puffinzip.compress(b, preset, primer=True)
        codec._SNAPSHOTS.clear()
        puffinzip.compress(a, preset, primer=True)      # fills the cache from a different length
        warm = puffinzip.compress(b, preset, primer=True)
        assert cold == warm
        codec._SNAPSHOTS.clear()
        assert puffinzip.decompress(warm) == b          # and a decoder with an empty cache agrees
        assert puffinzip.decompress(cold) == b          # ... as does one with a warm cache


def test_candidate_presets_follow_family_size_and_effort():
    ids, limit, small = presets.PRESET_IDS, presets.TIER_LIMIT, presets.SMALL_BINARY_LIMIT
    evolved = sorted(set(ids) - {"tiny", "fast"})
    names = lambda *a, **k: [presets.PRESET_NAMES[i] for i in codec._candidate_presets(*a, **k)]
    # effort 0: exactly one model, picked by data type and size
    assert names(5000, True, 0) == names(limit + 1, True, 0) == ["text-code"]
    assert names(5000, False, 0) == ["binary-small"] and names(limit + 1, False, 0) == ["binary-large"]
    # effort 1: the suitable members of the data's own family, then the best bet of the other one
    assert names(5000, True, 1) == ["text-code", "text-prose", "binary-small"]
    assert names(limit, True, 1) == names(limit + 1, True, 1) == ["text-code", "text-prose", "binary-large"]
    assert names(5000, False, 1) == ["binary-small", "binary-large", "text-code"]
    assert names(limit + 1, False, 1) == ["binary-large", "text-code"]
    # effort 2: everything, the most promising first
    assert names(limit + 1, True, 2)[:3] == names(limit + 1, True, 1)
    for n in (1, small, limit, limit + 1):
        assert sorted(names(n, True, 2)) == sorted(names(n, False, 2)) == evolved
    # a family name restricts the choice to its members
    assert names(5000, False, 0, "text") == ["text-code"]
    assert names(5000, False, 1, "text") == names(5000, False, 2, "text") == ["text-code", "text-prose"]
    assert names(limit + 1, True, 1, "binary") == ["binary-large"]
    assert names(limit + 1, True, 2, "binary") == ["binary-large", "binary-small"]
    for n in (1, small, small + 1, limit, limit + 1, 1 << 30):
        for is_text in (True, False):
            for effort in (0, 1, 2):
                for family in (None, "text", "binary"):
                    got = codec._candidate_presets(n, is_text, effort, family)
                    assert got and len(set(got)) == len(got) and ids["tiny"] not in got and ids["fast"] not in got


def test_family_preset_picks_its_members_by_frame_size(monkeypatch):
    monkeypatch.setattr(presets, "TIER_LIMIT", 3000)
    monkeypatch.setattr(presets, "SMALL_BINARY_LIMIT", 1000)
    monkeypatch.setattr(codec, "FULL_TRIAL_LIMIT", 1000)
    small, large = text(2500, 51), text(9000, 52)
    for family, first in (("text", "text-code"), ("binary", "binary-large")):
        a = puffinzip.compress(small, family, primer=False, effort=0)
        b = puffinzip.compress(large, family, primer=False, effort=0)
        assert puffinzip.info(a)[0]["preset"] == puffinzip.info(b)[0]["preset"] == first
        assert puffinzip.decompress(a) == small and puffinzip.decompress(b) == large
    little = records(900, 12, 5)
    assert puffinzip.info(puffinzip.compress(little, "binary", primer=False, effort=0))[0]["preset"] == "binary-small"
    # with trials, only members of the family that suit the size can win; every frame decides for itself
    data = text(10000, 53)
    blob = puffinzip.compress(data, "text", primer=False, block_size=4096)
    used = [f["preset"] for f in puffinzip.info(blob)]
    assert len(used) == 3 and all(u in ("text-code", "text-prose") for u in used)
    assert puffinzip.decompress(blob) == data
    auto = puffinzip.compress(large, effort=0, primer=False)
    assert puffinzip.info(auto)[0]["preset"] == "text-code" and puffinzip.decompress(auto) == large


def test_primer_must_prove_itself_on_larger_inputs():
    """Above the size where every option is tried in full, the primer is still put to a trial."""
    n = codec.FULL_TRIAL_LIMIT + 4000
    table = records(n, 24, 3)
    default = puffinzip.compress(table)
    without = puffinzip.compress(table, primer=False)
    assert puffinzip.decompress(default) == table
    assert not puffinzip.info(default)[0]["primer"]             # the primer is text: no use for this table
    assert len(default) <= len(without)
    prose = text(n, 4)
    default = puffinzip.compress(prose)
    assert puffinzip.info(default)[0]["primer"]                 # ... but it helps text
    assert len(default) < len(puffinzip.compress(prose, primer=False))
    assert puffinzip.decompress(default) == prose
    forced = puffinzip.compress(table, primer=True)             # an explicit choice is not overruled
    assert puffinzip.info(forced)[0]["primer"] and puffinzip.decompress(forced) == table


# ---------------------------------------------------------------------------
# watching a long call
# ---------------------------------------------------------------------------

def _watched(fn, *args, **kwargs):
    """Run ``fn`` in a thread with a meter; returns its result and the fractions that were seen."""
    import threading

    meter = puffinzip.Meter()
    box = {}
    thread = threading.Thread(target=lambda: box.update(result=fn(*args, meter=meter, **kwargs)))
    seen = [meter.fraction()]
    thread.start()
    while thread.is_alive():
        seen.append(meter.fraction())
        thread.join(0.005)
    seen.append(meter.fraction())
    return box["result"], seen


@pytest.mark.parametrize("opts", [{}, {"block_size": 8192, "threads": 2}, {"effort": 2}, {"effort": 0},
                                  {"preset": "fast", "primer": True}, {"threads": 4}, {"effort": 2, "threads": 4}])
def test_a_meter_follows_the_work_and_changes_nothing(tmp_path, opts):
    data = text(60000, 31) + records(30000, 20, 32) if puffinzip.HAVE_NUMBA else text(700, 31)
    src = tmp_path / "in.bin"
    src.write_bytes(data)
    plain, watched, back = (str(tmp_path / name) for name in ("plain.pz", "watched.pz", "back.bin"))
    sizes = puffinzip.compress_file(str(src), plain, **opts)
    result, seen = _watched(puffinzip.compress_file, str(src), watched, **opts)
    assert result == sizes
    with open(plain, "rb") as a, open(watched, "rb") as b:
        assert a.read() == b.read()                         # watching must not change a single byte
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert all(later >= earlier for earlier, later in zip(seen, seen[1:]))

    result, seen = _watched(puffinzip.decompress_file, watched, back, threads=opts.get("threads", 1))
    assert result == (sizes[1], sizes[0])
    with open(back, "rb") as fh:
        assert fh.read() == data
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert all(later >= earlier for earlier, later in zip(seen, seen[1:]))


def test_a_meter_follows_trials_that_run_side_by_side(tmp_path):
    """A larger input: its models are tried on samples, several at once, and the final run of the likely winner
    starts early (and may be stopped again) - the meter must still only go forward, and the bytes stay the same."""
    if not puffinzip.HAVE_NUMBA:
        pytest.skip("too slow without the compiled kernel")
    data = text(200000, 34) + records(200000, 20, 35)
    src = tmp_path / "in.bin"
    src.write_bytes(data)
    one = str(tmp_path / "one.pz")
    sizes = puffinzip.compress_file(str(src), one, threads=1)
    for threads in (2, 4):
        out = str(tmp_path / ("t%d.pz" % threads))
        result, seen = _watched(puffinzip.compress_file, str(src), out, threads=threads)
        assert result == sizes
        with open(one, "rb") as a, open(out, "rb") as b:
            assert a.read() == b.read()
        assert seen[0] == 0.0 and seen[-1] == 1.0
        assert all(later >= earlier for earlier, later in zip(seen, seen[1:]))


def test_a_meter_sees_inside_one_block():
    """One frame, one long kernel run: the position must be visible while it runs."""
    if not puffinzip.HAVE_NUMBA:
        pytest.skip("too slow without the compiled kernel")
    arr = np.frombuffer(text(300000, 33), np.uint8).copy()
    meter = puffinzip.Meter()
    meter._begin(arr.size)
    fm = meter._frame(arr.size)
    fm.plan(arr.size)
    comp, prim, skip = codec._instantiate(None, presets.get("fast"), arr.size, 0, 0, 0)
    comp.P[codec.kernel.P_START] = 0
    fm.watch(comp.P, 0, arr.size)
    comp.P[codec.kernel.P_POS] = 150000                     # as if the kernel were half way
    assert 0.49 < meter.fraction() < 0.51
    fm.unwatch(comp.P)
    fm.tick(arr.size)
    assert 0.99 < meter.fraction() < 1.0                    # coded, but the frame is not complete yet
    fm.close()
    assert meter.fraction() == 1.0
    payload = codec._model_encode(arr, arr.size, None, presets.get("fast"), 0, arr.size)
    assert payload is not None and comp.P[codec.kernel.P_POS] == 150000   # (another run has its own block)


def test_a_meter_for_an_empty_file(tmp_path):
    src = tmp_path / "empty"
    src.write_bytes(b"")
    result, seen = _watched(puffinzip.compress_file, str(src), str(tmp_path / "empty.pz"))
    assert result[0] == 0 and seen[-1] == 1.0
    result, seen = _watched(puffinzip.decompress_file, str(tmp_path / "empty.pz"), str(tmp_path / "empty.out"))
    assert result[1] == 0 and seen[-1] == 1.0
