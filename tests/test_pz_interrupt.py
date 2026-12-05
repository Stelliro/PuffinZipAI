"""Stopping a running compression (Ctrl-C on the command line, ``puffinzip.interrupt()`` in a program).

Compiled code cannot be interrupted from outside, so the kernel looks at a
flag every few kilobytes.  These tests make sure the flag stops work quickly,
in every thread, and leaves nothing damaged behind.
"""
from __future__ import annotations

import threading

import pytest

import puffinzip
from puffinzip import codec, evolve, recipe

from pz_samples import text

pytestmark = pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="uses inputs too large for the pure-Python kernel")


@pytest.fixture(autouse=True)
def _always_allow_work_again():
    yield
    puffinzip.interrupt(False)


def test_the_flag_stops_new_calls_at_once_and_can_be_cleared():
    data = text(60000, 1)
    expect = puffinzip.compress(data)
    puffinzip.interrupt()
    with pytest.raises(KeyboardInterrupt):
        puffinzip.compress(data)
    with pytest.raises(KeyboardInterrupt):
        puffinzip.decompress(expect)
    puffinzip.interrupt(False)
    # nothing was damaged (the cache of primed models in particular): the same bytes as before
    assert puffinzip.compress(data) == expect
    assert puffinzip.decompress(expect) == data


def test_a_running_call_is_stopped_from_another_thread():
    data = text(4_000_000, 2)                      # several seconds of work if nobody stops it
    timer = threading.Timer(0.3, puffinzip.interrupt)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            puffinzip.compress(data, "text-prose", primer=False)
    finally:
        timer.cancel()


def test_worker_threads_are_stopped_too(tmp_path):
    src, dst = tmp_path / "in.txt", tmp_path / "out.pz"
    src.write_bytes(text(3_000_000, 3))
    timer = threading.Timer(0.3, puffinzip.interrupt)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            puffinzip.compress_file(str(src), str(dst), "text-prose", block_size=1 << 20, threads=2)
    finally:
        timer.cancel()
    puffinzip.interrupt(False)
    # and the same call works afterwards
    n, c = puffinzip.compress_file(str(src), str(dst), "fast", block_size=1 << 20, threads=2)
    assert n == 3_000_000 and c == dst.stat().st_size
    back = tmp_path / "back.txt"
    puffinzip.decompress_file(str(dst), str(back), threads=2)
    assert back.read_bytes() == src.read_bytes()


def test_an_interrupted_search_keeps_its_best_recipe(tmp_path, monkeypatch):
    samples = [evolve.Sample("a", text(20000, 4)), evolve.Sample("b", text(15000, 5))]
    real = evolve.mutate
    calls = []

    def mutate_then_interrupt(rec, rng, limit):
        calls.append(1)
        if len(calls) == 3:                         # the search is running: now "press Ctrl-C"
            codec.interrupt()
        return real(rec, rng, limit)

    monkeypatch.setattr(evolve, "mutate", mutate_then_interrupt)
    lines = []
    report = evolve.evolve(samples, minutes=5, workers=2, seed=1, out_dir=str(tmp_path / "out"), log=lines.append)
    assert report["interrupted"] is True
    assert any("interrupted" in line for line in lines)
    assert report["seconds"] < 60
    puffinzip.interrupt(False)
    rec = recipe.from_json((tmp_path / "out" / "best.json").read_text(encoding="utf-8"))
    data = samples[0].arr.tobytes()
    assert puffinzip.decompress(puffinzip.compress(data, recipe=rec)) == data
