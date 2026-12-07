"""More threads, the same bytes.

With several threads the compressor works on several blocks at once and, inside
a block, tries the candidate models side by side (``codec._FrameEncoder`` with
``par`` > 1); the final run of the model that will most likely win starts at
once, and is stopped if the choice ends elsewhere.  None of that may change a
single byte of the output, and none of it may leave work running behind.
"""
from __future__ import annotations

import threading
import time

import pytest

import puffinzip
from puffinzip import codec

from pz_samples import code, mixed, noise, records, text

pytestmark = pytest.mark.skipif(not puffinzip.HAVE_NUMBA,
                                reason="threads only help the compiled kernel; without it they are not used")


@pytest.fixture(autouse=True)
def _always_allow_work_again():
    yield
    puffinzip.interrupt(False)


# small inputs are tried whole (up to 96 KiB), larger ones on samples; records, machine code, text that is
# primed and text that is not - each takes another way through the choice
CASES = {
    "text-small": lambda: text(50000, 1),
    "records-small": lambda: records(40000, 12, 2),
    "mixed-small": lambda: mixed(70000, 3),
    "noise": lambda: noise(30000, 4),
    "text-sampled": lambda: text(400000, 5),
    "records-sampled": lambda: records(300000, 20, 6),
    "code-sampled": lambda: code(300000),
    "text-and-records": lambda: text(200000, 7) + records(200000, 24, 8),
}


@pytest.mark.parametrize("effort", [0, 1, 2])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_output_does_not_depend_on_the_number_of_threads(case, effort):
    data = CASES[case]()
    if effort == 2 and len(data) > 100000:
        data = data[:100000]                       # (effort 2 tries every model on all of it: keep it short)
    one = puffinzip.compress(data, effort=effort, threads=1)
    assert puffinzip.decompress(one) == data
    for threads in (2, 4, 7):
        assert puffinzip.compress(data, effort=effort, threads=threads) == one, threads


def test_blocks_and_trials_share_the_threads():
    data = text(150000, 9) + records(150000, 16, 10)
    one = puffinzip.compress(data, block_size=1 << 16, threads=1)
    assert len(puffinzip.info(one)) == 5
    for threads in (3, 5, 8, 11):                  # some threads per block, and some left over for the trials
        assert puffinzip.compress(data, block_size=1 << 16, threads=threads) == one, threads


def test_no_more_models_are_at_work_than_there_are_threads(monkeypatch):
    """Every run of the kernel has a model of its own in memory: a block may not have more of them at work at the
    same moment than the threads it was given."""
    at_work = []
    lock = threading.Lock()
    most = [0]
    real = codec._run

    def counted(*args, **kwargs):
        with lock:
            at_work.append(1)
            most[0] = max(most[0], len(at_work))
        try:
            return real(*args, **kwargs)
        finally:
            with lock:
                at_work.pop()

    monkeypatch.setattr(codec, "_run", counted)
    for data in (text(60000, 11), text(300000, 12), records(200000, 12, 13)):
        for threads in (2, 3):
            most[0] = 0
            puffinzip.compress(data, effort=1, threads=threads, primer=True)
            assert 1 <= most[0] <= threads, (len(data), threads, most[0])


def test_a_run_started_ahead_that_is_not_needed_is_stopped(monkeypatch):
    """The final run of the first candidate starts before the choice is made; when another model wins, that run is
    stopped - and the result is the same as without it."""
    stopped = []
    real = codec._FrameEncoder._discard

    def watched(self, ahead):
        stopped.append(ahead)
        return real(self, ahead)

    monkeypatch.setattr(codec._FrameEncoder, "_discard", watched)
    for data in (records(300000, 20, 14), code(300000), text(100000, 15) + records(200000, 8, 16)):
        assert puffinzip.compress(data, threads=4) == puffinzip.compress(data, threads=1)
    assert stopped, "no run that was started ahead was ever stopped: this test no longer tests anything"
    assert all(a.flag[0] == 1 for a in stopped)
    assert not codec._LIVE_FLAGS                    # and no run is left over


def test_stopping_stops_every_trial(monkeypatch):
    data = text(3_000_000, 17)                      # seconds of work on any machine
    timer = threading.Timer(0.3, puffinzip.interrupt)
    timer.start()
    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            puffinzip.compress(data, threads=4)
    finally:
        timer.cancel()
    assert time.perf_counter() - t0 < 30
    deadline = time.time() + 10
    while codec._LIVE_FLAGS and time.time() < deadline:      # (a run notices the flag within 2048 bytes)
        time.sleep(0.01)
    assert not codec._LIVE_FLAGS
    puffinzip.interrupt(False)
    small = data[:200000]
    assert puffinzip.compress(small, threads=4) == puffinzip.compress(small, threads=1)
