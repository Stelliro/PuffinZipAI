"""The PuffinZip container ("frames") and the compress / decompress API.

A compressed stream is one or more *frames*.  Each frame is self-contained::

    byte 0    magic 0xD7
    byte 1    flags   bits 0-1  method: 0 stored, 1 fill, 2 model + preset, 3 model + embedded recipe
                      bits 2-3  size of the integrity check: 0, 1, 2 or 4 bytes
                      bit  4    an options byte follows the length
                      bit  5    the payload length is stored (needed when frames are concatenated)
                      bits 6-7  format version (0)
    varint    n       length of the original data
    [byte]    options bits 0-1  filter (0 none, 1 x86)
                      bits 2-3  primer (0 none, 1 general)
                      bit  4    a table-shrink byte follows
                      bit  5    a record length follows
                      bits 6-7  reserved (0)
    [byte]    shrink  1..15: every hash table is 2**shrink times smaller      (options bit 4)
    [varint]  record length 2..65535                                          (options bit 5)
    [byte]    preset id                                                       (method 2)
    [varint + bytes]  recipe                                                  (method 3)
    [varint]  payload length                                                  (flag bit 5)
    [0/1/2/4 bytes]   low-order bytes of the CRC-32 of the original data
    payload

``stored`` keeps incompressible data verbatim, ``fill`` describes a run of one
byte value, and the two model methods run the context-mixing kernel.  The
encoder always picks whichever is smallest, so the output is never more than
a few bytes larger than the input.

See ``docs/FORMAT.md`` for the complete specification.
"""
from __future__ import annotations

import os
import threading
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _jit, analysis, filters, kernel, presets, primer
from . import recipe as _recipe

MAGIC = 0xD7
FORMAT_VERSION = 0

M_STORED = 0
M_FILL = 1
M_PRESET = 2
M_RECIPE = 3
METHOD_NAMES = {M_STORED: "stored", M_FILL: "fill", M_PRESET: "model", M_RECIPE: "model+recipe"}

MAX_FRAME_SIZE = 1 << 30              # original bytes per frame
# Inputs larger than this are split into frames, which are compressed independently - on as many cores as
# there are.  Smaller blocks would keep more cores busy, but every block starts learning from scratch: on six
# large validation files of one kind each (C headers, Python sources, three programs, a tar of two Python
# installations; 43 to 107 MB) 16 MiB blocks made the result 3.1 % larger on average (from 2.0 % smaller to
# 9.0 % larger), 32 MiB blocks 2.0 %.  On mixes of unrelated files smaller blocks can win a little, because each
# part gets the model that suits it.
DEFAULT_BLOCK_SIZE = 64 << 20
# Frames a decoder accepts in one stream unless the caller says otherwise.  Every frame costs the reader a
# little time and memory before anything is decoded, and an empty frame is only a few bytes long: without a
# limit, a small hostile file could claim millions of them.  The encoder never writes more than this.
DEFAULT_MAX_FRAMES = 1 << 16
# Different embedded recipes a decoder accepts in one stream (the encoder writes one).  Every new recipe has
# to be checked before anything is decoded, which takes a few milliseconds; a hostile file could otherwise
# carry a different one in each of its frames.  The limit is lifted together with the one on frames.
MAX_STREAM_RECIPES = 64
DEFAULT_MEMORY = 512 << 20            # model memory the encoder may use per frame
MAX_RECIPE_BYTES = 4096
MAX_RECORD_LENGTH = analysis.MAX_RECORD_LENGTH
# The coder never spends less than log2(65536/65535) bits per bit, which bounds
# how much data a payload can possibly describe (used to reject absurd headers).
MAX_EXPANSION = 46000

FULL_TRIAL_LIMIT = 96 << 10           # up to this size every candidate codes the whole input
SAMPLE_MIN = 48 << 10                 # larger inputs: candidates are compared on a sample ...
SAMPLE_MAX = 256 << 10                # ... of about an eighth of the input, within these bounds
PRIMER_TRIAL = 48 << 10               # larger inputs: the primer must prove itself on this much of the start
PRIMER_LIMIT = 1 << 20                # the primer is used for inputs up to this size
RECORD_GAIN = 0.995                   # a record length must shrink the sample by at least 0.5 %
X86_DENSITY = 0.001                   # E8/E9 candidates per byte before the filter is tried
SNAPSHOT_MAX_BYTES = 24 << 20         # primed model states up to this size are cached ...
SNAPSHOT_ENTRIES = 4                  # ... this many of them

_CHECK_SIZES = (0, 1, 2, 4)


class PuffinZipError(Exception):
    """Base class for errors raised by this package."""


class CorruptDataError(PuffinZipError, ValueError):
    """The compressed data is damaged, truncated, or not PuffinZip data at all."""


class MemoryLimitError(PuffinZipError, MemoryError):
    """More model memory or output space would be needed than the caller allows."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _varint(v: int) -> bytes:
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _read_varint(buf, pos: int, end: int) -> Tuple[int, int]:
    v = 0
    shift = 0
    while True:
        if pos >= end:
            raise CorruptDataError("truncated header")
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            if b == 0 and shift:
                raise CorruptDataError("non-canonical length encoding")
            return v, pos
        shift += 7
        if shift > 28:                      # five bytes hold 35 bits, more than any field needs
            raise CorruptDataError("length field too long")


def _check_code(checksum: Union[str, int], n: int) -> int:
    if checksum == "auto":
        if n == 0:
            return 0
        if n < 256:
            return 1
        if n < 65536:
            return 2
        return 3
    if checksum is True:
        return 3
    if checksum is False or checksum is None:
        return 0
    if checksum in _CHECK_SIZES:
        return _CHECK_SIZES.index(checksum)
    raise ValueError("checksum must be 4, 2, 1 or 0 (bytes), or 'auto'")


def _frame_header(method: int, check_code: int, n: int, crc: int, *, filt: int = 0, primer_id: int = 0,
                  shrink: int = 0, reclen: int = 0, preset_id: Optional[int] = None,
                  recipe_bytes: Optional[bytes] = None, payload_len: Optional[int] = None) -> bytes:
    options = filt | (primer_id << 2) | (0x10 if shrink else 0) | (0x20 if reclen else 0)
    flags = method | (check_code << 2) | (FORMAT_VERSION << 6)
    if options:
        flags |= 0x10
    if payload_len is not None:
        flags |= 0x20
    out = bytearray((MAGIC, flags))
    out += _varint(n)
    if options:
        out.append(options)
        if shrink:
            out.append(shrink)
        if reclen:
            out += _varint(reclen)
    if method == M_PRESET:
        out.append(preset_id)
    elif method == M_RECIPE:
        out += _varint(len(recipe_bytes))
        out += recipe_bytes
    if payload_len is not None:
        out += _varint(payload_len)
    out += (crc & 0xFFFFFFFF).to_bytes(4, "little")[:_CHECK_SIZES[check_code]]
    return bytes(out)


_STOP = np.zeros(1, np.int64)           # see interrupt()
_STOP_LOCK = threading.Lock()
_LIVE_FLAGS: Dict[int, np.ndarray] = {}  # the stop flag of every kernel run in progress


def interrupt(stop: bool = True) -> None:
    """Ask every ``compress`` / ``decompress`` call running in this process to give up.

    Compiled code cannot be interrupted from outside - not even by Ctrl-C,
    which Python only notices when the kernel returns, possibly minutes
    later.  The kernel therefore looks at a flag every few kilobytes; setting
    it makes all running calls (in any thread) raise ``KeyboardInterrupt``
    within milliseconds.  The flag stays set, so calls started afterwards
    stop at once, until ``interrupt(False)`` allows work again.

    The command line uses this for Ctrl-C; a program with a "Cancel" button
    can call it from another thread.
    """
    with _STOP_LOCK:
        _STOP[0] = 1 if stop else 0
        if stop:
            # Every run has a flag of its own (so that one run can also be stopped alone, see
            # _FrameEncoder); this reaches all of them.
            for flag in _LIVE_FLAGS.values():
                flag[0] = 1


class _FrameMeter:
    """Progress of the kernel runs that together produce (or read) one frame."""

    __slots__ = ("weight", "planned", "finished", "live", "closed", "_lock")

    def __init__(self, weight: int, lock: "threading.Lock") -> None:
        self.weight = weight                 # bytes of original data in the frame
        self.planned = 0                     # bytes the kernel is expected to code for it, trial runs included
        self.finished = 0                    # ... of which belong to runs that are over
        self.live: Dict[int, Tuple[np.ndarray, int, int]] = {}    # runs in progress: (P, primer bytes, data bytes)
        self.closed = False
        self._lock = lock

    def plan(self, amount: int) -> None:
        with self._lock:
            self.planned += amount

    def tick(self, amount: int) -> None:
        """A planned run over ``amount`` bytes has ended, or turned out not to be needed."""
        with self._lock:
            self.finished += amount

    def watch(self, P: np.ndarray, skip: int, n: int) -> None:
        with self._lock:
            self.live[id(P)] = (P, skip, n)

    def unwatch(self, P: np.ndarray) -> None:
        with self._lock:
            self.live.pop(id(P), None)

    def close(self) -> None:
        """The frame is complete."""
        with self._lock:
            self.closed = True
            self.live.clear()

    def share(self) -> float:
        """Share of this frame's work that is done (the caller holds the lock)."""
        if self.closed:
            return 1.0
        if self.planned <= 0:
            return 0.0
        done = self.finished
        for P, skip, n in self.live.values():
            done += max(0, min(int(P[kernel.P_POS]) - skip, n))
        return min(0.999, done / float(self.planned))


class Meter:
    """Lets another thread see how far a ``compress_file`` or ``decompress_file`` call has got.

    The ``progress`` callback of those functions fires when a whole frame is
    finished, and a frame holds up to 64 MiB (by default) - a minute of work or more.  A
    meter looks *into* the frames that are being worked on (the kernel notes
    its position every 2048 bytes), so it can be asked at any moment::

        meter = puffinzip.Meter()
        job = threading.Thread(target=puffinzip.compress_file, args=(src, dst), kwargs={"meter": meter})
        job.start()
        while job.is_alive():
            print("%3.0f %%" % (100 * meter.fraction()))
            time.sleep(0.5)

    ``fraction()`` counts the work of the kernel, trial runs included, so it
    moves steadily and never backwards.  It reaches 1.0 only when everything
    has been coded; writing the last bytes to the file may follow.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: List[_FrameMeter] = []
        self._total = 0
        self._high = 0.0

    @property
    def total(self) -> int:
        """Bytes of original data the call is about (0 until that is known)."""
        return self._total

    def _begin(self, total: int) -> None:
        with self._lock:
            self._frames = []
            self._total = total
            self._high = 0.0

    def _frame(self, weight: int) -> _FrameMeter:
        fm = _FrameMeter(weight, self._lock)
        with self._lock:
            self._frames.append(fm)
        return fm

    def fraction(self) -> float:
        """Share of the work that is done, between 0.0 and 1.0."""
        with self._lock:
            if self._total > 0:
                done = sum(fm.weight * fm.share() for fm in self._frames)
                self._high = max(self._high, min(1.0, done / float(self._total)))
            elif self._frames and all(fm.closed for fm in self._frames):
                self._high = 1.0                    # an empty file: nothing to code, and that is done
            return self._high


def _run(mode: int, src: np.ndarray, n: int, dst: np.ndarray, comp: _recipe.Compiled,
         clen: int, dcap: int, fm: Optional[_FrameMeter] = None, skip: int = 0,
         flag: Optional[np.ndarray] = None) -> int:
    """Run the kernel once.  ``flag``: this run's stop flag (a new one if ``None``); setting
    ``flag[0]`` from another thread stops just this run, :func:`interrupt` stops all of them."""
    P = comp.P
    P[kernel.P_CLEN] = clen
    P[kernel.P_DCAP] = dcap
    P[kernel.P_POS] = P[kernel.P_START]
    if flag is None:
        flag = np.zeros(1, np.int64)
    with _STOP_LOCK:
        if _STOP[0]:
            flag[0] = 1
        _LIVE_FLAGS[id(flag)] = flag
    if fm is not None:
        fm.watch(P, skip, n - skip)
    try:
        if _jit.HAVE_NUMBA:
            result = int(kernel.cm_run(mode, src, n, dst, P, *comp.args, flag))
        else:
            # Pure-Python reference path: memoryviews hand out plain Python integers,
            # so the arithmetic is exact and identical to the compiled kernel.
            args = tuple(memoryview(a) for a in comp.args)
            result = int(kernel.cm_run(mode, memoryview(src), n, memoryview(dst), memoryview(P), *args,
                                       memoryview(flag)))
    finally:
        with _STOP_LOCK:
            _LIVE_FLAGS.pop(id(flag), None)
        if fm is not None:
            fm.unwatch(P)
    if result == -2:
        raise KeyboardInterrupt("puffinzip: stopped on request")
    return result


def _x86(buf: np.ndarray, n: int, decode: int) -> int:
    if _jit.HAVE_NUMBA:
        return int(filters.x86_transform(buf, n, decode))
    return int(filters.x86_transform(memoryview(buf), n, decode))


def _x86_count(buf: np.ndarray, n: int) -> int:
    if _jit.HAVE_NUMBA:
        return int(filters.x86_candidates(buf, n))
    return int(filters.x86_candidates(memoryview(buf), n))


# ---------------------------------------------------------------------------
# building a model (optionally one that has already read the primer)
# ---------------------------------------------------------------------------

_SNAP_LOCK = threading.Lock()
_SNAPSHOTS: "OrderedDict[Any, Tuple[np.ndarray, ...]]" = OrderedDict()


def _instantiate(key: Any, rec: Dict[str, Any], n: int, shrink: int, primer_id: int,
                 reclen: int, flag: Optional[np.ndarray] = None) -> Tuple[_recipe.Compiled, np.ndarray, int]:
    """Fresh model state for ``n`` data bytes, already trained on the primer if one is used.

    Training on the primer is deterministic, so its result can be cached and
    copied instead of recomputed (``key`` identifies the recipe; ``None``
    disables the cache).  ``flag``: see :func:`_run`.
    """
    prim = primer.get(primer_id)
    skip = int(prim.size)
    total = n + skip
    comp = _recipe.compile_recipe(rec, total, shrink, validated=True, memory_limit=None)
    P = comp.P
    P[kernel.P_START] = 0
    P[kernel.P_SKIP] = skip
    P[kernel.P_RECLEN] = reclen
    if skip:
        ck = None
        if key is not None and comp.memory <= SNAPSHOT_MAX_BYTES:
            # (the record length does not influence how the primer itself is read)
            ck = (key, primer_id, shrink, _recipe._ceil_log2(total))
        snap = None
        if ck is not None:
            with _SNAP_LOCK:
                snap = _SNAPSHOTS.get(ck)
                if snap is not None:
                    _SNAPSHOTS.move_to_end(ck)
        if snap is not None:
            for a, saved in zip(comp.state(), snap):
                a[...] = saved
        else:
            _run(0, prim, skip, np.zeros(1, np.uint8), comp, 0, 0, flag=flag)    # learn only: nothing is coded
            if ck is not None:
                saved_state = tuple(a.copy() for a in comp.state())
                with _SNAP_LOCK:
                    _SNAPSHOTS[ck] = saved_state
                    while len(_SNAPSHOTS) > SNAPSHOT_ENTRIES:
                        _SNAPSHOTS.popitem(last=False)
        P[kernel.P_START] = skip
    return comp, prim, skip


def _model_encode(arr: np.ndarray, n: int, key: Any, rec: Dict[str, Any], shrink: int, dcap: int,
                  primer_id: int = 0, reclen: int = 0, fm: Optional[_FrameMeter] = None,
                  flag: Optional[np.ndarray] = None) -> Optional[bytes]:
    """Run the kernel; ``None`` if the result would not fit into ``dcap`` bytes.  ``flag``: see :func:`_run`."""
    if dcap <= 0:
        return None
    comp, prim, skip = _instantiate(key, rec, n, shrink, primer_id, reclen, flag)
    src = arr if skip == 0 else np.concatenate((prim, arr[:n]))
    dst = np.zeros(dcap, np.uint8)
    used = _run(0, src, n + skip, dst, comp, 0, dcap, fm, skip, flag)
    if used < 0:
        return None
    return dst[:used].tobytes()


def _pick_shrink(rec: Dict[str, Any], n: int, memory: int) -> Optional[int]:
    """Smallest table shrink with which the model for ``n`` bytes fits into ``memory``.

    ``None`` if it cannot fit at all: only the hashed tables shrink, and every
    recipe has a part (mixer weights, refinement tables, direct models) that
    does not.
    """
    for shrink in range(_recipe.MAX_SHRINK + 1):
        if _recipe.memory_estimate(rec, n, shrink, validated=True) <= memory:
            return shrink
    return None


def _memory_floor(rec: Dict[str, Any], n: int) -> int:
    """Model memory that ``rec`` needs for ``n`` bytes even with the smallest tables."""
    return _recipe.memory_estimate(rec, n, _recipe.MAX_SHRINK, validated=True)


looks_like_text = analysis.looks_like_text


# ---------------------------------------------------------------------------
# encoding one frame
# ---------------------------------------------------------------------------

class _Options:
    __slots__ = ("preset_id", "family", "recipe", "recipe_bytes", "effort", "checksum", "memory", "filter",
                 "records", "primer")

    def __init__(self, preset, recipe, effort, checksum, memory, filter, records, primer_opt):
        self.preset_id = None
        self.family = None
        self.recipe = None
        self.recipe_bytes = None
        if recipe is not None:
            self.recipe = _recipe.validate(recipe)
            self.recipe_bytes = _recipe.to_bytes(self.recipe)
            if len(self.recipe_bytes) > MAX_RECIPE_BYTES:
                raise _recipe.RecipeError("recipe too large to embed")
        elif preset == "auto" or preset is None:
            pass
        elif isinstance(preset, str):
            if preset in presets.FAMILIES:
                self.family = preset            # the member is chosen per frame, by its size
            elif preset in presets.PRESET_IDS:
                self.preset_id = presets.PRESET_IDS[preset]
            else:
                raise ValueError(f"unknown preset {preset!r}; choose from {['auto'] + presets.ALL_NAMES}")
        else:
            if isinstance(preset, bool) or preset not in presets.PRESETS:
                raise ValueError(f"unknown preset id {preset!r}")
            self.preset_id = int(preset)
        if isinstance(effort, bool) or effort not in (0, 1, 2):
            raise ValueError("effort must be 0 (quick), 1 (normal) or 2 (thorough)")
        self.effort = effort
        _check_code(checksum, 1)            # validates the argument
        self.checksum = checksum
        if isinstance(memory, bool) or not isinstance(memory, int) or memory < (1 << 20):
            raise ValueError("memory must be a number of bytes (at least 1 MiB)")
        self.memory = memory
        if filter not in ("auto", "none", "x86"):
            raise ValueError("filter must be 'auto', 'none' or 'x86'")
        self.filter = filter
        if records != "auto":
            if isinstance(records, bool) or not isinstance(records, int) or \
                    not (records == 0 or 2 <= records <= MAX_RECORD_LENGTH):
                raise ValueError("records must be 'auto', 0 (none) or a record length of 2..%d"
                                 % MAX_RECORD_LENGTH)
        self.records = records
        if primer_opt not in ("auto", True, False):
            raise ValueError("primer must be 'auto', True or False")
        self.primer = primer_opt

    def key(self, pid: Optional[int]) -> Any:
        return ("p", pid) if pid is not None else ("r", self.recipe_bytes)


def _sample(arr: np.ndarray, n: int, size: int, align: int = 1) -> np.ndarray:
    """Three evenly spaced chunks (starting on record boundaries) totalling about ``size`` bytes."""
    if n <= size:
        return arr[:n]
    chunk = size // 3
    if align > 1:
        if chunk < align:
            return arr[:size]
        chunk -= chunk % align
    step = (n - chunk) // 2
    parts = []
    for i in range(3):
        start = i * step
        start -= start % align
        parts.append(arr[start:start + chunk])
    return np.concatenate(parts)


def _candidate_presets(n: int, text: bool, effort: int, family: Optional[str] = None) -> List[int]:
    """Presets worth trying for an ``n``-byte input, the most likely winner first.

    ``presets.candidates`` knows which members of a family suit which input
    size.  Effort 0 takes the first one untested; effort 1 tries those of the
    data's own family plus the best bet of the other family; effort 2 tries
    every member of every family allowed.
    """
    mine, other = ("text", "binary") if text else ("binary", "text")
    if family is not None:
        names = presets.candidates(family, n)
        rest = [m for m in presets.FAMILIES[family] if m not in names]
    else:
        names = presets.candidates(mine, n)
        others = presets.candidates(other, n)
        rest = others[1:] + [m for f in (mine, other) for m in presets.FAMILIES[f] if m not in names + others]
        names = names + others[:1]
    if effort == 0:
        names = names[:1]
    elif effort >= 2:
        names = names + rest
    return [presets.PRESET_IDS[name] for name in names]


# A configuration is (preset id or None, recipe, use x86 filter, primer id, record length).
_Config = Tuple[Optional[int], Dict[str, Any], bool, int, int]


class _Ahead:
    """A kernel run started before the choice in :meth:`_FrameEncoder.run` asks for it."""

    __slots__ = ("future", "flag", "speculative", "amount")

    def __init__(self, future: Any, flag: np.ndarray, speculative: bool, amount: int) -> None:
        self.future = future
        self.flag = flag                  # setting flag[0] stops the run (it is not needed after all)
        self.speculative = speculative    # a guess: the choice may never ask for it
        self.amount = amount              # bytes it codes (for the progress meter)


class _FrameEncoder:
    """Finds a good configuration for one block of data and codes it.

    Choosing means trying: several models are run on a sample of the data (or,
    for a small input, on all of it), and the smallest result decides.  With
    ``par`` > 1 those runs are started *ahead* on ``par`` threads, side by side,
    while the choice itself stays the same code, which asks for one result after
    the other.  An answer that was worked out ahead was computed without the size
    limit that the choice would have given the run (a limit only lets a run give
    up early, when it can no longer win), and the limit is applied afterwards.
    That gives exactly the same answer, so the output does not depend on the
    number of threads.  The final run of the configuration that will most likely
    be chosen is started at once as well; if the choice ends elsewhere, that run
    is stopped and the right one is made.
    """

    def __init__(self, arr: np.ndarray, n: int, crc: int, check: int, opts: _Options, with_len: bool,
                 stored_total: int, fm: Optional[_FrameMeter] = None, par: int = 1):
        self.arr = arr
        self.n = n
        self.crc = crc
        self.check = check
        self.opts = opts
        self.with_len = with_len
        self.stored_total = stored_total
        self.fm = fm                               # progress is reported here, if anyone is watching
        self.best: Optional[bytes] = None          # smallest complete frame found so far
        self._filtered: Optional[np.ndarray] = None
        # (threads only help the compiled kernel, which runs without holding the GIL)
        self.par = max(1, int(par)) if _jit.HAVE_NUMBA else 1
        self._pool: Optional[ThreadPoolExecutor] = None
        self._ahead: Dict[Any, _Ahead] = {}

    def source(self, x86: bool) -> np.ndarray:
        if not x86:
            return self.arr
        if self._filtered is None:
            self._filtered = self.arr.copy()
            _x86(self._filtered, self.n, 0)
        return self._filtered

    def header(self, cfg: _Config, shrink: int, payload_len: int) -> bytes:
        pid, _rec, x86, prim, reclen = cfg
        return _frame_header(M_PRESET if pid is not None else M_RECIPE, self.check, self.n, self.crc,
                             filt=filters.FILTER_X86 if x86 else 0, primer_id=prim, shrink=shrink, reclen=reclen,
                             preset_id=pid, recipe_bytes=self.opts.recipe_bytes if pid is None else None,
                             payload_len=payload_len if self.with_len else None)

    def _tick(self, amount: int) -> None:
        if self.fm is not None:
            self.fm.tick(amount)

    # ---- runs started ahead ---------------------------------------------------------------

    def _full_key(self, cfg: _Config) -> Any:
        pid, _rec, x86, prim, reclen = cfg
        return ("full", self.opts.key(pid), x86, prim, reclen)

    def _sample_key(self, cfg: _Config, tag: Any, prim: int) -> Any:
        pid, _rec, _x86_, _prim, reclen = cfg
        return ("sample", self.opts.key(pid), reclen, tag, prim)

    def _free(self) -> int:
        """Threads not busy with a run that was started ahead and is not finished yet."""
        return self.par - sum(1 for a in self._ahead.values() if not a.future.done())

    def _start(self, key: Any, work: Callable[..., Any], args: Tuple[Any, ...], amount: int,
               speculative: bool) -> None:
        if self._pool is None or key in self._ahead:
            return
        flag = np.zeros(1, np.int64)
        if speculative and self.fm is not None:
            self.fm.plan(amount)                  # not part of the plan: the choice may never need it
        self._ahead[key] = _Ahead(self._pool.submit(work, *args, flag), flag, speculative, amount)

    def _take(self, key: Any) -> Optional[_Ahead]:
        return self._ahead.pop(key, None)

    def _settle(self, ahead: _Ahead) -> None:
        """The choice has used the result of ``ahead`` in place of a run of its own."""
        if ahead.speculative:
            self._tick(ahead.amount)              # it stands for a planned run, which is therefore done

    def _discard(self, ahead: _Ahead) -> None:
        """Stop a run started ahead whose result is not needed."""
        ahead.flag[0] = 1
        if ahead.future.cancel():
            self._tick(ahead.amount)              # it never started; a started one counts itself when it ends

    def _drop(self, keep: Any = None) -> None:
        """Stop and forget every run started ahead (except ``keep``): none of them will be needed.

        Waits until they have stopped (within a few thousand bytes each), so that the run that comes next
        never shares the memory with them: no more than ``par`` models are in memory at once.
        """
        dropped = []
        for key in list(self._ahead):
            if key != keep:
                ahead = self._ahead.pop(key)
                self._discard(ahead)
                dropped.append(ahead.future)
        for fut in dropped:
            if not fut.cancelled():
                fut.exception()                   # (waits; what a stopped run raised does not matter)

    def ahead_full(self, cfgs: List[_Config], speculative: bool = False) -> None:
        """Start coding everything with each of ``cfgs`` (see :meth:`full`)."""
        for cfg in cfgs:
            pid, rec, x86, prim, reclen = cfg
            if speculative and self._free() <= 0:
                return
            shrink = _pick_shrink(rec, self.n + primer.length(prim), self.opts.memory)
            if shrink is None:
                continue                          # full() turns it down without a run
            # the most room the run could ever be given (no frame found yet)
            dcap = min(self.n, self.stored_total - 1 - len(self.header(cfg, shrink, self.n)))
            self._start(self._full_key(cfg), self._work_full, (cfg, self.source(x86), shrink, dcap),
                        self.n, speculative)

    def _work_full(self, cfg: _Config, src: np.ndarray, shrink: int, dcap: int, flag: np.ndarray) -> Optional[bytes]:
        pid, rec, _x86_, prim, reclen = cfg
        try:
            return _model_encode(src, self.n, self.opts.key(pid), rec, shrink, dcap, prim, reclen, self.fm, flag)
        finally:
            self._tick(self.n)

    def ahead_sampled(self, items: List[Tuple[_Config, np.ndarray, Any, int]], speculative: bool = False) -> None:
        """Start the sample runs ``(cfg, sample, tag, prim)`` (see :meth:`sampled`)."""
        for cfg, samp, tag, prim in items:
            if speculative and self._free() <= 0:
                return
            sn = int(samp.size)
            shrink = _pick_shrink(cfg[1], sn + primer.length(prim), self.opts.memory)
            if shrink is None:
                continue
            self._start(self._sample_key(cfg, tag, prim), self._work_sample, (cfg, samp, prim, shrink),
                        sn, speculative)

    def _work_sample(self, cfg: _Config, samp: np.ndarray, prim: int, shrink: int,
                     flag: np.ndarray) -> Optional[int]:
        pid, rec, _x86_, _prim, reclen = cfg
        sn = int(samp.size)
        try:
            payload = _model_encode(samp, sn, self.opts.key(pid) if prim else None, rec, shrink, sn,
                                    prim, reclen, self.fm, flag)
            return len(payload) if payload is not None else None
        finally:
            self._tick(sn)

    # ---- the runs the choice asks for -------------------------------------------------------

    def full(self, cfg: _Config) -> bool:
        """Code everything with ``cfg``; keep the frame if it is the smallest so far."""
        ahead = self._take(self._full_key(cfg))
        try:
            pid, rec, x86, prim, reclen = cfg
            shrink = _pick_shrink(rec, self.n + primer.length(prim), self.opts.memory)
            if shrink is None:
                return False
            limit = (len(self.best) if self.best is not None else self.stored_total) - 1
            dcap = min(self.n, limit - len(self.header(cfg, shrink, self.n)))
            if ahead is not None:
                payload = ahead.future.result()
                self._settle(ahead)
                if dcap <= 0 or payload is None or len(payload) > dcap:
                    payload = None                # what a run with the limit ``dcap`` would have said
            else:
                payload = _model_encode(self.source(x86), self.n, self.opts.key(pid), rec, shrink, dcap, prim,
                                        reclen, self.fm)
            if payload is None:
                return False
            frame = self.header(cfg, shrink, len(payload)) + payload
            if len(frame) > limit:
                return False
            self.best = frame
            return True
        finally:
            if ahead is None:
                self._tick(self.n)

    def sampled(self, cfg: _Config, samp: np.ndarray, cap: int, prim: int = 0, tag: Any = None) -> Optional[int]:
        """Payload size of ``cfg`` on a sample, or ``None`` if above ``cap``.

        Samples are coded without the primer unless ``prim`` says otherwise
        (the primer in ``cfg`` is what the final run will use).  ``tag`` names
        the sample, so that a run started ahead on it can be found.
        """
        pid, rec, _x86_, _prim, reclen = cfg
        sn = int(samp.size)
        ahead = self._take(self._sample_key(cfg, tag, prim)) if tag is not None else None
        try:
            shrink = _pick_shrink(rec, sn + primer.length(prim), self.opts.memory)
            if shrink is None:
                return None
            if ahead is not None:
                size = ahead.future.result()
                self._settle(ahead)
                room = min(sn, cap)
                return size if (room > 0 and size is not None and size <= room) else None
            payload = _model_encode(samp, sn, self.opts.key(pid) if prim else None, rec, shrink, min(sn, cap),
                                    prim, reclen, self.fm)
            return len(payload) if payload is not None else None
        finally:
            if ahead is None:
                self._tick(sn)

    def candidates(self, text: bool, total: int) -> List[Tuple[Optional[int], Dict[str, Any]]]:
        """The models to try, all of which fit into the memory budget."""
        o = self.opts

        def fits(rec: Dict[str, Any]) -> bool:
            return _pick_shrink(rec, total, o.memory) is not None

        def too_big(what: str, rec: Dict[str, Any]) -> MemoryLimitError:
            return MemoryLimitError(
                "%s needs at least %.1f MiB of model memory for this input, but only %.1f MiB are allowed "
                "(option 'memory'); allow more, or use the preset 'tiny'"
                % (what, _memory_floor(rec, total) / 2.0 ** 20, o.memory / 2.0 ** 20))

        if o.recipe is not None:
            if not fits(o.recipe):
                raise too_big("this recipe", o.recipe)
            return [(None, o.recipe)]
        if o.preset_id is not None:
            rec = presets.PRESETS[o.preset_id]
            if not fits(rec):
                raise too_big("the preset %r" % presets.PRESET_NAMES[o.preset_id], rec)
            return [(o.preset_id, rec)]
        ids = _candidate_presets(self.n, text, o.effort, o.family)
        cands = [(pid, presets.PRESETS[pid]) for pid in ids if fits(presets.PRESETS[pid])]
        if not cands:
            if o.family is not None:
                raise too_big("the preset family %r" % o.family, presets.PRESETS[ids[0]])
            tiny = presets.PRESET_IDS["tiny"]            # the one model made for very little memory
            if not fits(presets.PRESETS[tiny]):
                raise too_big("even the smallest model", presets.PRESETS[tiny])
            cands = [(tiny, presets.PRESETS[tiny])]
        return cands

    def run(self) -> Optional[bytes]:
        if self.par <= 1:
            return self._choose()
        self._pool = ThreadPoolExecutor(max_workers=self.par)
        try:
            return self._choose()
        finally:
            self._drop()
            self._pool.shutdown(wait=True)        # (stopped runs end within milliseconds)
            self._pool = None

    def _choose(self) -> Optional[bytes]:
        o = self.opts
        n = self.n
        arr = self.arr
        text = analysis.looks_like_text(arr)
        if o.primer == "auto":
            # (without the compiled kernel, reading the primer alone would take several seconds)
            prim = 1 if (n <= PRIMER_LIMIT and _jit.HAVE_NUMBA) else 0
        else:
            prim = 1 if o.primer else 0
        cands = self.candidates(text, n + primer.length(prim))

        want_x86 = o.filter == "x86" or (o.filter == "auto" and n >= 4096
                                         and _x86_count(arr, n) >= n * X86_DENSITY)
        toggle_x86 = want_x86 and o.filter == "auto" and o.effort >= 1
        reclen = 0
        rec_cands: List[int] = []
        if o.records == "auto":
            if o.effort >= 1 and not text and n >= 256:
                rec_cands = analysis.record_candidates(arr, n)
        else:
            reclen = o.records

        def with_records(cur: _Config, r: int) -> List[_Config]:
            # a record length changes which model is best, so every candidate gets another go
            return [(pid, rec, cur[2], cur[3], r) for pid, rec in cands]

        small = o.effort >= 2 or n <= FULL_TRIAL_LIMIT
        retry_plain = o.primer == "auto" and prim != 0 and o.effort >= 1    # is the primer worth it?  (see below)
        if small or (len(cands) == 1 and not toggle_x86 and not rec_cands):
            # ---- every candidate codes everything; the best complete frame wins
            if self.fm is not None:
                self.fm.plan(n * (len(cands) + (1 if toggle_x86 else 0) + len(rec_cands) * len(cands)
                                  + (1 if small and retry_plain else 0)))
            first = [(pid, rec, want_x86, prim, reclen) for pid, rec in cands]
            self.ahead_full(first)
            # threads to spare: guess that the first candidate stays the best and start its next step
            if toggle_x86:
                self.ahead_full([(first[0][0], first[0][1], not want_x86, prim, reclen)], speculative=True)
            elif small and retry_plain and not rec_cands:
                self.ahead_full([(first[0][0], first[0][1], want_x86, 0, reclen)], speculative=True)
            cur: Optional[_Config] = None
            for cfg in first:
                if self.full(cfg) or cur is None:
                    cur = cfg
            if toggle_x86:
                cfg = (cur[0], cur[1], not cur[2], cur[3], cur[4])
                self.ahead_full([cfg])
                if self.full(cfg):
                    cur = cfg
            for r in rec_cands:
                cfgs = with_records(cur, r)
                self.ahead_full(cfgs)
                for cfg in cfgs:
                    if self.full(cfg):
                        cur = cfg
            if small and retry_plain:
                cfg = (cur[0], cur[1], cur[2], 0, cur[4])
                self.ahead_full([cfg])
                if self.full(cfg):
                    cur = cfg
            return self.best

        # ---- compare the candidates on a sample, then code everything once
        align = rec_cands[0] if rec_cands else 1
        size = min(max(SAMPLE_MIN, n // 8), SAMPLE_MAX)
        samples: Dict[bool, np.ndarray] = {}

        def samp(x86: bool) -> np.ndarray:
            if x86 not in samples:
                samples[x86] = _sample(self.source(x86), n, size, align)
            return samples[x86]

        best_cfg: _Config = (cands[0][0], cands[0][1], want_x86, prim, reclen)
        best_score = int(samp(want_x86).size) + 1
        if self.fm is not None:
            trials = len(cands) + (1 if toggle_x86 else 0) + (len(cands) if rec_cands else 0)
            self.fm.plan(trials * (best_score - 1) + (2 * min(n, PRIMER_TRIAL) if retry_plain else 0) + n)

        def heads(cfg: _Config) -> List[Tuple[_Config, np.ndarray, Any, int]]:
            # the two primer trials below: the start of the input without and with the primer
            head = self.source(cfg[2])[:min(n, PRIMER_TRIAL)]
            return [(cfg, head, ("head", cfg[2]), 0), (cfg, head, ("head", cfg[2]), cfg[3])]

        first = [(pid, rec, want_x86, prim, reclen) for pid, rec in cands]
        self.ahead_sampled([(cfg, samp(want_x86), ("sample", want_x86), 0) for cfg in first])
        # threads to spare: guess that the first candidate wins and start its final run (and, when
        # nothing else can change the choice, its primer trials) right away
        self.ahead_full([best_cfg], speculative=True)
        if retry_plain and not toggle_x86 and not rec_cands:
            self.ahead_sampled(heads(best_cfg), speculative=True)
        for cfg in first:
            sc = self.sampled(cfg, samp(want_x86), best_score - 1, tag=("sample", want_x86))
            if sc is not None:
                best_cfg, best_score = cfg, sc
        if toggle_x86:
            cfg = (best_cfg[0], best_cfg[1], not best_cfg[2], best_cfg[3], best_cfg[4])
            self.ahead_sampled([(cfg, samp(cfg[2]), ("sample", cfg[2]), 0)])
            sc = self.sampled(cfg, samp(cfg[2]), best_score - 1, tag=("sample", cfg[2]))
            if sc is not None:
                best_cfg, best_score = cfg, sc
        if rec_cands:
            cfgs = with_records(best_cfg, rec_cands[0])
            self.ahead_sampled([(cfg, samp(cfg[2]), ("sample", cfg[2]), 0) for cfg in cfgs])
            for cfg in cfgs:
                sc = self.sampled(cfg, samp(cfg[2]), int(best_score * RECORD_GAIN), tag=("sample", cfg[2]))
                if sc is not None:
                    best_cfg, best_score = cfg, sc
        if retry_plain:
            # The primer is text and source code; on other kinds of data it can cost space.  Its effect is
            # concentrated at the start, so the first part of the input shows whether it pays.
            (_c, head, tag, _p), second = heads(best_cfg)
            self.ahead_sampled([(_c, head, tag, _p), second])
            plain = self.sampled(best_cfg, head, int(head.size), tag=tag)
            if plain is None:
                ahead = self._take(self._sample_key(best_cfg, tag, best_cfg[3]))
                if ahead is None:
                    self._tick(int(head.size))         # the second trial is not needed
                else:
                    self._discard(ahead)
            elif self.sampled(best_cfg, head, plain - 1, prim=best_cfg[3], tag=tag) is None:
                best_cfg = (best_cfg[0], best_cfg[1], best_cfg[2], 0, best_cfg[4])
        self._drop(keep=self._full_key(best_cfg))      # guesses that missed: stop them now
        self.full(best_cfg)
        return self.best


def _encode_frame(data, opts: _Options, with_len: bool, fm: Optional[_FrameMeter] = None, par: int = 1) -> bytes:
    """One frame for ``data``; ``par`` threads may work on it (the result is the same with any number)."""
    frame = _frame_for(data, opts, with_len, fm, par)
    if fm is not None:
        fm.close()
    return frame


def _frame_for(data, opts: _Options, with_len: bool, fm: Optional[_FrameMeter], par: int = 1) -> bytes:
    n = len(data)
    if n > MAX_FRAME_SIZE:
        raise ValueError("frame too large")
    crc = zlib.crc32(data) & 0xFFFFFFFF
    check = _check_code(opts.checksum, n)
    if n == 0:
        return _frame_header(M_STORED, check, 0, crc, payload_len=0 if with_len else None)

    view = np.frombuffer(data, np.uint8)
    first = int(view[0])
    if n >= 2 and bool((view[:64] == first).all()) and bool((view == first).all()):
        return _frame_header(M_FILL, check, n, crc, payload_len=1 if with_len else None) + bytes((first,))

    stored_hdr = _frame_header(M_STORED, check, n, crc, payload_len=n if with_len else None)
    arr = np.array(view)                      # private, writable copy for the kernel
    frame = _FrameEncoder(arr, n, crc, check, opts, with_len, len(stored_hdr) + n, fm, par).run()
    return frame if frame is not None else stored_hdr + bytes(data)


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------

class FrameInfo:
    """Parsed header of one frame."""

    __slots__ = ("offset", "method", "check_code", "n", "filter", "primer", "shrink", "reclen", "preset_id",
                 "recipe", "key", "payload_offset", "payload_len", "has_len", "crc_bytes", "end")

    def as_dict(self) -> Dict[str, Any]:
        d = {
            "offset": self.offset,
            "method": METHOD_NAMES[self.method],
            "original_size": self.n,
            "frame_size": self.end - self.offset,
            "payload_size": self.payload_len,
            "check_bytes": _CHECK_SIZES[self.check_code],
            "filter": filters.FILTER_NAMES.get(self.filter, "?"),
            "primer": bool(self.primer),
            "record_length": self.reclen,
            "table_shrink": self.shrink,
        }
        if self.method == M_PRESET:
            d["preset"] = presets.PRESET_NAMES[self.preset_id]
        elif self.method == M_RECIPE:
            d["preset"] = "custom recipe"
        return d


def _parse_frame(buf, pos: int, end: int, recipes: Optional[Dict[bytes, Tuple[bytes, Dict[str, Any]]]] = None,
                 max_recipes: Optional[int] = None) -> FrameInfo:
    """Read the header of the frame at ``pos``.

    ``recipes`` collects the embedded recipes of a stream, so that frames with the same recipe share one
    parsed copy (and the work of checking it is done once); ``max_recipes`` limits how many different ones
    are accepted.
    """
    f = FrameInfo()
    f.offset = pos
    if end - pos < 3:
        raise CorruptDataError("truncated frame header")
    if buf[pos] != MAGIC:
        raise CorruptDataError("not PuffinZip data (bad magic byte)")
    flags = buf[pos + 1]
    pos += 2
    if flags >> 6 != FORMAT_VERSION:
        raise CorruptDataError("unsupported format version %d (written by a newer PuffinZip?)" % (flags >> 6))
    f.method = flags & 3
    f.check_code = (flags >> 2) & 3
    f.has_len = bool(flags & 0x20)
    f.n, pos = _read_varint(buf, pos, end)
    if f.n > MAX_FRAME_SIZE:
        raise CorruptDataError("frame claims an impossible size")
    f.filter = 0
    f.primer = 0
    f.shrink = 0
    f.reclen = 0
    f.preset_id = None
    f.recipe = None
    f.key = None
    if flags & 0x10:
        if f.method in (M_STORED, M_FILL):
            raise CorruptDataError("invalid frame flags")
        if pos >= end:
            raise CorruptDataError("truncated frame header")
        options = buf[pos]
        pos += 1
        if options == 0 or options & 0xC0:
            raise CorruptDataError("invalid frame options (written by a newer PuffinZip?)")
        f.filter = options & 3
        f.primer = (options >> 2) & 3
        if f.filter not in filters.FILTER_NAMES:
            raise CorruptDataError("unknown filter %d (written by a newer PuffinZip?)" % f.filter)
        if f.primer and f.primer not in primer.PRIMERS:
            raise CorruptDataError("unknown primer %d (written by a newer PuffinZip?)" % f.primer)
        if options & 0x10:
            if pos >= end:
                raise CorruptDataError("truncated frame header")
            f.shrink = buf[pos]
            pos += 1
            if not (1 <= f.shrink <= _recipe.MAX_SHRINK):
                raise CorruptDataError("invalid table shrink value")
        if options & 0x20:
            f.reclen, pos = _read_varint(buf, pos, end)
            if not (2 <= f.reclen <= MAX_RECORD_LENGTH):
                raise CorruptDataError("invalid record length")
    if f.method == M_PRESET:
        if pos >= end:
            raise CorruptDataError("truncated frame header")
        f.preset_id = buf[pos]
        pos += 1
        if f.preset_id not in presets.PRESETS:
            raise CorruptDataError("unknown preset %d (written by a newer PuffinZip?)" % f.preset_id)
        f.recipe = presets.PRESETS[f.preset_id]
        f.key = ("p", f.preset_id)
    elif f.method == M_RECIPE:
        rlen, pos = _read_varint(buf, pos, end)
        if rlen > MAX_RECIPE_BYTES or rlen > end - pos:
            raise CorruptDataError("bad embedded recipe")
        raw = bytes(buf[pos:pos + rlen])
        known = recipes.get(raw) if recipes is not None else None
        if known is None:
            if recipes is not None and max_recipes is not None and len(recipes) >= max_recipes:
                raise MemoryLimitError(
                    "the data carries more than %d different models of its own. PuffinZip writes one into a "
                    "file, so this is damaged or hostile data - unless many files that were compressed with "
                    "different models were joined into one: then lift the limits with max_frames=None "
                    "(command line: --max-frames 0)" % max_recipes)
            try:
                known = (raw, _recipe.from_bytes(raw))
            except _recipe.RecipeError as exc:
                raise CorruptDataError("bad embedded recipe: %s" % exc) from None
            if recipes is not None:
                recipes[raw] = known
        f.key = ("r", known[0])
        f.recipe = known[1]
        pos += rlen
    if f.has_len:
        f.payload_len, pos = _read_varint(buf, pos, end)
    else:
        f.payload_len = -1
    nchk = _CHECK_SIZES[f.check_code]
    if end - pos < nchk:
        raise CorruptDataError("truncated frame header")
    f.crc_bytes = bytes(buf[pos:pos + nchk])
    pos += nchk
    if f.payload_len < 0:
        f.payload_len = end - pos
    elif f.payload_len > end - pos:
        raise CorruptDataError("truncated frame (payload shorter than announced)")
    f.payload_offset = pos
    f.end = pos + f.payload_len
    # method specific consistency
    if f.method == M_STORED:
        if f.payload_len != f.n:
            raise CorruptDataError("stored frame has the wrong length")
    elif f.method == M_FILL:
        if f.payload_len != 1 or f.n < 1:
            raise CorruptDataError("malformed fill frame")
    else:
        if f.n == 0 or f.payload_len == 0:
            raise CorruptDataError("malformed model frame")
        if f.n > (f.payload_len + 8) * MAX_EXPANSION:
            raise CorruptDataError("frame claims more data than its payload can describe")
    return f


def _decode_frame(buf, f: FrameInfo, memory_limit: Optional[int], fm: Optional[_FrameMeter] = None) -> bytes:
    out = _data_of(buf, f, memory_limit, fm)
    if fm is not None:
        fm.close()
    return out


def _data_of(buf, f: FrameInfo, memory_limit: Optional[int], fm: Optional[_FrameMeter]) -> bytes:
    payload = buf[f.payload_offset:f.end]
    if f.method == M_STORED:
        out = bytes(payload)
    elif f.method == M_FILL:
        out = bytes(payload) * f.n
    else:
        skip = primer.length(f.primer)
        need = _recipe.memory_estimate(f.recipe, f.n + skip, f.shrink, validated=True)
        if memory_limit is not None and need > memory_limit:
            raise MemoryLimitError(
                "decoding this frame needs about %d MiB of model memory, more than the limit of %d MiB "
                "(pass a larger memory_limit if you trust the file)" % (need >> 20, memory_limit >> 20))
        comp, prim, skip = _instantiate(f.key, f.recipe, f.n, f.shrink, f.primer, f.reclen)
        src = np.array(np.frombuffer(payload, np.uint8))
        dst = np.zeros(f.n + skip, np.uint8)
        if skip:
            dst[:skip] = prim
        if fm is not None:
            fm.plan(f.n)
        used = _run(1, src, f.n + skip, dst, comp, f.payload_len, 0, fm, skip)
        if used != f.payload_len:
            raise CorruptDataError("compressed data is damaged (stream length mismatch)")
        body = dst[skip:]
        if f.filter == filters.FILTER_X86:
            _x86(body, f.n, 1)
        out = body.tobytes()
    nchk = _CHECK_SIZES[f.check_code]
    if nchk:
        crc = (zlib.crc32(out) & 0xFFFFFFFF).to_bytes(4, "little")[:nchk]
        if crc != f.crc_bytes:
            raise CorruptDataError("checksum mismatch - the data is damaged")
    return out


def _frame_memory(f: FrameInfo) -> int:
    """Roughly the bytes that decoding frame ``f`` holds at its peak: the model, the data, and copies of both
    the compressed and the decoded bytes."""
    if f.method in (M_STORED, M_FILL):
        return f.n
    skip = primer.length(f.primer)
    return (_recipe.memory_estimate(f.recipe, f.n + skip, f.shrink, validated=True)
            + 2 * (f.n + f.payload_len) + skip)


def _min_check(min_check: int) -> int:
    if min_check is True or min_check is False or min_check not in _CHECK_SIZES:
        raise ValueError("min_check must be 4, 2, 1 or 0 (bytes)")
    return int(min_check)


def _max_frames(max_frames: Optional[int]) -> Optional[int]:
    if max_frames is None:
        return None
    if max_frames is True or max_frames is False or not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be a positive whole number, or None for no limit")
    return max_frames


def _memory_total(memory_total: Optional[int]) -> Optional[int]:
    if memory_total is None:
        return None
    if memory_total is True or memory_total is False or not isinstance(memory_total, int) or memory_total < 1:
        raise ValueError("memory_total must be a positive number of bytes, or None for no limit")
    return memory_total


def _too_many_blocks(size: int, block_size: int) -> None:
    """Refuse to write a stream that a decoder with the default limit would not read."""
    if -(-size // block_size) > DEFAULT_MAX_FRAMES:
        raise ValueError("block_size %d would split this input into %d frames, and a stream may have at most %d: "
                         "use a block size of at least %d"
                         % (block_size, -(-size // block_size), DEFAULT_MAX_FRAMES,
                            -(-size // DEFAULT_MAX_FRAMES)))


def _walk(buf, max_size: Optional[int], min_check: int = 0,
          max_frames: Optional[int] = DEFAULT_MAX_FRAMES) -> List[FrameInfo]:
    end = len(buf)
    if end == 0:
        raise CorruptDataError("empty input is not a PuffinZip stream")
    frames = []
    recipes: Dict[bytes, Tuple[bytes, Dict[str, Any]]] = {}
    max_recipes = None if max_frames is None else MAX_STREAM_RECIPES
    pos = 0
    total = 0
    while pos < end:
        if max_frames is not None and len(frames) >= max_frames:
            raise MemoryLimitError(
                "the data consists of more than %d frames. PuffinZip never writes that many into one file, so "
                "this is damaged or hostile data - unless many compressed files were joined into one: then "
                "allow more with max_frames (command line: --max-frames)" % max_frames)
        f = _parse_frame(buf, pos, end, recipes, max_recipes)
        have = _CHECK_SIZES[f.check_code]
        if have < min_check:
            # The header says how long the check value is, and nothing protects the header itself.  Believing
            # it would let damage in that one place weaken or switch off the check.
            raise CorruptDataError(
                "the data carries %s where %d bytes are required: either its header is damaged, or it was "
                "written with a shorter check - then allow that with min_check=%d (command line: --min-check %d)"
                % ("no check value" if have == 0 else "a check value of %d byte%s" % (have, "s" if have > 1 else ""),
                   min_check, have, have))
        total += f.n
        if max_size is not None and total > max_size:
            raise MemoryLimitError("decompressed size exceeds max_size (%d bytes)" % max_size)
        frames.append(f)
        pos = f.end
    return frames


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def compress(data, preset: Union[str, int, None] = "auto", *, recipe: Optional[Dict[str, Any]] = None,
             effort: int = 1, checksum: Union[str, int] = 4, filter: str = "auto",
             records: Union[str, int] = "auto", primer: Union[str, bool] = "auto",
             block_size: int = DEFAULT_BLOCK_SIZE, memory: int = DEFAULT_MEMORY,
             threads: int = 1) -> bytes:
    """Compress a bytes-like object and return the compressed bytes.

    Parameters
    ----------
    preset : ``"auto"`` (default) tries the built-in models suited to the data
        and keeps the best.  ``"text"`` or ``"binary"`` restrict the choice to
        one family; a full name such as ``"text-code"``, ``"fast"`` or ``"tiny"``
        (see :mod:`puffinzip.presets`) forces exactly that model.
    recipe : a custom model description (see :mod:`puffinzip.recipe`), e.g. one
        produced by ``python -m puffinzip evolve``.  It is stored inside the
        output, so no extra file is needed to decompress.
    effort : 0 quick (no trial runs), 1 normal (candidates are compared on a
        sample), 2 thorough (every candidate compresses everything).
    checksum : how many bytes of the CRC-32 of the data are stored, so that
        damage is noticed when decompressing: 4 (default, the whole CRC-32),
        2, 1 or 0.  ``"auto"`` scales the check with the input (1 byte below
        256 bytes, 2 below 64 KiB, otherwise 4).  That saves 2-3 bytes on
        small inputs, but a shorter check is a weaker one: of all possible
        damage, about 1 case in 256 (1 byte) or 1 in 65,536 (2 bytes) goes
        unnoticed and wrong data is returned.
    filter : ``"auto"``, ``"none"`` or ``"x86"`` (see :mod:`puffinzip.filters`).
    records : ``"auto"`` looks for fixed-length records (bitmaps, tables of
        structs) and tells the model about them when that helps; ``0`` turns
        this off; a number forces that record length.
    primer : ``"auto"`` lets the model read a built-in piece of typical text
        first when the input is small enough for that to matter (it makes
        small files noticeably smaller); ``True`` / ``False`` force it.
        Without Numba ``"auto"`` means off, because reading the primer in
        plain Python takes several seconds; this is the one case in which the
        default output differs between the two kernels.
    block_size : larger inputs are split into independent frames of this size
        (64 MiB by default).  Bigger blocks compress better because the model
        keeps what it has learned; smaller blocks let more threads work at
        once (16 MiB blocks made large files of one kind about 3 % larger).
        The block size is part of the result: the same input and options give
        the same bytes on any computer, with any number of threads.
        An input may be split into at most 65,536 frames (``ValueError``
        otherwise): that is what a decoder accepts by default.
    memory : model memory (bytes) the encoder may use per frame; the decoder
        needs the same amount.  Tables are made smaller until the model fits.
        Models that cannot fit are skipped (``"auto"`` then falls back to
        ``tiny``); :class:`MemoryLimitError` is raised if the preset or recipe
        you asked for cannot fit.  ``decompress`` accepts frames of up to
        2 GiB by default, so pass it a matching ``memory_limit`` if you allow
        more than that here.
    threads : how many threads may work at the same time.  They compress
        several frames at once, and they run the trials that choose the model
        side by side (and start the final run early), which also makes a
        single frame faster.  Each thread may use up to ``memory``.  The output
        is exactly the same for any number of threads.
    """
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    if not (4096 <= block_size <= MAX_FRAME_SIZE):
        raise ValueError("block_size must be between 4096 and %d" % MAX_FRAME_SIZE)
    opts = _Options(preset, recipe, effort, checksum, memory, filter, records, primer)
    n = len(mv)
    threads = max(1, int(threads)) if _jit.HAVE_NUMBA else 1
    if n <= block_size:
        return _encode_frame(mv, opts, False, None, threads)
    _too_many_blocks(n, block_size)
    blocks = [mv[i:i + block_size] for i in range(0, n, block_size)]
    if threads > 1:
        workers = min(threads, len(blocks))
        par = threads // workers                  # threads left over help inside each frame
        with ThreadPoolExecutor(max_workers=workers) as pool:
            frames = list(pool.map(lambda b: _encode_frame(b, opts, True, None, par), blocks))
    else:
        frames = [_encode_frame(b, opts, True) for b in blocks]
    return b"".join(frames)


def decompress(data, *, max_size: Optional[int] = None,
               memory_limit: Optional[int] = _recipe.DEFAULT_MEMORY_LIMIT, threads: int = 1,
               min_check: int = 4, max_frames: Optional[int] = DEFAULT_MAX_FRAMES) -> bytes:
    """Decompress the output of :func:`compress`.

    Raises :class:`CorruptDataError` if the data is damaged and
    :class:`MemoryLimitError` if it would exceed ``max_size`` output bytes,
    ``memory_limit`` bytes of model memory (per frame) or ``max_frames`` frames
    (all three guard against hostile input).  ``max_frames`` is 65,536 by
    default, which is also the most that :func:`compress` writes; only a
    stream that was joined from very many compressed pieces needs more
    (``None``: no limit).  As long as ``max_frames`` is not ``None``, a stream
    may also carry at most 64 different embedded recipes (the encoder writes
    one).

    ``threads`` frames are decoded at the same time, and each of them may
    need up to ``memory_limit``: choose the two together, or use
    :func:`decompress_file`, which can keep the total within a budget.

    ``min_check`` is the shortest check value that is accepted, in bytes.  The
    default of 4 matches what :func:`compress` writes by default.  Data that
    was compressed with a shorter ``checksum`` needs the same number here
    (``min_check=0`` accepts everything, including data without any check).
    """
    min_check = _min_check(min_check)
    max_frames = _max_frames(max_frames)
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    frames = _walk(mv, max_size, min_check, max_frames)
    if threads > 1 and len(frames) > 1 and _jit.HAVE_NUMBA:
        with ThreadPoolExecutor(max_workers=min(threads, len(frames))) as pool:
            parts = list(pool.map(lambda f: _decode_frame(mv, f, memory_limit), frames))
    else:
        parts = [_decode_frame(mv, f, memory_limit) for f in frames]
    return parts[0] if len(parts) == 1 else b"".join(parts)


def info(data, *, max_frames: Optional[int] = DEFAULT_MAX_FRAMES) -> List[Dict[str, Any]]:
    """Describe the frames of a compressed stream without decompressing it.

    ``max_frames``: see :func:`decompress`.
    """
    max_frames = _max_frames(max_frames)
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    return [f.as_dict() for f in _walk(mv, None, 0, max_frames)]


def warmup() -> None:
    """Compile the kernel now (Numba compiles on first use, which takes a few seconds once)."""
    blob = compress(b"puffinzip warm-up " * 8, preset="tiny", checksum=0, primer=False)
    decompress(blob, min_check=0)
    x = np.zeros(16, np.uint8)
    _x86(x, 16, 0)
    _x86_count(x, 16)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def _refuse_same_file(src: str, dst: str) -> None:
    """Opening the output truncates it, so writing a file onto itself would destroy the input."""
    try:
        same = os.path.exists(dst) and os.path.samefile(src, dst)
    except OSError:
        same = False
    if same:
        raise ValueError("input and output are the same file: %s" % src)


def compress_file(src: str, dst: str, preset: Union[str, int, None] = "auto", *,
                  recipe: Optional[Dict[str, Any]] = None, effort: int = 1,
                  checksum: Union[str, int] = 4, filter: str = "auto",
                  records: Union[str, int] = "auto", primer: Union[str, bool] = "auto",
                  block_size: int = DEFAULT_BLOCK_SIZE, memory: int = DEFAULT_MEMORY, threads: int = 1,
                  progress: Optional[Callable[[int, int], None]] = None,
                  meter: Optional[Meter] = None) -> Tuple[int, int]:
    """Compress file ``src`` into ``dst`` block by block.  Returns (original, compressed) sizes.

    ``progress(done, total)`` is called whenever a block is finished; a
    :class:`Meter` passed as ``meter`` can be read from another thread at any
    time and also sees the progress inside a block.
    """
    if not (4096 <= block_size <= MAX_FRAME_SIZE):
        raise ValueError("block_size must be between 4096 and %d" % MAX_FRAME_SIZE)
    opts = _Options(preset, recipe, effort, checksum, memory, filter, records, primer)
    _refuse_same_file(src, dst)
    total = os.path.getsize(src)
    _too_many_blocks(total, block_size)
    done = 0
    written = 0
    workers = max(1, int(threads)) if _jit.HAVE_NUMBA else 1
    if meter is not None:
        meter._begin(total)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        if total <= block_size:
            # one frame: exactly the bytes compress() would return for this content
            data = fin.read()
            frame = _encode_frame(data, opts, False, None if meter is None else meter._frame(len(data)), workers)
            fout.write(frame)
            if progress:
                progress(total, total)
            return total, len(frame)
        blocks = -(-total // block_size)
        par = workers // min(workers, blocks)     # threads left over help inside each frame
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []

            def drain(limit: int) -> None:
                nonlocal done, written
                while len(pending) > limit:
                    size, fut = pending.pop(0)
                    frame = fut.result()
                    fout.write(frame)
                    written += len(frame)
                    done += size
                    if progress:
                        progress(done, total)

            while True:
                block = fin.read(block_size)
                if not block:
                    break
                job = pool.submit(_encode_frame, block, opts, True,
                                  None if meter is None else meter._frame(len(block)), par)
                pending.append((len(block), job))
                drain(workers - 1 if workers > 1 else 0)
            drain(0)
    return total, written


class _FileView:
    """Read access to an open file, with the two operations the frame code uses:
    ``view[i]`` (the value of one byte) and ``view[a:b]`` (those bytes).

    A memory map would be less code, but a mapped file that shrinks or becomes
    unreadable while it is in use (a removable or network drive) ends the whole
    program.  Here the same situation is an ordinary error.
    """

    WINDOW = 4096                            # frame headers are read in pieces of this size

    def __init__(self, fh) -> None:
        self._fh = fh
        self._lock = threading.Lock()        # the frames may be decoded by several threads
        self._size = fh.seek(0, os.SEEK_END)
        self._cache: Tuple[int, bytes] = (0, b"")

    def __len__(self) -> int:
        return self._size

    def _read(self, pos: int, n: int) -> bytes:
        with self._lock:
            self._fh.seek(pos)
            data = self._fh.read(n)
        if len(data) != n:
            raise CorruptDataError("the compressed file ended early (did it change while it was being read?)")
        return data

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._size)
            if step != 1:
                raise ValueError("only plain slices are supported")
            return self._read(start, max(0, stop - start))
        start, window = self._cache
        offset = key - start
        if not (0 <= offset < len(window)):
            if not (0 <= key < self._size):
                raise IndexError("position outside the file")
            window = self._read(key, min(self.WINDOW, self._size - key))
            self._cache = (key, window)
            offset = 0
        return window[offset]


def _open_view(fh):
    """What the frame code reads from: the file itself, or all of its content if it cannot seek (a pipe)."""
    if fh.seekable():
        return _FileView(fh)
    return memoryview(fh.read())


def info_file(src: str, *, max_frames: Optional[int] = DEFAULT_MAX_FRAMES) -> List[Dict[str, Any]]:
    """Like :func:`info` for a file; reads only the frame headers, so it is quick for any size."""
    max_frames = _max_frames(max_frames)
    with open(src, "rb") as fin:
        return [f.as_dict() for f in _walk(_open_view(fin), None, 0, max_frames)]


def decompress_file(src: str, dst: str, *, max_size: Optional[int] = None,
                    memory_limit: Optional[int] = _recipe.DEFAULT_MEMORY_LIMIT, threads: int = 1,
                    min_check: int = 4, max_frames: Optional[int] = DEFAULT_MAX_FRAMES,
                    memory_total: Optional[int] = None,
                    progress: Optional[Callable[[int, int], None]] = None,
                    meter: Optional[Meter] = None) -> Tuple[int, int]:
    """Decompress file ``src`` into ``dst``.  Returns (compressed, original) sizes.

    See :func:`decompress` for ``max_size``, ``memory_limit``, ``min_check`` and
    ``max_frames``, and :func:`compress_file` for ``progress`` and ``meter``.

    ``memory_total`` (bytes) is a budget for everything that is decoded at the
    same moment.  What a frame needs is known from its header - the model
    (up to ``memory_limit``) plus its data - and a frame is only started when
    it fits next to the ones that are running; a single frame is always
    decoded, whatever it needs.  Without a budget, ``threads`` frames run at
    once: fine for files you made yourself, but a file from somebody else may
    ask for ``memory_limit`` in every frame.
    """
    min_check = _min_check(min_check)
    max_frames = _max_frames(max_frames)
    memory_total = _memory_total(memory_total)
    _refuse_same_file(src, dst)
    workers = max(1, threads if _jit.HAVE_NUMBA else 1)
    out_total = 0
    with open(src, "rb") as fin:
        buf = _open_view(fin)
        csize = len(buf)
        frames = _walk(buf, max_size, min_check, max_frames)
        total = sum(f.n for f in frames)
        if meter is not None:
            meter._begin(total)
        with open(dst, "wb") as fout, ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []                         # (future, memory) of the frames in work, in their order
            in_use = 0

            def drain(limit: int) -> None:
                nonlocal out_total, in_use
                while len(pending) > limit:
                    fut, need = pending.pop(0)
                    part = fut.result()
                    in_use -= need
                    fout.write(part)
                    out_total += len(part)
                    if progress:
                        progress(out_total, total)

            for f in frames:
                need = 0
                if memory_total is not None:
                    need = _frame_memory(f)
                    while pending and in_use + need > memory_total:
                        drain(len(pending) - 1)      # wait for the oldest frame before this one is started
                args = (buf, f, memory_limit) if meter is None else (buf, f, memory_limit, meter._frame(f.n))
                pending.append((pool.submit(_decode_frame, *args), need))
                in_use += need
                drain(workers - 1 if workers > 1 else 0)
            drain(0)
    return csize, out_total
