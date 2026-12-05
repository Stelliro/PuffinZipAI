"""The PuffinZip container ("frames") and the compress / decompress API.

A compressed stream is one or more *frames*.  Each frame is self-contained::

    byte 0    magic 0xD7
    byte 1    flags   bits 0-1  method: 0 stored, 1 fill, 2 model + preset, 3 model + embedded recipe
                      bits 2-3  size of the integrity check: 0, 1, 2 or 4 bytes
                      bit  4    an "extras" byte follows the length
                      bit  5    the payload length is stored (needed when frames are concatenated)
                      bits 6-7  format version (0)
    varint    n       length of the original data
    [byte]    extras  bits 0-3 filter (0 none, 1 x86), bits 4-7 table shrink
    [byte]    preset id                         (method 2)
    [varint + bytes]  recipe                    (method 3)
    [varint]  payload length                    (flag bit 5)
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
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from . import _jit, filters, kernel, presets
from . import recipe as _recipe

MAGIC = 0xD7
FORMAT_VERSION = 0

M_STORED = 0
M_FILL = 1
M_PRESET = 2
M_RECIPE = 3
METHOD_NAMES = {M_STORED: "stored", M_FILL: "fill", M_PRESET: "model", M_RECIPE: "model+recipe"}

MAX_FRAME_SIZE = 1 << 30              # original bytes per frame
DEFAULT_BLOCK_SIZE = 16 << 20         # inputs larger than this are split into frames
DEFAULT_MEMORY = 512 << 20            # model memory the encoder may use per frame
MAX_RECIPE_BYTES = 4096
# The coder never spends less than log2(65536/65535) bits per bit, which bounds
# how much data a payload can possibly describe (used to reject absurd headers).
MAX_EXPANSION = 46000

TINY_LIMIT = 2048                     # below this only the "tiny" preset is tried
FULL_TRIAL_LIMIT = 256 << 10          # up to this size every candidate codes the whole input
SAMPLE_CHUNK = 64 << 10
SAMPLE_CHUNKS = 4
X86_DENSITY = 0.001                   # E8/E9 candidates per byte before the filter is tried

_CHECK_SIZES = (0, 1, 2, 4)


class PuffinZipError(Exception):
    """Base class for errors raised by this package."""


class CorruptDataError(PuffinZipError, ValueError):
    """The compressed data is damaged, truncated, or not PuffinZip data at all."""


class MemoryLimitError(PuffinZipError, MemoryError):
    """Decoding would need more model memory or output space than allowed."""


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
        if shift > 35:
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
    raise ValueError("checksum must be 'auto', 0, 1, 2 or 4 (bytes)")


def _frame_header(method: int, check_code: int, n: int, crc: int, *, extras: Optional[int] = None,
                  preset_id: Optional[int] = None, recipe_bytes: Optional[bytes] = None,
                  payload_len: Optional[int] = None) -> bytes:
    flags = method | (check_code << 2) | (FORMAT_VERSION << 6)
    if extras:
        flags |= 0x10
    if payload_len is not None:
        flags |= 0x20
    out = bytearray((MAGIC, flags))
    out += _varint(n)
    if extras:
        out.append(extras)
    if method == M_PRESET:
        out.append(preset_id)
    elif method == M_RECIPE:
        out += _varint(len(recipe_bytes))
        out += recipe_bytes
    if payload_len is not None:
        out += _varint(payload_len)
    out += (crc & 0xFFFFFFFF).to_bytes(4, "little")[:_CHECK_SIZES[check_code]]
    return bytes(out)


def _run(mode: int, src: np.ndarray, n: int, dst: np.ndarray, comp: _recipe.Compiled,
         clen: int, dcap: int) -> int:
    P = comp.P
    P[kernel.P_CLEN] = clen
    P[kernel.P_DCAP] = dcap
    if _jit.HAVE_NUMBA:
        return int(kernel.cm_run(mode, src, n, dst, P, *comp.args))
    # Pure-Python reference path: memoryviews hand out plain Python integers,
    # so the arithmetic is exact and identical to the compiled kernel.
    args = tuple(memoryview(a) for a in comp.args)
    return int(kernel.cm_run(mode, memoryview(src), n, memoryview(dst), memoryview(P), *args))


def _x86(buf: np.ndarray, n: int, decode: int) -> int:
    if _jit.HAVE_NUMBA:
        return int(filters.x86_transform(buf, n, decode))
    return int(filters.x86_transform(memoryview(buf), n, decode))


def _x86_count(buf: np.ndarray, n: int) -> int:
    if _jit.HAVE_NUMBA:
        return int(filters.x86_candidates(buf, n))
    return int(filters.x86_candidates(memoryview(buf), n))


def _model_encode(arr: np.ndarray, n: int, rec: Dict[str, Any], shrink: int, dcap: int) -> Optional[bytes]:
    """Run the kernel; ``None`` if the result would not fit into ``dcap`` bytes."""
    if dcap <= 0:
        return None
    comp = _recipe.compile_recipe(rec, n, shrink, validated=True, memory_limit=None)
    dst = np.zeros(dcap, np.uint8)
    used = _run(0, arr, n, dst, comp, 0, dcap)
    if used < 0:
        return None
    return dst[:used].tobytes()


def _pick_shrink(rec: Dict[str, Any], n: int, memory: int) -> int:
    shrink = 0
    while shrink < _recipe.MAX_SHRINK and _recipe.memory_estimate(rec, n, shrink, validated=True) > memory:
        shrink += 1
    return shrink


def looks_like_text(arr: np.ndarray) -> bool:
    """Cheap guess: is this mostly printable text (ASCII or UTF-8)?"""
    sample = arr[:65536]
    if sample.size == 0:
        return True
    counts = np.bincount(sample, minlength=256)
    printable = int(counts[32:127].sum() + counts[9] + counts[10] + counts[13])
    high = int(counts[128:].sum())
    control = sample.size - printable - high
    return control * 50 < sample.size and printable * 10 >= sample.size * 6


# ---------------------------------------------------------------------------
# encoding one frame
# ---------------------------------------------------------------------------

class _Options:
    __slots__ = ("preset_id", "recipe", "recipe_bytes", "auto", "effort", "checksum", "memory", "filter")

    def __init__(self, preset, recipe, effort, checksum, memory, filter):
        self.preset_id = None
        self.recipe = None
        self.recipe_bytes = None
        self.auto = False
        if recipe is not None:
            self.recipe = _recipe.validate(recipe)
            self.recipe_bytes = _recipe.to_bytes(self.recipe)
            if len(self.recipe_bytes) > MAX_RECIPE_BYTES:
                raise _recipe.RecipeError("recipe too large to embed")
        elif preset == "auto" or preset is None:
            self.auto = True
        else:
            if isinstance(preset, str):
                if preset not in presets.PRESET_IDS:
                    raise ValueError(f"unknown preset {preset!r}; choose from "
                                     f"{['auto'] + sorted(presets.PRESET_IDS)}")
                self.preset_id = presets.PRESET_IDS[preset]
            else:
                if preset not in presets.PRESETS:
                    raise ValueError(f"unknown preset id {preset!r}")
                self.preset_id = int(preset)
        if effort not in (0, 1, 2):
            raise ValueError("effort must be 0 (quick), 1 (normal) or 2 (thorough)")
        self.effort = effort
        _check_code(checksum, 1)            # validates the argument
        self.checksum = checksum
        if not isinstance(memory, int) or memory < (1 << 20):
            raise ValueError("memory must be a number of bytes (at least 1 MiB)")
        self.memory = memory
        if filter not in ("auto", "none", "x86"):
            raise ValueError("filter must be 'auto', 'none' or 'x86'")
        self.filter = filter


def _sample(arr: np.ndarray, n: int) -> np.ndarray:
    """A few evenly spaced chunks, enough to compare candidate models."""
    if n <= SAMPLE_CHUNK * SAMPLE_CHUNKS:
        return arr
    parts = []
    step = (n - SAMPLE_CHUNK) // (SAMPLE_CHUNKS - 1)
    for i in range(SAMPLE_CHUNKS):
        start = i * step
        parts.append(arr[start:start + SAMPLE_CHUNK])
    return np.concatenate(parts)


def _candidate_presets(arr: np.ndarray, n: int, effort: int) -> List[int]:
    ids = presets.PRESET_IDS
    if n < TINY_LIMIT:
        return [ids["tiny"]]
    text = looks_like_text(arr)
    if effort == 0:
        return [ids["text"] if text else ids["binary"]]
    if text:
        return [ids["text"], ids["universal"]]
    return [ids["binary"], ids["universal"], ids["text"]]


def _encode_frame(data, opts: _Options, with_len: bool) -> bytes:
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
    stored_total = len(stored_hdr) + n

    def stored() -> bytes:
        return stored_hdr + bytes(data)

    arr = np.array(view)                      # private, writable copy for the kernel
    filt_arr: Optional[np.ndarray] = None     # filtered copy, made on demand

    def filtered() -> np.ndarray:
        nonlocal filt_arr
        if filt_arr is None:
            filt_arr = arr.copy()
            _x86(filt_arr, n, 0)
        return filt_arr

    # ---- which (recipe, filter) combinations are in the race? --------------
    if opts.recipe is not None:
        cands: List[Tuple[Optional[int], Dict[str, Any]]] = [(None, opts.recipe)]
    elif opts.preset_id is not None:
        cands = [(opts.preset_id, presets.PRESETS[opts.preset_id])]
    else:
        cands = [(pid, presets.PRESETS[pid]) for pid in _candidate_presets(arr, n, opts.effort)]

    want_x86 = False
    if opts.filter == "x86":
        want_x86 = True
    elif opts.filter == "auto" and n >= 4096:
        want_x86 = _x86_count(arr, n) >= n * X86_DENSITY
    try_both_filters = want_x86 and opts.filter == "auto" and opts.effort >= 1

    def frame_for(pid: Optional[int], rec: Dict[str, Any], use_x86: bool, shrink: int,
                  payload: bytes) -> bytes:
        extras = (filters.FILTER_X86 if use_x86 else 0) | (shrink << 4)
        hdr = _frame_header(M_PRESET if pid is not None else M_RECIPE, check, n, crc,
                            extras=extras, preset_id=pid,
                            recipe_bytes=opts.recipe_bytes if pid is None else None,
                            payload_len=len(payload) if with_len else None)
        return hdr + payload

    def header_len(pid: Optional[int], extras_present: bool) -> int:
        base = len(stored_hdr) - (len(_varint(n)) if with_len else 0)
        base += 1 if extras_present else 0
        base += 1 if pid is not None else len(_varint(len(opts.recipe_bytes))) + len(opts.recipe_bytes)
        return base + (len(_varint(n)) if with_len else 0)     # upper bound on the varint size

    best: Optional[bytes] = None

    def consider(pid, rec, use_x86) -> None:
        nonlocal best
        shrink = _pick_shrink(rec, n, opts.memory)
        limit = (len(best) if best is not None else stored_total) - 1
        dcap = min(n, limit - header_len(pid, use_x86 or shrink > 0))
        payload = _model_encode(filtered() if use_x86 else arr, n, rec, shrink, dcap)
        if payload is None:
            return
        frame = frame_for(pid, rec, use_x86, shrink, payload)
        if best is None or len(frame) < len(best):
            if len(frame) < stored_total:
                best = frame

    full_trials = opts.effort >= 2 or n <= FULL_TRIAL_LIMIT
    multiple = len(cands) > 1 or try_both_filters
    if not multiple:
        pid, rec = cands[0]
        consider(pid, rec, want_x86)
    elif full_trials:
        for pid, rec in cands:
            consider(pid, rec, False)
            if want_x86:
                consider(pid, rec, True)
    else:
        # Compare the candidates on a sample, then code everything with the winner.
        samp = _sample(arr, n)
        sn = int(samp.size)
        scores = []
        for pid, rec in cands:
            p = _model_encode(samp, sn, rec, _pick_shrink(rec, sn, opts.memory), sn)
            scores.append(len(p) if p is not None else sn + 1)
        k = min(range(len(cands)), key=lambda i: scores[i])
        pid, rec = cands[k]
        use_x86 = want_x86
        if try_both_filters:
            fs = _sample(filtered(), n)
            p = _model_encode(fs, sn, rec, _pick_shrink(rec, sn, opts.memory), sn)
            use_x86 = p is not None and len(p) < scores[k]
        consider(pid, rec, use_x86)

    return best if best is not None else stored()


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------

class FrameInfo:
    """Parsed header of one frame."""

    __slots__ = ("offset", "method", "check_code", "n", "filter", "shrink", "preset_id", "recipe",
                 "payload_offset", "payload_len", "has_len", "crc_bytes", "end")

    def as_dict(self) -> Dict[str, Any]:
        d = {
            "offset": self.offset,
            "method": METHOD_NAMES[self.method],
            "original_size": self.n,
            "frame_size": self.end - self.offset,
            "payload_size": self.payload_len,
            "check_bytes": _CHECK_SIZES[self.check_code],
            "filter": filters.FILTER_NAMES.get(self.filter, "?"),
            "table_shrink": self.shrink,
        }
        if self.method == M_PRESET:
            d["preset"] = presets.PRESET_NAMES[self.preset_id]
        elif self.method == M_RECIPE:
            d["preset"] = "custom recipe"
        return d


def _parse_frame(buf, pos: int, end: int) -> FrameInfo:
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
    f.shrink = 0
    f.preset_id = None
    f.recipe = None
    if flags & 0x10:
        if f.method in (M_STORED, M_FILL):
            raise CorruptDataError("invalid frame flags")
        if pos >= end:
            raise CorruptDataError("truncated frame header")
        extras = buf[pos]
        pos += 1
        if extras == 0:
            raise CorruptDataError("invalid frame flags")
        f.filter = extras & 15
        f.shrink = extras >> 4
        if f.filter not in filters.FILTER_NAMES:
            raise CorruptDataError("unknown filter %d (written by a newer PuffinZip?)" % f.filter)
    if f.method == M_PRESET:
        if pos >= end:
            raise CorruptDataError("truncated frame header")
        f.preset_id = buf[pos]
        pos += 1
        if f.preset_id not in presets.PRESETS:
            raise CorruptDataError("unknown preset %d (written by a newer PuffinZip?)" % f.preset_id)
        f.recipe = presets.PRESETS[f.preset_id]
    elif f.method == M_RECIPE:
        rlen, pos = _read_varint(buf, pos, end)
        if rlen > MAX_RECIPE_BYTES or rlen > end - pos:
            raise CorruptDataError("bad embedded recipe")
        try:
            f.recipe = _recipe.from_bytes(bytes(buf[pos:pos + rlen]))
        except _recipe.RecipeError as exc:
            raise CorruptDataError("bad embedded recipe: %s" % exc) from None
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


def _decode_frame(buf, f: FrameInfo, memory_limit: Optional[int]) -> bytes:
    payload = buf[f.payload_offset:f.end]
    if f.method == M_STORED:
        out = bytes(payload)
    elif f.method == M_FILL:
        out = bytes(payload) * f.n
    else:
        need = _recipe.memory_estimate(f.recipe, f.n, f.shrink, validated=True)
        if memory_limit is not None and need > memory_limit:
            raise MemoryLimitError(
                "decoding this frame needs about %d MiB of model memory, more than the limit of %d MiB "
                "(pass a larger memory_limit if you trust the file)" % (need >> 20, memory_limit >> 20))
        comp = _recipe.compile_recipe(f.recipe, f.n, f.shrink, validated=True, memory_limit=None)
        src = np.array(np.frombuffer(payload, np.uint8))
        dst = np.zeros(f.n, np.uint8)
        used = _run(1, src, f.n, dst, comp, f.payload_len, 0)
        if used != f.payload_len:
            raise CorruptDataError("compressed data is damaged (stream length mismatch)")
        if f.filter == filters.FILTER_X86:
            _x86(dst, f.n, 1)
        out = dst.tobytes()
    nchk = _CHECK_SIZES[f.check_code]
    if nchk:
        crc = (zlib.crc32(out) & 0xFFFFFFFF).to_bytes(4, "little")[:nchk]
        if crc != f.crc_bytes:
            raise CorruptDataError("checksum mismatch - the data is damaged")
    return out


def _walk(buf, max_size: Optional[int]) -> List[FrameInfo]:
    end = len(buf)
    if end == 0:
        raise CorruptDataError("empty input is not a PuffinZip stream")
    frames = []
    pos = 0
    total = 0
    while pos < end:
        f = _parse_frame(buf, pos, end)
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
             effort: int = 1, checksum: Union[str, int] = "auto", filter: str = "auto",
             block_size: int = DEFAULT_BLOCK_SIZE, memory: int = DEFAULT_MEMORY,
             threads: int = 1) -> bytes:
    """Compress a bytes-like object and return the compressed bytes.

    Parameters
    ----------
    preset : ``"auto"`` (default) tries the built-in models suited to the data
        and keeps the best; or the name of one preset (``"text"``,
        ``"binary"``, ``"universal"``, ``"fast"``, ``"tiny"``).
    recipe : a custom model description (see :mod:`puffinzip.recipe`), e.g. one
        produced by ``python -m puffinzip evolve``.  It is stored inside the
        output, so no extra file is needed to decompress.
    effort : 0 quick (no trial runs), 1 normal (candidates are compared on a
        sample), 2 thorough (every candidate compresses everything).
    checksum : ``"auto"`` scales the integrity check with the input (1 byte
        below 256 bytes, 2 below 64 KiB, otherwise a full CRC-32); or give the
        number of bytes explicitly (0, 1, 2 or 4).
    filter : ``"auto"``, ``"none"`` or ``"x86"`` (see :mod:`puffinzip.filters`).
    block_size : larger inputs are split into independent frames of this size.
    memory : model memory (bytes) the encoder may use per frame.  The decoder
        needs the same amount.
    threads : frames are compressed in parallel when more than one is given.
    """
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    if not (4096 <= block_size <= MAX_FRAME_SIZE):
        raise ValueError("block_size must be between 4096 and %d" % MAX_FRAME_SIZE)
    opts = _Options(preset, recipe, effort, checksum, memory, filter)
    n = len(mv)
    if n <= block_size:
        return _encode_frame(mv, opts, False)
    blocks = [mv[i:i + block_size] for i in range(0, n, block_size)]
    if threads > 1 and _jit.HAVE_NUMBA:
        with ThreadPoolExecutor(max_workers=min(threads, len(blocks))) as pool:
            frames = list(pool.map(lambda b: _encode_frame(b, opts, True), blocks))
    else:
        frames = [_encode_frame(b, opts, True) for b in blocks]
    return b"".join(frames)


def decompress(data, *, max_size: Optional[int] = None,
               memory_limit: Optional[int] = _recipe.DEFAULT_MEMORY_LIMIT, threads: int = 1) -> bytes:
    """Decompress the output of :func:`compress`.

    Raises :class:`CorruptDataError` if the data is damaged and
    :class:`MemoryLimitError` if it would exceed ``max_size`` output bytes or
    ``memory_limit`` bytes of model memory (both guard against hostile input).
    """
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    frames = _walk(mv, max_size)
    if threads > 1 and len(frames) > 1 and _jit.HAVE_NUMBA:
        with ThreadPoolExecutor(max_workers=min(threads, len(frames))) as pool:
            parts = list(pool.map(lambda f: _decode_frame(mv, f, memory_limit), frames))
    else:
        parts = [_decode_frame(mv, f, memory_limit) for f in frames]
    return parts[0] if len(parts) == 1 else b"".join(parts)


def info(data) -> List[Dict[str, Any]]:
    """Describe the frames of a compressed stream without decompressing it."""
    mv = memoryview(data)
    if mv.ndim != 1 or mv.itemsize != 1:
        mv = mv.cast("B")
    return [f.as_dict() for f in _walk(mv, None)]


def warmup() -> None:
    """Compile the kernel now (Numba compiles on first use, which takes a few seconds once)."""
    blob = compress(b"puffinzip warm-up " * 8, preset="tiny", checksum=0)
    decompress(blob)
    x = np.zeros(16, np.uint8)
    _x86(x, 16, 0)
    _x86_count(x, 16)


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------

def compress_file(src: str, dst: str, preset: Union[str, int, None] = "auto", *,
                  recipe: Optional[Dict[str, Any]] = None, effort: int = 1,
                  checksum: Union[str, int] = "auto", filter: str = "auto",
                  block_size: int = DEFAULT_BLOCK_SIZE, memory: int = DEFAULT_MEMORY, threads: int = 1,
                  progress: Optional[Callable[[int, int], None]] = None) -> Tuple[int, int]:
    """Compress file ``src`` into ``dst`` block by block.  Returns (original, compressed) sizes."""
    if not (4096 <= block_size <= MAX_FRAME_SIZE):
        raise ValueError("block_size must be between 4096 and %d" % MAX_FRAME_SIZE)
    opts = _Options(preset, recipe, effort, checksum, memory, filter)
    total = os.path.getsize(src)
    done = 0
    written = 0
    workers = max(1, threads if _jit.HAVE_NUMBA else 1)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        if total <= block_size:
            frame = _encode_frame(fin.read(), opts, True)
            fout.write(frame)
            if progress:
                progress(total, total)
            return total, len(frame)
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
                pending.append((len(block), pool.submit(_encode_frame, block, opts, True)))
                drain(workers - 1 if workers > 1 else 0)
            drain(0)
    return total, written


def decompress_file(src: str, dst: str, *, max_size: Optional[int] = None,
                    memory_limit: Optional[int] = _recipe.DEFAULT_MEMORY_LIMIT, threads: int = 1,
                    progress: Optional[Callable[[int, int], None]] = None) -> Tuple[int, int]:
    """Decompress file ``src`` into ``dst``.  Returns (compressed, original) sizes."""
    import mmap

    csize = os.path.getsize(src)
    if csize == 0:
        raise CorruptDataError("empty input is not a PuffinZip stream")
    workers = max(1, threads if _jit.HAVE_NUMBA else 1)
    out_total = 0
    with open(src, "rb") as fin:
        with mmap.mmap(fin.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                frames = _walk(mv, max_size)
                total = sum(f.n for f in frames)
                with open(dst, "wb") as fout, ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = []

                    def drain(limit: int) -> None:
                        nonlocal out_total
                        while len(pending) > limit:
                            part = pending.pop(0).result()
                            fout.write(part)
                            out_total += len(part)
                            if progress:
                                progress(out_total, total)

                    for f in frames:
                        pending.append(pool.submit(_decode_frame, mv, f, memory_limit))
                        drain(workers - 1 if workers > 1 else 0)
                    drain(0)
            finally:
                mv.release()
    return csize, out_total
