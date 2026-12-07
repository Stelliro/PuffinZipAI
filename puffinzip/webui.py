"""A page in the browser for PuffinZip: ``python -m puffinzip web``.

The command starts a small web server on this computer and opens its page in
the browser.  The page can compress and unpack files, compare PuffinZip with
gzip, bzip2 and xz - and with the strongest archive programs, 7-Zip, zpaq,
lrzip, bzip3 and zstd, where they are installed - on your own files, and run
the evolution search with a live chart.  Only the Python standard library is
used - nothing extra has to be installed, and the page loads nothing from the
internet.

How it is kept private
----------------------
* The server listens on ``127.0.0.1``, which other computers cannot reach.
* The page itself (``/``, its script and its style sheet) holds no secret and
  is given to anybody who asks.  Everything else - ``/api/...`` - answers
  only to a request that carries, in the header ``X-PuffinZip-Token``, a
  secret that is made up when the server starts.  The link that is printed
  contains it; the page takes it from the address and keeps it in the
  browser's storage for this address *and port*.
* No cookie is used.  A browser sends a cookie of ``127.0.0.1`` to every
  program on this computer, whatever its port; a header is only sent by the
  page's own script, and a foreign web page cannot make the browser send it.
* A download is an ordinary link, and a link cannot send a header.  It
  carries a key instead (``?k=...``) that opens this one file and nothing
  else (``App.download_key``).
* The browser is started with a key that can be exchanged for the secret
  once and within two minutes (``/api/session``), because a command line can
  be read by the other users of a computer.
* A request whose ``Host`` is not this computer is refused (that stops
  "DNS rebinding"), and so is a request that the browser says another site
  caused.
* Files are *sent to* the page.  They are copied into a private temporary
  folder that is removed when the server stops - also when the terminal
  window is closed or the program is ended with ``kill``; what a run leaves
  behind that could not clean up (a crash, a power cut) is removed by the
  next start.  The server never opens a path that a request names.

One job runs at a time (the compressor uses all the cores that are useful by
itself); further jobs wait in a queue.  The models found by the evolution
search are kept in a folder of their own, so they survive a restart:
``~/.local/share/puffinzip/models`` on Linux; the searches themselves, to be
continued, are kept next to it in ``searches``.

The interface between the page and the server
---------------------------------------------
Answers are JSON unless noted; an error is ``{"error": "a sentence for the
user"}`` with a fitting status code.  ``ID`` is the id the server gave.

====== ========================== ==================================================
POST   /api/session               ``{"key": the key the browser was started with}``;
                                  answers ``{"token": the secret}``, once.  The
                                  only request that needs no secret.
GET    /api/state                 everything the page shows: engine, files, jobs,
                                  models, the other compressors and archive
                                  programs, limits.  Files and models come with
                                  their download link.
POST   /api/files?name=NAME       the body is the file itself; answers 201 and
                                  the file's entry
GET    /api/files/ID/download     the file (not JSON); the secret, or ``?k=KEY``
DELETE /api/files/ID              remove it
POST   /api/jobs                  ``{"kind": "compress" | "unpack" | "compare" |
                                  "evolve", ...}``; answers 201 and the job
GET    /api/jobs/ID               the job with its result so far and its log
POST   /api/jobs/ID/cancel        stop it
DELETE /api/jobs/ID               forget a job that has ended
GET    /api/models/ID             what is inside a model
POST   /api/models?name=NAME      the body is a recipe as JSON: add it
GET    /api/models/ID/download    the recipe as a JSON file; the secret, or ``?k=KEY``
DELETE /api/models/NAME           delete one of your own models
GET    /api/searches              the searches that can be continued (also part
                                  of ``/api/state``)
DELETE /api/searches/NAME         delete a kept search (not the model it saved)
POST   /api/shutdown              the "Quit" button
====== ========================== ==================================================

What a job takes and gives back is documented at the functions that check
(``App._params_...``) and run it (``App._run_...``).
"""
from __future__ import annotations

import bz2
import collections
import hashlib
import hmac
import json
import lzma
import math
import os
import re
import secrets
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import __version__, _jit, archivers, codec, presets, primer
from . import recipe as _recipe

DEFAULT_PORT = 8765
SPEED_MODEL = "text-code"                # the model the speed of this computer is measured with
DEFAULT_MAX_UPLOAD = 2 << 30            # bytes per file
DEFAULT_MAX_OUTPUT = 8 << 30            # largest file "unpack" will write
DISK_RESERVE = 64 << 20                 # free space that is always left on the disk
MAX_FILES = 500
MAX_JSON = 256 << 10
MAX_FINISHED_JOBS = 40
MAX_COMPARE_FILES = 64
ARCHIVER_RESCAN = 30.0                  # seconds after which the archive programs are looked for again
MAX_EVOLVE_FILES = 500
CHUNK = 1 << 18
LOG_LINES = 400
HISTORY_POINTS = 2000
GENERATION_ROWS = 600                   # generations of a search the page is told about (of a longer one, fewer)
LINEAGE_STEPS = 60                      # steps of the way to the best recipe the page is told about (the last ones)
CANDIDATES = 3                          # how many of a search's best recipes are compressed as files at its end
SESSION_KEY_SECONDS = 120.0             # how long the key that the browser is started with can be used
WORK_PREFIX = "puffinzip-web-"          # the temporary folder of a run is called this plus a few random letters

_ID = re.compile(r"^[0-9a-f]{16}$")
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
_RESERVED = {"con", "prn", "aux", "nul"} | {"com%d" % i for i in range(1, 10)} | {"lpt%d" % i for i in range(1, 10)}
_WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
_STATIC = {
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}
_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

_LOCKED = ("This page is not connected to PuffinZip. Open the complete link that PuffinZip printed in the "
           "terminal when it was started - it is new at every start.")


class WebError(Exception):
    """A request that cannot be served; the message is shown to the user."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class Cancelled(KeyboardInterrupt):
    """The user stopped the job (the kernel reports the same thing as ``KeyboardInterrupt``)."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def default_data_dir() -> str:
    """Where things are kept that should survive a restart (the evolved models)."""
    home = os.environ.get("PUFFINZIP_HOME")
    if home:
        return home
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "puffinzip")


def clean_name(name: Optional[str]) -> str:
    """A file name that is safe to show and to offer as a download name (never used as a path here)."""
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if name in ("", ".", ".."):
        name = "file"
    return name[:200]


def _disposition(name: str) -> str:
    plain = "".join(ch if 32 <= ord(ch) < 127 and ch not in '"\\;%' else "_" for ch in name) or "file"
    return "attachment; filename=\"%s\"; filename*=UTF-8''%s" % (plain, quote(name, safe=""))


def _same_content(a: str, b: str) -> bool:
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x = fa.read(1 << 20)
            if x != fb.read(1 << 20):
                return False
            if not x:
                return True


def _unpacked_name(name: str) -> str:
    return name[:-3] if name.lower().endswith(".pz") and len(name) > 3 else name + ".unpacked"


def _frame_summary(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    kinds = sorted({f.get("preset", f["method"]) for f in frames})
    extras = sorted({e for f in frames for e in (
        ["x86 filter"] if f["filter"] != "none" else []) + (["primer"] if f["primer"] else []) + (
        ["records of %d bytes" % f["record_length"]] if f["record_length"] else [])})
    return {"frames": len(frames), "original_size": sum(f["original_size"] for f in frames),
            "packed_size": sum(f["frame_size"] for f in frames), "models": kinds, "extras": extras,
            "check_bytes": min(f["check_bytes"] for f in frames)}


class _Tool:
    """One of the standard compressors PuffinZip is compared with."""

    def __init__(self, key: str, label: str, cost: float, make: Callable[[int], Any],
                 unmake: Optional[Callable[[Any], Any]] = None) -> None:
        self.key = key
        self.label = label
        self.cost = cost                     # rough share of PuffinZip's own time, for the progress bar
        self.make = make                     # input size -> an object with compress(chunk) and flush()
        self.unmake = unmake                 # a file opened for reading -> an object whose read(n) unpacks it


class _Unzlib:
    """Reads what ``zlib.compressobj`` wrote, unpacked, a limited amount at a time."""

    def __init__(self, fh: Any) -> None:
        self._fh = fh
        self._d = zlib.decompressobj()

    def read(self, n: int) -> bytes:
        while not self._d.eof:
            data = self._d.unconsumed_tail or self._fh.read(CHUNK)
            if not data:
                raise ValueError("the deflate data ends too early")
            out = self._d.decompress(data, n)
            if out:
                return out
        return b""


class _Unzstd:
    """Reads zstd data, unpacked, a limited amount at a time.  The zstandard package's own reader simply stops
    where the data stops; this one compares what came out with the size the data announces at its start."""

    def __init__(self, fh: Any) -> None:
        import zstandard
        start = fh.tell()
        head = fh.read(18)                             # (the longest header a zstd frame can have)
        fh.seek(start)
        try:
            self._size = zstandard.frame_content_size(head)        # -1: the size is not announced
        except zstandard.ZstdError:
            raise ValueError("this is not zstd data, or it ends too early") from None
        self._reader = zstandard.ZstdDecompressor().stream_reader(fh, read_size=CHUNK)
        self._out = 0

    def read(self, n: int) -> bytes:
        out = self._reader.read(n)
        self._out += len(out)
        if not out and self._size >= 0 and self._out != self._size:
            raise ValueError("the zstd data ends too early")
        return out


class _Unbrotli:
    """Reads brotli data, unpacked, a limited amount at a time (needs the brotli package 1.1 or newer)."""

    def __init__(self, fh: Any) -> None:
        import brotli
        self._fh = fh
        self._d = brotli.Decompressor()
        self._end = False

    def read(self, n: int) -> bytes:
        d = self._d
        while not d.is_finished():
            data = b""
            if not self._end and d.can_accept_more_data():
                data = self._fh.read(CHUNK)
                self._end = not data
            out = d.process(data, output_buffer_limit=n)
            if out:
                return out
            if self._end and not d.is_finished():
                raise ValueError("the brotli data ends too early")
        return b""


_TOOLS: Optional[List[_Tool]] = None


def baseline_tools() -> List[_Tool]:
    """The standard compressors available here, each at its strongest setting.

    ``gzip`` is the deflate method as the zlib library writes it (a real
    ``.gz`` file is 12 bytes longer).  zstd and brotli are included when their
    Python packages are installed (``pip install zstandard brotli``).  The
    strongest archive programs are separate programs: see ``archivers``.
    """
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = _find_tools()
    return list(_TOOLS)


def _find_tools() -> List[_Tool]:
    tools = [
        _Tool("gzip", "gzip -9", 0.04, lambda n: zlib.compressobj(9), _Unzlib),
        _Tool("bzip2", "bzip2 -9", 0.10, lambda n: bz2.BZ2Compressor(9), bz2.BZ2File),
        _Tool("xz", "xz -9e", 0.45, lambda n: lzma.LZMACompressor(preset=9 | lzma.PRESET_EXTREME), lzma.LZMAFile),
    ]
    try:
        import zstandard

        def zstd(level: int) -> Callable[[int], Any]:
            def make(n: int) -> Any:
                params = zstandard.ZstdCompressionParameters.from_level(level, source_size=n)
                return zstandard.ZstdCompressor(compression_params=params).compressobj(size=n)
            return make

        tools.append(_Tool("zstd-19", "zstd -19", 0.30, zstd(19), _Unzstd))
        tools.append(_Tool("zstd-22", "zstd --ultra -22", 0.50, zstd(22), _Unzstd))
    except Exception:
        pass
    try:
        import brotli

        class _Brotli:
            def __init__(self) -> None:
                self._c = brotli.Compressor(quality=11, lgwin=24)

            def compress(self, chunk: bytes) -> bytes:
                return self._c.process(chunk)

            def flush(self) -> bytes:
                return self._c.finish()

        try:                                 # (older brotli packages cannot unpack a limited amount at a time)
            brotli.Decompressor().process(b"", output_buffer_limit=1)
            unbrotli: Optional[Callable[[Any], Any]] = _Unbrotli
        except (TypeError, AttributeError):
            unbrotli = None
        tools.append(_Tool("brotli", "brotli -q 11", 1.0, lambda n: _Brotli(), unbrotli))
    except Exception:
        pass
    return tools


# ---------------------------------------------------------------------------
# the temporary folder: whose it is, and what an interrupted run leaves behind
# ---------------------------------------------------------------------------

def _hold(folder: str) -> Optional[Tuple[int, str]]:
    """Mark ``folder`` as in use: a file next to it that stays locked for as long as this program lives.

    Whatever ends the program - also ``kill -9`` or a crash - ends the lock, and that is how a later start
    recognises a folder nobody will clean up any more (:func:`sweep_leftovers`).  The file gets its name
    only after it has been locked, so it never exists unlocked.  ``None`` where this kind of lock does not
    exist (Windows): there nothing is ever swept.
    """
    try:
        import fcntl
    except ImportError:
        return None
    lock = folder + ".lock"
    try:
        fd = os.open(lock + ".new", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.write(fd, b"%d\n" % os.getpid())
        os.rename(lock + ".new", lock)
    except OSError:
        os.close(fd)
        _remove(lock + ".new")
        return None
    return fd, lock


def _release(held: Optional[Tuple[int, str]]) -> None:
    if held is not None:
        _remove(held[1])
        try:
            os.close(held[0])
        except OSError:
            pass


def _process_exists(raw: bytes) -> bool:
    try:
        pid = int(raw.split()[0])
    except (ValueError, IndexError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)                      # (signal 0 only asks; this code never runs on Windows)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def sweep_leftovers() -> List[str]:
    """Remove the temporary folders of earlier runs that never got to clean up; returns what was removed.

    A run that is ended in an orderly way - Quit, Ctrl-C, a closed terminal window, ``kill`` - removes its
    folder itself.  One that is killed outright, or a computer that loses power, leaves copies of the
    user's files behind.  A folder is only touched when it belongs to this user, when the lock that its
    program held is free, and when no program with the recorded number is running.
    """
    try:
        import fcntl
    except ImportError:
        return []
    root = tempfile.gettempdir()
    removed: List[str] = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return removed
    for name in names:
        if not (name.startswith(WORK_PREFIX) and name.endswith(".lock")):
            continue
        lock = os.path.join(root, name)
        folder = lock[:-len(".lock")]
        try:
            fd = os.open(lock, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            continue
        try:
            mine = os.fstat(fd)
            if not stat.S_ISREG(mine.st_mode) or mine.st_uid != os.getuid():
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue                     # locked: the program that made the folder is running
            if _process_exists(os.read(fd, 32)):
                continue                     # (for a file system on which a lock does not mean much)
            try:
                there = os.lstat(folder)
                ours = stat.S_ISDIR(there.st_mode) and there.st_uid == os.getuid()
            except OSError:
                ours = False
            if ours:
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(folder)
            _remove(lock)
        except OSError:
            continue
        finally:
            os.close(fd)
    return removed


# ---------------------------------------------------------------------------
# files and jobs
# ---------------------------------------------------------------------------

class FileEntry:
    """A file the page can work with: one that was sent to it, or a result."""

    def __init__(self, fid: str, name: str, path: str, kind: str, note: str = "") -> None:
        self.id = fid
        self.name = name
        self.path = path
        self.kind = kind                     # "upload" or "result"
        self.note = note
        self.size = os.path.getsize(path)
        self.created = time.time()
        self.pz: Optional[Dict[str, Any]] = None
        try:
            with open(path, "rb") as fh:
                first = fh.read(1)
            if first == bytes((codec.MAGIC,)):
                self.pz = _frame_summary(codec.info_file(path))
        except (codec.PuffinZipError, OSError, ValueError):
            self.pz = None                   # not a PuffinZip file (or a damaged one): "unpack" will say why

    def public(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "size": self.size, "kind": self.kind, "note": self.note,
                "created": self.created, "pz": self.pz}


class Job:
    """One piece of work in the queue, with everything the page shows about it."""

    def __init__(self, kind: str, params: Dict[str, Any], files: List[str], title: str) -> None:
        self.id = secrets.token_hex(8)
        self.kind = kind
        self.params = params
        self.files = files                   # ids of the files it reads: they cannot be deleted meanwhile
        self.title = title
        self.state = "queued"                # queued, running, done, error, cancelled
        self.created = time.time()
        self.started: Optional[float] = None
        self.finished: Optional[float] = None
        self.stage = ""
        self.step = 0
        self.steps = 0
        self.cancel = False
        self.error: Optional[str] = None
        self.result: Dict[str, Any] = {}     # filled in while the job runs
        self.log: "collections.deque[str]" = collections.deque(maxlen=LOG_LINES)
        self.temps: List[str] = []
        self._lock = threading.Lock()
        self._meter: Optional[codec.Meter] = None
        self._frac: Optional[float] = None
        self._clock: Optional[Tuple[float, float]] = None
        self._units_total = 0.0
        self._units_done = 0.0
        self._units_stage = 0.0

    # ---- called by the worker ------------------------------------------------
    def check(self) -> None:
        if self.cancel:
            raise Cancelled()

    def plan(self, units: float, steps: int) -> None:
        with self._lock:
            self._units_total = float(units)
            self.steps = steps

    def begin(self, stage: str, units: float = 0.0, meter: Optional[codec.Meter] = None,
              clock: Optional[float] = None, unknown: bool = False, since: Optional[float] = None,
              closing: bool = False) -> None:
        """Start the next stage.  Its progress comes from a meter, from a clock (a
        duration in seconds, counted from now or from the moment ``since``), from
        ``advance`` - or is not known (``unknown``).  A ``closing`` stage is one
        that finishes the work of a job that was asked to stop (see ``advance``)."""
        if not closing:
            self.check()
        with self._lock:
            self._units_done += self._units_stage
            self._units_stage = float(units)
            self.stage = stage
            self.step += 1
            self._meter = meter
            self._clock = (since or time.time(), clock) if clock else None
            self._frac = None if (meter is not None or clock or unknown) else 0.0

    def advance(self, fraction: float, closing: bool = False) -> None:
        with self._lock:
            self._frac = max(0.0, min(1.0, fraction))
        if not closing:
            self.check()

    def share(self, **values: Any) -> None:
        """Make (partial) results visible to the page."""
        with self._lock:
            self.result.update(values)

    def say(self, line: str) -> None:
        with self._lock:
            self.log.append(line.rstrip())

    # ---- called by the web server ---------------------------------------------
    def _fraction(self, now: float) -> Optional[float]:
        if self._meter is not None:
            return self._meter.fraction()
        if self._clock is not None:
            start, seconds = self._clock
            return max(0.0, min(1.0, (now - start) / seconds))
        return self._frac

    def public(self, detail: bool = False) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            frac = self._fraction(now) if self.state == "running" else None
            overall = None
            if self.state == "running":
                if self._clock is not None:
                    overall = frac
                elif self._units_total > 0:
                    overall = min(1.0, (self._units_done + self._units_stage * (frac or 0.0)) / self._units_total)
            elapsed = ((self.finished or now) - self.started) if self.started else 0.0
            eta = None
            if overall is not None and self.state == "running":
                if self._clock is not None:
                    eta = max(0.0, self._clock[0] + self._clock[1] - now)
                elif overall >= 0.02 and elapsed >= 1.5:
                    eta = elapsed * (1.0 - overall) / overall
            out: Dict[str, Any] = {
                "id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
                "created": self.created, "started": self.started, "finished": self.finished,
                "stage": self.stage, "step": self.step, "steps": self.steps, "fraction": frac,
                "overall": overall, "elapsed": elapsed, "eta": eta, "error": self.error,
                "stopping": self.cancel and self.state == "running", "params": self.params,
            }
            if detail:
                out["result"] = {k: (list(v) if isinstance(v, list) else v) for k, v in self.result.items()}
                out["log"] = list(self.log)
            return out


# ---------------------------------------------------------------------------
# the application: files, models, the job queue
# ---------------------------------------------------------------------------

class App:
    """Everything behind the page.  All public methods may be called from any thread."""

    def __init__(self, data_dir: Optional[str] = None, max_upload: int = DEFAULT_MAX_UPLOAD,
                 threads: Optional[int] = None, memory: int = codec.DEFAULT_MEMORY,
                 warm: bool = True) -> None:
        from .cli import default_threads

        self.token = secrets.token_urlsafe(32)          # the secret of this run: /api/ answers only to it
        self._link_secret = secrets.token_bytes(32)     # makes the keys of download links (see download_key)
        self._once: Optional[Tuple[str, float]] = None  # the key the browser is started with, and its last moment
        self._once_spent: Optional[str] = None          # that key after it was used (to notice a second use)
        self.data_dir = data_dir or default_data_dir()
        self.models_dir = os.path.join(self.data_dir, "models")
        self.searches_dir = os.path.join(self.data_dir, "searches")   # searches that can be continued
        self.work_dir = tempfile.mkdtemp(prefix=WORK_PREFIX)
        self._held = _hold(self.work_dir)               # says "in use" for as long as this program lives
        self.max_upload = int(max_upload)
        self.max_output = DEFAULT_MAX_OUTPUT
        self.memory = int(memory)
        self.threads = int(threads) if threads else default_threads(self.memory)
        # Unpacking: what may be in memory at the same moment.  The number of threads was chosen so that
        # every one of them can have a model of `memory` bytes.  On top come a block of the usual size, what
        # it was compressed to (never more than the block itself: such a block is stored as it is) and a
        # copy of each - which is what codec._frame_memory counts.  So every file this page writes, also with
        # a model of its own, is decoded on all threads.  A file from somebody else may ask for four times
        # that model in every part - then fewer parts are decoded at once (see codec.decompress_file).
        self.unpack_memory = self.threads * (self.memory + 4 * codec.DEFAULT_BLOCK_SIZE)
        self.started = time.time()
        self.engine: Dict[str, Any] = {"jit": _jit.HAVE_NUMBA, "numba": _jit.NUMBA_VERSION, "ready": False,
                                       "switched_off": not _jit.HAVE_NUMBA and _jit_switched_off(),
                                       "warmup_seconds": None, "speed": None, "error": None}
        self._speeds: Dict[str, float] = {}              # built-in model -> bytes per second, measured here
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._files: "collections.OrderedDict[str, FileEntry]" = collections.OrderedDict()
        self._jobs: "collections.OrderedDict[str, Job]" = collections.OrderedDict()
        self._queue: "collections.deque[Job]" = collections.deque()
        self._running: Optional[Job] = None
        self._incoming = 0                               # uploads that are being received
        self._model_cache: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
        self._search_cache: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
        self._closing = False
        self._ended = False                              # the worker thread has come to its end
        self._left = False                               # close() has stopped waiting for it
        self._warm = warm
        self.on_shutdown: Optional[Callable[[], None]] = None
        self._worker = threading.Thread(target=self._work, name="puffinzip-web-worker", daemon=True)
        self._worker.start()

    # ---- signing in -------------------------------------------------------------
    def one_time_key(self) -> str:
        """Make the key that the browser is started with (it replaces an earlier one).

        A command line can be seen by other users of the computer (``ps``), so
        it must not carry the lasting secret.  This key can be exchanged for the
        secret once, and only for a short time (:meth:`redeem`); the page does
        that as soon as it is loaded.
        """
        key = secrets.token_urlsafe(32)
        with self._lock:
            self._once = (key, time.monotonic() + SESSION_KEY_SECONDS)
        return key

    def redeem(self, key: Any) -> Optional[str]:
        """The secret of this run in exchange for the unused one-time key; ``None`` for anything else."""
        if not isinstance(key, str) or not key:
            return None
        raw = key.encode("utf-8", "replace")
        again = False
        with self._lock:
            once = self._once
            if once is not None and hmac.compare_digest(raw, once[0].encode()):
                self._once = None
                self._once_spent = once[0]
                return self.token if time.monotonic() <= once[1] else None
            if self._once_spent is not None and hmac.compare_digest(raw, self._once_spent.encode()):
                self._once_spent = None                  # say it once
                again = True
        if again:
            sys.stderr.write(
                "\npuffinzip: the key that the browser was started with has been presented a second time and was\n"
                "refused (it works once). If the page in your browser works, ignore this. If the page says that it\n"
                "is not connected although it opened by itself, another program on this computer may have used\n"
                "the key first: stop PuffinZip (Ctrl-C), start it again with --no-browser, and copy the link it\n"
                "prints into the address bar of your browser (a click on the link would show it to others).\n")
            sys.stderr.flush()
        return None

    def download_key(self, what: str, ident: str) -> str:
        """The key that lets a plain link fetch one file (``what`` "files") or one model ("models").

        A link cannot send the header that carries the secret, and the secret
        itself must not appear in an address (addresses end up in the browser's
        list of downloads).  This key is worth exactly one file: it is derived
        from the id with a second secret that never leaves the program.
        """
        mac = hmac.new(self._link_secret, ("%s\0%s" % (what, ident)).encode("utf-8", "replace"), "sha256")
        return mac.hexdigest()[:32]

    def download_link(self, what: str, ident: str) -> str:
        return "/api/%s/%s/download?k=%s" % (what, quote(ident, safe=""), self.download_key(what, ident))

    # ---- files --------------------------------------------------------------------
    def _free_space(self) -> int:
        try:
            return shutil.disk_usage(self.work_dir).free
        except OSError:
            return 1 << 62

    def _need_space(self, size: int, what: str) -> None:
        free = self._free_space()
        if size + DISK_RESERVE > free:
            raise WebError(507, "Not enough free disk space for %s: it needs %s, but only %s are free in %s, "
                                "and %s of that are always left free."
                           % (what, _human(size), _human(free), self.work_dir, _human(DISK_RESERVE)))

    def receive(self, name: str, length: int, stream: Any) -> FileEntry:
        """Store ``length`` bytes read from ``stream`` as a new file."""
        if length > self.max_upload:
            raise WebError(413, "This file is larger than the limit of %s (the limit can be raised with "
                                "--max-upload-mb when starting PuffinZip)." % _human(self.max_upload))
        with self._lock:
            if len(self._files) + self._incoming >= MAX_FILES:
                raise WebError(409, "There are %d files in the list already - please remove some first." % MAX_FILES)
            self._need_space(length, "this file")
            self._incoming += 1
        fid = secrets.token_hex(8)
        path = os.path.join(self.work_dir, fid)
        try:
            try:
                with open(path, "wb") as out:
                    left = length
                    while left:
                        chunk = stream.read(min(CHUNK, left))
                        if not chunk:
                            raise ConnectionError("the upload ended early")
                        out.write(chunk)
                        left -= len(chunk)
            except OSError as exc:
                _remove(path)
                if isinstance(exc, (ConnectionError, socket.timeout, TimeoutError)):
                    raise                              # the browser went away
                raise WebError(507, "The file could not be stored in %s: %s" % (self.work_dir, exc))
            except BaseException:
                _remove(path)
                raise
            entry = FileEntry(fid, clean_name(name), path, "upload")
            with self._lock:
                if self._closing:
                    _remove(path)
                    raise WebError(503, "PuffinZip is shutting down.")
                self._files[fid] = entry
            return entry
        finally:
            with self._lock:
                self._incoming -= 1

    def file(self, fid: str) -> FileEntry:
        with self._lock:
            entry = self._files.get(fid) if _ID.match(fid or "") else None
        if entry is None:
            raise WebError(404, "That file is not in the list any more.")
        return entry

    def remove_file(self, fid: str) -> None:
        with self._lock:
            entry = self.file(fid)
            for job in self._jobs.values():
                if job.state in ("queued", "running") and fid in job.files:
                    raise WebError(409, "%s is being used by a job - stop the job first." % entry.name)
            del self._files[fid]
        _remove(entry.path)

    def _adopt(self, job: Job, path: str, name: str, note: str) -> FileEntry:
        """Turn a finished temporary file of ``job`` into a file of the list."""
        fid = secrets.token_hex(8)
        final = os.path.join(self.work_dir, fid)
        os.replace(path, final)
        if path in job.temps:
            job.temps.remove(path)
        entry = FileEntry(fid, clean_name(name), final, "result", note)
        with self._lock:
            self._files[fid] = entry
        return entry

    def _tmp(self, job: Job) -> str:
        path = os.path.join(self.work_dir, "tmp-" + secrets.token_hex(8))
        job.temps.append(path)
        return path

    # ---- models ---------------------------------------------------------------------
    def _model_path(self, name: str) -> str:
        if not _MODEL_NAME.match(name or "") or name.split(".")[0].lower() in _RESERVED:
            raise WebError(400, "A model name may contain letters, digits, '.', '-' and '_' (at most 40 "
                                "characters) and must start with a letter or digit.")
        return os.path.join(self.models_dir, name + ".json")

    def saved_models(self) -> List[Dict[str, Any]]:
        out = []
        try:
            names = sorted(os.listdir(self.models_dir))
        except OSError:
            names = []
        for fname in names:
            name = fname[:-5]
            if not fname.endswith(".json") or not _MODEL_NAME.match(name):
                continue
            path = os.path.join(self.models_dir, fname)
            try:
                st = os.stat(path)
                stamp = (st.st_mtime_ns, st.st_size)
                known = self._model_cache.get(name)
                if known is None or known[0] != stamp:      # (the page asks every second: read a file only once)
                    from . import evolve

                    with open(path, "r", encoding="utf-8") as fh:
                        rec = _recipe.from_json(fh.read(MAX_JSON + 1))
                    known = (stamp, {"id": "saved:" + name, "name": name, "kind": "saved",
                                     "description": rec.get("description", ""), "created": st.st_mtime,
                                     "cost": evolve.complexity(rec) / evolve.complexity(presets.get(SPEED_MODEL))})
                    self._model_cache[name] = known
                out.append(dict(known[1]))
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                continue                     # not a recipe (any more): leave the file alone, do not list it
        return out

    def load_model(self, model: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """``(preset, recipe)`` for a model id as the page uses it; one of the two is ``None``."""
        if model == "auto" or model in presets.ALL_NAMES:
            return model, None
        if isinstance(model, str) and model.startswith("saved:"):
            path = self._model_path(model[6:])
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return None, _recipe.from_json(fh.read(MAX_JSON + 1))
            except FileNotFoundError:
                raise WebError(404, "The model %s does not exist (any more)." % model[6:])
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise WebError(400, "The model %s cannot be read: %s" % (model[6:], exc))
        raise WebError(400, "Unknown model.")

    def model_details(self, model: str) -> Dict[str, Any]:
        from . import evolve

        if model == "auto":
            raise WebError(400, "'auto' is not one model: it tries the suitable ones and keeps the best.")
        preset, rec = self.load_model(model)
        if rec is None:
            if preset in presets.FAMILIES:
                raise WebError(400, "'%s' stands for the models %s." % (preset, ", ".join(presets.FAMILIES[preset])))
            rec = presets.get(preset)
        return {"id": model, "name": rec.get("name") or model, "description": rec.get("description", ""),
                "text": _recipe.describe(rec), "json": _recipe.to_json(rec),
                "models": len(rec["models"]), "complexity": round(evolve.complexity(rec), 1),
                "embedded_bytes": len(_recipe.to_bytes(rec)) if preset is None else 0}

    def save_model(self, name: str, rec: Dict[str, Any], replace: bool = False, expect: Optional[str] = None) -> str:
        """Write ``rec`` into the models folder; returns the name used (a number is added if it is taken).
        With ``replace`` the model of that name is replaced - with ``expect`` only if it is still the model with that
        fingerprint (see ``_digest``): one that was changed or put there meanwhile is the user's, and stays."""
        if name == "auto" or name in presets.ALL_NAMES:
            raise WebError(400, "'%s' is the name of a built-in model - please choose another one." % name)
        path = self._model_path(name)
        rec = _recipe.validate(dict(rec, name=name))
        if len(_recipe.to_bytes(rec)) > codec.MAX_RECIPE_BYTES:
            raise WebError(400, "This recipe is too large to be stored inside a compressed file.")
        os.makedirs(self.models_dir, exist_ok=True)
        with self._lock:
            final = name
            if replace and expect is not None:
                try:
                    _preset, there = self.load_model("saved:" + name)
                except WebError:
                    there = None
                replace = there is not None and _digest(there) == expect
            if not replace:
                k = 1
                while os.path.exists(path):
                    k += 1
                    final = "%s-%d" % (name[:36], k)
                    path = self._model_path(final)
                rec["name"] = final
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(_recipe.to_json(rec))
            os.replace(tmp, path)
        return final

    def delete_model(self, name: str) -> None:
        path = self._model_path(name)
        with self._lock:
            for job in self._jobs.values():
                if job.state in ("queued", "running") and job.params.get("model") == "saved:" + name:
                    raise WebError(409, "The model %s is being used by a job." % name)
            try:
                os.remove(path)
            except FileNotFoundError:
                raise WebError(404, "The model %s does not exist (any more)." % name)

    # ---- searches that can be continued ---------------------------------------------
    #
    # A search keeps its state - population, family tree, random numbers, counters, but never the content of the
    # samples - in the folder "searches" beside the models, under the name the search was given.  It is written
    # at the end of a generation (at most every 30 seconds) and at the end, so that a search of hours survives
    # a crash, and can be continued later: with the same files exactly where it stopped, with other files after
    # its recipes have been measured on those.  What the page needs besides is kept with it (see _web_part).

    def _search_path(self, name: str) -> str:
        self._model_path(name)                           # (the same rules as for the name of a model)
        return os.path.join(self.searches_dir, name + ".json")

    def _searching(self, name: str) -> Optional[Job]:
        """The search job of that name that is waiting or running, if there is one."""
        with self._lock:
            for job in self._jobs.values():
                if job.kind == "evolve" and job.state in ("queued", "running") and job.params.get("name") == name:
                    return job
        return None

    @staticmethod
    def _web_part(state: Dict[str, Any]) -> Dict[str, Any]:
        """What this page keeps with a search (``state["extra"]["web"]``), checked: the file may come back damaged,
        or may have been written by ``puffinzip evolve``, which keeps less (its ``extra["samples"]``)."""
        extra = state.get("extra") if isinstance(state.get("extra"), dict) else {}
        web = extra.get("web") if isinstance(extra.get("web"), dict) else {}
        cut = extra.get("samples") if isinstance(extra.get("samples"), dict) else {}

        def whole(v: Any, lo: int = 0, hi: int = 1 << 62) -> bool:
            return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi

        def number(v: Any, lo: float = 0.0, hi: float = 1e18) -> bool:
            # (a whole number is compared as it is: math.isfinite cannot take one of 400 digits)
            return (not isinstance(v, bool) and (isinstance(v, int) or isinstance(v, float) and math.isfinite(v))
                    and lo <= v <= hi)

        def pick(key: str, fits: Callable[[Any], bool], default: Any) -> Any:
            for source in (web, cut):
                if fits(source.get(key)):
                    return source[key]
            return default

        def rows(name: str, wholes: Tuple[str, ...], numbers: Tuple[str, ...], flags: Tuple[str, ...], most: int,
                 note: bool = False) -> List[Dict[str, Any]]:
            got = web.get(name)
            out: List[Dict[str, Any]] = []
            if not isinstance(got, list):
                return out
            for row in got[-most:]:
                if not (isinstance(row, dict) and all(whole(row.get(k)) for k in wholes)
                        and all(number(row.get(k)) for k in numbers) and all(isinstance(row.get(k), bool) for k in flags)
                        and (not note or isinstance(row.get("note"), str))):
                    return []                            # (damaged: better nothing than half of it)
                item = {k: row[k] for k in wholes + numbers + flags}
                if note:
                    item["note"] = row["note"][:300]
                out.append(item)
            return out

        model = web.get("model")
        if not (isinstance(model, dict) and isinstance(model.get("name"), str) and _MODEL_NAME.match(model["name"])
                and isinstance(model.get("digest"), str) and re.match(r"^[0-9a-f]{32}$", model["digest"])):
            model = None
        start = web.get("start")
        files = web.get("files")
        return {
            "start": [x for x in start if isinstance(x, str)][:8] if isinstance(start, list) else [],
            "sample_kb": pick("sample_kb", lambda v: whole(v, 4, 4096), 256),
            "total_mb": pick("total_mb", lambda v: number(v, 0.05, 64.0), 3.0),
            "seed": pick("seed", lambda v: whole(v, 0, 2 ** 31 - 1), 1),
            "slowdown": pick("slowdown", lambda v: number(v, 1.0, 3.0), 1.15),
            "files": [x[:300] for x in files if isinstance(x, str)][:MAX_EVOLVE_FILES] if isinstance(files, list) else [],
            "history": rows("history", ("evaluations", "bytes"), ("seconds",), (), HISTORY_POINTS, note=True),
            "generations": rows("generations", ("generation", "evaluations", "best", "worst", "members", "tried",
                                                "joined"), ("seconds", "mean"), ("improved",), GENERATION_ROWS),
            "bytes": web["bytes"] if whole(web.get("bytes")) else None,
            "seed_bytes": web["seed_bytes"] if whole(web.get("seed_bytes")) else None,
            "model": {"name": model["name"], "digest": model["digest"]} if model else None,
        }

    def kept_searches(self) -> List[Dict[str, Any]]:
        """The searches that can be continued, newest first.  A file that cannot be used is listed as
        ``broken`` (with the reason), so that it can be deleted."""
        from . import evolve

        try:
            names = os.listdir(self.searches_dir)
        except OSError:
            names = []
        out = []
        for fname in names:
            name = fname[:-5]
            if not fname.endswith(".json") or not _MODEL_NAME.match(name) or name.split(".")[0].lower() in _RESERVED:
                continue
            path = os.path.join(self.searches_dir, fname)
            try:
                st = os.stat(path)
            except OSError:
                continue
            stamp = (st.st_mtime_ns, st.st_size)
            known = self._search_cache.get(name)
            if known is None or known[0] != stamp:       # (the page asks every second: read a file only once)
                info: Dict[str, Any]
                try:
                    state = evolve.load_state(path)
                    web = self._web_part(state)
                    info = {"name": name, "broken": None, "generation": state["generation"],
                            "evaluations": state["evaluations"], "seconds": state["seconds"],
                            "population": state["settings"]["population"], "samples": len(state["samples"]),
                            "files": web["files"][:20], "start": web["start"], "slowdown": web["slowdown"],
                            "model": web["model"]["name"] if web["model"] else None,
                            "bytes": web["bytes"], "seed_bytes": web["seed_bytes"]}
                except Exception as exc:     # (whatever is wrong with it: the page has to go on working)
                    info = {"name": name, "broken": _unusable(exc)}
                known = (stamp, dict(info, updated=st.st_mtime))
                self._search_cache[name] = known
            out.append(dict(known[1], busy=self._searching(name) is not None))
        out.sort(key=lambda info: (-info["updated"], info["name"]))
        return out

    def load_search(self, name: str) -> Dict[str, Any]:
        from . import evolve

        path = self._search_path(name)
        if not os.path.exists(path):
            raise WebError(404, "There is no kept search called %s." % name)
        try:
            state = evolve.load_state(path)
            self._web_part(state)
            return state
        except Exception as exc:             # (see kept_searches)
            raise WebError(400, "The search %s cannot be continued: %s." % (name, _unusable(exc)))

    def keep_search(self, name: str, state: Dict[str, Any]) -> None:
        from . import evolve

        evolve.save_state(state, self._search_path(name))

    def delete_search(self, name: str) -> None:
        path = self._search_path(name)
        with self._lock:
            if self._searching(name) is not None:
                raise WebError(409, "The search %s is running or waiting to run - stop it first." % name)
            try:
                os.remove(path)
            except FileNotFoundError:
                raise WebError(404, "There is no kept search called %s." % name)
        self._search_cache.pop(name, None)

    # ---- the state the page shows ---------------------------------------------------
    def state(self) -> Dict[str, Any]:
        builtin = [{"id": "auto", "name": "Automatic", "kind": "auto",
                    "description": "Tries the built-in models that suit the file and keeps the smallest result."}]
        with self._lock:
            busy = {fid for job in self._jobs.values() if job.state in ("queued", "running") for fid in job.files}
            files = [dict(e.public(), busy=e.id in busy, download=self.download_link("files", e.id))
                     for e in self._files.values()]
            jobs = [j.public() for j in self._jobs.values()]
            engine = dict(self.engine)
            speeds = dict(self._speeds)
        for pid in sorted(presets.PRESETS):
            rec = presets.PRESETS[pid]
            builtin.append({"id": rec["name"], "name": rec["name"], "kind": "builtin",
                            "description": rec.get("description", ""), "speed": speeds.get(rec["name"])})
        saved = self.saved_models()
        for m in saved:                      # measured for the built-in models, estimated for the others
            m["speed"] = engine["speed"] / m.pop("cost") if engine["speed"] else None
        for m in builtin[1:] + saved:
            m["download"] = self.download_link("models", m["id"])
        return {
            "version": __version__, "engine": engine, "threads": self.threads,
            "limits": {"max_upload": self.max_upload, "max_compare_files": MAX_COMPARE_FILES,
                       "max_evolve_files": MAX_EVOLVE_FILES, "free_space": self._free_space()},
            "files": files, "jobs": jobs, "models": builtin + saved, "searches": self.kept_searches(),
            "tools": [{"key": t.key, "label": t.label, "cost": t.cost} for t in baseline_tools()],
            "archivers": [a.public() for a in archivers.catalogue(ARCHIVER_RESCAN)],
            "archivers_install": archivers.INSTALL_HINT,
            "folders": {"work": self.work_dir, "models": self.models_dir, "searches": self.searches_dir},
        }

    # ---- jobs: the queue ----------------------------------------------------------------
    def submit(self, body: Any) -> Job:
        if not isinstance(body, dict):
            raise WebError(400, "A job is described by a JSON object.")
        kind = body.get("kind")
        check = {"compress": self._params_compress, "unpack": self._params_unpack,
                 "compare": self._params_compare, "evolve": self._params_evolve}.get(kind)
        if check is None:
            raise WebError(400, "Unknown kind of job.")
        with self._lock:
            if self._closing:
                raise WebError(503, "PuffinZip is shutting down.")
            params, files, title = check(body)
            job = Job(kind, params, files, title)
            self._jobs[job.id] = job
            self._queue.append(job)
            finished = [j for j in self._jobs.values() if j.state in ("done", "error", "cancelled")]
            for old in finished[:max(0, len(finished) - MAX_FINISHED_JOBS)]:
                del self._jobs[old.id]
            self._wake.notify_all()
        return job

    def job(self, jid: str) -> Job:
        with self._lock:
            job = self._jobs.get(jid) if _ID.match(jid or "") else None
        if job is None:
            raise WebError(404, "That job is not in the list any more.")
        return job

    def cancel(self, jid: str) -> Job:
        with self._lock:
            job = self.job(jid)
            if job.state == "queued":
                job.cancel = True
                job.state = "cancelled"
                job.finished = time.time()
                self._queue.remove(job)
            elif job.state == "running":
                job.cancel = True
                if self._running is job:
                    codec.interrupt()            # the kernel looks at this flag every few kilobytes
        return job

    def forget(self, jid: str) -> None:
        with self._lock:
            job = self.job(jid)
            if job.state in ("queued", "running"):
                raise WebError(409, "This job is not finished - stop it first.")
            del self._jobs[jid]

    def stop(self) -> None:
        """Ask the work to stop.  This is the first half of ``close`` and costs no time, so whoever ends the
        program calls it before anything that can take a while: the job - which may be minutes away from
        finishing by itself - starts to stop at once, and a search gets on with saving its model."""
        with self._lock:
            self._closing = True
            for job in self._jobs.values():
                if job.state in ("queued", "running"):
                    job.cancel = True
            codec.interrupt()
            self._wake.notify_all()

    def close(self, wait: float = 15.0) -> None:
        """Stop the work, wait until it has stopped (``wait`` seconds at most) and remove the temporary
        folder.  May be called again, also with a shorter ``wait`` by somebody who is in a hurry."""
        self.stop()
        self._worker.join(wait)
        with self._lock:
            if self._ended:
                codec.interrupt(False)
            else:
                # Still at it (a slow computer, or code that cannot be interrupted).  "Stop" stays in force,
                # so that it ends as soon as it looks - and so that the end of the program does not wait
                # for blocks that are still being compressed.  The worker lifts it when it gets there.
                self._left = True
        shutil.rmtree(self.work_dir, ignore_errors=True)
        _release(self._held)
        self._held = None

    def _work(self) -> None:
        try:
            self._work_through()
        finally:
            with self._lock:
                self._ended = True
                if self._left:
                    codec.interrupt(False)

    def _work_through(self) -> None:
        if self._warm:
            self._warm_up()
        while True:
            with self._lock:
                while not self._queue and not self._closing:
                    self._wake.wait()
                if self._closing:
                    return
                job = self._queue.popleft()
                job.state = "running"
                job.started = time.time()
                self._running = job
            state, error = "done", None
            try:
                getattr(self, "_run_" + job.kind)(job)
            except KeyboardInterrupt:
                state = "cancelled"
            except WebError as exc:
                state, error = "error", exc.message
            except MemoryError as exc:
                state, error = "error", str(exc) or "Not enough memory for this job."
            except (codec.PuffinZipError, _recipe.RecipeError, OSError, ValueError) as exc:
                state, error = "error", _explain(exc)
            except Exception as exc:                   # a mistake in this program: say so instead of going silent
                traceback.print_exc()
                state, error = "error", "Internal error (%s: %s) - please report this." % (type(exc).__name__, exc)
            finally:
                for path in list(job.temps):
                    _remove(path)
                with self._lock:
                    self._running = None
                    codec.interrupt(False)             # (set by cancel, for this job only)
                    job.state = state
                    job.error = error
                    job.finished = time.time()

    def _speed(self, model: str, sample: bytes) -> float:
        t0 = time.perf_counter()
        codec.compress(sample, model, effort=0, primer=False)
        return len(sample) / max(1e-6, time.perf_counter() - t0)

    def _warm_up(self) -> None:
        t0 = time.time()
        sample = b""
        try:
            codec.warmup()
            with self._lock:
                self.engine["warmup_seconds"] = round(time.time() - t0, 2)
            if _jit.HAVE_NUMBA:
                # how fast is this computer?  (lets the page say "about a minute" before a job starts)
                sample = primer.get(1).tobytes()
                sample = (sample * (1 + (200000 // max(1, len(sample)))))[:200000]
                speed = self._speed(SPEED_MODEL, sample)
                with self._lock:
                    self.engine["speed"] = self._speeds[SPEED_MODEL] = speed
        except KeyboardInterrupt:
            pass                                       # closed while warming up
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self.engine["error"] = "%s: %s" % (type(exc).__name__, exc)
        with self._lock:
            self.engine["ready"] = True
        try:                                           # the other built-in models, for the list of models
            for pid in sorted(presets.PRESETS):
                name = presets.PRESETS[pid]["name"]
                if sample and name != SPEED_MODEL and not self._closing and not self._queue:
                    speed = self._speed(name, sample[:100000])
                    with self._lock:
                        self._speeds[name] = speed
        except (KeyboardInterrupt, Exception):
            pass                                       # the page then shows no speed for them: no harm done

    # ---- jobs: checking what was asked for ---------------------------------------------------
    def _one_file(self, body: Dict[str, Any]) -> FileEntry:
        fid = body.get("file")
        if not isinstance(fid, str):
            raise WebError(400, "No file was chosen.")
        return self.file(fid)

    def _many_files(self, body: Dict[str, Any], most: int) -> List[FileEntry]:
        ids = body.get("files")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise WebError(400, "No files were chosen.")
        if len(ids) > most:
            raise WebError(400, "At most %d files can be used at once." % most)
        return [self.file(i) for i in dict.fromkeys(ids)]

    def _model_param(self, body: Dict[str, Any]) -> str:
        model = body.get("model", "auto")
        if not isinstance(model, str):
            raise WebError(400, "Unknown model.")
        self.load_model(model)                           # raises if it does not exist
        return model

    @staticmethod
    def _int(body: Dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
        v = body.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int) or not (lo <= v <= hi):
            raise WebError(400, "'%s' must be a whole number from %d to %d." % (key, lo, hi))
        return v

    @staticmethod
    def _number(body: Dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
        v = body.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):
            raise WebError(400, "'%s' must be a number from %g to %g." % (key, lo, hi))
        return float(v)

    @staticmethod
    def _flag(body: Dict[str, Any], key: str, default: bool) -> bool:
        v = body.get(key, default)
        if not isinstance(v, bool):
            raise WebError(400, "'%s' must be true or false." % key)
        return v

    def _params_compress(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
        entry = self._one_file(body)
        params = {"file": entry.id, "name": entry.name, "model": self._model_param(body),
                  "effort": self._int(body, "effort", 1, 0, 2), "verify": self._flag(body, "verify", True),
                  "compare": self._flag(body, "compare", True)}
        return params, [entry.id], "Compress " + entry.name

    def _params_unpack(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
        entry = self._one_file(body)
        min_check = body.get("min_check", 4)
        if isinstance(min_check, bool) or min_check not in (0, 1, 2, 4):
            raise WebError(400, "'min_check' must be 4, 2, 1 or 0.")
        return {"file": entry.id, "name": entry.name, "min_check": min_check}, [entry.id], "Unpack " + entry.name

    def _params_compare(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
        """``files``, ``model``, ``effort``, ``also_auto`` (a model of one's own is measured against Automatic,
        too) and ``archivers``: the keys of the archive programs that take part (installed ones only)."""
        entries = self._many_files(body, MAX_COMPARE_FILES)
        params = {"files": [e.id for e in entries], "model": self._model_param(body),
                  "effort": self._int(body, "effort", 1, 0, 2)}
        # a model of one's own is measured against what one would use otherwise, too: Automatic
        params["also_auto"] = self._flag(body, "also_auto", False) and params["model"] != "auto"
        params["archivers"] = self._archivers_param(body)
        return params, params["files"], "Compare on %d file%s" % (len(entries), "" if len(entries) == 1 else "s")

    @staticmethod
    def _archivers_param(body: Dict[str, Any]) -> List[str]:
        keys = body.get("archivers")
        if keys is None:
            return []
        if not isinstance(keys, list) or len(keys) > 64 or not all(isinstance(k, str) for k in keys):
            raise WebError(400, "'archivers' must be a list of the names of archive programs.")
        known = {a.key: a for a in archivers.catalogue(ARCHIVER_RESCAN)}
        for key in keys:
            arch = known.get(key)
            if arch is None:
                raise WebError(400, "There is no archive program called %r here." % key[:40])
            if arch.program is None:
                raise WebError(400, "%s is not installed on this computer. %s" % (arch.label, archivers.INSTALL_NOTE))
        return [key for key in known if key in keys]   # each once, in the order of the list

    def _params_evolve(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
        """A new search (the name must not be that of a kept search, unless ``new`` says to replace it), or one
        that is continued (``continue``): it keeps its starting models and its settings, only ``population``,
        ``minutes`` and the files can be chosen anew."""
        from . import evolve

        if not _jit.HAVE_NUMBA:
            raise WebError(400, "The evolution search needs Numba (pip install numba): without it every "
                                "attempt would take minutes instead of seconds.")
        entries = self._many_files(body, MAX_EVOLVE_FILES)
        name = body.get("name", "my-model")
        if not isinstance(name, str):
            raise WebError(400, "The name of the model is missing.")
        kept = self._search_path(name)
        if name == "auto" or name in presets.ALL_NAMES:
            raise WebError(400, "'%s' is the name of a built-in model - please choose another one." % name)
        if self._searching(name) is not None:
            raise WebError(409, "A search called %s is running or waiting to run already." % name)
        go_on = self._flag(body, "continue", False)
        params: Dict[str, Any] = {"files": [e.id for e in entries], "name": name, "continue": go_on,
                                  "minutes": self._number(body, "minutes", 5.0, 0.05, 24 * 60.0)}
        if body.get("max_evaluations") is not None:
            params["max_evaluations"] = self._int(body, "max_evaluations", 0, 1, 10 ** 9)
        if body.get("workers") is not None:
            params["workers"] = self._int(body, "workers", 1, 1, 256)
        if go_on:
            for key in ("start", "slowdown", "seed", "sample_kb", "total_mb", "new"):
                if key in body:
                    raise WebError(400, "A search that is continued keeps its starting models and its settings: "
                                        "'%s' cannot be given." % key)
            state = self.load_search(name)
            web = self._web_part(state)
            params.update(start=web["start"], seed=web["seed"], slowdown=web["slowdown"],
                          sample_kb=web["sample_kb"], total_mb=web["total_mb"],
                          population=self._int(body, "population", state["settings"]["population"], 2,
                                               evolve.MAX_POPULATION))
            return params, params["files"], "Continue the search '%s'" % name
        if os.path.exists(kept) and not self._flag(body, "new", False):
            try:
                self._web_part(evolve.load_state(kept))
            except Exception as exc:             # (see kept_searches)
                raise WebError(409, "A search called %s is kept from before, but it cannot be continued (%s). Start a "
                                    "new search in its place, or give this one another name." % (name, _unusable(exc)))
            raise WebError(409, "A search called %s is kept from before. Continue it, start a new search in its "
                                "place, or give this one another name." % name)
        start = body.get("start", [])
        if not isinstance(start, list) or len(start) > 8 or not all(isinstance(s, str) for s in start):
            raise WebError(400, "'start' must be a list of model names.")
        for s in start:
            if s == "auto" or s in presets.FAMILIES:
                raise WebError(400, "The search starts from single models, not from '%s'." % s)
            self.load_model(s)
        params.update({
            "start": list(start),
            "population": self._int(body, "population", evolve.DEFAULT_POPULATION, 2, evolve.MAX_POPULATION),
            "seed": self._int(body, "seed", 1, 0, 2 ** 31 - 1),
            "slowdown": self._number(body, "slowdown", 1.15, 1.0, 3.0),
            "sample_kb": self._int(body, "sample_kb", 256, 4, 4096),
            "total_mb": self._number(body, "total_mb", 3.0, 0.05, 64.0),
        })
        return params, params["files"], "Evolve the model '%s'" % name

    # ---- jobs: doing the work --------------------------------------------------------------------
    def _model_args(self, model: str) -> Dict[str, Any]:
        preset, rec = self.load_model(model)
        return {"recipe": rec} if rec is not None else {"preset": preset}

    def _pack(self, job: Job, entry: FileEntry, stage: str, model: str, effort: int) -> Tuple[str, int, float]:
        """Compress ``entry`` into a temporary file; returns (path, size, seconds)."""
        self._need_space(entry.size + 64, "the compressed file")
        out = self._tmp(job)
        meter = codec.Meter()
        job.begin(stage, entry.size, meter)
        t0 = time.perf_counter()
        _n, size = codec.compress_file(entry.path, out, effort=effort, threads=self.threads, memory=self.memory,
                                       meter=meter, **self._model_args(model))
        return out, size, time.perf_counter() - t0

    def _verify(self, job: Job, entry: FileEntry, packed: str, stage: str) -> float:
        """Unpack ``packed`` and compare the result with ``entry``; returns the seconds unpacking took."""
        self._need_space(entry.size, "checking the result")
        back = self._tmp(job)
        meter = codec.Meter()
        job.begin(stage, entry.size, meter)
        t0 = time.perf_counter()
        codec.decompress_file(packed, back, threads=self.threads, memory_limit=None, meter=meter)
        seconds = time.perf_counter() - t0
        same = _same_content(entry.path, back)
        _remove(back)
        job.temps.remove(back)
        if not same:
            raise RuntimeError("the compressed file did not unpack to the original")
        return seconds

    def _baseline(self, job: Job, tool: _Tool, entry: FileEntry, stage: str, unpack: bool = False) -> Dict[str, Any]:
        """Compress ``entry`` with one of the standard compressors.  With ``unpack`` the result is written to a
        temporary file and unpacked again into another one, which is compared with the original (as is done
        with PuffinZip's): ``unpack_seconds`` is then part of the answer - when the compressor can unpack a
        limited amount at a time."""
        unpack = unpack and tool.unmake is not None
        job.begin(stage, entry.size * tool.cost)
        comp = tool.make(entry.size)
        size = 0
        done = 0
        packed = None
        if unpack:
            self._need_space(entry.size + (entry.size >> 3) + (1 << 20), "the result of " + tool.label)
            packed = self._tmp(job)
        t0 = time.perf_counter()
        with open(entry.path, "rb") as fh, open(packed or os.devnull, "wb") as out:
            while True:
                chunk = fh.read(CHUNK)
                if not chunk:
                    break
                piece = comp.compress(chunk)
                size += len(piece)
                if packed:
                    out.write(piece)
                done += len(chunk)
                job.advance(done / float(max(1, entry.size)))
            piece = comp.flush()
            size += len(piece)
            if packed:
                out.write(piece)
        result: Dict[str, Any] = {"key": tool.key, "label": tool.label, "size": size,
                                  "seconds": time.perf_counter() - t0}
        if packed:
            self._need_space(entry.size, "checking the result of " + tool.label)
            back = self._tmp(job)
            t0 = time.perf_counter()
            with open(packed, "rb") as fh, open(back, "wb") as out:
                reader = tool.unmake(fh)
                while True:
                    chunk = reader.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    job.check()
            result["unpack_seconds"] = time.perf_counter() - t0
            same = _same_content(entry.path, back)
            for path in (packed, back):
                _remove(path)
                job.temps.remove(path)
            if not same:
                raise RuntimeError("the result of %s did not unpack to the original" % tool.label)
        return result

    def _archiver(self, job: Job, arch: "archivers.Archiver", entry: FileEntry, stage: str) -> Dict[str, Any]:
        """Pack ``entry`` with an archive program and unpack it again (see ``archivers.measure``).  A program
        that fails gives ``{"error": what it said}`` instead of a size: the other results still count."""
        # the copy it packs, the archive and what it unpacks: three times the file at most
        self._need_space(3 * entry.size + (1 << 20), "running " + arch.label)
        job.begin(stage, entry.size * arch.cost)
        speed = self.engine.get("speed") or 500e3          # PuffinZip's bytes per second here
        expect = max(1.0, 1.5 * entry.size * arch.cost / speed)
        t0 = time.perf_counter()

        def check() -> None:                               # (the programs say nothing about their progress)
            job.advance(min(0.95, (time.perf_counter() - t0) / expect))

        try:
            res = archivers.measure(arch, entry.path, workdir=self.work_dir, threads=self.threads, check=check)
        except archivers.ArchiverError as exc:
            job.say("%s: %s" % (entry.name, exc))
            return {"error": str(exc)}
        return {"size": res["size"], "seconds": res["seconds"], "unpack_seconds": res["unpack_seconds"]}

    def _run_compress(self, job: Job) -> None:
        p = job.params
        entry = self.file(p["file"])
        tools = baseline_tools() if p["compare"] else []
        job.plan(entry.size * (1 + (1 if p["verify"] else 0) + sum(t.cost for t in tools)),
                 1 + (1 if p["verify"] else 0) + len(tools))
        job.share(input=entry.public())
        packed, size, seconds = self._pack(job, entry, "Compressing", p["model"], p["effort"])
        summary = _frame_summary(codec.info_file(packed))
        job.share(size=size, seconds=seconds, models=summary["models"], extras=summary["extras"],
                  frames=summary["frames"], verified=False)
        if p["verify"]:
            unpack_seconds = self._verify(job, entry, packed, "Checking: unpacking it again and comparing")
            job.share(verified=True, unpack_seconds=unpack_seconds)
        out = self._adopt(job, packed, entry.name + ".pz", "compressed from " + entry.name)
        job.share(output=out.public())
        baselines: List[Dict[str, Any]] = []
        for tool in tools:
            baselines.append(self._baseline(job, tool, entry, "Comparing with " + tool.label))
            job.share(baselines=list(baselines))
        job.share(compared=bool(tools))

    def _run_unpack(self, job: Job) -> None:
        p = job.params
        entry = self.file(p["file"])
        frames = codec.info_file(entry.path)             # raises if this is not a PuffinZip file
        summary = _frame_summary(frames)
        total = summary["original_size"]
        if total > self.max_output:
            raise WebError(413, "This file says it unpacks to %s; this page writes at most %s."
                           % (_human(total), _human(self.max_output)))
        self._need_space(total, "the unpacked file")
        job.plan(total, 1)
        job.share(input=entry.public(), contents=summary)
        out = self._tmp(job)
        meter = codec.Meter()
        job.begin("Unpacking", total, meter)
        t0 = time.perf_counter()
        _c, n = codec.decompress_file(entry.path, out, max_size=self.max_output, threads=self.threads,
                                      memory_total=self.unpack_memory, min_check=p["min_check"], meter=meter)
        seconds = time.perf_counter() - t0
        result = self._adopt(job, out, _unpacked_name(entry.name), "unpacked from " + entry.name)
        job.share(output=result.public(), size=n, seconds=seconds)

    def _run_compare(self, job: Job) -> None:
        """Every file with PuffinZip (and with Automatic beside a model of one's own), the standard compressors
        and the chosen archive programs; each result is unpacked again and compared with the original.

        The result: ``tools`` [{key, label, program}] - the others, in the order of the columns; ``threads``,
        what PuffinZip and the archive programs could use (the standard compressors use one); ``rows``, one
        per file: {id, name, size, puffinzip: {size, seconds, unpack_seconds, models}, auto: (the same, with
        also_auto), baselines: {key: {size, seconds, unpack_seconds} or {error}}}; and at the end ``totals``:
        {size, puffinzip, seconds, unpack_seconds, auto, baselines: {key: {size, seconds, unpack_seconds, wins}
        or {failed, error}}, wins_all}.  ``unpack_seconds`` is missing where it could not be measured.
        """
        p = job.params
        entries = [self.file(fid) for fid in p["files"]]
        tools = baseline_tools()
        programs = [a for a in (archivers.by_key(key) for key in p.get("archivers") or []) if a is not None]
        auto = bool(p.get("also_auto"))                  # the model that was chosen, and Automatic beside it
        per_byte = 2.0 + sum(t.cost for t in tools) + sum(a.cost for a in programs) + (2.0 if auto else 0.0)
        job.plan(sum(e.size for e in entries) * per_byte,
                 len(entries) * (2 + len(tools) + len(programs) + (2 if auto else 0)))
        job.share(tools=[{"key": t.key, "label": t.label, "program": False} for t in tools] +
                  [{"key": a.key, "label": a.label, "program": True} for a in programs],
                  rows=[], files=len(entries), model=p["model"], also_auto=auto, threads=self.threads)
        rows: List[Dict[str, Any]] = []
        for entry in entries:
            packed, size, seconds = self._pack(job, entry, "%s: compressing" % entry.name, p["model"], p["effort"])
            models = _frame_summary(codec.info_file(packed))["models"]
            unpack_seconds = self._verify(job, entry, packed, "%s: checking the result" % entry.name)
            _remove(packed)
            job.temps.remove(packed)
            row: Dict[str, Any] = {"id": entry.id, "name": entry.name, "size": entry.size,
                                   "puffinzip": {"size": size, "seconds": seconds,
                                                 "unpack_seconds": unpack_seconds, "models": models},
                                   "baselines": {}}
            if auto:
                packed, size, seconds = self._pack(job, entry, "%s: compressing with Automatic" % entry.name, "auto",
                                                   p["effort"])
                models = _frame_summary(codec.info_file(packed))["models"]
                unpack_seconds = self._verify(job, entry, packed, "%s: checking that result" % entry.name)
                _remove(packed)
                job.temps.remove(packed)
                row["auto"] = {"size": size, "seconds": seconds, "unpack_seconds": unpack_seconds, "models": models}
            for tool in tools:
                res = self._baseline(job, tool, entry, "%s: %s" % (entry.name, tool.label), unpack=True)
                row["baselines"][tool.key] = {k: res[k] for k in ("size", "seconds", "unpack_seconds") if k in res}
            for arch in programs:
                row["baselines"][arch.key] = self._archiver(job, arch, entry, "%s: %s" % (entry.name, arch.label))
            rows.append(row)
            job.share(rows=list(rows))

        def total(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
            failed = [c for c in cells if "error" in c]
            if failed:
                return {"failed": len(failed), "error": failed[0]["error"]}
            out = {"size": sum(c["size"] for c in cells), "seconds": sum(c["seconds"] for c in cells)}
            if all("unpack_seconds" in c for c in cells):
                out["unpack_seconds"] = sum(c["unpack_seconds"] for c in cells)
            return out

        baselines = {}
        for t in [t.key for t in tools] + [a.key for a in programs]:
            baselines[t] = total([r["baselines"][t] for r in rows])
            if "size" in baselines[t]:
                baselines[t]["wins"] = sum(1 for r in rows if r["puffinzip"]["size"] < r["baselines"][t]["size"])
        totals = {"size": sum(r["size"] for r in rows), "puffinzip": sum(r["puffinzip"]["size"] for r in rows),
                  "seconds": sum(r["puffinzip"]["seconds"] for r in rows),
                  "unpack_seconds": sum(r["puffinzip"]["unpack_seconds"] for r in rows),
                  "baselines": baselines,
                  "wins_all": sum(1 for r in rows if all(r["puffinzip"]["size"] < b["size"]
                                                         for b in r["baselines"].values() if "size" in b))}
        if auto:
            totals["auto"] = {"size": sum(r["auto"]["size"] for r in rows),
                              "seconds": sum(r["auto"]["seconds"] for r in rows),
                              "unpack_seconds": sum(r["auto"]["unpack_seconds"] for r in rows),
                              "wins": sum(1 for r in rows if r["puffinzip"]["size"] < r["auto"]["size"]),
                              "losses": sum(1 for r in rows if r["puffinzip"]["size"] > r["auto"]["size"])}
        job.share(totals=totals)

    def _run_evolve(self, job: Job) -> None:
        """Search for a model - or continue a search that was kept - and say honestly what it is worth.

        The search itself measures how many bytes a recipe needs for the *content* of the samples.  A file
        that is compressed with a model of its own also carries that model (a few hundred bytes; a built-in
        model is named by one byte), so here every recipe is charged for it: once for a sample that is a
        whole file, in proportion for a sample that is a piece of a larger file.  The sizes of the result
        (``bytes``, ``seed_bytes``, ``history``) include that charge; ``extra`` and ``seed_extra`` say how
        much of them it is, ``carried`` what the model adds to one file.  The yardstick (``seed_...``) is
        the best of the models the search started from, with that charge: the built-in ones unless
        ``start`` names others.  ``data_bytes`` is the smallest content size any recipe reached.  The
        ``history`` only ever steps down: it is the best so far, also for a search that is continued.

        At the end of every generation the page gets the ``generations`` so far (for each: the best, mean and
        worst size of the population, how many recipes were tried and how many joined), the ``population``
        (best first: ``id``, ``parents``, ``born``, ``note``, ``bytes``) and the ``lineage``: the last
        ``LINEAGE_STEPS`` steps of the way from a starting model to the best recipe (``lineage_steps`` is how
        many there are; ``bytes`` of a step is ``None`` where it was measured on other samples).  These
        describe the search itself, so their sizes are the content alone, without the charge: by that the
        search ranks its recipes (a built-in starting model, which costs a file nothing, would otherwise look
        better than the recipes that beat it and then pushed it out).  The state of the
        search is kept in the folder of searches under the search's name (see ``keep_search``), and ``kept``
        says so when the search ends: such a search can be continued.

        These numbers are the search's own measure - an estimate.  The compressor does more than the
        search sees: it picks a built-in model for every file, helps small files with its primer, and
        stores a file that does not get smaller without any model.  So the estimate decides nothing, in
        either direction.  At the end the best few recipes that the search has come up with (``found`` of
        them, at most ``CANDIDATES``, chosen by that estimate) are put to the test: the samples are
        compressed as files (see ``_as_files``), with each of them and with everything the user could use
        instead - Automatic and each of the built-in starting models, or each of the models that ``start``
        names, and for a search that is continued the model it saved before, if that is still there as it
        was.  ``as_files`` holds the sizes of the recipe that did best and of the alternative that did best
        (``versus`` says what kind that is: ``"auto"``, ``"builtin"`` - then ``auto_bytes`` is what
        Automatic needs -, ``"start"`` or ``"before"``; ``seed_name`` is its name).  They decide whether a
        model is saved: only a recipe that beats every alternative is.  (The model a continued search saved
        before is replaced then: it is the same search's model.)  ``bytes``, ``carried``, ``sizes`` and
        ``cost`` then describe that recipe.  Only when that last step does not happen is a model saved on
        the strength of the estimate (if the estimate says it wins, and never in the place of the model a
        continued search saved before): ``as_files`` is ``None`` then and ``unchecked`` says why -
        ``"stopped"`` (PuffinZip is being closed, or the job was stopped once more) or ``"failed"``.  What a
        search of hours has found is never lost to its last step.
        """
        from . import evolve

        p = job.params
        kept = self.load_search(p["name"]) if p.get("continue") else None
        before_web = self._web_part(kept) if kept is not None else None
        entries = _in_order([self.file(fid) for fid in p["files"]])
        whole = {os.path.basename(e.path): e for e in entries}
        job.plan(0, 4)
        job.begin("Preparing the samples", unknown=True)
        try:
            # (a search that is continued cuts its samples as before: the same files - in any order, see _in_order -
            # then give the same samples)
            samples = evolve.load_samples([e.path for e in entries], sample_bytes=p["sample_kb"] << 10,
                                          max_total=int(p["total_mb"] * (1 << 20)), seed=p["seed"])
        except ValueError:
            raise WebError(400, "None of these files can be used as a sample: each must hold at least 256 bytes.")
        files = 0.0                              # how many whole files the samples stand for
        pairs = []                               # (sample, the file it was cut from)
        for s in samples:
            entry = whole.get(s.name)
            files += min(1.0, s.n / float(max(1, entry.size))) if entry is not None else 1.0
            if entry is not None:
                s.name = entry.name
            pairs.append((s, entry))
        # by name; samples of the same name (and size) by their content: the order may not depend on chance either
        prints = {id(s): d["digest"] for s, d in zip(samples, evolve.describe_samples(samples))}
        pairs.sort(key=lambda pair: (pair[0].name, pair[0].n, prints[id(pair[0])]))
        samples = [s for s, _entry in pairs]
        job.share(samples=[{"name": s.name, "size": s.n, "kind": "text" if s.text else "binary"} for s in samples],
                  input_bytes=sum(s.n for s in samples), files=round(files, 3), history=[], evaluations=0,
                  generations=[], population=[], lineage=[], lineage_steps=0, generation=0,
                  resumed=kept is not None, same_samples=None, kept=None)
        seeds = None                             # the recipes a new search starts from (None: the built-in ones)
        begun = None                             # ... and what its result has to beat: those, or (None) Automatic
        named: Dict[bytes, str] = {}             #     and the built-in models.  A file names those with one byte.
        if kept is not None:
            # A search that is continued has its starting models in its state: the yardstick stays as it was,
            # also if a model of one's own that it started from has been changed or deleted since.
            builtin = {_recipe.to_bytes(presets.PRESETS[pid]): presets.PRESETS[pid]["name"] for pid in presets.PRESETS}
            started = [e["recipe"] for e in kept["starts"]]
            named.update((_recipe.to_bytes(rec), builtin[_recipe.to_bytes(rec)]) for rec in started
                         if _recipe.to_bytes(rec) in builtin)
            if p["start"]:
                begun = started
        elif p["start"]:
            seeds = []
            for model in p["start"]:
                preset, rec = self.load_model(model)
                if rec is None:
                    rec = presets.get(preset)
                    named[_recipe.to_bytes(rec)] = preset
                seeds.append(rec)
            begun = seeds
        else:
            named.update((_recipe.to_bytes(presets.get(name)), name) for name in evolve.DEFAULT_SEEDS)

        def carried(rec: Dict[str, Any]) -> int:
            """Bytes that every file compressed with ``rec`` holds because of it, beyond the one byte that
            names a built-in model."""
            raw = _recipe.to_bytes(rec)
            return 0 if raw in named else len(raw) + len(codec._varint(len(raw))) - 1

        if kept is not None:
            starts = {_recipe.to_bytes(e["recipe"]) for e in kept["starts"]}
        else:
            starts = set(named) if seeds is None else {_recipe.to_bytes(rec) for rec in seeds}
        history: List[Dict[str, Any]] = []
        gens: List[Dict[str, Any]] = []          # one row for each generation, with the charge (see above)
        best: Dict[str, Any] = {}                # the recipe with the smallest total so far
        ref: Dict[str, Any] = {}                 # the best of the starting models: the yardstick
        found: List[Dict[str, Any]] = []         # the best few recipes that the search itself has come up with
        t0 = time.time()
        # What the page keeps with the search, to continue it (see _web_part).  The search reads it every time it
        # keeps its state, so what is changed here is kept along.
        web: Dict[str, Any] = {"start": list(p["start"]), "sample_kb": p["sample_kb"], "total_mb": p["total_mb"],
                               "seed": p["seed"], "slowdown": p["slowdown"], "files": [s.name for s in samples],
                               "history": history, "generations": gens, "bytes": None, "seed_bytes": None,
                               "model": before_web["model"] if before_web else None}

        def weigh(state: Dict[str, Any]) -> Dict[str, Any]:
            rec = state["recipe"]
            per_file = carried(rec)
            extra = int(round(files * per_file))
            return {"total": int(state["bytes"]) + extra, "extra": extra, "carried": per_file, "recipe": rec,
                    "sizes": list(state["sizes"]), "name": str(rec.get("name") or "the starting model")}

        def point(state: Dict[str, Any], total: int, note: str) -> None:
            """A point of the chart of the best so far - only if it is lower than the last: the chart never steps
            up.  (A search that is continued may hold a recipe with a smaller total than the one it goes on with:
            the total counts what a model adds to every file, the search ranks the content alone.)"""
            if history and total >= history[-1]["bytes"]:
                return
            history.append({"seconds": round(state["seconds"], 1), "evaluations": state["evaluations"],
                            "bytes": total, "note": note[:300]})
            if len(history) > HISTORY_POINTS:            # an all-night run: keep every other old point
                del history[1:len(history) // 2:2]

        def generation(state: Dict[str, Any]) -> None:
            members = state.get("members") or []
            if not members:
                return
            sizes = [int(m["bytes"]) for m in members]   # (the content alone: see above)
            done = state.get("summary")
            if done is not None:
                row = {"generation": done["generation"], "evaluations": done["evaluations"],
                       "seconds": round(float(done["seconds"]), 1), "best": min(sizes),
                       "mean": round(sum(sizes) / float(len(sizes)), 1), "worst": max(sizes),
                       "members": len(sizes), "tried": done["tried"], "joined": done["joined"],
                       "improved": bool(done["improved"])}
                if gens and gens[-1]["generation"] == row["generation"]:
                    gens[-1] = row                       # (the same generation, described once more)
                else:
                    gens.append(row)
                if len(gens) > GENERATION_ROWS:          # a search of days: keep every other old generation
                    del gens[1:len(gens) // 2:2]
            team = sorted(({"id": m["id"], "parents": list(m["parents"]), "born": m["born"], "note": m["note"][:300],
                            "bytes": size} for m, size in zip(members, sizes)), key=lambda m: (m["bytes"], m["id"]))
            way = state.get("lineage") or []
            job.share(generations=list(gens), population=team, generation=state["generation"],
                      lineage=[dict(step, note=step["note"][:300]) for step in way[-LINEAGE_STEPS:]],
                      lineage_steps=len(way))

        def progress(state: Dict[str, Any]) -> None:
            phase = state["phase"]
            if phase == "generation":
                generation(state)
                return
            if phase == "seeds":
                if state.get("recipe") is not None:      # a starting model has been measured
                    one = weigh(state)
                    if not ref or one["total"] < ref["total"]:
                        ref.clear()
                        ref.update(one)
                return
            if phase == "resume":
                if "starts" in state:                    # (the last of these reports: the yardstick is known)
                    for start in state["starts"]:
                        one = weigh(start)
                        if not ref or one["total"] < ref["total"]:
                            ref.clear()
                            ref.update(one)
                    if state["same_samples"] and before_web is not None:
                        # the same samples: the chart and the generations go on where they stopped
                        history[:] = before_web["history"]
                        gens[:] = before_web["generations"]
                    job.share(same_samples=bool(state["same_samples"]))
                return
            if not best:
                job.begin("Searching: trying changes, keeping what makes the samples smaller",
                          clock=p["minutes"] * 60.0, since=t0)
                if not ref:                              # (the first report of a new search is its best starting model)
                    ref.update(weigh(state))
                if kept is None:
                    best.update(ref)
                    point(state, ref["total"], state["note"])
                else:
                    # ... of a search that is continued, the best of its population - with the charge that may be a
                    # starting model, as in a new search.  The chart is the best so far: it never steps up.
                    one = weigh(state)
                    best.update(one if one["total"] < ref["total"] else ref)
                    point(state, ref["total"], "the best starting model, on these samples")
                    point(state, best["total"], "the best recipe of the search, on these samples")
                job.share(seed_bytes=ref["total"], seed_extra=ref["extra"], seed_name=ref["name"],
                          history=list(history), bytes=best["total"], extra=best["extra"], carried=best["carried"])
            if state["improved"]:
                one = weigh(state)
                if _recipe.to_bytes(one["recipe"]) not in starts and not any(
                        _recipe.to_bytes(f["recipe"]) == _recipe.to_bytes(one["recipe"]) for f in found):
                    found.append(one)
                    found.sort(key=lambda r: r["total"])
                    del found[CANDIDATES:]
                if one["total"] < best["total"]:
                    best.clear()
                    best.update(one)
                    point(state, one["total"], state["note"])
                    job.share(history=list(history), bytes=one["total"], extra=one["extra"], carried=one["carried"])
                job.share(data_bytes=state["bytes"], data_carried=one["carried"])
            web["bytes"], web["seed_bytes"] = best["total"], ref["total"]
            job.share(evaluations=state["evaluations"], seconds=round(state["seconds"], 1))

        def checkpoint(state: Dict[str, Any]) -> None:
            self.keep_search(p["name"], state)           # (an error is said once in the log; the search goes on)

        # One clock for both stages: the time the user gave counts from here (see evolve.evolve).
        if kept is None:
            job.begin("Measuring the starting models on your samples", clock=p["minutes"] * 60.0)
        else:
            job.begin("Continuing the search: generation %d, %s recipes tried so far"
                      % (kept["generation"], "{:,}".format(kept["evaluations"])), clock=p["minutes"] * 60.0)
        job.say("(The sizes in this log are those of the sample content alone. The page adds what a model of "
                "its own costs in every file.)")
        # The page promises the smallest result that is at most so much slower than the best starting
        # model: speed_weight=0 makes the size all that counts, max_slowdown is the limit.  (A search that is
        # continued keeps the limit it was given at its start.)
        common = dict(minutes=p["minutes"], max_evaluations=p.get("max_evaluations"), population=p["population"],
                      workers=p.get("workers"), memory=self.memory, log=job.say, progress=progress,
                      checkpoint=checkpoint, extra={"web": web})
        if kept is None:
            report = evolve.evolve(samples, seeds, max_slowdown=p["slowdown"], speed_weight=0.0, seed=p["seed"],
                                   **common)
        else:
            report = evolve.evolve(samples, resume=kept, **common)
        if report.get("population"):
            # the population as it is at the end: a generation may have been begun since the last one ended
            generation({"members": report["population"], "lineage": report.get("lineage"),
                        "generation": report["generation"]})
        improved = best["total"] < ref["total"]              # ... by the search's own measure: an estimate
        # What the result has to beat, as files: everything these files could be compressed with instead.
        if begun is None:
            others: List[Dict[str, Any]] = [{"name": "Automatic", "how": {"preset": "auto"}, "carried": 0,
                                             "kind": "auto"}]
            others.extend({"name": name, "how": {"preset": name}, "carried": 0, "kind": "builtin"}
                          for name in evolve.DEFAULT_SEEDS)
            role = ""
            than = "the best built-in model (%s)" % ref["name"]
        else:
            others = []
            for rec in begun:
                raw = _recipe.to_bytes(rec)
                if raw not in [o["raw"] for o in others]:
                    others.append({"name": str(rec.get("name") or "the starting model"), "raw": raw, "kind": "start",
                                   "how": {"preset": named[raw]} if raw in named else {"recipe": rec},
                                   "carried": carried(rec)})
            role = "the model the search started from" if len(others) == 1 \
                else "the best of the models the search started from"
            than = "%s, %s" % (ref["name"], role)
        # The model that this search saved before - if it is still there as it was: then it is the search's own,
        # and a new model must beat it to take its place.
        before: Optional[Dict[str, Any]] = None
        if web["model"] is not None:
            try:
                _preset, rec = self.load_model("saved:" + web["model"]["name"])
            except WebError:
                rec = None
            if rec is not None and _digest(rec) == web["model"]["digest"]:
                before = {"name": web["model"]["name"], "recipe": rec}
                others.append({"name": before["name"], "how": {"recipe": rec}, "carried": carried(rec),
                               "kind": "before"})
            else:
                web["model"] = None                      # gone or changed: no longer this search's model
        as_files = None
        versus = ""
        unchecked = None                         # why the last step did not happen, if it did not
        if found:
            try:
                checked = self._as_files(job, pairs, found, others)
            except Exception as exc:             # (KeyboardInterrupt is not one: _as_files answers None)
                unchecked = "failed"
                job.say("The last step - compressing the samples as files - failed (%s).%s"
                        % (str(exc) or type(exc).__name__,
                           " The model is kept on the search's own measure." if improved and before is None else ""))
            else:
                if checked is None:
                    unchecked = "stopped"
                else:
                    k = min(range(len(found)), key=lambda i: (checked["mine"][i]["bytes"], i))
                    mine = checked["mine"][k]
                    other = min(checked["others"], key=lambda r: r["bytes"])     # (the first of equals)
                    kind = other.get("kind") or ("start" if begun is not None else
                                                 "auto" if other is checked["others"][0] else "builtin")
                    best.clear()
                    best.update(found[k])        # from here on "the best recipe" is the one that did best as files
                    as_files = {"bytes": mine["bytes"], "seed_bytes": other["bytes"], "sizes": mine["sizes"],
                                "seed_sizes": other["sizes"], "seed_models": other["models"],
                                "seed_name": other["name"], "versus": kind, "tested": len(found),
                                "alternatives": sum(1 for o in checked["others"] if o.get("kind") != "before"),
                                "against": [{"name": o["name"], "kind": o.get("kind") or kind}
                                            for o in checked["others"]]}
                    if kind == "before":
                        versus = "%s, the model this search saved before" % other["name"]
                    elif kind == "start":
                        versus = "%s, %s" % (other["name"], role)
                    elif kind == "auto":
                        versus = "Automatic"
                    else:                        # one built-in model for all of them does better than Automatic
                        as_files["auto_bytes"] = checked["others"][0]["bytes"]
                        versus = "the built-in model %s" % other["name"]
                    improved = as_files["bytes"] < as_files["seed_bytes"]
                    for way in checked["mine"] + checked["others"]:
                        job.say("  as files: %12s bytes with %s" % ("{:,}".format(way["bytes"]), way["name"]))
        saved = None
        if improved and (as_files is not None or before is None):
            intro = "Evolved on %d sample%s (%s)." % (len(samples), "" if len(samples) == 1 else "s",
                                                      _human(report["input_bytes"]))
            counted = "The %d bytes that this model adds to every file it compresses are counted in that." \
                % best["carried"]
            rec = dict(best["recipe"])
            if as_files is not None:
                said = [intro, "Compressed as files, they take %s with this model and %s with %s: %.2f %% less."
                        % (_exactly(as_files["bytes"]), _exactly(as_files["seed_bytes"]), versus,
                           100.0 * (1 - as_files["bytes"] / float(as_files["seed_bytes"]))), counted]
            else:
                said = [intro, "This was not checked by compressing the samples as files: %s."
                        % ("that last step failed" if unchecked == "failed"
                           else "the search was stopped before that last step had finished"),
                        "By the search's own measure it needs %s instead of %s, %.2f %% less than %s."
                        % (_exactly(best["total"]), _exactly(ref["total"]),
                           100.0 * (1 - best["total"] / float(ref["total"])), than), counted]
            if report.get("generation") is not None:
                said.append("The search behind it has tried %s recipes in %d generations."
                            % ("{:,}".format(report["evaluations"]), report["generation"]))
            rec["description"] = _sentences(said, _recipe.MAX_DESCRIPTION)
            if before is not None:               # the same search's model: the better one takes its place ...
                saved = self.save_model(before["name"], rec, replace=True, expect=_digest(before["recipe"]))
                if saved != before["name"]:      # ... unless it was changed while the search ran: then it stays
                    job.say("The model %s was changed while the search ran: it stays as it is, and the new model is "
                            "saved as %s." % (before["name"], saved))
            else:
                saved = self.save_model(p["name"], rec)
            web["model"] = {"name": saved, "digest": _digest(rec)}
            job.share(recipe_text=_recipe.describe(best["recipe"]))
        elif improved and before is not None:
            job.say("The model %s that this search saved before is kept: the new result was not checked by "
                    "compressing the samples as files." % before["name"])
        state = report.get("state")
        if state is not None:
            # kept once more, now that it is known which model the search has saved
            try:
                self.keep_search(p["name"], state)
            except (OSError, ValueError, TypeError) as exc:      # (a full disk; something that is not data)
                job.say("The state of the search could not be kept (%s): it cannot be continued." % exc)
            else:
                job.share(kept={"name": p["name"], "generation": report["generation"],
                                "evaluations": report["evaluations"]})
        job.share(bytes=best["total"], extra=best["extra"], carried=best["carried"], seed_bytes=ref["total"],
                  seed_extra=ref["extra"], seed_name=ref["name"], data_bytes=report["bytes"],
                  evaluations=report["evaluations"], seconds=report["seconds"],
                  stopped_early=bool(report["interrupted"]), improved=improved, saved=saved,
                  replaced=before is not None and saved == before["name"],
                  model=("saved:" + saved) if saved else None, sizes=list(best["sizes"]), as_files=as_files,
                  unchecked=unchecked, found=len(found),
                  cost=evolve.complexity(best["recipe"]) / max(1.0, evolve.complexity(ref["recipe"])),
                  finished=True)

    def _as_files(self, job: Job, pairs: List[Tuple[Any, Optional[FileEntry]]], mine: List[Dict[str, Any]],
                  others: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """What the samples of a search take as compressed files: with each of the recipes in ``mine``
        (``recipe``, and ``carried``: what it adds to a file), and with each of the models the user could
        use instead (``others``: ``how`` holds the arguments for ``codec.compress``, ``carried`` as above,
        ``name``).

        Every sample is compressed the way the Compress tab does it, so the result contains everything the
        search does not see: the model that Automatic chooses for each file, the primer for small files,
        a file that is stored as it is because no model makes it smaller, the header of the file, and
        the recipe itself.  A sample that is a piece of a larger file is compressed as that file would be
        (without the primer if the file is too large for it) and is charged only its share of what a
        model of its own adds to a file.

        Returns ``{"mine": [...], "others": [...]}``.  ``mine`` has one entry for each recipe, in their
        order; ``others`` one for each of the other models, in their order, except those that do not fit
        into the memory there is for a model here (at least one must).  An entry holds ``name``, ``bytes``,
        ``sizes`` (one for each sample) and, in ``others``, ``models`` (what each sample was compressed
        with) and the ``kind`` of the model as ``others`` gave it.  Returns ``None`` if the work was stopped: PuffinZip is being closed, or a job that had
        already been asked to stop was stopped once more.
        """
        with self._lock:
            if self._closing:
                return None
            codec.interrupt(False)               # the search may have been stopped; this last step still runs
        job.begin("Checking the result: compressing your samples as files", closing=True)
        ways = [({"recipe": m["recipe"]}, m["carried"]) for m in mine] + [(o["how"], o["carried"]) for o in others]

        def measure(index: int, way: int) -> Tuple[int, int, int, str]:
            s, entry = pairs[index]
            how, per_file = ways[way]
            part = 1.0
            args: Dict[str, Any] = {"effort": 1, "memory": self.memory}
            if entry is None:
                data = s.arr.tobytes()
            else:
                with open(entry.path, "rb") as fh:
                    fh.seek(s.start)
                    data = fh.read(s.n)
                part = min(1.0, len(data) / float(max(1, entry.size)))
                if entry.size > codec.PRIMER_LIMIT:
                    args["primer"] = False
            try:
                blob = codec.compress(data, **dict(args, **how))
            except codec.MemoryLimitError:
                if way < len(mine):
                    raise
                return index, way, -1, ""        # (a model that cannot be used here is nothing to compare with)
            model = ", ".join(_frame_summary(codec.info(blob))["models"])
            size = len(blob)
            if model == "custom recipe":         # (a piece carries its share of the model, not all of it)
                size -= int(round(per_file * (1.0 - part)))
            return index, way, size, model

        sizes = [[0] * len(pairs) for _way in ways]
        models = [[""] * len(pairs) for _way in ways]
        total = float(sum(len(ways) * s.n for s, _entry in pairs)) or 1.0
        done = 0
        tasks: List[Any] = []
        pool = ThreadPoolExecutor(max_workers=self.threads)
        try:
            tasks.extend(pool.submit(measure, i, way) for i in range(len(pairs)) for way in range(len(ways)))
            for task in as_completed(tasks):
                index, way, size, model = task.result()
                sizes[way][index], models[way][index] = size, model
                done += pairs[index][0].n
                job.advance(done / total, closing=True)
        except KeyboardInterrupt:
            return None
        finally:
            for task in tasks:
                task.cancel()
            pool.shutdown(wait=True)
        rest = [{"name": o["name"], "kind": o.get("kind", "start"), "bytes": sum(sizes[w]), "sizes": sizes[w],
                 "models": models[w]} for w, o in enumerate(others, len(mine)) if min(sizes[w]) >= 0]
        if not rest:
            raise codec.MemoryLimitError("none of the models to compare with fits into the memory for a model")
        return {"mine": [{"name": "recipe %d of the search" % (w + 1), "bytes": sum(sizes[w]), "sizes": sizes[w]}
                         for w in range(len(mine))], "others": rest}


def _unusable(exc: BaseException) -> str:
    """Why a kept search cannot be used, for a sentence: what ``evolve.check_state`` says, or the kind of error."""
    from . import evolve

    if isinstance(exc, evolve.StateError):
        text = str(exc)
        return text[:1].lower() + text[1:]
    return "the saved search cannot be used (%s)" % type(exc).__name__


def _in_order(entries: List[FileEntry]) -> List[FileEntry]:
    """The files in an order that does not depend on how they were chosen: by name and size, and files that agree in
    both by their content.  A search cuts its samples from the files in this order, so the same files - chosen in
    any order, or sent to the page once more after a restart - give the same samples, and a kept search goes on
    exactly where it stopped."""
    ties = collections.Counter((e.name, e.size) for e in entries)

    def content(path: str) -> str:
        h = hashlib.blake2b(digest_size=16)
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    return sorted(entries, key=lambda e: (e.name, e.size, content(e.path) if ties[(e.name, e.size)] > 1 else ""))


def _digest(rec: Dict[str, Any]) -> str:
    """A fingerprint of what a recipe does (its name and description are not part of it)."""
    return hashlib.blake2b(_recipe.to_bytes(rec), digest_size=16).hexdigest()


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _sentences(parts: List[str], limit: int) -> str:
    """Join as many of the sentences ``parts`` - the most important first - as fit into ``limit``
    characters, so that a text which is cut to that length never ends in the middle of one."""
    text = ""
    for part in parts:
        longer = (text + " " + part) if text else part
        if len(longer) > limit:
            break
        text = longer
    return text or parts[0][:limit]


def _exactly(n: float) -> str:
    return "{:,} bytes".format(int(n))


def _human(n: float) -> str:
    n = float(n)
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return ("%d %s" % (n, unit)) if unit == "bytes" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%.1f GB" % n


def _explain(exc: BaseException) -> str:
    """An error of the compressor, in the words of this page."""
    text = str(exc) or type(exc).__name__
    if "min_check" in text:
        return ("This file was not unpacked: " + text.split(": either")[0] + ". Files made by this page always "
                "carry the full check of 4 bytes, so either the file is damaged or it was made with a shorter "
                "check. If you know it was, tick \"Accept a weaker check\" and try again.")
    if "bad magic" in text or "empty input" in text:
        return "This is not a PuffinZip file. Only files made by PuffinZip (their names end in .pz) can be unpacked."
    if isinstance(exc, codec.CorruptDataError):
        return "This file cannot be unpacked: " + text + "."
    return text


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not sys.platform.startswith("win")

    def __init__(self, address: Tuple[str, int], app: App, any_host: bool = False, verbose: bool = False) -> None:
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, Handler)
        self.app = app
        self.verbose = verbose
        port = self.server_address[1]
        #: the Host values that are accepted (``None``: any - when listening on other addresses than this computer's)
        self.hosts: Optional[set] = None if any_host else {
            "%s:%d" % (h, port) for h in ("127.0.0.1", "localhost", "[::1]")}

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, socket.timeout, TimeoutError)):
            return                                       # the browser went away: nothing to report
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PuffinZip"
    sys_version = ""
    timeout = 120                                        # seconds a connection may stay silent

    # ---- plumbing -----------------------------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:                          # type: ignore[attr-defined]
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), format % args))

    def _send(self, status: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers(extra)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _common_headers(self, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", _CSP)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        if self._unread:
            # the body of this request was not read: the connection cannot be used for another request
            self.send_header("Connection", "close")
            self.close_connection = True

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _length(self) -> int:
        if self.headers.get("Transfer-Encoding"):
            raise WebError(411, "This server needs a Content-Length.")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise WebError(411, "This server needs a Content-Length.")
        if length < 0:
            raise WebError(400, "Bad Content-Length.")
        return length

    def _body(self, limit: int) -> bytes:
        length = self._length()
        if length > limit:
            raise WebError(413, "The request is too large.")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ConnectionError("the request ended early")
        self._unread = False
        return data

    def _json_body(self) -> Any:
        try:
            return json.loads(self._body(MAX_JSON).decode("utf-8"))
        except (ValueError, RecursionError):
            raise WebError(400, "The request is not valid JSON.")

    def _may(self, app: "App", method: str, parts: List[str], query: Dict[str, str]) -> bool:
        """Does this request carry the secret - or, if it fetches one file, the key of that file's link?"""
        token = self.headers.get("X-PuffinZip-Token")
        if token and hmac.compare_digest(token.encode("utf-8", "replace"), app.token.encode()):
            return True
        key = query.get("k")
        if key and method == "GET" and len(parts) == 3 and parts[0] in ("files", "models") and parts[2] == "download":
            return hmac.compare_digest(key.encode("utf-8", "replace"), app.download_key(parts[0], parts[1]).encode())
        return False

    # ---- the methods ---------------------------------------------------------------------------------
    def do_GET(self) -> None:
        self._handle("GET")

    def do_HEAD(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def _handle(self, method: str) -> None:
        self._unread = (self.headers.get("Content-Length") or "0").strip() not in ("", "0") or \
            bool(self.headers.get("Transfer-Encoding"))
        try:
            self._route(method)
        except WebError as exc:
            self._json(exc.status, {"error": exc.message})
        except (ConnectionError, socket.timeout, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            traceback.print_exc()
            try:
                self._json(500, {"error": "Internal error (%s) - please report this." % type(exc).__name__})
            except OSError:
                pass
            self.close_connection = True

    def _route(self, method: str) -> None:
        server = self.server
        app: App = server.app                            # type: ignore[attr-defined]
        hosts = server.hosts                             # type: ignore[attr-defined]
        if hosts is not None and (self.headers.get("Host") or "").lower() not in hosts:
            raise WebError(403, "This address is not allowed - open the link that PuffinZip printed.")
        url = urlsplit(self.path)
        path = url.path
        query = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True, errors="replace").items()}

        # The page itself holds no secret, so anybody may have it.  (The secret in the link that opens it is
        # read by the page's script; the server takes no notice of it here.)
        if path == "/" or path in _STATIC:
            if method != "GET":
                raise WebError(405, "Not allowed.")
            if path == "/":
                with open(os.path.join(_WEB_DIR, "index.html"), "r", encoding="utf-8") as fh:
                    body = fh.read().replace("{{VERSION}}", __version__).encode("utf-8")
                ctype = "text/html; charset=utf-8"
            else:
                fname, ctype = _STATIC[path]
                with open(os.path.join(_WEB_DIR, fname), "rb") as fh:
                    body = fh.read()
            self._send(200, body, ctype)
            return
        if not path.startswith("/api/"):
            raise WebError(404, "There is no such page.")

        # Everything below is the data.  First: was this request caused by another site?  A browser says so
        # itself (Sec-Fetch-Site; Origin on requests that change something); other programs send neither.
        if (self.headers.get("Sec-Fetch-Site") or "same-origin").lower() not in ("same-origin", "none"):
            raise WebError(403, "Requests from other pages are not accepted.")
        if method != "GET":
            origin = self.headers.get("Origin")
            if origin and origin != "null" and origin.lower() != "http://" + (self.headers.get("Host") or "").lower():
                raise WebError(403, "Requests from other pages are not accepted.")
        parts = [unquote(part, errors="replace") for part in path[5:].split("/")]
        if parts != ["session"] and not self._may(app, method, parts, query):
            raise WebError(401, _LOCKED)
        handler = getattr(self, "_api_" + parts[0], None) if parts[0].isalpha() else None
        if handler is None:
            raise WebError(404, "There is no such page.")
        handler(app, method, parts[1:], query)

    # ---- the API --------------------------------------------------------------------------------------
    def _api_session(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        """The only request that needs no secret: it is how the page that the browser was started with gets it."""
        if method != "POST" or rest:
            raise WebError(405, "Not allowed.")
        body = self._json_body()
        token = app.redeem(body.get("key")) if isinstance(body, dict) else None
        if token is None:
            raise WebError(401, _LOCKED)
        self._json(200, {"token": token})

    def _api_state(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if method != "GET" or rest:
            raise WebError(405, "Not allowed.")
        self._json(200, app.state())

    def _api_files(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if not rest and method == "POST":
            entry = app.receive(query.get("name", ""), self._length(), self.rfile)
            self._unread = False
            self._json(201, entry.public())
        elif len(rest) == 1 and method == "DELETE":
            app.remove_file(rest[0])
            self._json(200, {"ok": True})
        elif len(rest) == 2 and rest[1] == "download" and method == "GET":
            entry = app.file(rest[0])
            self._file(entry.path, entry.name)
        else:
            raise WebError(405, "Not allowed.")

    def _file(self, path: str, name: str, ctype: str = "application/octet-stream") -> None:
        try:
            fh = open(path, "rb")
        except OSError:
            raise WebError(404, "That file is not in the list any more.")
        with fh:
            size = os.fstat(fh.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self._common_headers({"Content-Disposition": _disposition(name)})
            self.end_headers()
            if self.command == "HEAD":
                return
            left = size
            while left:
                chunk = fh.read(min(CHUNK, left))
                if not chunk:
                    raise ConnectionError("the file ended early")
                self.wfile.write(chunk)
                left -= len(chunk)

    def _api_jobs(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if not rest and method == "POST":
            self._json(201, app.submit(self._json_body()).public(True))
        elif len(rest) == 1 and method == "GET":
            self._json(200, app.job(rest[0]).public(True))
        elif len(rest) == 1 and method == "DELETE":
            app.forget(rest[0])
            self._json(200, {"ok": True})
        elif len(rest) == 2 and rest[1] == "cancel" and method == "POST":
            self._json(200, app.cancel(rest[0]).public(True))
        else:
            raise WebError(405, "Not allowed.")

    def _api_models(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if not rest and method == "POST":
            # a recipe file (for example best.json written by "puffinzip evolve") is added to the list
            try:
                rec = _recipe.from_json(self._body(MAX_JSON).decode("utf-8"))
            except (ValueError, TypeError, KeyError, RecursionError) as exc:
                raise WebError(400, "This is not a PuffinZip recipe: %s" % exc)
            name = app.save_model(query.get("name", ""), rec)
            self._json(201, {"id": "saved:" + name, "name": name})
        elif len(rest) == 1 and method == "GET":
            self._json(200, app.model_details(rest[0]))
        elif len(rest) == 1 and method == "DELETE":
            app.delete_model(rest[0][6:] if rest[0].startswith("saved:") else rest[0])
            self._json(200, {"ok": True})
        elif len(rest) == 2 and rest[1] == "download" and method == "GET":
            details = app.model_details(rest[0])
            name = rest[0][6:] if rest[0].startswith("saved:") else rest[0]
            body = details["json"].encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8",
                       {"Content-Disposition": _disposition(name + ".json")})
        else:
            raise WebError(405, "Not allowed.")

    def _api_searches(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if not rest and method == "GET":
            self._json(200, {"searches": app.kept_searches()})
        elif len(rest) == 1 and method == "DELETE":
            app.delete_search(rest[0])
            self._json(200, {"ok": True})
        else:
            raise WebError(405, "Not allowed.")

    def _api_shutdown(self, app: App, method: str, rest: List[str], query: Dict[str, str]) -> None:
        if method != "POST" or rest:
            raise WebError(405, "Not allowed.")
        self._json(200, {"ok": True})
        if app.on_shutdown is not None:
            threading.Thread(target=app.on_shutdown, daemon=True).start()


# ---------------------------------------------------------------------------
# starting it
# ---------------------------------------------------------------------------

def make_server(app: App, host: str = "127.0.0.1", port: int = DEFAULT_PORT, verbose: bool = False) -> Server:
    """Bind the server; if ``port`` is taken the next twenty are tried (``port`` 0: any free one)."""
    if not 0 <= port <= 65535:
        raise OSError("a port is a number from 0 to 65535, not %d" % port)
    local = host in ("127.0.0.1", "localhost", "::1")
    last: Optional[OSError] = None
    highest = min(65535, port + 20)
    for candidate in ([0] if port == 0 else range(port, highest + 1)):
        try:
            return Server((host, candidate), app, any_host=not local, verbose=verbose)
        except OSError as exc:
            last = exc
    raise OSError("no free port from %d to %d (%s)" % (port, highest, last))


def _jit_switched_off() -> bool:
    """Is the fast engine off because the user said so (and not because Numba is missing)?"""
    return os.environ.get("PUFFINZIP_NO_JIT", "").strip() not in ("", "0", "false", "False")


def _can_open_browser() -> bool:
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _tell(out: Any, text: str) -> None:
    """Write to the terminal - which may be gone (its window was closed) or may never have been there (the
    program was started without one: ``out`` is ``None``), and that must not stop anything."""
    if out is None or not text:
        return
    try:
        out.write(text)
        out.flush()
    except (OSError, ValueError):
        try:                                             # give Python's last flush at exit somewhere to go
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, out.fileno())
            os.close(null)
        except (OSError, ValueError, AttributeError):
            pass


class _End:
    """Has the program been asked to end?

    The question is put by a signal handler, and a signal handler runs in the middle of whatever the main
    thread is doing at that moment - also in the middle of the handler of another signal, or of the wait
    below.  So nothing here takes a lock.  (``threading.Event`` does, in ``set`` and in ``wait``.  Two end
    signals in the same instant - closing a terminal window sends two - then wait for each other for ever:
    the program does not end, keeps serving the page, and no further signal gets through.)
    """

    def __init__(self) -> None:
        self.asked = False

    def ask(self, *_: Any) -> None:
        self.asked = True

    def wait(self) -> None:
        while not self.asked:
            time.sleep(0.05)                                 # (Ctrl-C ends the sleep; so does a signal)


def _on_end_signals(action: Callable[[], None]) -> Dict[Any, Any]:
    """Let the signals that end a program - its terminal window was closed, ``kill``, logging out - call
    ``action`` instead of ending it on the spot.  Returns what was in force before (for ``_restore``).

    Only a signal that would end the program is taken over: one that is being ignored (``nohup``) stays
    ignored.  Ctrl-C is not touched; it arrives as ``KeyboardInterrupt``.

    ``action`` runs inside the signal handler, possibly inside itself (see ``_End``): it must not take a
    lock, write to a file or wait for anything.
    """
    import signal

    before: Dict[Any, Any] = {}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):           # (each of them exists on some systems only)
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            if signal.getsignal(sig) is signal.SIG_DFL:
                before[sig] = signal.signal(sig, lambda *_: action())
        except (ValueError, OSError):                        # not the main thread, or not allowed here
            pass
    return before


def _restore(before: Dict[Any, Any]) -> None:
    import signal

    for sig, handler in before.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def _greeting(app: App, server: Server, host: str, base: str, swept: str) -> str:
    text = "\nPuffinZip %s is running. Open this link in your browser:\n\n    %s?token=%s\n\n" % (
        __version__, base, app.token)
    if server.hosts is None:
        text += ("WARNING: the page can be reached from other computers (--host %s). Anyone who learns the\n"
                 "link above can use it, and the connection is not encrypted. Use this on a network you trust.\n\n"
                 % host)
    else:
        text += ("The page works on this computer only. Files you give it are copied to a temporary folder\n"
                 "(%s)\nthat is removed when you stop PuffinZip.\n\n" % app.work_dir)
    text += swept
    if not _jit.HAVE_NUMBA:
        if _jit_switched_off():
            text += ("The fast engine is switched off (PUFFINZIP_NO_JIT is set): PuffinZip runs in slow mode,\n"
                     "about a thousand times slower.\n\n")
        else:
            text += ("Numba is not installed: PuffinZip runs in slow mode (about a thousand times slower).\n"
                     "Install it with:  pip install numba\n\n")
    return text + "Press Ctrl-C in this window to stop it.\n"


def _no_more_ctrl_c(before: Dict[Any, Any]) -> None:
    """From here on Ctrl-C does nothing (until ``_restore``): what follows is short and has to be done."""
    import signal

    try:
        old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):                            # not the main thread
        return
    before.setdefault(signal.SIGINT, old)


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT, open_browser: bool = True,
          data_dir: Optional[str] = None, max_upload: int = DEFAULT_MAX_UPLOAD, verbose: bool = False) -> int:
    """Run the page until it is ended: Ctrl-C, the page's "Quit" button, a closed terminal window or
    ``kill``.  All of these stop the job that is running (a search keeps the best model it has found) and
    remove the temporary folder - also Ctrl-C pressed twice or held down, which only shortens the wait for
    the job, and also a start that fails.  Must be called in the main thread."""
    out = sys.stdout
    swept = "".join("An earlier run of PuffinZip was ended without a chance to clean up; its temporary folder\n"
                    "(%s) has been removed now.\n\n" % folder for folder in sweep_leftovers())
    before: Dict[Any, Any] = {}
    app = App(data_dir=data_dir, max_upload=max_upload)
    try:
        try:
            server = make_server(app, host, port, verbose)
        except (OSError, OverflowError) as exc:
            app.close()
            _tell(out, swept)
            _tell(sys.stderr, "puffinzip: cannot start the web page: %s\n" % exc)
            return 1
        shown = "[%s]" % host if ":" in host else ("127.0.0.1" if host == "0.0.0.0" else host)
        base = "http://%s:%d/" % (shown, server.server_address[1])
        end = _End()
        app.on_shutdown = end.ask
        before.update(_on_end_signals(end.ask))
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2},
                         name="puffinzip-web", daemon=True).start()
        _tell(out, _greeting(app, server, host, base, swept))
        if open_browser and _can_open_browser():
            def launch() -> None:
                import webbrowser

                try:
                    webbrowser.open("%s?key=%s" % (base, app.one_time_key()))
                except Exception:
                    pass                                 # the link is printed above
            threading.Thread(target=launch, daemon=True).start()
        try:
            end.wait()
        except KeyboardInterrupt:
            pass
        app.stop()                                       # first of all, because it costs no time: the job
        _tell(out, "\nStopping PuffinZip ...\n")         # starts to stop while the rest (which can take a
        server.shutdown()                                # moment) is being done
        server.server_close()
        app.close()
    except KeyboardInterrupt:                            # Ctrl-C once more: do not wait that long for the job
        _no_more_ctrl_c(before)
        app.close(2.0)
    except BaseException:                                # a mistake in this program: leave nothing behind
        app.close(2.0)
        raise
    finally:
        _restore(before)
    return 0
