"""A page in the browser for PuffinZip: ``python -m puffinzip web``.

The command starts a small web server on this computer and opens its page in
the browser.  The page can compress and unpack files, compare PuffinZip with
gzip, bzip2 and xz on your own files, and run the evolution search with a
live chart.  Only the Python standard library is used - nothing extra has to
be installed, and the page loads nothing from the internet.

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
  folder that is removed when the server stops; the server never opens a
  path that a request names.

One job runs at a time (the compressor uses all the cores that are useful by
itself); further jobs wait in a queue.  The models found by the evolution
search are kept in a folder of their own, so they survive a restart:
``~/.local/share/puffinzip/models`` on Linux.

The interface between the page and the server
---------------------------------------------
Answers are JSON unless noted; an error is ``{"error": "a sentence for the
user"}`` with a fitting status code.  ``ID`` is the id the server gave.

====== ========================== ==================================================
POST   /api/session               ``{"key": the key the browser was started with}``;
                                  answers ``{"token": the secret}``, once.  The
                                  only request that needs no secret.
GET    /api/state                 everything the page shows: engine, files, jobs,
                                  models, the other compressors, limits.  Files
                                  and models come with their download link.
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
POST   /api/shutdown              the "Quit" button
====== ========================== ==================================================

What a job takes and gives back is documented at the functions that check
(``App._params_...``) and run it (``App._run_...``).
"""
from __future__ import annotations

import bz2
import collections
import hmac
import json
import lzma
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlsplit

from . import __version__, _jit, codec, presets, primer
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
MAX_EVOLVE_FILES = 500
CHUNK = 1 << 18
LOG_LINES = 400
HISTORY_POINTS = 2000
SESSION_KEY_SECONDS = 120.0             # how long the key that the browser is started with can be used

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

    def __init__(self, key: str, label: str, cost: float, make: Callable[[int], Any]) -> None:
        self.key = key
        self.label = label
        self.cost = cost                     # rough share of PuffinZip's own time, for the progress bar
        self.make = make                     # input size -> an object with compress(chunk) and flush()


_TOOLS: Optional[List[_Tool]] = None


def baseline_tools() -> List[_Tool]:
    """The standard compressors available here, each at its strongest setting.

    ``gzip`` is the deflate method as the zlib library writes it (a real
    ``.gz`` file is 12 bytes longer).  zstd and brotli are included when their
    Python packages are installed (``pip install zstandard brotli``).
    """
    global _TOOLS
    if _TOOLS is None:
        _TOOLS = _find_tools()
    return list(_TOOLS)


def _find_tools() -> List[_Tool]:
    tools = [
        _Tool("gzip", "gzip -9", 0.04, lambda n: zlib.compressobj(9)),
        _Tool("bzip2", "bzip2 -9", 0.10, lambda n: bz2.BZ2Compressor(9)),
        _Tool("xz", "xz -9e", 0.45, lambda n: lzma.LZMACompressor(preset=9 | lzma.PRESET_EXTREME)),
    ]
    try:
        import zstandard

        def zstd(level: int) -> Callable[[int], Any]:
            def make(n: int) -> Any:
                params = zstandard.ZstdCompressionParameters.from_level(level, source_size=n)
                return zstandard.ZstdCompressor(compression_params=params).compressobj(size=n)
            return make

        tools.append(_Tool("zstd-19", "zstd -19", 0.30, zstd(19)))
        tools.append(_Tool("zstd-22", "zstd --ultra -22", 0.50, zstd(22)))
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

        tools.append(_Tool("brotli", "brotli -q 11", 1.0, lambda n: _Brotli()))
    except Exception:
        pass
    return tools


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
              clock: Optional[float] = None, unknown: bool = False) -> None:
        """Start the next stage.  Its progress comes from a meter, from a clock (a
        duration in seconds), from ``advance`` - or is not known (``unknown``)."""
        self.check()
        with self._lock:
            self._units_done += self._units_stage
            self._units_stage = float(units)
            self.stage = stage
            self.step += 1
            self._meter = meter
            self._clock = (time.time(), clock) if clock else None
            self._frac = None if (meter is not None or clock or unknown) else 0.0

    def advance(self, fraction: float) -> None:
        with self._lock:
            self._frac = max(0.0, min(1.0, fraction))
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
        self.work_dir = tempfile.mkdtemp(prefix="puffinzip-web-")
        self.max_upload = int(max_upload)
        self.max_output = DEFAULT_MAX_OUTPUT
        self.memory = int(memory)
        self.threads = int(threads) if threads else default_threads(self.memory)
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
        self._closing = False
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
                "the key first: stop PuffinZip (Ctrl-C) and start it again with --no-browser.\n")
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
            raise WebError(507, "Not enough free disk space for %s: it needs %s, and %s are free in %s."
                           % (what, _human(size), _human(free), self.work_dir))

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

    def save_model(self, name: str, rec: Dict[str, Any], replace: bool = False) -> str:
        """Write ``rec`` into the models folder; returns the name used (a number is added if it is taken)."""
        if name == "auto" or name in presets.ALL_NAMES:
            raise WebError(400, "'%s' is the name of a built-in model - please choose another one." % name)
        path = self._model_path(name)
        rec = _recipe.validate(dict(rec, name=name))
        if len(_recipe.to_bytes(rec)) > codec.MAX_RECIPE_BYTES:
            raise WebError(400, "This recipe is too large to be stored inside a compressed file.")
        os.makedirs(self.models_dir, exist_ok=True)
        with self._lock:
            final = name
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
            "files": files, "jobs": jobs, "models": builtin + saved,
            "tools": [{"key": t.key, "label": t.label, "cost": t.cost} for t in baseline_tools()],
            "folders": {"work": self.work_dir, "models": self.models_dir},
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

    def close(self) -> None:
        """Stop the work and remove the temporary folder."""
        with self._lock:
            self._closing = True
            for job in self._jobs.values():
                if job.state in ("queued", "running"):
                    job.cancel = True
            codec.interrupt()
            self._wake.notify_all()
        self._worker.join(15.0)
        codec.interrupt(False)
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def _work(self) -> None:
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
        entries = self._many_files(body, MAX_COMPARE_FILES)
        params = {"files": [e.id for e in entries], "model": self._model_param(body),
                  "effort": self._int(body, "effort", 1, 0, 2)}
        return params, params["files"], "Compare on %d file%s" % (len(entries), "" if len(entries) == 1 else "s")

    def _params_evolve(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], str]:
        if not _jit.HAVE_NUMBA:
            raise WebError(400, "The evolution search needs Numba (pip install numba): without it every "
                                "attempt would take minutes instead of seconds.")
        entries = self._many_files(body, MAX_EVOLVE_FILES)
        name = body.get("name", "my-model")
        if not isinstance(name, str):
            raise WebError(400, "The name of the model is missing.")
        self._model_path(name)
        if name == "auto" or name in presets.ALL_NAMES:
            raise WebError(400, "'%s' is the name of a built-in model - please choose another one." % name)
        start = body.get("start", [])
        if not isinstance(start, list) or len(start) > 8 or not all(isinstance(s, str) for s in start):
            raise WebError(400, "'start' must be a list of model names.")
        for s in start:
            if s == "auto" or s in presets.FAMILIES:
                raise WebError(400, "The search starts from single models, not from '%s'." % s)
            self.load_model(s)
        params: Dict[str, Any] = {
            "files": [e.id for e in entries], "name": name, "start": list(start),
            "minutes": self._number(body, "minutes", 5.0, 0.05, 24 * 60.0),
            "population": self._int(body, "population", 8, 2, 64),
            "seed": self._int(body, "seed", 1, 0, 2 ** 31 - 1),
            "slowdown": self._number(body, "slowdown", 1.15, 1.0, 3.0),
            "sample_kb": self._int(body, "sample_kb", 256, 4, 4096),
            "total_mb": self._number(body, "total_mb", 3.0, 0.05, 64.0),
        }
        if body.get("max_evaluations") is not None:
            params["max_evaluations"] = self._int(body, "max_evaluations", 0, 1, 10 ** 9)
        if body.get("workers") is not None:
            params["workers"] = self._int(body, "workers", 1, 1, 256)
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

    def _baseline(self, job: Job, tool: _Tool, entry: FileEntry, stage: str) -> Dict[str, Any]:
        job.begin(stage, entry.size * tool.cost)
        comp = tool.make(entry.size)
        size = 0
        done = 0
        t0 = time.perf_counter()
        with open(entry.path, "rb") as fh:
            while True:
                chunk = fh.read(CHUNK)
                if not chunk:
                    break
                size += len(comp.compress(chunk))
                done += len(chunk)
                job.advance(done / float(max(1, entry.size)))
        size += len(comp.flush())
        return {"key": tool.key, "label": tool.label, "size": size, "seconds": time.perf_counter() - t0}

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
                                      min_check=p["min_check"], meter=meter)
        seconds = time.perf_counter() - t0
        result = self._adopt(job, out, _unpacked_name(entry.name), "unpacked from " + entry.name)
        job.share(output=result.public(), size=n, seconds=seconds)

    def _run_compare(self, job: Job) -> None:
        p = job.params
        entries = [self.file(fid) for fid in p["files"]]
        tools = baseline_tools()
        per_byte = 2.0 + sum(t.cost for t in tools)
        job.plan(sum(e.size for e in entries) * per_byte, len(entries) * (2 + len(tools)))
        job.share(tools=[{"key": t.key, "label": t.label} for t in tools], rows=[], files=len(entries))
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
            for tool in tools:
                res = self._baseline(job, tool, entry, "%s: %s" % (entry.name, tool.label))
                row["baselines"][tool.key] = {"size": res["size"], "seconds": res["seconds"]}
            rows.append(row)
            job.share(rows=list(rows))
        totals = {"size": sum(r["size"] for r in rows), "puffinzip": sum(r["puffinzip"]["size"] for r in rows),
                  "seconds": sum(r["puffinzip"]["seconds"] for r in rows),
                  "baselines": {t.key: {"size": sum(r["baselines"][t.key]["size"] for r in rows),
                                        "seconds": sum(r["baselines"][t.key]["seconds"] for r in rows),
                                        "wins": sum(1 for r in rows
                                                    if r["puffinzip"]["size"] < r["baselines"][t.key]["size"])}
                                for t in tools},
                  "wins_all": sum(1 for r in rows if all(r["puffinzip"]["size"] < b["size"]
                                                         for b in r["baselines"].values()))}
        job.share(totals=totals)

    def _run_evolve(self, job: Job) -> None:
        from . import evolve

        p = job.params
        entries = [self.file(fid) for fid in p["files"]]
        names = {os.path.basename(e.path): e.name for e in entries}
        job.plan(0, 3)
        job.begin("Preparing the samples", unknown=True)
        try:
            samples = evolve.load_samples([e.path for e in entries], sample_bytes=p["sample_kb"] << 10,
                                          max_total=int(p["total_mb"] * (1 << 20)), seed=p["seed"])
        except ValueError:
            raise WebError(400, "None of these files can be used as a sample: each must hold at least 256 bytes.")
        for s in samples:
            s.name = names.get(s.name, s.name)
        samples.sort(key=lambda s: s.name)
        job.share(samples=[{"name": s.name, "size": s.n, "kind": "text" if s.text else "binary"} for s in samples],
                  input_bytes=sum(s.n for s in samples), history=[], evaluations=0)
        seeds = None
        if p["start"]:
            seeds = []
            for model in p["start"]:
                preset, rec = self.load_model(model)
                seeds.append(rec if rec is not None else presets.get(preset))
        history: List[Dict[str, Any]] = []
        searching = [False]

        def progress(state: Dict[str, Any]) -> None:
            if state["phase"] == "seeds":
                job.advance(state["done"] / float(max(1, state["total"])))
                return
            if not searching[0]:
                searching[0] = True
                left = max(1.0, p["minutes"] * 60.0 - state["seconds"])
                job.begin("Searching: trying changes, keeping what makes the samples smaller", clock=left)
                job.share(seed_bytes=state["seed_bytes"])
            if state["improved"]:
                history.append({"seconds": round(state["seconds"], 1), "evaluations": state["evaluations"],
                                "bytes": state["bytes"], "note": state["note"]})
                if len(history) > HISTORY_POINTS:        # an all-night run: keep every other old point
                    del history[1:len(history) // 2:2]
                job.share(history=list(history), bytes=state["bytes"])
            job.share(evaluations=state["evaluations"], seconds=round(state["seconds"], 1))

        job.begin("Measuring the starting models on your samples")
        # The page promises the smallest result that is at most so much slower than the best built-in
        # model: speed_weight=0 makes the size all that counts (so "the best so far" never gets larger),
        # max_slowdown is the limit.
        report = evolve.evolve(samples, seeds, minutes=p["minutes"], max_evaluations=p.get("max_evaluations"),
                               population=p["population"], workers=p.get("workers"),
                               max_slowdown=p["slowdown"], speed_weight=0.0, seed=p["seed"],
                               memory=self.memory, log=job.say, progress=progress)
        improved = report["bytes"] < report["seed_bytes"]
        saved = None
        if improved:
            rec = dict(report["recipe"])
            rec["description"] = ("Evolved on %d sample%s (%s): %s instead of %s, %.2f %% smaller than the best "
                                  "built-in model." % (len(samples), "" if len(samples) == 1 else "s",
                                                       _human(report["input_bytes"]), _human(report["bytes"]),
                                                       _human(report["seed_bytes"]),
                                                       100.0 * (1 - report["bytes"] / float(report["seed_bytes"]))))
            saved = self.save_model(p["name"], rec)
            job.share(recipe_text=_recipe.describe(report["recipe"]))
        job.share(bytes=report["bytes"], seed_bytes=report["seed_bytes"], evaluations=report["evaluations"],
                  seconds=report["seconds"], stopped_early=bool(report["interrupted"]), improved=improved,
                  saved=saved, model=("saved:" + saved) if saved else None, sizes=list(report["sizes"]),
                  cost=report["complexity"] / max(1.0, report["seed_complexity"]), finished=True)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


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
    local = host in ("127.0.0.1", "localhost", "::1")
    last: Optional[OSError] = None
    for candidate in ([0] if port == 0 else range(port, min(65535, port + 20) + 1)):
        try:
            return Server((host, candidate), app, any_host=not local, verbose=verbose)
        except OSError as exc:
            last = exc
    raise OSError("no free port from %d to %d (%s)" % (port, port + 20, last))


def _jit_switched_off() -> bool:
    """Is the fast engine off because the user said so (and not because Numba is missing)?"""
    return os.environ.get("PUFFINZIP_NO_JIT", "").strip() not in ("", "0", "false", "False")


def _can_open_browser() -> bool:
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def serve(host: str = "127.0.0.1", port: int = DEFAULT_PORT, open_browser: bool = True,
          data_dir: Optional[str] = None, max_upload: int = DEFAULT_MAX_UPLOAD, verbose: bool = False) -> int:
    """Run the page until Ctrl-C (or the page's "Quit" button).  Must be called in the main thread."""
    app = App(data_dir=data_dir, max_upload=max_upload)
    try:
        server = make_server(app, host, port, verbose)
    except OSError as exc:
        app.close()
        sys.stderr.write("puffinzip: cannot start the web page: %s\n" % exc)
        return 1
    shown = "[%s]" % host if ":" in host else ("127.0.0.1" if host == "0.0.0.0" else host)
    base = "http://%s:%d/" % (shown, server.server_address[1])
    done = threading.Event()
    app.on_shutdown = done.set
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2},
                              name="puffinzip-web", daemon=True)
    thread.start()
    out = sys.stdout
    out.write("\nPuffinZip %s is running. Open this link in your browser:\n\n    %s?token=%s\n\n"
              % (__version__, base, app.token))
    if server.hosts is None:
        out.write("WARNING: the page can be reached from other computers (--host %s). Anyone who learns the\n"
                  "link above can use it, and the connection is not encrypted. Use this on a network you trust.\n\n"
                  % host)
    else:
        out.write("The page works on this computer only. Files you give it are copied to a temporary folder\n"
                  "(%s)\nthat is removed when you stop PuffinZip.\n\n" % app.work_dir)
    if not _jit.HAVE_NUMBA:
        if _jit_switched_off():
            out.write("The fast engine is switched off (PUFFINZIP_NO_JIT is set): PuffinZip runs in slow mode,\n"
                      "about a thousand times slower.\n\n")
        else:
            out.write("Numba is not installed: PuffinZip runs in slow mode (about a thousand times slower).\n"
                      "Install it with:  pip install numba\n\n")
    out.write("Press Ctrl-C in this window to stop it.\n")
    out.flush()
    if open_browser and _can_open_browser():
        def launch() -> None:
            import webbrowser

            try:
                webbrowser.open("%s?key=%s" % (base, app.one_time_key()))
            except Exception:
                pass                                     # the link is printed above
        threading.Thread(target=launch, daemon=True).start()
    try:
        while not done.wait(0.2):                        # (a wait with a time limit: Windows needs it to see Ctrl-C)
            pass
    except KeyboardInterrupt:
        pass
    out.write("\nStopping PuffinZip ...\n")
    out.flush()
    try:
        server.shutdown()
        server.server_close()
        app.close()
    except KeyboardInterrupt:                            # a second Ctrl-C: do not wait
        shutil.rmtree(app.work_dir, ignore_errors=True)
    return 0
