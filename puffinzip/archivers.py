"""The strongest archive programs installed on this computer, for comparisons.

PuffinZip is always compared with the compression libraries that come with
Python - deflate (gzip), bzip2 and xz - and with zstd and brotli when their
Python packages are installed.  The programs that compress hardest are not
libraries but separate programs: 7-Zip, zpaq, lrzip, bzip3 and zstd in its
long-range mode.  When they are installed (on Debian, Ubuntu or Pop!_OS::

    sudo apt install 7zip zpaq lrzip bzip3 zstd

- older systems call the 7-Zip package ``p7zip-full`` and have no bzip3, and
``apt`` installs nothing if it cannot find one of the names, so leave those
out), this module runs them on a copy of a file, measures the size of what
they write and the time they take, unpacks the result again and checks that
it is exactly the original.  A size only counts after that check.

Every program is started with a fixed list of arguments (no shell), in a new,
private folder, on a copy of the file called ``data``: no name or path that
somebody else chose is ever handed to it.  Each runs with its strongest
setting, and with as many threads as it is given (for 7-Zip's LZMA2 more than
two threads split the work into blocks, which costs a little size).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

INSTALL_HINT = "sudo apt install 7zip zpaq lrzip bzip3 zstd"
INSTALL_NOTE = ("On Debian, Ubuntu or Pop!_OS: %s  (if apt cannot find one of them, leave it out: older systems "
                "have no bzip3 and call 7zip p7zip-full)." % INSTALL_HINT)

_STDERR_KEEP = 2000          # bytes of a program's error output that are kept for the message


class ArchiverError(RuntimeError):
    """An archive program failed, or its result did not unpack to the original."""


def _mib(n: int, low: int, high: int) -> int:
    """The smallest power of two of MiB, between ``low`` and ``high``, that holds ``n`` bytes."""
    mb = low
    while mb < high and (mb << 20) < n:
        mb *= 2
    return mb


class Archiver:
    """One archive program at one setting.

    ``pack(n, threads)`` and ``unpack(threads)`` give the argument lists (after
    the program itself); they are run in a private folder that holds the input
    as ``data``.  The archive is called ``archive``; a list given with
    ``*_stdout`` writes its result to standard output, which goes to that file
    (packing) or to ``out/data`` (unpacking).
    """

    def __init__(self, key: str, label: str, kind: str, about: str, package: str, programs: List[str],
                 archive: str, pack: Callable[[int, int], List[str]], pack_stdout: bool,
                 unpack: Callable[[int], List[str]], unpack_stdout: bool, cost: float) -> None:
        self.key = key
        self.label = label
        self.kind = kind                    # how it works, in two or three words
        self.about = about                  # one sentence for the page and the documentation
        self.package = package              # the Debian / Ubuntu package that has the program
        self.programs = programs            # names to look for, the first one found is used
        self.archive = archive
        self.pack = pack
        self.pack_stdout = pack_stdout
        self.unpack = unpack
        self.unpack_stdout = unpack_stdout
        # packing and unpacking together, per byte, against PuffinZip packing with one thread (measured on the
        # 45 files of the benchmark sets, one thread each), for progress bars and estimates
        self.cost = cost
        self.program: Optional[str] = None  # full path, once found

    def public(self) -> Dict[str, Any]:
        return {"key": self.key, "label": self.label, "kind": self.kind, "about": self.about,
                "package": self.package, "cost": self.cost, "installed": self.program is not None}


def _catalogue() -> List[Archiver]:
    # (7-Zip and zpaq add their extension to an archive name that has none, so the names carry it)
    def seven(method: Callable[[int], List[str]]) -> Callable[[int, int], List[str]]:
        def argv(n: int, threads: int) -> List[str]:
            return ["a", "-t7z"] + method(n) + ["-mmt=%d" % threads, "-bd", "-bso0", "-bsp0", "-y",
                                                "archive.7z", "data"]
        return argv

    def zpaq(level: str) -> Callable[[int, int], List[str]]:
        return lambda n, threads: ["add", "archive.zpaq", "data", level, "-t%d" % threads]

    return [
        Archiver("7z-lzma2", "7-Zip LZMA2 ultra", "dictionary (LZ)",
                 "The usual .7z setting at its strongest (-mx=9), with a dictionary as large as the file "
                 "(64 to 256 MiB).", "7zip", ["7z", "7zz", "7za"], "archive.7z",
                 seven(lambda n: ["-m0=lzma2", "-mx=9", "-md=%dm" % _mib(n, 64, 256)]), False,
                 lambda t: ["e", "-so", "-bd", "archive.7z"], True, 0.4),
        Archiver("7z-ppmd", "7-Zip PPMd ultra", "context modelling (PPM)",
                 "7-Zip's method for text: predicts each byte from the bytes before it (-m0=PPMd -mx=9).",
                 "7zip", ["7z", "7zz", "7za"], "archive.7z",
                 seven(lambda n: ["-m0=PPMd", "-mx=9"]), False,
                 lambda t: ["e", "-so", "-bd", "archive.7z"], True, 0.2),
        Archiver("bzip3", "bzip3", "block sorting (BWT)",
                 "A modern successor of bzip2, with the whole file in one block (up to 511 MiB).", "bzip3",
                 ["bzip3"], "archive",
                 lambda n, t: ["-e", "-b", str(min(511, max(1, -(-n >> 20)))), "-j", str(t), "-c", "data"], True,
                 lambda t: ["-d", "-j", str(t), "-c", "archive"], True, 0.1),
        Archiver("zstd-long", "zstd --ultra -22 --long", "dictionary (LZ), long range",
                 "zstd's strongest level with matches up to 2 GiB back.", "zstd", ["zstd"], "archive",
                 lambda n, t: ["--ultra", "-22", "--long=31", "-T%d" % t, "-q", "-f", "-o", "archive", "data"],
                 False, lambda t: ["-d", "--long=31", "-q", "-f", "-o", os.path.join("out", "data"), "archive"],
                 False, 0.4),
        Archiver("lrzip", "lrzip -z", "long range + context mixing",
                 "Removes long-distance repeats first, then compresses with ZPAQ (-z -L 9).", "lrzip", ["lrzip"],
                 "archive",
                 lambda n, t: ["-z", "-L", "9", "-p", str(t), "-q", "-f", "-o", "archive", "data"], False,
                 lambda t: ["-d", "-p", str(t), "-q", "-f", "-o", os.path.join("out", "data"), "archive"], False,
                 1.5),
        Archiver("zpaq-m4", "zpaq -m4", "context mixing",
                 "The zpaq archiver at its second-strongest method.", "zpaq", ["zpaq"], "archive.zpaq",
                 zpaq("-m4"), False, lambda t: ["extract", "archive.zpaq", "-to", "out", "-t%d" % t], False, 0.7),
        Archiver("zpaq-m5", "zpaq -m5", "context mixing",
                 "The zpaq archiver at its strongest method - the closest relative of PuffinZip here.", "zpaq",
                 ["zpaq"], "archive.zpaq", zpaq("-m5"), False,
                 lambda t: ["extract", "archive.zpaq", "-to", "out", "-t%d" % t], False, 2.2),
    ]


_LOCK = threading.Lock()
_FOUND: Optional[List[Archiver]] = None
_FOUND_AT = 0.0


def catalogue(max_age: Optional[float] = None) -> List[Archiver]:
    """Every archiver this module knows, with ``program`` set for those that are installed.

    The programs are looked for once; ``max_age`` (seconds) looks again if that
    was longer ago - so that a program installed meanwhile is found.
    """
    global _FOUND, _FOUND_AT
    with _LOCK:
        now = time.monotonic()
        if _FOUND is None or (max_age is not None and now - _FOUND_AT > max_age):
            found = _catalogue()
            for a in found:
                for name in a.programs:
                    path = shutil.which(name)
                    if path:
                        a.program = path
                        break
            _FOUND = found
            _FOUND_AT = now
        return list(_FOUND)


def installed(max_age: Optional[float] = None) -> List[Archiver]:
    """The archivers that can be used on this computer."""
    return [a for a in catalogue(max_age) if a.program is not None]


def by_key(key: str) -> Optional[Archiver]:
    for a in catalogue():
        if a.key == key:
            return a
    return None


def _environment() -> Dict[str, str]:
    env = dict(os.environ)
    env["LRZIP"] = "NOCONFIG"              # lrzip: no settings from a configuration file
    for name in ("ZSTD_CLEVEL", "ZSTD_NBTHREADS", "BZIP3_THREADS"):
        env.pop(name, None)                # nothing else may change the settings either
    return env


def _run(argv: List[str], cwd: str, stdout_path: Optional[str], check: Optional[Callable[[], None]]) -> float:
    """Run a program; returns the seconds it took.  ``check()`` is called while waiting: if it raises
    (the work was cancelled), the program is ended and the exception passes on."""
    err_path = os.path.join(cwd, "stderr")
    with open(err_path, "wb") as err, \
            (open(stdout_path, "wb") if stdout_path else open(os.devnull, "wb")) as out:
        ended: List[float] = []
        t0 = time.perf_counter()
        proc = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                env=_environment())

        def wait() -> None:                # (notes the moment the program ends, to the microsecond)
            proc.wait()
            ended.append(time.perf_counter())

        waiter = threading.Thread(target=wait, name="pz-archiver-wait", daemon=True)
        waiter.start()
        try:
            while waiter.is_alive():
                waiter.join(0.1)
                if waiter.is_alive() and check is not None:
                    check()
        except BaseException:
            proc.kill()
            waiter.join()
            raise
        seconds = ended[0] - t0
        status = proc.returncode
    if status != 0:
        with open(err_path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(err_path) - _STDERR_KEEP))
            tail = fh.read().decode("utf-8", "replace").strip()
        raise ArchiverError("%s ended with exit status %d%s" % (os.path.basename(argv[0]), status,
                                                               (": " + tail.splitlines()[-1][:300]) if tail else ""))
    return seconds


def _same_file(a: str, b: str, chunk: int = 1 << 20) -> bool:
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            x = fa.read(chunk)
            if x != fb.read(chunk):
                return False
            if not x:
                return True


def measure(arch: Archiver, path: str, workdir: Optional[str] = None, threads: int = 1,
            check: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Pack the file at ``path`` with ``arch`` and unpack it again.

    Returns ``{"key", "label", "size", "seconds", "unpack_seconds"}``; raises
    :class:`ArchiverError` if the program fails or the result does not unpack
    to exactly the original.  Needs about three times the file's size of free
    space in ``workdir`` (a new folder there is used and removed again).
    """
    if arch.program is None:
        raise ArchiverError("%s is not installed (%s)" % (arch.label, INSTALL_NOTE))
    threads = max(1, int(threads))
    n = os.path.getsize(path)
    folder = tempfile.mkdtemp(prefix="pz-archiver-", dir=workdir)
    try:
        data = os.path.join(folder, "data")
        shutil.copyfile(path, data)        # a copy: no program ever gets to touch the original
        archive = os.path.join(folder, arch.archive)
        seconds = _run([arch.program] + arch.pack(n, threads), folder,
                       archive if arch.pack_stdout else None, check)
        if not os.path.isfile(archive):
            raise ArchiverError("%s wrote no archive" % arch.label)
        size = os.path.getsize(archive)
        os.remove(data)
        os.mkdir(os.path.join(folder, "out"))
        back = os.path.join(folder, "out", "data")
        unpack_seconds = _run([arch.program] + arch.unpack(threads), folder,
                              back if arch.unpack_stdout else None, check)
        if not os.path.isfile(back) or not _same_file(path, back):
            raise ArchiverError("%s did not unpack to the original" % arch.label)
        return {"key": arch.key, "label": arch.label, "size": size, "seconds": seconds,
                "unpack_seconds": unpack_seconds}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
