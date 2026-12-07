"""Command line interface: ``python -m puffinzip <command> ...``.

Commands
--------
compress    FILE [-o OUT]      write FILE.pz
decompress  FILE.pz [-o OUT]   restore the original
info        FILE.pz            show what is inside a compressed file
bench       PATH ...           compare with gzip / bzip2 / xz / zstd / brotli (and 7-Zip, zpaq, ...) on your files
evolve      PATH ...           search for a model recipe tuned to your files
show        [PRESET | FILE]    print a preset or a recipe in readable form
selftest                       quick check that this installation works
web                            open a page in the browser that does all of the above
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import __version__, _jit, codec, presets
from . import recipe as _recipe

EXT = ".pz"
PART = ".part"          # an output is written as NAME.part and renamed when it is complete


def _physical_memory() -> int:
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        pass
    try:                                    # Windows
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):       # type: ignore[attr-defined]
            return int(st.ullTotalPhys)
    except Exception:
        pass
    return 8 << 30


def default_threads(memory: int) -> int:
    """As many threads as there are cores, but never more than fit into half of the RAM."""
    cores = os.cpu_count() or 1
    by_memory = max(1, (_physical_memory() // 2) // max(memory, 1))
    return max(1, min(cores, by_memory, 16))


def _human(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} GB"


class _Progress:
    def __init__(self, label: str, quiet: bool):
        self.label = label
        self.active = (not quiet) and sys.stderr.isatty()
        self.last = 0.0

    def __call__(self, done: int, total: int) -> None:
        if not self.active:
            return
        now = time.time()
        if done < total and now - self.last < 0.2:
            return
        self.last = now
        pct = 100.0 * done / total if total else 100.0
        sys.stderr.write(f"\r{self.label}: {pct:5.1f}%")
        sys.stderr.flush()

    def finish(self) -> None:
        if self.active:
            sys.stderr.write("\r" + " " * (len(self.label) + 10) + "\r")
            sys.stderr.flush()


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return False


class _Refused(Exception):
    """This input is not processed (the message says why); the run goes on with the next one."""


def _plan_output(src: str, path: str, force: bool) -> Tuple[str, Optional[str]]:
    """Check an output path; returns ``(final path, temporary path)``.

    The output is written under a temporary name next to its destination and
    only gets its real name once it is complete.  A run that is interrupted,
    killed or fails (this compressor is slow, so that happens) can therefore
    never leave half a file that looks like a finished one, and ``--force``
    never destroys the old file before the new one exists.

    The temporary file is created here, under a name that did not exist
    before, so nothing of the user's is ever written over or removed - not
    even a file that happens to be called ``NAME.part``.

    The temporary path is ``None`` for outputs that are not ordinary files
    (``/dev/null``, a pipe): those are written to directly.
    """
    if os.path.islink(path):
        path = os.path.realpath(path)               # write to what the link points to, keep the link
    if _same_file(src, path):
        raise _Refused(f"{src}: the output would overwrite the input")
    if os.path.lexists(path):
        if os.path.isdir(path):
            raise _Refused(f"{path} is a folder")
        if not os.path.isfile(path):
            return path, None                       # a device or a pipe: nothing to protect or to rename
        if not force:
            raise _Refused(f"{path} already exists (use --force to overwrite)")
    for attempt in range(1000):
        tmp = path + PART + (str(attempt) if attempt else "")
        try:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
            return path, tmp
        except FileExistsError:
            continue
    raise _Refused(f"{path}: too many leftover {PART} files in the way")


def _finish_output(src: str, path: str, tmp: Optional[str]) -> None:
    """Give a completed output its real name (and the access rights of the input, like gzip does)."""
    if tmp is None:
        return
    try:
        shutil.copymode(src, tmp)                   # a private file must not get a world-readable copy
    except OSError:
        pass
    os.replace(tmp, path)


def _discard(tmp: Optional[str]) -> None:
    """Remove a temporary file made by :func:`_plan_output` (never anything else)."""
    if tmp is None:
        return
    try:
        os.remove(tmp)
    except OSError:
        pass


def _input_problem(src: str) -> Optional[str]:
    if os.path.isdir(src):
        return f"{src} is a folder (PuffinZip packs single files; put a folder into a tar or zip archive first)"
    if not os.path.exists(src):
        return f"{src}: no such file"
    return None


def _expand(names: List[str]) -> List[str]:
    """Expand wildcards ourselves: the Windows command prompt passes ``*.txt`` on unchanged."""
    out: List[str] = []
    for name in names:
        hits = sorted(glob.glob(name)) if any(ch in name for ch in "*?[") and not os.path.exists(name) else []
        out.extend(hits if hits else [name])
    return out


def _load_recipe(path: Optional[str]):
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return _recipe.from_json(fh.read())


def _warn_slow() -> None:
    if not _jit.HAVE_NUMBA:
        sys.stderr.write("puffinzip: Numba is not installed - running the pure-Python kernel, which is about\n"
                         "           a thousand times slower.  Install it with:  pip install numba\n")


def _records_arg(value: str):
    if value == "auto":
        return "auto"
    if value in ("off", "none", "0"):
        return 0
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected 'auto', 'off' or a record length") from None


def _checksum_arg(value: str):
    if value == "auto":
        return "auto"
    if value in ("0", "1", "2", "4"):
        return int(value)
    raise argparse.ArgumentTypeError("expected 4, 2, 1, 0 or 'auto'")


def _max_frames_arg(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise argparse.ArgumentTypeError("expected a whole number, or 0 for no limit")
    return number


# ---------------------------------------------------------------------------

def cmd_compress(a: argparse.Namespace) -> int:
    _warn_slow()
    memory = a.memory_mb << 20
    threads = a.threads or default_threads(memory)
    recipe = _load_recipe(a.recipe)
    status = 0
    for src in a.files:
        problem = _input_problem(src)
        if problem:
            sys.stderr.write(f"puffinzip: {problem}\n")
            status = 1
            continue
        prog = _Progress("compressing " + os.path.basename(src), a.quiet)
        tmp = None
        t0 = time.time()
        try:
            dst, tmp = _plan_output(src, a.output if a.output else src + EXT, a.force)
            n, c = codec.compress_file(src, tmp or dst, a.preset, recipe=recipe, effort=a.effort,
                                       checksum=a.checksum, filter=a.filter, records=a.records,
                                       primer="auto" if not a.no_primer else False,
                                       block_size=a.block_mb << 20, memory=memory, threads=threads,
                                       progress=prog)
            _finish_output(src, dst, tmp)
        except (_Refused, OSError) as exc:          # this file fails; the others are still done
            prog.finish()
            _discard(tmp)
            sys.stderr.write(f"puffinzip: {exc}\n")
            status = 1
            continue
        except BaseException:
            prog.finish()
            _discard(tmp)
            raise
        prog.finish()
        dt = time.time() - t0
        if not a.quiet:
            ratio = 100.0 * c / n if n else 100.0
            print(f"{src}: {_human(n)} -> {_human(c)}  ({ratio:.2f}% of the original, "
                  f"{8.0 * c / n if n else 0:.3f} bits per byte)  in {dt:.1f} s  -> {dst}")
    return status


def cmd_decompress(a: argparse.Namespace) -> int:
    _warn_slow()
    memory = a.memory_mb << 20
    threads = a.threads or default_threads(memory)
    status = 0
    for src in a.files:
        if a.output:
            dst = a.output
        elif src.endswith(EXT) and len(src) > len(EXT):
            dst = src[:-len(EXT)]
        else:
            dst = src + ".out"
        problem = _input_problem(src)
        if problem:
            sys.stderr.write(f"puffinzip: {problem}\n")
            status = 1
            continue
        prog = _Progress("decompressing " + os.path.basename(src), a.quiet)
        tmp = None
        t0 = time.time()
        try:
            dst, tmp = _plan_output(src, dst, a.force)
            c, n = codec.decompress_file(src, tmp or dst, memory_limit=None if a.memory_mb == 0 else memory,
                                         threads=threads, min_check=a.min_check, max_frames=a.max_frames or None,
                                         progress=prog)
            _finish_output(src, dst, tmp)
        except (_Refused, OSError) as exc:
            prog.finish()
            _discard(tmp)
            sys.stderr.write(f"puffinzip: {exc}\n")
            status = 1
            continue
        except codec.PuffinZipError as exc:
            prog.finish()
            _discard(tmp)
            sys.stderr.write(f"puffinzip: {src}: {exc}\n")
            status = 1
            continue
        except BaseException:
            prog.finish()
            _discard(tmp)
            raise
        prog.finish()
        if not a.quiet:
            print(f"{src}: {_human(c)} -> {_human(n)}  in {time.time() - t0:.1f} s  -> {dst}")
    return status


def cmd_info(a: argparse.Namespace) -> int:
    for src in a.files:
        try:
            frames = codec.info_file(src, max_frames=a.max_frames or None)
        except codec.PuffinZipError as exc:
            sys.stderr.write(f"puffinzip: {src}: {exc}\n")
            return 1
        size = sum(f["frame_size"] for f in frames)
        if a.json:
            print(json.dumps({"file": src, "frames": frames}, indent=1))
            continue
        total = sum(f["original_size"] for f in frames)
        print(f"{src}: {len(frames)} frame(s), {_human(size)} compressed, {_human(total)} original"
              + (f" ({100.0 * size / total:.2f}%)" if total else ""))
        for i, f in enumerate(frames):
            extra = []
            if f["filter"] != "none":
                extra.append("filter " + f["filter"])
            if f["primer"]:
                extra.append("primer")
            if f["record_length"]:
                extra.append("records of %d bytes" % f["record_length"])
            if f["table_shrink"]:
                extra.append("tables / %d" % (1 << f["table_shrink"]))
            what = f["method"] if "preset" not in f else f["preset"]
            print(f"  frame {i}: {f['original_size']:>12,} -> {f['frame_size']:>12,} bytes  {what}"
                  + ("  [" + ", ".join(extra) + "]" if extra else ""))
    return 0


def _archivers_arg(value: Optional[str]) -> List[str]:
    """``--archivers``: all the archive programs that are installed, or the ones named (comma-separated)."""
    if value is None:
        return []
    from . import archivers

    known = archivers.catalogue()
    if value == "all":
        found = [x.key for x in known if x.program is not None]
        missing = sorted({x.package for x in known if x.program is None})
        if not found:
            raise SystemExit("puffinzip: none of the archive programs is installed. " + archivers.INSTALL_NOTE)
        if missing:
            print("puffinzip: not installed, so not measured: %s (%s)" % (", ".join(missing), archivers.INSTALL_NOTE),
                  file=sys.stderr)
        return found
    keys: List[str] = []
    for key in (k.strip() for k in value.split(",")):
        if not key:
            continue
        arch = next((x for x in known if x.key == key), None)
        if arch is None:
            raise SystemExit("puffinzip: there is no archive program called %r; the ones there are: %s"
                             % (key, ", ".join(x.key for x in known)))
        if arch.program is None:
            raise SystemExit("puffinzip: %s is not installed. %s" % (arch.label, archivers.INSTALL_NOTE))
        if key not in keys:
            keys.append(key)
    return keys


def cmd_bench(a: argparse.Namespace) -> int:
    from . import bench

    _warn_slow()
    memory = a.memory_mb << 20
    from .archivers import ArchiverError

    programs = _archivers_arg(a.archivers)
    try:
        result = bench.run(a.paths, preset=a.preset, recipe=_load_recipe(a.recipe), effort=a.effort,
                           threads=a.threads or default_threads(memory), block_size=a.block_mb << 20, memory=memory,
                           limit=a.limit, baselines=[] if a.no_baselines else None, cache_path=a.cache,
                           progress=None if a.quiet else (lambda line: print(line, flush=True)), archivers=programs)
    except ArchiverError as exc:
        raise SystemExit("puffinzip: %s" % exc)
    if not a.quiet:
        print()
    print(bench.format_report(result, markdown=a.markdown))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1)
    return 0


def cmd_evolve(a: argparse.Namespace) -> int:
    from . import evolve

    if not _jit.HAVE_NUMBA:
        raise SystemExit("puffinzip: the evolution search needs Numba (pip install numba)")
    if a.population is not None and not 2 <= a.population <= evolve.MAX_POPULATION:
        raise SystemExit("puffinzip: --population must be a number from 2 to %d" % evolve.MAX_POPULATION)
    # (values a saved search could not hold are refused now, not when the search is to be continued)
    if a.max_slowdown is not None and not (math.isfinite(a.max_slowdown) and a.max_slowdown >= 1.0):
        raise SystemExit("puffinzip: --max-slowdown must be 1.0 or more (1.15 allows a recipe that is 15% slower)")
    if a.seed is not None and not -(2 ** 63) <= a.seed <= 2 ** 63:
        raise SystemExit("puffinzip: --seed must be a whole number between -2^63 and 2^63")
    kept = os.path.join(a.out, "search.json")
    state = None
    if a.resume:
        if a.new:
            raise SystemExit("puffinzip: --continue and --new cannot be used together: go on with the kept search, "
                             "or start a new one in its place")
        for given, flag in ((a.start, "--start"), (a.balance, "--balance"), (a.max_slowdown is not None, "--max-slowdown"),
                            (a.seed is not None, "--seed")):
            if given:
                raise SystemExit(f"puffinzip: {flag} cannot be used with --continue: a search that is continued "
                                 "keeps its recipes, its rules and its random numbers")
        if not os.path.exists(kept):
            raise SystemExit(f"puffinzip: there is no search to continue in {a.out} (no search.json there)")
        state = evolve.load_state(kept)
    elif os.path.exists(kept) and not a.new:
        raise SystemExit(f"puffinzip: {a.out} holds a search already. Go on with it (--continue), start a new one "
                         "in its place (--new), or choose another folder (-o).")
    # The same files, cut in the same way, give the same samples - and then a search continues exactly.
    cut: dict = {"sample_kb": 256, "total_mb": 3.0, "seed": 1}
    before = state["extra"].get("samples") if state is not None else None
    if isinstance(before, dict):                                 # (what is kept there is checked like the rest)
        for key, fits in (("sample_kb", lambda v: isinstance(v, int) and v > 0),
                          ("total_mb", lambda v: isinstance(v, (int, float)) and math.isfinite(v) and v > 0),
                          ("seed", lambda v: isinstance(v, int))):
            value = before.get(key)
            if not isinstance(value, bool) and fits(value):
                cut[key] = value
    for key in cut:
        if getattr(a, key) is not None:
            cut[key] = getattr(a, key)
    if not (isinstance(cut["sample_kb"], int) and cut["sample_kb"] > 0 and isinstance(cut["total_mb"], (int, float))
            and cut["total_mb"] > 0 and isinstance(cut["seed"], int)):
        raise SystemExit("puffinzip: --sample-kb and --total-mb must be larger than 0")
    said = lambda m: print(m, flush=True)                       # noqa: E731
    print("loading samples ...", flush=True)
    # What the search writes (best.json, history.json, search.json) is never one of its samples: with the output
    # folder inside a folder of samples it would train on its own files, and never find the same samples again.
    from .bench import collect_files
    out_dir = os.path.normcase(os.path.realpath(a.out))
    every = collect_files(a.paths)
    files = [f for f in every if not _inside(os.path.normcase(os.path.realpath(f)), out_dir)]
    left_out = len(every) - len(files)
    if left_out:
        print(f"  ({left_out} file{'' if left_out == 1 else 's'} in the output folder {a.out} "
              f"{'is' if left_out == 1 else 'are'} not used as samples)", flush=True)
    samples = evolve.load_samples(files, sample_bytes=cut["sample_kb"] << 10,
                                  max_total=int(cut["total_mb"] * (1 << 20)), seed=cut["seed"], log=said)

    extra = {"samples": cut}                                    # (kept with the search, for --continue)
    if state is not None:
        report = evolve.evolve(samples, minutes=a.minutes, workers=a.workers, population=a.population,
                               out_dir=a.out, log=said, resume=state, extra=extra)
    else:
        seeds = None
        if a.start:
            seeds = []
            for item in a.start:
                seeds.append(presets.get(item) if item in presets.ALL_NAMES else _load_recipe(item))
        if seeds is None:
            base = max(evolve.complexity(presets.get(n)) for n in evolve.DEFAULT_SEEDS)
        else:
            base = max(evolve.complexity(_recipe.validate(s)) for s in seeds)
        limit = base * (1.15 if a.max_slowdown is None else a.max_slowdown)
        report = evolve.evolve(samples, seeds, minutes=a.minutes, workers=a.workers, max_complexity=limit,
                               population=a.population, seed=cut["seed"], balance=a.balance, out_dir=a.out,
                               log=said, extra=extra)
    print()
    print(_recipe.describe(report["recipe"]))
    print()
    steps = report["lineage"]
    if len(steps) > 1:
        print("How the best recipe came about (generation, what was changed, bytes for the samples):")
        if len(steps) > 30:
            print(f"  ... {len(steps) - 30} earlier steps ...")
        for step in steps[-30:]:
            size = "(not measured on these samples)" if step["bytes"] is None else f"{step['bytes']:>12,}"
            print(f"  {step['born']:5d}  {step['note'][:70]:70s} {size}")
        print()
    best = os.path.join(a.out, "best.json")
    print(f"The best recipe is in {best}.  Use it with:")
    print(f"    python -m puffinzip compress --recipe {best} FILE")
    print("(the recipe is stored inside each compressed file, so nothing extra is needed to decompress)")
    # The search is kept once more here, so that what is said below is certain (the search itself only says once
    # that it could not save its state, and goes on).
    try:
        evolve.save_state(report["state"], kept)
    except (OSError, ValueError, TypeError) as exc:
        print(f"The search could not be kept in {kept} ({exc}), so it cannot be continued"
              + (": an older state of a search is still there, and --continue would go on from that one."
                 if os.path.exists(kept) else "."))
        return 0
    again = ["python", "-m", "puffinzip", "evolve"] + list(a.paths) + (["-o", a.out] if a.out != "evolved" else []) \
        + (["-m", "%g" % a.minutes] if a.minutes != 10.0 else []) + ["--continue"]
    shown = _command_line(again)
    if len(shown) > 300:                                         # (a long list of files)
        shown = _command_line(["python", "-m", "puffinzip", "evolve"]) + " (the same files or folders)" \
            + (" " + _command_line(["-o", a.out]) if a.out != "evolved" else "") + " --continue"
    print(f"The search itself is kept in {kept}: generation {report['generation']}, "
          f"{report['evaluations']:,} recipes tried. To go on with it:")
    print(f"    {shown}")
    print("(with the same files - and the same version of PuffinZip - it continues exactly where it stopped; with "
          "other files it trains on those).")
    return 0


def _inside(path: str, folder: str) -> bool:
    """Whether ``path`` is ``folder`` or lies in it (both made absolute and normal beforehand)."""
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:                                           # (another drive, on Windows)
        return False


def _command_line(args: List[str]) -> str:
    """A command as one would type it in this system's shell."""
    if os.name == "nt":
        import subprocess
        return subprocess.list2cmdline(args)
    import shlex
    return " ".join(shlex.quote(x) for x in args)


def cmd_show(a: argparse.Namespace) -> int:
    if a.what is None:
        for pid in sorted(presets.PRESETS):
            r = presets.PRESETS[pid]
            print(f"{r['name']:13s} {r.get('description', '')}")
        print("\nUse 'show NAME' for the details of one preset.")
        return 0
    if a.what in presets.FAMILIES and not a.json:
        for member in presets.FAMILIES[a.what]:
            rec = presets.get(member)
            print(f"== {member}: {rec.get('description', '')}")
            print(_recipe.describe(rec))
            print()
        return 0
    rec = presets.get(a.what) if a.what in presets.ALL_NAMES else _load_recipe(a.what)
    if a.json:
        print(_recipe.to_json(rec))
    else:
        if rec.get("description"):
            print(rec["description"])
        print(_recipe.describe(rec))
    return 0


def cmd_web(a: argparse.Namespace) -> int:
    from . import webui

    if a.max_upload_mb < 1:
        raise SystemExit("puffinzip: --max-upload-mb must be at least 1")
    if not 0 <= a.port <= 65535:
        raise SystemExit("puffinzip: --port must be a number from 0 to 65535")
    return webui.serve(host=a.host, port=a.port, open_browser=not a.no_browser, data_dir=a.data_dir,
                       max_upload=a.max_upload_mb << 20, verbose=a.verbose)


def cmd_selftest(a: argparse.Namespace) -> int:
    import zlib

    print(f"puffinzip {__version__}; numba " + (_jit.NUMBA_VERSION if _jit.HAVE_NUMBA else "not installed"))
    if not _jit.HAVE_NUMBA:
        print("running the pure-Python kernel (slow) - only a tiny test is run")
    t0 = time.time()
    codec.warmup()
    print(f"kernel ready after {time.time() - t0:.1f} s")
    text = (b"PuffinZip predicts every bit before it sees it. The better the guess, the shorter the output.\n" * 40)
    samples = [("empty", b""), ("one byte", b"x"), ("run", b"\0" * 5000), ("text", text),
               ("random", os.urandom(3000)), ("counter", bytes(range(256)) * 20)]
    if not _jit.HAVE_NUMBA:
        samples = [("empty", b""), ("one byte", b"x"), ("text", text[:300])]
    ok = True
    for name, data in samples:
        blob = codec.compress(data, primer="auto" if _jit.HAVE_NUMBA else False)
        back = codec.decompress(blob)
        good = back == data
        ok &= good
        print(f"  {name:9s} {len(data):6d} -> {len(blob):6d} bytes (zlib -9: {len(zlib.compress(data, 9)):6d})  "
              + ("ok" if good else "ROUND TRIP FAILED"))
    # Frames written by the reference implementation: this machine must read them, and write the same bytes.
    from . import _reference

    same = True
    checked = 0
    for name, kind, n, seed, opts, needs_primer, hexblob in _reference.FRAMES:
        if needs_primer and not _jit.HAVE_NUMBA:
            continue                                  # (reading the primer takes too long without Numba)
        data = _reference.sample(kind, n, seed)
        blob = bytes.fromhex(hexblob)
        try:
            reads = codec.decompress(blob, min_check=0) == data
        except codec.PuffinZipError:
            reads = False
        writes = codec.compress(data, **opts) == blob
        checked += 1
        if not (reads and writes):
            same = False
            print(f"  reference frame '{name}': " + ("" if reads else "DECODES DIFFERENTLY ")
                  + ("" if writes else "ENCODES DIFFERENTLY"))
    if same:
        print(f"  {checked} reference frames: this machine reads and writes exactly the same bytes as the reference")
    else:
        print("  This machine computes different predictions than the reference implementation.\n"
              "  Files written here may not be readable elsewhere - please report this.")
    ok &= same
    print("all good" if ok else "FAILED")
    return 0 if ok else 1


# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="puffinzip", description="PuffinZip - a learning (context-mixing) compressor.")
    p.add_argument("--version", action="version", version="puffinzip " + __version__)
    sub = p.add_subparsers(dest="command", metavar="command")

    def common(sp: argparse.ArgumentParser, compress: bool) -> None:
        sp.add_argument("-t", "--threads", type=int, default=0,
                        help="worker threads (default: all cores that fit into half of the RAM)")
        sp.add_argument("--memory-mb", type=int, default=codec.DEFAULT_MEMORY >> 20 if compress else 2048,
                        help="model memory per thread in MiB" + ("" if compress else " allowed (0 = unlimited)"))

    def model_options(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-p", "--preset", default="auto", choices=["auto"] + presets.ALL_NAMES,
                        help="model to use (default: auto - try the suitable ones and keep the best)")
        sp.add_argument("--recipe", metavar="FILE", help="use a custom recipe (JSON, e.g. from 'evolve')")
        sp.add_argument("-e", "--effort", type=int, default=1, choices=[0, 1, 2],
                        help="0 quick, 1 normal, 2 thorough (tries every option on the whole input)")
        sp.add_argument("--block-mb", type=int, default=codec.DEFAULT_BLOCK_SIZE >> 20,
                        help="split the input into blocks of this many MiB (default %(default)s); "
                             "bigger blocks compress better, smaller ones run in parallel")

    sp = sub.add_parser("compress", aliases=["c"], help="compress files (FILE -> FILE.pz)")
    sp.add_argument("files", nargs="+", metavar="FILE")
    sp.add_argument("-o", "--output", help="output file (only with a single input)")
    model_options(sp)
    sp.add_argument("--filter", default="auto", choices=["auto", "none", "x86"])
    sp.add_argument("--records", default="auto", type=_records_arg,
                    help="record length of fixed-width data: auto (default), off, or a number")
    sp.add_argument("--no-primer", action="store_true", help="do not let the model read the built-in primer first")
    sp.add_argument("--checksum", default=4, type=_checksum_arg, metavar="BYTES",
                    help="bytes of the check value that reveals a damaged file: 4 (default), 2, 1, 0, or auto "
                         "(1 to 4 depending on the size; saves 2-3 bytes on small files, but is a weaker check)")
    sp.add_argument("-f", "--force", action="store_true", help="overwrite existing output files")
    sp.add_argument("-q", "--quiet", action="store_true")
    common(sp, True)
    sp.set_defaults(func=cmd_compress)

    sp = sub.add_parser("decompress", aliases=["d", "x"], help="decompress files (FILE.pz -> FILE)")
    sp.add_argument("files", nargs="+", metavar="FILE")
    sp.add_argument("-o", "--output", help="output file (only with a single input)")
    sp.add_argument("-f", "--force", action="store_true", help="overwrite existing output files")
    sp.add_argument("-q", "--quiet", action="store_true")
    sp.add_argument("--min-check", type=int, default=4, choices=[4, 2, 1, 0], metavar="BYTES",
                    help="shortest check value that is accepted (default 4, which is what 'compress' writes); "
                         "files made with 'compress --checksum N' need '--min-check N'")
    sp.add_argument("--max-frames", type=_max_frames_arg, default=codec.DEFAULT_MAX_FRAMES, metavar="N",
                    help="most frames (parts) a file may consist of (default %(default)s, more than 'compress' "
                         "ever writes; 0 = no limit, for a file that was joined from very many compressed files - "
                         "that also allows more than 64 different models of their own in one file)")
    common(sp, False)
    sp.set_defaults(func=cmd_decompress)

    sp = sub.add_parser("info", help="describe a compressed file without decompressing it")
    sp.add_argument("files", nargs="+", metavar="FILE")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--max-frames", type=_max_frames_arg, default=codec.DEFAULT_MAX_FRAMES, metavar="N",
                    help="most frames (parts) a file may consist of (default %(default)s; 0 = no limit)")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("bench", help="compare PuffinZip with the standard compressors on your files")
    sp.add_argument("paths", nargs="+", metavar="PATH", help="files or folders")
    model_options(sp)
    sp.add_argument("--limit", type=int, default=None, help="only use the first LIMIT bytes of each file")
    sp.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    sp.add_argument("--json", metavar="FILE", help="also write the full results as JSON")
    sp.add_argument("--cache", metavar="FILE", help="remember baseline results in this file")
    sp.add_argument("--no-baselines", action="store_true", help="only run PuffinZip")
    sp.add_argument("--archivers", nargs="?", const="all", metavar="LIST",
                    help="also measure the strongest archive programs, as far as they are installed: all of them, "
                         "or the ones named (comma-separated): 7z-lzma2, 7z-ppmd, bzip3, zstd-long, lrzip, zpaq-m4, "
                         "zpaq-m5. They get --threads threads (sudo apt install 7zip zpaq lrzip bzip3 zstd)")
    sp.add_argument("-q", "--quiet", action="store_true")
    common(sp, True)
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("evolve", help="search for a recipe tuned to your own files")
    sp.add_argument("paths", nargs="+", metavar="PATH", help="files or folders with typical data")
    sp.add_argument("-o", "--out", default="evolved", help="output folder (default: %(default)s)")
    sp.add_argument("-m", "--minutes", type=float, default=10.0, help="how long to search (default: %(default)s)")
    sp.add_argument("--population", type=int, default=None, metavar="N",
                    help="how many recipes the search keeps and breeds from (default: 8, or as in the search that "
                         "is continued). A larger population follows more side paths at once and needs a longer "
                         "search to pay off")
    sp.add_argument("--continue", dest="resume", action="store_true",
                    help="go on with the search that is kept in the output folder (search.json), for --minutes "
                         "more. With the same files - and the same version of PuffinZip - it continues exactly "
                         "where it stopped, also after Ctrl-C; with other files its recipes are measured on those "
                         "first, and it trains on them")
    sp.add_argument("--new", action="store_true",
                    help="start a new search although the output folder holds one (which is replaced)")
    sp.add_argument("--sample-kb", dest="sample_kb", type=int, default=None,
                    help="bytes taken from each file, in KiB (default: 256, or as in the search that is continued)")
    sp.add_argument("--total-mb", dest="total_mb", type=float, default=None,
                    help="total size of the training sample in MiB (default: 3, or as in the search that is "
                         "continued)")
    sp.add_argument("--workers", type=int, default=None, help="parallel evaluations (default: all cores)")
    sp.add_argument("--start", action="append", metavar="PRESET_OR_FILE",
                    help="start from this preset or recipe file - for example a model you saved earlier - "
                         "instead of the built-in models (can be given more than once)")
    sp.add_argument("--max-slowdown", type=float, default=None,
                    help="how much slower than the starting point a recipe may become (default: 1.15)")
    sp.add_argument("--balance", action="store_true",
                    help="give every sample file the same influence instead of counting total bytes")
    sp.add_argument("--seed", type=int, default=None,
                    help="number that steers the random choices (default: 1); another number makes the search "
                         "try other things (two runs are never exactly alike: the search works against the clock). "
                         "Not with --continue: a search that is continued goes on with its own random numbers")
    sp.set_defaults(func=cmd_evolve)

    sp = sub.add_parser("show", help="print a preset or recipe in readable form")
    sp.add_argument("what", nargs="?", metavar="PRESET_OR_FILE")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("selftest", help="check that this installation works")
    sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("web", help="open a page in your browser: compress, unpack, compare, evolve",
                        description="Starts a small web server on this computer and opens its page in the "
                                    "browser. The page works on this computer only, and files you give it "
                                    "never leave it. Stop it with Ctrl-C.")
    sp.add_argument("--port", type=int, default=8765,
                    help="port to listen on (default %(default)s; the next free one is taken if it is in use, "
                         "0 means any free port)")
    sp.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (default %(default)s: this computer only). Another address "
                         "makes the page reachable from other computers, without encryption - only do that "
                         "on a network you trust")
    sp.add_argument("--no-browser", action="store_true", help="only print the link, do not open the browser")
    sp.add_argument("--data-dir", metavar="FOLDER",
                    help="where PuffinZip keeps what it stores between runs: your own models, in "
                         "FOLDER/models (default: ~/.local/share/puffinzip on Linux)")
    sp.add_argument("--max-upload-mb", type=int, default=2048, metavar="MB",
                    help="largest file the page accepts, in MiB (default %(default)s)")
    sp.add_argument("--verbose", action="store_true", help="print every request")
    sp.set_defaults(func=cmd_web, foreground=True)
    return p


def _run_command(func: Callable[[argparse.Namespace], Any], args: argparse.Namespace) -> int:
    """Run a command in such a way that Ctrl-C works at once.

    Python notices Ctrl-C in the main thread, and only between two steps of
    Python code - not while the compiled kernel is busy there, which can be
    minutes.  So the command runs in a second thread and the main thread only
    waits.  On Ctrl-C it raises the kernel's stop flag; the command then
    tidies up (half-written output is removed) and comes back within a moment.
    A second Ctrl-C quits without waiting.
    """
    box: Dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = func(args)
        except BaseException as exc:            # handed to the main thread below
            box["error"] = exc

    thread = threading.Thread(target=work, name="puffinzip-command", daemon=True)
    thread.start()
    interrupted = False
    while thread.is_alive():
        try:
            thread.join(0.1)                    # (a wait with a time limit: Windows needs it to see Ctrl-C)
        except KeyboardInterrupt:
            if interrupted:
                sys.stderr.write("\npuffinzip: interrupted\n")
                sys.stderr.flush()
                os._exit(130)
            interrupted = True
            codec.interrupt()
    if interrupted:
        codec.interrupt(False)
    if "error" in box:
        raise box["error"]
    return int(box.get("value") or 0)


def _no_more_ctrl_c() -> None:
    """The command is over and only the end of the program is left.  A Ctrl-C that arrives now - the key is
    held down, or was pressed once more - has nothing to stop; it would only end in an error message."""
    import signal

    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):                       # not the main thread
        pass


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # a file name the console cannot display must not stop the program (Windows, output sent to a file)
        try:
            stream.reconfigure(errors="backslashreplace")       # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    for attr in ("files", "paths"):
        if getattr(args, attr, None):
            setattr(args, attr, _expand(getattr(args, attr)))
    if getattr(args, "output", None) and len(getattr(args, "files", [])) > 1:
        parser.error("--output can only be used with a single input file")
    try:
        if getattr(args, "foreground", False):
            try:
                return int(args.func(args) or 0)        # (the web page waits for Ctrl-C by itself)
            finally:
                _no_more_ctrl_c()
        return _run_command(args.func, args)
    except KeyboardInterrupt:
        sys.stderr.write("\npuffinzip: interrupted\n")
        return 130
    except (codec.PuffinZipError, _recipe.RecipeError, OSError, ValueError) as exc:
        sys.stderr.write(f"puffinzip: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
