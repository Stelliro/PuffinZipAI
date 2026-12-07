"""Honest benchmarking: real files, real bytes, verified round trips.

Rules this module follows so that the numbers mean something:

* sizes are the lengths of the *complete* outputs in bytes, headers and
  checksums included, for PuffinZip and for every baseline;
* every PuffinZip result is decompressed again and compared with the input -
  a size only counts if the round trip is exact;
* the baselines are the real libraries at their strongest settings
  (``zlib`` 9, ``bz2`` 9, ``xz`` 9 extreme, and - when installed -
  ``zstd`` 19 / 22 and ``brotli`` 11), not approximations;
* the strongest archive programs (7-Zip, zpaq, lrzip, bzip3, zstd's long
  mode) are measured too when asked for (``archivers``): the programs
  themselves, run on a copy of the file, their results unpacked again and
  compared as well (see :mod:`puffinzip.archivers`);
* speed is reported next to size, because a context-mixing compressor buys
  its ratio with time.
"""
from __future__ import annotations

import bz2
import hashlib
import json
import lzma
import os
import tempfile
import time
import zlib
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import archivers as _archivers
from . import codec


def baseline_codecs() -> Dict[str, Tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]]:
    """name -> (compress, decompress) for every baseline available on this machine."""
    out: Dict[str, Tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]] = {
        "zlib-9": (lambda d: zlib.compress(d, 9), zlib.decompress),
        "bz2-9": (lambda d: bz2.compress(d, 9), bz2.decompress),
        "xz-9e": (lambda d: lzma.compress(d, preset=9 | lzma.PRESET_EXTREME), lzma.decompress),
    }
    try:
        import zstandard

        def _zc(level):
            def run(d: bytes) -> bytes:
                params = zstandard.ZstdCompressionParameters.from_level(level, source_size=len(d))
                return zstandard.ZstdCompressor(compression_params=params).compress(d)
            return run

        def _zd(d: bytes) -> bytes:
            return zstandard.ZstdDecompressor().decompress(d)

        out["zstd-19"] = (_zc(19), _zd)
        out["zstd-22"] = (_zc(22), _zd)
    except Exception:
        pass
    try:
        import brotli

        out["brotli-11"] = (lambda d: brotli.compress(d, quality=11, lgwin=24), brotli.decompress)
    except Exception:
        pass
    return out


def collect_files(paths: Iterable[str], min_size: int = 1) -> List[str]:
    """Expand directories (recursively) into a sorted list of regular files."""
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs.sort()
                for name in sorted(names):
                    full = os.path.join(root, name)
                    if os.path.isfile(full) and not os.path.islink(full) and os.path.getsize(full) >= min_size:
                        files.append(full)
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files


class _Cache:
    """Remembers baseline results (keyed by content hash) so reruns are quick."""

    def __init__(self, path: Optional[str]):
        self.path = path
        self.data: Dict[str, Any] = {}
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    self.data = json.load(fh)
            except Exception:
                self.data = {}

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        if self.path:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh)
            os.replace(tmp, self.path)


def run(paths: Iterable[str], *, preset="auto", recipe=None, effort: int = 1, threads: int = 1,
        block_size: int = codec.DEFAULT_BLOCK_SIZE, memory: int = codec.DEFAULT_MEMORY,
        limit: Optional[int] = None, baselines: Optional[List[str]] = None, cache_path: Optional[str] = None,
        progress: Optional[Callable[[str], None]] = None, archivers: Optional[List[str]] = None) -> Dict[str, Any]:
    """Compress every file with PuffinZip and with the baselines.

    Returns ``{"files": [...], "totals": {...}, "baselines": [...]}`` where each
    file entry holds the original size, PuffinZip's size and timings, and the
    size/timings of each baseline.  ``archivers`` names archive programs (keys
    of :func:`puffinzip.archivers.catalogue`, installed ones) that are measured
    as well; they come after the baselines, and get ``threads`` threads.
    """
    codecs = baseline_codecs()
    names = [b for b in (baselines if baselines is not None else list(codecs)) if b in codecs]
    programs = []
    for key in archivers or []:
        arch = _archivers.by_key(key)
        if arch is None:
            raise ValueError("there is no archive program called %r" % key)
        if arch.program is None:
            raise ValueError("%s is not installed. %s" % (arch.label, _archivers.INSTALL_NOTE))
        if arch.key not in names:
            programs.append(arch)
            names.append(arch.key)
    cache = _Cache(cache_path)
    codec.warmup()
    rows = []
    for path in collect_files(paths):
        with open(path, "rb") as fh:
            data = fh.read() if limit is None else fh.read(limit)
        if not data:
            continue
        digest = hashlib.sha256(data).hexdigest()
        row: Dict[str, Any] = {"file": path, "size": len(data), "sha256": digest, "baselines": {}}
        t0 = time.perf_counter()
        blob = codec.compress(data, preset, recipe=recipe, effort=effort, threads=threads,
                              block_size=block_size, memory=memory)
        t1 = time.perf_counter()
        back = codec.decompress(blob, threads=threads, memory_limit=None)
        t2 = time.perf_counter()
        if back != data:
            raise AssertionError(f"round trip failed for {path}")
        frames = codec.info(blob)
        kinds = sorted({f.get("preset", f["method"]) + ("+x86" if f["filter"] == "x86" else "") for f in frames})
        row["puffinzip"] = {"size": len(blob), "enc_s": t1 - t0, "dec_s": t2 - t1, "models": kinds,
                            "frames": len(frames)}
        for arch in programs:
            # (how many threads it had changes its speed, and sometimes its output)
            key = f"{digest}:{len(data)}:{arch.key}:t{threads}"
            hit = cache.get(key)
            if hit is None:
                hit = _measure_program(arch, path, data, threads)
                cache.put(key, hit)
            row["baselines"][arch.key] = hit
        for name in names:
            if name not in codecs:
                continue
            key = f"{digest}:{len(data)}:{name}"
            hit = cache.get(key)
            if hit is None:
                comp, decomp = codecs[name]
                b0 = time.perf_counter()
                out = comp(data)
                b1 = time.perf_counter()
                if decomp(out) != data:
                    raise AssertionError(f"baseline {name} failed its round trip on {path}")
                b2 = time.perf_counter()
                hit = {"size": len(out), "enc_s": b1 - b0, "dec_s": b2 - b1}
                cache.put(key, hit)
            row["baselines"][name] = hit
        rows.append(row)
        if progress:
            progress(format_row(row, names))
    totals: Dict[str, Any] = {"size": sum(r["size"] for r in rows),
                              "puffinzip": sum(r["puffinzip"]["size"] for r in rows),
                              "enc_s": sum(r["puffinzip"]["enc_s"] for r in rows),
                              "dec_s": sum(r["puffinzip"]["dec_s"] for r in rows),
                              "baselines": {n: sum(r["baselines"][n]["size"] for r in rows) for n in names},
                              "baseline_enc_s": {n: sum(r["baselines"][n]["enc_s"] for r in rows) for n in names},
                              "baseline_dec_s": {n: sum(r["baselines"][n]["dec_s"] for r in rows) for n in names},
                              "wins": {n: sum(1 for r in rows if r["puffinzip"]["size"] < r["baselines"][n]["size"])
                                       for n in names},
                              "wins_all": sum(1 for r in rows if all(
                                  r["puffinzip"]["size"] < r["baselines"][n]["size"] for n in names)),
                              "files": len(rows)}
    return {"files": rows, "totals": totals, "baselines": names}


def _measure_program(arch: "_archivers.Archiver", path: str, data: bytes, threads: int) -> Dict[str, Any]:
    """An archive program on the file at ``path`` - or, when only its beginning is measured (``limit``), on a
    copy of ``data``."""
    if os.path.getsize(path) == len(data):
        res = _archivers.measure(arch, path, threads=threads)
    else:
        fd, part = tempfile.mkstemp(prefix="pz-bench-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            res = _archivers.measure(arch, part, threads=threads)
        finally:
            os.remove(part)
    return {"size": res["size"], "enc_s": res["seconds"], "dec_s": res["unpack_seconds"]}


def format_row(row: Dict[str, Any], names: List[str]) -> str:
    pz = row["puffinzip"]
    best = min((row["baselines"][n]["size"] for n in names), default=0)
    vs = f"{100.0 * (pz['size'] / best - 1):+6.1f}%" if best else "   n/a"
    cols = " ".join(f"{row['baselines'][n]['size']:>10d}" for n in names)
    speed = row["size"] / max(pz["enc_s"], 1e-9) / 1e6
    return (f"{os.path.basename(row['file'])[:18]:18s} {row['size']:>10d} {cols} {pz['size']:>10d} "
            f"{vs} {speed:5.2f}MB/s {','.join(pz['models'])}")


def _mbs(n: int, seconds: float) -> str:
    """Megabytes per second, with as many digits as make sense."""
    v = n / max(seconds, 1e-9) / 1e6
    return f"{v:.2f}" if v < 1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"


def format_report(result: Dict[str, Any], markdown: bool = False) -> str:
    names = result["baselines"]
    rows = result["files"]
    t = result["totals"]
    lines: List[str] = []
    if markdown:
        head = ["file", "bytes"] + names + ["**PuffinZip**", "vs best", "model"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"] * (len(head) - 2) + ["---"]) + "|")
        for r in rows:
            best = min((r["baselines"][n]["size"] for n in names), default=0)
            vs = f"{100.0 * (r['puffinzip']['size'] / best - 1):+.1f}%" if best else "n/a"
            cells = [os.path.basename(r["file"]), f"{r['size']:,}"]
            cells += [f"{r['baselines'][n]['size']:,}" for n in names]
            cells += [f"**{r['puffinzip']['size']:,}**", vs, ", ".join(r["puffinzip"]["models"])]
            lines.append("| " + " | ".join(cells) + " |")
        best = min((t["baselines"][n] for n in names), default=0)
        vs = f"{100.0 * (t['puffinzip'] / best - 1):+.1f}%" if best else "n/a"
        cells = ["**total**", f"{t['size']:,}"] + [f"{t['baselines'][n]:,}" for n in names]
        cells += [f"**{t['puffinzip']:,}**", vs, ""]
        lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append(f"{'file':18s} {'bytes':>10s} " + " ".join(f"{n:>10s}" for n in names) +
                     f" {'PuffinZip':>10s} vs best  speed     model")
        for r in rows:
            lines.append(format_row(r, names))
        best = min((t["baselines"][n] for n in names), default=0)
        vs = f"{100.0 * (t['puffinzip'] / best - 1):+6.1f}%" if best else "   n/a"
        lines.append(f"{'TOTAL':18s} {t['size']:>10d} " + " ".join(f"{t['baselines'][n]:>10d}" for n in names) +
                     f" {t['puffinzip']:>10d} {vs}")
    lines.append("")
    if t["size"]:
        lines.append(f"PuffinZip: {100.0 * t['puffinzip'] / t['size']:.2f}% of the original size; "
                     f"compress {t['size'] / max(t['enc_s'], 1e-9) / 1e6:.2f} MB/s, "
                     f"decompress {t['size'] / max(t['dec_s'], 1e-9) / 1e6:.2f} MB/s.")
    for n in names:
        if t["baselines"][n]:
            gain = 100.0 * (1 - t['puffinzip'] / t['baselines'][n])
            lines.append(f"  {n:10s} {100.0 * t['baselines'][n] / t['size']:6.2f}%   PuffinZip is "
                         f"{abs(gain):.1f}% {'smaller' if gain >= 0 else 'larger'} in total and wins on "
                         f"{t['wins'][n]}/{t['files']} files   "
                         f"({n}: compress {_mbs(t['size'], t['baseline_enc_s'][n])} MB/s, "
                         f"decompress {_mbs(t['size'], t['baseline_dec_s'][n])} MB/s)")
    if names:
        lines.append(f"Smaller than every baseline on {t['wins_all']}/{t['files']} files.")
    return "\n".join(lines)
