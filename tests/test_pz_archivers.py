"""The strongest archive programs, measured for comparisons (``puffinzip.archivers``).

The machinery is tested with stand-ins - small Python programs that behave like
an archiver, or like a broken one - so that these tests run everywhere; the
real programs are tried as well where they are installed.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from puffinzip import archivers

from pz_samples import records, text


def _stand_in(key="copy", pack=None, unpack=None, archive="archive", pack_stdout=False, unpack_stdout=False):
    """An "archiver" that is a Python program: by default it copies the data into the archive and back."""
    pack = pack or "import shutil; shutil.copyfile('data', 'archive')"
    unpack = unpack or "import shutil, os; shutil.copyfile('archive', os.path.join('out', 'data'))"
    arch = archivers.Archiver(key, "stand-in " + key, "copying", "Copies the file.", "python3", ["python3"], archive,
                              lambda n, t: ["-I", "-c", pack], pack_stdout,
                              lambda t: ["-I", "-c", unpack], unpack_stdout, 0.1)
    arch.program = sys.executable
    return arch


def _left_over(folder):
    return [name for name in os.listdir(folder) if name.startswith("pz-archiver-")]


def test_the_catalogue_describes_every_program():
    found = archivers.catalogue()
    keys = [a.key for a in found]
    assert len(keys) == len(set(keys)) >= 7
    assert {"7z-lzma2", "zpaq-m5", "lrzip", "bzip3", "zstd-long"} <= set(keys)
    for a in found:
        assert a.label and a.kind and a.about and a.package and a.programs and a.cost > 0
        assert a.package in archivers.INSTALL_HINT
        assert set(a.public()) == {"key", "label", "kind", "about", "package", "cost", "installed"}
        assert a.public()["installed"] == (a.program is not None)
        # the arguments are fixed: the file is always called "data", the archive is the program's own name
        argv = a.pack(5 << 20, 2) + a.unpack(2)
        assert "data" in a.pack(5 << 20, 2) or a.pack_stdout
        assert all(isinstance(x, str) and not x.startswith("/") for x in argv)
    assert archivers.by_key("zpaq-m5").label == "zpaq -m5" and archivers.by_key("nothing") is None
    assert [a.key for a in archivers.installed()] == [a.key for a in found if a.program]


def test_the_dictionary_grows_with_the_file():
    assert archivers._mib(0, 64, 256) == 64
    assert archivers._mib(64 << 20, 64, 256) == 64
    assert archivers._mib((64 << 20) + 1, 64, 256) == 128
    assert archivers._mib(10 << 30, 64, 256) == 256
    bzip3 = archivers.by_key("bzip3")
    assert bzip3.pack(1, 1)[2] == "1" and bzip3.pack(10 << 30, 1)[2] == "511"   # its largest block is 511 MiB


def test_a_program_packs_unpacks_and_is_checked(tmp_path):
    src = tmp_path / "input.bin"
    src.write_bytes(text(30000, 1) + records(20000, 12, 2))
    res = archivers.measure(_stand_in(), str(src), workdir=str(tmp_path))
    assert res["key"] == "copy" and res["size"] == 50000
    assert res["seconds"] > 0 and res["unpack_seconds"] > 0
    assert _left_over(tmp_path) == []                             # its folder is removed again
    assert src.read_bytes()[:10] == text(30000, 1)[:10]           # and the original is untouched
    # a program that writes to standard output
    out = _stand_in("stdout", pack="import sys; sys.stdout.buffer.write(open('data', 'rb').read())",
                    unpack="import sys; sys.stdout.buffer.write(open('archive', 'rb').read())",
                    pack_stdout=True, unpack_stdout=True)
    assert archivers.measure(out, str(src), workdir=str(tmp_path))["size"] == 50000
    assert _left_over(tmp_path) == []


def test_a_result_that_does_not_unpack_to_the_original_does_not_count(tmp_path):
    src = tmp_path / "input.bin"
    src.write_bytes(b"abc" * 1000)
    liar = _stand_in("liar", unpack="open('out/data', 'wb').write(b'abc' * 999 + b'abd')")
    with pytest.raises(archivers.ArchiverError, match="did not unpack to the original"):
        archivers.measure(liar, str(src), workdir=str(tmp_path))
    lazy = _stand_in("lazy", pack="pass")
    with pytest.raises(archivers.ArchiverError, match="wrote no archive"):
        archivers.measure(lazy, str(src), workdir=str(tmp_path))
    assert _left_over(tmp_path) == []


def test_a_program_that_fails_says_why(tmp_path):
    src = tmp_path / "input.bin"
    src.write_bytes(b"x" * 100)
    broken = _stand_in("broken", pack="import sys; sys.stderr.write('lots of noise\\nno space left on device\\n'); "
                                      "sys.exit(3)")
    with pytest.raises(archivers.ArchiverError) as err:
        archivers.measure(broken, str(src), workdir=str(tmp_path))
    assert "exit status 3" in str(err.value) and "no space left on device" in str(err.value)
    missing = _stand_in("missing")
    missing.program = None
    with pytest.raises(archivers.ArchiverError, match="not installed"):
        archivers.measure(missing, str(src), workdir=str(tmp_path))
    assert _left_over(tmp_path) == []


def test_a_program_is_ended_when_the_work_is_cancelled(tmp_path):
    src = tmp_path / "input.bin"
    src.write_bytes(b"x" * 100)
    slow = _stand_in("slow", pack="import time; time.sleep(60)")
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()

    class Cancelled(Exception):
        pass

    def check():
        if stop.is_set():
            raise Cancelled()

    t0 = time.perf_counter()
    with pytest.raises(Cancelled):
        archivers.measure(slow, str(src), workdir=str(tmp_path), check=check)
    assert time.perf_counter() - t0 < 10
    assert _left_over(tmp_path) == []


def test_nothing_from_the_environment_changes_the_settings(monkeypatch):
    monkeypatch.setenv("ZSTD_CLEVEL", "1")
    monkeypatch.setenv("ZSTD_NBTHREADS", "8")
    env = archivers._environment()
    assert "ZSTD_CLEVEL" not in env and "ZSTD_NBTHREADS" not in env and env["LRZIP"] == "NOCONFIG"


@pytest.mark.parametrize("key", [a.key for a in archivers.catalogue()])
def test_the_real_program(tmp_path, key):
    arch = archivers.by_key(key)
    if arch.program is None:
        pytest.skip("%s is not installed (%s)" % (arch.label, archivers.INSTALL_HINT))
    data = text(60000, 3) + records(40000, 16, 4)
    src = tmp_path / "input.bin"
    src.write_bytes(data)
    res = archivers.measure(arch, str(src), workdir=str(tmp_path), threads=2)
    assert 0 < res["size"] < len(data) // 2
    assert _left_over(tmp_path) == []
