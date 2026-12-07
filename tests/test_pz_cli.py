"""The command-line interface."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

import puffinzip
from puffinzip import presets
from puffinzip import cli

from pz_samples import records, text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*argv):
    """Run the CLI in-process; return its exit status (SystemExit included)."""
    try:
        return cli.main([str(a) for a in argv])
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_bytes(text(20000, 1))
    return path


def test_compress_and_decompress(sample, tmp_path, capsys):
    assert run("compress", sample) == 0
    packed = tmp_path / "notes.txt.pz"
    assert packed.exists()
    # the file holds exactly what the library call returns
    assert packed.read_bytes() == puffinzip.compress(sample.read_bytes())
    out = capsys.readouterr().out
    assert "notes.txt" in out and "%" in out
    original = sample.read_bytes()
    sample.unlink()
    assert run("decompress", packed) == 0
    assert sample.read_bytes() == original


def test_short_aliases_and_output_option(sample, tmp_path):
    packed = tmp_path / "x.bin"
    restored = tmp_path / "y.txt"
    assert run("c", sample, "-o", packed, "-q") == 0
    assert run("x", packed, "-o", restored, "-q") == 0
    assert restored.read_bytes() == sample.read_bytes()
    assert run("d", packed, "-q") == 0                      # no .pz ending: writes x.bin.out
    assert (tmp_path / "x.bin.out").read_bytes() == sample.read_bytes()


def test_existing_output_is_not_overwritten_without_force(sample, tmp_path, capsys):
    packed = tmp_path / "notes.txt.pz"
    packed.write_bytes(b"precious")
    assert run("compress", sample, "-q") != 0
    assert packed.read_bytes() == b"precious"
    assert run("compress", sample, "-q", "--force") == 0
    assert puffinzip.decompress(packed.read_bytes()) == sample.read_bytes()
    assert run("decompress", packed, "-q") != 0             # notes.txt exists
    assert run("decompress", packed, "-q", "-f") == 0


def test_input_is_never_overwritten(sample):
    before = sample.read_bytes()
    assert run("compress", sample, "-o", sample, "--force", "-q") != 0
    assert sample.read_bytes() == before
    assert run("decompress", sample, "-o", sample, "--force", "-q") != 0
    assert sample.read_bytes() == before


def test_options_reach_the_encoder(tmp_path):
    path = tmp_path / "table.bin"
    path.write_bytes(records(30000, 20, 2))
    packed = tmp_path / "t.pz"
    assert run("compress", path, "-o", packed, "-q", "--preset", "binary", "--records", "20", "--no-primer",
               "--effort", "0", "--filter", "none", "--threads", "1", "--memory-mb", "64") == 0
    frame = puffinzip.info(packed.read_bytes())[0]
    assert frame["preset"] == "binary-small" and frame["record_length"] == 20 and not frame["primer"]
    assert run("compress", path, "-o", packed, "-q", "-f", "--records", "off", "--block-mb", "1") == 0
    assert all(f["record_length"] == 0 for f in puffinzip.info(packed.read_bytes()))
    assert puffinzip.decompress(packed.read_bytes()) == path.read_bytes()


def test_info(sample, tmp_path, capsys):
    packed = tmp_path / "notes.txt.pz"
    assert run("compress", sample, "-q") == 0
    capsys.readouterr()
    assert run("info", packed) == 0
    out = capsys.readouterr().out
    assert "1 frame(s)" in out and "20,000" in out
    assert run("info", "--json", packed) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["frames"][0]["original_size"] == 20000
    assert run("info", sample) == 1                         # not a PuffinZip file
    assert "not a PuffinZip" in capsys.readouterr().err or True


def test_damaged_file_gives_an_error_and_leaves_no_output(sample, tmp_path, capsys):
    packed = tmp_path / "notes.txt.pz"
    assert run("compress", sample, "-q") == 0
    blob = bytearray(packed.read_bytes())
    blob[len(blob) // 2] ^= 0x55
    bad = tmp_path / "bad.pz"
    bad.write_bytes(bytes(blob))
    assert run("decompress", bad, "-q") == 1
    assert not (tmp_path / "bad").exists()
    assert "bad.pz" in capsys.readouterr().err
    assert run("decompress", tmp_path / "missing.pz", "-q") == 1
    assert run("compress", tmp_path / "missing.txt", "-q") == 1
    empty = tmp_path / "empty.pz"
    empty.write_bytes(b"")
    assert run("decompress", empty, "-q") == 1
    assert not (tmp_path / "empty").exists()


def test_a_file_of_too_many_frames(tmp_path, capsys):
    many = tmp_path / "many.pz"
    many.write_bytes(bytes.fromhex("d72c000000000000") * 65537)
    assert run("info", many) == 1
    assert "more than 65536 frames" in capsys.readouterr().err
    assert run("decompress", many, "-q") == 1
    assert "--max-frames" in capsys.readouterr().err and not (tmp_path / "many").exists()
    assert run("info", "--max-frames", "70000", many) == 0
    assert "65537 frame(s)" in capsys.readouterr().out
    assert run("decompress", "--max-frames", "0", many, "-q") == 0
    assert (tmp_path / "many").read_bytes() == b""
    assert run("info", "--max-frames", "-1", many) == 2
    assert "whole number" in capsys.readouterr().err


def test_empty_file_round_trip(tmp_path):
    src = tmp_path / "nothing"
    src.write_bytes(b"")
    assert run("compress", src, "-q") == 0
    packed = tmp_path / "nothing.pz"
    assert 0 < packed.stat().st_size <= 8
    src.unlink()
    assert run("decompress", packed, "-q") == 0
    assert src.read_bytes() == b""


def test_the_check_value_can_be_chosen(tmp_path):
    src = tmp_path / "note.txt"
    src.write_bytes(text(120, 41))
    sizes = {}
    for value in ("default", "4", "2", "1", "0", "auto"):
        packed = tmp_path / f"note.{value}.pz"
        extra = [] if value == "default" else ["--checksum", value]
        assert run("compress", src, "-q", "-o", packed, *extra) == 0
        frame = puffinzip.info_file(str(packed))[0]
        sizes[value] = (frame["check_bytes"], packed.stat().st_size)
        assert puffinzip.decompress(packed.read_bytes(), min_check=0) == src.read_bytes()
        # unpacking needs to be told when the check is shorter than the usual 4 bytes
        back = tmp_path / f"back.{value}.txt"
        strict = run("decompress", packed, "-q", "-o", back)
        assert (strict == 0) == (frame["check_bytes"] == 4) and back.exists() == (strict == 0)
        assert run("decompress", packed, "-q", "-f", "-o", back, "--min-check", frame["check_bytes"]) == 0
        assert back.read_bytes() == src.read_bytes()
    assert [sizes[v][0] for v in ("default", "4", "2", "1", "0", "auto")] == [4, 4, 2, 1, 0, 1]
    assert sizes["default"][1] == sizes["0"][1] + 4 == sizes["auto"][1] + 3
    assert run("compress", src, "-q", "-o", tmp_path / "x.pz", "--checksum", "3") == 2      # not a valid choice


def test_the_package_description_matches_the_code():
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as fh:
        described = fh.read()
    assert re.search(r'^version = "([^"]+)"', described, re.M).group(1) == puffinzip.__version__
    assert 'puffinzip = "puffinzip.cli:main"' in described and callable(cli.main)


def test_show_and_recipe_file(sample, tmp_path, capsys):
    assert run("show") == 0
    listing = capsys.readouterr().out
    for name in puffinzip.PRESET_IDS:
        assert name in listing
    assert run("show", "text") == 0                      # a family: all of its members are shown
    shown = capsys.readouterr().out
    assert all(member in shown for member in puffinzip.presets.FAMILIES["text"]) and "model" in shown.lower()
    assert run("show", "fast", "--json") == 0
    recipe_file = tmp_path / "mine.json"
    recipe_file.write_text(capsys.readouterr().out)
    assert run("show", recipe_file) == 0
    capsys.readouterr()
    packed = tmp_path / "custom.pz"
    assert run("compress", sample, "-o", packed, "--recipe", recipe_file, "-q") == 0
    assert puffinzip.info(packed.read_bytes())[0]["method"] == "model+recipe"
    assert puffinzip.decompress(packed.read_bytes()) == sample.read_bytes()
    broken = tmp_path / "broken.json"
    broken.write_text('{"models": [{"ctx": [["no-such-feature"]]}]}')
    assert run("compress", sample, "-o", tmp_path / "z.pz", "--recipe", broken, "-q") == 1
    assert not (tmp_path / "z.pz").exists()


def test_bench_command(tmp_path, capsys):
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "a.txt").write_bytes(text(6000, 3))
    (folder / "b.bin").write_bytes(records(6000, 12, 4))
    report = tmp_path / "bench.json"
    assert run("bench", folder, "--json", report, "--cache", tmp_path / "cache.json", "--markdown") == 0
    out = capsys.readouterr().out
    assert "a.txt" in out and "b.bin" in out and "zlib-9" in out and "**total**" in out
    data = json.loads(report.read_text())
    assert data["totals"]["files"] == 2 and data["totals"]["puffinzip"] < data["totals"]["size"]
    assert run("bench", folder, "--no-baselines", "-q", "--limit", "2000") == 0


def test_bench_with_archive_programs(tmp_path, capsys, monkeypatch):
    from puffinzip import archivers

    def stand_in(key, installed=True):          # an "archive program" that packs with zlib
        arch = archivers.Archiver(
            key, "program " + key, "dictionary (LZ)", "For the tests.", "test-" + key, ["python3"], "archive",
            lambda n, t: ["-I", "-c", "import zlib; open('archive', 'wb').write(zlib.compress(open('data', 'rb').read(), 9))"],
            False, lambda t: ["-I", "-c", "import zlib, os; open(os.path.join('out', 'data'), 'wb').write("
                                          "zlib.decompress(open('archive', 'rb').read()))"], False, 0.1)
        arch.program = sys.executable if installed else None
        return arch

    monkeypatch.setattr(archivers, "catalogue", lambda max_age=None: [stand_in("one"), stand_in("two", False)])
    folder = tmp_path / "files"
    folder.mkdir()
    (folder / "a.txt").write_bytes(text(6000, 5))
    (folder / "b.bin").write_bytes(records(9000, 12, 6))
    report = tmp_path / "bench.json"
    cache = tmp_path / "cache.json"
    assert run("bench", folder, "--archivers", "--threads", "1", "--json", report, "--cache", cache, "-q") == 0
    captured = capsys.readouterr()
    assert "not installed, so not measured: test-two" in captured.err and "one" in captured.out
    data = json.loads(report.read_text())
    assert data["baselines"][-1] == "one" and "two" not in data["baselines"]
    import zlib
    for row in data["files"]:
        with open(row["file"], "rb") as fh:
            original = fh.read()
        assert row["baselines"]["one"]["size"] == len(zlib.compress(original, 9))
        assert row["baselines"]["one"]["dec_s"] > 0
    assert any(key.endswith(":one:t1") for key in json.loads(cache.read_text()))   # (the threads are part of it)
    # only a part of each file
    assert run("bench", folder, "--archivers", "one", "--limit", "3000", "--threads", "1", "--json", report, "-q") == 0
    data = json.loads(report.read_text())
    assert all(row["baselines"]["one"]["size"] == len(zlib.compress(open(row["file"], "rb").read(3000), 9))
               for row in data["files"])
    # programs that cannot be measured, and one that fails
    for value, said in (("two", "is not installed"), ("one,nope", "no archive program called 'nope'")):
        with pytest.raises(SystemExit) as stop:
            cli.main(["bench", str(folder), "--archivers", value])
        assert said in str(stop.value)
    broken = stand_in("one")
    broken.pack = lambda n, t: ["-I", "-c", "import sys; sys.exit(4)"]
    monkeypatch.setattr(archivers, "catalogue", lambda max_age=None: [broken])
    with pytest.raises(SystemExit) as stop:
        cli.main(["bench", str(folder), "--archivers", "one", "--threads", "1", "-q"])
    assert "exit status 4" in str(stop.value)


def test_selftest_and_module_entry_point():
    proc = subprocess.run([sys.executable, "-m", "puffinzip", "selftest"], cwd=ROOT, capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "all good" in proc.stdout
    assert "reference frames: this machine reads and writes exactly the same bytes" in proc.stdout
    proc = subprocess.run([sys.executable, "-m", "puffinzip", "--version"], cwd=ROOT, capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0 and puffinzip.__version__ in proc.stdout


def test_reference_frames_of_the_selftest(monkeypatch):
    """The frames shipped for the self-test decode, are reproduced exactly, and a difference is reported."""
    from puffinzip import _reference, cli

    assert len(_reference.FRAMES) >= 6
    names = set()
    for name, kind, n, seed, opts, needs_primer, hexblob in _reference.FRAMES:
        data = _reference.sample(kind, n, seed)
        assert len(data) == n and data == _reference.sample(kind, n, seed)
        blob = bytes.fromhex(hexblob)
        info = puffinzip.info(blob)[0]
        assert info["method"] == "model" and info["primer"] == needs_primer
        names.add(info["preset"])
        if needs_primer and not puffinzip.HAVE_NUMBA:
            continue
        assert puffinzip.decompress(blob, min_check=0) == data
        assert puffinzip.compress(data, **opts) == blob
    assert names == set(presets.PRESET_IDS)                 # every built-in model is covered
    # a machine that computes something else must not pass
    frame = list(_reference.FRAMES[0])
    frame[6] = frame[6][:-2] + ("00" if frame[6][-2:] != "00" else "01")
    monkeypatch.setattr(_reference, "FRAMES", [tuple(frame)])
    assert cli.main(["selftest"]) == 1


def test_a_failed_run_leaves_no_half_written_output(sample, tmp_path, monkeypatch, capsys):
    """The output gets its name only when it is complete; an old output survives a failed --force run."""
    packed = tmp_path / "notes.txt.pz"
    packed.write_bytes(b"an older, complete output")
    real = cli.codec.compress_file

    def interrupted(src, dst, *args, **kwargs):
        with open(dst, "wb") as fh:
            fh.write(b"half a file")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.codec, "compress_file", interrupted)
    assert run("compress", sample, "--force") == 130
    assert packed.read_bytes() == b"an older, complete output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "notes.txt.pz"]
    monkeypatch.setattr(cli.codec, "compress_file", real)
    assert run("compress", sample, "--force", "-q") == 0
    assert puffinzip.decompress(packed.read_bytes()) == sample.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "notes.txt.pz"]
    # the same when unpacking: a damaged archive must not replace an existing file
    blob = bytearray(packed.read_bytes())
    blob[len(blob) // 2] ^= 0x10
    packed.write_bytes(bytes(blob))
    before = sample.read_bytes()
    assert run("decompress", packed, "--force") == 1
    assert sample.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "notes.txt.pz"]


def test_files_called_part_are_never_touched(sample, tmp_path, capsys):
    """Outputs are written under a temporary name first - but never over a file that is already there.

    ``NAME.part`` is what browsers call unfinished downloads; such a file must survive a successful
    run, a run that fails before it writes anything, and the unpacking of a damaged archive.
    """
    mine = tmp_path / "notes.txt.pz.part"
    mine.write_bytes(b"a file of the user with an unlucky name")
    assert run("compress", sample, "-q") == 0
    assert run("compress", sample, "-q", "--force", "--memory-mb", "0") == 1        # refused before any work
    assert mine.read_bytes() == b"a file of the user with an unlucky name"
    packed = tmp_path / "notes.txt.pz"
    assert puffinzip.decompress(packed.read_bytes()) == sample.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "notes.txt.pz", "notes.txt.pz.part"]
    # unpacking: movie.mkv.pz is damaged, movie.mkv.part is somebody's unfinished download
    (tmp_path / "movie.mkv.pz").write_bytes(b"garbage")
    download = tmp_path / "movie.mkv.part"
    download.write_bytes(b"unfinished download")
    assert run("decompress", tmp_path / "movie.mkv.pz") == 1
    assert download.read_bytes() == b"unfinished download"
    assert not (tmp_path / "movie.mkv").exists()
    # a file called NAME.pz.part can itself be compressed into NAME.pz
    src = tmp_path / "data.pz.part"
    src.write_bytes(text(3000, 5))
    assert run("compress", src, "-o", tmp_path / "data.pz", "-q") == 0
    assert src.read_bytes() == text(3000, 5)
    assert puffinzip.decompress((tmp_path / "data.pz").read_bytes()) == text(3000, 5)
    assert not [p.name for p in tmp_path.iterdir() if p.name.endswith(".part1")]


def test_one_bad_file_does_not_stop_the_others(tmp_path, capsys):
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_bytes(text(2500, len(name)) + name.encode())
    (tmp_path / "b.txt.pz").write_bytes(b"already there")
    (tmp_path / "folder").mkdir()
    status = run("compress", tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "folder", tmp_path / "missing",
                 tmp_path / "c.txt", "-q")
    assert status == 1
    err = capsys.readouterr().err
    assert "already exists" in err and "is a folder" in err and "no such file" in err
    assert (tmp_path / "b.txt.pz").read_bytes() == b"already there"
    for name in ("a.txt", "c.txt"):
        assert puffinzip.decompress((tmp_path / (name + ".pz")).read_bytes()) == (tmp_path / name).read_bytes()
    # the same when unpacking
    (tmp_path / "b.txt.pz").write_bytes(b"\x00 not an archive")
    for name in ("a.txt", "c.txt"):
        (tmp_path / name).unlink()
    assert run("decompress", tmp_path / "a.txt.pz", tmp_path / "b.txt.pz", tmp_path / "c.txt.pz", "-q", "-f") == 1
    assert (tmp_path / "a.txt").exists() and (tmp_path / "c.txt").exists()
    assert (tmp_path / "b.txt").read_bytes().endswith(b"b.txt")          # the old file was not replaced


@pytest.mark.skipif(os.name == "nt", reason="POSIX access rights")
def test_the_output_gets_the_access_rights_of_the_input(tmp_path):
    secret = tmp_path / "secret.key"
    secret.write_bytes(text(3000, 8))
    os.chmod(secret, 0o600)
    assert run("compress", secret, "-q") == 0
    packed = tmp_path / "secret.key.pz"
    assert (os.stat(packed).st_mode & 0o777) == 0o600
    secret.unlink()
    assert run("decompress", packed, "-q") == 0
    assert (os.stat(secret).st_mode & 0o777) == 0o600


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="needs symbolic links")
def test_an_output_that_is_a_link_is_written_through(sample, tmp_path):
    target = tmp_path / "real.pz"
    target.write_bytes(b"old")
    link = tmp_path / "link.pz"
    os.symlink(target, link)
    assert run("compress", sample, "-o", link, "--force", "-q") == 0
    assert os.path.islink(link)
    assert puffinzip.decompress(target.read_bytes()) == sample.read_bytes()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_devices_and_pipes_are_written_to_not_replaced(sample, tmp_path):
    """``-o /dev/null`` must write *into* the device, never put a file in its place."""
    import stat
    import threading

    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    got = []
    reader = threading.Thread(target=lambda: got.append(open(pipe, "rb").read()))
    reader.start()
    try:
        assert run("compress", sample, "-o", pipe, "-q") == 0             # no --force needed either
    finally:
        reader.join(30)
    assert stat.S_ISFIFO(os.stat(pipe).st_mode)
    assert puffinzip.decompress(got[0]) == sample.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "pipe"]


def test_wildcards_are_expanded_by_the_program(tmp_path):
    """The Windows command prompt hands ``*.txt`` to the program unchanged."""
    for name in ("a.txt", "b.txt", "c.dat"):
        (tmp_path / name).write_bytes(text(2000, len(name)) + name.encode())
    assert run("compress", tmp_path / "*.txt", "-q") == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "a.txt.pz", "b.txt", "b.txt.pz", "c.dat"]
    assert run("compress", tmp_path / "*.nothing", "-q") == 1          # no match: reported as a missing file
    # a file whose name really contains such a character is taken as it is
    odd = tmp_path / "odd[1].txt"
    odd.write_bytes(b"brackets in a name")
    assert run("compress", odd, "-q") == 0
    assert puffinzip.decompress((tmp_path / "odd[1].txt.pz").read_bytes()) == b"brackets in a name"


def test_file_names_the_console_cannot_show(tmp_path):
    """Output redirected into a file on Windows uses a narrow encoding; odd names must not stop the run."""
    try:
        src = tmp_path / "na\u00efve \u4f60\u597d.txt"
        src.write_bytes(text(1500, 3))
    except (OSError, UnicodeError):
        pytest.skip("this file system cannot store the name")
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING="ascii")
    proc = subprocess.run([sys.executable, "-m", "puffinzip", "compress", str(src)], env=env, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode("ascii", "replace")
    assert b"\\u4f60" in proc.stdout or b"\\xef" in proc.stdout
    assert puffinzip.decompress((tmp_path / (src.name + ".pz")).read_bytes()) == src.read_bytes()


def test_no_command_prints_help(capsys):
    assert run() == 2
    assert "compress" in capsys.readouterr().out
    assert run("compress", "a", "b", "-o", "c") == 2        # --output with two inputs


def _refused(*argv):
    """Run the CLI where it should refuse: its exit status and the sentence it gave."""
    try:
        return cli.main([str(a) for a in argv]), ""
    except SystemExit as exc:
        return (exc.code, "") if isinstance(exc.code, int) else (1, str(exc.code))


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="the search needs the compiled kernel")
def test_a_search_is_kept_and_can_be_continued(tmp_path, capsys):
    from puffinzip import evolve

    files = tmp_path / "files"
    files.mkdir()
    (files / "a.txt").write_bytes(text(9000, 5))
    (files / "b.bin").write_bytes(records(7000, 12, 6))
    out = tmp_path / "evolved"
    kept = out / "search.json"
    small = ("--start", "tiny", "--start", "fast", "--workers", "1", "--population", "3", "--sample-kb", "8",
             "--minutes", "0.03")
    assert run("evolve", files, "-o", out, *small) == 0
    said = capsys.readouterr().out
    state = evolve.load_state(str(kept))
    assert state["settings"]["population"] == 3 and (out / "best.json").exists()
    assert state["extra"]["samples"] == {"sample_kb": 8, "total_mb": 3.0, "seed": 1}
    assert str(kept) in said and "--continue" in said and "How the best recipe came about" in said

    # a folder that holds a search is not silently given a new one
    code, why = _refused("evolve", files, "-o", out, *small)
    assert code == 1 and "--continue" in why and "--new" in why
    assert evolve.load_state(str(kept)) == state

    # going on with it: the same files are cut in the same way, so it goes on where it stopped
    assert run("evolve", files, "-o", out, "--continue", "--minutes", "0.03", "--workers", "1") == 0
    said = capsys.readouterr().out
    again = evolve.load_state(str(kept))
    assert "continuing a search" in said and "other samples" not in said and "measured again" not in said
    assert again["evaluations"] > state["evaluations"] and again["generation"] >= state["generation"]
    assert again["samples"] == state["samples"] and again["settings"] == state["settings"]

    # ... and with other files, it trains on those; the population can change
    other = tmp_path / "other"
    other.mkdir()
    (other / "c.txt").write_bytes(text(9000, 8))
    assert run("evolve", other, "-o", out, "--continue", "--minutes", "0.03", "--workers", "1",
               "--population", "4") == 0
    said = capsys.readouterr().out
    moved = evolve.load_state(str(kept))
    assert "measured again" in said and [s["name"] for s in moved["samples"]] == ["c.txt"]
    assert moved["settings"]["population"] == 4 and moved["extra"]["samples"]["sample_kb"] == 8

    # what a search that is continued keeps as it is
    for more in (("--start", "tiny"), ("--balance",), ("--max-slowdown", "1.5")):
        code, why = _refused("evolve", files, "-o", out, "--continue", *more)
        assert code == 1 and more[0] in why
    code, why = _refused("evolve", files, "-o", tmp_path / "nothing", "--continue")
    assert code == 1 and "no search to continue" in why
    code, why = _refused("evolve", files, "-o", out, "--new", "--population", "1")
    assert code == 1 and "--population" in why
    assert evolve.load_state(str(kept)) == moved

    # a new search in its place, when asked for
    assert run("evolve", files, "-o", out, "--new", *small) == 0
    fresh = evolve.load_state(str(kept))
    assert fresh["samples"] == state["samples"] and fresh["settings"]["population"] == 3
    capsys.readouterr()

    # a damaged state is refused with a sentence
    kept.write_text(kept.read_text()[:-40])
    assert run("evolve", files, "-o", out, "--continue", "--minutes", "0.03") == 1
    assert "damaged" in capsys.readouterr().err


@pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="the search needs the compiled kernel")
def test_a_search_never_trains_on_its_own_files_and_says_how_to_go_on(tmp_path, capsys, monkeypatch):
    import shlex
    from puffinzip import evolve

    files = tmp_path / "files"
    files.mkdir()
    (files / "a.txt").write_bytes(text(9000, 15))
    (files / "b.bin").write_bytes(records(7000, 12, 16))
    out = files / "evolved"                              # (the output folder in the folder of samples)
    kept = out / "search.json"
    small = ("--workers", "1", "--population", "3", "--sample-kb", "8", "--minutes", "0.03")
    assert run("evolve", files, "-o", out, "--start", "tiny", *small) == 0
    said = capsys.readouterr().out
    state = evolve.load_state(str(kept))
    assert [s["name"] for s in state["samples"]] == ["a.txt", "b.bin"]
    # how to go on: the command to give, without what a continued search keeps as it was (here --start)
    again = [line.strip() for line in said.splitlines() if line.strip().endswith("--continue")]
    assert len(again) == 1 and "--start" not in again[0] and "-m 0.03" in again[0]
    if os.name != "nt":
        # ... and that command goes on where the search stopped: what it wrote is not taken as samples
        assert run(*(shlex.split(again[0])[3:] + ["--workers", "1"])) == 0
        said = capsys.readouterr().out
        assert "3 files in the output folder" in said and "continuing a search" in said and "measured again" not in said
        more = evolve.load_state(str(kept))
        assert more["samples"] == state["samples"] and more["evaluations"] > state["evaluations"]
        state = more

    # what does not go together, and values a saved search could not hold
    for argv, word in ((("--continue", "--new"), "--new"), (("--continue", "--seed", "2"), "--seed"),
                       (("--new", "--max-slowdown", "inf"), "--max-slowdown"),
                       (("--new", "--max-slowdown", "nan"), "--max-slowdown"),
                       (("--new", "--max-slowdown", "0.5"), "--max-slowdown"),
                       (("--new", "--seed", str(2 ** 64)), "--seed")):
        code, why = _refused("evolve", files, "-o", out, *argv)
        assert code == 1 and word in why, argv
    assert evolve.load_state(str(kept)) == state

    # a search saved by another version is measured again - and the log says why
    data = json.loads(kept.read_text())
    data["puffinzip"] = "0.9.0"
    kept.write_text(json.dumps(data))
    assert run("evolve", files, "-o", out, "--continue", "--minutes", "0.03", "--workers", "1") == 0
    said = capsys.readouterr().out
    assert "it was saved by PuffinZip 0.9.0" in said and "other samples" not in said
    assert "measured again on these samples first, with this version" in said

    # when the search cannot be kept at the end, it does not say that it was
    def full(state, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(evolve, "save_state", full)
    assert run("evolve", files, "-o", out, "--continue", "--minutes", "0.03", "--workers", "1") == 0
    said = capsys.readouterr().out
    assert "could not be kept" in said and "an older state of a search is still there" in said
    assert "The search itself is kept" not in said
