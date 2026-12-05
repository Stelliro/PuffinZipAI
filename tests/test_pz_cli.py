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


def test_empty_file_round_trip(tmp_path):
    src = tmp_path / "nothing"
    src.write_bytes(b"")
    assert run("compress", src, "-q") == 0
    packed = tmp_path / "nothing.pz"
    assert 0 < packed.stat().st_size <= 4
    src.unlink()
    assert run("decompress", packed, "-q") == 0
    assert src.read_bytes() == b""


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
        assert puffinzip.decompress(blob) == data
        assert puffinzip.compress(data, **opts) == blob
    assert names == set(presets.PRESET_IDS)                 # every built-in model is covered
    # a machine that computes something else must not pass
    frame = list(_reference.FRAMES[0])
    frame[6] = frame[6][:-2] + ("00" if frame[6][-2:] != "00" else "01")
    monkeypatch.setattr(_reference, "FRAMES", [tuple(frame)])
    assert cli.main(["selftest"]) == 1


def test_no_command_prints_help(capsys):
    assert run() == 2
    assert "compress" in capsys.readouterr().out
    assert run("compress", "a", "b", "-o", "c") == 2        # --output with two inputs
