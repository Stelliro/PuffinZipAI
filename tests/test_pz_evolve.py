"""The evolution search (tiny runs - the real thing takes minutes to hours)."""
from __future__ import annotations

import json
import random

import pytest

import puffinzip
from puffinzip import evolve, presets, recipe

from pz_samples import noise, records, text

pytestmark = pytest.mark.skipif(not puffinzip.HAVE_NUMBA, reason="the search needs the compiled kernel")


def test_complexity_grows_with_the_model():
    tiny, fast, full = (evolve.complexity(presets.get(n)) for n in ("tiny", "fast", "text-prose"))
    assert 0 < tiny < fast < full
    rec = presets.get("fast")
    bigger = recipe.validate(dict(rec, models=rec["models"] + [{"ctx": [["byte", 1], ["byte", 3]]}]))
    assert evolve.complexity(bigger) > evolve.complexity(rec)


def test_random_building_blocks_are_valid():
    rng = random.Random(3)
    for _ in range(500):
        ctx = evolve.random_context(rng)
        assert recipe._norm_ctx(ctx, "ctx") == ctx
        rec = {"models": [{"ctx": []}, {"ctx": ctx}], "mixers": [evolve.random_selector(rng)]}
        apm = evolve.random_apm(rng)
        rec["apms"] = [dict(apm, weight=4)]
        rec["mix_weight"] = 12
        recipe.validate(rec)


def test_mutation_and_crossover_respect_the_complexity_limit():
    rng = random.Random(4)
    a, b = presets.get("text"), presets.get("binary")
    limit = max(evolve.complexity(a), evolve.complexity(b)) * 1.05
    made = 0
    for _ in range(300):
        res = evolve.mutate(a, rng, limit) if rng.random() < 0.7 else evolve.crossover(a, b, rng, limit)
        if res is None:
            continue
        child, note = res
        assert recipe.validate(child) == child
        assert evolve.complexity(child) <= limit + 1e-9
        made += 1
    assert made > 150


def test_samples_are_prepared_like_the_compressor_would():
    s = evolve.Sample("t", text(8000, 5))
    assert s.text and s.reclen == 0 and not s.x86 and s.n == 8000
    r = evolve.Sample("r", records(24000, 24, 6))
    assert not r.text and r.reclen == 24
    n = evolve.Sample("n", noise(5000, 7))
    assert n.reclen == 0


def test_load_samples(tmp_path):
    (tmp_path / "a.txt").write_bytes(text(50000, 8))
    (tmp_path / "b.bin").write_bytes(records(30000, 16, 9))
    (tmp_path / "small").write_bytes(b"tiny")
    samples = evolve.load_samples([str(tmp_path)], sample_bytes=16384, max_total=40000)
    assert samples and all(s.n <= 16384 for s in samples)
    assert sum(s.n for s in samples) <= 40000 + 16384
    assert "small" not in {s.name for s in samples}
    again = evolve.load_samples([str(tmp_path)], sample_bytes=16384, max_total=40000)
    assert [(s.name, s.n) for s in samples] == [(s.name, s.n) for s in again]
    with pytest.raises((ValueError, FileNotFoundError)):
        evolve.load_samples([str(tmp_path / "nothing-here")])


def test_evaluate_matches_real_compression_and_can_stop_early():
    samples = [evolve.Sample("t", text(6000, 10)), evolve.Sample("r", records(6000, 12, 11))]
    rec = presets.get("fast")
    total, sizes = evolve.evaluate(rec, samples)
    assert total == sum(sizes) and len(sizes) == 2
    exact = len(puffinzip.compress(text(6000, 10), "fast", primer=False, checksum=0, records=0, filter="none"))
    assert abs(sizes[0] - exact) <= 16                       # payload versus payload + header
    worse = recipe.validate({"models": [{"ctx": [], "direct": True}], "match": []})
    bad_total, _ = evolve.evaluate(worse, samples, reference=sizes, tolerance=0.01)
    assert bad_total == float("inf")
    full_total, _ = evolve.evaluate(worse, samples)
    assert full_total > total


def test_a_short_search_never_gets_worse_and_writes_its_result(tmp_path):
    samples = [evolve.Sample("t", text(12000, 12)), evolve.Sample("r", records(8000, 12, 13))]
    lines = []
    report = evolve.evolve(samples, [presets.get("fast")], minutes=5.0, max_evaluations=25, population=4,
                           workers=1, seed=3, out_dir=str(tmp_path / "out"), log=lines.append)
    assert report["bytes"] <= report["seed_bytes"]
    best = recipe.validate(report["recipe"])
    assert json.loads((tmp_path / "out" / "best.json").read_text())
    saved = recipe.from_json((tmp_path / "out" / "best.json").read_text())
    assert recipe.to_bytes(saved) == recipe.to_bytes(best)
    assert (tmp_path / "out" / "history.json").exists()
    assert lines
    # the result can be used straight away
    data = text(5000, 14)
    assert puffinzip.decompress(puffinzip.compress(data, recipe=saved)) == data


def test_search_is_reproducible():
    samples = [evolve.Sample("t", text(6000, 15))]
    kw = dict(minutes=5.0, max_evaluations=12, population=4, workers=1, seed=7, log=lambda m: None)
    a = evolve.evolve(samples, [presets.get("tiny")], **kw)
    b = evolve.evolve(samples, [presets.get("tiny")], **kw)
    assert a["bytes"] == b["bytes"] and recipe.to_bytes(a["recipe"]) == recipe.to_bytes(b["recipe"])
    assert a["evaluations"] == 12 and a["bytes"] == sum(a["sizes"])
    kw["workers"] = 3                         # the limit on evaluations also holds with several workers
    assert evolve.evolve(samples, [presets.get("tiny")], **kw)["evaluations"] == 12


def test_a_sample_that_cannot_be_compressed_does_not_stop_the_search():
    samples = [evolve.Sample("n", noise(9000, 31)), evolve.Sample("t", text(9000, 32))]
    rec = presets.get("fast")
    total, sizes = evolve.evaluate(rec, samples)
    assert sizes[0] == 9001 and total == sum(sizes)             # counted as stored: its size plus one byte
    again, sizes2 = evolve.evaluate(rec, samples, reference=sizes)
    assert again == total and sizes2 == sizes                   # ... also when measured against a reference
    report = evolve.evolve(samples, [rec], minutes=5.0, max_evaluations=25, population=4, workers=1, seed=3,
                           log=lambda m: None)
    assert len(report["population"]) > 1                        # other recipes were measured and kept
    assert report["sizes"][0] == 9001


def test_a_recipe_may_lose_on_the_first_samples_and_win_on_the_others():
    samples = [evolve.Sample("a", text(30000, 33)), evolve.Sample("b", text(30000, 34))]
    rec = presets.get("fast")
    total, sizes = evolve.evaluate(rec, samples)
    # a reference that is 5% better on the first sample and 20% worse on the second
    reference = [int(sizes[0] / 1.05), int(sizes[1] * 1.2)]
    assert sizes[0] - reference[0] > 200 and total < sum(reference)
    assert evolve.evaluate(rec, samples, reference=reference) == (total, sizes)
    # ... but one that is far behind is dropped, without doing all of the work
    hopeless = [z // 2 for z in sizes]
    lost, partial = evolve.evaluate(rec, samples, reference=hopeless)
    assert lost == float("inf") and len(partial) < 2


def test_balanced_scoring_gives_every_sample_the_same_weight(tmp_path):
    samples = [evolve.Sample("t", text(12000, 21)), evolve.Sample("n", records(3000, 12, 22))]
    rec = presets.get("fast")
    total, sizes = evolve.evaluate(rec, samples)
    weights = [(sum(sizes) / 2.0) / z for z in sizes]
    weighted, sizes2 = evolve.evaluate(rec, samples, weights=weights)
    assert sizes2 == sizes and abs(weighted - total) < 1e-6          # the reference recipe keeps its total
    assert abs(weights[0] * sizes[0] - weights[1] * sizes[1]) < 1e-6  # ... and both samples weigh the same
    lines = []
    report = evolve.evolve(samples, [rec], minutes=5.0, max_evaluations=15, population=4, workers=1, seed=5,
                           balance=True, out_dir=str(tmp_path / "out"), log=lines.append)
    assert report["balanced"] and report["balanced_bytes"] <= report["seed_balanced_bytes"] + 1e-6
    assert len(report["sizes"]) == 2
    recipe.validate(report["recipe"])
    # what is called "bytes" is real bytes everywhere: in the report, the log and the saved recipe
    real = sum(report["sizes"])
    assert report["bytes"] == real and report["seed_bytes"] == sum(sizes)
    assert abs(report["seed_balanced_bytes"] - sum(sizes)) < 1e-6
    assert f"best {real:,} bytes" in lines[-1]
    saved = json.loads((tmp_path / "out" / "best.json").read_text())
    assert f"{real} bytes" in saved["description"]
    history = json.loads((tmp_path / "out" / "history.json").read_text())
    assert history["seed_bytes"] == sum(sizes) and history["history"][-1]["bytes"] == real


def test_a_slowdown_limit_is_measured_against_the_best_starting_recipe():
    samples = [evolve.Sample("t", text(9000, 43))]
    seeds = [presets.get("fast"), presets.get("tiny")]
    lines = []
    for limit in (1.0, 1.3):
        report = evolve.evolve(samples, seeds, minutes=5.0, max_evaluations=30, population=4, workers=1, seed=3,
                               speed_weight=0.0, max_slowdown=limit, log=lines.append)
        assert report["bytes"] <= report["seed_bytes"]
        assert report["complexity"] <= report["seed_complexity"] * limit + 1e-9
        # with the size as the only score, every entry of the history is smaller than the one before it
        sizes = [h["bytes"] for h in report["history"]]
        assert all(b < a for a, b in zip(sizes, sizes[1:]))
    assert any("times the best starting recipe" in line for line in lines)
    with pytest.raises(ValueError):
        evolve.evolve(samples, seeds, minutes=0.01, max_slowdown=0.9, log=lambda m: None)


def test_progress_reports_follow_the_search():
    samples = [evolve.Sample("t", text(9000, 41)), evolve.Sample("r", records(6000, 12, 42))]
    seen = []
    report = evolve.evolve(samples, [presets.get("fast"), presets.get("tiny")], minutes=5.0, max_evaluations=20,
                           population=4, workers=1, seed=9, log=lambda m: None, progress=seen.append)
    seeds = [s for s in seen if s["phase"] == "seeds"]
    search = [s for s in seen if s["phase"] == "search"]
    assert [s["done"] for s in seeds] == [0, 1, 2] and all(s["total"] == 2 for s in seeds)
    assert seen.index(search[0]) > seen.index(seeds[-1])
    assert [s["evaluations"] for s in search] == list(range(2, 21))      # one report per measured recipe
    assert search[0]["bytes"] == search[0]["seed_bytes"] == report["seed_bytes"]
    assert search[-1]["bytes"] == report["bytes"]
    assert all(s["input_bytes"] == 15000 for s in seen)
    # every new best is announced, and nothing else is
    assert [s["bytes"] for s in search if s["improved"]] == [h["bytes"] for h in report["history"]]
    assert all(a["seconds"] <= b["seconds"] for a, b in zip(seen, seen[1:]))
