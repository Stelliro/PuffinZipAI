"""The evolution search (tiny runs - the real thing takes minutes to hours)."""
from __future__ import annotations

import json
import os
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


# ---------------------------------------------------------------------------
# generations, the family tree, and a search that is kept and continued
# ---------------------------------------------------------------------------

def _search(samples, **more):
    """A small search that ends by a count, with one worker: what it finds depends on nothing else."""
    kw = dict(minutes=30.0, population=4, workers=1, seed=7, speed_weight=0.0, log=lambda m: None)
    kw.update(more)
    if "resume" in kw:
        return evolve.evolve(samples, **kw)
    return evolve.evolve(samples, [presets.get("fast"), presets.get("tiny")], **kw)


def _found(report):
    """What a search has found and how it got there - everything but the clock."""
    return {"bytes": report["bytes"], "recipe": recipe.to_bytes(report["recipe"]), "sizes": report["sizes"],
            "evaluations": report["evaluations"], "generation": report["generation"],
            "history": [(h["evals"], h["bytes"], h["note"], h["generation"], h["id"]) for h in report["history"]],
            "generations": [{k: v for k, v in g.items() if k != "seconds"} for g in report["generations"]],
            "population": [(p["id"], p["parents"], p["born"], p["bytes"], p["note"], recipe.to_bytes(p["recipe"]))
                           for p in report["population"]],
            "lineage": report["lineage"]}


def _samples(seed=0):
    return [evolve.Sample("t", text(12000, 50 + seed)), evolve.Sample("r", records(8000, 12, 51 + seed))]


def test_the_search_counts_generations_and_knows_where_every_recipe_came_from():
    seen = []
    report = _search(_samples(), max_evaluations=2 + 5 * 4, progress=seen.append)
    assert report["generation"] == 5 and report["evaluations"] == 22 and report["measured"] == 22
    assert not report["resumed"] and report["same_samples"] is None
    gens = report["generations"]
    assert [g["generation"] for g in gens] == [0, 1, 2, 3, 4, 5]
    assert gens[0]["tried"] == 2 and gens[0]["evaluations"] == 2 and gens[0]["bytes"] == report["seed_bytes"]
    assert [g["tried"] for g in gens[1:]] == [4] * 5 and [g["evaluations"] for g in gens] == [2, 6, 10, 14, 18, 22]
    for before, after in zip(gens, gens[1:]):
        assert after["bytes"] <= before["bytes"]                 # the best recipe never gets worse
        assert after["improved"] == (after["bytes"] < before["bytes"])
        assert 0 <= after["joined"] <= after["tried"]
    for g in gens:
        assert g["bytes"] <= g["mean"] <= g["worst"] and 1 <= g["members"] <= 4
    assert gens[-1]["bytes"] == report["bytes"] < report["seed_bytes"]

    members = report["population"]
    assert 1 < len(members) <= 4 and len({m["id"] for m in members}) == len(members)
    assert members[0]["bytes"] == report["bytes"] == min(m["bytes"] for m in members)
    for m in members:
        assert m["bytes"] == sum(m["sizes"]) and 0 <= m["born"] <= 5 and all(p < m["id"] for p in m["parents"])
        assert (m["born"] == 0) == (not m["parents"])            # a starting recipe has no parents
        assert evolve.evaluate(m["recipe"], _samples())[1] == m["sizes"]

    # the way to the best recipe: from a starting recipe, one change after the other
    way = report["lineage"]
    assert way[0]["parents"] == [] and way[0]["born"] == 0 and way[0]["note"].startswith("seed ")
    assert way[-1]["id"] == members[0]["id"] and way[-1]["bytes"] == report["bytes"] and len(way) > 1
    for older, newer in zip(way, way[1:]):
        assert newer["parents"][0] == older["id"] and newer["born"] >= older["born"]
    # every new best names the recipe and its generation
    assert [h["id"] for h in report["history"]][-1] == way[-1]["id"]
    assert all(0 <= h["generation"] <= 5 for h in report["history"])

    # a program with a display is told at the end of every generation
    told = [s for s in seen if s["phase"] == "generation"]
    assert [s["summary"]["generation"] for s in told] == [0, 1, 2, 3, 4, 5]
    assert [s["summary"] for s in told] == gens
    assert told[-1]["lineage"] == way and [m["id"] for m in told[-1]["members"]] == [m["id"] for m in members]
    assert seen.index(told[0]) < min(i for i, s in enumerate(seen) if s["phase"] == "search")
    assert all("generation" in s for s in seen)


def test_a_search_that_is_continued_goes_on_exactly_where_it_stopped(tmp_path):
    whole = _found(_search(_samples(), max_evaluations=45))
    out = tmp_path / "kept"
    first = _search(_samples(), max_evaluations=23, out_dir=str(out))        # (stops in the middle of a generation)
    assert first["generation"] == 5 and first["state"]["current"]["tried"] == 1
    state = evolve.load_state(str(out / "search.json"))
    assert state == evolve.check_state(first["state"])
    lines = []
    second = _search(_samples(), resume=state, max_evaluations=22, out_dir=str(out), log=lines.append, population=None)
    assert second["resumed"] and second["same_samples"] is True and second["measured"] == 22
    assert _found(second) == whole
    assert any("continuing a search: generation 5, 23 recipes tried" in line for line in lines)
    assert "22 recipes (45 in all, generation 10)" in lines[-1] and "best %s bytes" % "{:,}".format(second["bytes"]) in lines[-1]
    # the time of both runs is added up, and what was written is the search as it is now
    assert second["seconds"] >= first["seconds"] and evolve.load_state(str(out / "search.json")) == second["state"]
    saved = recipe.from_json((out / "best.json").read_text())
    assert recipe.to_bytes(saved) == recipe.to_bytes(recipe.validate(dict(second["recipe"], name="evolved")))
    # ... and once more, in three parts
    third = _search(_samples(), resume=evolve.check_state(_search(_samples(), max_evaluations=9)["state"]),
                    max_evaluations=14, population=None)
    assert _found(_search(_samples(), resume=third["state"], max_evaluations=22, population=None)) == whole
    # the recipes of a search that is continued are its own: others cannot be given as well
    with pytest.raises(ValueError):
        evolve.evolve(_samples(), [presets.get("tiny")], resume=state, log=lambda m: None)


def test_a_search_can_go_on_with_other_samples():
    first = _search(_samples(), max_evaluations=30)
    others = _samples(seed=7)
    seen = []
    lines = []
    report = _search(others, resume=first["state"], max_evaluations=20, population=None, progress=seen.append,
                     log=lines.append)
    assert report["resumed"] and report["same_samples"] is False
    assert any("measured again" in line for line in lines)
    # the two starting recipes and the members that are not one of them were measured again
    again = len({m["id"] for m in first["population"]} | {1, 2})
    assert report["measured"] == 20 and report["evaluations"] == 30 + 20
    resume = [s for s in seen if s["phase"] == "resume"]
    assert [s["done"] for s in resume] == [0] + list(range(1, again + 1)) + [again]
    assert all(s["total"] == again and s["same_samples"] is False for s in resume)
    starts = resume[-1]["starts"]
    assert [s["recipe"]["name"] for s in starts] == ["fast", "tiny"]
    for start in starts:
        assert evolve.evaluate(start["recipe"], others)[1] == start["sizes"] and start["bytes"] == sum(start["sizes"])
    assert report["seed_bytes"] == min(s["bytes"] for s in starts)
    # every size is one on the new samples; what was found on the old ones is still there and is better than the start
    for m in report["population"]:
        assert evolve.evaluate(m["recipe"], others)[1] == m["sizes"]
    assert report["bytes"] < report["seed_bytes"]
    # sizes on other samples cannot be compared: the history begins anew, the generations go on counting
    assert report["history"][0]["evals"] == 30 + again and report["generations"][0]["generation"] == first["generation"]
    assert report["generation"] > first["generation"]
    assert all(step["bytes"] is None or step["bytes"] > 0 for step in report["lineage"])
    assert report["lineage"][-1]["bytes"] == report["bytes"]
    # the same goes for another memory budget: sizes may differ
    report = _search(_samples(), resume=first["state"], max_evaluations=12, population=None, memory=64 << 20)
    assert report["same_samples"] is False


def test_the_population_can_grow_or_shrink_when_a_search_is_continued():
    first = _search(_samples(), max_evaluations=30)
    assert len(first["population"]) == 4
    small = _search(_samples(), resume=first["state"], max_evaluations=8, population=2)
    assert len(small["population"]) == 2 and small["state"]["settings"]["population"] == 2
    assert [m["id"] for m in small["population"]][0] in {m["id"] for m in first["population"]} | \
        {m["id"] for m in small["population"] if m["born"] > first["generation"]}
    large = _search(_samples(), resume=first["state"], max_evaluations=40, population=12)
    assert 4 < len(large["population"]) <= 12
    assert large["bytes"] <= first["bytes"]
    for bad in (0, 257, 2.5, True):
        with pytest.raises(ValueError):
            _search(_samples(), max_evaluations=4, population=bad)


def test_the_state_is_handed_out_while_the_search_runs():
    states = []
    box = {"note": "first"}

    def keep(state):
        states.append(evolve.check_state(json.loads(json.dumps(state))))      # (it is plain data)
        state["population"].clear()                                          # ... and the receiver's own
        box["note"] = "generation %d" % state["generation"]

    report = _search(_samples(), max_evaluations=2 + 3 * 4, checkpoint=keep, checkpoint_seconds=0.0, extra=box)
    assert [s["generation"] for s in states] == [1, 2, 3, 3]                 # every generation, and the end
    assert [s["extra"]["note"] for s in states] == ["first", "generation 1", "generation 2", "generation 3"]
    assert states[-1] == evolve.check_state(report["state"]) and len(report["population"]) > 1
    assert _found(_search(_samples(), resume=states[1], max_evaluations=4, population=None)) == _found(report)
    # what a continued search keeps with its state stays, and new things are put over it
    again = _search(_samples(), resume=states[-1], max_evaluations=4, population=None, extra={"more": 1})
    assert again["state"]["extra"] == {"note": "generation 3", "more": 1}
    # only every so often, if the caller says so
    states.clear()
    _search(_samples(), max_evaluations=2 + 3 * 4, checkpoint=keep, checkpoint_seconds=3600.0)
    assert len(states) == 1
    # a state that cannot be saved does not end a search
    lines = []

    def full(state):
        raise OSError(28, "No space left on device")

    report = _search(_samples(), max_evaluations=2 + 3 * 4, checkpoint=full, checkpoint_seconds=0.0, log=lines.append)
    assert report["generation"] == 3 and len([line for line in lines if "could not be saved" in line]) == 1
    assert "best" in lines[-1]


def test_a_saved_search_is_checked_before_it_is_used(tmp_path):
    report = _search(_samples(), max_evaluations=14, out_dir=str(tmp_path))
    path = tmp_path / "search.json"
    good = json.loads(path.read_text())
    assert evolve.load_state(str(path)) == evolve.check_state(good) == evolve.check_state(report["state"])
    if os.name == "posix":
        assert (path.stat().st_mode & 0o777) == 0o600                        # it names the sample files
    assert not (tmp_path / "search.json.tmp").exists()
    # only names, sizes and fingerprints of the samples are kept - never their content
    assert good["samples"] == evolve.describe_samples(_samples())
    assert [s["name"] for s in good["samples"]] == ["t", "r"]
    kept, words = path.read_bytes(), text(12000, 50)
    assert all(words[i:i + 32] not in kept for i in range(0, len(words) - 32, 500))
    assert evolve.describe_samples(_samples(seed=1)) != good["samples"]

    def changed(edit):
        state = json.loads(path.read_text())
        edit(state)
        return state

    def drop(key):
        return lambda s: s.pop(key)

    def put(key, value):
        return lambda s: s.__setitem__(key, value)

    deep: list = []
    inner = deep
    for _ in range(50000):
        inner.append([])
        inner = inner[0]
    bad = [drop(key) for key in good if key not in ("extra", "puffinzip", "flying")]
    bad += [put("format", "something-else"), put("version", 0), put("version", "1"), put("extra", []),
            put("weights", [1.0]), put("weights", [float("nan"), 1.0]), put("seen", ["xyz"]), put("seen", [1]),
            put("next_id", 1), put("evaluations", -1), put("seconds", float("inf")), put("generation", 1.5),
            put("rng", [3, [0] * 624, None]), put("rng", [2, [0] * 625, None]), put("rng", [3, [2 ** 32] * 625, None]),
            put("rng", [3, [0] * 624 + [625], None]), put("samples", []), put("starts", []), put("population", []),
            put("tree", []), put("history", [{}]), put("generations", [{"generation": 1}]),
            lambda s: s["settings"].__setitem__("population", 0),
            lambda s: s["settings"].__setitem__("max_complexity", 0),
            lambda s: s["settings"].__setitem__("balance", 1),
            lambda s: s["samples"][0].__setitem__("digest", "0" * 31),
            lambda s: s["population"][0].__setitem__("sizes", [1]),
            lambda s: s["population"][0].__setitem__("bytes", float("nan")),
            lambda s: s["population"][0].__setitem__("recipe", {"models": []}),
            lambda s: s["population"][0].__setitem__("recipe", "text-code"),
            lambda s: s["population"][0]["recipe"]["models"][0].__setitem__("bits", 99),
            lambda s: s["population"][1].__setitem__("id", s["population"][0]["id"]),
            lambda s: s["population"][-1].__setitem__("parents", [s["population"][-1]["id"]]),
            lambda s: s["population"][0].__setitem__("parents", [1, 2, 3]),
            lambda s: s["population"].extend([s["population"][0]] * 400),
            lambda s: s["starts"][0].__setitem__("recipe", None),
            lambda s: s["starts"][0].__setitem__("sizes", [-1, 5]),
            lambda s: s["tree"].__setitem__("x", {"parents": [], "born": 0, "note": "", "bytes": 1}),
            lambda s: s["tree"].__setitem__("3", {"parents": [3], "born": 0, "note": "", "bytes": 1}),
            lambda s: s["tree"].__setitem__("3", {"parents": [], "born": 0, "note": 5, "bytes": 1}),
            lambda s: s["current"].__setitem__("tried", None),
            lambda s: s["history"][0].__setitem__("bytes", "many"),
            # numbers of any size, characters that count as digits, values that would only fail later
            put("seconds", 10 ** 400), put("evaluations", 10 ** 400), put("next_id", 2 ** 60), put("seed_bytes", 0),
            put("seed_score", 0), put("rng", [3, [0] * 624 + [624], None]),
            lambda s: s["settings"].__setitem__("speed_weight", 10 ** 400),
            lambda s: s["population"][0].__setitem__("sizes", [10 ** 400] * len(s["samples"])),
            lambda s: s["population"][0].__setitem__("bytes", -(10 ** 400)),
            lambda s: s["generations"][0].__setitem__("mean", 10 ** 400),
            lambda s: s["tree"].__setitem__("\u00b2", {"parents": [], "born": 0, "note": "", "bytes": 1}),
            lambda s: s["tree"].__setitem__("\u0663", {"parents": [], "born": 0, "note": "", "bytes": 1}),
            # what is kept with it must be plain data that can be written again
            put("extra", {"note": float("nan")}), put("extra", {"deep": deep}),
            # the recipes that were being measured
            put("flying", "none"), put("flying", [{"id": 99}]),
            lambda s: s.__setitem__("flying", [{"id": s["population"][0]["id"], "parents": [], "note": "",
                                                "recipe": s["population"][0]["recipe"]}]),
            lambda s: s.__setitem__("flying", [{"id": s["next_id"], "parents": [], "note": "",
                                                "recipe": s["population"][0]["recipe"]}]),
            lambda s: s.__setitem__("flying", [{"id": s["next_id"] - 1, "parents": [s["next_id"]], "note": "",
                                                "recipe": s["population"][0]["recipe"]}]),
            lambda s: s.__setitem__("flying", [{"id": s["next_id"] - 1, "parents": [], "note": "",
                                                "recipe": {"models": []}}])]
    for number, edit in enumerate(bad):
        with pytest.raises(evolve.StateError):
            evolve.check_state(changed(edit))
        # ... and a search does not start from it
        with pytest.raises(evolve.StateError):
            _search(_samples(), resume=changed(edit), max_evaluations=2)
    for junk in (None, [], "search", 7, {}, {"format": evolve.STATE_FORMAT}):
        with pytest.raises(evolve.StateError):
            evolve.check_state(junk)
    with pytest.raises(evolve.StateError, match="newer version"):
        evolve.check_state(changed(put("version", evolve.STATE_VERSION + 1)))
    # a search saved before the recipes being measured were kept has none
    assert evolve.check_state(changed(drop("flying")))["flying"] == []

    # files that are not a saved search
    for name, content in (("empty", b""), ("cut", path.read_bytes()[:500]), ("text", b"hello"), ("bytes", b"\xff\xfe\x00"),
                          ("deep", b"[" * 100000), ("list", b"[1, 2]"), ("number", b"1" * 5000)):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(evolve.StateError):
            evolve.load_state(str(tmp_path / name))
    with pytest.raises(evolve.StateError):
        evolve.load_state(str(tmp_path / "not-there"))
    (tmp_path / "huge").write_bytes(b" " * (evolve.MAX_STATE_BYTES + 1))
    with pytest.raises(evolve.StateError, match="too large"):
        evolve.load_state(str(tmp_path / "huge"))
    # what is checked is returned as a copy: the search does not change what it was given
    state = evolve.check_state(good)
    before = json.dumps(state, sort_keys=True)
    _search(_samples(), resume=state, max_evaluations=6, population=None)
    assert json.dumps(state, sort_keys=True) == before


def test_a_search_stopped_during_a_measurement_goes_on_exactly_where_it_stopped(monkeypatch):
    """Ctrl-C (or Stop in the Web UI) nearly always lands while a recipe is being measured: that recipe is kept in
    the state and measured first when the search goes on, so the search is the same as one that never stopped."""
    samples = _samples()
    whole = _found(_search(samples, max_evaluations=45))
    real = evolve.evaluate
    for stop_at in (3, 9, 15, 23, 30):                   # (1 and 2: the starting recipes, before the search begins)
        calls = []

        def stopping(rec, smp, **kw):
            calls.append(rec)
            if len(calls) == stop_at:                    # the search is stopped during this measurement
                raise KeyboardInterrupt()
            return real(rec, smp, **kw)

        monkeypatch.setattr(evolve, "evaluate", stopping)
        first = _search(samples, max_evaluations=45)
        monkeypatch.setattr(evolve, "evaluate", real)
        assert first["interrupted"] and first["evaluations"] == stop_at - 1
        state = evolve.check_state(json.loads(json.dumps(first["state"])))      # (as it is written and read again)
        assert [recipe.to_bytes(f["recipe"]) for f in state["flying"]] == [recipe.to_bytes(calls[-1])]
        assert state["flying"][0]["id"] == state["next_id"] - 1
        assert all(evolve._key(rec) in state["seen"] for rec in calls)          # ... it counts as tried
        again = _search(samples, resume=state, max_evaluations=45 - first["evaluations"], population=None)
        assert _found(again) == whole, stop_at
        assert again["state"]["flying"] == []
    # stopped once more before it measured them: they are still kept
    state = evolve.check_state(first["state"])
    still = _search(samples, resume=state, minutes=0.0, population=None)
    assert still["measured"] == 0 and still["state"]["flying"] == state["flying"]
    assert _found(_search(samples, resume=still["state"], max_evaluations=45 - first["evaluations"],
                          population=None)) == whole


def test_a_search_with_fewer_places_than_starting_recipes_goes_on_exactly(monkeypatch):
    """The starting recipes all stay in the population until a new recipe joins it, also if there are more of them
    than the population has places: a search that is continued before then keeps them too."""
    samples = _samples()
    seeds = [presets.get(n) for n in evolve.DEFAULT_SEEDS]
    assert len(seeds) == 4
    for places in (2, 3):
        kw = dict(minutes=30.0, population=places, workers=1, seed=1, speed_weight=0.0, log=lambda m: None)
        whole = _found(evolve.evolve(samples, seeds, max_evaluations=4 + 12, **kw))
        first = evolve.evolve(samples, seeds, max_evaluations=4, **kw)
        assert len(first["population"]) == 4                                   # (the starting recipes, all of them)
        for again_with in (None, places):
            kw.update(population=again_with)
            assert _found(evolve.evolve(samples, resume=first["state"], max_evaluations=12, **kw)) == whole


def test_a_search_that_goes_on_with_other_samples_keeps_the_best_starting_recipe():
    """On other samples a starting recipe may beat the whole old population: the starting recipes join it again,
    so the search goes on from the best there is, as a new search does, and never ends worse than its start."""
    seeds = [presets.get(n) for n in evolve.DEFAULT_SEEDS]
    kw = dict(minutes=30.0, population=4, workers=1, seed=3, speed_weight=0.0, log=lambda m: None)
    texts = [evolve.Sample("a", text(12000, 50)), evolve.Sample("b", text(9000, 61))]
    tables = [evolve.Sample("c", records(8000, 12, 51)), evolve.Sample("d", records(6000, 20, 52))]
    first = evolve.evolve(texts, seeds, max_evaluations=60, **kw)
    kw.pop("population")
    report = evolve.evolve(tables, resume=first["state"], max_evaluations=12, **kw)
    assert report["same_samples"] is False
    starts = {evolve._key(s): evolve.evaluate(s, tables)[0] for s in seeds}
    assert report["seed_bytes"] == min(starts.values())
    assert report["bytes"] <= report["seed_bytes"]
    best_start = min(starts, key=starts.get)
    members = {evolve._key(m["recipe"]): m for m in report["population"]}
    # the best starting recipe is in the population, unless recipes that do better have pushed it out
    assert best_start in members or all(m["bytes"] < starts[best_start] for m in report["population"])
    for m in report["population"]:
        assert evolve.evaluate(m["recipe"], tables)[1] == m["sizes"]
    assert len(report["population"]) <= 4


def test_a_clock_that_is_set_back_does_not_damage_the_search(monkeypatch):
    """The computer's clock may be set back while a search runs (by the network time, or by hand): the time a
    search has worked is measured with a clock that only goes forward, so its state stays valid."""
    import time as real_time

    class Clock:
        def __init__(self):
            self.calls = 0

        def time(self):
            self.calls += 1
            return real_time.time() - (0.0 if self.calls == 1 else 120.0)

        monotonic = staticmethod(real_time.monotonic)
        perf_counter = staticmethod(real_time.perf_counter)
        sleep = staticmethod(real_time.sleep)

    monkeypatch.setattr(evolve, "time", Clock())
    report = _search(_samples(), max_evaluations=10)
    state = evolve.check_state(report["state"])
    assert report["seconds"] >= 0 and state["seconds"] >= 0
    assert all(h["seconds"] >= 0 for h in state["history"]) and all(g["seconds"] >= 0 for g in state["generations"])


def test_a_long_search_forgets_the_oldest_recipes_it_has_tried(monkeypatch):
    monkeypatch.setattr(evolve, "SEEN_LIMIT", 6)
    report = _search(_samples(), max_evaluations=30)
    state = evolve.check_state(report["state"])
    assert report["evaluations"] == 30 and len(state["seen"]) == 6
    # the family tree holds the members, the starting recipes and their ancestors - nothing else
    ids = {m["id"] for m in state["population"]} | {s["id"] for s in state["starts"]}
    wanted, stack = set(ids), list(ids)
    while stack:
        for parent in state["tree"].get(str(stack.pop()), {"parents": []})["parents"]:
            if parent not in wanted:
                wanted.add(parent)
                stack.append(parent)
    assert {int(k) for k in state["tree"]} == wanted
    # it can be continued, and remembers no more than that afterwards either
    again = _search(_samples(), resume=state, max_evaluations=10, population=None)
    assert again["evaluations"] == 40 and len(again["state"]["seen"]) == 6
