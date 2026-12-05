"""Recipes: validation, the compact binary form, compilation."""
from __future__ import annotations

import random

import numpy as np
import pytest

from puffinzip import evolve, presets, recipe
from puffinzip.recipe import RecipeError


def test_presets_are_valid_and_serialise():
    assert sorted(presets.PRESET_IDS) == ["binary-large", "binary-small", "fast", "text-code", "text-prose",
                                          "text-small", "tiny"]
    assert sorted(presets.PRESET_IDS.values()) == [1, 2, 3, 4, 5, 6, 7]
    assert presets.ALL_NAMES == sorted(presets.PRESET_IDS) + ["binary", "text"]
    for pid, rec in presets.PRESETS.items():
        assert recipe.validate(rec) == rec
        raw = recipe.to_bytes(rec)
        back = recipe.from_bytes(raw)
        assert {k: v for k, v in back.items()} == {k: v for k, v in rec.items() if k not in ("name", "description")}
        assert recipe.from_json(recipe.to_json(rec)) == rec
        assert recipe.describe(rec)
        assert len(raw) < 400


def test_mutated_recipes_stay_valid_and_canonical():
    rng = random.Random(1)
    rec = presets.get("text-prose")
    seen = 0
    for _ in range(400):
        res = evolve.mutate(rec, rng, 1e9)
        if res is None:
            continue
        child, note = res
        assert note
        raw = recipe.to_bytes(child)
        assert recipe.to_bytes(recipe.from_bytes(raw)) == raw
        seen += 1
        if rng.random() < 0.4:
            rec = child
    assert seen > 300


@pytest.mark.parametrize("bad", [
    {}, {"models": []}, {"models": [{"ctx": [["nope"]]}]}, {"models": [{"ctx": [["byte", 0]]}]},
    {"models": [{"ctx": [["byte", 1, 0]]}]}, {"models": [{"ctx": [["byte", 1]], "bits": 99}]},
    {"models": [{"ctx": [["byte", 1]] * 9}]}, {"models": [{"ctx": [["word"]], "direct": True}]},
    {"models": [{"ctx": [["byte", 1]]}] * 33}, {"models": [{"ctx": []}], "mixers": []},
    {"models": [{"ctx": []}], "mixers": [{"ctx": [["byte", 1]], "size": 100}]},
    {"models": [{"ctx": []}], "final": "sideways"}, {"models": [{"ctx": []}], "mix_weight": 3},
    {"models": [{"ctx": []}], "lr": [10, 20, 0]}, {"models": [{"ctx": []}], "unknown": 1},
    {"models": [{"ctx": [["above", 9]]}]}, {"models": [{"ctx": [["above", 0, 3]]}]},
    {"models": [{"ctx": [["delta", 2, 2]]}]}, {"models": [{"ctx": [["posmod", 1]]}]},
    {"models": [{"ctx": []}], "match": [{}, {}, {}]}, {"models": [{"ctx": []}], "states": {"cap": []}},
    {"models": [{"ctx": [["byte", True]]}]}, {"models": "x"}, {"models": [{"ctx": "byte"}]},
])
def test_invalid_recipes_are_rejected(bad):
    with pytest.raises(RecipeError):
        recipe.validate(bad)


def test_from_bytes_never_crashes_on_garbage():
    rng = random.Random(2)
    good = recipe.to_bytes(presets.get("text"))
    for i in range(3000):
        if i % 2:
            raw = rng.randbytes(rng.randint(0, 80))
        else:
            b = bytearray(good)
            for _k in range(rng.randint(1, 3)):
                b[rng.randrange(len(b))] = rng.randrange(256)
            raw = bytes(b[:rng.randint(1, len(b))]) if rng.random() < 0.3 else bytes(b)
        try:
            out = recipe.from_bytes(raw)
        except RecipeError:
            continue
        assert recipe.to_bytes(out) == raw            # whatever is accepted is canonical


def test_memory_estimate_matches_allocation():
    for name in presets.PRESET_IDS:
        rec = presets.get(name)
        for n in (100, 70000, 3 << 20):
            for shrink in (0, 2):
                comp = recipe.compile_recipe(rec, n, shrink, validated=True)
                actual = sum(a.nbytes for a in comp.state())
                est = recipe.memory_estimate(rec, n, shrink, validated=True)
                assert comp.memory == est
                assert actual <= est * 1.2 + 4096 and est <= actual * 1.2 + 4096


def test_table_sizes_follow_input_length():
    assert recipe.hash_bits_for(22, 1000) == 9
    assert recipe.hash_bits_for(22, 1 << 30) == 22
    assert recipe.hash_bits_for(22, 1 << 30, 3) == 19
    assert recipe.hash_bits_for(22, 1) == recipe.MIN_HASH_BITS
    assert recipe.match_bits_for(22, 1000) == 10


def test_state_arrays_cover_everything_that_changes():
    """Running the kernel may only modify the arrays listed in STATE_INDEX (plus scratch)."""
    from puffinzip import codec, kernel
    rec = presets.get("text-small")
    data = np.frombuffer(bytes(range(256)) * 8 + b"some text to learn from, some text to learn from\n" * 20, np.uint8)
    comp = recipe.compile_recipe(rec, data.size, 0, validated=True)
    before = [a.copy() for a in comp.args]
    dst = np.zeros(data.size + 64, np.uint8)
    codec._run(0, np.array(data), data.size, dst, comp, 0, dst.size)
    scratch_from = len(comp.args) - 12
    for i, (a, b) in enumerate(zip(comp.args, before)):
        changed = not np.array_equal(a, b)
        if i in recipe.STATE_INDEX or i >= scratch_from or i == 1:      # 1 = fv, the feature scratch table
            continue
        assert not changed, f"kernel modified argument {i}, which is not part of the saved state"


def test_recipe_examples_in_the_documentation_are_valid():
    import json
    import os
    import re

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "docs", "HOW_IT_WORKS.md")
    with open(path, encoding="utf-8") as fh:
        blocks = re.findall(r"```json\n(.*?)```", fh.read(), re.S)
    assert blocks, "the guide should show at least one recipe"
    for block in blocks:
        rec = recipe.validate(json.loads(block))
        comp = recipe.compile_recipe(rec, 1000, 0, validated=True)
        assert comp.memory > 0


def test_families_and_their_candidates():
    limit, small = presets.TIER_LIMIT, presets.SMALL_BINARY_LIMIT
    assert presets.FAMILIES == {"text": ("text-code", "text-small", "text-prose"),
                                "binary": ("binary-large", "binary-small")}
    assert {m for members in presets.FAMILIES.values() for m in members} == set(presets.PRESET_IDS) - {"tiny", "fast"}
    # which members are worth trying depends on the size of the input
    assert presets.candidates("text", 1) == presets.candidates("text", limit) == ["text-code", "text-small"]
    assert presets.candidates("text", limit + 1) == presets.candidates("text") == ["text-code", "text-prose"]
    assert presets.candidates("binary", small) == ["binary-small", "binary-large"]
    assert presets.candidates("binary", small + 1) == presets.candidates("binary", limit) == ["binary-large", "binary-small"]
    assert presets.candidates("binary", limit + 1) == presets.candidates("binary") == ["binary-large"]
    for family, members in presets.FAMILIES.items():
        for n in (None, 1, small, small + 1, limit, limit + 1, 1 << 30):
            cands = presets.candidates(family, n)
            assert cands and len(set(cands)) == len(cands) and set(cands) <= set(members)
            assert presets.resolve(family, n) == presets.PRESET_IDS[cands[0]]
            assert presets.get(family, n) is presets.get(cands[0])
    assert presets.get(3) is presets.get("text-small") and presets.get("tiny", 10) is presets.get(1)
    for bad in ("universal", "TEXT", "", "text-m"):
        with pytest.raises(KeyError):
            presets.resolve(bad)
    with pytest.raises(KeyError):
        presets.candidates("tiny", 5)
    for bad in (0, 8, True, 2.5):
        with pytest.raises(KeyError):
            presets.get(bad)
