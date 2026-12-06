"""PuffinZip - a learning compressor.

Compression here is *prediction*: a set of small models guesses every next bit
of the data, a tiny neural network learns on the fly how much to trust each of
them, and an arithmetic coder turns good guesses into short output.

Quick start::

    import puffinzip

    blob = puffinzip.compress(data)            # bytes in, bytes out
    assert puffinzip.decompress(blob) == data

    puffinzip.compress_file("report.txt", "report.txt.pz")
    puffinzip.decompress_file("report.txt.pz", "report.copy.txt")

Command line::

    python -m puffinzip compress report.txt
    python -m puffinzip decompress report.txt.pz
    python -m puffinzip bench  some_folder
    python -m puffinzip evolve some_folder

See ``docs/HOW_IT_WORKS.md`` for a gentle explanation of what happens inside.
"""
from __future__ import annotations

from ._jit import HAVE_NUMBA, NUMBA_VERSION
from .codec import (CorruptDataError, MemoryLimitError, Meter, PuffinZipError, compress, compress_file,
                    decompress, decompress_file, info, info_file, interrupt, warmup)
from .presets import PRESET_IDS, PRESETS
from .recipe import RecipeError

__version__ = "1.0.0"

__all__ = [
    "compress", "decompress", "compress_file", "decompress_file", "info", "info_file", "interrupt", "warmup",
    "Meter",
    "PuffinZipError", "CorruptDataError", "MemoryLimitError", "RecipeError",
    "PRESETS", "PRESET_IDS", "HAVE_NUMBA", "NUMBA_VERSION", "__version__",
]
