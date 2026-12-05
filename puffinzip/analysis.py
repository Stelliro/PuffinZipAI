"""Encoder-side analysis of the input (none of this is needed to decompress).

The encoder may look at the whole input before it starts, so it can find
structure that the models are then *told* about through the frame header
instead of having to discover it bit by bit.
"""
from __future__ import annotations

from typing import List

import numpy as np

MAX_RECORD_LENGTH = 65535
_WINDOW = 1 << 18


def _sign_tables(count: int = 3) -> np.ndarray:
    """Fixed pseudo-random +-1 values for the 256 byte values (one row per projection)."""
    out = np.zeros((count, 256), np.float64)
    state = 0x9E3779B97F4A7C15
    for t in range(count):
        for v in range(256):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            out[t, v] = 1.0 if (state >> 40) & 1 else -1.0
    return out


_SIGNS = _sign_tables()


def looks_like_text(arr: np.ndarray) -> bool:
    """Cheap guess: is this mostly plain text (prose, source code, markup, tables of numbers)?

    "Text" here means mostly printable ASCII, which also covers UTF-8 in Latin
    scripts.  Text that is mostly non-ASCII (Chinese, Russian, ...) is not
    recognised; the encoder then simply tries the general models as well as
    the text model, so the only cost is a little time.
    """
    sample = arr[:65536]
    if sample.size == 0:
        return True
    counts = np.bincount(sample, minlength=256)
    white = int(counts[32] + counts[9] + counts[10] + counts[13])
    printable = int(counts[33:127].sum()) + white
    high = int(counts[128:].sum())
    control = sample.size - printable - high
    # mostly printable, hardly any control codes, and some white space: an image whose
    # pixel values happen to be "printable" must not pass for text
    return control * 50 < sample.size and printable * 10 >= sample.size * 6 and white * 64 >= sample.size


def _exact_rate(a: np.ndarray, k: int) -> float:
    if k <= 0 or k >= a.size:
        return 0.0
    return float(np.count_nonzero(a[k:] == a[:-k])) / float(a.size - k)


def record_candidates(arr: np.ndarray, n: int, limit: int = 2) -> List[int]:
    """Likely record lengths of fixed-width data (image rows, tables of structs), best first.

    For every distance ``k`` we estimate how often a byte equals the byte
    ``k`` positions earlier.  Fixed-length records show up as a distance that
    stands out from its neighbours.  Mapping the byte values to random signs
    turns "equal or not" into a correlation, so one FFT measures all distances
    at once.  The result is only a list of *candidates*: the encoder keeps a
    record length only if a trial compression really gets smaller with it.
    """
    m = int(min(n, _WINDOW))
    if m < 256:
        return []
    a = arr[:m]
    maxlag = int(min(MAX_RECORD_LENGTH, m // 4))
    if maxlag < 3:
        return []
    size = 1 << int(2 * m - 1).bit_length()
    acc = np.zeros(maxlag + 2, np.float64)
    for t in range(_SIGNS.shape[0]):
        f = np.fft.rfft(_SIGNS[t][a], size)
        acc += np.fft.irfft(f * np.conj(f), size)[:maxlag + 2]
    lags = np.arange(maxlag + 2, dtype=np.float64)
    rate = acc / (_SIGNS.shape[0] * (m - lags))
    k = np.arange(2, maxlag + 1)
    prom = np.zeros(maxlag + 2, np.float64)
    prom[2:maxlag + 1] = rate[k] - np.maximum(rate[k - 1], rate[k + 1])
    noise = 1.0 / np.sqrt(_SIGNS.shape[0] * (m - maxlag))
    threshold = 0.01 + 5.0 * noise

    def exact_prominence(lag: int) -> float:
        return _exact_rate(a, lag) - max(_exact_rate(a, lag - 1), _exact_rate(a, lag + 1))

    out: List[int] = []
    order = np.argsort(-prom)
    for cand in order[:12]:
        cand = int(cand)
        if cand < 2 or prom[cand] < threshold or len(out) >= limit:
            break
        best = cand
        # prefer the shortest period: a divisor that stands out nearly as much
        ds = np.arange(2, cand // 2 + 1)
        ds = ds[(cand % ds == 0)]
        ds = ds[prom[ds] >= 0.7 * prom[cand]]
        if ds.size:
            best = int(ds[0])
        if any(best % o == 0 or o % best == 0 for o in out):
            continue
        if exact_prominence(best) < 0.01:
            continue
        out.append(best)
    return out
