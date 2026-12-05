"""Deterministic numeric tables shared by the encoder and the decoder.

Everything a decoder needs must be reproduced *exactly* on every machine, or a
file written on one computer could not be read on another.  The tables here
are therefore either pure integer constructions (the bit-history state
machine) or integer roundings of smooth functions whose values are verified
against a frozen checksum at first use.

Tables
------
``squash``   maps a "logit" (log-odds, in units of 1/256 nat) to a 16-bit
             probability.  ``stretch`` is its inverse on 12-bit probabilities.
             Mixing happens in the logit domain, coding in the probability
             domain.
``recip``    reciprocals used by the adaptive-rate probability counters.
state machine  a table-driven summary of "which bits were seen in this
             context so far" that fits in one byte (see :func:`state_machine`).
"""
from __future__ import annotations

import math
import zlib
from functools import lru_cache

import numpy as np

ST_MAX = 2047                # logits are clamped to [-ST_MAX, ST_MAX]
SQUASH_SIZE = 4096           # index = logit + 2048
PROB_BITS = 16               # precision of coded probabilities
SM_BITS = 22                 # precision of adaptive probabilities inside the model
RECIP_SIZE = 1024

# Frozen checksums (CRC-32 of the little-endian int32 table bytes).  If these
# ever fail, floating point on this platform rounded differently and archives
# would not be portable - better to stop loudly than to write bad files.
_SQUASH_CRC = 0x761C8FCF
_STRETCH_CRC = 0xCED71906


def _crc(arr: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(arr, dtype="<i4").tobytes()) & 0xFFFFFFFF


def _build_squash() -> np.ndarray:
    t = np.zeros(SQUASH_SIZE, np.int32)
    for i in range(SQUASH_SIZE):
        d = i - 2048
        v = int(round(65536.0 / (1.0 + math.exp(-d / 256.0))))
        t[i] = min(65535, max(1, v))
    return t


def _build_stretch() -> np.ndarray:
    t = np.zeros(4096, np.int32)
    for i in range(4096):
        v = int(round(256.0 * math.log((i + 0.5) / (4095.5 - i))))
        t[i] = min(ST_MAX, max(-ST_MAX, v))
    return t


@lru_cache(maxsize=None)
def squash() -> np.ndarray:
    """``squash()[d + 2048]`` = P(bit = 1) scaled to 0..65535 for logit ``d``."""
    t = _build_squash()
    if _crc(t) != _SQUASH_CRC:
        raise RuntimeError(
            "puffinzip: squash table checksum mismatch (0x%08X) - floating point "
            "on this platform is not reproducing the reference tables" % _crc(t))
    t.setflags(write=False)
    return t


@lru_cache(maxsize=None)
def stretch() -> np.ndarray:
    """``stretch()[p >> 4]`` = logit of a 16-bit probability ``p`` (12-bit index)."""
    t = _build_stretch()
    if _crc(t) != _STRETCH_CRC:
        raise RuntimeError(
            "puffinzip: stretch table checksum mismatch (0x%08X) - floating point "
            "on this platform is not reproducing the reference tables" % _crc(t))
    t.setflags(write=False)
    return t


@lru_cache(maxsize=None)
def recip() -> np.ndarray:
    """``recip()[n]`` = floor(65536 / (n + 1.5)): step size after ``n`` observations."""
    t = np.array([(65536 * 2) // (2 * n + 3) for n in range(RECIP_SIZE)], np.int32)
    t.setflags(write=False)
    return t


# ---------------------------------------------------------------------------
# Bit-history state machine
# ---------------------------------------------------------------------------

DEFAULT_STATE_PARAMS = (50, 30, 18, 12, 9, 7, 6), 8, 3


class StateMachine:
    """Tables describing the bit-history automaton.

    Attributes
    ----------
    nstates : int
        Number of reachable states (at most 256; state 0 = "nothing seen").
    nex : int32[256, 2]
        ``nex[s, bit]`` is the state after observing ``bit`` in state ``s``.
    n0, n1 : int32[256]
        Approximate counts of zeros / ones the state stands for.
    prio : int32[256]
        Replacement priority (how much evidence the state holds).
    init_p : int32[256]
        Initial 22-bit probability of a one for an adaptive state map.
    """

    __slots__ = ("nstates", "nex", "n0", "n1", "prio", "init_p", "params")

    def __init__(self, nstates, nex, n0, n1, params):
        self.nstates = nstates
        self.nex = nex
        self.n0 = n0
        self.n1 = n1
        self.prio = (n0 + n1).astype(np.int32)
        init = np.zeros(256, np.int32)
        for s in range(256):
            a = int(n0[s])
            b = int(n1[s])
            init[s] = ((2 * b + 1) << SM_BITS) // (2 * (a + b) + 2)
        self.init_p = init
        self.params = params
        for arr in (self.nex, self.n0, self.n1, self.prio, self.init_p):
            arr.setflags(write=False)


def _discount(c: int) -> int:
    # When the opposite bit shows up, older evidence is trusted less.
    return c if c <= 2 else 2 + (c - 1) // 2


@lru_cache(maxsize=64)
def state_machine(cap=DEFAULT_STATE_PARAMS[0], lb_total=DEFAULT_STATE_PARAMS[1],
                  seq_len=DEFAULT_STATE_PARAMS[2]) -> StateMachine:
    """Build the bit-history automaton.

    A context (for example "the previous three bytes were ``the``") is visited
    many times.  Instead of storing every bit that followed, each context slot
    stores one byte: a *state*.  A state stands for

    * the exact bit sequence while at most ``seq_len`` bits were seen, then
    * a pair of bounded counts ``(n0, n1)`` - plus the most recent bit while
      the total is below ``lb_total``.

    ``cap[k]`` bounds the larger count when the smaller count is ``k``.  When a
    bit contradicts the majority the opposite count is discounted, so recent
    behaviour outweighs old behaviour (data is rarely stationary).

    The construction is pure integer logic, so it is identical everywhere.
    The idea of bounded, non-stationary bit histories mapped through adaptive
    tables goes back to Matt Mahoney's PAQ family; this automaton and its
    generator are an independent implementation.
    """
    cap = tuple(int(c) for c in cap)
    lb_total = int(lb_total)
    seq_len = int(seq_len)
    if not (1 <= len(cap) <= 16) or any(c < 1 or c > 255 for c in cap):
        raise ValueError("state machine: bad cap table")
    if cap[0] < len(cap) or not (0 <= seq_len <= 4) or not (0 <= lb_total <= 32):
        raise ValueError("state machine: bad parameters")

    def allowed(a: int, b: int) -> bool:
        lo, hi = (a, b) if a <= b else (b, a)
        return lo < len(cap) and hi <= cap[lo]

    def step(key, bit):
        if key[0] == 0:                      # exact sequence
            seq = key[1] + (bit,)
            if len(seq) <= seq_len:
                return (0, seq)
            b = sum(seq)
            a = len(seq) - b
        else:
            _, a, b, _ = key
            if bit:
                b += 1
                a = _discount(a)
            else:
                a += 1
                b = _discount(b)
        while not allowed(a, b):
            if bit:
                if a > 0:
                    a -= 1
                else:
                    b -= 1
            else:
                if b > 0:
                    b -= 1
                else:
                    a -= 1
        last = bit if (a + b < lb_total and a > 0 and b > 0) else 2
        return (1, a, b, last)

    start = (0, ())
    ids = {start: 0}
    order = [start]
    qi = 0
    while qi < len(order):
        key = order[qi]
        qi += 1
        for bit in (0, 1):
            nk = step(key, bit)
            if nk not in ids:
                ids[nk] = len(order)
                order.append(nk)
                if len(order) > 256:
                    raise ValueError("state machine: more than 256 states; lower the caps")
    nex = np.zeros((256, 2), np.int32)
    n0 = np.zeros(256, np.int32)
    n1 = np.zeros(256, np.int32)
    for key, i in ids.items():
        for bit in (0, 1):
            nex[i, bit] = ids[step(key, bit)]
        if key[0] == 0:
            n1[i] = sum(key[1])
            n0[i] = len(key[1]) - n1[i]
        else:
            n0[i] = key[1]
            n1[i] = key[2]
    return StateMachine(len(order), nex, n0, n1, (cap, lb_total, seq_len))


@lru_cache(maxsize=None)
def byte_classes() -> np.ndarray:
    """Coarse character classes used by the ``class`` context feature."""
    t = np.zeros(256, np.uint8)
    for c in range(256):
        if c == 10 or c == 13:
            k = 2                      # line break
        elif c == 32 or c == 9:
            k = 1                      # blank
        elif 48 <= c <= 57:
            k = 3                      # digit
        elif 97 <= c <= 122:
            k = 4                      # lower case
        elif 65 <= c <= 90:
            k = 5                      # upper case
        elif c >= 128:
            k = 7                      # non-ASCII / UTF-8
        elif 33 <= c <= 126:
            k = 6                      # punctuation
        else:
            k = 0                      # control
        t[c] = k
    t.setflags(write=False)
    return t
