"""Reversible pre-processing filters.

A filter rewrites the data into an equivalent form that the model predicts
more easily; the decoder applies the exact inverse afterwards.

x86 filter (id 1)
-----------------
Machine code for Intel/AMD processors is full of ``CALL`` (opcode ``E8``) and
``JMP`` (``E9``) instructions whose 4-byte operand is the distance from the
instruction to its target.  Ten calls to the same function from ten places
therefore contain ten *different* operands.  Adding the position of the
instruction turns the distance into an absolute address, so the ten calls now
carry the *same* bytes - something a context model predicts easily.

To stay exactly reversible the rule is deliberately simple:

* only operands whose top byte is ``00`` or ``FF`` (a jump of less than
  16 MiB, the overwhelmingly common case) are touched,
* only the low three bytes change (position is added modulo 2**24), so the
  top byte - the thing the rule tests - is the same before and after,
* after a converted instruction the scan skips its four operand bytes, so
  the encoder and the decoder always examine the same positions.

The general idea is the classic "E8/E9 transform" used by many compressors;
this particular bijective formulation is specific to PuffinZip.
"""
from __future__ import annotations

from ._jit import njit

FILTER_NONE = 0
FILTER_X86 = 1
FILTER_NAMES = {FILTER_NONE: "none", FILTER_X86: "x86"}


@njit
def x86_transform(buf, n, decode):
    """Apply (``decode`` = 0) or undo (``decode`` = 1) the x86 filter in place.

    Returns the number of instructions converted.
    """
    i = 0
    cnt = 0
    end = n - 4
    while i < end:
        b = buf[i]
        if b == 0xE8 or b == 0xE9:
            top = buf[i + 4]
            if top == 0 or top == 255:
                a = buf[i + 1] | (buf[i + 2] << 8) | (buf[i + 3] << 16)
                if decode == 0:
                    a = (a + i) & 0xFFFFFF
                else:
                    a = (a - i) & 0xFFFFFF
                buf[i + 1] = a & 255
                buf[i + 2] = (a >> 8) & 255
                buf[i + 3] = (a >> 16) & 255
                cnt += 1
                i += 5
                continue
        i += 1
    return cnt


@njit
def x86_candidates(buf, n):
    """Count positions the x86 filter would convert (used to decide whether to try it)."""
    i = 0
    cnt = 0
    end = n - 4
    while i < end:
        b = buf[i]
        if b == 0xE8 or b == 0xE9:
            top = buf[i + 4]
            if top == 0 or top == 255:
                cnt += 1
                i += 5
                continue
        i += 1
    return cnt
