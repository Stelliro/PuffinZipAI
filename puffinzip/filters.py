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

The filter cannot know which ``E8`` bytes really are instructions, so it
applies one simple test everywhere, and the rule is built so that the decoder
can always undo it exactly, whatever the data is:

* a position is converted when its byte is ``E8`` or ``E9`` and the byte four
  positions later (the top byte of the operand) is ``00`` or ``FF`` - a jump
  of less than 16 MiB, the overwhelmingly common case;
* only the low three operand bytes change (the position is added modulo
  2**24), so the two bytes the test looks at are not changed by converting
  that instruction itself;
* the encoder walks through the data from the **end to the start**, the
  decoder from the **start to the end**.  Candidates can overlap, so
  converting one can change what the test sees at a neighbour.  Walking in
  opposite directions solves this: when the decoder arrives at a position,
  everything before it is already restored and everything after it is still
  converted - exactly the picture the encoder had when it decided about that
  position.  Both therefore make the same decision at every position, and
  the decoder subtracts exactly what the encoder added.

The general idea is the classic "E8/E9 transform" used by many compressors
(walking in opposite directions is how PAQ-style filters stay reversible);
this particular formulation, which leaves the tested bytes untouched, is
specific to PuffinZip.
"""
from __future__ import annotations

from ._jit import njit

FILTER_NONE = 0
FILTER_X86 = 1
FILTER_NAMES = {FILTER_NONE: "none", FILTER_X86: "x86"}


@njit
def x86_transform(buf, n, decode):
    """Apply (``decode`` = 0) or undo (``decode`` = 1) the x86 filter in place.

    Returns the number of positions converted (the same number both ways).
    """
    cnt = 0
    last = n - 5                      # last position that still has a complete operand
    if decode == 0:
        i = last
        while i >= 0:
            b = buf[i]
            if b == 0xE8 or b == 0xE9:
                top = buf[i + 4]
                if top == 0 or top == 255:
                    a = ((buf[i + 1] | (buf[i + 2] << 8) | (buf[i + 3] << 16)) + i) & 0xFFFFFF
                    buf[i + 1] = a & 255
                    buf[i + 2] = (a >> 8) & 255
                    buf[i + 3] = (a >> 16) & 255
                    cnt += 1
            i -= 1
    else:
        i = 0
        while i <= last:
            b = buf[i]
            if b == 0xE8 or b == 0xE9:
                top = buf[i + 4]
                if top == 0 or top == 255:
                    a = ((buf[i + 1] | (buf[i + 2] << 8) | (buf[i + 3] << 16)) - i) & 0xFFFFFF
                    buf[i + 1] = a & 255
                    buf[i + 2] = (a >> 8) & 255
                    buf[i + 3] = (a >> 16) & 255
                    cnt += 1
            i += 1
    return cnt


@njit
def x86_candidates(buf, n):
    """Count positions that look like near calls/jumps (used to decide whether to try the filter)."""
    cnt = 0
    for i in range(n - 4):
        b = buf[i]
        if b == 0xE8 or b == 0xE9:
            top = buf[i + 4]
            if top == 0 or top == 255:
                cnt += 1
    return cnt
