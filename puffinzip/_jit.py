"""Optional Numba acceleration.

The compression kernel is written in a restricted subset of Python that uses
integer arithmetic only.  When Numba is installed the kernel is compiled to
machine code (about 1 MB/s).  Without Numba the very same source runs in the
plain interpreter: thousands of times slower, but producing *byte-identical*
output, which makes it a useful reference implementation and a way to test
that results do not depend on the JIT.

Set the environment variable ``PUFFINZIP_NO_JIT=1`` to force the pure-Python
path even when Numba is available.
"""
from __future__ import annotations

import os

HAVE_NUMBA = False
NUMBA_VERSION = None

if os.environ.get("PUFFINZIP_NO_JIT", "").strip() not in ("", "0", "false", "False"):
    _numba = None
else:
    try:  # pragma: no cover - depends on the environment
        import numba as _numba
    except Exception:  # ImportError, or a broken install
        _numba = None

if _numba is not None:
    HAVE_NUMBA = True
    NUMBA_VERSION = getattr(_numba, "__version__", "unknown")

    def njit(*args, **kwargs):
        """``numba.njit`` with the project defaults (cached, GIL released)."""
        kwargs.setdefault("cache", True)
        kwargs.setdefault("nogil", True)
        return _numba.njit(*args, **kwargs)
else:
    def njit(*args, **kwargs):
        """Fallback: leave the function as ordinary Python."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def wrap(fn):
            return fn
        return wrap


def python_impl(fn):
    """Return the un-compiled Python implementation of a kernel function."""
    return getattr(fn, "py_func", fn)
