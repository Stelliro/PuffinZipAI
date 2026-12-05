"""Make the repository root importable when the tests are run from a checkout."""
import importlib.util
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# The web interface's test needs Flask; skip it (instead of failing the whole
# run) on machines where only the compressor's own dependencies are installed.
collect_ignore = []
if importlib.util.find_spec("flask") is None:
    collect_ignore.append("test_webui_generations.py")
