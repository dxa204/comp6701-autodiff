"""Rules that apply to the whole library, not to any single op."""

import re
from pathlib import Path

LIBRARY = Path(__file__).resolve().parent.parent / "diffautodiff"
JAX_IMPORT = re.compile(r"^\s*(import|from)\s+jax\b", re.MULTILINE)


def test_library_does_not_import_jax():
    # The spec allows JAX only as a reference, so it may appear in tests/ and
    # experiments/ but never in the library itself.
    offenders = [
        str(path.relative_to(LIBRARY.parent))
        for path in LIBRARY.rglob("*.py")
        if JAX_IMPORT.search(path.read_text())
    ]
    assert not offenders, f"JAX imported inside the library: {offenders}"
