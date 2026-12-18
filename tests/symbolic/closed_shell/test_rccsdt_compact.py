"""Compare the compact right equations with the connected BCH derivation."""

from dataclasses import replace

import pytest

from manybody_lib.symbolic.closed_shell.equations import rccsdt_compact
from manybody_lib.symbolic.closed_shell.equations.rccsdt import derive_rccsdt_right


@pytest.mark.parametrize("method", ("ccsdt", "ccdt"))
def test_compact_right_equations(method):
    compact = rccsdt_compact.verify_compact_rccsdt_right(method)
    expanded = derive_rccsdt_right(method)
    assert compact.triples.term_count < expanded.triples.term_count


def test_verification_detects_a_changed_equation(monkeypatch):
    compact = rccsdt_compact.compact_rccsdt_right()
    changed = replace(compact, doubles=compact.doubles.scale(2))
    monkeypatch.setattr(rccsdt_compact, "compact_rccsdt_right", lambda: changed)
    with pytest.raises(AssertionError, match="ccdt doubles"):
        rccsdt_compact.verify_compact_rccsdt_right("ccdt")
