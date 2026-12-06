"""The shared RCCSD intermediates must preserve the expanded equations."""

from manybody_lib.symbolic.closed_shell import (
    derive_rccsd_left,
    derive_rccsd_rdms,
    derive_rccsd_right,
    factor_rccsd,
)


def test_rccsd_factorization_round_trips_and_reduces_the_working_expressions():
    # Building the presentation checks exact re-expansion of every formula.
    presentation = factor_rccsd()
    right = derive_rccsd_right("ccsd")
    left = derive_rccsd_left("ccsd")
    pairs = (
        (presentation.right.energy, right.energy),
        (presentation.right.singles, right.singles),
        (presentation.right.doubles, right.doubles),
        (presentation.left.lagrangian, left.lagrangian),
        (presentation.left.singles, left.singles),
        (presentation.left.doubles, left.doubles),
    )
    for compact, expanded in pairs:
        assert 0 < compact.term_count < expanded.term_count

    full_rdms = derive_rccsd_rdms()
    for compact_blocks, full_blocks in (
        (presentation.normal_rdms.one_body, full_rdms.one_body),
        (presentation.normal_rdms.two_body, full_rdms.two_body),
    ):
        for compact, full in zip(compact_blocks, full_blocks, strict=True):
            assert compact.indices == full.indices
        assert sum(block.expression.term_count for block in compact_blocks) < sum(
            block.expression.term_count for block in full_blocks
        )
