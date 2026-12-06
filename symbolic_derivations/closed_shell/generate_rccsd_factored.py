"""Verify and print the compact T1-dressed RCCSD equations as LaTeX."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_rccsd_rdms import _render_block
from generate_rccsd_right import _render_component

from manybody_lib.symbolic.closed_shell import (
    FOCK,
    RCCSD_T1,
    RCCSD_T2,
    TWO_ELECTRON,
    Tensor,
    Term,
    factor_rccsd,
    occupied,
    term_to_latex,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.rccsd_factorization import (
    DRESSED_ONE_BODY_BLOCK,
    DRESSED_TWO_BODY_BLOCK,
    RIGHT_MIXED_BLOCK,
    TensorDefinition,
    _dressed_definition,
    _exchange_definition,
    _expand,
    _key,
)


def _original_integral_intermediates(
    definitions: tuple[TensorDefinition, ...],
) -> tuple[TensorDefinition, ...]:
    """Expand the F, W, and right mixed blocks in the original orbital basis."""

    by_block = {_key(definition.label): definition for definition in definitions}
    output_symbols = {DRESSED_ONE_BODY_BLOCK, DRESSED_TWO_BODY_BLOCK, RIGHT_MIXED_BLOCK}
    input_symbols = {FOCK, TWO_ELECTRON, RCCSD_T1, RCCSD_T2}

    def resolve(factor: Tensor) -> TensorDefinition | None:
        key = _key(factor)
        return by_block.get(key) or _exchange_definition(*key) or _dressed_definition(*key)

    blocks = []
    for definition in definitions:
        if definition.symbol not in output_symbols:
            continue
        expression = _expand(definition.expression, resolve)
        if any(
            not isinstance(factor, Tensor) or factor.symbol not in input_symbols
            for term in expression
            for factor in term.factors
        ):
            raise AssertionError("An original-integral intermediate retained a dressed factor")
        blocks.append(TensorDefinition(definition.symbol, definition.indices, expression))
    return tuple(blocks)


def _render_intermediate(definition: TensorDefinition) -> str:
    return _render_component(
        term_to_latex(Term(factors=(definition.label,))),
        definition.expression,
        definition.indices,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="write LaTeX fragments")
    args = parser.parse_args()

    equations = factor_rccsd()
    a, b = virtual("a"), virtual("b")
    i, j = occupied("i"), occupied("j")
    right, left = equations.right, equations.left
    assert right.singles is not None and right.doubles is not None
    assert left.singles is not None and left.doubles is not None
    fragments = {
        "rccsd_intermediates.tex": [
            _render_intermediate(definition)
            for definition in equations.intermediates
        ],
        "rccsd_right_factored.tex": [
            _render_component(r"E_{\mathrm{CC}}", right.energy),
            _render_component(r"R^a_i", right.singles, (a, i)),
            _render_component(
                r"R^{ab}_{ij}", right.doubles, (a, b, i, j),
                factor=True, group_permutation=True,
            ),
        ],
        "rccsd_left_factored.tex": [
            _render_component(r"\widetilde R^i_a", left.singles, (a, i)),
            _render_component(
                r"\widetilde R^{ij}_{ab}", left.doubles, (a, b, i, j),
                factor=True, group_permutation=True,
            ),
        ],
        "rccsd_one_rdm_factored.tex": [
            _render_block(block, expanded=False)
            for block in equations.normal_rdms.one_body
        ],
        "rccsd_two_rdm_factored.tex": [
            _render_block(block, expanded=False)
            for block in equations.normal_rdms.two_body
        ],
        "rccsd_intermediates_explicit_t1.tex": [
            _render_intermediate(definition)
            for definition in _original_integral_intermediates(equations.intermediates)
        ],
    }
    if args.output_dir is None:
        print(
            "\n\n".join(section for sections in fragments.values() for section in sections)
        )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, sections in fragments.items():
        (args.output_dir / name).write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
