"""Generate and exactly re-expand the T1-transformed HJO EOM-CCSD equations."""

from dataclasses import replace

from manybody_lib.symbolic.closed_shell import (
    FOCK,
    RCCSD_T1,
    REFERENCE_ENERGY,
    TWO_ELECTRON,
    Expression,
    Index,
    Tensor,
    TensorSymbol,
    derive_eom_ccsd,
    derive_eom_ccsd_rdms,
)
from manybody_lib.symbolic.closed_shell.equations.eom_ccsd import EOM_FIELD
from manybody_lib.symbolic.closed_shell.equations.rccsd_factorization import (
    DRESSED_FOCK,
    DRESSED_INTEGRALS,
    DRESSED_REFERENCE,
    EXCHANGE_INTEGRALS,
    TensorDefinition,
    _dressed_definition,
    _exchange_definition,
    _expand,
    _key,
    _orbital_terms,
)

from .generate_eom_ccsd import ELL, factor_exchange, render_projections
from .generate_eom_ccsd_rdms import render_block

_DRESSED_FIELD = replace(EOM_FIELD, name="b_dressed", latex_name=r"\widetilde b")
_DRESSED_ELL = replace(EXCHANGE_INTEGRALS, latex_name=r"\widetilde\ell")
_DRESS = {
    REFERENCE_ENERGY: DRESSED_REFERENCE,
    FOCK: DRESSED_FOCK,
    TWO_ELECTRON: DRESSED_INTEGRALS,
    ELL: _DRESSED_ELL,
    EOM_FIELD: _DRESSED_FIELD,
}


def _t2_part(expression):
    """The remaining exponential uses T2 alone. Both trial singles survive."""
    return Expression(
        tuple(
            term
            for term in expression
            if not any(
                isinstance(factor, Tensor) and factor.symbol == RCCSD_T1
                for factor in term.factors
            )
        )
    )


def _integral_definition(factor):
    symbol, spaces = _key(factor)
    if symbol == _DRESSED_FIELD:
        indices = tuple(Index(f"slot{k}", space) for k, space in enumerate(spaces))
        return TensorDefinition(
            symbol, indices, Expression.from_terms(_orbital_terms(EOM_FIELD, indices))
        )
    if symbol == _DRESSED_ELL:
        return _exchange_definition(EXCHANGE_INTEGRALS, spaces)
    return _dressed_definition(symbol, spaces)


def _dressed_action(original):
    """Rebuild the transformed scalar and Fock matrix from transformed integrals."""
    grouped = factor_exchange(_t2_part(original))
    dressed = Expression.from_terms(
        replace(
            term,
            factors=tuple(
                (
                    replace(factor, symbol=_DRESS[factor.symbol])
                    if isinstance(factor, Tensor) and factor.symbol in _DRESS
                    else factor
                )
                for factor in term.factors
            ),
        )
        for term in grouped
    )
    if _expand(dressed, _integral_definition) != original:
        raise AssertionError("Dressed action disagrees with the explicit T1 projection")
    return dressed


def _density_blocks(blocks):
    """Restore the external operator indices and check every original block."""
    rank = blocks[0].rank
    symbol = TensorSymbol("density", 2 * rank, rank)
    name = r"\gamma" if rank == 1 else r"\Gamma"
    definitions = {}
    reduced = []
    for block in blocks:
        value = _t2_part(block.expression)
        label = block.label.replace(name, rf"({name}^{{[2]}})")
        reduced.append(replace(block, label=label, expression=value))
        slots = block.indices
        definitions[_key(symbol(*slots))] = TensorDefinition(symbol, slots, value)
        if rank == 2:
            # The only safe reconstruction for a general spin-summed transition.
            p, q, r, s = slots
            swapped = (q, p, s, r)
            definitions.setdefault(
                _key(symbol(*swapped)), TensorDefinition(symbol, swapped, value)
            )

    def resolve(factor):
        return definitions.get(_key(factor))

    for block in blocks:
        transformed = Expression.from_terms(
            _orbital_terms(symbol, block.indices, operator=True)
        )
        if _expand(transformed, resolve) != block.expression:
            raise AssertionError(
                f"Density back-transformation failed for {block.label}"
            )
    return reduced


def sections():
    """Yield the six equation sections for the standalone transformed document."""
    for operator in ("H", "B"):
        actions = {
            key: _dressed_action(value)
            for key, value in derive_eom_ccsd(operator).items()
        }
        right, left = render_projections(operator, actions)
        yield operator + "-right", right
        yield operator + "-left", left

    rdms = derive_eom_ccsd_rdms()
    for kind, blocks in (("one", rdms.one_body), ("two", rdms.two_body)):
        yield kind, "\n\n".join(map(render_block, _density_blocks(blocks)))
