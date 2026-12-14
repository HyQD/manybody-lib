"""Unshifted spin-orbital EOM-CCSD actions and a CCSD derivative check."""

from sympy import Dummy, Integer, Rational, Symbol
from sympy.physics.secondquant import AntiSymmetricTensor

from .algebra import canonicalize, canonicalize_products, tensor
from .lambda_derivation import _antisymmetrize, _index_groups
from .projection import (
    _Vertex,
    _contract_products,
    _excitation_vertex,
    _hamiltonian_blocks,
    _orbital,
)


def _operator_blocks(operator):
    # The scalar is a zero-field Wick vertex. Its only surviving contractions
    # are between L and the ket projector, or between the bra projector and R.
    if operator == "H":
        reference = ("Eref", (), ())
        blocks = _hamiltonian_blocks()
    elif operator == "B":
        k = _orbital("k", False)
        reference = ("b", (k,), (k,))
        blocks = _hamiltonian_blocks(one_body="b", two_body=None)
    else:
        raise ValueError("Expected 'H' (Hamiltonian) or 'B' (one-body operator)")
    return [_Vertex((), (reference,), Integer(1)), *blocks]


def derive_actions(operator):
    """Wick-project both sides of exp(-T) O exp(T) without a stationarity assumption.

    Return r0, r1, r2, l0, l1, l2, each an expanded SymPy expression.
    The input scalars r0, l0 and Eref are tensors with empty index groups.
    """
    blocks = _operator_blocks(operator)
    actions = {}
    for side in ("r", "l"):
        left = side == "l"
        inputs = [
            _excitation_vertex(
                rank, side, bra=left, amplitude=side if rank else side + "0"
            )
            for rank in range(3)
        ]
        for rank in range(3):
            # Ordinary projections allow the trial vector to contract directly
            # with the external string, including disconnected products.
            projection = _excitation_vertex(rank, "P", bra=not left, free=True)
            actions[f"{side}{rank}"] = canonicalize_products(
                term
                for trial in inputs
                for block in blocks
                for term in _contract_products(
                    block, trial if left else projection, projection if left else trial
                )
            )
    return actions


def _directional_derivative(expression):
    """Coefficient of epsilon in the polynomial with T -> T + epsilon R_exc."""
    epsilon = Dummy("epsilon")
    increments = {
        t: t + epsilon * tensor("r", t.upper, t.lower)
        for t in expression.atoms(AntiSymmetricTensor)
        if str(t.symbol) == "t"
    }
    return expression.xreplace(increments).diff(epsilon).subs(epsilon, 0)


def _one_body(expression):
    """Specialize the CCSD polynomial to a normal-ordered one-body operator."""
    substitutions = {}
    for factor in expression.atoms(AntiSymmetricTensor):
        if str(factor.symbol) == "v":
            substitutions[factor] = Integer(0)
        elif str(factor.symbol) == "f":
            substitutions[factor] = tensor("b", factor.upper, factor.lower)
    return expression.xreplace(substitutions)


def _left_pairing(residual, rank):
    """Sum over every external label using fresh indices and the doubles weight."""
    virtual, occupied = _index_groups(rank, Symbol)
    summed_v, summed_o = _index_groups(rank, Dummy)
    indices = dict(zip(virtual + occupied, summed_v + summed_o))
    weight = Rational(1, 4) if rank == 2 else Integer(1)
    return weight * tensor("l", summed_o, summed_v) * residual.xreplace(indices)


def actions_from_residuals(operator, residuals):
    """Reconstruct the six blocks independently from ground-state CCSD polynomials.

    The homogeneous Lambda residual is the weighted transpose Jacobian.
    A product of R1 and the singles residual survives on the right for
    doubles, and its transpose survives on the left for singles.
    """
    if operator == "H":
        reference = tensor("Eref", (), ())
    elif operator == "B":
        k = _orbital("k", False)
        reference = tensor("b", (k,), (k,))
        residuals = {key: _one_body(expr) for key, expr in residuals.items()}
    else:
        raise ValueError("Expected 'H' (Hamiltonian) or 'B' (one-body operator)")

    energy = reference + residuals["energy"]
    r0, l0 = (tensor(name, (), ()) for name in ("r0", "l0"))
    actions = {
        "r0": r0 * energy + _directional_derivative(energy),
        "l0": l0 * energy,
    }
    for rank in (1, 2):
        virtual, occupied = _index_groups(rank, Symbol)
        omega = residuals[f"t{rank}"]
        multiplier = residuals[f"l{rank}"]
        source = multiplier.xreplace(
            {
                factor: Integer(0)
                for factor in multiplier.atoms(AntiSymmetricTensor)
                if str(factor.symbol) == "l"
            }
        )
        actions["l0"] += _left_pairing(omega, rank)
        actions[f"r{rank}"] = (
            r0 * omega
            + energy * tensor("r", virtual, occupied)
            + _directional_derivative(omega)
        )
        actions[f"l{rank}"] = (
            l0 * source
            + energy * tensor("l", occupied, virtual)
            + (multiplier - source)
        )

    (a, b), (i, j) = _index_groups(2, Symbol)
    omega1 = residuals["t1"]
    product = tensor("r", (a,), (i,)) * omega1.xreplace({a: b, i: j})
    actions["r2"] += _antisymmetrize(product, (a, b), (i, j))
    (c,), (k,) = _index_groups(1, Dummy)
    actions["l1"] += tensor("l", (i, k), (a, c)) * omega1.xreplace({a: c, i: k})
    return {key: canonicalize(expr) for key, expr in actions.items()}
