"""Connected Wick derivation of the spin-orbital CCSD density matrices."""

from sympy import KroneckerDelta, expand

from .algebra import canonicalize_products
from .projection import (
    _Vertex,
    _contract_products,
    _excitation_vertex,
    _field,
    _normal_order,
    _orbital,
)


def _block_indices(key):
    return tuple(
        _orbital(label, label in "abcd", free=True) for label in key.replace("_", "")
    )


ONE_BODY_BLOCKS = {key: _block_indices(key) for key in ("ij", "ia", "ai", "ab")}
TWO_BODY_BLOCKS = {
    key: _block_indices(key)
    for key in (
        "ij_kl",
        "ij_kc",
        "ij_cd",
        "ia_kl",
        "ia_kc",
        "ia_cd",
        "ab_kl",
        "ab_kc",
        "ab_cd",
    )
}


def _normal_density(indices, left_components, right_components=(None,)):
    rank = len(indices) // 2
    creators, annihilators = indices[:rank], indices[rank:]
    # The projector labels its central operator H. For these projections its
    # fields are the external density operator and carry no tensor factor.
    electron_word = tuple(_field(index, True, "H") for index in creators) + tuple(
        _field(index, False, "H") for index in reversed(annihilators)
    )
    fields, sign = _normal_order(electron_word)
    operator = _Vertex(fields, (), sign)
    return canonicalize_products(
        term
        for left in left_components
        for right in right_components
        for term in _contract_products(operator, left, right)
    )


def _occupied_delta(p, q):
    """Reference contraction <Phi_0|a_p^dagger a_q|Phi_0>."""
    if p.assumptions0.get("below_fermi") and q.assumptions0.get("below_fermi"):
        return KroneckerDelta(p, q)
    return 0


def _one_body_value(one_body, p, q):
    """Apply a canonical one-body block to two free RDM indices."""
    virtual_p = bool(p.assumptions0.get("above_fermi"))
    virtual_q = bool(q.assumptions0.get("above_fermi"))
    if virtual_p:
        key = "ab" if virtual_q else "ai"
    else:
        key = "ia" if virtual_q else "ij"
    p0, q0 = ONE_BODY_BLOCKS[key]
    return one_body[key].xreplace({p0: p, q0: q})


def _full_two_body(normal_two, normal_one, indices, *, overlap=1):
    p, q, r, s = indices
    pr = _occupied_delta(p, r)
    ps = _occupied_delta(p, s)
    qr = _occupied_delta(q, r)
    qs = _occupied_delta(q, s)
    return expand(
        normal_two
        + pr * _one_body_value(normal_one, q, s)
        - ps * _one_body_value(normal_one, q, r)
        - qr * _one_body_value(normal_one, p, s)
        + qs * _one_body_value(normal_one, p, r)
        + overlap * (pr * qs - ps * qr)
    )


def derive_rdms():
    """Return reference-normal-ordered and full CCSD density blocks.

    Each expectation is taken between <Phi_0|(1+Lambda)e^-T and
    e^T|Phi_0>, with independent T and Lambda. The connected Wick
    projector links every T cluster to the central density operator.
    Normal ordering is with respect to the initial reference determinant.

    Creation labels come first in block keys. For example, ij_kc denotes
    <a_i^dagger a_j^dagger a_c a_k>. ONE_BODY_BLOCKS and TWO_BODY_BLOCKS
    give the ordered free symbols. The two-body blocks represent all
    orbital-space patterns using the separate pair antisymmetries.

    The result has keys normal_one, normal_two, one and two. The first
    two contain the expectations of the reference-normal-ordered density
    operators. The latter two include the lower-rank Wick contractions
    and therefore give the physical biorthogonal reduced densities.
    """
    left_components = (
        None,
        _excitation_vertex(1, "L", bra=True, amplitude="l"),
        _excitation_vertex(2, "L", bra=True, amplitude="l"),
    )
    normal_one = {
        key: _normal_density(indices, left_components)
        for key, indices in ONE_BODY_BLOCKS.items()
    }
    normal_two = {
        key: _normal_density(indices, left_components)
        for key, indices in TWO_BODY_BLOCKS.items()
    }
    one = {
        key: normal_one[key] + _occupied_delta(*indices)
        for key, indices in ONE_BODY_BLOCKS.items()
    }
    two = {
        key: _full_two_body(normal_two[key], normal_one, indices)
        for key, indices in TWO_BODY_BLOCKS.items()
    }
    return {
        "normal_one": normal_one,
        "normal_two": normal_two,
        "one": one,
        "two": two,
    }
