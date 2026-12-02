"""Derive the spin-orbital CCSD intermediates from Wick projections."""

from sympy import Rational
from sympy.physics.secondquant import F, Fd, NO, evaluate_deltas, wicks

from .algebra import canonicalize, tensor
from .projection import _orbital, derive_hbar_blocks


def _contract(expression):
    contractions = wicks(expression, keep_only_fully_contracted=True)
    return canonicalize(evaluate_deltas(contractions))


def _effective_doubles(a, b, i, j):
    """Project the doubles sector of exp(T) onto Phi_ij^ab."""
    c, d = (_orbital(label, True) for label in "cd")
    k, l = (_orbital(label, False) for label in "kl")
    t1 = tensor("t", (c,), (k,)) * NO(Fd(c) * F(k))
    t1_prime = tensor("t", (d,), (l,)) * NO(Fd(d) * F(l))
    t2 = Rational(1, 4) * tensor("t", (c, d), (k, l)) * NO(Fd(c) * Fd(d) * F(l) * F(k))
    bra = NO(Fd(i) * Fd(j) * F(b) * F(a))
    return _contract(bra * (t2 + Rational(1, 2) * t1 * t1_prime))


def _g(p, q):
    """Project -<Phi0| Lambda2 [a†_p a_q, T2] |Phi0>."""
    c, d, e, f = (_orbital(label, True) for label in "cdef")
    i, j, k, l = (_orbital(label, False) for label in "ijkl")
    left = (
        Rational(1, 4) * tensor("l", (i, j), (c, d)) * NO(Fd(i) * Fd(j) * F(d) * F(c))
    )
    right = (
        Rational(1, 4) * tensor("t", (e, f), (k, l)) * NO(Fd(e) * Fd(f) * F(l) * F(k))
    )
    one_body = NO(Fd(p) * F(q))
    return _contract(-left * (one_body * right - right * one_body))


def derive_intermediates():
    """Return all unperturbed Table III blocks as expanded polynomials.

    Project the untilded blocks and G directly. Construct the tilded
    counterparts with the contraction allocation chosen in Table III(a).
    """
    blocks = derive_hbar_blocks()
    a, b, e, f = (_orbital(label, True, free=True) for label in "abef")
    i, j, m, n = (_orbital(label, False, free=True) for label in "ijmn")
    e_int, f_int = (_orbital(label, True) for label in "ef")
    m_int, n_int = (_orbital(label, False) for label in "mn")

    tau = _effective_doubles(a, b, i, j)
    half, quarter = Rational(1, 2), Rational(1, 4)
    additions = {
        "tau_abij": tau,
        "tau_tilde_abij": half * (tau + tensor("t", (a, b), (i, j))),
        "G_ae": _g(a, e),
        "G_mi": _g(m, i),
        "F_tilde_me": blocks["F_me"],
        "F_tilde_ae": blocks["F_ae"]
        + half * tensor("t", (a,), (m_int,)) * blocks["F_me"].xreplace({m: m_int}),
        "F_tilde_mi": blocks["F_mi"]
        - half * tensor("t", (e_int,), (i,)) * blocks["F_me"].xreplace({e: e_int}),
        "W_tilde_mnij": blocks["W_mnij"]
        - quarter
        * tau.xreplace({a: e_int, b: f_int})
        * tensor("v", (m, n), (e_int, f_int)),
        "W_tilde_abef": blocks["W_abef"]
        - quarter
        * tau.xreplace({i: m_int, j: n_int})
        * tensor("v", (m_int, n_int), (e, f)),
        "W_tilde_mbej": blocks["W_mbej"]
        + half
        * tensor("t", (f_int, b), (j, n_int))
        * tensor("v", (m, n_int), (e, f_int)),
    }
    return blocks | {name: canonicalize(expr) for name, expr in additions.items()}
