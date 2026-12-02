"""Independent transcription of Gauss and Stanton's unperturbed CCSD tables.

The expressions below are in spin-orbital notation. Table I defines the
right projections, Table II the left Lagrangian equations, and Table III
supplies their factorization. Section II and Table IV give the density
matrix expressions. Every intermediate call creates its own dummy
indices, so nested products cannot capture one another's sums.

J. Gauss and J. F. Stanton, J. Chem. Phys. 103, 3561–3577 (1995),
Section II and Tables I–IV, doi:10.1063/1.470240.
"""

from sympy import Dummy, Rational, Symbol

from .algebra import canonicalize, tensor

HALF = Rational(1, 2)
QUARTER = Rational(1, 4)
VIRTUAL = frozenset("abcdefgh")


def _indices(names, *, free=False):
    constructor = Symbol if free else Dummy
    return tuple(
        constructor(name, **{"above_fermi" if name in VIRTUAL else "below_fermi": True})
        for name in names
    )


def _swap_antisymmetrize(expression, first, second):
    return expression - expression.xreplace({first: second, second: first})


def _f(p, q):
    return tensor("f", (p,), (q,))


def _v(p, q, r, s):
    return tensor("v", (p, q), (r, s))


def _t1(a, i):
    return tensor("t", (a,), (i,))


def _t2(a, b, i, j):
    return tensor("t", (a, b), (i, j))


def _l1(i, a):
    return tensor("l", (i,), (a,))


def _l2(i, j, a, b):
    return tensor("l", (i, j), (a, b))


# Table III(d)


def _tau(a, b, i, j, *, tilde=False):
    singles_product = _t1(a, i) * _t1(b, j) - _t1(b, i) * _t1(a, j)
    return _t2(a, b, i, j) + (HALF if tilde else 1) * singles_product


# Table III(a)


def _f_tilde_ae(a, e):
    m, n, f = _indices("mnf")
    return (
        _f(a, e)
        - HALF * _f(m, e) * _t1(a, m)
        + _t1(f, m) * _v(a, m, e, f)
        - HALF * _tau(a, f, m, n, tilde=True) * _v(m, n, e, f)
    )


def _f_tilde_mi(m, i):
    n, e, f = _indices("nef")
    return (
        _f(m, i)
        + HALF * _f(m, e) * _t1(e, i)
        + _t1(e, n) * _v(m, n, i, e)
        + HALF * _tau(e, f, i, n, tilde=True) * _v(m, n, e, f)
    )


def _f_tilde_me(m, e):
    n, f = _indices("nf")
    return _f(m, e) + _t1(f, n) * _v(m, n, e, f)


def _w_tilde_mnij(m, n, i, j):
    e, f = _indices("ef")
    return (
        _v(m, n, i, j)
        + _swap_antisymmetrize(_t1(e, j) * _v(m, n, i, e), i, j)
        + QUARTER * _tau(e, f, i, j) * _v(m, n, e, f)
    )


def _w_tilde_abef(a, b, e, f):
    m, n = _indices("mn")
    return (
        _v(a, b, e, f)
        - _swap_antisymmetrize(_t1(b, m) * _v(a, m, e, f), a, b)
        + QUARTER * _tau(a, b, m, n) * _v(m, n, e, f)
    )


def _w_tilde_mbej(m, b, e, j):
    n, f = _indices("nf")
    return (
        _v(m, b, e, j)
        + _t1(f, j) * _v(m, b, e, f)
        - _t1(b, n) * _v(m, n, e, j)
        - HALF * (_t2(f, b, j, n) + 2 * _t1(f, j) * _t1(b, n)) * _v(m, n, e, f)
    )


# Table III(b)


def _f_ae(a, e):
    (m,) = _indices("m")
    return _f_tilde_ae(a, e) - HALF * _t1(a, m) * _f_tilde_me(m, e)


def _f_mi(m, i):
    (e,) = _indices("e")
    return _f_tilde_mi(m, i) + HALF * _t1(e, i) * _f_tilde_me(m, e)


_f_me = _f_tilde_me


def _w_mnij(m, n, i, j):
    e, f = _indices("ef")
    return _w_tilde_mnij(m, n, i, j) + QUARTER * _tau(e, f, i, j) * _v(m, n, e, f)


def _w_abef(a, b, e, f):
    m, n = _indices("mn")
    return _w_tilde_abef(a, b, e, f) + QUARTER * _tau(a, b, m, n) * _v(m, n, e, f)


def _w_mbej(m, b, e, j):
    n, f = _indices("nf")
    return _w_tilde_mbej(m, b, e, j) - HALF * _t2(f, b, j, n) * _v(m, n, e, f)


def _w_mnie(m, n, i, e):
    (f,) = _indices("f")
    return _v(m, n, i, e) + _t1(f, i) * _v(m, n, f, e)


def _w_amef(a, m, e, f):
    (n,) = _indices("n")
    return _v(a, m, e, f) - _t1(a, n) * _v(n, m, e, f)


def _w_mbij(m, b, i, j):
    n, e, f = _indices("nef")
    return (
        _v(m, b, i, j)
        - _f_me(m, e) * _t2(b, e, i, j)
        - _t1(b, n) * _w_mnij(m, n, i, j)
        + HALF * _v(m, b, e, f) * _tau(e, f, i, j)
        + _swap_antisymmetrize(_v(m, n, i, e) * _t2(b, e, j, n), i, j)
        + _swap_antisymmetrize(
            _t1(e, i) * (_v(m, b, e, j) - _t2(b, f, n, j) * _v(m, n, e, f)), i, j
        )
    )


def _w_abei(a, b, e, i):
    m, n, f = _indices("mnf")
    return (
        _v(a, b, e, i)
        - _f_me(m, e) * _t2(a, b, m, i)
        + _t1(f, i) * _w_abef(a, b, e, f)
        + HALF * _v(m, n, e, i) * _tau(a, b, m, n)
        - _swap_antisymmetrize(_v(m, b, e, f) * _t2(a, f, m, i), a, b)
        - _swap_antisymmetrize(
            _t1(a, m) * (_v(m, b, e, i) - _t2(b, f, n, i) * _v(m, n, e, f)), a, b
        )
    )


# Table III(c)


def _g_ae(a, e):
    m, n, f = _indices("mnf")
    return -HALF * _t2(e, f, m, n) * _l2(m, n, a, f)


def _g_mi(m, i):
    n, e, f = _indices("nef")
    return HALF * _t2(e, f, m, n) * _l2(i, n, e, f)


def reference_intermediates():
    """Return canonical expansions with the free indices printed in Table III."""
    definitions = {
        "F_tilde_ae": _f_tilde_ae,
        "F_tilde_mi": _f_tilde_mi,
        "F_tilde_me": _f_tilde_me,
        "W_tilde_mnij": _w_tilde_mnij,
        "W_tilde_abef": _w_tilde_abef,
        "W_tilde_mbej": _w_tilde_mbej,
        "F_ae": _f_ae,
        "F_mi": _f_mi,
        "F_me": _f_me,
        "W_mnij": _w_mnij,
        "W_abef": _w_abef,
        "W_mbej": _w_mbej,
        "W_mnie": _w_mnie,
        "W_amef": _w_amef,
        "W_mbij": _w_mbij,
        "W_abei": _w_abei,
        "G_ae": _g_ae,
        "G_mi": _g_mi,
        "tau_abij": _tau,
    }
    expansions = {
        key: canonicalize(definition(*_indices(key.rsplit("_", 1)[1], free=True)))
        for key, definition in definitions.items()
    }
    expansions["tau_tilde_abij"] = canonicalize(
        _tau(*_indices("abij", free=True), tilde=True)
    )
    return expansions


def reference_equations():
    """Expand the unperturbed Tables I–II and the CCSD correlation energy."""
    a, b, i, j = _indices("abij", free=True)
    m, n, e, f = _indices("mnef")

    def pij(expression):
        return _swap_antisymmetrize(expression, i, j)

    def pab(expression):
        return _swap_antisymmetrize(expression, a, b)

    energy = _f(m, e) * _t1(e, m) + QUARTER * _v(m, n, e, f) * _tau(e, f, m, n)

    t1 = (
        _f(a, i)
        + _f_tilde_ae(a, e) * _t1(e, i)
        - _t1(a, m) * _f_tilde_mi(m, i)
        + _f_tilde_me(m, e) * _t2(a, e, i, m)
        + _t1(e, m) * _v(a, m, i, e)
        - HALF * _t2(a, e, m, n) * _v(m, n, i, e)
        + HALF * _v(a, m, e, f) * _t2(e, f, i, m)
    )

    t2 = (
        _v(a, b, i, j)
        + pab(
            _t2(a, e, i, j) * (_f_tilde_ae(b, e) - HALF * _t1(b, m) * _f_tilde_me(m, e))
        )
        - pij(
            _t2(a, b, i, m) * (_f_tilde_mi(m, j) + HALF * _t1(e, j) * _f_tilde_me(m, e))
        )
        + HALF * _tau(a, b, m, n) * _w_tilde_mnij(m, n, i, j)
        + HALF * _w_tilde_abef(a, b, e, f) * _tau(e, f, i, j)
        + pij(
            pab(
                _t2(a, e, i, m) * _w_tilde_mbej(m, b, e, j)
                - _t1(e, i) * _t1(a, m) * _v(m, b, e, j)
            )
        )
        + pij(_v(a, b, e, j) * _t1(e, i))
        - pab(_t1(a, m) * _v(m, b, i, j))
    )

    l1 = (
        _f_me(i, a)
        + _l1(i, e) * _f_ae(e, a)
        - _l1(m, a) * _f_mi(i, m)
        + _l1(m, e) * _w_mbej(i, e, a, m)
        + HALF * _l2(i, m, e, f) * _w_abei(e, f, a, m)
        - HALF * _l2(m, n, a, e) * _w_mbij(i, e, m, n)
        - _g_ae(e, f) * _w_amef(e, i, f, a)
        - _g_mi(m, n) * _w_mnie(m, i, n, a)
    )

    l2 = (
        _v(i, j, a, b)
        + pab(_l2(i, j, a, e) * _f_ae(e, b))
        - pij(_l2(i, m, a, b) * _f_mi(j, m))
        + HALF * _l2(m, n, a, b) * _w_mnij(i, j, m, n)
        + HALF * _w_abef(e, f, a, b) * _l2(i, j, e, f)
        + pij(_l1(i, e) * _w_amef(e, j, a, b))
        - pab(_l1(m, a) * _w_mnie(i, j, m, b))
        + pij(pab(_l2(i, m, a, e) * _w_mbej(j, e, b, m)))
        + pij(pab(_l1(i, a) * _f_me(j, b)))
        + pab(_v(i, j, a, e) * _g_ae(b, e))
        - pij(_v(i, m, a, b) * _g_mi(m, j))
    )

    return {
        key: canonicalize(expression)
        for key, expression in {
            "energy": energy,
            "t1": t1,
            "t2": t2,
            "l1": l1,
            "l2": l2,
        }.items()
    }


def reference_rdms():
    """Expand Gauss and Stanton's fixed-orbital density expressions.

    Equations (6)–(9) give the normal-ordered one-body blocks. Multiply
    Table IV by four and put occupied indices first in each mixed pair
    to obtain the normal-ordered two-body blocks in our convention.
    """
    e, f, m, n = _indices("efmn")

    def antisymmetrize(first, second, expression):
        return _swap_antisymmetrize(expression, first, second)

    i, j = _indices("ij", free=True)
    a, b = _indices("ab", free=True)
    one = {
        "ij": -HALF * _t2(e, f, i, m) * _l2(j, m, e, f) - _t1(e, i) * _l1(j, e),
        "ab": HALF * _l2(m, n, a, e) * _t2(b, e, m, n) + _l1(m, a) * _t1(b, m),
        "ia": _t1(a, i)
        + (_t2(a, e, i, m) - _t1(e, i) * _t1(a, m)) * _l1(m, e)
        - HALF
        * _l2(m, n, e, f)
        * (_t2(e, f, i, n) * _t1(a, m) + _t1(e, i) * _t2(a, f, m, n)),
        "ai": _l1(i, a),
    }

    two = {}
    i, j, k, l = _indices("ijkl", free=True)
    two["ij_kl"] = HALF * _tau(e, f, i, j) * _l2(k, l, e, f)
    i, j, k, c = _indices("ijkc", free=True)
    two["ij_kc"] = (
        -_tau(e, c, i, j) * _l1(k, e)
        + HALF * _tau(e, f, i, j) * _l2(k, m, e, f) * _t1(c, m)
        + antisymmetrize(i, j, _t2(c, e, i, m) * _l2(m, k, e, f) * _t1(f, j))
        - HALF * antisymmetrize(i, j, _t2(e, f, i, m) * _l2(k, m, e, f) * _t1(c, j))
    )
    i, j, c, d = _indices("ijcd", free=True)
    two["ij_cd"] = (
        _tau(c, d, i, j)
        + QUARTER * _tau(e, f, i, j) * _l2(m, n, e, f) * _tau(c, d, m, n)
        - HALF
        * antisymmetrize(i, j, _t2(e, f, i, n) * _l2(m, n, e, f) * _tau(c, d, m, j))
        - antisymmetrize(i, j, _t1(e, i) * _l1(m, e) * _tau(c, d, m, j))
        - HALF
        * antisymmetrize(c, d, _t2(c, f, m, n) * _l2(m, n, e, f) * _tau(e, d, i, j))
        - antisymmetrize(c, d, _t1(c, m) * _l1(m, e) * _tau(e, d, i, j))
        - HALF
        * antisymmetrize(
            i,
            j,
            antisymmetrize(
                c,
                d,
                (_t2(c, e, m, i) + 2 * _t1(e, i) * _t1(c, m))
                * _l2(m, n, e, f)
                * _t2(d, f, j, n),
            ),
        )
        - antisymmetrize(
            i,
            j,
            antisymmetrize(
                c,
                d,
                (_t2(c, e, m, i) + 2 * _t1(e, i) * _t1(c, m)) * _l1(m, e) * _t1(d, j),
            ),
        )
        + 3
        * antisymmetrize(
            i, j, antisymmetrize(c, d, _t1(c, i) * _t1(e, j) * _l1(m, e) * _t1(d, m))
        )
    )
    i, a, k, l = _indices("iakl", free=True)
    two["ia_kl"] = _t1(e, i) * _l2(k, l, a, e)
    i, a, k, c = _indices("iakc", free=True)
    two["ia_kc"] = -_l2(k, m, a, e) * (_t2(e, c, m, i) - _t1(e, i) * _t1(c, m)) - _l1(
        k, a
    ) * _t1(c, i)
    i, a, c, d = _indices("iacd", free=True)
    two["ia_cd"] = (
        -_tau(c, d, m, i) * _l1(m, a)
        + HALF * _t1(e, i) * _l2(m, n, a, e) * _tau(c, d, m, n)
        + antisymmetrize(c, d, _t2(c, e, i, n) * _l2(m, n, a, e) * _t1(d, m))
        - HALF * antisymmetrize(c, d, _t1(d, i) * _t2(c, e, m, n) * _l2(m, n, a, e))
    )
    a, b, k, l = _indices("abkl", free=True)
    two["ab_kl"] = _l2(k, l, a, b)
    a, b, k, c = _indices("abkc", free=True)
    two["ab_kc"] = -_l2(m, k, a, b) * _t1(c, m)
    a, b, c, d = _indices("abcd", free=True)
    two["ab_cd"] = HALF * _l2(m, n, a, b) * _tau(c, d, m, n)

    return {
        "normal_one": {
            key: canonicalize(expression) for key, expression in one.items()
        },
        "normal_two": {
            key: canonicalize(expression) for key, expression in two.items()
        },
    }
