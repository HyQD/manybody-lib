"""Contraction tables for the compact T1-dressed RCCSDT right equations.

Each expression entry is (coefficient, "symbol:indices ..."). Tensor slots
are grouped as creation/annihilation and repeated labels are summed. The
inputs f, u are T1 dressed, so T1 appears nowhere else. t denotes T2 or T3
according to its number of slots, and B is the matching exchange combination

    B:abij   = 2 t:abij   - t:abji
    B:abcijk = 2 t:abcijk - t:abcjik - t:abckji .

The residuals are sums over simultaneous column permutations of one
representative. The triples representative is projected onto the physical
(zero-null) Matthews component once, after that sum. RCCDT uses the same
doubles and triples tables with bare integrals.
"""

from fractions import Fraction

HALF = Fraction(1, 2)

blocks = (
    ("F", "mi", ((1, "f:mi"), (1, "L:mnef t:efin"))),
    ("F", "ae", ((1, "f:ae"), (-1, "L:mnef t:afmn"))),
    ("W", "mnij", ((1, "u:mnij"), (1, "u:mnef t:efij"))),
    ("W", "mbej", ((1, "u:mbej"), (1, "L:mnef t:bfjn"), (-1, "u:mnef t:fbjn"))),
    ("W", "mbje", ((1, "u:mbje"), (-1, "u:mnfe t:fbjn"))),
    (
        "Wr",
        "mbej",
        ((1, "u:mbej"), (HALF, "L:mnef t:bfjn"), (-HALF, "u:mnef t:fbjn")),
    ),
    ("Wr", "mbje", ((1, "u:mbje"), (-HALF, "u:mnfe t:fbjn"))),
    (
        "W",
        "abei",
        (
            (1, "u:abei"),
            (-1, "f:me t:abmi"),
            (1, "u:mnei t:abmn"),
            (-1, "u:mbef t:faim"),
            (-1, "u:amef t:fbim"),
            (1, "L:amef t:fbmi"),
            (-1, "u:mnef B:fabnmi"),
        ),
    ),
    # The f:me t:ebij contribution to this block of the similarity-transformed
    # Hamiltonian is already counted through W:abei in the triples equation.
    (
        "W",
        "mbij",
        (
            (1, "u:mbij"),
            (1, "u:mbef t:efij"),
            (-1, "u:mnej t:ebin"),
            (-1, "u:mnie t:ebjn"),
            (1, "L:mnie t:bejn"),
            (1, "u:mnef B:febnij"),
        ),
    ),
)

# The numerical kernels apply this operator by rows in both pair sectors.
ladder_block = ("W", "abef", ((1, "u:abef"), (1, "u:mnef t:abmn")))

right_energy_correlation = ((1, "L:ijab t:abij"),)

right_singles = (
    (1, "f:ai"),
    (1, "f:me B:aeim"),
    (1, "u:mafe B:efim"),
    (-1, "L:mnie t:aemn"),
    (1, "L:mnef t:aefimn"),
    (-1, "L:mnef t:aefmin"),
)

# R:abij is the sum of this representative and its exchange (ai) <-> (bj).
right_doubles = (
    (HALF, "u:abij"),
    (HALF, "u:mnij t:abmn"),
    (-1, "F:mi t:abmj"),
    (1, "F:ae t:ebij"),
    (1, "Wr:mbej B:aeim"),
    (-1, "Wr:maie t:bejm"),
    (-1, "Wr:maje t:bemi"),
    (HALF, "f:me B:eabmij"),
    (-1, "u:mnje B:eabnim"),
    (1, "u:mbef B:eafmij"),
)
right_doubles_ladder = ((HALF, "W:abef t:efij"),)

# R:abcijk sums the six column permutations and removes the null component.
right_triples = (
    (1, "W:abdj t:dcik"),
    (-1, "W:lbij t:aclk"),
    (HALF, "F:ad t:dbcijk"),
    (-HALF, "F:lk t:abcijl"),
    (HALF, "W:lmij t:abclmk"),
    (HALF, "W:lbdj B:daclik"),
    (-HALF, "W:lbjd t:daclik"),
    (-1, "W:lbid t:adcljk"),
)
right_triples_ladder = ((HALF, "W:abde t:decijk"),)
